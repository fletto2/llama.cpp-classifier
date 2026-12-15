# Tiered KV cache (`--kv-tier-window`)

Status: experimental, CPU-verified. Fork feature (`feat/kvtier`).

Goal: long contexts on a small GPU. The most recent positions stay on the device in the main KV type; all older
positions live in host RAM in a 4-bit type (`K4V4`), as in the Gauss8D engine's 1M-token context on a 12 GB card.

```
llama-cli -m model.gguf -c 262144 -fa on -ctk f16 -ctv f16 --kv-tier-window 8192 --kv-host-type q4_0
```

## Upstream prior art (checked 2026-12-15)

- `--no-kv-offload` (`offload_kqv = false`) puts the whole cache in host memory and runs attention there. There is
  no device part.
- `kv_unified` only chooses one buffer for all sequences instead of one stream per sequence.
- `llama_kv_cache_iswa` pairs a full cache with a sliding-window cache, but each layer uses only one of them.
- No paged or host-spill KV cache exists upstream. `ggml_flash_attn_ext` returns only the normalized output, and
  the CPU split-KV decode path merges its partial results internally (M, S per row) without exporting them.

The tiered cache reuses the `iswa` pattern (two `llama_kv_cache` objects behind one `llama_memory_i`). It adds a
log-sum-exp output to flash attention so that two attention results can be merged exactly.

## Cells

`llama_kv_cache_tiered` (`src/llama-kv-cache-tiered.{h,cpp}`) owns two caches over the same layers:

| tier | cells | type | buffer | mask |
|---|---|---|---|---|
| device | `n_recent * n_seq + n_ubatch`, padded to 256 | `-ctk` / `-ctv` | layer device (`offload_kqv`) | SWA, `LLAMA_SWA_TYPE_STANDARD` with `n_swa = n_recent`: key visible iff `p_q - p_k < n_recent` |
| host | `n_ctx` | `--kv-host-type` (default `q4_0`) | CPU | causal, minus the keys the device tier sees |

Every new K/V row is written to both tiers (two `SET_ROWS` per layer), quantized once to each type. The device
tier is a ring: when it needs room, `find_slot` reuses cells whose positions fell out of the window. That is the
whole eviction, and no data moves. The host copy of a token already exists from the moment the token was written.
Writing both tiers eagerly costs one extra 4-bit row write per token and layer, and it removes any copy step when a
token ages out. On a GPU the host write is a small device-to-host copy of `k_cur` / `v_cur` (one ubatch).

All sequence operations (`seq_rm`, `seq_cp`, `seq_keep`, `seq_add`, `seq_div`, K-shift, state save/load) go to
both tiers. `seq_pos_min` / `seq_pos_max` come from the host tier, which holds every position.

## Masks

For a query at position `p_q`:

- The device tier sees key `p_k` iff it holds `p_k` and `p_q - p_k < n_recent`.
- The host tier sees key `p_k` iff it is causal and NOT (the device tier holds `p_k` and `p_q - p_k < n_recent`)
  (`llama_kv_cache::set_input_attn_mask_tier`).

The host rule asks the device tier which positions it holds (a bitmap over `[p_min - n_recent, p_max]` per sequence
of the ubatch). A rule on positions alone (`p_q - p_k >= n_recent`) would lose keys after `seq_rm` + `seq_add`
(context shift): a token that left the device tier can move back inside the window. With the presence rule, the two
key sets are disjoint and their union is the causal set, whatever the cell history.

## Attention

`ggml_flash_attn_ext_lse` is the same `GGML_OP_FLASH_ATTN_EXT` (op param 5 = 1) with one more output column: row
`[o_0 .. o_{DV-1}, L]`, where `L = log sum_j exp(s_j)` over the unmasked keys and `L = -inf` if every key is
masked. The CPU backend implements it in all three FA paths: one row at a time, tiled, and split-KV decode.
`ggml_backend_dev_supports_op` refuses it on non-CPU devices until they implement it.

Per layer (`llm_graph_context::build_attn_tiered`):

```
r_d = FA_lse(q_d, K_dev,  V_dev,  mask_dev)     # [DV+1, n_head, n_tokens]
r_h = FA_lse(q_h, K_host, V_host, mask_host)
O   = O_h + sigmoid(L_d - L_h) * (O_d - O_h)    # = (e^L_d O_d + e^L_h O_h) / (e^L_d + e^L_h)
```

`L_d` is always finite, because a query sees itself in the device tier. `L_h = -inf` (no old keys yet) gives
`O = O_d`. Each tier keeps its own Hadamard rotation (present when its type is quantized): `q_d` / `q_h` are rotated
for their tier, and each `O` is rotated back before the merge.

## Precision

With the host type equal to the device type, the two tiers hold the same rows as an untiered cache, and the result
differs only by float rounding in the merge. A 4-bit host tier quantizes only the keys older than the window.

## Limits of this version

- Only models with a plain attention cache (`llama_kv_cache`): no SWA / iSWA, MLA, DSA, hybrid or recurrent
  memory. Context creation fails otherwise.
- Flash attention is required (forced on with `-fa auto`).
- No `kv_rows` (fused multi-sequence rows) in the tiered path: plain masks over each tier's cells.
- Attention sinks, `kq_b`, MLA `v_mla`, and K/V scale tensors are rejected (asserts).
- The host tier is attended in full every step. There is no page selection or sparsity, so its cost grows with the
  context. On a GPU it runs on the CPU, next to the data.

## GPU status (not run yet: compile check only)

`ggml_flash_attn_ext_lse` has no CUDA kernel. On a CUDA build the scheduler therefore runs both tier attentions on
the CPU. The device tier's K/V are then copied to the host every step. That is correct but defeats the device tier.
To finish the GPU side:

1. CUDA LSE output. The vec / tile / MMA kernels already keep `KQ_max` and `KQ_sum` per row (`dst_meta` for
   `flash_attn_combine_results`). Write `KQ_max + log(KQ_sum)` into column `DV` in the final write and in the combine
   kernel, then lift the `ggml_backend_dev_supports_op` guard for CUDA.
2. Check `test-backend-ops -o FLASH_ATTN_EXT` (the `lse=1` cases) against the CPU.
3. Check that the scheduler places the host-tier FA on the CPU (the inputs live in host buffers) and the device-tier
   FA on the GPU, and count the splits.
4. Measure decode speed at 32k / 128k with `--kv-tier-window 4096..16384` against a full device cache and against
   `--no-kv-offload`.

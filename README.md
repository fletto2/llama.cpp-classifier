# llama.cpp-classifier

This is [llama.cpp](https://github.com/ggml-org/llama.cpp), kept in sync with upstream by merges, plus these patches:

- **Per-context early exit:** a classifier and text generation can share one loaded model.
- **LoRA training:** train a LoRA adapter in C/C++ on a frozen base model, including a quantized one, on CPU or GPU, and save it as a GGUF adapter that `--lora` loads.
- **Classifier heads** on the hidden states of the loaded model: yes/no (`noul`), multiple-choice (`choice`) and ordinal (`score`) questions. `llama-classifier` extracts features and trains heads. llama-server answers with them (`POST /classify`), answers questions given in the request without a head, returns pooled hidden states (`POST /features`), scores fixed answers by log-probability (`POST /options`) and trains new heads live (`POST /classify/train`).
- **llama-server LoRA training** on the loaded model between requests (`--lora-train`, `POST /lora/train`).
- **MoE expert routing for expert caching:** a selection bias toward chosen experts and a tail skip for non-resident ones (`--moe-selection-bias`, `--moe-resident`, `--moe-tail-skip`), for any MoE architecture.
- **Residual cut, clamp and dynamic steer** (`--resid-cut`): after chosen layers, project a few directions out of the hidden state (for tokens within a threshold only), bound a direction's projection to a range, or add a steering vector gated per token by the hidden state's own projection; on any architecture, in llama-server too. E.g. to remove other languages' directions from a model, or cap a feature instead of shifting every token.
- **FFN down-projection bias** for architectures without one (`blk.N.ffn_down.bias`, used by `qwen3`): a model narrowed by removing FFN units keeps their mean output at run time.
- **Lazy MoE experts** (`--lazy-mode experts`): expert tensors are read from the file on demand, so a MoE model larger than RAM runs without thrashing the page cache.
- **PTQ1_0** (ggml type 143): PrismML's ternary type at group 128, ported from the [PrismML-Eng fork](https://github.com/PrismML-Eng/llama.cpp) with its authorship kept, so their Ternary Bonsai GGUFs load.
- **IQ3_K / IQ3_KS** (ggml types 150 / 151; 144 / 145 until 2026-11-12): the 3-bit types of ik_llama.cpp as carried by [Avalon](https://github.com/freriadoc/Avalon) (MIT), with codec, CPU, CUDA and HIP paths (no Vulkan or Metal), so Avalon's Qwen3.8-Flash-Next files load here after renumbering the types and unpacking the experts. Files written with 144 / 145 must be re-tagged.
- **Trellis-coded types** (ggml types 144-149: TQ2_T, TQK6, TQK7, TQP5, TQP6, TQP7), ported from [agentionai/llama.cpp](https://gitlab.com/agentionai-group/llama.cpp) with authorship kept, so the Qwen3.8-Flash-Next Gyro GGUFs (trellis-coded routed experts in a Hadamard-rotated basis) load. CPU (AVX2 / AVX-512) and CUDA paths, no Vulkan. See [Trellis-coded types](#trellis-coded-types).
- **CPU + integrated GPU co-processing** of Q4_0 matrix products for prompt processing on boards whose GPU shares memory with the CPU (`GGML_CPU_COPROC_VULKAN`).
- **Bolmo / Bwen byte-level models** (arch `bolmo`): conversion, quantization and `llama-bolmo` for generation and per-byte scoring.
- **KV-cache fold** (`llama-kv-fold`): per-channel key scales and a key offset written into the model, exact for attention, so a 4.5-bit K cache loses about 7–12× less.
- **Row-subset output head:** a file may store only some rows of `output.weight` plus their token ids (`output_rows`); the dropped tokens get -inf logits, so samplers work unchanged. See [Row-subset output head](#row-subset-output-head).
- **qwen4exp n-gram (PLE) table work:** a domain-cut table (kept rows plus a per-head fallback block), a hot-row layout with load warm-up and batch look-ahead (`llama-ple-hotpack`), and merged input tokens that the table reads as their pieces. See [qwen4exp PLE table](#qwen4exp-ple-table).
- **NVFP4 K/V cache and a tiered KV cache** (`-ctk nvfp4 -ctv nvfp4`; `--kv-tier-window N --kv-host-type`): recent tokens in a full-precision device tier, older ones in a low-bit host tier. See [KV cache: NVFP4 and tiers](#kv-cache-nvfp4-and-tiers).
- **GAUSS8D** (ggml type 152): a 2.5-bit vector-quantized type with its own encoder (`llama-quantize GAUSS8D`), CPU and CUDA paths; and a converter for `.basalt` packs. See [GAUSS8D and Basalt packs](#gauss8d-and-basalt-packs).
- **Per-token sparse FFN on the CPU** (`--ffn-sparse`): per-layer predictors choose the FFN units to compute for each decoded token. See [Sparse FFN](#sparse-ffn---ffn-sparse).
- **Context compaction in llama-server** (`--ctx-compact-at P --ctx-compact-to Q`, off by default): when a slot's context reaches P% of `n_ctx`, it keeps the lines that the newest prompt tokens attend to most and drops the rest, instead of shifting out the oldest text. See [Context compaction](#context-compaction---ctx-compact-).
- **Training profiler** (`LLAMA_TRAIN_PROF=1` or `2`): per-step time breakdown of `llama-finetune` and server LoRA training, and the scheduler's backend splits. See [Training profiler](#training-profiler-llama_train_prof), with the CUDA `ACC` fix and the opt-in F16 `OUT_PROD` (`GGML_CUDA_OUTPROD_F16`, 1.19x to 1.59x faster LoRA training) it led to.
- **Training checkpoints:** optimizer state saved and resumed bit-identically (`llama-finetune --save-every/--opt-state/--resume`; `save_every` and `resume` in `POST /lora/train`).
- **Old NVIDIA cards:** fp32 matrix-vector kernels and a faster dp4a emulation for GPUs without dp4a (Kepler, Maxwell, GP100), CUDA fusion on the Tesla P100, and build scripts for the Tesla K80 (CUDA 11.4, GCC 11). See [Other changes](#other-changes).
- **Smaller changes:** fixes to the server's `ngram-cache` drafter, Q8_1 input reuse and a per-fusion switch in CUDA, per-layer FFN widths for `qwen3`, BitNet input norms for `gemma3`, `llama-probe`, and a Vulkan `mul_mmq` fix. See [Other changes](#other-changes).

Everything else is unchanged upstream code. For building, models, tools and the full documentation, see the [official llama.cpp README](https://github.com/ggml-org/llama.cpp/blob/master/README.md).

## Early exit (classifier)

```c
#include "llama-ext.h"   // in src/

// n > 0: this context builds its graph only up to n trunk layers (then output_norm,
// pooling / LM head as usual). 0 = all layers (default).
void llama_set_n_layer_exit(struct llama_context * ctx, int32_t n);
```

The weights belong to `llama_model`, and a context owns only its KV cache and compute buffers. So one model can serve two contexts:

- **Generation context:** full depth, normal decoding.
- **Classifier context:** `embeddings = true`, `llama_set_n_layer_exit(ctx, L)`. Its graph stops after `L` layers and computes no LM head. That makes it much cheaper than a full forward pass.

To use it as a classifier:

1. Load the model once and create both contexts from it.
2. Read the residual after layer `L-1` (graph tensor `l_out-<L-1>`) with an eval callback (`cb_eval`), and mean-pool it over the item's tokens. You can also set `pooling_type = LLAMA_POOLING_TYPE_MEAN` and read the pooled embedding. That output passes through `output_norm`, so it is the normalised version of the same feature.
3. Train a linear head on those features (`llama-classifier`, below).
4. At run time, send items to the classifier context. The generation context's prompt prefill passes through the same layer, so a program using the C API can also classify a generation request from its own prefill at no extra cost. (llama-server's `/classify` always runs the input through the classifier context.)

The middle layers usually make the best classifier features. Pick `L` by cross-validation on your own data; `llama-classifier train` does that.

`common/classifier.h` holds the shared parts: the head file, the feature capture through `cb_eval`, and the fitting code.

## Classifier heads

A head reads the residual after `L` layers, pooled over the input (`mean`; `mean1`, the mean without the first token, whose attention-sink activation is large and content-independent; or the `last` token), and answers one question:

| type | model | answer |
|---|---|---|
| `noul` | logistic regression, `p = sigmoid(w·x + b)` | `{"type": "noul", "noul": 0.97}` |
| `choice` | softmax over K options, `softmax(W x + b)` | `{"type": "choice", "choice": "b", "confidence": 0.8, "probabilities": {"a": 0.1, "b": 0.8, "c": 0.1}}` |
| `score` | proportional odds over K ordered levels, `P(y ≤ k) = sigmoid(θ_k − w·x)` | `{"type": "score", "score": 2.4, "level": 2, "label": "high", "confidence": 0.6, "legend": {"0": "none", ...}, "probabilities": {"0": 0.02, ...}}` |

`score` is the expected level, `Σ k·p_k` (a float); `level` is the most likely level (an integer) and `label` its description, for callers that need a whole level. `confidence` is the probability of the most likely option or level. Every answer also carries the head's `version` when the head file has one.

**Head file** (GGUF, `general.type = classifier`):
- `classifier.layer` (u32): L
- `classifier.question_id` (str)
- `classifier.type`: `noul` | `choice` | `score` (default `noul`)
- `classifier.pooling`: `mean` | `mean1` | `last` (default `mean`)
- `classifier.options` ([str]): the option ids (`choice`) or level descriptions (`score`)
- `classifier.weight` F32 [n_embd, n_out] (n_out = K for `choice`, else 1)
- `classifier.bias` F32: [1] (`noul`), [K] (`choice`) or the K−1 non-decreasing thresholds θ (`score`)
- `classifier.version` (str, optional): an id for this fit, returned with every answer (default from `llama-classifier train`: `<question>-<UTC time>-<data hash>`; live training: `<question>-live-<UTC time>`)
- `classifier.model` (str, optional): the model the head was fitted on (description, parameter count, file size); llama-server and `llama-classifier eval` warn when a head is used with a different model or quantization
- `classifier.info.*` (str): training settings and cross-validated metrics, written by the trainers (`train` also writes `data_fnv1a`, the hash of the training file, and `prompt_hash` when given)

**Training** minimises the mean log-loss plus `‖w‖² / (2·C·n)`, on standardised features, with L-BFGS. That is the same objective as scikit-learn's `LogisticRegression(C)`; the stored weights are for raw features. On a 579-item, 4096-dimensional set it matches scikit-learn's probabilities within 2e-4, for `noul` and for `choice` (multinomial). `--balanced` weights the classes by inverse frequency.

```sh
# data: one JSON object per line, {"text": "...", "label": ...} or {"tokens": [...], "label": ...}
# labels: true/false (noul), an option id (choice), a level name or index 0..K-1 (score)
llama-classifier train -m model.gguf --data train.jsonl --type choice --question-id topic --out topic.gguf \
    [--options a,b,c] [--layers auto|L,L,..] [--pooling auto|mean|last|mean1] [--C 0.01,0.1,1] [--folds 5] [--balanced] \
    [--version ID] [--prompt-hash STR] [--grid-out grid.tsv]
llama-classifier eval     -m model.gguf --head topic.gguf --data test.jsonl [--predictions out.jsonl]
llama-classifier features -m model.gguf --data data.jsonl --layers 12,18 --out feats    # raw f32 matrices + labels
llama-classifier fit      --features feats.L18.mean.f32 --labels feats.labels.txt --layer 18 --type noul --out head.gguf
```

`train` extracts the features of every candidate layer and all three poolings in one pass. It cross-validates every layer × pooling × C setting (stratified k-fold), picks the one with the lowest held-out log-loss, and refits it on all items. `--layers auto` tries about 12 layers spread over the depth.

**One layer for several heads.** Heads that read the same layer share one early-exit context in llama-server; heads on different layers each need their own (KV and compute buffers). To keep several heads on one layer, train each with `--grid-out`, then `llama-classifier pick-layer --grids a.tsv,b.tsv,..` prints, per layer, each head's best held-out log-loss and their sum, and picks the layer with the lowest sum; retrain each head with `--layers <that layer>`.

## LoRA training

```sh
llama-finetune -m base.gguf -f train.txt -c 256 -b 256 -ub 256 \
    --lora-rank 8 --lora-alpha 16 [--lora-targets attn_q,attn_v] -lr 1e-4 -epochs 1 -o adapter.gguf
llama-cli -m base.gguf --lora adapter.gguf      # or llama-server --lora, llama-export-lora to merge
```

- **What gets adapted:** `--lora-rank` trains a new adapter on the attention and FFN matrices of every layer, with the base model frozen. The base can be F32 or quantized (tested: F32 and Q4_K_M), on CPU or GPU. On the GPU, quantized weights are dequantized for the backward pass.
- **Initialisation:** as PEFT does it. A is uniform in ±1/sqrt(n_in) and B = 0, so the adapter starts as a no-op. The output is scaled by alpha / rank.
- **API** (`src/llama-ext.h`):
  - `llama_adapter_lora_init_trainable()` creates the adapter.
  - `llama_set_adapters_lora()` attaches it to a context.
  - `llama_opt_init()` with `llama_opt_param_filter_lora` sets up training of only the adapter.
  - `llama_opt_epoch()` trains, and `llama_adapter_lora_save()` writes the adapter.
- **Checked against PyTorch** (Qwen2.5-0.5B in F32, same initial adapter, same 256-token windows, same optimizer):
  - With SGD, the adapter weights after two steps agree to 0.2%.
  - With AdamW, the losses agree to about 1e-4 for the first 20 steps. After that, ordinary float32 differences grow, as they also do between two PyTorch runs started 1e-6 apart.

- **Example result:** Qwen2.5-0.5B Q4_K_M base, 8k tokens of synthetic disassembly, rank 8, 1 epoch, lr 2e-4. Perplexity on held-out text from the same source fell from 6.60 to 5.43. With 2 epochs at lr 1e-3 it overfits (held-out 9.26).

It also fixes two problems in upstream training code:

- **ggml-opt (correctness):** with dynamic graphs, which `llama_opt_epoch` uses, the gradients were never reset between optimizer steps, so every step applied the sum of all gradients so far. This affected full fine-tuning too.
- **CPU `OUT_PROD` with quantized weights (speed):** each weight row was dequantized once per token. Doing it once per row and thread gives a 5.6× faster training step on a Q4_K_M base, with bit-identical results.

**Limits:**
- There's no backward pass for flash attention (it's switched off during training), for `MUL_MAT_ID` (no MoE), or for the Gated DeltaNet / SSM ops.
- The GELU family has a backward pass in this fork: GELU (tanh form), GELU-erf and GELU-quick, plus their split GEGLU forms, built from existing ops (erf via the Abramowitz–Stegun approximation, error 1.5e-7), so Gemma-family models train. Gemma 3 270M F32 matches PyTorch within 2e-4 in loss and 0.3% in the trained weights after two SGD steps, on CPU and GPU.
- Training needs `n_ubatch == n_ctx`, or the K and V projections get no gradient.

## llama-server

```sh
llama-server -m model.gguf --classifier head.gguf --lora-train
```

### Classifier

```sh
llama-server -m model.gguf --classifier topic.gguf [--classifier h2.gguf] [--features] [--classifier-train [--classifier-dir DIR]]
```

Heads that read the same layer share one early-exit context on the loaded model.

**Memory:** each distinct layer costs one context of `--classifier-ctx` tokens (default 4096), and so does `--features`. Its KV cache covers all layers, because early exit doesn't shrink it. Its compute buffer is sized by `--classifier-ubatch` (default 512 tokens), not by the longest input: the pooled features are accumulated over compute steps, so an input or a batch longer than that is processed in several steps with the same answers. On Qwen3-8B at `--classifier-ctx 4096` the buffer is 341 MiB at the default against 2,726 MiB with one step per input. Lower `--classifier-ctx` when inputs are short; raise `--classifier-ubatch` only if long inputs need fewer steps and the memory is there.

**`POST /classify`** with `{"input": "text"}`, a token array, or an array of either. One answer per head:

```json
{"model": "...", "answers": {"relevant": {"type": "noul", "noul": 0.97}, "topic": {"type": "choice", ...}}, "usage": {"input_tokens": 35, "output_tokens": 0}}
```

An array of inputs returns an array of these objects, in input order. The inputs are decoded together, one sequence each, in batches of up to 64 inputs whose tokens fit `--classifier-ctx` together; on Qwen3-8B (CPU) 24 short inputs take 1.7× less time than one request each. Hybrid and recurrent models (e.g. Qwen3.5) still decode the inputs one by one. Requests from different callers are batched too: when the server takes a `/classify` request for the heads, it also takes the other head-only `/classify` requests already waiting and decodes their inputs together (up to 64 inputs that fit `--classifier-ctx`), so callers that send one input per request still get batches (16 concurrent single-input requests on Qwen3-8B, CPU: 1.7× faster than one after another). Answers match the one-by-one ones up to the float noise of a different batch shape.

**Span pooling** (a term in the request): a head with pooling `span` reads the mean over the tokens of a term in the input, widened by `classifier.span_window` tokens on each side (default 2), instead of the whole input: for questions about one mention (how central a name is to an article) that a whole-input mean washes out. `/classify` takes `"term"`, one string for every input or one per input; the term is found case-insensitively in the decoded input, and a span head answers with `span_tokens` (0 = the term was not found and the head used the `mean1` pooling instead). Train such heads with `llama-classifier train` on JSONL items that carry `"term"` (`--pooling span`, `--span-window N`, or `auto`, which then also tries `span`). Heads with other poolings answer in the same request, so one pass gives a whole-article head (e.g. sentiment) and a mention head (e.g. relevance). Live training takes them too: `"term"` per `data` item, `"pooling": "span"` (or `auto`, which adds `span` when items have terms) and `"span_window"`.

**Questions in the request** (`--features`): `/classify` answers questions given in the request, with no trained head. The input and the answers are pooled at one layer and compared by cosine similarity. It runs in the classifier's own contexts and does not touch the generation slots.

A question is either:
- `{"type": "noul", "true": <answer>, "false": <answer>}`
- `{"type": "choice", "options": {"<name>": <answer>, ...}}`

An answer is a description (a string) or example texts (an array of strings; their pooled vectors are averaged). Examples work much better than descriptions on fine decisions.

```json
{"input": ["text 1", "text 2"],
 "questions": {"keep": {"type": "noul",
                        "true":  ["example kept 1", "example kept 2"],
                        "false": ["example dropped 1", "example dropped 2"]}},
 "questions_only": true}
```

Each answer has `noul` (or `choice` and `probabilities`), the raw `similarity` per answer and `"method": "similarity"`.

Request fields:

| field | values | default | what it does |
|---|---|---|---|
| `layer` | 0..n_layer | 2/3 of the depth | the layer read; 0 is the fast mode, see below |
| `pooling` | `mean1`, `mean`, `last`; at layer 0 `idf`, `mean` | `mean1`; at layer 0 `idf` | how the tokens are pooled (`mean1` skips the first token) |
| `template` | `echo`, `prompteol`, `none` | `echo` | how the text is presented, see below |
| `unlabeled` | array of texts, or `"inputs"` | none | removes the main shared direction, see below |
| `attention` | `causal`, `bidirectional` | `causal` | attention mask, see below |
| `temperature` | > 0 | 0.05 | softmax over the similarities |
| `questions_only` | bool | false | skip loaded heads |

Templates:
- `echo`: the model reads `Rewrite the following paragraph: <text>\nThe rewritten paragraph: <text>` and the mean is taken over the second copy only. Every token there has already seen the whole text. Costs twice the tokens.
- `prompteol`: the model reads `This sentence: "<text>" means in one word: "`. With `"pooling": "last"` the final token is read, with `mean` the text.
- `none`: the text as is.

`unlabeled`: give 50–100 texts of the same kind as the inputs, or `"inputs"` to use all inputs of the request. Their top principal direction is removed from inputs and answers before the cosine. Texts of another kind do not work.

Fast mode, `"layer": 0`: no forward pass. Each text (input, description or example) is the average of its tokens' input embedding rows, weighted by log(N / document frequency) over all texts of the request (`idf`), or unweighted (`mean`). It needs no classifier context: start the server with `--classifier-fast` (or any other classifier option). All inputs of a request are answered together, so the weights count every input; `template` and `attention` do not apply. With a handful of examples per answer it can match the hidden-state questions on a fine decision; with descriptions only, or where word order decides, read a layer instead.

`attention: "bidirectional"`: every token sees the whole input, as in an encoder. The model was trained causally, so this usually costs some accuracy; it is there to try. Each input must fit in `--classifier-ubatch` tokens. Trained heads always run causally.

`/features` takes `template` and `attention` too (default `none` and `causal`). Span pooling cannot be combined with a template.

**`POST /options`** (`--options`): the model's own choice among a few fixed answers, with no head and no training. The body: `prompt` (a string), `options` (2–32 strings), `separator` (default a space). Each option is scored by the summed log-probability of its tokens after the prompt (the same scoring as an option log-prob multiple-choice test); the prompt is decoded once and shared by the options, each option in its own sequence. The response: per option `logprob`, `n_tokens` and `probability` (softmax over the options), plus `best`, `confidence` and `prompt_tokens`. It runs the full model depth in its own context of `--classifier-ctx` tokens, separate from the generation slots.

**`POST /features`** (`--features`): pooled hidden states, for training heads elsewhere. The body: `input` as above, `layers` (a number or an array, 1..n_layer, default the last layer), `pooling` (`"mean"`, `"last"` or both, default both). The response: `{"model": ..., "n_tokens": 35, "features": {"18": {"mean": [...], "last": [...]}}}`. The context computes only up to the deepest requested layer. An array of inputs is decoded in batches like `/classify` (one sequence per input) and returns an array in input order.

**`POST /classify/train`** (`--classifier-train`, which also turns on `--features`): fits a head on labelled inputs and adds it to `/classify` at once. A head with the same `question_id` is replaced. The body:
- `question_id`: letters, digits, `_`, `-`, `.`
- `type`: `noul` (default), `choice` or `score`; `options` as in `llama-classifier` (required for `score`)
- `data`: `[{"input": text or tokens, "label": ...}, ...]`; inputs longer than `--classifier-ctx` are cut
- `layers` (`"auto"` or numbers), `pooling` (`auto`, `mean`, `last`), `C` (a number or an array, default 0.01, 0.1, 1), `folds` (5), `seed`, `balanced`
- `save`: write `<question_id>.gguf` to `--classifier-dir`

The response has the chosen `layer`, `pooling` and `C`, the cross-validated metrics (`cv`: log-loss, accuracy, AUC for `noul`, MAE for `score`), one line per tried setting (`grid`), the saved path and the list of heads. The features are computed in the server loop one input at a time, so other requests are served in between; the cross-validation and the fit run on the HTTP thread. The result is identical to `llama-classifier train` on the same data and settings.

These endpoints also work on a native decision model; its own decision endpoint gives the same answers with them turned on.

### LoRA training

`POST /lora/train` starts a job on the loaded model. The body fields:
- `text` or `tokens`
- `rank`, `alpha` (default 2·rank, unlike `llama-finetune`, where the default is rank), `lr`, `epochs`, `n_ctx` (a multiple of 256), `targets`, `name`, `seed`
- `file`: a plain file name inside `--lora-train-dir` (default `<temp dir>/llama-lora-train`)
- `register`: `false` saves the adapter without adding it to the server
- `priority`:
  - `idle` (default): train only while no request is being processed
  - `shared`: also train between decode rounds

Training runs in its own context, one optimizer step per server-loop iteration.

**When the job finishes:**
- The adapter is saved to the training dir. A registered adapter is reloaded from that file after the server sleeps, so keep the file.
- It is added to `/lora-adapters` with scale 0. A request uses it with `"lora": [{"id": <adapter_id>, "scale": 1}]`.

`GET /lora/train` lists the jobs (step, losses, adapter id). `POST /lora/train/cancel` with `{"id": n}` cancels one.

Per-job limits, checked before a job starts: `--lora-train-max-steps` (optimizer steps, windows × epochs, default 10000), `--lora-train-max-rank` (128), `--lora-train-max-ctx` (training `n_ctx`, 4096) and `--lora-train-max-tokens` (training data per request, 4194304).

With `--lora-train`, weight repacking is turned off.

Recurrent, hybrid (SSM / DeltaNet), MoE and diffusion models are rejected: some of their ops have no backward pass.

The training context (F32 KV cache, AdamW state, the backward graph) needs memory on top of the served model.

## CPU + GPU co-processing (`GGML_CPU_COPROC_VULKAN`)

On a board whose integrated GPU shares memory with the CPU, the GPU can compute part of each prompt-sized Q4_0 matrix product while the CPU threads compute the rest. Decode is bound by memory bandwidth, which the two share, so only prompt processing gains.

- Build the CPU backend with `-DGGML_CPU_COPROC_VULKAN=ON` (needs the Vulkan loader and headers, `glslc`, and the CPU repack path, which is on by default). It works without the Vulkan backend.
- `GGML_CPU_COPROC=<fraction>` turns it on: the starting share of each Q4_0 weight's rows (in blocks of 128) that the GPU computes. When the repack buffer loads the weights, up to `GGML_CPU_COPROC_MAX` of the rows (default: the share + 0.15) are also copied into GPU buffers.
- The share adapts per weight: one block more when the GPU finished before the CPU, one block fewer when the CPU waited more than 3% of the product's time. This follows the CPU's speed as it throttles. `GGML_CPU_COPROC_ADAPT=0` keeps the share fixed.
- `GGML_CPU_COPROC_MIN_N` (default 32): only products with at least this many tokens use the GPU. `GGML_CPU_COPROC_DEVICE` picks the Vulkan device. `GGML_CPU_COPROC_STATS=1` prints timing totals at exit.
- The GPU kernel (`ggml/src/ggml-cpu/coproc-q4_0.comp`) uses the packed int8 dot product (Vulkan 1.3 `shaderIntegerDotProduct`) on Q4_0 weights and Q8_1 activations.

Measured with Qwen3-1.7B Q4_0, 4 threads, prompt 512 tokens, on a 4-core single-board computer whose integrated GPU uses the Mesa v3dv driver, no fan: 92.0 tok/s on the CPU alone, 104.5 tok/s with `GGML_CPU_COPROC=0.3` (+13.5%); perplexity unchanged within its error. That driver needs a fix to run compute workgroups concurrently: Mesa leaves the dispatch's maximum supergroup ID at 0, so its workgroups run one at a time and the GPU is about 4x slower.


## Bolmo / Bwen byte-level models (arch `bolmo`)

[Bolmo](https://huggingface.co/allenai/Bolmo-1B) and Bwen (Minixhofer et al., Nature 2026) turn a subword LLM into a byte-level one. The subword transformer becomes the "global" model over patches. Around it: a one-layer mLSTM encoder over bytes (byte embedding plus the embedding of the longest subword ending at each byte), a boundary predictor with one byte of lookahead, last-byte pooling into patches, and a four-layer mLSTM decoder with a 520-way head (byte, or byte with a fused patch boundary).

- `convert_hf_to_gguf.py` converts `BolmoForCausalLM` checkpoints (OLMo 2 global blocks for Bolmo-1B/7B, Qwen 3 / Llama 3 pre-norm blocks for Bwen-8B). It needs the source subword tokenizer (`original_identifier` in the config) to store the suffix table; `BOLMO_SUBWORD_TOKENIZER=<path>` points to a local copy. `llama-quantize` works as usual.
- `llama_decode` on a bolmo context runs only the global transformer: the batch carries patch embeddings, and the context returns the decoder's normalised input per patch as embeddings (`embeddings = true`, pooling none).
- `include/llama-bolmo.h` runs the whole model: `llama_bolmo_prefill` / `llama_bolmo_step` follow `BolmoForCausalLM.generate()` (the prompt's last byte is force-decoded to decide whether it ends a patch; the global model steps only when a byte ends a patch), and `llama_bolmo_score` is the teacher-forced forward.
- `llama-bolmo -m model.gguf -p "..." [-n N] [--temp T] [--show-patches]` generates; `--score-file text.txt` prints the per-byte NLL (marginalised over the boundary flag) as bits/byte; `--dump-logits` writes the teacher-forced logits and boundaries; `--mcq items.tsv out.tsv` scores multiple-choice options byte by byte, as generation would see them (`--mcq-tf`: teacher-forced, with the predictor's one byte of lookahead; `--mcq-exact`: summed over both boundary choices at every byte, which the other two bracket). `llama_bolmo_snapshot_take/restore` save and restore the sequence state for such searches.
- `llama-bolmo --server [--host H] [--port P]`: `POST /v1/completions` (prompt, max_tokens in bytes, temperature, seed, stop strings), `POST /score` (bits/byte of a text) and `GET /health`, one request at a time.
- The mLSTM cell is built from standard ggml ops, so it runs on any backend: the parallel form for a prompt, the recurrent step for generation. It drops the kernels' max-stabiliser, which is safe in float32 because the gates are soft-capped (input gate at most e^15, forget gate at most 1). One sequence at a time.

Checked against the Hugging Face implementation (transformers 4.57.3, xlstm 2.0.4, CPU fp32) on four prompts (English, x86 assembly, Python): Bolmo-1B F32 and Bwen-8B F16 GGUFs give the same patch boundaries, a 520-way softmax within KL 4e-6 at every byte (2.4e-5 with CUDA), and byte-identical greedy generations (51 to 91 bytes). Bolmo-1B Q8_0 on an RTX 5090: 660 bytes/s greedy generation.

## KV-cache fold (`llama-kv-fold`)

A quantized K cache loses most of its accuracy to a few key channels that are much larger than the rest, and to the
keys' common offset. The fold removes both without changing attention: for each attention layer, key head and channel,

- the key is stored as `(k - shift) / fold`, after RoPE
- the queries of that key head are multiplied by `fold`

`q.k` then changes only by `q.shift`, which is the same for every key of a query and cancels in the softmax, and `fold`
is equal within each RoPE pair, so it commutes with RoPE. With an F16 cache the folded model gives the same logits as
the original (KL 0.00000 on the test below).

`llama-kv-fold` calibrates the two tensors on a text and writes a copy of the model that carries them:

```sh
llama-kv-fold -m model.gguf -f calib.txt -o model-kvfold.gguf [-c 512] [--chunks 64] [--alpha 0.5] [--no-shift] [-t N]
```

`shift` is the mean key after RoPE, `fold` = rms_k^alpha / rms_q^(1-alpha) per channel, averaged within each RoPE pair;
the first token of each chunk (the attention sink) is left out. The tensors (`blk.N.attn_k_fold`, `blk.N.attn_k_shift`,
F32 `[n_embd_head_k, n_head_kv]`) are optional and loaded for any architecture; a model without them runs as before.
Use the folded model with a quantized cache as usual (`-ctk q4_0 -ctv q4_0`, `-ctk iq4_nl -ctv iq4_nl`). llama.cpp's
own Hadamard rotation of quantized caches stays on; the fold is applied before it.

Qwen3-1.7B F16, 512-token chunks of a held-out text, KL to the F16 model with an F16 cache, CPU, calibration on 32k
tokens of a disjoint text:

| K / V cache | bits per value | model | mean KL | same top token |
|---|---:|---|---:|---:|
| q4_0 / q4_0 | 4.5 | original | 0.244 | 84.2% |
| q4_0 / q4_0 | 4.5 | fold only (`--no-shift`) | 0.050 | 93.1% |
| q4_0 / q4_0 | 4.5 | fold + shift | 0.033 | 94.3% |
| iq4_nl / iq4_nl | 4.5 | original | 0.315 | 81.9% |
| iq4_nl / iq4_nl | 4.5 | fold + shift | 0.025 | 94.9% |
| q4_0 / q8_0 | 4.5 / 8.5 | original | 0.237 | 84.6% |
| q4_0 / q8_0 | 4.5 / 8.5 | fold + shift | 0.028 | 94.8% |
| q5_0 / q4_0 | 5.5 / 4.5 | original | 0.045 | 93.6% |
| q5_0 / q4_0 | 5.5 / 4.5 | fold + shift | 0.012 | 96.5% |
| q5_0 / q5_0 | 5.5 | original | 0.043 | 93.8% |


## MoE expert routing for expert caching

When only some experts fit in fast memory (VRAM, or RAM for a model larger than RAM), these options steer the router
toward them. Both work on any MoE architecture and are ignored, with a warning, on dense models.

- `--moe-selection-bias FILE`: a raw float32 file of `n_layer × n_expert` values, added to the router probabilities
  for choosing the experts only; the weights of the chosen experts are unchanged. It adds to a model's own selection
  bias when it has one. A file with a positive value on a set of experts and 0 elsewhere favours that set; a file
  that keeps only a set (large negative values elsewhere) comes close to a copy of the model pruned to it (per-token
  KL 0.009 between the two on a 512-expert model).
- `--moe-resident FILE --moe-tail-skip N`: of the experts a token selects, those at rank ≥ N (0-based) that are not
  resident (value ≤ 0 in the file) get weight 0. The other weights are not renormalised.

## Residual cut (`--resid-cut`)

```c
// after layer il: a = U^T (h - mu); h -= U (a * (|a| < thr)), U = k orthonormal directions of n_embd
int32_t llama_set_resid_cut(struct llama_context * ctx, int32_t il, const float * U, const float * mu,
                            const float * thr, int32_t n_embd, int32_t k);   // U = NULL clears all layers
```

`--resid-cut FILE` reads a GGUF of F32 tensors `rcut.U.<il>` (`[k, n_embd]`), `rcut.mu.<il>` (`[n_embd]`) and
`rcut.thr.<il>` (`[k]`) for any set of layers. The component along the directions, centred on `mu`, is removed from
every token whose coordinate lies within `thr`; tokens further out keep it, and a very large `thr` gives a plain
centred projection. An optional `rcut.thr0.<il>` (`[k]`, `llama_set_resid_cut_first`) is the threshold for tokens at
sequence position 0, the attention sink, which often must stay untouched along most directions. The cut is applied where control vectors are added (after each layer's residual), so every
architecture has it, on CPU and GPU.

Example: twelve directions (each script's mean hidden state minus the English mean) at blocks 27 and 28 of
Qwen3-8B-Base with a threshold of 20 standard deviations of English, which spares only the attention-sink token:
perplexity on Chinese and Russian text rises from 6.6 / 22.6 to about 380,000 (Chinese to 4 million when the sink is
projected along the Chinese and Japanese directions only, with `rcut.thr0`), on English news from 14.03 to 14.41,
the Greek and Russian prompts are answered in English, and the result matches the same hook in PyTorch.

### Clamp and dynamic steer

The same GGUF may carry two more edits per layer, applied after the threshold cut, in any combination:

- **Clamp** (`llama_set_resid_clamp`; tensors `rcut.cU.<il>` `[k, n_embd]`, `rcut.cmu.<il>`, `rcut.cmin.<il>` /
  `rcut.cmax.<il>` `[k]`, `rcut.cstr.<il>`): each direction's centred projection a = cUᵀ(h − cmu) is bounded to
  [cmin, cmax] and the bounded part written back, h += cU((clamp(a, cmin, cmax) − a)·cstr). It caps a feature where
  it is strong and leaves tokens inside the range unchanged; cmin = cmax = 0 is a full centred projection.
- **Dynamic steer** (`llama_set_resid_dyn`; tensors `rcut.probe.<il>`, `rcut.steer.<il>` `[n_embd]`,
  `rcut.sharp.<il>`, `rcut.sthr.<il>`): h += sigmoid(sharp·(probe·h − sthr))·steer, a steering vector applied only
  to tokens whose own projection on the probe passes the threshold, inside the graph.

Checked on Qwen3-1.7B (CPU) by exact perplexity equivalences: clamp(0, 0) = full projection = cut with an infinite
threshold; a clamp range that contains every token = no edit; a gate near 1 with v = a gate of 0.5 with 2v; a gate
near 0 = no edit.

## Lazy MoE experts (`--lazy-mode experts`)

`--lazy-mode experts` maps every MoE expert tensor and reads it from the file on demand, with the kernel's normal
readahead. With `--load-mode none` the other weights are read into RAM at load, so the page cache holds only experts.
Lazily read experts are not repacked, so the CPU runs them as with `--no-repack` (KL 0.000001 against a `--no-repack`
reference).

A 501B MoE model of 134 GB on a machine with 125 GB of RAM, experts on the CPU: 3.6 s per token, against 31.6 s and a
39-minute load with the default mmap, which thrashes.

## PTQ1_0 ternary type

`PTQ1_0` (ggml type 143) is PrismML's ternary format at group 128, ported from the
[PrismML-Eng fork](https://github.com/PrismML-Eng/llama.cpp) with the original authors kept on the commits, so its
Ternary Bonsai GGUFs load here. Ported: the codec and the generic CPU dot product, x86 SSE2/SSSE3, ARM NEON + i8mm,
CUDA dequantization and matrix-vector products. Not ported: `PQ2_0` (type 142), Metal and Vulkan.

Ternary-Bonsai-2-2B perplexity: 31.82 on CPU and 31.97 on CUDA, against 31.79 / 31.84 for its `Q2_0` file. On CUDA,
prompt batches run about 5× slower than `Q2_0`, which has the quantized matrix-matrix kernels that `PTQ1_0` lacks here.

## Trellis-coded types

Six ggml types from [agentionai/llama.cpp](https://gitlab.com/agentionai-group/llama.cpp), ported with the original
authors on the commits: `TQ2_T` (144, 2.125 bits per weight, group 128), `TQK6` / `TQK7` (145 / 146, 1.625 / 1.875),
and `TQP5` / `TQP6` / `TQP7` (147-149). They store weights as paths through a trellis whose states decode to values
through a codebook, which is what the Qwen3.8-Flash-Next Gyro GGUFs use for their routed experts. Ported: codecs,
CPU dot products (AVX2 / AVX-512), CUDA dequantization, `get_rows`, matrix-vector and matrix-matrix products; the
`agention.trellis.state_bits` key is checked at load (15-bit states). Not ported: Vulkan kernels. The CPU quantizer
is the source fork's greedy placeholder, so usable files come from an offline encoder; `llama-quantize` does not
offer these types. The qwen4exp architecture is listed for Hadamard-rotation verification, and a PLE table given with
`--ple` must match the model's keys and shape. To make room, IQ3_K / IQ3_KS moved from 144 / 145 to 150 / 151.

CUDA switches for A/B tests: `GGML_CUDA_TQ_MMQ=0` sends trellis matrix-matrix products to dequantization + BLAS instead
of MMQ; `GGML_CUDA_TQ_MMVQ_ROWS=0` turns off the small-K matrix-vector configuration that Turing and newer use for these
types when the row count divides evenly.

Also from that fork and from [halo-box/strix-llama.cpp](https://github.com/halo-box/strix-llama.cpp): freed KV-cache
cells are zeroed (after in-flight graphs finish), and the CUDA `MUL_MAT_ID` fallback counts on the host.

## DSpine drafter (Qwen3.8-27B)

Tencent's DSpine (`tencent/Qwen3.8-27B-DSpine-b16`, arXiv 2609.36173) is a 5-layer block drafter that proposes 15
tokens per step and passes each position's predicted predecessor through every layer. The support is AjHomelab's
`dspine` branch of `Ajay9o9/llama.cpp`: a DFlash variant detected by its `dspine_codebook` tensor, with the bridge write
after every layer (`src/models/dspine.cpp`) and the last-write refinement packed as the DFlash2 selector lattice, so the
existing DFlash2 driver picks the chain.

```
python convert_hf_to_gguf.py Qwen3.8-27B-DSpine-b16 --target-model-dir Qwen3.8-27B --outtype bf16 --outfile dspine-bf16.gguf
llama-server -m Qwen3.8-27B-Q8_0.gguf -md dspine-Q4_K_M.gguf --spec-type draft-dflash --spec-draft-n-max 15 --jinja
```

`--target-model-dir` needs only the target's `config.json` and tokenizer. On a loaded desktop CPU (Q8_0 target,
temperature 0) the output matched the run without a draft exactly. A code prompt accepted 66% of drafted tokens
(10.9 tokens per verify, 3.2x; the Q4_K_M drafter 53%, 2.6x). Prose accepted 13% and ran slightly slower on the CPU,
where checking 16 tokens costs real compute. GPU speed is not measured here.

## Row-subset output head

A GGUF may hold only K rows of `output.weight` together with an `output_rows` tensor (I64) listing their token ids. The
loader builds a K-row head, and the logits of those K rows are scattered into the full vocabulary with -inf everywhere
else, so samplers, the logits buffer and backend sampling see the usual vocabulary size. The input token table stays
whole. It works for any architecture whose head is `output.weight`. Use it to drop output rows a model never needs to
produce (e.g. scripts outside the target languages) and save their memory and compute.

## qwen4exp PLE table

The `qwen4exp` n-gram embedding table (PLE) is the largest tensor of those models and is read a few rows per token.
The fork adds three things to it:

- **Domain cut:** optional keys `qwen4exp.ple.cut_rows` (sorted kept row ids) and `qwen4exp.ple.cut_fallback_vocab` (V).
  The table then holds the kept rows followed by one block of V rows per head; a lookup whose row was dropped reads
  its head's row for the last token. Lookups use a bucket index built at load.
- **Hot-row layout:** `llama-ple-hotpack IN.gguf COUNTS.npy OUT.gguf` stores the kept rows most-used first and writes
  `qwen4exp.ple.cut_pos`. With that key the loader reads the first 600 MiB of the table ahead
  (`LLAMA_ARG_PLE_WARM`, in MiB), and a batch of several ubatches has all its table rows hinted to the OS before the
  first one runs. On a cold start this took first-request decode from 26-29 to 68-76 tok/s on our 35B cut.
- **Merged input tokens:** a map from a token id to the run of ordinary tokens (pieces) it stands for, given as keys
  `<arch>.ple.merge_tokens` / `merge_offsets` / `merge_pieces` or as a text file in `LLAMA_PLE_MERGE_MAP` (one
  `merged piece piece ...` line per token). The tokenizer replaces piece runs with merged ids (longest first), the
  table is hashed and its convolution fed on the piece stream so it sees the same n-grams as the unmerged text, and
  merged ids get -inf logits (input only). Without a map nothing changes. This shortens agent contexts (about 8% on
  our logs), but the model still loses some accuracy on the merged text unless its embedding rows are trained.

## KV cache: NVFP4 and tiers

- `-ctk nvfp4 -ctv nvfp4`: K/V cache in NVFP4 (CPU and CUDA), with no attention Hadamard rotation for this type (the
  rotation spread Qwen's outlier channels into every 16-value block). Qwen3-1.7B at context 2048, KL divergence against
  an f16 cache: nvfp4 0.158, q4_0 0.270.
- Tiered KV cache (`--kv-tier-window N --kv-host-type[-k|-v] TYPE`): the last N tokens stay in a device tier, older
  ones move to a host tier of another type, and attention combines the two with `ggml_flash_attn_ext_lse`. Qwen3-1.7B
  at context 8192, window 1024, 4-bit host tier: KL 0.033 against 0.252 for a full q4_0 cache. There is no CUDA LSE
  kernel yet, so on GPU builds the tier's attention runs on the CPU. Design: `docs/kv-tier.md`.

## GAUSS8D and Basalt packs

- `GGML_TYPE_GAUSS8D` (152): vector quantization in groups of 64 at 2.5 bits per weight with a codebook bank
  (`gauss8d.codebook_bank`). CPU dequantization and AVX2 dot product, CUDA dequantization (matrix products through
  cuBLAS), an imatrix-weighted encoder (`llama-quantize GAUSS8D`) and `convert_g8d_to_gguf.py` for published `.g8d`
  v1.1 files. Bit-exact against the format's reference implementation.
- `.basalt` packs (v2 / v3) convert to GGUF: NVFP4 experts map one to one onto `block_nvfp4`, int8 to Q8_0 plus a
  per-row scale, F8_E4M3 and IQ4_NL as is, and the int4 engram table is imported as the model's PLE table.

## Sparse FFN (`--ffn-sparse`)

`--ffn-sparse FILE` loads small per-layer predictors (`fsp.w1/b1/w2/b2.<il>`) and transposed down projections. For
decode batches (up to `--ffn-sparse-max-tokens`) two CPU ops compute only the FFN units the predictor ranks highest
(`--ffn-sparse-keep` fraction, from layer `--ffn-sparse-from`). With keep 1.0 the output equals the dense graph.
Qwen3-1.7B-Base F16, keep 0.5 from layer 20: perplexity x1.011. Needs gate / up weights in CPU memory
(`--no-repack`) and no weight scales or down bias. Also supports gated-ReLU Qwen3 files.

## Context compaction (`--ctx-compact-*`)

Off by default; with the options unset, output is token-identical to a build without them. When a slot's context
reaches `--ctx-compact-at P` percent of `n_ctx`, the server scores every earlier token by the attention it receives from
the last `--ctx-compact-window W` prompt tokens (default 32), summed over heads and full-attention layers, and keeps the
highest-scoring units by score per token until `--ctx-compact-to Q` percent of `n_ctx` is filled. The weights are
recomputed for the window queries only, so flash attention stays on. It replaces context shift for the slot.

- Units (`--ctx-compact-unit`): `line` (default; lines longer than 16 tokens are split into 16-token chunks), `word`
  or `chunk:N`. Units are never split, and role markers are never dropped.
- Always kept: the first token, the system message and tool definitions (found through the chat template's message
  delimiters), the last `--ctx-compact-keep-turns` turns (default 2) and the window.
- `--ctx-compact-rank density|sum|recent`: score per token (default), plain sum, or drop-oldest for comparisons.
- The kept text is re-prefilled; the unchanged prefix comes from the prompt cache. A prompt longer than `n_ctx` is
  scored in chunks.
- Clients that resend the whole history every turn: a map from the original prefix to its compacted tokens
  (`--ctx-compact-map`, on by default) keeps the prefix cache hitting. With the map, each compaction is final: a span
  dropped against an unrelated window does not come back when a later question needs it. `--no-ctx-compact-map`
  re-scores the full history every turn (about 4× the decoded tokens in our test).
- Response `timings` report `compact_n`, `compact_dropped`, `compact_decoded_n` and `compact_mapped_n` when a
  compaction or a map hit happened; `--ctx-compact-log FILE` writes the kept and dropped spans with their scores as
  JSON lines.
- Turned off with a warning for multimodal models, speculative decoding, recurrent and hybrid memory, and
  sliding-window caches without `--swa-full`.

Test (CPU, Qwen3-0.6B Q8_0, `-c 2048`, a fact planted early in a long chat, question in the turn that triggers
compaction): the attention score kept the fact in 3 of 3 setups (one pass, chunked, during generation), drop-oldest
in 0 of 3; plain context shift fails once a resent prompt exceeds `n_ctx`. Not yet tested on GPU or with parallel slots.

## Training profiler (`LLAMA_TRAIN_PROF`)

`LLAMA_TRAIN_PROF=1` prints, for every training step of `llama-finetune` and of server LoRA training, the wall time
split into graph build, allocation, label upload and evaluation, tokens per second, node counts (forward, backward
and optimizer; `MUL_MAT`, `OUT_PROD`, `OPT_STEP`), and once per graph topology the scheduler's split table: each split's
backend, its first op and the bytes copied between backends. `LLAMA_TRAIN_PROF=2` prints every split. Unset, nothing
is printed or timed. Example (Tesla P100, 1.7B Q8_0 base, rank 16, context 512): 610 tokens/s, 92% of the step in
evaluation, and 58 splits that copy 646 MB between GPU and CPU per step.

Two training speed-ups came out of it:

- **CUDA `ACC` with a strided second operand.** The backward pass of the fused Q/K/V projection accumulates the
  Q, K and V gradients into column slices of one tensor. CUDA used to refuse that `ACC`, so it ran on the CPU, with a
  device-host round trip per layer. It now runs on the GPU: 58 splits become 2, the copies drop from 646 to 310 MB per
  step, and training is 1.09x faster on the P100 (1.03x on the T4), with bit-identical losses.
- **F16 `OUT_PROD` for a quantized base model (opt-in, `GGML_CUDA_OUTPROD_F16`).** The input gradient of a frozen,
  quantized weight was an FP32 GEMM, the largest single item in a LoRA step: 40% of GPU time on the P100 and 52% on
  the T4. `GGML_CUDA_OUTPROD_F16=1` dequantizes the weight to F16, scales the gradient by a power of two (its largest
  value lands in [0.5, 1), so small values don't underflow and sums don't overflow) and runs an FP16 GEMM.
  `=2` keeps FP32 accumulation, which tensor cores do at full speed on Volta and newer.
  `GGML_CUDA_OUTPROD_F16_KC=N` sums the reduction in F32 every N rows; it measured slower, without a gain beyond noise.
  Measured on a 1.7B Q8_0 base, rank 16, context 512, 32 steps: mode 1 is 1.19x faster on the P100 and 1.59x on the
  T4; mode 2 is 1.00x and 1.50x. The losses differ from FP32 by up to 0.0045 per step, inside the 0.0036 to 0.0053
  spread that changing only the LoRA seed gives in FP32. Off by default.

## Other changes

- **`ngram-cache` speculative drafter in llama-server:** the context cache is reset per request (a slot used to keep
  the previous request's n-grams, so a shorter new prompt was never indexed and drafted nothing), n-grams across the
  update boundary are indexed, and the draft length follows `--spec-draft-n-max` instead of a fixed 8.
- **CUDA:** several matrix-vector products often read the same single-column input (Q, K, V and gates); the first one's
  Q8_1 quantization is now kept and reused until a node writes over the input (single stream only;
  `GGML_CUDA_NO_Q8_REUSE=1` turns it off). `GGML_CUDA_FUSION_SKIP=name,...` turns single kinds of fusion off for A/B
  tests (`shexp`, `moered`, `gdn`, `ssmscan`, `topk`, `snake`, `multi`, `glu`, `mmscale`, `mmadd`, `rmsnorm`, `ssmconv`,
  `unary`, `dsv4hc`).
- **`qwen3` per-layer FFN width:** `qwen3.feed_forward_length` may be an array, so a file whose FFN layers have
  different widths (after width pruning) loads.
- **FFN down-projection bias:** the generic tensor pass loads `blk.N.ffn_down.bias` (`[n_embd]`, F32) for any
  architecture that has no down bias of its own, and the `qwen3` graph adds it. A model narrowed by removing FFN units
  stores their mean output there (mean replacement folded into a bias); other graphs ignore it for now.
- **Training checkpoints:** `ggml_opt_state_save` / `llama_opt_state_load` write and read the AdamW moments, the step
  counter, the trainable tensors and the data position. `llama-finetune --save-every N --opt-state FILE --resume` and
  `POST /lora/train` (`save_every`, `resume`) use them; a resumed run gives bit-identical adapters to a straight run.
  The server rejects a state from a job with other settings.
- **Old NVIDIA GPUs:** fp32 matrix-vector kernels for Q8_0, Q4_0 and K-quants on Kepler / Maxwell / GP100 (no dp4a),
  a dp4a emulation built on `vmad` that is 10-15% faster there, and classic batched SGEMM below compute 5.0. On sm_60+,
  Q3_K uses MMVQ; `GGML_CUDA_KEPLER_Q3K` sends it to the fp32 kernel instead, which on sm_60 is a shared-memory staged
  variant (`GGML_CUDA_NO_KEPLER_Q3K_STAGED` for the plain one). Switches for A/B tests in one build:
  `GGML_CUDA_NO_KEPLER_MMV` (all of these kernels off), `GGML_CUDA_NO_KEPLER_Q4K`, `_Q6K` and `_Q3K` (one type back to
  MMVQ), `GGML_CUDA_MMQ_EMU` (MMQ for dense models on the emulated dp4a). Compile with `-DGGML_CUDA_KEPLER_I2F` for
  plain int-to-float conversion instead of the 2^23 mantissa trick (the trick costs Q4_K_M / Q8_0 3-5% on a K80 and gains
  5% on Q3_K_S).
- **CUDA fusion on Pascal:** fusion is on for the Tesla P100 (compute 6.0: +2.5% Q8_0, +4.9% Q4_K_M decode, bit-exact)
  and off for other cards below Volta; `GGML_CUDA_FUSION_PASCAL=1` or `=0` overrides it.
- **Tesla K80 builds:** `scripts/k80/build.sh` builds for sm_37 with CUDA 11.4 and GCC 11 (`scripts/k80/gcc11fix.sh`
  makes a private copy of GCC 11's `bits/std_function.h` that nvcc 11.4 can parse); notes in `docs/build-k80.md`.
- **`gemma3` BitNet input norms:** optional RMSNorms in front of every projection (`*_norm_in`), as in
  microsoft/bitnet-embedding-270m; its embeddings match Microsoft's runtime at cosine 0.999.
- **`llama-probe`** (`tools/probe`): the pooled late-layer direction of a phrase, read out by cosine against the output
  rows, with signals of how well the model knows it (NLL, sharpness, agreement across layers).
- **`llama-classifier train`:** a training line without a `"term"` field is accepted again (it had been rejected as
  missing its label since span pooling was added).
- **Vulkan `mul_mmq`:** the compute loop no longer runs k steps past the end of the matrix, which multiplied stale shared
  memory and returned NaN on drivers that keep earlier shared-memory contents (Raspberry Pi 5, v3dv).

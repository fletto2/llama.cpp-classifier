#!/usr/bin/env python3
"""Import an InVRAM `mmap_int4_sym_v1` engram table (the Qwen4 n-gram / PLE table) as a Q4_0 per_layer_token_embd.

Input: PREFIX_int4.bin (rows x dim/2 bytes), PREFIX_scales.bin (rows x n_groups scales) and PREFIX_meta.json
({"format": "mmap_int4_sym_v1", "num_rows", "dim", "group_size", "n_groups"}). Reading established against the stock
BF16 table of Qwen4-35B-A3B (2026-12-15, InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M): value i of a row is the {NIBBLE} nibble of byte i // 2, a code c in 0..15 means
(c - 8), and the scale of each group is {SCALE}; value = (c - 8) * scale. That file is round-to-nearest of the stock BF16
table with scale fp16(amax / 7) per 128-value row: every scale and code of 100,000 checked rows is reproduced bit for bit.

Q4_0 (32 values: fp16 d, then 16 bytes, byte j = value j in the low nibble and value j + 16 in the high nibble, value
= (q - 8) * d) holds this exactly: every 32-value block of a group takes d = the group's scale and q = c. With fp16
scales the import is lossless (byte-exact values); other scale dtypes are rounded to fp16 once (reported).

Two outputs:
  --model SHARD1.gguf OUT.gguf   one GGUF: SHARD1's metadata (split.* dropped) and tensors with the imported table in
                                 place of (or in addition to) its per_layer_token_embd.weight, as make_ple_cut.py does
  --sidecar-from MODEL OUT.gguf  a table-only GGUF for --ple: MODEL's arch keys (the n-gram hashing) and the table
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

if "NO_LOCAL_GGUF" not in os.environ:
    sys.path.insert(1, str(Path(__file__).parent / "gguf-py"))
import gguf  # noqa: E402

NIBBLE_ORDER = "lo-first"   # value 2i = low nibble of byte i, value 2i + 1 = high nibble
SCALE_DTYPE = "<f2"
__doc__ = __doc__.replace("{NIBBLE}", "low nibble for even i, high" if NIBBLE_ORDER == "lo-first" else "high nibble for even i, low") \
                 .replace("{SCALE}", {"<f2": "fp16", "<u2": "bf16", "<f4": "fp32"}[SCALE_DTYPE])


def codes_of(b: np.ndarray) -> np.ndarray:
    """packed rows [n, dim/2] uint8 -> codes [n, dim] uint8 in 0..15"""
    lo, hi = b & 15, b >> 4
    c = np.empty((b.shape[0], b.shape[1] * 2), np.uint8)
    if NIBBLE_ORDER == "lo-first":
        c[:, 0::2], c[:, 1::2] = lo, hi
    else:
        c[:, 0::2], c[:, 1::2] = hi, lo
    return c


def scales_f32(s: np.ndarray) -> np.ndarray:
    """raw scale bits (uint16 for fp16 / bf16, float32 otherwise) -> float32"""
    if SCALE_DTYPE == "<u2":
        return (s.astype(np.uint32) << 16).view(np.float32)
    if SCALE_DTYPE == "<f2":
        return s.view(np.float16).astype(np.float32)
    return s.astype(np.float32)


def to_q4_0(codes: np.ndarray, scales: np.ndarray, group: int) -> tuple[np.ndarray, int]:
    """codes [n, dim] 0..15, scales [n, n_groups] -> Q4_0 rows [n, dim/32*18], and the count of scales fp16 changed."""
    n, dim = codes.shape
    nb = dim // 32
    if SCALE_DTYPE == "<f2":
        d, changed = scales.view(np.float16), 0                                 # the scales' own bits: exact
    else:
        d = scales_f32(scales).astype(np.float16)
        changed = int((d.astype(np.float32) != scales_f32(scales)).sum())
    d_blk = np.repeat(np.asarray(d, np.float16), group // 32, axis=1)        # [n, nb]
    out = np.empty((n, nb, 18), np.uint8)
    out[:, :, 0:2] = d_blk.view(np.uint8).reshape(n, nb, 2)
    c = codes.reshape(n, nb, 32)
    out[:, :, 2:] = c[:, :, :16] | (c[:, :, 16:] << 4)
    return out.reshape(n, nb * 18), changed


def main():
    ap = argparse.ArgumentParser(description="InVRAM mmap_int4_sym_v1 engram -> Q4_0 per_layer_token_embd")
    ap.add_argument("prefix", help="path prefix of the engram files, e.g. DIR/engram_int4 (reads _int4.bin, _scales.bin, _meta.json)")
    ap.add_argument("out")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--model", help="model GGUF (first shard) whose metadata and tensors go into OUT")
    g.add_argument("--sidecar-from", help="model GGUF whose arch keys a table-only OUT carries")
    ap.add_argument("--chunk", type=int, default=2_000_000, help="rows per conversion step")
    a = ap.parse_args()

    meta = json.loads(Path(a.prefix + "_meta.json").read_text())
    if meta.get("format") != "mmap_int4_sym_v1":
        sys.exit(f"error: format {meta.get('format')!r}, expected mmap_int4_sym_v1")
    N, dim, group = int(meta["num_rows"]), int(meta["dim"]), int(meta["group_size"])
    ng = int(meta.get("n_groups", dim // group))
    if dim % 32 or group % 32 or ng * group != dim:
        sys.exit(f"error: dim {dim} / group {group} / n_groups {ng} do not map to Q4_0 blocks")
    ib, sb = a.prefix + "_int4.bin", a.prefix + "_scales.bin"
    sz = np.dtype(SCALE_DTYPE).itemsize
    if os.path.getsize(ib) != N * dim // 2 or os.path.getsize(sb) != N * ng * sz:
        sys.exit(f"error: file sizes do not match {N} rows x {dim} values ({ng} scales of {sz} bytes)")
    i4 = np.memmap(ib, np.uint8, "r", shape=(N, dim // 2))
    sc = np.memmap(sb, "<u2" if sz == 2 else "<f4", "r", shape=(N, ng))     # raw bits; scales_f32 / to_q4_0 interpret them

    src = gguf.GGUFReader(a.model or a.sidecar_from)
    arch = src.fields["general.architecture"].contents()
    rows_needed = 0
    try:
        offs = src.fields[f"{arch}.ple.head_offsets"].contents()
        vocs = src.fields[f"{arch}.ple.head_vocab_sizes"].contents()
        rows_needed = max(int(o) + int(v) for o, v in zip(offs, vocs))
        dim_model = int(src.fields[f"{arch}.embedding_length_per_layer_input"].contents())
    except KeyError:
        sys.exit(f"error: {a.model or a.sidecar_from} has no {arch}.ple.* keys")
    if dim_model != dim or N < rows_needed:
        sys.exit(f"error: the table is {N} x {dim}; the model needs >= {rows_needed} x {dim_model}")

    w = gguf.GGUFWriter(a.out, arch, use_temp_file=False)
    for k, f in src.fields.items():
        if k.startswith("GGUF.") or k == "general.architecture" or k.startswith("split."):
            continue
        if a.sidecar_from and not k.startswith(f"{arch}."):
            continue
        vt = f.types[0]
        if vt == gguf.GGUFValueType.ARRAY:
            w.add_key_value(k, f.contents(), vt, sub_type=f.types[-1])
        else:
            w.add_key_value(k, f.contents(), vt)
    w.add_key_value("general.source.engram.format", meta["format"], gguf.GGUFValueType.STRING)
    keep = [] if a.sidecar_from else [t for t in src.tensors if t.name != "per_layer_token_embd.weight"]
    for t in keep:
        w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, raw_dtype=t.tensor_type)
    rb = dim // 32 * 18
    w.add_tensor_info("per_layer_token_embd.weight", (N, rb), np.dtype(np.uint8), N * rb, raw_dtype=gguf.GGMLQuantizationType.Q4_0)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
    for t in keep:
        w.write_tensor_data(t.data)
    # the table in chunks, written straight after the tensor's alignment padding
    fout = w.fout[0]
    w.write_padding(fout, fout.tell())
    changed = 0
    for i in range(0, N, a.chunk):
        j = min(N, i + a.chunk)
        q, c = to_q4_0(codes_of(np.asarray(i4[i:j])), np.asarray(sc[i:j]), group)
        changed += c
        q.tofile(fout)
        if (i // a.chunk) % 10 == 0:
            print(f"  rows {j:,} / {N:,}", flush=True)
    w.write_padding(fout, N * rb)
    w.state = gguf.gguf_writer.WriterState.WEIGHTS
    w.tensors[0].pop("per_layer_token_embd.weight")
    w.close()
    print(f"wrote {a.out}: {os.path.getsize(a.out) / 1e9:.2f} GB; {len(keep)} model tensors + Q4_0 table {N:,} x {dim}; "
          f"scales changed by fp16 rounding: {changed}", flush=True)


if __name__ == "__main__":
    main()

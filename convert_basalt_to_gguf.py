#!/usr/bin/env python3
"""Convert a Basalt `.basalt` model pack (format version 2, or a one-file / multi-part version 3 pack) to GGUF.

Basalt (github.com/jesdga95/basalt, MIT) packs a model into one file: a 64 KiB header (magic BASALTMF) with up to 511
named sections, each 2 MiB aligned and SHA-256 hashed. Supported here: the qwen4exp pack (Qwen4-35B-A3B NVFP4), whose
sections map to the fork's qwen4exp tensors as follows (every step is lossless unless marked):

  gguf      token_embd.weight (Q8_0), per_layer_token_embd.weight (IQ4_NL n-gram table): bytes copied. Basalt's IQ4_NL
            codebook is ggml's kvalues_iq4nl, so the blocks are ggml IQ4_NL as they stand.
  dense     the small tensors (norms, routers, convolutions, ssm_a / dt, injects, PLE key / value, indexer q / k) in
            F32 / BF16 / F16, already in GGUF names, shapes and conventions: bytes copied. Index kind 3 (F32 that
            Basalt's loader narrows to F16) is written as F32.
  experts   routed experts, NVFP4 blobs [gate | up | down] + FP32 tail {s_gate, s_up, s_down, 0} per expert. Basalt's
            64-value block (4 UE4M3 scale bytes, then 32 code bytes, sub-block s holding value j in the low nibble of
            byte 8 s + j and value j + 8 in the high nibble) is ggml's block_nvfp4 byte for byte, and ggml decodes
            UE4M3 * E2M1 the same way. The tail becomes blk.N.ffn_{gate,up,down}_exps.scale (F32 [n_expert]).
  dense_i8  attention / GDN / shared-expert projections as int8 codes [out][in] + one scale per row. Written as Q8_0
            with every block scale d = 1.0 (exact in fp16) and the codes unchanged, plus <name>.scale (F32 [out]) =
            the row scales: lossless. --i8-form folded instead puts fp16(row scale) into every block's d and writes no
            scale tensor (LOSSY: one fp16 rounding per row, relative error <= 2^-11).
  head_i8   output.weight, same as dense_i8 (output.scale F32 [n_vocab]).
  hc_fp8    hyper-connection down / up matrices as E4M3FN codes [rows][cols] + BF16 scale per row: F8_E4M3 tensor +
            <name>.scale (F32 [rows], the BF16 scales widened): lossless.
  vision/mmproj  a whole mmproj GGUF: copied to --mmproj-out if given.

Not converted (reported): the MTP drafter (mtp/*, dense_i8 mtp.*, hc_fp8 mtp.*), the DFlash2 drafter (dflash2), the DMTP
drafter, the draft vocabulary and vision/text_vocab. The output loads without them (block_count stays 40).

usage: python3 -I convert_basalt_to_gguf.py PACK.basalt OUT.gguf [--mmproj-out MMPROJ.gguf] [--verify] [--i8-form scaled|folded]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
from pathlib import Path

import numpy as np

if "NO_LOCAL_GGUF" not in os.environ:
    sys.path.insert(1, str(Path(__file__).parent / "gguf-py"))
import gguf  # noqa: E402

Q = gguf.GGMLQuantizationType
V = gguf.GGUFValueType

MAGIC = b"BASALTMF"
HEADER_BYTES = 64 << 10
SECTION_ALIGN = 2 << 20
NVFP4_TYPE = 40                 # Basalt's expert type id for NVFP4 (= ggml's)
DENSE_KIND = {"2": Q.F32, "3": Q.F32, "4": Q.BF16, "5": Q.F16}
GGML_TYPE_BY_NAME = {"Q8_0": Q.Q8_0, "IQ4_NL": Q.IQ4_NL, "Q4_0": Q.Q4_0, "Q6_K": Q.Q6_K, "F32": Q.F32, "F16": Q.F16,
                     "BF16": Q.BF16, "Q5_K": Q.Q5_K, "MXFP4": Q.MXFP4}


class PackError(Exception):
    pass


# ------------------------------------------------------------------ container
class Pack:
    """A .basalt pack: its sections as read-only numpy views of the file(s)."""

    def __init__(self, path: str):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            hdr = f.read(HEADER_BYTES)
        if len(hdr) < 64 or hdr[:8] != MAGIC:
            raise PackError(f"{path}: not a .basalt file (magic {hdr[:8]!r})")
        self.version, n_sections, self.file_bytes = struct.unpack_from("<IIQ", hdr, 8)
        part, self.extra_parts = hdr[24], hdr[25]
        if self.version not in (2, 3):
            raise PackError(f"{path}: format version {self.version}; this converter reads versions 2 and 3")
        if self.version == 2 and self.extra_parts:
            raise PackError(f"{path}: a version 2 pack in parts is invalid")
        if part != 0:
            raise PackError(f"{path}: part {part + 1} of a pack; pass part 1")
        if n_sections > (HEADER_BYTES - 64) // 128:
            raise PackError(f"{path}: {n_sections} sections do not fit the header")
        if os.path.getsize(self.path) != self.file_bytes:
            raise PackError(f"{path}: {os.path.getsize(self.path)} bytes, the header says {self.file_bytes} (truncated?)")
        self.files = [self.path]
        if self.extra_parts:
            m = re.fullmatch(r"(.*)-01(\.basalt)", self.path.name)
            if not m:
                raise PackError(f"{path}: a pack in parts must be named NAME-01.basalt")
            self.files += [self.path.with_name(f"{m.group(1)}-{i + 2:02d}{m.group(2)}") for i in range(self.extra_parts)]
        self.maps = [np.memmap(p, dtype=np.uint8, mode="r") for p in self.files]
        self.sections: dict[str, tuple[int, int, int, bytes]] = {}
        for i in range(n_sections):
            o = 64 + 128 * i
            name = hdr[o:o + 64].rstrip(b"\0").decode("utf-8")
            off, size = struct.unpack_from("<QQ", hdr, o + 64)
            sha, spart = hdr[o + 80:o + 112], hdr[o + 112]
            if spart >= len(self.files) or off % SECTION_ALIGN or off + size > len(self.maps[spart]):
                raise PackError(f"{path}: section {name} lies outside its file")
            self.sections[name] = (spart, off, size, sha)

    def has(self, name: str) -> bool:
        return name in self.sections

    def section(self, name: str) -> np.ndarray:
        if name not in self.sections:
            raise PackError(f"{self.path}: no section {name}")
        p, off, size, _ = self.sections[name]
        return self.maps[p][off:off + size]

    def text(self, name: str) -> str:
        return self.section(name).tobytes().decode("utf-8")

    def verify(self, names) -> None:
        for n in names:
            h = hashlib.sha256()
            a = self.section(n)
            for i in range(0, len(a), 256 << 20):
                h.update(a[i:i + (256 << 20)])
            if h.digest() != self.sections[n][3]:
                raise PackError(f"{self.path}: section {n} fails its SHA-256")
            print(f"  sha256 ok: {n}", flush=True)


# ------------------------------------------------------------------ metadata
INT32_KEYS = {"general.sampling.top_k", "tokenizer.ggml.token_type"}
INT32_SUFFIX = (".rope.dimension_sections", ".attention.compress_ratios", ".ple.layers")
UINT64_SUFFIX = (".ple.layer_multipliers", ".ple.head_offsets", ".ple.head_vocab_sizes")


def kv_type(key: str, v):
    """The GGUF value type of a JSON metadata value, as the fork's qwen4exp converter writes the key."""
    if isinstance(v, bool):
        return V.BOOL, None
    if isinstance(v, str):
        return V.STRING, None
    if isinstance(v, float):
        return V.FLOAT32, None
    if isinstance(v, int):
        if key in INT32_KEYS:
            return V.INT32, None
        if v < 0:
            return (V.INT32 if v >= -2**31 else V.INT64), None
        return (V.UINT32 if v < 2**32 else V.UINT64), None
    if isinstance(v, list):
        if not v:
            return V.ARRAY, V.INT32
        e = v[0]
        if isinstance(e, bool):
            return V.ARRAY, V.BOOL
        if isinstance(e, str):
            return V.ARRAY, V.STRING
        if isinstance(e, float) or any(isinstance(x, float) for x in v):
            return V.ARRAY, V.FLOAT32
        if key.endswith(UINT64_SUFFIX) or max(v) >= 2**31:
            return V.ARRAY, (V.UINT64 if min(v) >= 0 else V.INT64)
        if key in INT32_KEYS or key.endswith(INT32_SUFFIX) or min(v) < 0:
            return V.ARRAY, V.INT32
        return V.ARRAY, V.INT32
    raise PackError(f"metadata {key}: unsupported value {type(v).__name__}")


# ------------------------------------------------------------------ tensor sources
def u8(a: np.ndarray) -> np.ndarray:
    return a.view(np.uint8) if a.dtype != np.uint8 else a


class Tensor:
    """One output tensor: name, ggml type, numpy byte shape (outer dims, then the row in bytes) and a data thunk."""

    def __init__(self, name, qtype, byte_shape, nbytes, get, note):
        self.name, self.qtype, self.byte_shape, self.nbytes, self.get, self.note = name, qtype, byte_shape, nbytes, get, note


def q8_0_unit_blocks(codes: np.ndarray, d_fp16: np.ndarray | None = None) -> np.ndarray:
    """int8 rows [rows, cols] -> Q8_0 rows: per 32 values the fp16 scale (1.0, or d_fp16[row]) then the 32 codes."""
    rows, cols = codes.shape
    nb = cols // 32
    out = np.empty((rows, nb, 34), np.uint8)
    if d_fp16 is None:
        out[:, :, 0:2] = np.frombuffer(np.float16(1.0).tobytes(), np.uint8)
    else:
        out[:, :, 0:2] = d_fp16.astype("<f2").view(np.uint8).reshape(rows, 1, 2)
    out[:, :, 2:] = codes.reshape(rows, nb, 32).view(np.uint8)
    return out.reshape(rows, nb * 34)


class Converter:
    def __init__(self, pack: Pack, i8_form: str = "scaled", mtp: bool = True):
        self.p = pack
        self.i8_form = i8_form
        self.with_mtp = mtp and pack.has("mtp/dense") and pack.has("mtp/experts")
        self.mtp_layer = None
        self.meta = json.loads(pack.text("meta"))
        if self.meta.get("format") != "basalt":
            raise PackError("meta.format is not basalt")
        self.kv = self.meta.get("gguf_kv", {})
        self.arch = self.kv.get("general.architecture")
        if self.arch != "qwen4exp":
            raise PackError(f"architecture {self.arch!r}: only qwen4exp packs are mapped")
        self.notes: list[str] = []
        self.skipped: list[str] = []

    # -- sections
    def dense_rows(self):
        lines = self.p.text("dense.index").splitlines()
        if not lines or not lines[0].startswith("# dense index v3"):
            raise PackError(f"dense.index: unknown header {lines[:1]}")
        rows = []
        for ln in lines[1:]:
            if not ln or ln.startswith("#"):
                continue
            f = ln.split()
            rows.append({"name": f[0], "kind": f[2], "src": int(f[3]), "bytes": int(f[4]), "ne0": int(f[7]), "ne1": int(f[8]),
                         "native": f[2] == "0" and int(f[4]) == 0})
        return rows

    def expert_layout(self):
        lines = self.p.text("experts.layout").splitlines()
        head = lines[0]
        m = re.match(r"# experts v6:.*n_expert (\d+), total (\d+)", head)
        if not m:
            raise PackError(f"experts.layout: only the v6 (NVFP4) layout is mapped, not {head[:40]!r}")
        n_expert = int(m.group(1))
        out = []
        for ln in lines[1:]:
            if not ln.strip():
                continue
            l, gt, dt, off, blob = (int(x) for x in ln.split())
            if gt != NVFP4_TYPE or dt != NVFP4_TYPE:
                raise PackError(f"experts.layout: layer {l} has types {gt}/{dt}; only NVFP4 ({NVFP4_TYPE}) is mapped")
            out.append((l, off, blob))
        return n_expert, out

    # -- tensors
    def tensors(self) -> list[Tensor]:
        p, kv = self.p, self.kv
        n_embd = int(kv[f"{self.arch}.embedding_length"])
        ff = int(kv[f"{self.arch}.expert_feed_forward_length"])
        out: list[Tensor] = []
        dense = p.section("dense")
        i8m = self.meta.get("dense_i8", {})
        i8 = p.section("dense_i8") if p.has("dense_i8") else None
        i8t = i8m.get("tensors", {})
        hcm = self.meta.get("hc_fp8", {})
        hc = p.section("hc_fp8") if p.has("hc_fp8") else None
        hct = hcm.get("tensors", {})
        gsec = p.section("gguf")
        gmeta = self.meta.get("tensors", {})
        used_i8, used_hc = set(), set()

        def scale_tensor(name, values: np.ndarray, note):
            v = np.ascontiguousarray(values, dtype="<f4")
            out.append(Tensor(name, Q.F32, (v.size * 4,), v.nbytes, lambda v=v: v.view(np.uint8), note))

        def i8_tensor(name, codes_at, scales_at, n_in, n_out, scale_dtype, src):
            sec = i8 if src == "dense_i8" else p.section(src)
            if n_in % 32:
                raise PackError(f"{name}: {n_in} columns are not whole Q8_0 blocks")
            sdt = {"fp32": "<f4", "fp16": "<f2", "bf16": "<u2"}[scale_dtype]
            sb = np.dtype(sdt).itemsize
            scales = sec[scales_at:scales_at + n_out * sb].view(sdt)
            scales = (scales.astype(np.uint32) << 16).view(np.float32) if scale_dtype == "bf16" else scales.astype(np.float32)
            codes = sec[codes_at:codes_at + n_in * n_out].view(np.int8).reshape(n_out, n_in)
            row_bytes = n_in // 32 * 34
            if self.i8_form == "scaled":
                out.append(Tensor(name, Q.Q8_0, (n_out, row_bytes), n_out * row_bytes,
                                  lambda c=codes: q8_0_unit_blocks(c), f"{src} int8 rows -> Q8_0 d=1 + scale (lossless)"))
                scale_tensor(name[:-len(".weight")] + ".scale", scales, f"{src} row scales")
            else:
                d16 = scales.astype(np.float16)
                rel = np.abs(d16.astype(np.float32) - scales) / np.where(scales > 0, scales, 1)
                self.notes.append(f"{name}: fp16 row scale, max relative error {rel.max():.2e}")
                out.append(Tensor(name, Q.Q8_0, (n_out, row_bytes), n_out * row_bytes,
                                  lambda c=codes, d=d16: q8_0_unit_blocks(c, d), f"{src} int8 rows -> Q8_0 d=fp16(scale) (lossy)"))

        for r in self.dense_rows():
            name = r["name"]
            if not r["native"]:
                qt = DENSE_KIND.get(r["kind"])
                if qt is None:
                    raise PackError(f"dense.index {name}: unknown kind {r['kind']}")
                es = {Q.F32: 4, Q.BF16: 2, Q.F16: 2}[qt]
                data = dense[r["src"]:r["src"] + r["bytes"]]
                if r["kind"] == "3":
                    es = 4
                n = r["ne0"] * max(r["ne1"], 1)
                if n * es != r["bytes"]:
                    raise PackError(f"dense.index {name}: {r['bytes']} bytes for {n} values of kind {r['kind']}")
                shape = (r["ne1"], r["ne0"] * es) if r["ne1"] else (r["ne0"] * es,)
                out.append(Tensor(name, qt, shape, r["bytes"], lambda d=data, s=shape: d.reshape(s), f"dense kind {r['kind']}"))
                continue
            # a projection served from another section
            if name in i8t:
                t = i8t[name]
                if (t["in"], t["out"]) != (r["ne0"], r["ne1"]):
                    raise PackError(f"{name}: dense_i8 [{t['out']}][{t['in']}] does not match the index [{r['ne1']}][{r['ne0']}]")
                i8_tensor(name, t["offset"], t["scales_offset"], t["in"], t["out"], i8m.get("scale", "fp32"), "dense_i8")
                used_i8.add(name)
            elif name == "output.weight" and p.has("head_i8"):
                h = self.meta["head_i8"]
                if (h["in"], h["out"]) != (r["ne0"], r["ne1"]):
                    raise PackError("head_i8 shape does not match output.weight")
                i8_tensor(name, 0, h["scales_offset"], h["in"], h["out"], h.get("scale", "fp32"), "head_i8")
            elif name in gmeta:
                g = gmeta[name]
                qt = GGML_TYPE_BY_NAME.get(g["type"])
                if qt is None:
                    raise PackError(f"{name}: gguf section type {g['type']} not mapped")
                ne0, ne1 = g["shape"][0], int(np.prod(g["shape"][1:]))
                bs, ts = gguf.GGML_QUANT_SIZES[qt]
                rb = ne0 // bs * ts
                if rb * ne1 != g["bytes"]:
                    raise PackError(f"{name}: {g['bytes']} bytes for {g['type']} {g['shape']}")
                data = gsec[g["offset"]:g["offset"] + g["bytes"]]
                out.append(Tensor(name, qt, (ne1, rb), g["bytes"], lambda d=data, s=(ne1, rb): d.reshape(s), f"gguf {g['type']} copied"))
            else:
                raise PackError(f"{name}: the index serves it from another section, and none holds it")

        # tensors of the gguf section the dense index does not list (the n-gram table)
        listed = {t.name for t in out}
        for name, g in gmeta.items():
            if name in listed:
                continue
            qt = GGML_TYPE_BY_NAME.get(g["type"])
            if qt is None:
                raise PackError(f"{name}: gguf section type {g['type']} not mapped")
            ne0, ne1 = g["shape"][0], int(np.prod(g["shape"][1:]))
            bs, ts = gguf.GGML_QUANT_SIZES[qt]
            rb = ne0 // bs * ts
            if rb * ne1 != g["bytes"]:
                raise PackError(f"{name}: {g['bytes']} bytes for {g['type']} {g['shape']}")
            data = gsec[g["offset"]:g["offset"] + g["bytes"]]
            out.append(Tensor(name, qt, (ne1, rb), g["bytes"], lambda d=data, s=(ne1, rb): d.reshape(s), f"gguf {g['type']} copied"))

        # hyper-connection matrices: E4M3 rows + a scale per row
        sdt = hcm.get("scale", "bf16")
        for name, t in hct.items():
            if name.startswith("mtp."):
                continue
            rows, cols = t["rows"], t["cols"]
            codes = hc[t["codes"]:t["codes"] + rows * cols]
            sb = {"bf16": 2, "fp16": 2, "fp32": 4}[sdt]
            sraw = hc[t["scales"]:t["scales"] + rows * sb]
            if sdt == "bf16":
                s = (sraw.view("<u2").astype(np.uint32) << 16).view(np.float32)
            else:
                s = sraw.view("<f2" if sdt == "fp16" else "<f4").astype(np.float32)
            out.append(Tensor(name, Q.F8_E4M3, (rows, cols), rows * cols, lambda c=codes, s=(rows, cols): c.reshape(s),
                              "hc_fp8 E4M3 codes copied + scale (lossless)"))
            scale_tensor(name[:-len(".weight")] + ".scale", s, "hc_fp8 row scales")
            used_hc.add(name)

        # routed experts
        n_expert, layout = self.expert_layout()
        ex = p.section("experts")
        gu_rb = n_embd // 64 * 36
        d_rb = ff // 64 * 36
        g_bytes, d_bytes = ff * gu_rb, n_embd * d_rb
        for l, off, blob in layout:
            if blob != 2 * g_bytes + d_bytes + 16:
                raise PackError(f"experts layer {l}: blob {blob} bytes, expected {2 * g_bytes + d_bytes + 16}")
            lay = ex[off:off + n_expert * blob].reshape(n_expert, blob)

            def tail_of(k, lay=lay, l=l, blob=blob):
                # read when written, right after the layer's blocks (scattered reads here would pull the whole
                # section through the readahead)
                t = np.ascontiguousarray(lay[:, blob - 16:]).view("<f4").reshape(n_expert, 4)
                if not np.isfinite(t[:, :3]).all() or (t[:, :3] <= 0).any():
                    raise PackError(f"experts layer {l}: a matrix scale is not finite and positive")
                return np.ascontiguousarray(t[:, k], dtype="<f4").view(np.uint8)

            for k, (role, start, nb, rows, rb) in enumerate((("gate", 0, g_bytes, ff, gu_rb), ("up", g_bytes, g_bytes, ff, gu_rb),
                                                            ("down", 2 * g_bytes, d_bytes, n_embd, d_rb))):
                name = f"blk.{l}.ffn_{role}_exps.weight"
                out.append(Tensor(name, Q.NVFP4, (n_expert, rows, rb), n_expert * nb,
                                  lambda lay=lay, s=start, nb=nb, sh=(n_expert, rows, rb): np.ascontiguousarray(lay[:, s:s + nb]).reshape(sh),
                                  "NVFP4 blocks copied (identical layout) + per-expert scale (lossless)"))
                out.append(Tensor(f"blk.{l}.ffn_{role}_exps.scale", Q.F32, (n_expert * 4,), n_expert * 4,
                                  lambda k=k, f=tail_of: f(k), "expert matrix scales"))

        if self.with_mtp:
            self.mtp_tensors(out, hc, hct, sdt, n_embd, ff, n_expert)
            used_hc |= {n for n in hct if n.startswith("mtp.")}

        self.skipped = sorted(set(i8t) - used_i8) + sorted(set(hct) - used_hc)
        for s in (("mtp/draft_vocab", "dflash2", "dmtp", "dspark/gguf", "vision/text_vocab") if self.with_mtp else
                  ("mtp/dense", "mtp/experts", "mtp/draft_vocab", "dflash2", "dmtp", "dspark/gguf", "vision/text_vocab")):
            if p.has(s):
                self.skipped.append(f"section {s}")
        return out

    # -- the MTP draft layer, as blk.<n_layer>.* (the fork's nextn layout)
    MTP_MAP = {
        "pre_fc_norm_embedding.weight": "nextn.enorm.weight",
        "pre_fc_norm_hidden.weight": "nextn.hnorm.weight",
        "hyper_connection_mixer.hc_norm.weight": "nextn.hc_head_norm.weight",
        "attn_hyper_connection.hc_norm.weight": "hc_attn_norm.weight",
        "attn_hyper_connection.block_inject_weight.weight": "hc_attn_inject.weight",
        "mlp_hyper_connection.hc_norm.weight": "hc_ffn_norm.weight",
        "mlp_hyper_connection.block_inject_weight.weight": "hc_ffn_inject.weight",
        "mlp.gate.weight": "ffn_gate_inp.weight",
        "mlp.shared_expert.down_proj.weight": "ffn_down_shexp.weight",
        "mlp.shared_expert.gate_proj.weight": "ffn_gate_shexp.weight",
        "mlp.shared_expert.up_proj.weight": "ffn_up_shexp.weight",
        "mlp.shared_expert_gate.weight": "ffn_gate_inp_shexp.weight",
        "self_attn.q_proj.weight": "attn_q.weight",
        "self_attn.k_proj.weight": "attn_k.weight",
        "self_attn.v_proj.weight": "attn_v.weight",
        "self_attn.o_proj.weight": "attn_output.weight",
        "self_attn.q_norm.weight": "attn_q_norm.weight",
        "self_attn.k_norm.weight": "attn_k_norm.weight",
        "self_attn.indexer.q_layernorm.weight": "indexer.q_norm.weight",
        "self_attn.indexer.k_layernorm.weight": "indexer.k_norm.weight",
    }
    MTP_HC = {"hyper_connection_mixer": "nextn.hc_head", "attn_hyper_connection": "hc_attn", "mlp_hyper_connection": "hc_ffn"}
    MTP_TYPES = {"q8_0": Q.Q8_0, "bf16": Q.BF16, "f32": Q.F32, "f16": Q.F16, "q6_k": Q.Q6_K}

    def mtp_tensors(self, out, hc, hct, sdt, n_embd, ff, n_expert):
        """mtp/dense (Basalt's checkpoint names, [rows][cols]), mtp/experts (Q2_0 blobs, [gate | up] rows then down)
        and hc_fp8 mtp.* -> blk.<n_layer>.*. Q8_0 / BF16 / F32 / Q2_0 bytes are copied; eh_proj joins fc_embedding and
        fc_hidden row by row (Q8_0 blocks, no requantization); the fused indexer projection is split by rows."""
        p = self.p
        L = int(self.kv[f"{self.arch}.block_count"])
        dsec = p.section("mtp/dense")
        idx = {}
        for ln in p.text("mtp/dense.index").splitlines():
            if not ln.strip() or ln.startswith("#"):
                continue
            n, t, r, c, off, nb = ln.split()
            idx[n] = (t, int(r), int(c), int(off), int(nb))

        def raw(n):
            t, r, c, off, nb = idx[n]
            qt = self.MTP_TYPES.get(t)
            if qt is None:
                raise PackError(f"mtp/dense {n}: type {t} not mapped")
            bs, ts = gguf.GGML_QUANT_SIZES[qt]
            rb = c // bs * ts
            if rb * r != nb:
                raise PackError(f"mtp/dense {n}: {nb} bytes for {t} [{r}][{c}]")
            return qt, r, rb, dsec[off:off + nb].reshape(r, rb)

        def add(name, qt, r, rb, data, note):
            shape = (rb,) if r == 1 else (r, rb)
            out.append(Tensor(f"blk.{L}.{name}", qt, shape, r * rb, lambda d=data, s=shape: d.reshape(s), note))

        seen = set()
        for src, dst in self.MTP_MAP.items():
            qt, r, rb, d = raw(src)
            add(dst, qt, r, rb, d, f"mtp/dense {qt.name} copied")
            seen.add(src)
        # eh_proj: [enorm(e) ; hnorm(h)] -> rows of fc_embedding then fc_hidden columns
        qe, re_, rbe, de = raw("fc_embedding.weight")
        qh, rh, rbh, dh = raw("fc_hidden.weight")
        if qe != qh or re_ != rh:
            raise PackError("mtp fc_embedding / fc_hidden differ in type or rows")
        add("nextn.eh_proj.weight", qe, re_, rbe + rbh, (lambda a=de, b=dh: np.concatenate([a, b], axis=1)),
            "mtp/dense fc_embedding | fc_hidden joined by columns (blocks copied)")
        out[-1].get = (lambda a=de, b=dh: np.concatenate([a, b], axis=1))
        seen |= {"fc_embedding.weight", "fc_hidden.weight"}
        # the fused indexer projection: q rows, then k rows
        qt, r, rb, d = raw("self_attn.indexer.index_qk_proj.weight")
        kq = int(self.kv[f"{self.arch}.attention.indexer.head_count"]) * int(self.kv[f"{self.arch}.attention.indexer.key_length"])
        add("indexer.q_proj.weight", qt, kq, rb, d[:kq], "mtp/dense indexer q rows copied")
        add("indexer.k_proj.weight", qt, r - kq, rb, d[kq:], "mtp/dense indexer k rows copied")
        seen.add("self_attn.indexer.index_qk_proj.weight")
        left = sorted(set(idx) - seen)
        if left:
            raise PackError(f"mtp/dense tensors not mapped: {left}")
        # hyper-connection matrices of the draft layer
        for name, t in hct.items():
            if not name.startswith("mtp."):
                continue
            m = re.fullmatch(r"mtp\.(\w+)\.input_mix_weight_(down|up)\.weight", name)
            if not m or m.group(1) not in self.MTP_HC:
                raise PackError(f"hc_fp8 {name}: not mapped")
            dst = f"blk.{L}.{self.MTP_HC[m.group(1)]}_{m.group(2)}"
            rows, cols = t["rows"], t["cols"]
            codes = hc[t["codes"]:t["codes"] + rows * cols]
            sraw = hc[t["scales"]:t["scales"] + rows * (4 if sdt == "fp32" else 2)]
            s = (sraw.view("<u2").astype(np.uint32) << 16).view(np.float32) if sdt == "bf16" else \
                sraw.view("<f2" if sdt == "fp16" else "<f4").astype(np.float32)
            out.append(Tensor(dst + ".weight", Q.F8_E4M3, (rows, cols), rows * cols, lambda c=codes, s=(rows, cols): c.reshape(s),
                              "hc_fp8 E4M3 codes copied + scale (lossless)"))
            sv = np.ascontiguousarray(s, dtype="<f4")
            out.append(Tensor(dst + ".scale", Q.F32, (sv.size * 4,), sv.nbytes, lambda v=sv: v.view(np.uint8), "hc_fp8 row scales"))
        # routed experts, Q2_0
        if self.meta.get("mtp", {}).get("expert_format", "q2_0") != "q2_0":
            raise PackError(f"mtp experts {self.meta['mtp'].get('expert_format')}: only q2_0 is mapped")
        ex = p.section("mtp/experts")
        bs, ts = gguf.GGML_QUANT_SIZES[Q.Q2_0]
        gu_rb, d_rb = n_embd // bs * ts, ff // bs * ts
        blob = 2 * ff * gu_rb + n_embd * d_rb
        if len(ex) < n_expert * blob:
            raise PackError(f"mtp/experts: {len(ex)} bytes, expected {n_expert} x {blob}")
        lay = ex[:n_expert * blob].reshape(n_expert, blob)
        # Basalt's engine blob (model_sections.mtp_blob): gate / up rows interleaved (row 2r = gate r, 2r + 1 = up r), then the
        # down rows; all 16-byte code groups in one plane, then all fp16 block scales: [gu codes | dn codes | gu d | dn d]
        nbg, nbd = n_embd // bs, ff // bs
        gu_c, dn_c = 2 * ff * nbg * 16, n_embd * nbd * 16
        gu_d, dn_d = 2 * ff * nbg * 2, n_embd * nbd * 2

        def blocks(role, lay=lay):
            if role == "down":
                c = lay[:, gu_c:gu_c + dn_c].reshape(n_expert, n_embd, nbd, 16)
                d = lay[:, gu_c + dn_c + gu_d:].reshape(n_expert, n_embd, nbd, 2)
                rows, nb_ = n_embd, nbd
            else:
                k = 0 if role == "gate" else 1
                c = lay[:, :gu_c].reshape(n_expert, ff, 2, nbg, 16)[:, :, k]
                d = lay[:, gu_c + dn_c:gu_c + dn_c + gu_d].reshape(n_expert, ff, 2, nbg, 2)[:, :, k]
                rows, nb_ = ff, nbg
            o = np.empty((n_expert, rows, nb_, 18), np.uint8)
            o[..., :2], o[..., 2:] = d, c
            return o.reshape(n_expert, rows, nb_ * 18)

        for role, rows, rb in (("gate", ff, gu_rb), ("up", ff, gu_rb), ("down", n_embd, d_rb)):
            out.append(Tensor(f"blk.{L}.ffn_{role}_exps.weight", Q.Q2_0, (n_expert, rows, rb), n_expert * rows * rb,
                              lambda r=role: blocks(r), "mtp/experts Q2_0 planes repacked into ggml blocks (lossless)"))
        self.mtp_layer = L

    def write(self, out_path: str, mmproj_out: str | None = None) -> None:
        tensors = self.tensors()
        names = [t.name for t in tensors]
        dup = {n for n in names if names.count(n) > 1}
        if dup:
            raise PackError(f"duplicate tensors: {sorted(dup)[:5]}")
        w = gguf.GGUFWriter(out_path, self.arch, use_temp_file=False)
        kvs = dict(self.kv)
        if self.mtp_layer is not None:
            # the draft layer is one more full-attention (QSA) layer, as the fork's MTP GGUFs describe it
            a = self.arch
            kvs[f"{a}.block_count"] = self.mtp_layer + 1
            kvs[f"{a}.nextn_predict_layers"] = 1
            for k, v in ((f"{a}.attention.recurrent_layers", False), (f"{a}.attention.compress_ratios", None)):
                if isinstance(kvs.get(k), list) and len(kvs[k]) == self.mtp_layer:
                    if v is None:   # the QSA compress ratio of the full-attention layers
                        v = max(kvs[k])
                    kvs[k] = kvs[k] + [v]
        for k, v in kvs.items():
            if k == "general.architecture" or k.startswith("split."):
                continue
            vt, st = kv_type(k, v)
            if vt == V.ARRAY:
                w.add_key_value(k, v, vt, sub_type=st)
            else:
                w.add_key_value(k, v, vt)
        if "tokenizer.chat_template" not in self.kv:
            tmpl = Path(__file__).parent / "models" / "templates" / "Qwen4-35B-A3B.jinja"
            if self.kv.get("general.name", "").startswith("Qwen4-35B-A3B") and tmpl.exists():
                w.add_key_value("tokenizer.chat_template", tmpl.read_text(encoding="utf-8"), V.STRING)
                self.notes.append(f"tokenizer.chat_template from {tmpl.name} (the pack has tokenizer.chat_protocol only)")
        w.add_key_value("general.file_type", int(gguf.LlamaFileType.MOSTLY_NVFP4), V.UINT32) if "general.file_type" not in self.kv else None
        w.add_key_value("general.source.basalt.version", self.p.version, V.UINT32)
        w.add_key_value("general.source.basalt.file", self.p.path.name, V.STRING)
        for t in tensors:
            w.add_tensor_info(t.name, t.byte_shape, np.dtype(np.uint8), t.nbytes, raw_dtype=t.qtype)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_ti_data_to_file()
        done = 0
        total = sum(t.nbytes for t in tensors)
        for i, t in enumerate(tensors):
            a = t.get()
            if a.nbytes != t.nbytes:
                raise PackError(f"{t.name}: {a.nbytes} bytes, expected {t.nbytes}")
            w.write_tensor_data(np.ascontiguousarray(a))
            done += t.nbytes
            if i % 50 == 0 or i == len(tensors) - 1:
                print(f"  [{i + 1}/{len(tensors)}] {done / 1e9:.1f} / {total / 1e9:.1f} GB  {t.name}", flush=True)
        w.close()
        print(f"wrote {out_path}: {len(tensors)} tensors, {os.path.getsize(out_path) / 1e9:.2f} GB", flush=True)
        if mmproj_out and self.p.has("vision/mmproj"):
            mm = self.p.section("vision/mmproj")
            n = int(self.meta.get("vision", {}).get("mmproj_bytes", len(mm)))
            with open(mmproj_out, "wb") as f:
                for i in range(0, n, 256 << 20):
                    f.write(mm[i:min(n, i + (256 << 20))].tobytes())
            print(f"wrote {mmproj_out}: {n} bytes (vision/mmproj copied)", flush=True)
        kinds = {}
        for t in tensors:
            kinds[t.note] = kinds.get(t.note, 0) + 1
        for k, n in sorted(kinds.items()):
            print(f"  {n:4d} x {k}")
        for s in self.notes:
            print("  note:", s)
        if self.skipped:
            print(f"  not converted ({len(self.skipped)}): " + ", ".join(self.skipped[:12]) + (" ..." if len(self.skipped) > 12 else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("pack")
    ap.add_argument("out")
    ap.add_argument("--mmproj-out", help="also write the pack's vision projector GGUF here")
    ap.add_argument("--verify", action="store_true", help="check the SHA-256 of every section read")
    ap.add_argument("--i8-form", choices=["scaled", "folded"], default="scaled",
                    help="int8 rows as Q8_0 d=1 + a per-row .scale tensor (lossless, default), or fp16 row scale in every block (lossy)")
    ap.add_argument("--no-mtp", action="store_true", help="leave the MTP draft layer out")
    a = ap.parse_args()
    pack = Pack(a.pack)
    print(f"{a.pack}: basalt v{pack.version}, {len(pack.sections)} sections, {len(pack.files)} file(s)", flush=True)
    if a.verify:
        pack.verify([n for n in pack.sections if not n.startswith(("dflash2", "dmtp", "dspark"))])
    Converter(pack, a.i8_form, mtp=not a.no_mtp).write(a.out, a.mmproj_out)


if __name__ == "__main__":
    try:
        main()
    except PackError as e:
        sys.exit(f"error: {e}")

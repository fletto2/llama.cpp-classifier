#!/usr/bin/env python3
# Convert a Gauss8D .g8d checkpoint (InVRAM Labs) to GGUF.
#
# .g8d v1 (spec: invram-gauss8d SPEC.md, Apache-2.0) is read with all of the spec's mandatory checks (gguf-py
# gguf/g8d.py). Gauss8D-AbsVQ weights (<name>.g8d.{w_u32,s_q8,super_s}, 2-D or with a leading expert dimension) are
# stored as GGML_TYPE_GAUSS8D blocks without re-quantization; the bank of codebooks goes to gauss8d.codebook_bank.
#
# Two modes:
#   raw      every tensor under its .g8d name (GAUSS8D weights as "<name>"), arch "gauss8d": for inspection and tests
#   --hf-config DIR
#            a model GGUF: DIR holds the HF config.json and tokenizer of the base model; the fork's HF converter
#            class for that architecture maps the tensors, fed from the .g8d instead of safetensors
#
# Hadamard flags (had_in: W stored as W*H, had_out: W stored as H*W, H = orthonormal block-64 Walsh-Hadamard):
#   --hadamard apply   keep GAUSS8D and record the weights in prism.hadamard.weight_names / output_weight_names, so
#                      the runtime rotates the matmul input / output (default)
#   --hadamard fold    decode, undo the rotation and store the weight as F16 (exact, 8x larger)
#
# g8d-v1.1 (Qwen4-35B-A3B-Gauss8D-12GB-1M, "drop1-v1.1") is NOT covered by the open spec. What this script assumes
# about it was inferred from the published file and checked against independent copies of the base weights
# (see --hf-config); each item is marked [inferred]:
#   [inferred] __codebook__/cb_bank F32 [n, 256, 8], __experts__/cb_id U8 [layers, experts] picks the bank entry
#   [inferred] __experts__/g8d_slab U8 [layers*experts, record_bytes], record = l*experts + expert_slot[l, e], the byte layout
#              in metadata.mixed_experts.g8d_layout (gate_up then down, each w_u32 / s_q8 / super_s of the v1 layout)
#   [inferred] gate_up = [gate; up] rows (HF Qwen4 order), had_in on gate_up, had_out on down (mixed_experts flags)
#   [inferred] <name>.i8.w_i8 I8 [M, K] + <name>.i8.scale_f16 F16 [M]: W = w * scale (per output row)
#   [inferred] <name>.q4.w_u32 I32 [Kg*16, M], .scale / .lo F16 [Kg, M], group 128: W = q * scale + lo, q the
#              4-bit codes of each u32 low nibble first, the u32 words in the v1 [group, word, row] order
#   [inferred] lm_head.i8.* is the output head; __experts__/ridge_gamma is already folded (ridge_folded_into_down_proj)
#   [inferred] err_hwy_twisted_v11: see --err-hwy below; the extra Q / W_t / b_t are written as they are
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

if "NO_LOCAL_GGUF" not in __import__("os").environ:
    sys.path.insert(1, str(Path(__file__).parent / "gguf-py"))
import gguf  # noqa: E402
from gguf.g8d import G8DFile, G8DFormatError, pack_gauss8d, dequant_gauss8d_spec, fwht64  # noqa: E402

logger = logging.getLogger("convert_g8d_to_gguf")

G8D_SUFFIXES = (".g8d.w_u32", ".g8d.s_q8", ".g8d.super_s")


# ---------------------------------------------------------------------------------------------------------------
# .g8d tensor families

def g8d_weight_names(g: G8DFile) -> list[str]:
    """Base names of the spec-layout Gauss8D weights."""
    bases = sorted({n[: -len(".g8d.w_u32")] for n in g.tensors if n.endswith(".g8d.w_u32")})
    for b in bases:
        for s in G8D_SUFFIXES:
            if b + s not in g.tensors:
                raise G8DFormatError(f"Gauss8D weight {b!r} lacks {b + s!r}")
    return bases


def pack_g8d_weight(g: G8DFile, base: str, cb_id: int | np.ndarray = 0) -> np.ndarray:
    """GAUSS8D bytes [.., M, Kg*20] of a 2-D or 3-D (experts first) spec-layout weight."""
    w, s, ss = (g.get(base + suf) for suf in G8D_SUFFIXES)
    if w.ndim == 2:
        return pack_gauss8d(w, s, ss, int(cb_id))
    ids = np.broadcast_to(np.asarray(cb_id), (w.shape[0],))
    return np.stack([pack_gauss8d(w[e], s[e], ss[e], int(ids[e])) for e in range(w.shape[0])])


def dequant_g8d_weight(g: G8DFile, base: str, cb: np.ndarray, had_in: bool, had_out: bool) -> np.ndarray:
    w, s, ss = (g.get(base + suf) for suf in G8D_SUFFIXES)

    def one(w2, s2, ss2):
        W = dequant_gauss8d_spec(w2, s2, ss2, cb)
        if had_in:
            W = fwht64(W, axis=1)
        if had_out:
            W = fwht64(W, axis=0)
        return W

    if w.ndim == 2:
        return one(w, s, ss)
    return np.stack([one(w[e], s[e], ss[e]) for e in range(w.shape[0])])


def i8_weight(g: G8DFile, base: str) -> np.ndarray:
    w = g.get(base + ".i8.w_i8").astype(np.float32)
    s = g.get_f32(base + ".i8.scale_f16")
    return w * s.reshape((-1,) + (1,) * (w.ndim - 1))


def q4_weight(g: G8DFile, base: str) -> np.ndarray:
    wu = g.get(base + ".q4.w_u32").view(np.uint32)
    sc = g.get_f32(base + ".q4.scale")
    lo = g.get_f32(base + ".q4.lo")
    kg, M = sc.shape
    words = wu.shape[0] // kg
    u = wu.reshape(kg, words, M)
    q = np.stack([(u >> (4 * j)) & 0xF for j in range(8)], axis=2).reshape(kg, words * 8, M).astype(np.float32)
    W = q * sc[:, None, :] + lo[:, None, :]
    return W.transpose(2, 0, 1).reshape(M, kg * words * 8)


def plain_names(g: G8DFile) -> dict[str, Callable[[], np.ndarray]]:
    """Every non-sidecar weight of the file as a float32 loader, under its base name (quantized families decoded)."""
    out: dict[str, Callable[[], np.ndarray]] = {}
    for n, t in g.tensors.items():
        if n.startswith("__"):
            continue
        if n.endswith(".i8.w_i8"):
            b = n[: -len(".i8.w_i8")]
            out[b] = lambda b=b: i8_weight(g, b)
        elif n.endswith(".q4.w_u32"):
            b = n[: -len(".q4.w_u32")]
            out[b] = lambda b=b: q4_weight(g, b)
        elif n.endswith((".i8.scale_f16", ".q4.scale", ".q4.lo")) or n.endswith(G8D_SUFFIXES):
            continue
        else:
            out[n] = lambda n=n: g.get_f32(n)
    return out


def codebook_bank(g: G8DFile) -> np.ndarray:
    if g.codebook_bank is not None:
        return np.ascontiguousarray(g.codebook_bank, dtype=np.float32)
    return np.ascontiguousarray(g.codebook[None], dtype=np.float32)


# ---------------------------------------------------------------------------------------------------------------
# raw mode

def convert_raw(g: G8DFile, out: Path, hadamard: str, had_in: set[str], had_out: set[str]) -> None:
    w = gguf.GGUFWriter(out, "gauss8d")
    w.add_string("gauss8d.format_version", g.version)
    w.add_string("gauss8d.source_metadata", json.dumps(g.metadata, sort_keys=True))
    bank = codebook_bank(g)
    w.add_array("gauss8d.codebook_bank", bank.ravel().tolist())
    for base in g8d_weight_names(g):
        if hadamard == "fold" and (base in had_in or base in had_out):
            W = dequant_g8d_weight(g, base, bank[0], base in had_in, base in had_out)
            w.add_tensor(base, W.astype(np.float16))
        else:
            w.add_tensor(base, pack_g8d_weight(g, base), raw_dtype=gguf.GGMLQuantizationType.GAUSS8D)
            if base in had_in:
                w.add_bool(f"gauss8d.had_in.{base}", True)
            if base in had_out:
                w.add_bool(f"gauss8d.had_out.{base}", True)
    for n, load in plain_names(g).items():
        a = load()
        w.add_tensor(n, a.astype(np.float32))
    for n in g.tensors:
        if n.startswith("__err_hwy__/"):
            w.add_tensor(n, g.get_f32(n))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=True)
    w.close()


# ---------------------------------------------------------------------------------------------------------------
# model mode: the fork's HF converter class, fed from the .g8d

def hf_source(g: G8DFile) -> tuple[dict[str, Callable[[], np.ndarray]], dict[str, str], dict[str, tuple]]:
    """HF tensor name -> loader; HF name -> source kind; HF expert name -> (layer, kind) for GAUSS8D pass-through."""
    loaders: dict[str, Callable[[], np.ndarray]] = {}
    kinds: dict[str, str] = {}
    experts: dict[str, tuple] = {}

    def hf_name(n: str) -> str:
        if n.startswith("mtp."):
            return n
        if n.startswith("lm_head"):
            return "lm_head.weight"
        return "model.language_model." + n

    for base, load in plain_names(g).items():
        hn = hf_name(base)
        loaders[hn] = load
        t = g.tensors.get(base)
        kinds[hn] = t.dtype if t is not None else ("i8" if base + ".i8.w_i8" in g.tensors else "q4")

    # the experts of the trunk live in the slab, the MTP experts as plain spec-layout tensors
    me = g.metadata.get("mixed_experts")
    if me is not None:
        # [inferred] expert_tier 2 = Gauss8D (all 10240 experts of the release; g8d_counts = 256 per layer)
        if any(int(c) != int(me["num_experts"]) for c in me["g8d_counts"]) or \
                any(np.any(np.asarray(me.get(k, [0])) != 0) for k in ("q4_counts", "w8_counts", "mirror_counts")):
            raise G8DFormatError("only all-Gauss8D expert slabs are supported (q4 / w8 / mirror tiers are not)")
        for L in range(int(me["num_moe_layers"])):
            for kind in ("gate_up_proj", "down_proj"):
                n = f"model.language_model.layers.{L}.mlp.experts.{kind}"
                experts[n] = ("slab", L, kind)
    for base in g8d_weight_names(g):
        if ".mlp.experts." in base:
            n = base  # mtp.layers.0.mlp.experts.gate_up_proj
            experts[n] = ("tensor", base, base.rsplit(".", 1)[1])
        else:
            raise G8DFormatError(f"spec-layout Gauss8D weight outside the experts is not mapped: {base}")
    return loaders, kinds, experts


def slab_parts(g: G8DFile, L: int, e: int, kind: str):
    me = g.metadata["mixed_experts"]
    lay = me["g8d_layout"]
    # [inferred] the slab holds the layers one after another; expert_slot is the record within the layer
    r = L * int(me["num_experts"]) + int(g.get("__experts__/expert_slot")[L, e])
    rec = g.get("__experts__/g8d_slab")[r]
    o, s = lay["offsets"], lay["sizes"]
    p = "gu" if kind == "gate_up_proj" else "dn"
    M, kg, ms = lay[f"M_{p}"], lay[f"kg_{p}"], lay[f"ms_{p}"]
    w = rec[o[f"{p}_w"]:o[f"{p}_w"] + s[f"{p}_w"]].view("<i4").reshape(kg * 4, M)
    sq = rec[o[f"{p}_s"]:o[f"{p}_s"] + s[f"{p}_s"]].reshape(kg, M)
    ss = rec[o[f"{p}_ss"]:o[f"{p}_ss"] + s[f"{p}_ss"]].view("<f2").reshape(kg, ms)
    return w, sq, ss


def expert_blocks(g: G8DFile, src: tuple, n_experts: int) -> np.ndarray:
    """GAUSS8D bytes [E, M, Kg*20] of one expert family."""
    if src[0] == "slab":
        _, L, kind = src
        cbid = g.get("__experts__/cb_id")[L]
        return np.stack([pack_gauss8d(*slab_parts(g, L, e, kind), int(cbid[e])) for e in range(n_experts)])
    # MTP experts: one codebook for the tensor; which one is recorded by --mtp-codebook
    return pack_g8d_weight(g, src[1], expert_blocks.mtp_cb)  # type: ignore[attr-defined]


expert_blocks.mtp_cb = 0  # type: ignore[attr-defined]


def convert_model(g: G8DFile, hf_dir: Path, out: Path, args) -> None:
    import torch
    sys.path.insert(1, str(Path(__file__).parent))
    from conversion import get_model_class
    from conversion.base import ModelBase, ModelType, get_model_architecture

    hparams = ModelBase.load_hparams(hf_dir, False)
    if g.metadata.get("tablefree"):
        # the n-gram table was removed (TableFree base): no PLE layers
        hparams.get("text_config", hparams)["ple_layer_ids"] = []
        if "text_config" in hparams:
            hparams.pop("ple_layer_ids", None)
    arch = get_model_architecture(hparams, ModelType.TEXT)
    base_cls = get_model_class(arch)
    loaders, kinds, experts = hf_source(g)
    bank = codebook_bank(g)
    me = g.metadata.get("mixed_experts") or {}
    mtp = g.metadata.get("mtp") or {}
    n_exp = int(me.get("num_experts", mtp.get("num_experts", 0)))
    had_in_names: list[str] = []
    had_out_names: list[str] = []
    hadamard = args.hadamard

    class G8DModel(base_cls):  # type: ignore[valid-type, misc]
        model_arch = base_cls.model_arch

        def index_tensors(self, remote_hf_model_id=None):
            # what the Qwen MTP remapper sets up in its own index_tensors
            hp = {**self.hparams, **self.hparams.get("text_config", {})}
            type(self)._original_block_count = hp.get("num_hidden_layers")
            type(self).opt_num_mtp_layers = 0
            tensors = {}
            self._g8d_experts = {}
            self._g8d_kinds = {}
            for name, load in loaders.items():
                gen = (lambda load=load: torch.from_numpy(np.ascontiguousarray(load())))
                item = self.filter_tensors((name, gen))
                self._source_tensor_names[name] = item[0] if item else None
                if item:
                    tensors[item[0]] = item[1]
                    self._g8d_kinds[item[0]] = kinds[name]
            for name, src in experts.items():
                gen = (lambda: torch.zeros(1))  # never read: modify_tensors writes the GAUSS8D blocks itself
                item = self.filter_tensors((name, gen))
                self._source_tensor_names[name] = item[0] if item else None
                if item:
                    tensors[item[0]] = item[1]
                    self._g8d_experts[item[0]] = src
            return tensors

        def modify_tensors(self, data_torch, name, bid):
            src = self._g8d_experts.get(name)
            if src is None:
                yield from super().modify_tensors(data_torch, name, bid)
                return
            kind = src[2]
            is_mtp = src[0] == "tensor"
            flags = mtp if is_mtp else me
            blocks = expert_blocks(g, src, n_exp)  # [E, M, Kg*20]
            if kind == "gate_up_proj":
                half = blocks.shape[1] // 2
                parts = ((gguf.MODEL_TENSOR.FFN_GATE_EXP, blocks[:, :half]), (gguf.MODEL_TENSOR.FFN_UP_EXP, blocks[:, half:]))
                hin, hout = bool(flags.get("had_in_gu")), bool(flags.get("had_out_gu"))
            else:
                parts = ((gguf.MODEL_TENSOR.FFN_DOWN_EXP, blocks),)
                hin, hout = bool(flags.get("had_in_dn")), bool(flags.get("had_out_dn"))
            for key, b in parts:
                new_name = self.format_tensor_name(key, bid)
                if hadamard == "fold" and (hin or hout):
                    W = np.stack([dequant_from_blocks(b[e], bank, hin, hout) for e in range(b.shape[0])])
                    self.gguf_writer.add_tensor(new_name, W.astype(np.float16))
                    continue
                if hin:
                    had_in_names.append(new_name)
                if hout:
                    had_out_names.append(new_name)
                logger.info(f"{new_name}: GAUSS8D pass-through, {b.shape[0]} experts, {b.shape[1]} rows"
                            f"{' had_in' if hin else ''}{' had_out' if hout else ''}")
                self.gguf_writer.add_tensor(new_name, np.ascontiguousarray(b), raw_dtype=gguf.GGMLQuantizationType.GAUSS8D)

        def tensor_force_quant(self, name, new_name, bid, n_dims):
            if self._tensor_requires_f32(new_name, bid, n_dims):
                return gguf.GGMLQuantizationType.F32  # conv1d, routers, norms: as the HF converter keeps them
            if n_dims >= 2:
                k = self._g8d_kinds.get(name)
                if k in ("F16", "BF16", "F32") and not args.q8_all:
                    return gguf.GGMLQuantizationType.F16
                return gguf.GGMLQuantizationType.Q8_0
            return super().tensor_force_quant(name, new_name, bid, n_dims)

        def set_vocab(self):
            if args.vocab_from is None:
                super().set_vocab()
                return
            # the tokenizer of an existing GGUF of the same base model (no transformers needed)
            r = gguf.GGUFReader(args.vocab_from)
            n = 0
            for key, f in r.fields.items():
                if not key.startswith("tokenizer."):
                    continue
                vt = f.types[0]
                sub = f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
                self.gguf_writer.add_key_value(key, f.contents(), vt, sub)
                n += 1
            logger.info(f"vocab: {n} tokenizer keys from {args.vocab_from}")

        def set_gguf_parameters(self):
            super().set_gguf_parameters()
            self.gguf_writer.add_array("gauss8d.codebook_bank", bank.ravel().tolist())
            self.gguf_writer.add_string("gauss8d.format_version", g.version)
            self.gguf_writer.add_string("gauss8d.source_metadata", json.dumps(
                {k: v for k, v in g.metadata.items() if k not in ("mixed_experts",)}, sort_keys=True))

        def prepare_tensors(self):
            super().prepare_tensors()
            if args.err_hwy != "drop":
                write_err_hwy(g, self.gguf_writer)
            if had_in_names or had_out_names:
                w = self.gguf_writer
                w.add_uint32("prism.hadamard.version", 1)
                w.add_uint32("prism.hadamard.block_size", 64)
                w.add_string("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard")
                w.add_string("prism.hadamard.axis", "input-last-dimension")
                w.add_string("prism.hadamard.sign_mode", "identity")
                if had_in_names:
                    w.add_array("prism.hadamard.weight_names", [n for n in had_in_names])
                if had_out_names:
                    w.add_array("prism.hadamard.output_weight_names", [n for n in had_out_names])

    with torch.inference_mode():
        model = G8DModel(hf_dir, gguf.LlamaFileType.MOSTLY_Q8_0, out, hparams=hparams, eager=True,
                         metadata_override=None, model_name=g.metadata.get("model_name"))
        model.write()


def dequant_from_blocks(b: np.ndarray, bank: np.ndarray, had_in: bool, had_out: bool) -> np.ndarray:
    """GAUSS8D bytes [M, Kg*20] -> float32 [M, K] (numpy, for --hadamard fold)."""
    M = b.shape[0]
    blk = b.reshape(M, -1, 20)
    d = blk[:, :, 0:2].copy().view("<f2")[..., 0].astype(np.float32)
    sc = blk[:, :, 2].astype(np.float32)
    cb = blk[:, :, 3].astype(np.int64)
    idx = blk[:, :, 4:12].astype(np.int64)
    sg = blk[:, :, 12:20]
    cbh = bank.astype(np.float16).astype(np.float32)
    vals = cbh[cb[:, :, None], idx]  # [M, kg, 8, 8]
    neg = ((sg[..., None] >> np.arange(8)) & 1) == 1
    vals = np.where(neg, -vals, vals)
    W = (vals.reshape(M, -1, 64) * ((sc / np.float32(255.0)) * d)[:, :, None]).reshape(M, -1)
    if had_in:
        W = fwht64(W, axis=1)
    if had_out:
        W = fwht64(W, axis=0)
    return W


# ---------------------------------------------------------------------------------------------------------------
# err-highway sidecar

def write_err_hwy(g: G8DFile, w: gguf.GGUFWriter) -> None:
    eh = g.metadata.get("err_hwy_1h")
    if not eh:
        return
    w.add_uint32("gauss8d.err_hwy.bus_dim", int(eh["bus_dim"]))
    w.add_bool("gauss8d.err_hwy.twisted_v11", bool(g.metadata.get("err_hwy_twisted_v11", False)))
    w.add_array("gauss8d.err_hwy.layers", [int(x) for x in eh["layers"]])
    for L in eh["layers"]:
        for k in ("t", "alpha", "V", "U", "Q", "W_t", "b_t"):
            n = f"__err_hwy__/{L}.{k}"
            if n not in g.tensors:
                continue
            a = g.get_f32(n)
            # the step uses row vectors (h V, e U, e Q, e W_t); ggml_mul_mat(w, x) computes w x with w's rows
            # along ne1, so each matrix is written transposed: V^T [B, H] -> ne {H, B}, U^T, Q^T, W_t^T
            if a.ndim == 2:
                a = a.T
            w.add_tensor(f"blk.{L}.g8d_hwy_{k.lower()}", np.ascontiguousarray(a))


# ---------------------------------------------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1] if __doc__ else None)
    ap.add_argument("g8d", type=Path)
    ap.add_argument("--outfile", type=Path, required=True)
    ap.add_argument("--hf-config", type=Path, help="HF directory with config.json and tokenizer of the base model")
    ap.add_argument("--hadamard", choices=("apply", "fold"), default="apply")
    ap.add_argument("--had-in", action="append", default=[], help="raw mode: weight base name stored as W*H")
    ap.add_argument("--had-out", action="append", default=[], help="raw mode: weight base name stored as H*W")
    ap.add_argument("--err-hwy", choices=("keep", "drop"), default="keep", help="write the err-highway sidecar")
    ap.add_argument("--mtp-codebook", type=int, default=0, help="v1.1: bank entry of the MTP experts (default 0)")
    ap.add_argument("--vocab-from", type=Path, help="copy the tokenizer.* keys from this GGUF instead of the HF tokenizer")
    ap.add_argument("--q8-all", action="store_true", help="store F16-sourced matrices as Q8_0 too")
    ap.add_argument("--no-verify-codebooks", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)

    g = G8DFile(args.g8d, verify_codebooks=not args.no_verify_codebooks)
    logger.info(f"{args.g8d}: {g.version}, {len(g.tensors)} tensors, codebook bank {codebook_bank(g).shape[0]}")
    expert_blocks.mtp_cb = args.mtp_codebook  # type: ignore[attr-defined]
    if args.hf_config is None:
        convert_raw(g, args.outfile, args.hadamard, set(args.had_in), set(args.had_out))
    else:
        convert_model(g, args.hf_config, args.outfile, args)
    logger.info(f"wrote {args.outfile}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

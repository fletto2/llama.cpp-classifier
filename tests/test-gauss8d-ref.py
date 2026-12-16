#!/usr/bin/env python3
# GAUSS8D bit-exactness against the Apache-2.0 reference decoder (invram-gauss8d reference.unpack_gauss8d_ref).
#
#   python3 -I tests/test-gauss8d-ref.py --ref /path/to/invram-gauss8d --lib build/bin/libggml-base.so
#
# Random .g8d v1 tensors (written by the reference writer, read back by gguf-py's G8DFile with the spec's checks)
# are packed into GAUSS8D blocks and decoded by ggml's dequantize_row_gauss8d. The result must equal the reference
# unpack bit for bit, in F32 and after a cast to F16. The baked canonical codebook must match the reference builder.
from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "gguf-py"))
from gguf.g8d import G8DFile, pack_gauss8d, dequant_gauss8d_spec, GAUSS8D_CANONICAL_SHA256  # noqa: E402


def load_ref(ref_dir: str):
    mods = {}
    for name in ("format", "reference"):
        spec = importlib.util.spec_from_file_location(f"g8dref_{name}", os.path.join(ref_dir, "invram_gauss8d", f"{name}.py"))
        assert spec is not None and spec.loader is not None
        m = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = m  # dataclasses look the module up
        spec.loader.exec_module(m)
        mods[name] = m
    return mods["format"], mods["reference"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="invram-gauss8d checkout (read-only)")
    ap.add_argument("--lib", required=True, help="libggml-base.so of this build")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(2)
    fmt, ref = load_ref(args.ref)

    lib = ctypes.CDLL(os.path.abspath(args.lib))
    lib.dequantize_row_gauss8d.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib.ggml_gauss8d_set_codebooks.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.ggml_gauss8d_canonical_codebook.restype = ctypes.POINTER(ctypes.c_float)
    lib.ggml_gauss8d_get_codebooks.restype = ctypes.POINTER(ctypes.c_float)

    failures = 0

    # 1. the baked canonical codebook is the reference builder's, byte for byte
    canon = np.ctypeslib.as_array(lib.ggml_gauss8d_canonical_codebook(), shape=(256 * 8,)).copy().reshape(256, 8)
    built = ref.build_gauss8d_256_codebook("cpu").numpy()
    sha = hashlib.sha256(canon.astype("<f4").tobytes()).hexdigest()
    ok = sha == GAUSS8D_CANONICAL_SHA256 and np.array_equal(canon.view(np.uint32), built.view(np.uint32))
    print(f"canonical codebook: sha256 {sha[:16]}... equal to reference builder: {ok}")
    failures += not ok

    rng = np.random.default_rng(1234)
    cases = [(200, 256, "canonical"), (64, 64, "random"), (130, 512, "random"), (1, 128, "canonical")]
    with tempfile.TemporaryDirectory() as td:
        for ci, (M, K, cbkind) in enumerate(cases):
            kg = K // 64
            cb = built if cbkind == "canonical" else np.abs(rng.standard_normal((256, 8))).astype(np.float32) * 1.3
            w_u32 = rng.integers(-2**31, 2**31, size=(kg * 4, M), dtype=np.int64).astype(np.int32)
            s_q8 = rng.integers(0, 256, size=(kg, M), dtype=np.int64).astype(np.uint8)
            ss = (np.exp(rng.uniform(np.log(1e-5), np.log(4.0), size=(kg, (M + 63) // 64))) + 1e-6).astype(np.float16)

            path = os.path.join(td, f"case{ci}.g8d")
            fmt.write_g8d(path, {"w.g8d.w_u32": torch.from_numpy(w_u32), "w.g8d.s_q8": torch.from_numpy(s_q8),
                                 "w.g8d.super_s": torch.from_numpy(ss)}, cb256=torch.from_numpy(cb))
            # the reference reader accepts it, and so does ours
            with fmt.open_g8d(path) as r:
                cb_r, _ = r.get_codebook()
                exp = ref.unpack_gauss8d_ref(r.get_tensor("w.g8d.w_u32"), r.get_tensor("w.g8d.s_q8"),
                                             r.get_tensor("w.g8d.super_s"), cb256=cb_r, out_dtype=torch.float32).numpy()
                exp16 = ref.unpack_gauss8d_ref(r.get_tensor("w.g8d.w_u32"), r.get_tensor("w.g8d.s_q8"),
                                               r.get_tensor("w.g8d.super_s"), cb256=cb_r, out_dtype=torch.float16).numpy()
            with G8DFile(path) as g:
                blocks = pack_gauss8d(g.get("w.g8d.w_u32"), g.get("w.g8d.s_q8"), g.get("w.g8d.super_s"), cb_id=0)
                npy = dequant_gauss8d_spec(g.get("w.g8d.w_u32"), g.get("w.g8d.s_q8"), g.get("w.g8d.super_s"), g.codebook)
                cbank = np.ascontiguousarray(g.codebook, dtype=np.float32)

            lib.ggml_gauss8d_set_codebooks(cbank.ctypes.data, 1)
            blocks = np.ascontiguousarray(blocks)
            got = np.empty((M, K), dtype=np.float32)
            lib.dequantize_row_gauss8d(blocks.ctypes.data, got.ctypes.data, M * K)

            n_f32 = int(np.count_nonzero(got.view(np.uint32) != exp.view(np.uint32)))
            n_f16 = int(np.count_nonzero(got.astype(np.float16).view(np.uint16) != exp16.view(np.uint16)))
            n_npy = int(np.count_nonzero(npy.view(np.uint32) != exp.view(np.uint32)))
            ok = n_f32 == 0 and n_f16 == 0 and n_npy == 0
            print(f"case {ci}: M={M} K={K} codebook={cbkind}: ggml vs reference F32 mismatches {n_f32}, "
                  f"F16 mismatches {n_f16}, numpy spec decoder mismatches {n_npy}: {'OK' if ok else 'FAIL'}")
            failures += not ok

            # convert_g8d_to_gguf.py (raw mode) stores the same blocks and the codebook
            if ci == 0:
                import subprocess
                import gguf
                out = os.path.join(td, "case0.gguf")
                conv = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "convert_g8d_to_gguf.py")
                subprocess.run([sys.executable, "-I", conv, path, "--outfile", out], check=True, capture_output=True)
                rd = gguf.GGUFReader(out)
                tw = next(x for x in rd.tensors if x.name == "w")
                kv = np.asarray(rd.fields["gauss8d.codebook_bank"].contents(), dtype=np.float32)
                ok = (tw.tensor_type == gguf.GGMLQuantizationType.GAUSS8D and
                      np.array_equal(np.asarray(tw.data).reshape(-1), blocks.reshape(-1)) and
                      np.array_equal(kv.view(np.uint32), cbank.reshape(-1).view(np.uint32)))
                print(f"case {ci}: convert_g8d_to_gguf.py raw: GAUSS8D blocks and codebook bank equal: {'OK' if ok else 'FAIL'}")
                failures += not ok

            # a non-zero codebook slot decodes from that slot
            bank = np.zeros((2, 256, 8), dtype=np.float32)
            bank[1] = cbank
            lib.ggml_gauss8d_set_codebooks(bank.ctypes.data, 2)
            b1 = blocks.copy().reshape(M, kg, 20)
            b1[:, :, 3] = 1
            b1 = np.ascontiguousarray(b1)
            lib.dequantize_row_gauss8d(b1.ctypes.data, got.ctypes.data, M * K)
            n_slot = int(np.count_nonzero(got.view(np.uint32) != exp.view(np.uint32)))
            print(f"case {ci}: codebook slot 1: mismatches {n_slot}: {'OK' if n_slot == 0 else 'FAIL'}")
            failures += n_slot != 0

    lib.ggml_gauss8d_set_codebooks(None, 0)
    print("ALL OK" if failures == 0 else f"{failures} FAILURES")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

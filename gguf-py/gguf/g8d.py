# Gauss8D (.g8d) reader and GAUSS8D block packer.
#
# The .g8d v1 container and the Gauss8D-AbsVQ G64 weight layout are specified by InVRAM Labs' open
# invram-gauss8d (SPEC.md, Apache-2.0). This module re-implements the reader with the spec's mandatory safety
# checks (magic, header length, alignment, data offset, dtypes, shapes, bounds, no overlaps, finite codebook with a
# matching SHA-256) so that it needs neither torch nor the reference package, and it also accepts the header
# version "g8d-v1.1" (same container; see convert_g8d_to_gguf.py for what is inferred about that version).
#
# GAUSS8D block (ggml-common.h, 20 bytes per 64 weights of one row):
#   f16 d (the group's super-scale), u8 sc (s_q8), u8 cb (codebook id), u8 idx[8], u8 sgn[8]
from __future__ import annotations

import hashlib
import json
import mmap
import os
import struct
from dataclasses import dataclass
from typing import Any

import numpy as np

G8D_MAGIC = b"G8D\x00\x01\x00\x00\x00"
G8D_VERSIONS = ("g8d-v1", "g8d-v1.1")
MAX_HEADER_BYTES = 128 * 1024 * 1024
MAX_TENSOR_NDIM = 8

QK_GAUSS8D = 64
GAUSS8D_BLOCK_BYTES = 20
GAUSS8D_MAX_CODEBOOKS = 8
# SHA-256 of the canonical codebook (reference.build_gauss8d_256_codebook(), F32 LE bytes), baked into ggml
GAUSS8D_CANONICAL_SHA256 = "68133425a3c555e675786b4d54a88f1f555c810bdee5bf6a6a77466ea37a0fe7"

_DTYPES: dict[str, np.dtype] = {
    "F32": np.dtype("<f4"), "F16": np.dtype("<f2"), "BF16": np.dtype("<u2"),
    "I32": np.dtype("<i4"), "U32": np.dtype("<u4"), "I16": np.dtype("<i2"), "U16": np.dtype("<u2"),
    "I8": np.dtype("i1"), "U8": np.dtype("u1"), "I64": np.dtype("<i8"),
}


class G8DFormatError(ValueError):
    pass


@dataclass(frozen=True)
class G8DTensor:
    name: str
    dtype: str
    shape: tuple[int, ...]
    begin: int
    end: int


def _align_up(n: int, a: int) -> int:
    return (n + a - 1) // a * a


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


class G8DFile:
    """Bounds-checked, read-only mmap view of a .g8d file."""

    def __init__(self, path: str | os.PathLike, verify_codebooks: bool = True):
        self.path = os.fspath(path)
        fsz = os.path.getsize(self.path)
        if fsz < 16:
            raise G8DFormatError("file too small for a .g8d header")
        with open(self.path, "rb") as fh:
            if fh.read(8) != G8D_MAGIC:
                raise G8DFormatError("bad .g8d magic")
            (hlen,) = struct.unpack("<Q", fh.read(8))
            if hlen < 1 or hlen > MAX_HEADER_BYTES or 16 + hlen > fsz:
                raise G8DFormatError(f"invalid header_len={hlen}")
            raw = fh.read(hlen)
        try:
            hdr = json.loads(raw.decode("utf-8"))
        except Exception as e:
            raise G8DFormatError(f"malformed JSON header: {e}") from e
        if not isinstance(hdr, dict) or hdr.get("format_version") not in G8D_VERSIONS:
            raise G8DFormatError(f"unsupported format_version {hdr.get('format_version') if isinstance(hdr, dict) else None!r}")
        self.version: str = hdr["format_version"]
        align = hdr.get("alignment", 4096)
        if not _is_int(align) or align < 64 or align > 16 * 1024 * 1024 or (align & (align - 1)):
            raise G8DFormatError(f"invalid alignment {align!r}")
        doff = hdr.get("data_offset")
        if not _is_int(doff) or doff != _align_up(16 + hlen, align) or doff > fsz:
            raise G8DFormatError(f"invalid data_offset {doff!r}")
        meta, traw = hdr.get("metadata"), hdr.get("tensors")
        if not isinstance(meta, dict) or not isinstance(traw, dict) or not traw:
            raise G8DFormatError("header needs non-empty metadata and tensors objects")
        payload = fsz - doff
        self.tensors: dict[str, G8DTensor] = {}
        spans = []
        for name, e in traw.items():
            if not isinstance(name, str) or not name or "\x00" in name or not isinstance(e, dict):
                raise G8DFormatError(f"malformed tensor entry {name!r}")
            dt = e.get("dtype")
            if dt not in _DTYPES:
                raise G8DFormatError(f"unsupported dtype {dt!r} for {name!r}")
            shape = e.get("shape")
            if not isinstance(shape, list) or len(shape) > MAX_TENSOR_NDIM or not all(_is_int(d) and d >= 0 for d in shape):
                raise G8DFormatError(f"invalid shape for {name!r}")
            offs = e.get("data_offsets")
            if not isinstance(offs, list) or len(offs) != 2 or not all(_is_int(v) for v in offs):
                raise G8DFormatError(f"malformed data_offsets for {name!r}")
            b, en = offs
            if b < 0 or en < b or en > payload or en - b != int(np.prod(shape, dtype=np.int64)) * _DTYPES[dt].itemsize:
                raise G8DFormatError(f"out-of-bounds or mismatched byte range for {name!r}")
            self.tensors[name] = G8DTensor(name, dt, tuple(shape), b, en)
            if en > b:
                spans.append((b, en, name))
        spans.sort()
        prev = 0
        for b, en, name in spans:
            if b < prev:
                raise G8DFormatError(f"overlapping tensor payloads at {name!r}")
            prev = en
        self.metadata: dict[str, Any] = meta
        self.data_offset = doff
        self._fh = open(self.path, "rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        self._buf = np.frombuffer(self._mm, dtype=np.uint8)

        cb_name = str(meta.get("codebook_tensor", "__codebook__/cb256"))
        t = self.tensors.get(cb_name)
        if t is None or t.dtype != "F32" or t.shape != (256, 8):
            raise G8DFormatError(f"missing or invalid embedded codebook {cb_name!r}")
        sha = meta.get("codebook_sha256")
        if not isinstance(sha, str) or len(sha) != 64:
            raise G8DFormatError("missing 64-char hex metadata['codebook_sha256']")
        self.codebook = np.array(self.get(cb_name), dtype=np.float32)
        if not np.isfinite(self.codebook).all():
            raise G8DFormatError("codebook has non-finite values")
        if verify_codebooks and hashlib.sha256(self.codebook.astype("<f4").tobytes()).hexdigest() != sha:
            raise G8DFormatError("embedded codebook SHA-256 mismatch")

        # v1.1: a bank of codebooks, selected per tensor / expert by a cb_id
        self.codebook_bank: np.ndarray | None = None
        bank_name = meta.get("codebook_bank_tensor")
        if bank_name is not None:
            t = self.tensors.get(str(bank_name))
            if t is None or t.dtype != "F32" or len(t.shape) != 3 or t.shape[1:] != (256, 8) or not 1 <= t.shape[0] <= GAUSS8D_MAX_CODEBOOKS:
                raise G8DFormatError(f"invalid codebook bank {bank_name!r}")
            self.codebook_bank = np.array(self.get(str(bank_name)), dtype=np.float32)
            if not np.isfinite(self.codebook_bank).all():
                raise G8DFormatError("codebook bank has non-finite values")
            bsha = meta.get("codebook_bank_sha256")
            if verify_codebooks and isinstance(bsha, str) and hashlib.sha256(self.codebook_bank.astype("<f4").tobytes()).hexdigest() != bsha:
                raise G8DFormatError("codebook bank SHA-256 mismatch")

        eh = meta.get("err_hwy_1h")
        if eh is not None:
            if not isinstance(eh, dict) or not _is_int(eh.get("bus_dim")) or not _is_int(eh.get("hidden_size")) or not isinstance(eh.get("layers"), list):
                raise G8DFormatError("malformed err_hwy_1h metadata")
            H, B = eh["hidden_size"], eh["bus_dim"]
            for li in eh["layers"]:
                for suf, sh in (("t", (H,)), ("alpha", (B,)), ("V", (H, B)), ("U", (B, H))):
                    tn = f"__err_hwy__/{li}.{suf}"
                    if tn not in self.tensors or self.tensors[tn].shape != sh:
                        raise G8DFormatError(f"invalid or missing 1H sidecar tensor {tn!r}")

    def close(self) -> None:
        self._buf = None  # type: ignore[assignment]
        try:
            self._mm.close()
        except BufferError:
            pass
        self._fh.close()

    def __enter__(self) -> "G8DFile":
        return self

    def __exit__(self, *a) -> None:
        self.close()

    def get(self, name: str) -> np.ndarray:
        """Zero-copy read-only view (BF16 comes back as raw uint16)."""
        t = self.tensors[name]
        return self._buf[self.data_offset + t.begin:self.data_offset + t.end].view(_DTYPES[t.dtype]).reshape(t.shape)

    def get_f32(self, name: str) -> np.ndarray:
        t = self.tensors[name]
        a = self.get(name)
        if t.dtype == "BF16":
            return (a.astype(np.uint32) << 16).view(np.float32)
        return a.astype(np.float32)


def codebook_f16(cb: np.ndarray) -> np.ndarray:
    """The reference decoder rounds the codebook through fp16."""
    return np.asarray(cb, dtype=np.float32).astype(np.float16).astype(np.float32)


def pack_gauss8d(w_u32: np.ndarray, s_q8: np.ndarray, super_s: np.ndarray, cb_id: int = 0) -> np.ndarray:
    """Spec layout of one matrix W[M, K] -> GAUSS8D rows, uint8 [M, (K/64) * 20].

    w_u32: I32/U32 [Kg*4, M]; s_q8: U8 [Kg, M]; super_s: F16 [Kg, ceil(M/64)].
    """
    s_q8 = np.asarray(s_q8)
    kg, M = s_q8.shape
    if w_u32.shape != (kg * 4, M) or super_s.shape != (kg, (M + 63) // 64):
        raise G8DFormatError(f"inconsistent Gauss8D shapes {w_u32.shape} {s_q8.shape} {super_s.shape}")
    if not 0 <= cb_id < GAUSS8D_MAX_CODEBOOKS:
        raise G8DFormatError(f"codebook id {cb_id} out of range")
    ss = np.asarray(super_s).view(np.uint16)
    u32 = np.ascontiguousarray(w_u32).view(np.uint32).reshape(kg, 4, M)
    lo = (u32 & 0xFFFF).astype(np.uint16)
    hi = (u32 >> 16).astype(np.uint16)
    u16 = np.stack((lo, hi), axis=2).reshape(kg, 8, M)  # vector v = 2*i + (hi ? 1 : 0)
    out = np.empty((M, kg, GAUSS8D_BLOCK_BYTES), dtype=np.uint8)
    d = ss[:, np.arange(M) >> 6].T  # [M, kg]
    out[:, :, 0] = (d & 0xFF).astype(np.uint8)
    out[:, :, 1] = (d >> 8).astype(np.uint8)
    out[:, :, 2] = s_q8.T
    out[:, :, 3] = cb_id
    u16t = u16.transpose(2, 0, 1)  # [M, kg, 8]
    out[:, :, 4:12] = (u16t & 0xFF).astype(np.uint8)
    out[:, :, 12:20] = (u16t >> 8).astype(np.uint8)
    return out.reshape(M, kg * GAUSS8D_BLOCK_BYTES)


def dequant_gauss8d_spec(w_u32: np.ndarray, s_q8: np.ndarray, super_s: np.ndarray, cb: np.ndarray) -> np.ndarray:
    """Numpy transcription of the spec formula (fp16-rounded codebook, fp32 scale), [M, K] float32."""
    kg, M = s_q8.shape
    cbh = codebook_f16(cb)
    u32 = np.ascontiguousarray(w_u32).view(np.uint32).reshape(kg, 4, M)
    u16 = np.stack(((u32 & 0xFFFF), (u32 >> 16)), axis=2).reshape(kg, 8, M).transpose(2, 0, 1)  # [M, kg, 8]
    idx = (u16 & 0xFF).astype(np.int64)
    sg = ((u16 >> 8)[..., None] >> np.arange(8)) & 1
    vals = cbh[idx] * np.where(sg == 1, np.float32(-1.0), np.float32(1.0))  # [M, kg, 8, 8]
    scale = (s_q8.astype(np.float32) / np.float32(255.0)) * np.asarray(super_s, dtype=np.float16).astype(np.float32)[:, np.arange(M) >> 6]
    return (vals.reshape(M, kg, 64) * scale.T[:, :, None]).reshape(M, kg * 64).astype(np.float32)


def fwht64(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Orthonormal block-64 Walsh-Hadamard transform (Sylvester order), as reference.fwht64."""
    x = np.moveaxis(np.asarray(x, dtype=np.float32), axis, -1)
    shp = x.shape
    h = x.reshape(-1, 64).copy()
    step = 1
    while step < 64:
        h = h.reshape(-1, 64 // (2 * step), 2, step)
        a, b = h[:, :, 0, :], h[:, :, 1, :]
        h = np.stack((a + b, a - b), axis=2).reshape(-1, 64)
        step *= 2
    return np.moveaxis((h * np.float32(1.0 / 8.0)).reshape(shp), -1, axis)

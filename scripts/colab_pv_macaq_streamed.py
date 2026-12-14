#!/usr/bin/env python3
"""Shard-streamed PV-MACaQ builder for qwen4_exp (#640) and qwen3_next (#642 P6)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    HAS_NUMPY = False

try:
    import torch  # type: ignore

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    HAS_TORCH = False


SAFETENSORS_DTYPE_SIZES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

NORM_KEYWORDS = (
    "layernorm",
    "_norm.",
    ".norm.",
    "hc_norm",
    "ple_norm",
    "q_norm",
    "k_norm",
    "model.norm",
)

CLIP_RATIOS = (1.0, 0.98, 0.95, 0.92, 0.88, 0.84, 0.80)


@dataclass
class RawTensor:
    shape: Tuple[int, ...]
    dtype: str
    data: bytes

    def numel(self) -> int:
        out = 1
        for d in self.shape:
            out *= d
        return out


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(payload)
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: Any) -> None:
    text = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    atomic_write_bytes(path, text.encode("utf-8"))


def f32_to_bf16_bytes_py(vals: Sequence[float]) -> bytes:
    out = bytearray(len(vals) * 2)
    for i, v in enumerate(vals):
        u32 = struct.unpack("<I", struct.pack("<f", float(v)))[0]
        rounding = 0x7FFF + ((u32 >> 16) & 1)
        bf16 = ((u32 + rounding) >> 16) & 0xFFFF
        struct.pack_into("<H", out, i * 2, bf16)
    return bytes(out)


def bf16_bytes_to_f32_py(raw: bytes) -> List[float]:
    n = len(raw) // 2
    out: List[float] = []
    for i in range(n):
        (u16,) = struct.unpack_from("<H", raw, i * 2)
        out.append(struct.unpack("<f", struct.pack("<I", u16 << 16))[0])
    return out


def f32_to_bf16_u16_np(arr: Any) -> Any:
    a = np.asarray(arr, dtype=np.float32)
    u32 = np.ascontiguousarray(a).view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)


def bf16_u16_to_f32_np(arr: Any) -> Any:
    u32 = np.asarray(arr, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def bf16_round_np(arr: Any) -> Any:
    return bf16_u16_to_f32_np(f32_to_bf16_u16_np(arr))


def bf16_round_py(vals: Sequence[float]) -> List[float]:
    return bf16_bytes_to_f32_py(f32_to_bf16_bytes_py(vals))


def raw_to_f32_np(t: RawTensor) -> Any:
    if t.dtype == "BF16":
        u16 = np.frombuffer(t.data, dtype="<u2").reshape(t.shape)
        return bf16_u16_to_f32_np(u16)
    if t.dtype == "F16":
        return np.frombuffer(t.data, dtype="<f2").reshape(t.shape).astype(np.float32)
    if t.dtype == "F32":
        return np.frombuffer(t.data, dtype="<f4").reshape(t.shape).copy()
    raise ValueError(f"Unsupported float tensor dtype: {t.dtype}")


def f32_np_to_bf16_raw(arr: Any) -> RawTensor:
    u16 = f32_to_bf16_u16_np(arr).astype("<u2", copy=False)
    return RawTensor(shape=tuple(int(d) for d in u16.shape), dtype="BF16", data=u16.tobytes())


def u32_np_to_raw(arr: Any) -> RawTensor:
    u32 = np.asarray(arr, dtype="<u4")
    return RawTensor(shape=tuple(int(d) for d in u32.shape), dtype="U32", data=np.ascontiguousarray(u32).tobytes())


def write_safetensors(path: Path, tensors: Dict[str, RawTensor], metadata: Optional[Dict[str, str]] = None) -> int:
    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = metadata
    chunks: List[bytes] = []
    cursor = 0
    for name in sorted(tensors.keys()):
        t = tensors[name]
        raw = t.data
        end = cursor + len(raw)
        header[name] = {
            "dtype": t.dtype,
            "shape": list(t.shape),
            "data_offsets": [cursor, end],
        }
        chunks.append(raw)
        cursor = end
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    if pad:
        header_bytes += b" " * pad
    payload = struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)
    atomic_write_bytes(path, payload)
    return len(payload)


def read_safetensors_header(path: Path) -> Tuple[Dict[str, Any], int]:
    with open(path, "rb") as f:
        (hdr_len,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return hdr, 8 + hdr_len


def read_safetensors_tensor(path: Path, name: str, hdr: Optional[Dict[str, Any]] = None, data_offset: Optional[int] = None) -> RawTensor:
    if hdr is None or data_offset is None:
        hdr, data_offset = read_safetensors_header(path)
    meta = hdr[name]
    start, end = meta["data_offsets"]
    with open(path, "rb") as f:
        f.seek(data_offset + start)
        raw = f.read(end - start)
    return RawTensor(shape=tuple(int(d) for d in meta["shape"]), dtype=meta["dtype"], data=raw)


def _sylvester_hadamard_matrix_np(n: int) -> Any:
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.float32(math.sqrt(n))


_WHT_CACHE_NP: Dict[int, Any] = {}


def wht_blocks_np(arr: Any, block_size: int) -> Any:
    if block_size <= 1:
        return np.asarray(arr, dtype=np.float32)
    x = np.ascontiguousarray(arr, dtype=np.float32)
    orig_shape = x.shape
    cols = orig_shape[-1]
    if cols % block_size != 0:
        raise ValueError(f"Input dim {cols} not divisible by hadamard block {block_size}")
    if HAS_TORCH and os.environ.get("PV_MACAQ_USE_TORCH", "0") == "1" and x.size >= 65536:
        h_np = _WHT_CACHE_NP.get(block_size)
        if h_np is None:
            h_np = _sylvester_hadamard_matrix_np(block_size)
            _WHT_CACHE_NP[block_size] = h_np
        tx = torch.from_numpy(x.reshape(-1, block_size))
        th = torch.from_numpy(h_np)
        return (tx @ th).numpy().reshape(orig_shape)
    y = x.reshape(-1, block_size)
    step = 1
    while step < block_size:
        y = y.reshape(-1, block_size // (step * 2), 2, step)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = np.stack((a + b, a - b), axis=2)
        step *= 2
    return (y.reshape(orig_shape) * np.float32(1.0 / math.sqrt(block_size)))


def wht_blocks_py(flat: Sequence[float], rows: int, cols: int, block_size: int) -> List[float]:
    if block_size <= 1:
        return list(flat)
    scale = 1.0 / math.sqrt(block_size)
    out = list(flat)
    blocks = (rows * cols) // block_size
    for b in range(blocks):
        base = b * block_size
        step = 1
        while step < block_size:
            for i in range(0, block_size, step * 2):
                for j in range(step):
                    a = out[base + i + j]
                    c = out[base + i + j + step]
                    out[base + i + j] = a + c
                    out[base + i + j + step] = a - c
            step *= 2
        for k in range(block_size):
            out[base + k] *= scale
    return out


def pack_uint32_bits_np(codes: Any, bits: int) -> Any:
    c = np.asarray(codes, dtype=np.uint32)
    leading = c.shape[:-1]
    cols = c.shape[-1]
    flat_rows = max(1, int(np.prod(leading))) if leading else 1
    u = c.reshape(flat_rows, cols)
    if bits in (2, 4, 8):
        per_word = 32 // bits
        shifts = (np.arange(per_word, dtype=np.uint32) * np.uint32(bits)).reshape(1, 1, per_word)
        packed = np.sum(u.reshape(flat_rows, cols // per_word, per_word) << shifts, axis=-1, dtype=np.uint32)
        return packed.reshape(*leading, cols // per_word).astype(np.uint32)
    if bits == 3:
        blocks = cols // 32
        b = u.reshape(flat_rows, blocks, 32)
        s0 = (np.arange(10, dtype=np.uint32) * np.uint32(3)).reshape(1, 1, 10)
        s1 = (np.uint32(1) + np.arange(10, dtype=np.uint32) * np.uint32(3)).reshape(1, 1, 10)
        s2 = (np.uint32(2) + np.arange(10, dtype=np.uint32) * np.uint32(3)).reshape(1, 1, 10)
        u0 = np.sum(b[..., 0:10] << s0, axis=-1, dtype=np.uint32) | ((b[..., 10] & np.uint32(3)) << np.uint32(30))
        u1 = (b[..., 10] >> np.uint32(2)) | np.sum(b[..., 11:21] << s1, axis=-1, dtype=np.uint32) | ((b[..., 21] & np.uint32(1)) << np.uint32(31))
        u2 = (b[..., 21] >> np.uint32(1)) | np.sum(b[..., 22:32] << s2, axis=-1, dtype=np.uint32)
        packed = np.stack([u0, u1, u2], axis=-1).reshape(flat_rows, blocks * 3).astype(np.uint32)
        return packed.reshape(*leading, blocks * 3)
    if bits == 6:
        b4 = u.reshape(flat_rows, cols // 4, 4).astype(np.uint8)
        c0, c1, c2, c3 = b4[..., 0], b4[..., 1], b4[..., 2], b4[..., 3]
        byte0 = (c0 & 0x3F) | ((c1 & 0x03) << 6)
        byte1 = ((c1 >> 2) & 0x0F) | ((c2 & 0x0F) << 4)
        byte2 = ((c2 >> 4) & 0x03) | ((c3 & 0x3F) << 2)
        raw_bytes = np.ascontiguousarray(np.stack([byte0, byte1, byte2], axis=-1))
        words = raw_bytes.reshape(flat_rows, (cols * 6) // 8).view("<u4")
        return words.reshape(*leading, (cols * bits) // 32)
    raise ValueError(f"Unsupported quantization bit width: {bits}")


def unpack_uint32_bits_np(packed: Any, bits: int) -> Any:
    p = np.asarray(packed, dtype=np.uint32)
    leading = p.shape[:-1]
    words = p.shape[-1]
    flat_rows = max(1, int(np.prod(leading))) if leading else 1
    p2 = p.reshape(flat_rows, words)
    if bits in (2, 4, 8):
        per_word = 32 // bits
        mask = np.uint32((1 << bits) - 1)
        shifts = (np.arange(per_word, dtype=np.uint32) * np.uint32(bits)).reshape(1, 1, per_word)
        unpacked = ((p2[..., None] >> shifts) & mask).astype(np.uint8).reshape(flat_rows, words * per_word)
        return unpacked.reshape(*leading, words * per_word)
    if bits == 3:
        blocks = words // 3
        t = p2.reshape(flat_rows, blocks, 3)
        u0, u1, u2 = t[..., 0], t[..., 1], t[..., 2]
        s0 = (np.arange(10, dtype=np.uint32) * np.uint32(3)).reshape(1, 1, 10)
        s1 = (np.uint32(1) + np.arange(10, dtype=np.uint32) * np.uint32(3)).reshape(1, 1, 10)
        s2 = (np.uint32(2) + np.arange(10, dtype=np.uint32) * np.uint32(3)).reshape(1, 1, 10)
        c0 = (u0[..., None] >> s0) & np.uint32(7)
        c10 = (((u0 >> np.uint32(30)) | ((u1 & np.uint32(1)) << np.uint32(2))) & np.uint32(7))[..., None]
        c11 = (u1[..., None] >> s1) & np.uint32(7)
        c21 = (((u1 >> np.uint32(31)) | ((u2 & np.uint32(3)) << np.uint32(1))) & np.uint32(7))[..., None]
        c22 = (u2[..., None] >> s2) & np.uint32(7)
        unpacked = np.concatenate([c0, c10, c11, c21, c22], axis=-1).astype(np.uint8).reshape(flat_rows, blocks * 32)
        return unpacked.reshape(*leading, blocks * 32)
    if bits == 6:
        raw_bytes = np.ascontiguousarray(p2.astype("<u4")).view(np.uint8).reshape(flat_rows, (words * 4) // 3, 3)
        b0, b1, b2 = raw_bytes[..., 0], raw_bytes[..., 1], raw_bytes[..., 2]
        c0 = b0 & 0x3F
        c1 = ((b0 >> 6) & 0x03) | ((b1 & 0x0F) << 2)
        c2 = ((b1 >> 4) & 0x0F) | ((b2 & 0x03) << 4)
        c3 = (b2 >> 2) & 0x3F
        cols = (words * 32) // 6
        unpacked = np.stack([c0, c1, c2, c3], axis=-1).astype(np.uint8).reshape(flat_rows, cols)
        return unpacked.reshape(*leading, cols)
    raise ValueError(f"Unsupported quantization bit width: {bits}")


def pack_uint32_bits_py(codes: Sequence[int], rows: int, cols: int, bits: int) -> bytes:
    words_per_row = (cols * bits) // 32
    out = bytearray(rows * words_per_row * 4)
    w_idx = 0
    for r in range(rows):
        row = codes[r * cols : (r + 1) * cols]
        if bits in (2, 4, 8):
            per_word = 32 // bits
            for j in range(0, cols, per_word):
                acc = 0
                for k in range(per_word):
                    acc |= (int(row[j + k]) & ((1 << bits) - 1)) << (k * bits)
                struct.pack_into("<I", out, w_idx * 4, acc)
                w_idx += 1
        elif bits == 3:
            for j in range(0, cols, 32):
                b = row[j : j + 32]
                u0 = sum((b[k] & 7) << (3 * k) for k in range(10)) | ((b[10] & 3) << 30)
                u1 = ((b[10] >> 2) & 1) | sum((b[11 + k] & 7) << (1 + 3 * k) for k in range(10)) | ((b[21] & 1) << 31)
                u2 = ((b[21] >> 1) & 3) | sum((b[22 + k] & 7) << (2 + 3 * k) for k in range(10))
                struct.pack_into("<III", out, w_idx * 4, u0, u1, u2)
                w_idx += 3
        elif bits == 6:
            buf = bytearray((cols * 6) // 8)
            bi = 0
            for j in range(0, cols, 4):
                c0, c1, c2, c3 = row[j], row[j + 1], row[j + 2], row[j + 3]
                buf[bi] = (c0 & 0x3F) | ((c1 & 0x03) << 6)
                buf[bi + 1] = ((c1 >> 2) & 0x0F) | ((c2 & 0x0F) << 4)
                buf[bi + 2] = ((c2 >> 4) & 0x03) | ((c3 & 0x3F) << 2)
                bi += 3
            out[w_idx * 4 : (w_idx + words_per_row) * 4] = buf
            w_idx += words_per_row
        else:
            raise ValueError(f"Unsupported bit width: {bits}")
    return bytes(out)


def sqnr_db_np(ref: Any, recon: Any) -> float:
    r = np.asarray(ref, dtype=np.float64)
    diff = r - np.asarray(recon, dtype=np.float64)
    sig = float(np.sum(r * r))
    noise = float(np.sum(diff * diff))
    if sig <= 1e-24:
        return 100.0
    if noise <= 1e-24:
        return 120.0
    return 10.0 * math.log10(sig / noise)


def sqnr_db_py(ref: Sequence[float], recon: Sequence[float]) -> float:
    sig = sum(a * a for a in ref)
    noise = sum((a - b) * (a - b) for a, b in zip(ref, recon))
    if sig <= 1e-24:
        return 100.0
    if noise <= 1e-24:
        return 120.0
    return 10.0 * math.log10(sig / noise)


def affine_rtn_np(w: Any, bits: int, group_size: int) -> Tuple[Any, Any, Any]:
    rows, cols = w.shape
    groups = cols // group_size
    g = np.asarray(w, dtype=np.float32).reshape(rows, groups, group_size)
    q_max = float((1 << bits) - 1)
    g_min = np.min(g, axis=-1, keepdims=True)
    g_max = np.max(g, axis=-1, keepdims=True)
    scales = np.maximum((g_max - g_min) / q_max, np.float32(1e-8))
    biases = g_min
    q = np.clip(np.rint((g - biases) / scales), 0.0, q_max).astype(np.uint8)
    return q.reshape(rows, cols), scales.squeeze(-1), biases.squeeze(-1)


def affine_clip_sweep_np(w: Any, bits: int, group_size: int, ratios: Sequence[float] = CLIP_RATIOS) -> Tuple[Any, Any, Any]:
    rows, cols = w.shape
    groups = cols // group_size
    g = np.asarray(w, dtype=np.float32).reshape(rows, groups, group_size)
    q_max = float((1 << bits) - 1)
    g_min = np.min(g, axis=-1, keepdims=True)
    g_max = np.max(g, axis=-1, keepdims=True)
    mid = 0.5 * (g_min + g_max)
    half = 0.5 * (g_max - g_min)

    best_err = np.full((rows, groups), np.inf, dtype=np.float32)
    best_q = np.zeros((rows, groups, group_size), dtype=np.uint8)
    best_s = np.ones((rows, groups, 1), dtype=np.float32)
    best_b = np.zeros((rows, groups, 1), dtype=np.float32)

    for r in ratios:
        lo = mid - np.float32(r) * half
        hi = mid + np.float32(r) * half
        s = np.maximum((hi - lo) / np.float32(q_max), np.float32(1e-8))
        b = lo
        q = np.clip(np.rint((g - b) / s), 0.0, q_max)
        deq = q * s + b
        err = np.sum((g - deq) ** 2, axis=-1)
        better = err < best_err
        if np.any(better):
            best_err = np.where(better, err, best_err)
            best_s = np.where(better[..., None], s, best_s)
            best_b = np.where(better[..., None], b, best_b)
            best_q = np.where(better[..., None], q.astype(np.uint8), best_q)
    return best_q.reshape(rows, cols), best_s.squeeze(-1), best_b.squeeze(-1)


def _ls_refit_scale_bias_np(g: Any, q: Any, s: Any, b: Any) -> Tuple[Any, Any]:
    qf = q.astype(np.float32)
    q_mean = np.mean(qf, axis=-1, keepdims=True)
    g_mean = np.mean(g, axis=-1, keepdims=True)
    dq = qf - q_mean
    denom = np.sum(dq * dq, axis=-1, keepdims=True)
    num = np.sum(dq * (g - g_mean), axis=-1, keepdims=True)
    valid = denom > np.float32(1e-10)
    s_cand = np.where(valid, num / np.maximum(denom, np.float32(1e-10)), s[..., None])
    valid_pos = valid & (s_cand > np.float32(1e-8))
    b_cand = g_mean - s_cand * q_mean
    err_old = np.sum((g - (qf * s[..., None] + b[..., None])) ** 2, axis=-1, keepdims=True)
    err_new = np.sum((g - (qf * s_cand + b_cand)) ** 2, axis=-1, keepdims=True)
    take = valid_pos & (err_new < err_old)
    s_out = np.where(take, s_cand, s[..., None]).squeeze(-1)
    b_out = np.where(take, b_cand, b[..., None]).squeeze(-1)
    return s_out, b_out


def dequantize_affine_np(q: Any, scales: Any, biases: Any, group_size: int) -> Any:
    rows, cols = q.shape
    groups = cols // group_size
    qf = q.reshape(rows, groups, group_size).astype(np.float32)
    s = scales.reshape(rows, groups, 1).astype(np.float32)
    b = biases.reshape(rows, groups, 1).astype(np.float32)
    return (qf * s + b).reshape(rows, cols)


def compute_pre_scale_np(w_f32: Any) -> Any:
    col_std = np.maximum(np.std(w_f32, axis=0), np.float32(1e-8))
    raw = np.sqrt(col_std)
    mean_v = float(np.mean(raw))
    normed = raw / np.float32(mean_v) if mean_v > 1e-12 else np.ones_like(raw)
    return np.clip(normed, np.float32(1e-4), np.float32(1e4))


def quantize_affine_standard_np(w_f32: Any, bits: int, group_size: int) -> Tuple[RawTensor, RawTensor, RawTensor, float]:
    q, s, b = affine_clip_sweep_np(w_f32, bits=bits, group_size=group_size)
    s_bf16 = bf16_round_np(s)
    b_bf16 = bf16_round_np(b)
    recon = dequantize_affine_np(q, s_bf16, b_bf16, group_size)
    sqnr = sqnr_db_np(w_f32, recon)
    return u32_np_to_raw(pack_uint32_bits_np(q, bits)), f32_np_to_bf16_raw(s_bf16), f32_np_to_bf16_raw(b_bf16), sqnr


def quantize_pv_macaq_2d_np(
    w_f32: Any, bits: int, group_size: int, hadamard_block: int
) -> Dict[str, Any]:
    rows, cols = w_f32.shape
    groups = cols // group_size
    q_max = (1 << bits) - 1

    q_rtn, s_rtn, b_rtn = affine_rtn_np(w_f32, bits=bits, group_size=group_size)
    recon_rtn = dequantize_affine_np(q_rtn, bf16_round_np(s_rtn), bf16_round_np(b_rtn), group_size)
    sqnr_rtn = sqnr_db_np(w_f32, recon_rtn)

    pre_init = bf16_round_np(compute_pre_scale_np(w_f32))
    w_rot_init = wht_blocks_np(w_f32 / pre_init[None, :], hadamard_block)
    q_init, s_init, b_init = affine_clip_sweep_np(w_rot_init, bits=bits, group_size=group_size)
    s_init_bf16 = bf16_round_np(s_init)
    b_init_bf16 = bf16_round_np(b_init)
    recon_init = wht_blocks_np(dequantize_affine_np(q_init, s_init_bf16, b_init_bf16, group_size), hadamard_block) * pre_init[None, :]
    mse_init = float(np.sum((w_f32 - recon_init) ** 2))
    sqnr_before = sqnr_db_np(w_f32, recon_init)

    g_rot = w_rot_init.reshape(rows, groups, group_size)
    s_cur, b_cur = _ls_refit_scale_bias_np(g_rot, q_init.reshape(rows, groups, group_size), s_init, b_init)
    q_cur = q_init.copy()

    u_cur = wht_blocks_np(dequantize_affine_np(q_cur, s_cur, b_cur, group_size), hadamard_block)
    den = np.maximum(np.sum(u_cur * u_cur, axis=0), np.float32(1e-12))
    p_cand = np.clip(np.sum(w_f32 * u_cur, axis=0) / den, np.float32(1e-4), np.float32(1e4))
    c_mean = float(np.mean(p_cand))
    if c_mean > 1e-12:
        p_norm = np.clip(p_cand / np.float32(c_mean), np.float32(1e-4), np.float32(1e4))
        s_cur = s_cur * np.float32(c_mean)
        b_cur = b_cur * np.float32(c_mean)
    else:
        p_norm = pre_init.copy()
    pre_cur = bf16_round_np(p_norm)
    w_rot_target = wht_blocks_np(w_f32 / pre_cur[None, :], hadamard_block)
    g_target = w_rot_target.reshape(rows, groups, group_size)

    for _ in range(2):
        qg = q_cur.reshape(rows, groups, group_size).astype(np.int32)
        s3 = s_cur[..., None]
        b3 = b_cur[..., None]
        q_m1 = np.clip(qg - 1, 0, q_max)
        q_p1 = np.clip(qg + 1, 0, q_max)
        err0 = (g_target - (qg.astype(np.float32) * s3 + b3)) ** 2
        errm = (g_target - (q_m1.astype(np.float32) * s3 + b3)) ** 2
        errp = (g_target - (q_p1.astype(np.float32) * s3 + b3)) ** 2
        q_best = np.where(errm < err0, q_m1, qg)
        err_best = np.minimum(err0, errm)
        q_best = np.where(errp < err_best, q_p1, q_best)
        q_cur = q_best.astype(np.uint8).reshape(rows, cols)
        s_cur, b_cur = _ls_refit_scale_bias_np(g_target, q_best, s_cur, b_cur)

    s_cand_bf16 = bf16_round_np(s_cur)
    b_cand_bf16 = bf16_round_np(b_cur)
    recon_cand = wht_blocks_np(dequantize_affine_np(q_cur, s_cand_bf16, b_cand_bf16, group_size), hadamard_block) * pre_cur[None, :]
    mse_cand = float(np.sum((w_f32 - recon_cand) ** 2))

    if mse_cand <= mse_init:
        q_final, s_final, b_final, pre_final, recon_final = q_cur, s_cand_bf16, b_cand_bf16, pre_cur, recon_cand
    else:
        q_final, s_final, b_final, pre_final, recon_final = q_init, s_init_bf16, b_init_bf16, pre_init, recon_init

    sqnr_after = sqnr_db_np(w_f32, recon_final)
    return {
        "weight_q": q_final,
        "scales": s_final,
        "biases": b_final,
        "pre_scale": pre_final,
        "recon": recon_final,
        "sqnr_rtn_db": sqnr_rtn,
        "sqnr_before_db": sqnr_before,
        "sqnr_after_db": sqnr_after,
    }


def quantize_pv_macaq_2d_py(
    w_flat: Sequence[float], rows: int, cols: int, bits: int, group_size: int, hadamard_block: int
) -> Dict[str, Any]:
    groups = cols // group_size
    q_max = (1 << bits) - 1

    def _affine(vals: Sequence[float], clip_sweep: bool) -> Tuple[List[int], List[float], List[float]]:
        qs: List[int] = []
        sc: List[float] = []
        bi: List[float] = []
        ratios = CLIP_RATIOS if clip_sweep else (1.0,)
        for r in range(rows):
            for g_idx in range(groups):
                seg = vals[r * cols + g_idx * group_size : r * cols + (g_idx + 1) * group_size]
                lo0, hi0 = min(seg), max(seg)
                mid, half = 0.5 * (lo0 + hi0), 0.5 * (hi0 - lo0)
                best_err = float("inf")
                best_tuple = ([0] * group_size, 1e-8, 0.0)
                for ratio in ratios:
                    lo = mid - ratio * half
                    hi = mid + ratio * half
                    s = max((hi - lo) / q_max, 1e-8)
                    q_loc = [min(q_max, max(0, round((v - lo) / s))) for v in seg]
                    err = sum((v - (qq * s + lo)) ** 2 for v, qq in zip(seg, q_loc))
                    if err < best_err:
                        best_err = err
                        best_tuple = (q_loc, s, lo)
                qs.extend(best_tuple[0])
                sc.append(best_tuple[1])
                bi.append(best_tuple[2])
        return qs, sc, bi

    def _deq(qs: Sequence[int], sc: Sequence[float], bi: Sequence[float]) -> List[float]:
        out = [0.0] * (rows * cols)
        for r in range(rows):
            for g_idx in range(groups):
                s = sc[r * groups + g_idx]
                b = bi[r * groups + g_idx]
                base = r * cols + g_idx * group_size
                for k in range(group_size):
                    out[base + k] = qs[base + k] * s + b
        return out

    q_rtn, s_rtn, b_rtn = _affine(w_flat, clip_sweep=False)
    sqnr_rtn = sqnr_db_py(w_flat, _deq(q_rtn, bf16_round_py(s_rtn), bf16_round_py(b_rtn)))

    pre_raw: List[float] = []
    for c in range(cols):
        col_vals = [w_flat[r * cols + c] for r in range(rows)]
        mu = sum(col_vals) / rows
        var = sum((v - mu) ** 2 for v in col_vals) / rows
        pre_raw.append(math.sqrt(max(math.sqrt(var), 1e-8)))
    mean_p = sum(pre_raw) / cols
    pre_init = bf16_round_py([min(1e4, max(1e-4, v / mean_p if mean_p > 1e-12 else 1.0)) for v in pre_raw])

    w_scaled = [w_flat[r * cols + c] / pre_init[c] for r in range(rows) for c in range(cols)]
    w_rot = wht_blocks_py(w_scaled, rows, cols, hadamard_block)
    q_init, s_init, b_init = _affine(w_rot, clip_sweep=True)
    s_bf16 = bf16_round_py(s_init)
    b_bf16 = bf16_round_py(b_init)
    u_init = wht_blocks_py(_deq(q_init, s_bf16, b_bf16), rows, cols, hadamard_block)
    recon_init = [u_init[r * cols + c] * pre_init[c] for r in range(rows) for c in range(cols)]
    sqnr_before = sqnr_db_py(w_flat, recon_init)
    mse_init = sum((a - b) ** 2 for a, b in zip(w_flat, recon_init))

    p_cand: List[float] = []
    for c in range(cols):
        num = sum(w_flat[r * cols + c] * u_init[r * cols + c] for r in range(rows))
        den = max(sum(u_init[r * cols + c] ** 2 for r in range(rows)), 1e-12)
        p_cand.append(min(1e4, max(1e-4, num / den)))
    c_mean = sum(p_cand) / cols
    pre_cand = bf16_round_py([min(1e4, max(1e-4, v / c_mean if c_mean > 1e-12 else 1.0)) for v in p_cand])
    s_scaled = [s * c_mean for s in s_init]
    b_scaled = [b * c_mean for b in b_init]
    w_rot2 = wht_blocks_py([w_flat[r * cols + c] / pre_cand[c] for r in range(rows) for c in range(cols)], rows, cols, hadamard_block)
    q_cand = list(q_init)
    for r in range(rows):
        for g_idx in range(groups):
            s_val = s_scaled[r * groups + g_idx]
            b_val = b_scaled[r * groups + g_idx]
            base = r * cols + g_idx * group_size
            for k in range(group_size):
                cur_q = q_cand[base + k]
                tgt = w_rot2[base + k]
                best_q = cur_q
                best_e = (tgt - (cur_q * s_val + b_val)) ** 2
                for cand_q in (max(0, cur_q - 1), min(q_max, cur_q + 1)):
                    e = (tgt - (cand_q * s_val + b_val)) ** 2
                    if e < best_e:
                        best_e = e
                        best_q = cand_q
                q_cand[base + k] = best_q
    s_cand_bf16 = bf16_round_py(s_scaled)
    b_cand_bf16 = bf16_round_py(b_scaled)
    u_cand = wht_blocks_py(_deq(q_cand, s_cand_bf16, b_cand_bf16), rows, cols, hadamard_block)
    recon_cand = [u_cand[r * cols + c] * pre_cand[c] for r in range(rows) for c in range(cols)]
    mse_cand = sum((a - b) ** 2 for a, b in zip(w_flat, recon_cand))

    if mse_cand <= mse_init:
        q_f, s_f, b_f, pre_f, recon_f = q_cand, s_cand_bf16, b_cand_bf16, pre_cand, recon_cand
    else:
        q_f, s_f, b_f, pre_f, recon_f = q_init, s_bf16, b_bf16, pre_init, recon_init

    sqnr_after = sqnr_db_py(w_flat, recon_f)
    return {
        "weight": RawTensor((rows, (cols * bits) // 32), "U32", pack_uint32_bits_py(q_f, rows, cols, bits)),
        "scales": RawTensor((rows, groups), "BF16", f32_to_bf16_bytes_py(s_f)),
        "biases": RawTensor((rows, groups), "BF16", f32_to_bf16_bytes_py(b_f)),
        "pre_scale": RawTensor((cols,), "BF16", f32_to_bf16_bytes_py(pre_f)),
        "recon": recon_f,
        "sqnr_rtn_db": sqnr_rtn,
        "sqnr_before_db": sqnr_before,
        "sqnr_after_db": sqnr_after,
    }


def quantize_pv_macaq_switch_np(
    w_3d: Any, bits: int, group_size: int, hadamard_block: int
) -> Dict[str, Any]:
    num_experts, rows, cols = w_3d.shape
    w_list, s_list, b_list, pre_list, recon_list = [], [], [], [], []
    rtn_vals, before_vals, after_vals = [], [], []
    for e in range(num_experts):
        res = quantize_pv_macaq_2d_np(w_3d[e], bits=bits, group_size=group_size, hadamard_block=hadamard_block)
        w_list.append(pack_uint32_bits_np(res["weight_q"], bits))
        s_list.append(res["scales"])
        b_list.append(res["biases"])
        pre_list.append(res["pre_scale"])
        recon_list.append(res["recon"])
        rtn_vals.append(res["sqnr_rtn_db"])
        before_vals.append(res["sqnr_before_db"])
        after_vals.append(res["sqnr_after_db"])
    return {
        "weight": u32_np_to_raw(np.stack(w_list, axis=0)),
        "scales": f32_np_to_bf16_raw(np.stack(s_list, axis=0)),
        "biases": f32_np_to_bf16_raw(np.stack(b_list, axis=0)),
        "pre_scale": f32_np_to_bf16_raw(np.stack(pre_list, axis=0)),
        "recon": np.stack(recon_list, axis=0),
        "sqnr_rtn_db": sum(rtn_vals) / len(rtn_vals),
        "sqnr_before_db": sum(before_vals) / len(before_vals),
        "sqnr_after_db": sum(after_vals) / len(after_vals),
    }


def deinterleave_gate_up_proj(tensor: Any, interleaved: bool = False) -> Tuple[Any, Any]:
    if interleaved:
        return tensor[..., 0::2, :], tensor[..., 1::2, :]
    half = tensor.shape[-2] // 2
    return tensor[..., :half, :], tensor[..., half:, :]


def _deterministic_normal_np(seed: int, shape: Tuple[int, ...], scale: float = 0.08) -> Any:
    rng = np.random.default_rng(seed)
    base = rng.normal(0.0, scale, size=shape).astype(np.float32)
    if len(shape) >= 2 and shape[-1] >= 8:
        cols = shape[-1]
        outliers = np.ones((cols,), dtype=np.float32)
        outliers[0::16] = 4.5
        outliers[3::16] = 0.25
        base = base * outliers
    return base


def _deterministic_normal_py(seed: int, count: int, cols: int, scale: float = 0.08) -> List[float]:
    import random

    rng = random.Random(seed)
    out: List[float] = []
    for i in range(count):
        c = i % cols
        mult = 4.5 if c % 16 == 0 else (0.25 if c % 16 == 3 else 1.0)
        out.append(rng.gauss(0.0, scale) * mult)
    return out


def tiny_standin_config(arch: str, ple_shards: int) -> Dict[str, Any]:
    if arch == "qwen4_exp":
        return {
            "model_type": "qwen4_exp",
            "vocab_size": 256,
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": False,
            "torch_dtype": "bfloat16",
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "indexed_attention"],
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "hc_count": 4,
            "hc_lowrank": 64,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 32,
            "indexer_budget": 8,
            "indexer_compress_ratio": 2,
            "num_experts": 8,
            "num_experts_per_token": 2,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "norm_topk_prob": True,
            "decoder_sparse_step": 1,
            "ple_layer_idx": 2,
            "ple_embedding_dim": 32,
            "ple_vocab_size": 64,
            "ple_ngram_size": 1,
            "ple_num_shards": ple_shards,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
                "mrope_section": [1, 1, 2],
                "mrope_interleaved": True,
            },
        }
    return {
        "model_type": "qwen3_next",
        "vocab_size": 256,
        "hidden_size": 64,
        "num_hidden_layers": 4,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "partial_rotary_factor": 0.25,
        "linear_num_value_heads": 4,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "full_attention_interval": 4,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "norm_topk_prob": True,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }


def _emit_pv_module(
    base_name: str,
    w_2d_np: Any,
    bits: int,
    group_size: int,
    hadamard_block: int,
    out_tensors: Dict[str, RawTensor],
    modules_manifest: Dict[str, Any],
    sqnr_rows: Dict[str, Any],
    ref_out: Optional[Dict[str, Any]],
) -> None:
    if HAS_NUMPY:
        res = quantize_pv_macaq_2d_np(w_2d_np, bits=bits, group_size=group_size, hadamard_block=hadamard_block)
        out_tensors[f"{base_name}.weight"] = u32_np_to_raw(pack_uint32_bits_np(res["weight_q"], bits))
        out_tensors[f"{base_name}.scales"] = f32_np_to_bf16_raw(res["scales"])
        out_tensors[f"{base_name}.biases"] = f32_np_to_bf16_raw(res["biases"])
        out_tensors[f"{base_name}.pre_scale"] = f32_np_to_bf16_raw(res["pre_scale"])
        shape = [int(d) for d in w_2d_np.shape]
        if ref_out is not None:
            ref_out[f"{base_name}.weight"] = {"shape": shape, "values": np.asarray(res["recon"], dtype=np.float32).ravel().tolist()}
    else:
        shape, vals = w_2d_np
        rows, cols = shape
        res = quantize_pv_macaq_2d_py(vals, rows, cols, bits=bits, group_size=group_size, hadamard_block=hadamard_block)
        out_tensors[f"{base_name}.weight"] = res["weight"]
        out_tensors[f"{base_name}.scales"] = res["scales"]
        out_tensors[f"{base_name}.biases"] = res["biases"]
        out_tensors[f"{base_name}.pre_scale"] = res["pre_scale"]
        shape = [rows, cols]
        if ref_out is not None:
            ref_out[f"{base_name}.weight"] = {"shape": shape, "values": res["recon"]}

    modules_manifest[base_name] = {
        "bits": bits,
        "group_size": group_size,
        "mode": "affine",
        "hadamard_block": hadamard_block,
        "scale_dtype": "bfloat16",
        "has_bias": False,
    }
    sqnr_rows[base_name] = {
        "bits": bits,
        "shape": shape,
        "sqnr_rtn_db": round(res["sqnr_rtn_db"], 4),
        "sqnr_before_db": round(res["sqnr_before_db"], 4),
        "sqnr_after_db": round(res["sqnr_after_db"], 4),
        "delta_db": round(res["sqnr_after_db"] - res["sqnr_before_db"], 4),
    }


def _emit_pv_switch(
    base_name: str,
    w_3d_np: Any,
    bits: int,
    group_size: int,
    hadamard_block: int,
    out_tensors: Dict[str, RawTensor],
    modules_manifest: Dict[str, Any],
    sqnr_rows: Dict[str, Any],
    ref_out: Optional[Dict[str, Any]],
) -> None:
    if HAS_NUMPY:
        res = quantize_pv_macaq_switch_np(w_3d_np, bits=bits, group_size=group_size, hadamard_block=hadamard_block)
        out_tensors[f"{base_name}.weight"] = res["weight"]
        out_tensors[f"{base_name}.scales"] = res["scales"]
        out_tensors[f"{base_name}.biases"] = res["biases"]
        out_tensors[f"{base_name}.pre_scale"] = res["pre_scale"]
        shape = [int(d) for d in w_3d_np.shape]
        if ref_out is not None:
            ref_out[f"{base_name}.weight"] = {"shape": shape, "values": np.asarray(res["recon"], dtype=np.float32).ravel().tolist()}
        sqnr_rtn, sqnr_b, sqnr_a = res["sqnr_rtn_db"], res["sqnr_before_db"], res["sqnr_after_db"]
    else:
        shape3, flat_all = w_3d_np
        num_e, rows, cols = shape3
        w_b, s_b, b_b, p_b, recon_all = bytearray(), bytearray(), bytearray(), bytearray(), []
        rtn_l, b_l, a_l = [], [], []
        stride = rows * cols
        for e in range(num_e):
            res = quantize_pv_macaq_2d_py(
                flat_all[e * stride : (e + 1) * stride],
                rows, cols, bits=bits, group_size=group_size, hadamard_block=hadamard_block,
            )
            w_b.extend(res["weight"].data)
            s_b.extend(res["scales"].data)
            b_b.extend(res["biases"].data)
            p_b.extend(res["pre_scale"].data)
            recon_all.extend(res["recon"])
            rtn_l.append(res["sqnr_rtn_db"])
            b_l.append(res["sqnr_before_db"])
            a_l.append(res["sqnr_after_db"])
        out_tensors[f"{base_name}.weight"] = RawTensor((num_e, rows, (cols * bits) // 32), "U32", bytes(w_b))
        out_tensors[f"{base_name}.scales"] = RawTensor((num_e, rows, cols // group_size), "BF16", bytes(s_b))
        out_tensors[f"{base_name}.biases"] = RawTensor((num_e, rows, cols // group_size), "BF16", bytes(b_b))
        out_tensors[f"{base_name}.pre_scale"] = RawTensor((num_e, cols), "BF16", bytes(p_b))
        shape = [num_e, rows, cols]
        if ref_out is not None:
            ref_out[f"{base_name}.weight"] = {"shape": shape, "values": recon_all}
        sqnr_rtn, sqnr_b, sqnr_a = sum(rtn_l) / num_e, sum(b_l) / num_e, sum(a_l) / num_e

    modules_manifest[base_name] = {
        "bits": bits,
        "group_size": group_size,
        "mode": "affine",
        "hadamard_block": hadamard_block,
        "per_expert_pre_scale": True,
        "scale_dtype": "bfloat16",
        "has_bias": False,
    }
    sqnr_rows[base_name] = {
        "bits": bits,
        "shape": shape,
        "sqnr_rtn_db": round(sqnr_rtn, 4),
        "sqnr_before_db": round(sqnr_b, 4),
        "sqnr_after_db": round(sqnr_a, 4),
        "delta_db": round(sqnr_a - sqnr_b, 4),
    }


def _emit_affine_standard(
    base_name: str,
    w_2d: Any,
    bits: int,
    group_size: int,
    out_tensors: Dict[str, RawTensor],
    quant_map: Dict[str, Any],
    sqnr_rows: Dict[str, Any],
) -> None:
    if HAS_NUMPY:
        wq, sc, bi, sqnr = quantize_affine_standard_np(w_2d, bits=bits, group_size=group_size)
        shape = [int(d) for d in w_2d.shape]
    else:
        shape_t, vals = w_2d
        rows, cols = shape_t
        res = quantize_pv_macaq_2d_py(vals, rows, cols, bits=bits, group_size=group_size, hadamard_block=1)
        wq, sc, bi, sqnr = res["weight"], res["scales"], res["biases"], res["sqnr_after_db"]
        shape = [rows, cols]
    out_tensors[f"{base_name}.weight"] = wq
    out_tensors[f"{base_name}.scales"] = sc
    out_tensors[f"{base_name}.biases"] = bi
    quant_map[base_name] = {"bits": bits, "group_size": group_size, "mode": "affine"}
    sqnr_rows[base_name] = {
        "bits": bits,
        "shape": shape,
        "sqnr_rtn_db": round(sqnr, 4),
        "sqnr_before_db": round(sqnr, 4),
        "sqnr_after_db": round(sqnr, 4),
        "delta_db": 0.0,
    }


def _emit_bf16(name: str, arr: Any, out_tensors: Dict[str, RawTensor]) -> None:
    if HAS_NUMPY:
        out_tensors[name] = f32_np_to_bf16_raw(arr)
    else:
        shape, vals = arr
        out_tensors[name] = RawTensor(shape, "BF16", f32_to_bf16_bytes_py(vals))


def _make_weight(seed: int, shape: Tuple[int, ...], ones: bool = False) -> Any:
    if HAS_NUMPY:
        if ones:
            return np.ones(shape, dtype=np.float32)
        return _deterministic_normal_np(seed, shape)
    total = 1
    for d in shape:
        total *= d
    if ones:
        return (shape, [1.0] * total)
    cols = shape[-1]
    vals = _deterministic_normal_py(seed, total, cols)
    return (shape, vals)


def _load_or_init_progress(out_dir: Path, arch: str, bits: int, group_size: int, hadamard_block: int) -> Dict[str, Any]:
    prog_path = out_dir / "progress.json"
    if prog_path.exists():
        prog = json.loads(prog_path.read_text(encoding="utf-8"))
        if prog.get("arch") == arch and int(prog.get("bits", bits)) == bits:
            return prog
    return {
        "schema_version": 1,
        "arch": arch,
        "bits": bits,
        "group_size": group_size,
        "hadamard_block": hadamard_block,
        "completed_shards": [],
        "completed_tensors": [],
        "shard_files": [],
        "weight_map": {},
        "layer_sqnr": {},
        "modules": {},
        "quantization_overrides": {},
        "has_mtp": False,
        "status": "in_progress",
    }


def _compute_moe_bpw(modules_manifest: Dict[str, Any], bits: int, group_size: int) -> float:
    if not modules_manifest:
        return float(bits) + 32.0 / float(group_size)
    routed = [m for k, m in modules_manifest.items() if "switch_mlp." in k]
    dense = [m for k, m in modules_manifest.items() if "switch_mlp." not in k]
    overhead = 32.0 / float(group_size) + 0.02
    r_bpw = float(bits) + overhead
    d_bpw = 4.0 + overhead
    if not routed:
        return round(d_bpw, 4)
    weight = len(routed) / float(len(routed) + max(1, len(dense)))
    return round(weight * r_bpw + (1.0 - weight) * d_bpw, 4)


def _format_sqnr_markdown(arch: str, bits: int, sqnr_rows: Dict[str, Any]) -> str:
    lines = [
        f"# PV-MACaQ Per-Layer SQNR Report (`{arch}`, {bits}-bit routed)",
        "",
        "| Layer / Projection | Bits | Shape | RTN SQNR (dB) | Before Polish (dB) | After Polish (dB) | Polish Delta (dB) |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for name in sorted(sqnr_rows.keys()):
        row = sqnr_rows[name]
        lines.append(
            f"| `{name}` | {row['bits']} | `{row['shape']}` | "
            f"{row['sqnr_rtn_db']:.2f} | {row['sqnr_before_db']:.2f} | "
            f"{row['sqnr_after_db']:.2f} | {row['delta_db']:+.2f} |"
        )
    return "\n".join(lines) + "\n"


def _format_model_card(arch: str, bits: int, moe_bpw: float, sqnr_rows: Dict[str, Any], include_mtp: bool) -> str:
    avg_after = sum(r["sqnr_after_db"] for r in sqnr_rows.values()) / max(1, len(sqnr_rows))
    avg_rtn = sum(r["sqnr_rtn_db"] for r in sqnr_rows.values()) / max(1, len(sqnr_rows))
    mtp_line = "- **MTP Sidecar:** `mtp.safetensors` (8-bit affine g64)\n" if include_mtp else ""
    tier_table = (
        "| Tier | Mode | Routed Bits | Target Working Set |\n"
        "| --- | --- | ---: | ---: |\n"
        "| 24 GB | SSD Expert Streaming + PLE Disk | 2-bit | 14.0 GiB |\n"
        "| 36-48 GB | SSD Expert Streaming + PLE Disk | 2-bit | 27-36 GiB |\n"
        "| 64 GB | Resident Q2 + MTP | 2-bit | 44.8 GiB |\n"
        "| 96 GB | Resident IQ3 / PV-3bit + MTP | 3-bit | 67.2 GiB |\n"
        "| 128 GB | Resident 4-bit + MTP | 4-bit | 89.6 GiB |\n"
    )
    return (
        f"---\n"
        f"library_name: mlx\n"
        f"tags:\n- macaq\n- pv-macaq\n- {arch}\n- basalt\n"
        f"---\n\n"
        f"# {arch} PV-MACaQ ({bits}-bit routed, {moe_bpw:.2f} bpw)\n\n"
        f"Quantized with shard-streamed PV-MACaQ (block-64 Walsh-Hadamard rotation, "
        f"`pre_scale = std^0.5` mean-1 normalized, MSE clip sweep, +-1 V-step polish, "
        f"and least-squares `pre_scale` refit).\n\n"
        f"- **Mean SQNR:** {avg_after:.2f} dB (vs {avg_rtn:.2f} dB naive affine RTN)\n"
        f"- **Dense / GDN / Shared Expert:** 4-bit PV-MACaQ (g64, WHT-64)\n"
        f"- **Embed / LM Head:** 6-bit affine (g64)\n"
        f"{mtp_line}\n"
        f"{tier_table}"
    )


def _tiny_qwen4_exp_shard_tasks(cfg: Dict[str, Any]) -> List[Tuple[str, List[int], bool, bool]]:
    return [
        ("model-00001-of-00003.safetensors", [0, 1], True, False),
        ("model-00002-of-00003.safetensors", [2], False, False),
        ("model-00003-of-00003.safetensors", [3], False, True),
    ]


def _tiny_qwen3_next_shard_tasks(cfg: Dict[str, Any]) -> List[Tuple[str, List[int], bool, bool]]:
    return [
        ("model-00001-of-00002.safetensors", [0, 1], True, False),
        ("model-00002-of-00002.safetensors", [2, 3], False, True),
    ]


def _build_tiny_layer_qwen4_exp(
    layer_idx: int,
    cfg: Dict[str, Any],
    bits: int,
    group_size: int,
    hadamard_block: int,
    seed_base: int,
    out_tensors: Dict[str, RawTensor],
    modules_manifest: Dict[str, Any],
    quant_map: Dict[str, Any],
    sqnr_rows: Dict[str, Any],
    ref_out: Optional[Dict[str, Any]],
) -> None:
    p = f"model.layers.{layer_idx}"
    h = cfg["hidden_size"]
    hc_c = cfg["hc_count"]
    hc_r = cfg["hc_lowrank"]
    hc_h = hc_c * h
    e_cnt = cfg["num_experts"]
    moe_i = cfg["moe_intermediate_size"]
    sh_i = cfg["shared_expert_intermediate_size"]

    for hc_name in ("attn_hyper_connection", "mlp_hyper_connection"):
        _emit_bf16(f"{p}.{hc_name}.hc_norm.weight", _make_weight(seed_base + 1, (hc_h,), ones=True), out_tensors)
        _emit_pv_module(
            f"{p}.{hc_name}.input_mix_weight_down",
            _make_weight(seed_base + 2, (hc_r, hc_h)),
            4, group_size, hadamard_block, out_tensors, modules_manifest, sqnr_rows, ref_out,
        )
        _emit_pv_module(
            f"{p}.{hc_name}.input_mix_weight_up",
            _make_weight(seed_base + 3, (hc_h, hc_r)),
            4, group_size, hadamard_block, out_tensors, modules_manifest, sqnr_rows, ref_out,
        )
        _emit_bf16(f"{p}.{hc_name}.block_inject_weight.weight", _make_weight(seed_base + 4, (hc_c, hc_h)), out_tensors)

    is_linear = cfg["layer_types"][layer_idx] == "linear_attention"
    if is_linear:
        kh, vh = cfg["linear_num_key_heads"], cfg["linear_num_value_heads"]
        kd, vd = cfg["linear_key_head_dim"], cfg["linear_value_head_dim"]
        key_dim = kh * kd
        val_dim = vh * vd
        conv_dim = key_dim * 2 + val_dim
        kern = cfg["linear_conv_kernel_dim"]
        _emit_bf16(f"{p}.linear_attn.conv1d.weight", _make_weight(seed_base + 10, (conv_dim, kern, 1)), out_tensors)
        _emit_bf16(f"{p}.linear_attn.dt_bias", _make_weight(seed_base + 11, (vh,), ones=True), out_tensors)
        _emit_bf16(f"{p}.linear_attn.A_log", _make_weight(seed_base + 12, (vh,), ones=True), out_tensors)
        _emit_bf16(f"{p}.linear_attn.norm.weight", _make_weight(seed_base + 13, (vd,), ones=True), out_tensors)
        _emit_bf16(f"{p}.linear_attn.in_proj_a.weight", _make_weight(seed_base + 14, (vh, h)), out_tensors)
        _emit_bf16(f"{p}.linear_attn.in_proj_b.weight", _make_weight(seed_base + 15, (vh, h)), out_tensors)
        for idx, (proj, rows, cols) in enumerate((
            ("in_proj_qkv", conv_dim, h),
            ("in_proj_z", val_dim, h),
            ("out_proj", h, val_dim),
        )):
            _emit_pv_module(
                f"{p}.linear_attn.{proj}",
                _make_weight(seed_base + 20 + idx, (rows, cols)),
                4, group_size, hadamard_block, out_tensors, modules_manifest, sqnr_rows, ref_out,
            )
    else:
        nh, nkv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        _emit_bf16(f"{p}.self_attn.q_norm.weight", _make_weight(seed_base + 30, (hd,), ones=True), out_tensors)
        _emit_bf16(f"{p}.self_attn.k_norm.weight", _make_weight(seed_base + 31, (hd,), ones=True), out_tensors)
        for idx, (proj, rows, cols) in enumerate((
            ("q_proj", nh * hd * 2, h),
            ("k_proj", nkv * hd, h),
            ("v_proj", nkv * hd, h),
            ("o_proj", h, nh * hd),
        )):
            _emit_pv_module(
                f"{p}.self_attn.{proj}",
                _make_weight(seed_base + 32 + idx, (rows, cols)),
                4, group_size, hadamard_block, out_tensors, modules_manifest, sqnr_rows, ref_out,
            )
        ix_dim = (cfg["indexer_n_heads"] + cfg["indexer_kv_heads"]) * cfg["indexer_head_dim"]
        _emit_pv_module(
            f"{p}.self_attn.indexer.index_qk_proj",
            _make_weight(seed_base + 36, (ix_dim, h)),
            4, group_size, hadamard_block, out_tensors, modules_manifest, sqnr_rows, ref_out,
        )
        _emit_bf16(f"{p}.self_attn.indexer.q_layernorm.weight", _make_weight(seed_base + 37, (cfg["indexer_head_dim"],), ones=True), out_tensors)
        _emit_bf16(f"{p}.self_attn.indexer.k_layernorm.weight", _make_weight(seed_base + 38, (cfg["indexer_head_dim"],), ones=True), out_tensors)

    _emit_bf16(f"{p}.mlp.gate.weight", _make_weight(seed_base + 40, (e_cnt, h)), out_tensors)
    _emit_bf16(f"{p}.mlp.shared_expert_gate.weight", _make_weight(seed_base + 41, (1, h)), out_tensors)
    for idx, (proj, rows, cols) in enumerate((("gate_proj", sh_i, h), ("up_proj", sh_i, h), ("down_proj", h, sh_i))):
        _emit_pv_module(
            f"{p}.mlp.shared_expert.{proj}",
            _make_weight(seed_base + 42 + idx, (rows, cols)),
            4, group_size, hadamard_block, out_tensors, modules_manifest, sqnr_rows, ref_out,
        )
    for idx, (proj, rows, cols) in enumerate((("gate_proj", moe_i, h), ("up_proj", moe_i, h), ("down_proj", h, moe_i))):
        _emit_pv_switch(
            f"{p}.mlp.switch_mlp.{proj}",
            _make_weight(seed_base + 50 + idx, (e_cnt, rows, cols)),
            bits, group_size, hadamard_block, out_tensors, modules_manifest, sqnr_rows, ref_out,
        )

    if layer_idx == cfg["ple_layer_idx"]:
        ple_vocab = cfg["ple_vocab_size"]
        ple_dim = cfg["ple_embedding_dim"]
        n_shards = cfg["ple_num_shards"]
        rows_per = ple_vocab // n_shards
        _emit_bf16(f"{p}.ple.ple_proj.weight", _make_weight(seed_base + 60, (h, ple_dim)), out_tensors)
        _emit_bf16(f"{p}.ple.ple_norm.weight", _make_weight(seed_base + 61, (h,), ones=True), out_tensors)
        for s_idx in range(n_shards):
            _emit_affine_standard(
                f"{p}.ple.ple_embedding.ngram_embedding.shards.{s_idx}",
                _make_weight(seed_base + 70 + s_idx, (rows_per, ple_dim)),
                4, 32, out_tensors, quant_map, sqnr_rows,
            )


def _build_tiny_layer_qwen3_next(
    layer_idx: int,
    cfg: Dict[str, Any],
    bits: int,
    group_size: int,
    hadamard_block: int,
    seed_base: int,
    out_tensors: Dict[str, RawTensor],
    modules_manifest: Dict[str, Any],
    sqnr_rows: Dict[str, Any],
    ref_out: Optional[Dict[str, Any]],
) -> None:
    p = f"model.layers.{layer_idx}"
    h = cfg["hidden_size"]
    e_cnt = cfg["num_experts"]
    moe_i = cfg["moe_intermediate_size"]
    sh_i = cfg["shared_expert_intermediate_size"]

    _emit_bf16(f"{p}.input_layernorm.weight", _make_weight(seed_base + 1, (h,), ones=True), out_tensors)
    _emit_bf16(f"{p}.post_attention_layernorm.weight", _make_weight(seed_base + 2, (h,), ones=True), out_tensors)

    is_linear = (layer_idx + 1) % cfg["full_attention_interval"] != 0
    if is_linear:
        kh, vh = cfg["linear_num_key_heads"], cfg["linear_num_value_heads"]
        kd, vd = cfg["linear_key_head_dim"], cfg["linear_value_head_dim"]
        key_dim = kh * kd
        val_dim = vh * vd
        conv_dim = key_dim * 2 + val_dim
        kern = cfg["linear_conv_kernel_dim"]
        _emit_bf16(f"{p}.linear_attn.conv1d.weight", _make_weight(seed_base + 10, (conv_dim, kern, 1)), out_tensors)
        _emit_bf16(f"{p}.linear_attn.dt_bias", _make_weight(seed_base + 11, (vh,), ones=True), out_tensors)
        _emit_bf16(f"{p}.linear_attn.A_log", _make_weight(seed_base + 12, (vh,), ones=True), out_tensors)
        _emit_bf16(f"{p}.linear_attn.norm.weight", _make_weight(seed_base + 13, (vd,), ones=True), out_tensors)
        _emit_bf16(f"{p}.linear_attn.in_proj_ba.weight", _make_weight(seed_base + 14, (vh * 2, h)), out_tensors)
        for idx, (proj, rows, cols) in enumerate((
            ("in_proj_qkvz", key_dim * 2 + val_dim * 2, h),
            ("out_proj", h, val_dim),
        )):
            _emit_pv_module(
                f"{p}.linear_attn.{proj}",
                _make_weight(seed_base + 20 + idx, (rows, cols)),
                4, group_size, hadamard_block, out_tensors, modules_manifest, sqnr_rows, ref_out,
            )
    else:
        nh, nkv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        _emit_bf16(f"{p}.self_attn.q_norm.weight", _make_weight(seed_base + 30, (hd,), ones=True), out_tensors)
        _emit_bf16(f"{p}.self_attn.k_norm.weight", _make_weight(seed_base + 31, (hd,), ones=True), out_tensors)
        for idx, (proj, rows, cols) in enumerate((
            ("q_proj", nh * hd * 2, h),
            ("k_proj", nkv * hd, h),
            ("v_proj", nkv * hd, h),
            ("o_proj", h, nh * hd),
        )):
            _emit_pv_module(
                f"{p}.self_attn.{proj}",
                _make_weight(seed_base + 32 + idx, (rows, cols)),
                4, group_size, hadamard_block, out_tensors, modules_manifest, sqnr_rows, ref_out,
            )

    _emit_bf16(f"{p}.mlp.gate.weight", _make_weight(seed_base + 40, (e_cnt, h)), out_tensors)
    _emit_bf16(f"{p}.mlp.shared_expert_gate.weight", _make_weight(seed_base + 41, (1, h)), out_tensors)
    for idx, (proj, rows, cols) in enumerate((("gate_proj", sh_i, h), ("up_proj", sh_i, h), ("down_proj", h, sh_i))):
        _emit_pv_module(
            f"{p}.mlp.shared_expert.{proj}",
            _make_weight(seed_base + 42 + idx, (rows, cols)),
            4, group_size, hadamard_block, out_tensors, modules_manifest, sqnr_rows, ref_out,
        )
    for idx, (proj, rows, cols) in enumerate((("gate_proj", moe_i, h), ("up_proj", moe_i, h), ("down_proj", h, moe_i))):
        _emit_pv_switch(
            f"{p}.mlp.switch_mlp.{proj}",
            _make_weight(seed_base + 50 + idx, (e_cnt, rows, cols)),
            bits, group_size, hadamard_block, out_tensors, modules_manifest, sqnr_rows, ref_out,
        )


def _write_mtp_sidecar(out_dir: Path, cfg: Dict[str, Any], seed: int) -> None:
    h = cfg["hidden_size"]
    mtp_tensors: Dict[str, RawTensor] = {}
    dummy_q: Dict[str, Any] = {}
    dummy_sqnr: Dict[str, Any] = {}
    _emit_bf16("mtp.pre_fc_norm_embedding.weight", _make_weight(seed + 1, (h,), ones=True), mtp_tensors)
    _emit_bf16("mtp.pre_fc_norm_hidden.weight", _make_weight(seed + 2, (h,), ones=True), mtp_tensors)
    _emit_bf16("mtp.norm.weight", _make_weight(seed + 3, (h,), ones=True), mtp_tensors)
    _emit_affine_standard("mtp.fc", _make_weight(seed + 4, (h, h * 2)), 8, 64, mtp_tensors, dummy_q, dummy_sqnr)
    write_safetensors(out_dir / "mtp.safetensors", mtp_tensors, metadata={"format": "mlx"})


def run_tiny_standin(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = tiny_standin_config(args.arch, args.ple_shards)
    prog = _load_or_init_progress(out_dir, args.arch, args.bits, args.group_size, args.hadamard_block)

    tasks = _tiny_qwen4_exp_shard_tasks(cfg) if args.arch == "qwen4_exp" else _tiny_qwen3_next_shard_tasks(cfg)
    ref_out: Optional[Dict[str, Any]] = {} if args.ref_json else None

    for shard_name, layer_indices, include_embed, include_head in tasks:
        shard_path = out_dir / shard_name
        if shard_name in prog["completed_shards"] and shard_path.exists():
            continue

        out_tensors: Dict[str, RawTensor] = {}
        modules_manifest: Dict[str, Any] = {}
        quant_map: Dict[str, Any] = {}
        sqnr_rows: Dict[str, Any] = {}

        if include_embed:
            _emit_affine_standard(
                "model.embed_tokens",
                _make_weight(args.seed + 1, (cfg["vocab_size"], cfg["hidden_size"])),
                6, 64, out_tensors, quant_map, sqnr_rows,
            )

        for layer_idx in layer_indices:
            s_base = args.seed + 1000 * (layer_idx + 1)
            if args.arch == "qwen4_exp":
                _build_tiny_layer_qwen4_exp(
                    layer_idx, cfg, args.bits, args.group_size, args.hadamard_block, s_base,
                    out_tensors, modules_manifest, quant_map, sqnr_rows, ref_out,
                )
            else:
                _build_tiny_layer_qwen3_next(
                    layer_idx, cfg, args.bits, args.group_size, args.hadamard_block, s_base,
                    out_tensors, modules_manifest, sqnr_rows, ref_out,
                )

        if include_head:
            h = cfg["hidden_size"]
            if args.arch == "qwen4_exp":
                hc_h = cfg["hc_count"] * h
                hc_r = cfg["hc_lowrank"]
                _emit_bf16("model.hyper_connection_mixer.hc_norm.weight", _make_weight(args.seed + 9001, (hc_h,), ones=True), out_tensors)
                _emit_pv_module(
                    "model.hyper_connection_mixer.input_mix_weight_down",
                    _make_weight(args.seed + 9002, (hc_r, hc_h)),
                    4, args.group_size, args.hadamard_block, out_tensors, modules_manifest, sqnr_rows, ref_out,
                )
                _emit_pv_module(
                    "model.hyper_connection_mixer.input_mix_weight_up",
                    _make_weight(args.seed + 9003, (hc_h, hc_r)),
                    4, args.group_size, args.hadamard_block, out_tensors, modules_manifest, sqnr_rows, ref_out,
                )
            else:
                _emit_bf16("model.norm.weight", _make_weight(args.seed + 9001, (h,), ones=True), out_tensors)
            _emit_affine_standard(
                "lm_head",
                _make_weight(args.seed + 9010, (cfg["vocab_size"], h)),
                6, 64, out_tensors, quant_map, sqnr_rows,
            )

        write_safetensors(shard_path, out_tensors, metadata={"format": "mlx"})
        for key in out_tensors.keys():
            prog["weight_map"][key] = shard_name
            if key not in prog["completed_tensors"]:
                prog["completed_tensors"].append(key)
        prog["modules"].update(modules_manifest)
        prog["quantization_overrides"].update(quant_map)
        prog["layer_sqnr"].update(sqnr_rows)
        if shard_name not in prog["shard_files"]:
            prog["shard_files"].append(shard_name)
        prog["completed_shards"].append(shard_name)
        atomic_write_json(out_dir / "progress.json", prog)
        gc.collect()

    _finalize_outputs(out_dir, cfg, prog, args, include_mtp=args.include_mtp, ref_out=ref_out)


def _is_bf16_preserved_key(key: str) -> bool:
    if any(tok in key for tok in NORM_KEYWORDS):
        return True
    if key.endswith((".A_log", ".dt_bias", ".conv1d.weight")):
        return True
    if key.endswith((".mlp.gate.weight", ".shared_expert_gate.weight", ".block_inject_weight.weight")):
        return True
    if any(s in key for s in (".in_proj_a.", ".in_proj_b.", ".in_proj_ba.")):
        return True
    return False


def _layer_group_key(tensor_name: str) -> str:
    m = re.match(r"^(?:model\.|language_model\.model\.)?layers\.(\d+)\.", tensor_name)
    if m:
        return f"layer_{int(m.group(1)):04d}"
    return "non_layer"


def _normalize_src_name(name: str) -> str:
    if name.startswith("language_model.model."):
        return "model." + name[len("language_model.model.") :]
    if name.startswith("language_model.lm_head."):
        return "lm_head." + name[len("language_model.lm_head.") :]
    return name


def _collect_source_index(src_dir: Path) -> Tuple[Dict[str, Path], Dict[str, Any]]:
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    idx_path = src_dir / "model.safetensors.index.json"
    tensor_to_file: Dict[str, Path] = {}
    if idx_path.exists():
        weight_map = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
        for k, fname in weight_map.items():
            tensor_to_file[k] = src_dir / fname
    else:
        for st_path in sorted(src_dir.glob("*.safetensors")):
            if st_path.name == "mtp.safetensors":
                continue
            hdr, _ = read_safetensors_header(st_path)
            for k in hdr.keys():
                if k != "__metadata__":
                    tensor_to_file[k] = st_path
    return tensor_to_file, cfg


def _process_streamed_group(
    group_tensors: Dict[str, RawTensor],
    arch: str,
    bits: int,
    group_size: int,
    hadamard_block: int,
    ple_shards: int,
    interleaved_gate_up: bool,
    out_tensors: Dict[str, RawTensor],
    mtp_tensors: Dict[str, RawTensor],
    modules_manifest: Dict[str, Any],
    quant_map: Dict[str, Any],
    sqnr_rows: Dict[str, Any],
) -> None:
    if not HAS_NUMPY:
        raise RuntimeError("NumPy is required for full checkpoint streaming mode")

    expert_buckets: Dict[Tuple[str, str], Dict[int, Any]] = {}
    handled: set[str] = set()

    for raw_name, raw_t in sorted(group_tensors.items()):
        name = _normalize_src_name(raw_name)
        if name.startswith("mtp.") or ".mtp." in name:
            if _is_bf16_preserved_key(name):
                mtp_tensors[name] = f32_np_to_bf16_raw(raw_to_f32_np(raw_t))
            elif name.endswith(".weight"):
                arr = raw_to_f32_np(raw_t)
                if arr.ndim == 2 and arr.shape[1] % 64 == 0:
                    _emit_affine_standard(name[:-len(".weight")], arr, 8, 64, mtp_tensors, {}, sqnr_rows)
                else:
                    mtp_tensors[name] = f32_np_to_bf16_raw(arr)
            handled.add(raw_name)
            continue

        m_exp = re.match(r"^(.*\.mlp)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj|gate_up_proj)\.weight$", name)
        if m_exp:
            prefix, e_idx, proj = m_exp.group(1), int(m_exp.group(2)), m_exp.group(3)
            arr = raw_to_f32_np(raw_t)
            if proj == "gate_up_proj":
                g_arr, u_arr = deinterleave_gate_up_proj(arr, interleaved=interleaved_gate_up)
                expert_buckets.setdefault((prefix, "gate_proj"), {})[e_idx] = g_arr
                expert_buckets.setdefault((prefix, "up_proj"), {})[e_idx] = u_arr
            else:
                expert_buckets.setdefault((prefix, proj), {})[e_idx] = arr
            handled.add(raw_name)
            continue

        m_fused_sw = re.match(r"^(.*\.mlp\.(?:switch_mlp|experts))\.gate_up_proj\.weight$", name)
        if m_fused_sw:
            prefix = re.sub(r"\.experts$", ".switch_mlp", m_fused_sw.group(1))
            arr = raw_to_f32_np(raw_t)
            g_arr, u_arr = deinterleave_gate_up_proj(arr, interleaved=interleaved_gate_up)
            _emit_pv_switch(f"{prefix}.gate_proj", g_arr, bits, group_size, hadamard_block, out_tensors, modules_manifest, sqnr_rows, None)
            _emit_pv_switch(f"{prefix}.up_proj", u_arr, bits, group_size, hadamard_block, out_tensors, modules_manifest, sqnr_rows, None)
            handled.add(raw_name)
            continue

    for (prefix, proj), by_idx in sorted(expert_buckets.items()):
        stacked = np.stack([by_idx[i] for i in sorted(by_idx.keys())], axis=0)
        _emit_pv_switch(f"{prefix}.switch_mlp.{proj}", stacked, bits, group_size, hadamard_block, out_tensors, modules_manifest, sqnr_rows, None)

    for raw_name, raw_t in sorted(group_tensors.items()):
        if raw_name in handled:
            continue
        name = _normalize_src_name(raw_name)
        if not name.endswith(".weight"):
            out_tensors[name] = raw_t
            continue
        base = name[: -len(".weight")]
        arr = raw_to_f32_np(raw_t)
        if _is_bf16_preserved_key(name):
            if name.endswith(".conv1d.weight") and arr.ndim == 3 and arr.shape[1] == 1 and arr.shape[2] != 1:
                arr = np.swapaxes(arr, 1, 2)
            out_tensors[name] = f32_np_to_bf16_raw(arr)
        elif base.endswith("embed_tokens") or base == "lm_head":
            if arr.ndim == 2 and arr.shape[1] % 64 == 0:
                _emit_affine_standard(base, arr, 6, 64, out_tensors, quant_map, sqnr_rows)
            else:
                out_tensors[name] = f32_np_to_bf16_raw(arr)
        elif arch == "qwen4_exp" and "ngram_embedding" in base:
            if ".shards." in base:
                _emit_affine_standard(base, arr, 4, 32, out_tensors, quant_map, sqnr_rows)
            else:
                n_shards = max(1, min(ple_shards, arr.shape[0]))
                splits = np.array_split(arr, n_shards, axis=0)
                for s_idx, sub in enumerate(splits):
                    _emit_affine_standard(f"{base}.shards.{s_idx}", sub, 4, 32, out_tensors, quant_map, sqnr_rows)
        elif arr.ndim == 3 and ".switch_mlp." in base and arr.shape[-1] % hadamard_block == 0:
            _emit_pv_switch(base, arr, bits, group_size, hadamard_block, out_tensors, modules_manifest, sqnr_rows, None)
        elif arr.ndim == 2 and arr.shape[-1] % hadamard_block == 0 and arr.shape[-1] % group_size == 0:
            _emit_pv_module(base, arr, 4, group_size, hadamard_block, out_tensors, modules_manifest, sqnr_rows, None)
        else:
            out_tensors[name] = f32_np_to_bf16_raw(arr)


def run_streamed_checkpoint(args: argparse.Namespace) -> None:
    src_dir = Path(args.src_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tensor_to_file, cfg = _collect_source_index(src_dir)
    prog = _load_or_init_progress(out_dir, args.arch, args.bits, args.group_size, args.hadamard_block)

    groups: Dict[str, List[str]] = {}
    for k in sorted(tensor_to_file.keys()):
        groups.setdefault(_layer_group_key(k), []).append(k)

    group_names = sorted(groups.keys())
    total_groups = max(1, len(group_names))
    mtp_tensors: Dict[str, RawTensor] = {}

    for g_idx, g_name in enumerate(group_names):
        shard_name = f"model-{g_idx + 1:05d}-of-{total_groups:05d}.safetensors"
        shard_path = out_dir / shard_name
        if shard_name in prog["completed_shards"] and shard_path.exists():
            continue

        loaded: Dict[str, RawTensor] = {}
        by_src_file: Dict[Path, List[str]] = {}
        for k in groups[g_name]:
            by_src_file.setdefault(tensor_to_file[k], []).append(k)
        for st_file, keys in by_src_file.items():
            hdr, data_offset = read_safetensors_header(st_file)
            for k in keys:
                loaded[k] = read_safetensors_tensor(st_file, k, hdr=hdr, data_offset=data_offset)

        out_tensors: Dict[str, RawTensor] = {}
        modules_manifest: Dict[str, Any] = {}
        quant_map: Dict[str, Any] = {}
        sqnr_rows: Dict[str, Any] = {}
        _process_streamed_group(
            loaded,
            arch=args.arch,
            bits=args.bits,
            group_size=args.group_size,
            hadamard_block=args.hadamard_block,
            ple_shards=args.ple_shards,
            interleaved_gate_up=(args.gate_up_layout == "interleaved"),
            out_tensors=out_tensors,
            mtp_tensors=mtp_tensors,
            modules_manifest=modules_manifest,
            quant_map=quant_map,
            sqnr_rows=sqnr_rows,
        )
        del loaded
        if out_tensors:
            write_safetensors(shard_path, out_tensors, metadata={"format": "mlx"})
            for key in out_tensors.keys():
                prog["weight_map"][key] = shard_name
                if key not in prog["completed_tensors"]:
                    prog["completed_tensors"].append(key)
            if shard_name not in prog["shard_files"]:
                prog["shard_files"].append(shard_name)
        if mtp_tensors and args.include_mtp:
            mtp_path = out_dir / "mtp.safetensors"
            if mtp_path.exists():
                hdr, off = read_safetensors_header(mtp_path)
                for k in hdr.keys():
                    if k != "__metadata__" and k not in mtp_tensors:
                        mtp_tensors[k] = read_safetensors_tensor(mtp_path, k, hdr=hdr, data_offset=off)
            write_safetensors(mtp_path, mtp_tensors, metadata={"format": "mlx"})
            prog["has_mtp"] = True
            mtp_tensors.clear()
        prog["modules"].update(modules_manifest)
        prog["quantization_overrides"].update(quant_map)
        prog["layer_sqnr"].update(sqnr_rows)
        prog["completed_shards"].append(shard_name)
        atomic_write_json(out_dir / "progress.json", prog)
        gc.collect()

    has_mtp = bool(prog.get("has_mtp")) or (out_dir / "mtp.safetensors").exists()
    _finalize_outputs(out_dir, cfg, prog, args, include_mtp=(has_mtp and args.include_mtp), ref_out=None)


def _finalize_outputs(
    out_dir: Path,
    cfg: Dict[str, Any],
    prog: Dict[str, Any],
    args: argparse.Namespace,
    include_mtp: bool,
    ref_out: Optional[Dict[str, Any]],
) -> None:
    if include_mtp and args.tiny_standin and not (out_dir / "mtp.safetensors").exists():
        _write_mtp_sidecar(out_dir, cfg, args.seed + 5000)

    modules_manifest = prog["modules"]
    quant_overrides = prog["quantization_overrides"]
    moe_bpw = _compute_moe_bpw(modules_manifest, args.bits, args.group_size)

    quant_cfg: Dict[str, Any] = {
        "bits": 4,
        "group_size": args.group_size,
        "mode": "affine",
    }
    quant_cfg.update(quant_overrides)

    out_cfg = dict(cfg)
    out_cfg["quantization"] = quant_cfg
    if include_mtp:
        out_cfg["mlx_lm_extra_tensors"] = {"mtp_file": "mtp.safetensors"}
    out_cfg["macaq_quantization"] = {
        "version": 1,
        "alpha": args.alpha,
        "moe_bpw": moe_bpw,
        "bits": args.bits,
        "group_size": args.group_size,
        "hadamard_block": args.hadamard_block,
        "per_expert_pre_scale": True,
        "modules": modules_manifest,
    }
    atomic_write_json(out_dir / "config.json", out_cfg)

    total_bytes = 0
    for sf in prog["shard_files"]:
        p = out_dir / sf
        if p.exists():
            total_bytes += p.stat().st_size
    atomic_write_json(
        out_dir / "model.safetensors.index.json",
        {"metadata": {"total_size": total_bytes}, "weight_map": prog["weight_map"]},
    )

    sqnr_rows = prog["layer_sqnr"]
    atomic_write_bytes(out_dir / "sqnr_report.md", _format_sqnr_markdown(args.arch, args.bits, sqnr_rows).encode("utf-8"))
    atomic_write_bytes(out_dir / "README.md", _format_model_card(args.arch, args.bits, moe_bpw, sqnr_rows, include_mtp).encode("utf-8"))

    if ref_out is not None and args.ref_json:
        atomic_write_json(Path(args.ref_json), ref_out)

    prog["status"] = "completed"
    atomic_write_json(out_dir / "progress.json", prog)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Shard-streamed Colab PV-MACaQ builder")
    parser.add_argument("--arch", choices=("qwen4_exp", "qwen3_next"), default="qwen4_exp")
    parser.add_argument("--bits", type=int, choices=(2, 3, 4), default=3)
    parser.add_argument("--group-size", type=int, choices=(32, 64, 128), default=64)
    parser.add_argument("--hadamard-block", type=int, choices=(32, 64, 128), default=64)
    parser.add_argument("--alpha", type=float, default=0.75)
    parser.add_argument("--src-dir", type=str, default=None)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--tiny-standin", action="store_true")
    parser.add_argument("--include-mtp", action="store_true", default=True)
    parser.add_argument("--no-mtp", dest="include_mtp", action="store_false")
    parser.add_argument("--ple-shards", type=int, default=4)
    parser.add_argument("--max-shard-bytes", type=int, default=4_500_000_000)
    parser.add_argument("--gate-up-layout", choices=("split", "interleaved"), default="split")
    parser.add_argument("--ref-json", type=str, default=None)
    parser.add_argument("--seed", type=int, default=640)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.tiny_standin:
        run_tiny_standin(args)
        return 0
    if not args.src_dir:
        raise SystemExit("Either --tiny-standin or --src-dir must be provided")
    run_streamed_checkpoint(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

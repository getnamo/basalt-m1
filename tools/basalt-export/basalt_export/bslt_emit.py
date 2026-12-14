"""Pure-Python RFC-001 (.bslt) artifact emitter compatible with scripts/bslt_header_parser.py and Swift BSLTReader."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

BSLT_PAGE_ALIGNMENT = 16384
BSLT_FIXED_HEADER_BYTES = 160
BSLT_HEADER_CRC_OFFSET = 96
BSLT_META_SHA_OFFSET = 104
BSLT_META_SHA_LEN = 32
BSLT_QUANT_DESC_BYTES = 64
BSLT_UNSET_U64 = (1 << 64) - 1
BSLT_UNSET_U32 = (1 << 32) - 1

BSLT_HEADER_FMT = "<4sHHHHIIIQQIIQQQQQQII32s24s"
BSLT_TENSOR_FMT = "<IHBBIIQQQ32s"
BSLT_QUANT_FMT = "<HBBIIIQQQQQQ"

BSLT_TLV_BASALT_LOCK_DIGEST = 3
BSLT_TLV_DECLARATIVE_IR = 4
BSLT_TLV_MODEL_CONFIG_JSON = 5

BSLT_FLAG_HAS_QUANT = 1 << 1
BSLT_FLAG_HAS_DECLARATIVE_IR = 1 << 2
BSLT_FLAG_HAS_LOCK_DIGEST = 1 << 3

DTYPE_IDS: dict[str, int] = {
    "bool": 0,
    "uint8": 1,
    "uint16": 2,
    "uint32": 3,
    "uint64": 4,
    "int8": 5,
    "int16": 6,
    "int32": 7,
    "int64": 8,
    "float16": 9,
    "bfloat16": 10,
    "float32": 11,
    "float64": 12,
    "fp8_e4m3": 13,
    "q_packed_u32": 14,
}

QUANT_SCHEME_IDS: dict[str, int] = {
    "dense": 0,
    "affine": 1,
    "mxfp4": 2,
    "nvfp4": 3,
    "nf4": 4,
    "macaq_affine": 5,
    "macaq_learned_levels": 6,
    "macaq_vector_codebook": 7,
    "macaq_mxfp4": 8,
    "flatquant": 9,
    "lirquant": 10,
    "moe_expert_packed": 11,
}


@dataclass(frozen=True)
class TensorPayload:
    name: str
    dtype: str
    shape: tuple[int, ...]
    data: bytes
    flags: int = 0
    quant_descriptor_index: int | None = None


@dataclass(frozen=True)
class QuantDescriptorSpec:
    scheme: str
    bits: int
    hadamard_block: int = 0
    group_size: int = 0
    subspace_dim: int = 0
    aux_dim: int = 0
    primary_tensor_index: int | None = None
    scale_tensor_index: int | None = None
    zero_point_tensor_index: int | None = None
    rotation_a_tensor_index: int | None = None
    rotation_b_tensor_index: int | None = None
    moe_expert_stride_bytes: int = 0


def align_up(value: int, alignment: int = BSLT_PAGE_ALIGNMENT) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def compute_merkle_root(payload: bytes | memoryview) -> bytes:
    mv = memoryview(payload)
    count = len(mv) // BSLT_PAGE_ALIGNMENT
    if count == 0:
        return hashlib.sha256(b"").digest()
    nodes = [
        hashlib.sha256(b"\x00" + mv[i * BSLT_PAGE_ALIGNMENT : (i + 1) * BSLT_PAGE_ALIGNMENT]).digest()
        for i in range(count)
    ]
    while len(nodes) > 1:
        nxt = [hashlib.sha256(b"\x01" + nodes[i] + nodes[i + 1]).digest() for i in range(0, len(nodes) - 1, 2)]
        if len(nodes) % 2 == 1:
            nxt.append(nodes[-1])
        nodes = nxt
    return nodes[0]


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def pack_float32_tensor(
    name: str, shape: Sequence[int], values: Sequence[float], flags: int = 0, quant_index: int | None = None
) -> TensorPayload:
    expected = 1
    for d in shape:
        expected *= d
    if len(values) != expected:
        raise ValueError(f"Tensor '{name}' shape {tuple(shape)} expects {expected} elements, got {len(values)}")
    raw = struct.pack(f"<{expected}f", *[float(v) for v in values]) if expected > 0 else b""
    return TensorPayload(name=name, dtype="float32", shape=tuple(shape), data=raw, flags=flags, quant_descriptor_index=quant_index)


def pack_int32_tensor(
    name: str, shape: Sequence[int], values: Sequence[int], flags: int = 0, quant_index: int | None = None
) -> TensorPayload:
    expected = 1
    for d in shape:
        expected *= d
    if len(values) != expected:
        raise ValueError(f"Tensor '{name}' shape {tuple(shape)} expects {expected} elements, got {len(values)}")
    raw = struct.pack(f"<{expected}i", *[int(v) for v in values]) if expected > 0 else b""
    return TensorPayload(name=name, dtype="int32", shape=tuple(shape), data=raw, flags=flags, quant_descriptor_index=quant_index)


def pack_uint32_tensor(
    name: str, shape: Sequence[int], values: Sequence[int], flags: int = 0, quant_index: int | None = None
) -> TensorPayload:
    expected = 1
    for d in shape:
        expected *= d
    if len(values) != expected:
        raise ValueError(f"Tensor '{name}' shape {tuple(shape)} expects {expected} elements, got {len(values)}")
    raw = struct.pack(f"<{expected}I", *[int(v) & 0xFFFFFFFF for v in values]) if expected > 0 else b""
    return TensorPayload(name=name, dtype="uint32", shape=tuple(shape), data=raw, flags=flags, quant_descriptor_index=quant_index)


def pack_affine_q4_tensor(
    base_name: str,
    rows: int,
    cols: int,
    values: Sequence[float],
    group_size: int = 32,
    quant_index: int | None = None,
) -> tuple[TensorPayload, TensorPayload, TensorPayload, list[float]]:
    """Quantize a [rows, cols] matrix to MLX-compatible 4-bit affine uint32 + float32 scales/biases."""
    if cols % group_size != 0 or group_size % 8 != 0:
        raise ValueError(f"cols={cols} must be divisible by group_size={group_size}, and group_size divisible by 8")
    if len(values) != rows * cols:
        raise ValueError(f"Expected {rows * cols} values, got {len(values)}")

    groups_per_row = cols // group_size
    packed_per_row = cols // 8
    packed_u32: list[int] = [0] * (rows * packed_per_row)
    scales: list[float] = []
    biases: list[float] = []
    dequantized: list[float] = [0.0] * (rows * cols)

    for r in range(rows):
        row_off = r * cols
        for g in range(groups_per_row):
            g_off = row_off + g * group_size
            chunk = [float(values[g_off + idx]) for idx in range(group_size)]
            lo = min(chunk)
            hi = max(chunk)
            scale = (hi - lo) / 15.0 if hi > lo else 1.0
            bias = lo
            scales.append(scale)
            biases.append(bias)
            for idx, val in enumerate(chunk):
                q = max(0, min(15, int(round((val - bias) / scale))))
                dequantized[g_off + idx] = q * scale + bias
                col = g * group_size + idx
                word_idx = r * packed_per_row + (col // 8)
                nibble_shift = (col % 8) * 4
                packed_u32[word_idx] |= (q & 0xF) << nibble_shift

    w_tensor = pack_uint32_tensor(f"{base_name}.qweight", (rows, packed_per_row), packed_u32, quant_index=quant_index)
    s_tensor = pack_float32_tensor(f"{base_name}.scales", (rows, groups_per_row), scales, flags=2, quant_index=quant_index)
    b_tensor = pack_float32_tensor(f"{base_name}.biases", (rows, groups_per_row), biases, flags=2, quant_index=quant_index)
    return w_tensor, s_tensor, b_tensor, dequantized


def _encode_tlvs(tlvs: Sequence[tuple[int, int, bytes]]) -> bytes:
    buf = bytearray()
    for t_id, t_flags, payload in tlvs:
        buf.extend(struct.pack("<HHI", t_id, t_flags, len(payload)))
        buf.extend(payload)
        pad = (8 - (len(payload) % 8)) % 8
        if pad:
            buf.extend(b"\x00" * pad)
    return bytes(buf)


def _encode_quant_descriptors(quants: Sequence[QuantDescriptorSpec]) -> bytes:
    buf = bytearray()
    for q in quants:
        if q.scheme not in QUANT_SCHEME_IDS:
            raise ValueError(f"Unknown quant scheme '{q.scheme}'")
        buf.extend(
            struct.pack(
                BSLT_QUANT_FMT,
                QUANT_SCHEME_IDS[q.scheme],
                q.bits,
                q.hadamard_block,
                q.group_size,
                q.subspace_dim,
                q.aux_dim,
                BSLT_UNSET_U64 if q.primary_tensor_index is None else q.primary_tensor_index,
                BSLT_UNSET_U64 if q.scale_tensor_index is None else q.scale_tensor_index,
                BSLT_UNSET_U64 if q.zero_point_tensor_index is None else q.zero_point_tensor_index,
                BSLT_UNSET_U64 if q.rotation_a_tensor_index is None else q.rotation_a_tensor_index,
                BSLT_UNSET_U64 if q.rotation_b_tensor_index is None else q.rotation_b_tensor_index,
                q.moe_expert_stride_bytes,
            )
        )
    return bytes(buf)


def _encode_tensor_descriptors(
    tensors: Sequence[TensorPayload],
    offsets: Sequence[int],
    padded_lengths: Sequence[int],
) -> bytes:
    buf = bytearray()
    for tensor, d_off, p_len in zip(tensors, offsets, padded_lengths):
        name_bytes = tensor.name.encode("utf-8")
        if not name_bytes or b"\x00" in name_bytes or len(tensor.shape) >= 16:
            raise ValueError(f"Invalid tensor descriptor '{tensor.name}'")
        if tensor.dtype not in DTYPE_IDS:
            raise ValueError(f"Unsupported dtype '{tensor.dtype}' on tensor '{tensor.name}'")
        raw_bytes = 72 + len(tensor.shape) * 8 + len(name_bytes)
        rec_bytes = align_up(raw_bytes, 8)
        q_idx = BSLT_UNSET_U32 if tensor.quant_descriptor_index is None else tensor.quant_descriptor_index
        p_sha = hashlib.sha256(tensor.data).digest()
        buf.extend(
            struct.pack(
                BSLT_TENSOR_FMT,
                rec_bytes,
                len(name_bytes),
                len(tensor.shape),
                DTYPE_IDS[tensor.dtype],
                q_idx,
                tensor.flags,
                d_off,
                len(tensor.data),
                p_len,
                p_sha,
            )
        )
        if tensor.shape:
            buf.extend(struct.pack(f"<{len(tensor.shape)}Q", *tensor.shape))
        buf.extend(name_bytes)
        if rec_bytes > raw_bytes:
            buf.extend(b"\x00" * (rec_bytes - raw_bytes))
    return bytes(buf)


def emit_bslt(
    output_path: Path | str,
    ir_graph: dict[str, Any],
    tensors: Sequence[TensorPayload],
    config_dict: dict[str, Any] | None = None,
    quant_descriptors: Sequence[QuantDescriptorSpec] = (),
    extra_tlvs: Sequence[tuple[int, int, bytes]] = (),
) -> dict[str, Any]:
    """Emit an RFC-001 .bslt file with TLV type 4 (declarative_ir) and TLV type 5 (model_config_json)."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sorted_tensors = sorted(tensors, key=lambda t: t.name)
    ir_bytes = canonical_json_bytes(ir_graph)
    cfg_payload = config_dict if config_dict is not None else {
        "model_type": ir_graph["model_name"],
        "architectures": [ir_graph["model_name"]],
        "trust_remote_code": True,
    }
    cfg_bytes = canonical_json_bytes(cfg_payload)

    tlvs: list[tuple[int, int, bytes]] = [
        (BSLT_TLV_DECLARATIVE_IR, 0, ir_bytes),
        (BSLT_TLV_MODEL_CONFIG_JSON, 0, cfg_bytes),
        *extra_tlvs,
    ]
    tlv_blob = _encode_tlvs(tlvs)
    quant_blob = _encode_quant_descriptors(quant_descriptors)

    padded_lengths = [align_up(len(t.data), BSLT_PAGE_ALIGNMENT) for t in sorted_tensors]
    payload_total = sum(padded_lengths)

    probe_tensor_blob = _encode_tensor_descriptors(
        sorted_tensors, [BSLT_PAGE_ALIGNMENT] * len(sorted_tensors), padded_lengths
    )
    tlv_off = BSLT_FIXED_HEADER_BYTES if tlvs else 0
    t_off_raw = BSLT_FIXED_HEADER_BYTES + len(tlv_blob)
    tensor_off = t_off_raw if sorted_tensors else 0
    q_off_raw = t_off_raw + len(probe_tensor_blob)
    quant_off = q_off_raw if quant_descriptors else 0
    payload_base = align_up(max(BSLT_PAGE_ALIGNMENT, q_off_raw + len(quant_blob)), BSLT_PAGE_ALIGNMENT)

    offsets: list[int] = []
    cursor = payload_base
    for p_len in padded_lengths:
        offsets.append(cursor)
        cursor += p_len
    tensor_blob = _encode_tensor_descriptors(sorted_tensors, offsets, padded_lengths)

    flags = BSLT_FLAG_HAS_DECLARATIVE_IR
    if quant_descriptors:
        flags |= BSLT_FLAG_HAS_QUANT
    if any(t_id == BSLT_TLV_BASALT_LOCK_DIGEST for t_id, _, _ in tlvs):
        flags |= BSLT_FLAG_HAS_LOCK_DIGEST

    envelope = bytearray(payload_base)
    header_prefix = struct.pack(
        BSLT_HEADER_FMT,
        b"BSLT",
        1,
        0,
        0,
        BSLT_FIXED_HEADER_BYTES,
        flags,
        BSLT_PAGE_ALIGNMENT,
        len(tlvs),
        tlv_off,
        len(tlv_blob),
        len(sorted_tensors),
        len(quant_descriptors),
        tensor_off,
        quant_off,
        payload_base,
        payload_total,
        0,
        0,
        0,
        0,
        b"\x00" * 32,
        b"\x00" * 24,
    )
    envelope[:BSLT_FIXED_HEADER_BYTES] = header_prefix
    if tlv_blob:
        envelope[tlv_off : tlv_off + len(tlv_blob)] = tlv_blob
    if tensor_blob:
        envelope[tensor_off : tensor_off + len(tensor_blob)] = tensor_blob
    if quant_blob:
        envelope[quant_off : quant_off + len(quant_blob)] = quant_blob

    crc32 = zlib.crc32(envelope[:BSLT_HEADER_CRC_OFFSET]) & 0xFFFFFFFF
    struct.pack_into("<I", envelope, BSLT_HEADER_CRC_OFFSET, crc32)

    meta_sha = hashlib.sha256(
        bytes(envelope[:BSLT_META_SHA_OFFSET])
        + b"\x00" * BSLT_META_SHA_LEN
        + bytes(envelope[BSLT_META_SHA_OFFSET + BSLT_META_SHA_LEN : payload_base])
    ).digest()
    envelope[BSLT_META_SHA_OFFSET : BSLT_META_SHA_OFFSET + BSLT_META_SHA_LEN] = meta_sha

    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.tmp-", dir=str(out_path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(envelope)
            for tensor, p_len in zip(sorted_tensors, padded_lengths):
                if tensor.data:
                    handle.write(tensor.data)
                pad = p_len - len(tensor.data)
                if pad > 0:
                    handle.write(b"\x00" * pad)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, out_path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)

    return {
        "output_path": str(out_path),
        "payload_base_offset": payload_base,
        "payload_total_bytes": payload_total,
        "tensor_count": len(sorted_tensors),
        "tlv_count": len(tlvs),
        "header_crc32": f"0x{crc32:08x}",
        "metadata_sha256": meta_sha.hex(),
    }

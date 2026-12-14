#!/usr/bin/env python3
"""Zero-dependency reference parser and validator for RFC-001 (.bslt) artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import zlib
from pathlib import Path

PAGE_ALIGNMENT = 16384
FIXED_HEADER_BYTES = 160
HEADER_CRC_OFFSET = 96
META_SHA_OFFSET = 104
META_SHA_LEN = 32
QUANT_DESC_BYTES = 64
TRAILER_BYTES = 144
UNSET_U64 = (1 << 64) - 1
UNSET_U32 = (1 << 32) - 1
HEADER_FMT = "<4sHHHHIIIQQIIQQQQQQII32s24s"
TENSOR_FMT = "<IHBBIIQQQ32s"
QUANT_FMT = "<HBBIIIQQQQQQ"
TRAILER_FMT = "<4sI32s32s64s8s"

TLV_NAMES = {
    1: "inferred_model_spec", 2: "default_yaml_profile", 3: "basalt_lock_digest",
    4: "declarative_ir", 5: "model_config_json", 6: "tokenizer_bundle",
    7: "quantization_config_json", 8: "custom_extension",
}
DTYPE_NAMES = {
    0: "bool", 1: "uint8", 2: "uint16", 3: "uint32", 4: "uint64",
    5: "int8", 6: "int16", 7: "int32", 8: "int64", 9: "float16",
    10: "bfloat16", 11: "float32", 12: "float64", 13: "fp8_e4m3", 14: "q_packed_u32",
}
QUANT_SCHEMES = {
    0: "dense", 1: "affine", 2: "mxfp4", 3: "nvfp4", 4: "nf4",
    5: "macaq_affine", 6: "macaq_learned_levels", 7: "macaq_vector_codebook",
    8: "macaq_mxfp4", 9: "flatquant", 10: "lirquant", 11: "moe_expert_packed",
}


class BSLTParseError(ValueError):
    pass


def align_up(value: int, alignment: int = PAGE_ALIGNMENT) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def compute_merkle_root(payload: memoryview) -> bytes:
    count = len(payload) // PAGE_ALIGNMENT
    if count == 0:
        return hashlib.sha256(b"").digest()
    nodes = [
        hashlib.sha256(b"\x00" + payload[i * PAGE_ALIGNMENT : (i + 1) * PAGE_ALIGNMENT]).digest()
        for i in range(count)
    ]
    while len(nodes) > 1:
        nxt = [hashlib.sha256(b"\x01" + nodes[i] + nodes[i + 1]).digest() for i in range(0, len(nodes) - 1, 2)]
        if len(nodes) % 2 == 1:
            nxt.append(nodes[-1])
        nodes = nxt
    return nodes[0]


def parse_header(buf: memoryview, file_size: int) -> dict:
    if len(buf) < FIXED_HEADER_BYTES:
        raise BSLTParseError(f"truncated header: {len(buf)} < {FIXED_HEADER_BYTES}")
    (
        magic, v_maj, v_min, v_patch, hdr_size, flags, page_size,
        tlv_count, tlv_off, tlv_bytes, tensor_count, quant_count,
        tensor_off, quant_off, payload_base, payload_total,
        trailer_off, trailer_bytes, header_crc, reserved, meta_sha, _res_ext,
    ) = struct.unpack(HEADER_FMT, buf[:FIXED_HEADER_BYTES])
    if magic != b"BSLT":
        raise BSLTParseError(f"bad magic {magic!r}")
    if v_maj != 1 or hdr_size < FIXED_HEADER_BYTES or hdr_size > PAGE_ALIGNMENT or (flags & ~0x0F):
        raise BSLTParseError("unsupported version, header_size, or flags")
    if page_size != PAGE_ALIGNMENT or reserved != 0:
        raise BSLTParseError("invalid page_size or non-zero reserved")
    actual_crc = zlib.crc32(buf[:HEADER_CRC_OFFSET]) & 0xFFFFFFFF
    if actual_crc != header_crc:
        raise BSLTParseError(f"header CRC32 mismatch: 0x{header_crc:08x} != 0x{actual_crc:08x}")
    if payload_base < PAGE_ALIGNMENT or payload_base % PAGE_ALIGNMENT != 0 or payload_total % PAGE_ALIGNMENT != 0:
        raise BSLTParseError("misaligned payload_base_offset or payload_total_bytes")
    payload_end = payload_base + payload_total
    has_sig = bool(flags & 0x01)
    if (has_sig and (trailer_off != payload_end or trailer_bytes != TRAILER_BYTES)) or (
        not has_sig and (trailer_off != 0 or trailer_bytes != 0)
    ):
        raise BSLTParseError("invalid signature trailer header fields")
    if file_size < payload_end + trailer_bytes:
        raise BSLTParseError("truncated artifact file")
    return {
        "version": f"{v_maj}.{v_min}.{v_patch}", "header_size": hdr_size, "flags": flags,
        "page_size": page_size, "tlv_count": tlv_count, "tlv_offset": tlv_off, "tlv_bytes": tlv_bytes,
        "tensor_count": tensor_count, "quant_descriptor_count": quant_count,
        "tensor_table_offset": tensor_off, "quant_table_offset": quant_off,
        "payload_base_offset": payload_base, "payload_total_bytes": payload_total,
        "trailer_offset": trailer_off, "trailer_bytes": trailer_bytes,
        "header_crc32": f"0x{header_crc:08x}", "metadata_sha256": meta_sha.hex(),
    }


def parse_tlvs(buf: memoryview, hdr: dict) -> list[dict]:
    if hdr["tlv_count"] == 0:
        return []
    cur, end = hdr["tlv_offset"], hdr["tlv_offset"] + hdr["tlv_bytes"]
    if cur < hdr["header_size"] or end > hdr["payload_base_offset"]:
        raise BSLTParseError("TLV directory out of bounds")
    out = []
    for _ in range(hdr["tlv_count"]):
        if cur + 8 > end:
            raise BSLTParseError("truncated TLV header")
        t_id, t_flags, length = struct.unpack("<HHI", buf[cur : cur + 8])
        if t_id not in TLV_NAMES:
            raise BSLTParseError(f"unknown TLV type {t_id}")
        val_start, step = cur + 8, align_up(length, 8)
        if val_start + step > end:
            raise BSLTParseError("TLV entry out of bounds")
        val_sha = hashlib.sha256(buf[val_start : val_start + length]).hexdigest()
        out.append({"type": TLV_NAMES[t_id], "type_id": t_id, "flags": t_flags, "length": length, "sha256": val_sha})
        cur = val_start + step
    if cur != end:
        raise BSLTParseError("TLV byte span mismatch")
    return out


def parse_quant_descriptors(buf: memoryview, hdr: dict) -> list[dict]:
    count = hdr["quant_descriptor_count"]
    if count == 0:
        return []
    start = hdr["quant_table_offset"]
    end = start + count * QUANT_DESC_BYTES
    if start < hdr["header_size"] or end > hdr["payload_base_offset"]:
        raise BSLTParseError("quant table out of bounds")
    out = []
    for i in range(count):
        off = start + i * QUANT_DESC_BYTES
        sch, bits, hb, gs, sub, aux, p, s, z, ra, rb, moe_stride = struct.unpack(QUANT_FMT, buf[off : off + QUANT_DESC_BYTES])
        if sch not in QUANT_SCHEMES:
            raise BSLTParseError(f"unknown quant scheme {sch}")
        for idx in (p, s, z, ra, rb):
            if idx != UNSET_U64 and idx >= hdr["tensor_count"]:
                raise BSLTParseError(f"quant tensor index {idx} out of range")
        out.append({
            "scheme": QUANT_SCHEMES[sch], "bits": bits, "hadamard_block": hb, "group_size": gs,
            "subspace_dim": sub, "aux_dim": aux,
            "primary_tensor_index": None if p == UNSET_U64 else p,
            "scale_tensor_index": None if s == UNSET_U64 else s,
            "zero_point_tensor_index": None if z == UNSET_U64 else z,
            "rotation_a_tensor_index": None if ra == UNSET_U64 else ra,
            "rotation_b_tensor_index": None if rb == UNSET_U64 else rb,
            "moe_expert_stride_bytes": moe_stride,
        })
    return out


def parse_tensors(buf: memoryview, hdr: dict) -> list[dict]:
    count = hdr["tensor_count"]
    if count == 0:
        return []
    cur = hdr["tensor_table_offset"]
    limit = hdr["quant_table_offset"] if hdr["quant_descriptor_count"] > 0 else hdr["payload_base_offset"]
    if cur < hdr["header_size"] or cur > limit:
        raise BSLTParseError("tensor table out of bounds")
    out, occupied, seen = [], [], set()
    for _ in range(count):
        if cur + 72 > limit:
            raise BSLTParseError("truncated tensor descriptor")
        rec_bytes, name_len, ndim, dtype_id, q_idx, t_flags, d_off, d_len, p_len, p_sha = struct.unpack(TENSOR_FMT, buf[cur : cur + 72])
        if rec_bytes < 72 or rec_bytes % 8 != 0 or cur + rec_bytes > limit:
            raise BSLTParseError("invalid tensor descriptor record_bytes")
        if name_len == 0 or ndim >= 16 or dtype_id not in DTYPE_NAMES:
            raise BSLTParseError("invalid tensor rank, name_len, or dtype")
        if q_idx != UNSET_U32 and q_idx >= hdr["quant_descriptor_count"]:
            raise BSLTParseError(f"quant descriptor index {q_idx} out of range")
        if d_off < hdr["payload_base_offset"] or d_off % PAGE_ALIGNMENT != 0:
            raise BSLTParseError(f"misaligned tensor data_offset {d_off}")
        if p_len % PAGE_ALIGNMENT != 0 or d_len > p_len or align_up(d_len) != p_len:
            raise BSLTParseError(f"misaligned tensor padded_byte_length {p_len}")
        if d_off + p_len > hdr["payload_base_offset"] + hdr["payload_total_bytes"]:
            raise BSLTParseError("tensor payload exceeds payload region")
        shape_end = cur + 72 + ndim * 8
        shape = list(struct.unpack(f"<{ndim}Q", buf[cur + 72 : shape_end])) if ndim > 0 else []
        if shape_end + name_len > cur + rec_bytes:
            raise BSLTParseError("tensor name exceeds record")
        name = bytes(buf[shape_end : shape_end + name_len]).decode("utf-8")
        if "\x00" in name or name in seen:
            raise BSLTParseError(f"invalid or duplicate tensor name {name!r}")
        seen.add(name)
        if p_len > 0:
            occupied.append((d_off, d_off + p_len))
        out.append({
            "name": name, "dtype": DTYPE_NAMES[dtype_id], "shape": shape, "data_offset": d_off,
            "data_byte_length": d_len, "padded_byte_length": p_len, "payload_sha256": p_sha.hex(),
            "quant_descriptor_index": None if q_idx == UNSET_U32 else q_idx, "flags": t_flags,
        })
        cur += rec_bytes
    occupied.sort()
    prev = hdr["payload_base_offset"]
    for s, e in occupied:
        if s < prev:
            raise BSLTParseError("overlapping tensor payload ranges")
        prev = e
    return out


def parse_bslt(path: Path, verify_merkle: bool = False) -> dict:
    raw = memoryview(path.read_bytes())
    hdr = parse_header(raw, len(raw))
    meta_end = hdr["payload_base_offset"]
    meta_hasher = hashlib.sha256()
    meta_hasher.update(raw[:META_SHA_OFFSET])
    meta_hasher.update(b"\x00" * META_SHA_LEN)
    meta_hasher.update(raw[META_SHA_OFFSET + META_SHA_LEN : meta_end])
    if meta_hasher.hexdigest() != hdr["metadata_sha256"]:
        raise BSLTParseError("metadata SHA-256 mismatch")
    tlvs = parse_tlvs(raw, hdr)
    quants = parse_quant_descriptors(raw, hdr)
    tensors = parse_tensors(raw, hdr)
    merkle_hex = None
    if hdr["flags"] & 0x01:
        t_off = hdr["trailer_offset"]
        t_magic, alg, merkle, _pub, _sig, _pad = struct.unpack(TRAILER_FMT, raw[t_off : t_off + TRAILER_BYTES])
        if t_magic != b"BSIG" or alg != 1:
            raise BSLTParseError("invalid signature trailer header")
        if verify_merkle:
            p_start, p_end = hdr["payload_base_offset"], hdr["payload_base_offset"] + hdr["payload_total_bytes"]
            if compute_merkle_root(raw[p_start:p_end]) != merkle:
                raise BSLTParseError("Merkle root mismatch")
        merkle_hex = merkle.hex()
    return {
        "magic": "BSLT", "version": hdr["version"], "header_size": hdr["header_size"],
        "flags": hdr["flags"], "page_size": hdr["page_size"],
        "payload_base_offset": hdr["payload_base_offset"], "payload_total_bytes": hdr["payload_total_bytes"],
        "trailer_offset": hdr["trailer_offset"], "trailer_bytes": hdr["trailer_bytes"],
        "header_crc32": hdr["header_crc32"], "metadata_sha256": hdr["metadata_sha256"],
        "tlvs": tlvs, "tensors": tensors, "quant_descriptors": quants, "merkle_root": merkle_hex,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate and inspect RFC-001 (.bslt) headers.")
    parser.add_argument("path", type=Path, help="Path to .bslt artifact")
    parser.add_argument("--json", action="store_true", help="Emit canonical JSON summary")
    parser.add_argument("--verify-merkle", action="store_true", help="Recompute and verify payload page Merkle root")
    args = parser.parse_args(argv)
    try:
        summary = parse_bslt(args.path, verify_merkle=args.verify_merkle)
    except (OSError, struct.error, UnicodeDecodeError, BSLTParseError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, sort_keys=True) if args.json else json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

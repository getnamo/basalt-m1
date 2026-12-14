"""Basalt offline DeclarativeIR exporter, pattern-matching fusion pass, and .bslt emitter."""

from .bslt_emit import (
    BSLT_PAGE_ALIGNMENT,
    BSLT_TLV_DECLARATIVE_IR,
    BSLT_TLV_MODEL_CONFIG_JSON,
    TensorPayload,
    compute_merkle_root,
    emit_bslt,
    pack_affine_q4_tensor,
    pack_float32_tensor,
    pack_int32_tensor,
)
from .fusion import VALID_DECLARATIVE_OPS, fuse_graph
from .synthetic import EXOTIC_TOPOLOGIES, build_exotic_fixture

__all__ = [
    "BSLT_PAGE_ALIGNMENT",
    "BSLT_TLV_DECLARATIVE_IR",
    "BSLT_TLV_MODEL_CONFIG_JSON",
    "EXOTIC_TOPOLOGIES",
    "TensorPayload",
    "VALID_DECLARATIVE_OPS",
    "build_exotic_fixture",
    "compute_merkle_root",
    "emit_bslt",
    "fuse_graph",
    "pack_affine_q4_tensor",
    "pack_float32_tensor",
    "pack_int32_tensor",
]

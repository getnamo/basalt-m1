"""Unit tests for tools/basalt-export (runnable with pure Python stdlib)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[3]
EXPORTER_ROOT = REPO_ROOT / "tools" / "basalt-export"
SCRIPTS_DIR = REPO_ROOT / "scripts"

if str(EXPORTER_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPORTER_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bslt_header_parser  # type: ignore[import-not-found]
from basalt_export.bslt_emit import emit_bslt
from basalt_export.cli import main as cli_main
from basalt_export.frontend import lower_fx_graph, lower_onnx_json
from basalt_export.fusion import VALID_DECLARATIVE_OPS, FusionError, fuse_graph
from basalt_export.synthetic import EXOTIC_TOPOLOGIES, build_exotic_fixture, evaluate_ir_reference


class BasaltExportTests(unittest.TestCase):
    def test_fusion_rewrites_all_subgraphs_with_exact_reference_parity(self) -> None:
        expected_fused_ops = {
            "exotic_gated_norm_attn": {"rms_norm", "rope", "sdpa", "layer_norm"},
            "exotic_gated_delta_hybrid": {"rms_norm", "gated_delta_step"},
            "exotic_moe_quantized": {"layer_norm", "quantized_matmul", "fused_moe_dispatch", "rms_norm"},
        }
        for topo in EXOTIC_TOPOLOGIES:
            with self.subTest(topology=topo):
                fixture = build_exotic_fixture(topo)
                fused_ops = {n["op"] for n in fixture.fused_ir["nodes"]}
                self.assertTrue(fused_ops.issubset(VALID_DECLARATIVE_OPS))
                self.assertTrue(expected_fused_ops[topo].issubset(fused_ops))
                self.assertLessEqual(len(fixture.fused_ir["nodes"]), len(fixture.unfused_ir["nodes"]))

                sample_in = {k: (sh, vals) for k, (_, sh, vals) in fixture.sample_inputs.items()}
                unfused_out = evaluate_ir_reference(
                    fixture.unfused_ir,
                    sample_in,
                    fixture.weights_float,
                    dequantized_weights=fixture.weights_float,
                )["logits"][1]
                max_diff = max(abs(a - b) for a, b in zip(unfused_out, fixture.reference_logits))
                self.assertLessEqual(max_diff, 1e-5)

    def test_fusion_rejects_unknown_remaining_op(self) -> None:
        bad_graph = {
            "ir_version": "1.0.0",
            "model_name": "bad_op_model",
            "inputs": [{"name": "x", "dtype": "float32", "shape": [1, 4]}],
            "weights": [],
            "nodes": [{"id": "n0", "op": "custom_unsupported_op", "inputs": ["x"], "outputs": ["y"], "attributes": {}}],
            "outputs": ["y"],
        }
        with self.assertRaises(FusionError):
            fuse_graph(bad_graph)

    def test_bslt_emitter_matches_bslt_header_parser_for_all_exotic_topologies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for topo in EXOTIC_TOPOLOGIES:
                with self.subTest(topology=topo):
                    fixture = build_exotic_fixture(topo)
                    out_bslt = tmp_dir / f"{topo}.bslt"
                    emit_bslt(
                        out_bslt,
                        ir_graph=fixture.fused_ir,
                        tensors=fixture.tensors,
                        config_dict=fixture.config,
                        quant_descriptors=fixture.quant_descriptors,
                    )
                    parsed = bslt_header_parser.parse_bslt(out_bslt, verify_merkle=False)
                    self.assertEqual(parsed["magic"], "BSLT")
                    self.assertEqual(parsed["version"], "1.0.0")
                    self.assertEqual(parsed["page_size"], 16384)
                    self.assertEqual(parsed["payload_base_offset"] % 16384, 0)
                    self.assertEqual(parsed["payload_total_bytes"] % 16384, 0)
                    tlv_types = {entry["type_id"]: entry for entry in parsed["tlvs"]}
                    self.assertIn(4, tlv_types)
                    self.assertIn(5, tlv_types)
                    self.assertEqual(tlv_types[4]["type"], "declarative_ir")
                    self.assertEqual(tlv_types[5]["type"], "model_config_json")
                    self.assertTrue(parsed["flags"] & 0x04)

    def test_onnx_json_and_mock_fx_lowering_without_torch(self) -> None:
        onnx_payload = {
            "model_name": "onnx_exotic_block",
            "graph": {
                "initializer": [
                    {"name": "w", "dtype": "float32", "shape": [4, 4], "values": [0.1] * 16},
                    {"name": "norm_w", "dtype": "float32", "shape": [4], "values": [1.0] * 4},
                ],
                "input": [{"name": "x", "dtype": "float32", "shape": [1, 4]}],
                "node": [
                    {"name": "rn", "op_type": "RMSNorm", "input": ["x", "norm_w"], "output": ["xn"], "attribute": {"eps": 1e-5}},
                    {"name": "mm", "op_type": "MatMul", "input": ["xn", "w"], "output": ["y"], "attribute": {}},
                ],
                "output": [{"name": "y"}],
            },
        }
        ir_graph, tensors, _cfg = lower_onnx_json(onnx_payload)
        self.assertEqual([n["op"] for n in ir_graph["nodes"]], ["rms_norm", "matmul"])
        self.assertEqual(len(tensors), 2)

        fx_nodes = [
            SimpleNamespace(op="placeholder", name="x", target="x", args=(), kwargs={}),
            SimpleNamespace(op="get_attr", name="w", target="proj.weight", args=(), kwargs={}),
            SimpleNamespace(
                op="call_function",
                name="lin",
                target="aten.linear.default",
                args=(SimpleNamespace(name="x"), SimpleNamespace(name="w")),
                kwargs={},
            ),
            SimpleNamespace(
                op="call_function",
                name="act",
                target="aten.silu.default",
                args=(SimpleNamespace(name="lin"),),
                kwargs={},
            ),
            SimpleNamespace(op="output", name="out", target="output", args=(SimpleNamespace(name="act"),), kwargs={}),
        ]
        fx_ir = lower_fx_graph(
            fx_nodes,
            inputs=[{"name": "x", "dtype": "float32", "shape": [1, 4]}],
            weights=[{"name": "proj.weight", "dtype": "float32", "shape": [4, 4]}],
            model_name="fx_exotic",
        )
        self.assertEqual([n["op"] for n in fx_ir["nodes"]], ["matmul", "silu"])

    def test_cli_exports_synthetic_and_json_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_bslt = tmp_dir / "moe.bslt"
            ref_json = tmp_dir / "moe_ref.json"
            ir_json = tmp_dir / "moe_ir.json"

            rc = cli_main(
                [
                    "--synthetic-exotic",
                    "exotic_moe_quantized",
                    "--output",
                    str(out_bslt),
                    "--emit-reference-json",
                    str(ref_json),
                    "--dump-ir",
                    str(ir_json),
                    "--json",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_bslt.exists())
            ref_data = json.loads(ref_json.read_text(encoding="utf-8"))
            self.assertEqual(ref_data["topology"], "exotic_moe_quantized")
            self.assertGreater(len(ref_data["reference_logits"]), 0)
            ir_data = json.loads(ir_json.read_text(encoding="utf-8"))
            self.assertEqual(ir_data["model_name"], "exotic_moe_quantized")


if __name__ == "__main__":
    unittest.main()

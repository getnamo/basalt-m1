"""Command-line entry point for basalt-export."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from .bslt_emit import canonical_json_bytes, emit_bslt
from .frontend import export_torch_module, load_json_graph, torch_available
from .synthetic import EXOTIC_TOPOLOGIES, build_exotic_fixture


def _load_torch_factory(spec: str) -> Any:
    if ":" not in spec:
        raise ValueError("--from-torch expects '<path/to/file.py>:<factory_fn>'")
    file_part, attr_name = spec.split(":", 1)
    file_path = Path(file_part).resolve()
    mod_spec = importlib.util.spec_from_file_location("basalt_user_torch_mod", file_path)
    if mod_spec is None or mod_spec.loader is None:
        raise ImportError(f"Cannot load module from '{file_path}'")
    module = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(module)
    factory = getattr(module, attr_name)
    return factory()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="basalt-export",
        description="Export exotic trust_remote_code graphs into RFC-001 .bslt artifacts with fused DeclarativeIR.",
    )
    parser.add_argument("--output", "-o", type=Path, help="Output .bslt path")
    parser.add_argument("--synthetic-exotic", choices=EXOTIC_TOPOLOGIES, help="Emit one of the 3 synthetic exotic topologies")
    parser.add_argument("--input-json", type=Path, help="Path to ONNX/JSON or pre-fusion Basalt IR JSON file")
    parser.add_argument("--from-torch", type=str, help="Optional <file.py>:<factory> returning (nn.Module, example_inputs)")
    parser.add_argument("--model-name", type=str, default=None, help="Override model_name in exported IR")
    parser.add_argument("--dump-ir", type=Path, default=None, help="Optional path to write canonical fused DeclarativeIR JSON")
    parser.add_argument(
        "--emit-reference-json",
        type=Path,
        default=None,
        help="Optional path to write sample inputs and reference logits/tokens JSON (for synthetic topologies)",
    )
    parser.add_argument("--list-exotic", action="store_true", help="List available synthetic trust_remote_code exotic topologies")
    parser.add_argument("--json", action="store_true", help="Print export metadata as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_exotic:
        print(json.dumps({"topologies": list(EXOTIC_TOPOLOGIES), "torch_available": torch_available()}, sort_keys=True))
        return 0

    if args.output is None:
        parser.error("--output is required unless --list-exotic is set")

    sources = sum(bool(x) for x in (args.synthetic_exotic, args.input_json, args.from_torch))
    if sources != 1:
        parser.error("Specify exactly one of --synthetic-exotic, --input-json, or --from-torch")

    try:
        ref_payload: dict[str, Any] | None = None
        if args.synthetic_exotic:
            fixture = build_exotic_fixture(args.synthetic_exotic)
            ir_graph = fixture.fused_ir
            tensors = fixture.tensors
            config = fixture.config
            quants = fixture.quant_descriptors
            ref_payload = {
                "topology": fixture.name,
                "inputs": {
                    k: {"dtype": dt, "shape": sh, "values": vals}
                    for k, (dt, sh, vals) in fixture.sample_inputs.items()
                },
                "reference_logits": fixture.reference_logits,
                "reference_greedy_tokens": fixture.reference_greedy_tokens,
            }
        elif args.input_json:
            ir_graph, tensors, config = load_json_graph(args.input_json)
            quants = []
        else:
            if not torch_available():
                raise RuntimeError(
                    "PyTorch is not installed; install with `uv sync --extra torch` or use --input-json / --synthetic-exotic"
                )
            module, example_inputs = _load_torch_factory(args.from_torch)
            ir_graph, tensors, config = export_torch_module(
                module,
                example_inputs,
                model_name=args.model_name or "torch_exotic_model",
            )
            quants = []

        if args.model_name:
            ir_graph["model_name"] = args.model_name

        if args.dump_ir is not None:
            args.dump_ir.parent.mkdir(parents=True, exist_ok=True)
            args.dump_ir.write_bytes(canonical_json_bytes(ir_graph))

        if args.emit_reference_json is not None and ref_payload is not None:
            args.emit_reference_json.parent.mkdir(parents=True, exist_ok=True)
            args.emit_reference_json.write_bytes(canonical_json_bytes(ref_payload))

        summary = emit_bslt(
            args.output,
            ir_graph=ir_graph,
            tensors=tensors,
            config_dict=config,
            quant_descriptors=quants,
        )
        summary["model_name"] = ir_graph["model_name"]
        summary["node_count"] = len(ir_graph["nodes"])
        summary["fused_ops"] = sorted({n["op"] for n in ir_graph["nodes"]})
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(summary, sort_keys=True))
    else:
        print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

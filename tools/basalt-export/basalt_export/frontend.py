"""Frontend graph lowering for ONNX/JSON graphs and optional torch.export FX graphs."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

from .bslt_emit import TensorPayload, pack_float32_tensor, pack_int32_tensor
from .fusion import fuse_graph

_ONNX_OP_MAP: dict[str, str] = {
    "MatMul": "matmul",
    "Add": "add",
    "Sub": "sub",
    "Mul": "mul",
    "Div": "div",
    "Silu": "silu",
    "Gelu": "gelu",
    "Relu": "relu",
    "Softmax": "softmax",
    "Transpose": "transpose",
    "Reshape": "reshape",
    "Slice": "slice",
    "Concat": "concat",
    "Gather": "embedding",
    "Cast": "cast",
    "ReduceSum": "reduce_sum",
    "ReduceMean": "reduce_mean",
    "Constant": "constant",
    "RMSNorm": "unfused_rms_norm",
    "LayerNormalization": "unfused_layer_norm",
    "RotaryEmbedding": "unfused_rope",
    "Attention": "sdpa",
}

_FX_OP_MAP: dict[str, str] = {
    "aten.matmul.default": "matmul",
    "aten.mm.default": "matmul",
    "aten.bmm.default": "matmul",
    "aten.linear.default": "linear",
    "aten.add.Tensor": "add",
    "aten.sub.Tensor": "sub",
    "aten.mul.Tensor": "mul",
    "aten.div.Tensor": "div",
    "aten.silu.default": "silu",
    "aten.gelu.default": "gelu",
    "aten.relu.default": "relu",
    "aten.softmax.int": "softmax",
    "aten._softmax.default": "softmax",
    "aten.transpose.int": "transpose",
    "aten.permute.default": "transpose",
    "aten.reshape.default": "reshape",
    "aten.view.default": "reshape",
    "aten.slice.Tensor": "slice",
    "aten.cat.default": "concat",
    "aten.embedding.default": "embedding",
    "aten.mean.dim": "reduce_mean",
    "aten.sum.dim_IntList": "reduce_sum",
    "aten.rsqrt.default": "rsqrt",
    "aten.rms_norm.default": "rms_norm",
    "aten.layer_norm.default": "layer_norm",
    "aten.scaled_dot_product_attention.default": "sdpa",
}


def torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def _pack_inline_tensors(raw_tensors: list[dict[str, Any]]) -> list[TensorPayload]:
    packed: list[TensorPayload] = []
    for item in raw_tensors:
        name = item["name"]
        dtype = item.get("dtype", "float32")
        shape = [int(d) for d in item["shape"]]
        values = item.get("values", [])
        if dtype == "int32":
            packed.append(pack_int32_tensor(name, shape, values))
        else:
            packed.append(pack_float32_tensor(name, shape, values))
    return packed


def lower_onnx_json(payload: dict[str, Any]) -> tuple[dict[str, Any], list[TensorPayload], dict[str, Any]]:
    """Lower either an ONNX-style JSON graph or a pre-fusion Basalt JSON graph."""
    if "nodes" in payload and "model_name" in payload:
        fused = fuse_graph(payload)
        tensors = _pack_inline_tensors(payload.get("tensor_data", []))
        config = payload.get("config") or {"model_type": fused["model_name"], "trust_remote_code": True}
        return fused, tensors, config

    graph = payload.get("graph") or payload
    model_name = payload.get("model_name") or graph.get("name") or "onnx_exotic_model"
    initializers = graph.get("initializer", [])
    init_names = {init["name"] for init in initializers}
    weights = [
        {"name": init["name"], "dtype": init.get("dtype", "float32"), "shape": [int(d) for d in init["shape"]]}
        for init in initializers
    ]
    inputs = [
        {"name": inp["name"], "dtype": inp.get("dtype", "float32"), "shape": [int(d) for d in inp["shape"]]}
        for inp in graph.get("input", [])
        if inp["name"] not in init_names
    ]
    nodes: list[dict[str, Any]] = []
    for idx, raw_node in enumerate(graph.get("node", [])):
        op_type = raw_node["op_type"]
        mapped_op = _ONNX_OP_MAP.get(op_type, op_type.lower())
        attrs = dict(raw_node.get("attribute", {}))
        nodes.append(
            {
                "id": raw_node.get("name") or f"n{idx}",
                "op": mapped_op,
                "inputs": list(raw_node.get("input", [])),
                "outputs": list(raw_node.get("output", [])),
                "attributes": attrs,
            }
        )
    outputs = [o["name"] if isinstance(o, dict) else str(o) for o in graph.get("output", [])]
    pre_fusion = {
        "ir_version": "1.0.0",
        "model_name": model_name,
        "inputs": inputs,
        "weights": weights,
        "nodes": nodes,
        "outputs": outputs,
        "layer_output_taps": payload.get("layer_output_taps", []),
        "final_hidden_output": payload.get("final_hidden_output"),
    }
    fused = fuse_graph(pre_fusion)
    tensors = _pack_inline_tensors(initializers)
    config = payload.get("config") or {"model_type": model_name, "trust_remote_code": True}
    return fused, tensors, config


def load_json_graph(path: Path | str) -> tuple[dict[str, Any], list[TensorPayload], dict[str, Any]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return lower_onnx_json(raw)


def _fx_target_name(target: Any) -> str:
    if isinstance(target, str):
        return target
    if hasattr(target, "__name__") and hasattr(target, "__module__"):
        return str(target)
    return str(target)


def _arg_name(arg: Any) -> str:
    if hasattr(arg, "name"):
        return str(arg.name)
    return str(arg)


def lower_fx_graph(
    fx_nodes: list[Any],
    inputs: list[dict[str, Any]],
    weights: list[dict[str, Any]],
    model_name: str,
) -> dict[str, Any]:
    """Lower a torch.fx-style node sequence into fused DeclarativeIR."""
    ir_nodes: list[dict[str, Any]] = []
    outputs: list[str] = []
    value_map: dict[str, str] = {}

    for fx_node in fx_nodes:
        op_kind = fx_node.op
        if op_kind == "placeholder":
            value_map[fx_node.name] = fx_node.name
            continue
        if op_kind == "get_attr":
            value_map[fx_node.name] = str(fx_node.target)
            continue
        if op_kind == "output":
            raw_out = fx_node.args[0]
            if isinstance(raw_out, (list, tuple)):
                outputs.extend(value_map.get(_arg_name(o), _arg_name(o)) for o in raw_out)
            else:
                outputs.append(value_map.get(_arg_name(raw_out), _arg_name(raw_out)))
            continue
        if op_kind == "call_function":
            target_str = _fx_target_name(fx_node.target)
            mapped = _FX_OP_MAP.get(target_str)
            if mapped is None:
                raise ValueError(f"Unsupported FX target '{target_str}'")
            in_names = [value_map.get(_arg_name(a), _arg_name(a)) for a in fx_node.args if hasattr(a, "name") or isinstance(a, str)]
            kwargs = dict(getattr(fx_node, "kwargs", {}) or {})
            if mapped == "linear":
                out_name = fx_node.name
                ir_nodes.append(
                    {
                        "id": fx_node.name,
                        "op": "matmul",
                        "inputs": in_names[:2],
                        "outputs": [out_name] if len(in_names) == 2 else [f"{fx_node.name}_mm"],
                        "attributes": {"transpose_b": True},
                    }
                )
                if len(in_names) == 3:
                    ir_nodes.append(
                        {
                            "id": f"{fx_node.name}_bias",
                            "op": "add",
                            "inputs": [f"{fx_node.name}_mm", in_names[2]],
                            "outputs": [out_name],
                            "attributes": {},
                        }
                    )
                value_map[fx_node.name] = out_name
                continue
            attrs: dict[str, Any] = {}
            if "eps" in kwargs:
                attrs["eps"] = float(kwargs["eps"])
            if "dim" in kwargs:
                attrs["axis"] = int(kwargs["dim"])
            if "keepdim" in kwargs:
                attrs["keep_dims"] = bool(kwargs["keepdim"])
            if "is_causal" in kwargs:
                attrs["causal"] = bool(kwargs["is_causal"])
            if "scale" in kwargs and kwargs["scale"] is not None:
                attrs["scale"] = float(kwargs["scale"])
            ir_nodes.append(
                {
                    "id": fx_node.name,
                    "op": mapped,
                    "inputs": in_names,
                    "outputs": [fx_node.name],
                    "attributes": attrs,
                }
            )
            value_map[fx_node.name] = fx_node.name

    pre_fusion = {
        "ir_version": "1.0.0",
        "model_name": model_name,
        "inputs": inputs,
        "weights": weights,
        "nodes": ir_nodes,
        "outputs": outputs,
        "layer_output_taps": [],
    }
    return fuse_graph(pre_fusion)


def export_torch_module(
    module: Any,
    example_inputs: tuple[Any, ...],
    model_name: str = "torch_exotic_model",
) -> tuple[dict[str, Any], list[TensorPayload], dict[str, Any]]:
    """Trace a PyTorch nn.Module via torch.export.export when torch is installed."""
    if not torch_available():
        raise RuntimeError(
            "PyTorch is not installed in this environment. Install with `uv sync --extra torch` "
            "or use `--input-json` / `--synthetic-exotic`."
        )
    import torch  # type: ignore[import-not-found]

    exported = torch.export.export(module, example_inputs)
    inputs_spec: list[dict[str, Any]] = []
    weights_spec: list[dict[str, Any]] = []
    tensors: list[TensorPayload] = []

    sig = exported.graph_signature
    state_dict = exported.state_dict
    for spec in sig.input_specs:
        if spec.kind.name == "USER_INPUT":
            node = next(n for n in exported.graph.nodes if n.name == spec.arg.name)
            val = node.meta.get("val")
            shape = [int(d) for d in val.shape] if val is not None else [1]
            dtype_str = str(val.dtype).replace("torch.", "") if val is not None else "float32"
            inputs_spec.append({"name": spec.arg.name, "dtype": dtype_str, "shape": shape})
        elif spec.kind.name in ("PARAMETER", "BUFFER") and spec.target in state_dict:
            tensor = state_dict[spec.target].detach().cpu().contiguous()
            dtype_str = str(tensor.dtype).replace("torch.", "")
            shape = [int(d) for d in tensor.shape]
            weights_spec.append({"name": spec.target, "dtype": dtype_str, "shape": shape})
            raw_bytes = tensor.numpy().tobytes()
            tensors.append(TensorPayload(name=spec.target, dtype=dtype_str, shape=tuple(shape), data=raw_bytes))

    ir_graph = lower_fx_graph(list(exported.graph.nodes), inputs_spec, weights_spec, model_name)
    config = {"model_type": model_name, "trust_remote_code": True, "source": "torch.export"}
    return ir_graph, tensors, config

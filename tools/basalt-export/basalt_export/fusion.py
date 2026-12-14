"""Pattern-matching SSA fusion pass rewriting unfused subgraphs into Basalt fused opcodes."""

from __future__ import annotations

import copy
from typing import Any

VALID_DECLARATIVE_OPS: frozenset[str] = frozenset(
    {
        "rms_norm",
        "layer_norm",
        "rope",
        "sdpa",
        "gated_delta_step",
        "fused_moe_dispatch",
        "quantized_matmul",
        "matmul",
        "add",
        "sub",
        "mul",
        "div",
        "silu",
        "gelu",
        "relu",
        "softmax",
        "transpose",
        "reshape",
        "slice",
        "concat",
        "embedding",
        "cast",
        "reduce_sum",
        "reduce_mean",
        "constant",
    }
)


class FusionError(ValueError):
    pass


def _build_indexes(nodes: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    producer: dict[str, dict[str, Any]] = {}
    consumers: dict[str, int] = {}
    for node in nodes:
        for out in node["outputs"]:
            producer[out] = node
        for inp in node["inputs"]:
            consumers[inp] = consumers.get(inp, 0) + 1
    return producer, consumers


def _const_scalar(node: dict[str, Any] | None) -> float | None:
    if node is None or node.get("op") != "constant":
        return None
    attrs = node.get("attributes", {})
    if "scalar_float" in attrs and attrs["scalar_float"] is not None:
        return float(attrs["scalar_float"])
    if "scalar_int" in attrs and attrs["scalar_int"] is not None:
        return float(attrs["scalar_int"])
    return None


def _match_rms_norm(node: dict[str, Any], producer: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    if node["op"] == "unfused_rms_norm":
        attrs = dict(node.get("attributes", {}))
        attrs.setdefault("eps", 1e-5)
        return {
            "id": node["id"],
            "op": "rms_norm",
            "inputs": list(node["inputs"]),
            "outputs": list(node["outputs"]),
            "attributes": attrs,
        }
    if node["op"] != "mul" or len(node["inputs"]) != 2:
        return None

    normed_candidate = producer.get(node["inputs"][0])
    weight_name: str | None = node["inputs"][1]
    if normed_candidate is None or normed_candidate["op"] != "mul":
        normed_candidate = producer.get(node["inputs"][1])
        weight_name = node["inputs"][0]
    if normed_candidate is None or normed_candidate["op"] != "mul":
        # Maybe unweighted rms_norm: mul(x, rsqrt(add(reduce_mean(mul(x, x)), eps)))
        normed_candidate = node
        weight_name = None

    x_name: str | None = None
    rsqrt_node: dict[str, Any] | None = None
    for idx_a, idx_b in ((0, 1), (1, 0)):
        cand = producer.get(normed_candidate["inputs"][idx_b])
        if cand is not None and cand["op"] == "rsqrt":
            x_name = normed_candidate["inputs"][idx_a]
            rsqrt_node = cand
            break
    if x_name is None or rsqrt_node is None:
        return None

    add_node = producer.get(rsqrt_node["inputs"][0])
    if add_node is None or add_node["op"] != "add" or len(add_node["inputs"]) != 2:
        return None
    mean_node = producer.get(add_node["inputs"][0])
    eps_val = _const_scalar(producer.get(add_node["inputs"][1]))
    if mean_node is None or mean_node["op"] != "reduce_mean":
        mean_node = producer.get(add_node["inputs"][1])
        eps_val = _const_scalar(producer.get(add_node["inputs"][0]))
    if mean_node is None or mean_node["op"] != "reduce_mean" or eps_val is None:
        return None

    sq_node = producer.get(mean_node["inputs"][0])
    if sq_node is None or sq_node["op"] != "mul":
        return None
    if sq_node["inputs"] != [x_name, x_name]:
        return None

    inputs = [x_name] if weight_name is None else [x_name, weight_name]
    attrs = {"eps": eps_val}
    if "layer_index" in node.get("attributes", {}):
        attrs["layer_index"] = node["attributes"]["layer_index"]
    return {
        "id": node["id"],
        "op": "rms_norm",
        "inputs": inputs,
        "outputs": list(node["outputs"]),
        "attributes": attrs,
    }


def _match_layer_norm(node: dict[str, Any], producer: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    if node["op"] == "unfused_layer_norm":
        attrs = dict(node.get("attributes", {}))
        attrs.setdefault("eps", 1e-5)
        return {
            "id": node["id"],
            "op": "layer_norm",
            "inputs": list(node["inputs"]),
            "outputs": list(node["outputs"]),
            "attributes": attrs,
        }
    if node["op"] != "add" or len(node["inputs"]) != 2:
        return None
    mul_w = producer.get(node["inputs"][0])
    bias_name = node["inputs"][1]
    if mul_w is None or mul_w["op"] != "mul":
        mul_w = producer.get(node["inputs"][1])
        bias_name = node["inputs"][0]
    if mul_w is None or mul_w["op"] != "mul":
        return None

    normed = producer.get(mul_w["inputs"][0])
    weight_name = mul_w["inputs"][1]
    if normed is None or normed["op"] != "mul":
        normed = producer.get(mul_w["inputs"][1])
        weight_name = mul_w["inputs"][0]
    if normed is None or normed["op"] != "mul":
        return None

    diff_name = normed["inputs"][0]
    rsqrt_node = producer.get(normed["inputs"][1])
    if rsqrt_node is None or rsqrt_node["op"] != "rsqrt":
        diff_name = normed["inputs"][1]
        rsqrt_node = producer.get(normed["inputs"][0])
    diff_node = producer.get(diff_name)
    if rsqrt_node is None or rsqrt_node["op"] != "rsqrt" or diff_node is None or diff_node["op"] != "sub":
        return None

    x_name, mu_name = diff_node["inputs"]
    mu_node = producer.get(mu_name)
    if mu_node is None or mu_node["op"] != "reduce_mean" or mu_node["inputs"] != [x_name]:
        return None

    add_eps = producer.get(rsqrt_node["inputs"][0])
    if add_eps is None or add_eps["op"] != "add":
        return None
    var_node = producer.get(add_eps["inputs"][0])
    eps_val = _const_scalar(producer.get(add_eps["inputs"][1]))
    if var_node is None or var_node["op"] != "reduce_mean":
        var_node = producer.get(add_eps["inputs"][1])
        eps_val = _const_scalar(producer.get(add_eps["inputs"][0]))
    if var_node is None or var_node["op"] != "reduce_mean" or eps_val is None:
        return None

    sq_node = producer.get(var_node["inputs"][0])
    if sq_node is None or sq_node["op"] != "mul" or sq_node["inputs"] != [diff_name, diff_name]:
        return None

    return {
        "id": node["id"],
        "op": "layer_norm",
        "inputs": [x_name, weight_name, bias_name],
        "outputs": list(node["outputs"]),
        "attributes": {"eps": eps_val},
    }


def _match_rope(node: dict[str, Any], producer: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    if node["op"] in ("unfused_rope", "aten_rotary_emb"):
        attrs = dict(node.get("attributes", {}))
        attrs.setdefault("traditional", False)
        attrs.setdefault("base", 10000.0)
        attrs.setdefault("scale", 1.0)
        attrs.setdefault("offset", 0)
        return {
            "id": node["id"],
            "op": "rope",
            "inputs": [node["inputs"][0]],
            "outputs": list(node["outputs"]),
            "attributes": attrs,
        }
    if node["op"] == "add" and len(node["inputs"]) == 2:
        lhs = producer.get(node["inputs"][0])
        rhs = producer.get(node["inputs"][1])
        if lhs and rhs and lhs["op"] == "mul" and rhs["op"] == "mul":
            rot = producer.get(rhs["inputs"][0]) or producer.get(rhs["inputs"][1])
            if rot and rot["op"] == "rotate_half":
                x_name = rot["inputs"][0]
                if x_name in lhs["inputs"]:
                    attrs = dict(rot.get("attributes", {}))
                    attrs.setdefault("traditional", False)
                    attrs.setdefault("base", 10000.0)
                    attrs.setdefault("scale", 1.0)
                    attrs.setdefault("offset", 0)
                    return {
                        "id": node["id"],
                        "op": "rope",
                        "inputs": [x_name],
                        "outputs": list(node["outputs"]),
                        "attributes": attrs,
                    }
    return None


def _match_sdpa(node: dict[str, Any], producer: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    if node["op"] == "unfused_sdpa":
        attrs = dict(node.get("attributes", {}))
        return {
            "id": node["id"],
            "op": "sdpa",
            "inputs": list(node["inputs"]),
            "outputs": list(node["outputs"]),
            "attributes": attrs,
        }
    if node["op"] != "matmul" or len(node["inputs"]) != 2:
        return None
    probs_node = producer.get(node["inputs"][0])
    v_name = node["inputs"][1]
    if probs_node is None or probs_node["op"] != "softmax":
        return None
    scores_in = probs_node["inputs"][0]
    scores_node = producer.get(scores_in)
    mask_name: str | None = None
    causal = False
    if scores_node is not None and scores_node["op"] == "add":
        cand_a, cand_b = producer.get(scores_node["inputs"][0]), producer.get(scores_node["inputs"][1])
        if cand_a is not None and cand_a["op"] in ("mul", "matmul"):
            mask_name = scores_node["inputs"][1]
            scores_node = cand_a
        elif cand_b is not None and cand_b["op"] in ("mul", "matmul"):
            mask_name = scores_node["inputs"][0]
            scores_node = cand_b
    if scores_node is None:
        return None
    scale_val: float | None = None
    if scores_node["op"] == "mul":
        c0 = _const_scalar(producer.get(scores_node["inputs"][0]))
        c1 = _const_scalar(producer.get(scores_node["inputs"][1]))
        if c0 is not None:
            scale_val = c0
            scores_node = producer.get(scores_node["inputs"][1])
        elif c1 is not None:
            scale_val = c1
            scores_node = producer.get(scores_node["inputs"][0])
    if scores_node is None or scores_node["op"] != "matmul":
        return None
    q_name, kt_name = scores_node["inputs"]
    kt_node = producer.get(kt_name)
    if kt_node is not None and kt_node["op"] == "transpose":
        k_name = kt_node["inputs"][0]
    elif scores_node.get("attributes", {}).get("transpose_b"):
        k_name = kt_name
    else:
        return None
    if mask_name is None:
        causal = bool(probs_node.get("attributes", {}).get("causal", False))
    attrs: dict[str, Any] = {"causal": causal}
    if scale_val is not None:
        attrs["scale"] = scale_val
    inputs = [q_name, k_name, v_name] if mask_name is None else [q_name, k_name, v_name, mask_name]
    return {
        "id": node["id"],
        "op": "sdpa",
        "inputs": inputs,
        "outputs": list(node["outputs"]),
        "attributes": attrs,
    }


def _match_moe_dispatch(node: dict[str, Any], producer: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    if node["op"] == "unfused_moe_dispatch":
        attrs = dict(node.get("attributes", {}))
        return {
            "id": node["id"],
            "op": "fused_moe_dispatch",
            "inputs": list(node["inputs"]),
            "outputs": list(node["outputs"]),
            "attributes": attrs,
        }
    if node["op"] == "topk":
        probs_node = producer.get(node["inputs"][0])
        if probs_node is not None and probs_node["op"] == "softmax":
            attrs = dict(node.get("attributes", {}))
            attrs["softmax_before_top_k"] = True
            attrs.setdefault("norm_topk_prob", True)
            return {
                "id": node["id"],
                "op": "fused_moe_dispatch",
                "inputs": [probs_node["inputs"][0]],
                "outputs": list(node["outputs"]),
                "attributes": attrs,
            }
    if node["op"] == "expert_dispatch" and len(node["inputs"]) >= 5:
        x_name, idx_name, weight_name, *expert_weights = node["inputs"]
        topk_node = producer.get(idx_name) or producer.get(weight_name)
        norm_node = producer.get(weight_name)
        norm_topk = False
        if norm_node is not None and norm_node["op"] == "div":
            norm_topk = True
            topk_node = producer.get(norm_node["inputs"][0])
        if topk_node is None or topk_node["op"] != "topk":
            return None
        softmax_node = producer.get(topk_node["inputs"][0])
        if softmax_node is not None and softmax_node["op"] == "softmax":
            router_logits = softmax_node["inputs"][0]
            softmax_first = True
        else:
            router_logits = topk_node["inputs"][0]
            softmax_first = False
        attrs = dict(node.get("attributes", {}))
        attrs["top_k"] = topk_node.get("attributes", {}).get("k", attrs.get("top_k", 2))
        attrs["norm_topk_prob"] = norm_topk or bool(attrs.get("norm_topk_prob", True))
        attrs["softmax_before_top_k"] = softmax_first
        return {
            "id": node["id"],
            "op": "fused_moe_dispatch",
            "inputs": [x_name, router_logits, *expert_weights],
            "outputs": list(node["outputs"]),
            "attributes": attrs,
        }
    return None


def _match_gated_delta(node: dict[str, Any], producer: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    if node["op"] in ("unfused_gated_delta", "gated_delta_recurrence"):
        attrs = dict(node.get("attributes", {}))
        return {
            "id": node["id"],
            "op": "gated_delta_step",
            "inputs": list(node["inputs"]),
            "outputs": list(node["outputs"]),
            "attributes": attrs,
        }
    return None


def _dce(graph: dict[str, Any]) -> dict[str, Any]:
    needed: set[str] = set(graph["outputs"])
    for tap in graph.get("layer_output_taps", []):
        needed.add(tap["value"])
    if graph.get("final_hidden_output"):
        needed.add(graph["final_hidden_output"])

    kept_reversed: list[dict[str, Any]] = []
    for node in reversed(graph["nodes"]):
        if any(out in needed for out in node["outputs"]):
            kept_reversed.append(node)
            needed.update(node["inputs"])
    out_graph = copy.deepcopy(graph)
    out_graph["nodes"] = list(reversed(kept_reversed))
    return out_graph


def _clean_attrs(attrs: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in attrs.items() if v is not None}


def fuse_graph(graph: dict[str, Any]) -> dict[str, Any]:
    """Rewrite unfused norm/RoPE/SDPA/MoE/GatedDelta subgraphs into native Basalt fused ops."""
    working = copy.deepcopy(graph)
    matchers = (
        _match_rms_norm,
        _match_layer_norm,
        _match_rope,
        _match_sdpa,
        _match_moe_dispatch,
        _match_gated_delta,
    )

    changed = True
    while changed:
        changed = False
        producer, _ = _build_indexes(working["nodes"])
        new_nodes: list[dict[str, Any]] = []
        for node in working["nodes"]:
            replacement = None
            for matcher in matchers:
                replacement = matcher(node, producer)
                if replacement is not None:
                    break
            if replacement is not None and replacement["op"] != node["op"]:
                changed = True
                new_nodes.append(replacement)
            elif replacement is not None:
                new_nodes.append(replacement)
            else:
                new_nodes.append(node)
        working["nodes"] = new_nodes
        working = _dce(working)

    for node in working["nodes"]:
        op = node["op"]
        if op not in VALID_DECLARATIVE_OPS:
            raise FusionError(f"Unfused or unsupported opcode '{op}' remained after fusion pass in node '{node['id']}'")
        node["attributes"] = _clean_attrs(node.get("attributes", {}))

    working.setdefault("ir_version", "1.0.0")
    working.setdefault("layer_output_taps", [])
    return working

"""Synthetic trust_remote_code=True exotic topologies rejected by ArchitectureIntrospector."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

from .bslt_emit import (
    QuantDescriptorSpec,
    TensorPayload,
    pack_affine_q4_tensor,
    pack_float32_tensor,
)
from .fusion import fuse_graph

EXOTIC_TOPOLOGIES: tuple[str, ...] = (
    "exotic_gated_norm_attn",
    "exotic_gated_delta_hybrid",
    "exotic_moe_quantized",
)


@dataclass(frozen=True)
class ExoticFixture:
    name: str
    unfused_ir: dict[str, Any]
    fused_ir: dict[str, Any]
    tensors: list[TensorPayload]
    quant_descriptors: list[QuantDescriptorSpec]
    config: dict[str, Any]
    sample_inputs: dict[str, tuple[str, list[int], list[Any]]]
    reference_logits: list[float]
    reference_greedy_tokens: list[int]
    weights_float: dict[str, tuple[list[int], list[float]]]


def _rng_values(rng: random.Random, count: int, scale: float = 0.25) -> list[float]:
    return [round((rng.random() * 2.0 - 1.0) * scale, 5) for _ in range(count)]


def _pos_values(rng: random.Random, count: int, base: float = 0.85, span: float = 0.3) -> list[float]:
    return [round(base + rng.random() * span, 5) for _ in range(count)]


def _argmax_last_axis(logits: list[float], vocab: int) -> list[int]:
    tokens: list[int] = []
    for off in range(0, len(logits), vocab):
        row = logits[off : off + vocab]
        best_idx = 0
        best_val = row[0]
        for idx in range(1, len(row)):
            if row[idx] > best_val:
                best_val = row[idx]
                best_idx = idx
        tokens.append(best_idx)
    return tokens


def _strides(shape: list[int]) -> list[int]:
    if not shape:
        return []
    out = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        out[i] = out[i + 1] * shape[i + 1]
    return out


def _flatten_matmul(a_shape: list[int], a: list[float], b_shape: list[int], b: list[float], tb: bool = False) -> tuple[list[int], list[float]]:
    if tb:
        b_t_shape = list(b_shape[:-2]) + [b_shape[-1], b_shape[-2]]
        b = _transpose_last_two(b_shape, b)
        b_shape = b_t_shape
    k = a_shape[-1]
    n = b_shape[-1]
    m_total = 1
    for d in a_shape[:-1]:
        m_total *= d
    if len(a_shape) == 2 and len(b_shape) == 2:
        out_shape = [a_shape[0], n]
        out = [0.0] * (a_shape[0] * n)
        for i in range(a_shape[0]):
            for j in range(n):
                s = 0.0
                for p in range(k):
                    s += a[i * k + p] * b[p * n + j]
                out[i * n + j] = s
        return out_shape, out

    # Batched matmul supporting broadcasting on leading dims up to 4D
    lead_a = a_shape[:-2]
    lead_b = b_shape[:-2]
    rank = max(len(lead_a), len(lead_b))
    pad_a = [1] * (rank - len(lead_a)) + lead_a
    pad_b = [1] * (rank - len(lead_b)) + lead_b
    lead_out = [max(da, db) for da, db in zip(pad_a, pad_b)]
    m = a_shape[-2]
    out_shape = lead_out + [m, n]
    batch_total = 1
    for d in lead_out:
        batch_total *= d
    out = [0.0] * (batch_total * m * n)
    sa = _strides(pad_a + [m, k])
    sb = _strides(pad_b + [k, n])
    for b_idx in range(batch_total):
        rem = b_idx
        coords = [0] * rank
        for r in range(rank - 1, -1, -1):
            coords[r] = rem % lead_out[r]
            rem //= lead_out[r]
        off_a = sum((coords[r] if pad_a[r] > 1 else 0) * sa[r] for r in range(rank))
        off_b = sum((coords[r] if pad_b[r] > 1 else 0) * sb[r] for r in range(rank))
        off_o = b_idx * m * n
        for i in range(m):
            for j in range(n):
                s = 0.0
                for p in range(k):
                    s += a[off_a + i * k + p] * b[off_b + p * n + j]
                out[off_o + i * n + j] = s
    return out_shape, out


def _transpose_last_two(shape: list[int], vals: list[float]) -> list[float]:
    axes = list(range(len(shape)))
    axes[-2], axes[-1] = axes[-1], axes[-2]
    return _transpose(shape, vals, axes)[1]


def _transpose(shape: list[int], vals: list[float], axes: list[int] | None = None) -> tuple[list[int], list[float]]:
    if axes is None:
        axes = list(reversed(range(len(shape))))
    out_shape = [shape[ax] for ax in axes]
    in_st = _strides(shape)
    out_st = _strides(out_shape)
    total = len(vals)
    out = [0.0] * total
    for idx in range(total):
        rem = idx
        out_coords = [0] * len(out_shape)
        for i, st in enumerate(out_st):
            out_coords[i] = rem // st
            rem %= st
        in_idx = 0
        for out_ax, in_ax in enumerate(axes):
            in_idx += out_coords[out_ax] * in_st[in_ax]
        out[idx] = vals[in_idx]
    return out_shape, out


def _broadcast_binary(
    a_shape: list[int], a: list[float], b_shape: list[int], b: list[float], op: str
) -> tuple[list[int], list[float]]:
    rank = max(len(a_shape), len(b_shape))
    pa = [1] * (rank - len(a_shape)) + a_shape
    pb = [1] * (rank - len(b_shape)) + b_shape
    out_shape = [max(da, db) for da, db in zip(pa, pb)]
    total = 1
    for d in out_shape:
        total *= d
    sa = _strides(pa) if rank else []
    sb = _strides(pb) if rank else []
    so = _strides(out_shape) if rank else []
    out = [0.0] * total
    for idx in range(total):
        rem = idx
        ia = 0
        ib = 0
        for r in range(rank):
            c = rem // so[r]
            rem %= so[r]
            if pa[r] > 1:
                ia += c * sa[r]
            if pb[r] > 1:
                ib += c * sb[r]
        va = a[ia]
        vb = b[ib]
        if op == "add":
            out[idx] = va + vb
        elif op == "sub":
            out[idx] = va - vb
        elif op == "mul":
            out[idx] = va * vb
        elif op == "div":
            out[idx] = va / vb
    return out_shape, out


def _reduce(shape: list[int], vals: list[float], axes: list[int], keep_dims: bool, is_mean: bool) -> tuple[list[int], list[float]]:
    norm_axes = sorted({ax if ax >= 0 else len(shape) + ax for ax in axes})
    out_shape = [1 if i in norm_axes else d for i, d in enumerate(shape)]
    if not keep_dims:
        squeezed = [d for i, d in enumerate(shape) if i not in norm_axes]
    else:
        squeezed = list(out_shape)
    total_out = 1
    for d in out_shape:
        total_out *= d
    sums = [0.0] * total_out
    counts = [0] * total_out
    in_st = _strides(shape)
    out_st = _strides(out_shape)
    for idx, val in enumerate(vals):
        rem = idx
        out_idx = 0
        for i in range(len(shape)):
            c = rem // in_st[i]
            rem %= in_st[i]
            if i not in norm_axes:
                out_idx += c * out_st[i]
        sums[out_idx] += val
        counts[out_idx] += 1
    if is_mean:
        res = [s / max(1, c) for s, c in zip(sums, counts)]
    else:
        res = sums
    return squeezed, res


def _softmax(shape: list[int], vals: list[float], axis: int = -1) -> list[float]:
    ax = axis if axis >= 0 else len(shape) + axis
    if ax != len(shape) - 1:
        raise ValueError("Reference softmax expects last axis")
    cols = shape[-1]
    out = [0.0] * len(vals)
    for off in range(0, len(vals), cols):
        row = vals[off : off + cols]
        m = max(row)
        exps = [math.exp(v - m) for v in row]
        denom = sum(exps)
        for j, e in enumerate(exps):
            out[off + j] = e / denom
    return out


def _rope(shape: list[int], vals: list[float], dims: int, base: float, scale: float, offset: int) -> list[float]:
    b, h, t, d = shape
    half = dims // 2
    out = list(vals)
    for bi in range(b):
        for hi in range(h):
            for ti in range(t):
                pos = float(offset + ti) * scale
                row_off = ((bi * h + hi) * t + ti) * d
                for i in range(half):
                    inv_freq = base ** (-2.0 * i / float(dims))
                    theta = pos * inv_freq
                    ct = math.cos(theta)
                    st = math.sin(theta)
                    x1 = vals[row_off + i]
                    x2 = vals[row_off + half + i]
                    out[row_off + i] = x1 * ct - x2 * st
                    out[row_off + half + i] = x1 * st + x2 * ct
    return out


def _sdpa(
    q_shape: list[int], q: list[float], k_shape: list[int], k: list[float], v: list[float], scale: float, causal: bool,
    mask_shape: list[int] | None = None, mask: list[float] | None = None,
) -> list[float]:
    b, n_q, t_q, d = q_shape
    _, n_kv, t_k, _ = k_shape
    rep = n_q // n_kv
    out = [0.0] * len(q)
    for bi in range(b):
        for qi in range(n_q):
            kvi = qi // rep
            for tqi in range(t_q):
                scores: list[float] = []
                for tki in range(t_k):
                    if causal and tki > tqi + (t_k - t_q):
                        scores.append(-1e30)
                    else:
                        q_off = ((bi * n_q + qi) * t_q + tqi) * d
                        k_off = ((bi * n_kv + kvi) * t_k + tki) * d
                        dot = sum(q[q_off + di] * k[k_off + di] for di in range(d))
                        s = dot * scale
                        if mask is not None and mask_shape is not None:
                            s += mask[tqi * t_k + tki]
                        scores.append(s)
                m = max(scores)
                exps = [math.exp(s - m) for s in scores]
                denom = sum(exps)
                probs = [e / denom for e in exps]
                o_off = ((bi * n_q + qi) * t_q + tqi) * d
                for di in range(d):
                    acc = 0.0
                    for tki in range(t_k):
                        v_off = ((bi * n_kv + kvi) * t_k + tki) * d
                        acc += probs[tki] * v[v_off + di]
                    out[o_off + di] = acc
    return out


def _gated_delta(
    q_shape: list[int], q: list[float], k: list[float], v_shape: list[int], v: list[float], gamma: list[float], beta: list[float]
) -> tuple[list[int], list[float]]:
    b, steps, hk, dk = q_shape
    _, _, hv, dv = v_shape
    rep = hv // hk
    state = [0.0] * (b * hv * dv * dk)
    out = [0.0] * (b * steps * hv * dv)
    for bi in range(b):
        for ti in range(steps):
            for hvi in range(hv):
                hki = hvi // rep
                g_val = gamma[(bi * steps + ti) * hv + hvi]
                b_val = beta[(bi * steps + ti) * hv + hvi]
                qk_base = ((bi * steps + ti) * hk + hki) * dk
                v_base = ((bi * steps + ti) * hv + hvi) * dv
                st_base = (bi * hv + hvi) * dv * dk
                for dvi in range(dv):
                    row = st_base + dvi * dk
                    kv_mem = 0.0
                    for dki in range(dk):
                        decayed = state[row + dki] * g_val
                        state[row + dki] = decayed
                        kv_mem += decayed * k[qk_base + dki]
                    delta = (v[v_base + dvi] - kv_mem) * b_val
                    y_val = 0.0
                    for dki in range(dk):
                        upd = state[row + dki] + delta * k[qk_base + dki]
                        state[row + dki] = upd
                        y_val += upd * q[qk_base + dki]
                    out[v_base + dvi] = y_val
    return [b, steps, hv, dv], out


def _act(x: float, kind: str) -> float:
    if kind == "gelu":
        return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))
    if kind == "relu":
        return x if x > 0.0 else 0.0
    return x / (1.0 + math.exp(-x))


def evaluate_ir_reference(
    ir_graph: dict[str, Any],
    inputs: dict[str, tuple[list[int], list[Any]]],
    weights: dict[str, tuple[list[int], list[float]]],
    dequantized_weights: dict[str, tuple[list[int], list[float]]] | None = None,
) -> dict[str, tuple[list[int], list[float]]]:
    """Pure-Python float32 reference evaluator for both unfused and fused DeclarativeIR graphs."""
    env: dict[str, tuple[list[int], list[Any]]] = {}
    for k, v in inputs.items():
        env[k] = v
    for k, v in weights.items():
        env[k] = v
    dq = dequantized_weights or {}

    for node in ir_graph["nodes"]:
        op = node["op"]
        attrs = node.get("attributes", {})
        if op == "quantized_matmul":
            w_name = node["inputs"][1]
            dq_sh, dq_vals = dq[w_name]
            x_sh, x_vals = env[node["inputs"][0]]
            env[node["outputs"][0]] = _flatten_matmul(
                x_sh, x_vals, dq_sh, dq_vals, tb=bool(attrs.get("transpose_b", True))
            )
            continue
        args = [env[name] for name in node["inputs"]]
        outs = node["outputs"]

        if op == "constant":
            if "values_float" in attrs and attrs["values_float"] is not None:
                vf = [float(x) for x in attrs["values_float"]]
                sh = list(attrs.get("shape") or [len(vf)])
                env[outs[0]] = (sh, vf)
            elif "values_int" in attrs and attrs["values_int"] is not None:
                vi = [int(x) for x in attrs["values_int"]]
                sh = list(attrs.get("shape") or [len(vi)])
                env[outs[0]] = (sh, vi)
            elif "scalar_float" in attrs and attrs["scalar_float"] is not None:
                sh = list(attrs.get("shape") or [1])
                n = 1
                for d in sh:
                    n *= d
                env[outs[0]] = (sh, [float(attrs["scalar_float"])] * n)
            elif "scalar_int" in attrs and attrs["scalar_int"] is not None:
                sh = list(attrs.get("shape") or [1])
                n = 1
                for d in sh:
                    n *= d
                env[outs[0]] = (sh, [int(attrs["scalar_int"])] * n)
        elif op == "embedding":
            w_sh, w_vals = args[0]
            i_sh, i_vals = args[1]
            dim = w_sh[1]
            res: list[float] = []
            for tok in i_vals:
                t = int(tok)
                res.extend(w_vals[t * dim : (t + 1) * dim])
            env[outs[0]] = (i_sh + [dim], res)
        elif op in ("rms_norm", "unfused_rms_norm"):
            sh, x = args[0]
            eps = float(attrs.get("eps", 1e-5))
            cols = sh[-1]
            w = args[1][1] if len(args) >= 2 else [1.0] * cols
            out_v = [0.0] * len(x)
            for off in range(0, len(x), cols):
                row = x[off : off + cols]
                inv = 1.0 / math.sqrt(sum(v * v for v in row) / cols + eps)
                for j in range(cols):
                    out_v[off + j] = row[j] * inv * w[j]
            env[outs[0]] = (list(sh), out_v)
        elif op in ("layer_norm", "unfused_layer_norm"):
            sh, x = args[0]
            eps = float(attrs.get("eps", 1e-5))
            cols = sh[-1]
            w = args[1][1] if len(args) >= 2 else [1.0] * cols
            b = args[2][1] if len(args) >= 3 else [0.0] * cols
            out_v = [0.0] * len(x)
            for off in range(0, len(x), cols):
                row = x[off : off + cols]
                mu = sum(row) / cols
                var = sum((v - mu) ** 2 for v in row) / cols
                inv = 1.0 / math.sqrt(var + eps)
                for j in range(cols):
                    out_v[off + j] = (row[j] - mu) * inv * w[j] + b[j]
            env[outs[0]] = (list(sh), out_v)
        elif op == "rsqrt":
            sh, x = args[0]
            env[outs[0]] = (list(sh), [1.0 / math.sqrt(v) for v in x])
        elif op in ("add", "sub", "mul", "div"):
            env[outs[0]] = _broadcast_binary(args[0][0], args[0][1], args[1][0], args[1][1], op)
        elif op == "matmul":
            env[outs[0]] = _flatten_matmul(
                args[0][0], args[0][1], args[1][0], args[1][1], tb=bool(attrs.get("transpose_b", False))
            )
        elif op == "quantized_matmul":
            w_name = node["inputs"][1]
            dq_sh, dq_vals = dq[w_name]
            env[outs[0]] = _flatten_matmul(
                args[0][0], args[0][1], dq_sh, dq_vals, tb=bool(attrs.get("transpose_b", True))
            )
        elif op == "transpose":
            env[outs[0]] = _transpose(args[0][0], args[0][1], attrs.get("axes"))
        elif op == "reshape":
            sh = list(attrs["shape"])
            total = len(args[0][1])
            if -1 in sh:
                known = 1
                for d in sh:
                    if d != -1:
                        known *= d
                sh = [total // known if d == -1 else d for d in sh]
            env[outs[0]] = (sh, list(args[0][1]))
        elif op == "slice":
            sh, vals = args[0]
            starts = attrs.get("starts") or []
            ends = attrs.get("ends") or []
            steps = attrs.get("steps") or []
            ranges = [
                range(
                    starts[ax] if ax < len(starts) and starts[ax] is not None else 0,
                    ends[ax] if ax < len(ends) and ends[ax] is not None else sh[ax],
                    steps[ax] if ax < len(steps) and steps[ax] is not None else 1,
                )
                for ax in range(len(sh))
            ]
            out_sh = [len(r) for r in ranges]
            in_st = _strides(sh)
            out_st = _strides(out_sh)
            total = 1
            for d in out_sh:
                total *= d
            out_v = [0.0] * total
            for idx in range(total):
                rem = idx
                in_idx = 0
                for ax in range(len(sh)):
                    c = rem // out_st[ax]
                    rem %= out_st[ax]
                    in_idx += ranges[ax][c] * in_st[ax]
                out_v[idx] = vals[in_idx]
            env[outs[0]] = (out_sh, out_v)
        elif op == "concat":
            ax = int(attrs.get("axis", 0))
            if ax < 0:
                ax += len(args[0][0])
            out_sh = list(args[0][0])
            out_sh[ax] = sum(a[0][ax] for a in args)
            out_st = _strides(out_sh)
            total = 1
            for d in out_sh:
                total *= d
            out_v = [0.0] * total
            offset_ax = 0
            for a_sh, a_v in args:
                a_st = _strides(a_sh)
                for idx, val in enumerate(a_v):
                    rem = idx
                    out_idx = 0
                    for d_i in range(len(a_sh)):
                        c = rem // a_st[d_i]
                        rem %= a_st[d_i]
                        if d_i == ax:
                            c += offset_ax
                        out_idx += c * out_st[d_i]
                    out_v[out_idx] = val
                offset_ax += a_sh[ax]
            env[outs[0]] = (out_sh, out_v)
        elif op in ("silu", "gelu", "relu"):
            sh, vals = args[0]
            env[outs[0]] = (list(sh), [_act(v, op) for v in vals])
        elif op == "softmax":
            sh, vals = args[0]
            env[outs[0]] = (list(sh), _softmax(sh, vals, int(attrs.get("axis", -1))))
        elif op in ("reduce_sum", "reduce_mean"):
            axes = attrs.get("axes")
            if axes is None:
                axes = [attrs["axis"]] if attrs.get("axis") is not None else list(range(len(args[0][0])))
            env[outs[0]] = _reduce(
                args[0][0], args[0][1], list(axes), bool(attrs.get("keep_dims", False)), op == "reduce_mean"
            )
        elif op == "cast":
            env[outs[0]] = (list(args[0][0]), [float(v) for v in args[0][1]])
        elif op in ("rope", "unfused_rope"):
            sh, vals = args[0]
            env[outs[0]] = (
                list(sh),
                _rope(
                    sh,
                    vals,
                    int(attrs.get("dims", sh[-1])),
                    float(attrs.get("base", 10000.0)),
                    float(attrs.get("scale", 1.0)),
                    int(attrs.get("offset", 0)),
                ),
            )
        elif op == "sdpa":
            q_sh, q = args[0]
            k_sh, k = args[1]
            _, v = args[2]
            m_sh, m_v = args[3] if len(args) >= 4 else (None, None)
            scale = float(attrs.get("scale", 1.0 / math.sqrt(q_sh[-1])))
            causal = bool(attrs.get("causal", False))
            env[outs[0]] = (list(q_sh), _sdpa(q_sh, q, k_sh, k, v, scale, causal, m_sh, m_v))
        elif op in ("gated_delta_step", "unfused_gated_delta"):
            env[outs[0]] = _gated_delta(args[0][0], args[0][1], args[1][1], args[2][0], args[2][1], args[3][1], args[4][1])
        elif op == "topk":
            sh, probs = args[0]
            k = int(attrs["k"])
            cols = sh[-1]
            rows = len(probs) // cols
            idx_out: list[int] = []
            w_out: list[float] = []
            for r in range(rows):
                row = probs[r * cols : (r + 1) * cols]
                ranked = sorted(range(cols), key=lambda c: (-row[c], c))[:k]
                idx_out.extend(ranked)
                w_out.extend(row[c] for c in ranked)
            env[outs[0]] = (sh[:-1] + [k], idx_out)
            env[outs[1]] = (sh[:-1] + [k], w_out)
        elif op == "expert_dispatch":
            x_sh, x_v = args[0]
            _, idx_v = args[1]
            _, w_v = args[2]
            has_gate = len(args) == 6
            g_sh, g_v = args[3] if has_gate else (None, None)
            u_sh, u_v = args[4] if has_gate else args[3]
            d_sh, d_v = args[5] if has_gate else args[4]
            env[outs[0]] = _run_moe_ref(
                x_sh, x_v, idx_v, w_v, g_sh, g_v, u_sh, u_v, d_sh, d_v,
                int(attrs.get("top_k", 2)), attrs.get("activation", "silu"), bool(attrs.get("transpose_b", True)),
            )
        elif op == "fused_moe_dispatch":
            x_sh, x_v = args[0]
            r_sh, r_v = args[1]
            k = int(attrs.get("top_k", 2))
            cols = r_sh[-1]
            rows = len(r_v) // cols
            softmax_first = bool(attrs.get("softmax_before_top_k", True))
            norm_topk = bool(attrs.get("norm_topk_prob", True))
            idx_v: list[int] = []
            w_v: list[float] = []
            probs_all = _softmax(r_sh, r_v, -1) if softmax_first else r_v
            for r in range(rows):
                row = probs_all[r * cols : (r + 1) * cols]
                ranked = sorted(range(cols), key=lambda c: (-row[c], c))[:k]
                sel = [row[c] for c in ranked]
                if softmax_first and norm_topk:
                    s = sum(sel)
                    sel = [v / s if s > 0 else 0.0 for v in sel]
                elif not softmax_first:
                    sel = _softmax([1, k], sel, -1)
                idx_v.extend(ranked)
                w_v.extend(sel)
            has_gate = len(args) == 5
            g_sh, g_v = args[2] if has_gate else (None, None)
            u_sh, u_v = args[3] if has_gate else args[2]
            d_sh, d_v = args[4] if has_gate else args[3]
            env[outs[0]] = _run_moe_ref(
                x_sh, x_v, idx_v, w_v, g_sh, g_v, u_sh, u_v, d_sh, d_v,
                k, attrs.get("activation", "silu"), bool(attrs.get("transpose_b", True)),
            )
        else:
            raise ValueError(f"Unsupported op '{op}' in reference evaluator")
    return {out: env[out] for out in ir_graph["outputs"]}


def _run_moe_ref(
    x_sh: list[int],
    x_v: list[float],
    idx_v: list[int],
    w_v: list[float],
    g_sh: list[int] | None,
    g_v: list[float] | None,
    u_sh: list[int],
    u_v: list[float],
    d_sh: list[int],
    d_v: list[float],
    top_k: int,
    activation: str,
    transpose_b: bool,
) -> tuple[list[int], list[float]]:
    d_model = x_sh[-1]
    rows = len(x_v) // d_model
    out_v = [0.0] * len(x_v)
    num_experts = u_sh[0]
    u_stride = u_sh[1] * u_sh[2]
    d_stride = d_sh[1] * d_sh[2]
    g_stride = (g_sh[1] * g_sh[2]) if g_sh is not None else 0

    for r in range(rows):
        row_x = x_v[r * d_model : (r + 1) * d_model]
        for slot in range(top_k):
            e_id = idx_v[r * top_k + slot]
            weight = w_v[r * top_k + slot]
            if e_id < 0 or e_id >= num_experts:
                continue
            u_slice = u_v[e_id * u_stride : (e_id + 1) * u_stride]
            _, up_proj = _flatten_matmul([1, d_model], row_x, u_sh[1:], u_slice, tb=transpose_b)
            if g_v is not None and g_sh is not None:
                g_slice = g_v[e_id * g_stride : (e_id + 1) * g_stride]
                _, gate_proj = _flatten_matmul([1, d_model], row_x, g_sh[1:], g_slice, tb=transpose_b)
                hidden = [_act(gv, activation) * uv for gv, uv in zip(gate_proj, up_proj)]
            else:
                hidden = [_act(uv, activation) for uv in up_proj]
            d_slice = d_v[e_id * d_stride : (e_id + 1) * d_stride]
            _, exp_out = _flatten_matmul([1, len(hidden)], hidden, d_sh[1:], d_slice, tb=transpose_b)
            for j in range(d_model):
                out_v[r * d_model + j] += exp_out[j] * weight
    return list(x_sh), out_v


def _build_exotic_gated_norm_attn() -> ExoticFixture:
    rng = random.Random(101)
    vocab, d_model, inter, heads, n_kv, head_dim = 16, 8, 12, 2, 1, 4
    seq_len = 3
    weights_raw: dict[str, tuple[list[int], list[float]]] = {
        "exotic_net.embed.table": ([vocab, d_model], _rng_values(rng, vocab * d_model, 0.3)),
        "exotic_net.stage0.alpha_norm": ([d_model], _pos_values(rng, d_model)),
        "exotic_net.stage0.q_proj": ([d_model, d_model], _rng_values(rng, d_model * d_model, 0.25)),
        "exotic_net.stage0.k_proj": ([d_model, n_kv * head_dim], _rng_values(rng, d_model * n_kv * head_dim, 0.25)),
        "exotic_net.stage0.v_proj": ([d_model, n_kv * head_dim], _rng_values(rng, d_model * n_kv * head_dim, 0.25)),
        "exotic_net.stage0.o_proj": ([d_model, d_model], _rng_values(rng, d_model * d_model, 0.25)),
        "exotic_net.stage0.beta_norm": ([d_model], _pos_values(rng, d_model)),
        "exotic_net.stage0.beta_bias": ([d_model], _rng_values(rng, d_model, 0.05)),
        "exotic_net.stage0.mlp_gate": ([d_model, inter], _rng_values(rng, d_model * inter, 0.25)),
        "exotic_net.stage0.mlp_up": ([d_model, inter], _rng_values(rng, d_model * inter, 0.25)),
        "exotic_net.stage0.mlp_down": ([inter, d_model], _rng_values(rng, inter * d_model, 0.25)),
        "exotic_net.readout_proj": ([d_model, vocab], _rng_values(rng, d_model * vocab, 0.25)),
    }
    unfused = {
        "ir_version": "1.0.0",
        "model_name": "exotic_gated_norm_attn",
        "inputs": [{"name": "input_ids", "dtype": "int32", "shape": [1, seq_len]}],
        "weights": [{"name": k, "dtype": "float32", "shape": sh} for k, (sh, _) in weights_raw.items()],
        "nodes": [
            {"id": "emb", "op": "embedding", "inputs": ["exotic_net.embed.table", "input_ids"], "outputs": ["h0"], "attributes": {}},
            {"id": "rms_eps", "op": "constant", "inputs": [], "outputs": ["c_rms_eps"], "attributes": {"dtype": "float32", "scalar_float": 1e-5}},
            {"id": "rms_sq", "op": "mul", "inputs": ["h0", "h0"], "outputs": ["h0_sq"], "attributes": {}},
            {"id": "rms_mean", "op": "reduce_mean", "inputs": ["h0_sq"], "outputs": ["h0_ms"], "attributes": {"axes": [-1], "keep_dims": True}},
            {"id": "rms_add", "op": "add", "inputs": ["h0_ms", "c_rms_eps"], "outputs": ["h0_mse"], "attributes": {}},
            {"id": "rms_inv", "op": "rsqrt", "inputs": ["h0_mse"], "outputs": ["h0_inv"], "attributes": {}},
            {"id": "rms_normed", "op": "mul", "inputs": ["h0", "h0_inv"], "outputs": ["h0_n"], "attributes": {}},
            {"id": "rms_scale", "op": "mul", "inputs": ["h0_n", "exotic_net.stage0.alpha_norm"], "outputs": ["n0"], "attributes": {}},
            {"id": "q_lin", "op": "matmul", "inputs": ["n0", "exotic_net.stage0.q_proj"], "outputs": ["q_flat"], "attributes": {}},
            {"id": "k_lin", "op": "matmul", "inputs": ["n0", "exotic_net.stage0.k_proj"], "outputs": ["k_flat"], "attributes": {}},
            {"id": "v_lin", "op": "matmul", "inputs": ["n0", "exotic_net.stage0.v_proj"], "outputs": ["v_flat"], "attributes": {}},
            {"id": "q_rsh", "op": "reshape", "inputs": ["q_flat"], "outputs": ["q_4d"], "attributes": {"shape": [1, seq_len, heads, head_dim]}},
            {"id": "k_rsh", "op": "reshape", "inputs": ["k_flat"], "outputs": ["k_4d"], "attributes": {"shape": [1, seq_len, n_kv, head_dim]}},
            {"id": "v_rsh", "op": "reshape", "inputs": ["v_flat"], "outputs": ["v_4d"], "attributes": {"shape": [1, seq_len, n_kv, head_dim]}},
            {"id": "q_tr", "op": "transpose", "inputs": ["q_4d"], "outputs": ["q_bhtd"], "attributes": {"axes": [0, 2, 1, 3]}},
            {"id": "k_tr", "op": "transpose", "inputs": ["k_4d"], "outputs": ["k_bhtd"], "attributes": {"axes": [0, 2, 1, 3]}},
            {"id": "v_tr", "op": "transpose", "inputs": ["v_4d"], "outputs": ["v_bhtd"], "attributes": {"axes": [0, 2, 1, 3]}},
            {"id": "q_rope", "op": "unfused_rope", "inputs": ["q_bhtd"], "outputs": ["q_rot"], "attributes": {"dims": head_dim, "base": 10000.0, "scale": 1.0, "traditional": False, "offset": 0}},
            {"id": "k_rope", "op": "unfused_rope", "inputs": ["k_bhtd"], "outputs": ["k_rot"], "attributes": {"dims": head_dim, "base": 10000.0, "scale": 1.0, "traditional": False, "offset": 0}},
            {"id": "k_t", "op": "transpose", "inputs": ["k_rot"], "outputs": ["k_t"], "attributes": {"axes": [0, 1, 3, 2]}},
            {"id": "qk", "op": "matmul", "inputs": ["q_rot", "k_t"], "outputs": ["qk"], "attributes": {}},
            {"id": "sdpa_scale", "op": "constant", "inputs": [], "outputs": ["c_scale"], "attributes": {"dtype": "float32", "scalar_float": 1.0 / math.sqrt(head_dim)}},
            {"id": "qk_s", "op": "mul", "inputs": ["qk", "c_scale"], "outputs": ["qk_s"], "attributes": {}},
            {"id": "causal_mask", "op": "constant", "inputs": [], "outputs": ["c_mask"], "attributes": {"dtype": "float32", "shape": [1, 1, seq_len, seq_len], "values_float": [0.0 if c <= r else -1e9 for r in range(seq_len) for c in range(seq_len)]}},
            {"id": "qk_m", "op": "add", "inputs": ["qk_s", "c_mask"], "outputs": ["qk_m"], "attributes": {}},
            {"id": "attn_p", "op": "softmax", "inputs": ["qk_m"], "outputs": ["attn_p"], "attributes": {"axis": -1}},
            {"id": "attn_v", "op": "matmul", "inputs": ["attn_p", "v_bhtd"], "outputs": ["attn_out"], "attributes": {}},
            {"id": "attn_tr", "op": "transpose", "inputs": ["attn_out"], "outputs": ["attn_bthd"], "attributes": {"axes": [0, 2, 1, 3]}},
            {"id": "attn_rsh", "op": "reshape", "inputs": ["attn_bthd"], "outputs": ["attn_flat"], "attributes": {"shape": [1, seq_len, d_model]}},
            {"id": "o_lin", "op": "matmul", "inputs": ["attn_flat", "exotic_net.stage0.o_proj"], "outputs": ["o_out"], "attributes": {}},
            {"id": "res1", "op": "add", "inputs": ["h0", "o_out"], "outputs": ["h1"], "attributes": {}},
            {"id": "ln_eps", "op": "constant", "inputs": [], "outputs": ["c_ln_eps"], "attributes": {"dtype": "float32", "scalar_float": 1e-5}},
            {"id": "ln_mu", "op": "reduce_mean", "inputs": ["h1"], "outputs": ["h1_mu"], "attributes": {"axes": [-1], "keep_dims": True}},
            {"id": "ln_diff", "op": "sub", "inputs": ["h1", "h1_mu"], "outputs": ["h1_d"], "attributes": {}},
            {"id": "ln_sq", "op": "mul", "inputs": ["h1_d", "h1_d"], "outputs": ["h1_sq"], "attributes": {}},
            {"id": "ln_var", "op": "reduce_mean", "inputs": ["h1_sq"], "outputs": ["h1_var"], "attributes": {"axes": [-1], "keep_dims": True}},
            {"id": "ln_add_e", "op": "add", "inputs": ["h1_var", "c_ln_eps"], "outputs": ["h1_ve"], "attributes": {}},
            {"id": "ln_inv", "op": "rsqrt", "inputs": ["h1_ve"], "outputs": ["h1_inv"], "attributes": {}},
            {"id": "ln_norm", "op": "mul", "inputs": ["h1_d", "h1_inv"], "outputs": ["h1_n"], "attributes": {}},
            {"id": "ln_mul_w", "op": "mul", "inputs": ["h1_n", "exotic_net.stage0.beta_norm"], "outputs": ["h1_w"], "attributes": {}},
            {"id": "ln_add_b", "op": "add", "inputs": ["h1_w", "exotic_net.stage0.beta_bias"], "outputs": ["n1"], "attributes": {}},
            {"id": "mlp_g", "op": "matmul", "inputs": ["n1", "exotic_net.stage0.mlp_gate"], "outputs": ["g_out"], "attributes": {}},
            {"id": "mlp_u", "op": "matmul", "inputs": ["n1", "exotic_net.stage0.mlp_up"], "outputs": ["u_out"], "attributes": {}},
            {"id": "mlp_act", "op": "silu", "inputs": ["g_out"], "outputs": ["g_act"], "attributes": {}},
            {"id": "mlp_mul", "op": "mul", "inputs": ["g_act", "u_out"], "outputs": ["ff_mid"], "attributes": {}},
            {"id": "mlp_d", "op": "matmul", "inputs": ["ff_mid", "exotic_net.stage0.mlp_down"], "outputs": ["ff_out"], "attributes": {}},
            {"id": "res2", "op": "add", "inputs": ["h1", "ff_out"], "outputs": ["h2"], "attributes": {"layer_index": 0}},
            {"id": "head", "op": "matmul", "inputs": ["h2", "exotic_net.readout_proj"], "outputs": ["logits"], "attributes": {}},
        ],
        "outputs": ["logits"],
        "layer_output_taps": [{"layer_index": 0, "value": "h2"}],
        "final_hidden_output": "h2",
    }
    fused = fuse_graph(unfused)
    sample_inputs = {"input_ids": ("int32", [1, seq_len], [1, 4, 9])}
    ref_out = evaluate_ir_reference(fused, {"input_ids": ([1, seq_len], [1, 4, 9])}, weights_raw)["logits"][1]
    tensors = [pack_float32_tensor(name, sh, vals) for name, (sh, vals) in weights_raw.items()]
    cfg = {"model_type": "exotic_gated_norm_attn", "trust_remote_code": True, "vocab_size": vocab, "hidden_size": d_model}
    return ExoticFixture(
        name="exotic_gated_norm_attn",
        unfused_ir=unfused,
        fused_ir=fused,
        tensors=tensors,
        quant_descriptors=[],
        config=cfg,
        sample_inputs=sample_inputs,
        reference_logits=ref_out,
        reference_greedy_tokens=_argmax_last_axis(ref_out, vocab),
        weights_float=weights_raw,
    )


def _build_exotic_gated_delta_hybrid() -> ExoticFixture:
    rng = random.Random(202)
    vocab, d_model, hk, hv, dk, dv = 12, 8, 2, 4, 4, 4
    seq_len = 3
    q_dim, v_dim = hk * dk, hv * dv
    weights_raw: dict[str, tuple[list[int], list[float]]] = {
        "exotic_hybrid.tok_proj": ([vocab, d_model], _rng_values(rng, vocab * d_model, 0.3)),
        "exotic_hybrid.cell0.pre_rms": ([d_model], _pos_values(rng, d_model)),
        "exotic_hybrid.cell0.q_mix": ([d_model, q_dim], _rng_values(rng, d_model * q_dim, 0.25)),
        "exotic_hybrid.cell0.k_mix": ([d_model, q_dim], _rng_values(rng, d_model * q_dim, 0.25)),
        "exotic_hybrid.cell0.v_mix": ([d_model, v_dim], _rng_values(rng, d_model * v_dim, 0.25)),
        "exotic_hybrid.cell0.gamma_bias": ([1, seq_len, hv], _pos_values(rng, seq_len * hv, base=0.7, span=0.25)),
        "exotic_hybrid.cell0.beta_proj": ([1, seq_len, hv], _pos_values(rng, seq_len * hv, base=0.2, span=0.4)),
        "exotic_hybrid.cell0.out_mix": ([v_dim, d_model], _rng_values(rng, v_dim * d_model, 0.25)),
        "exotic_hybrid.cell0.ffn_up": ([d_model, d_model], _rng_values(rng, d_model * d_model, 0.25)),
        "exotic_hybrid.cell0.ffn_down": ([d_model, d_model], _rng_values(rng, d_model * d_model, 0.25)),
        "exotic_hybrid.classifier": ([d_model, vocab], _rng_values(rng, d_model * vocab, 0.25)),
    }
    unfused = {
        "ir_version": "1.0.0",
        "model_name": "exotic_gated_delta_hybrid",
        "inputs": [{"name": "input_ids", "dtype": "int32", "shape": [1, seq_len]}],
        "weights": [{"name": k, "dtype": "float32", "shape": sh} for k, (sh, _) in weights_raw.items()],
        "nodes": [
            {"id": "emb", "op": "embedding", "inputs": ["exotic_hybrid.tok_proj", "input_ids"], "outputs": ["h0"], "attributes": {}},
            {"id": "rms", "op": "unfused_rms_norm", "inputs": ["h0", "exotic_hybrid.cell0.pre_rms"], "outputs": ["n0"], "attributes": {"eps": 1e-5}},
            {"id": "q_p", "op": "matmul", "inputs": ["n0", "exotic_hybrid.cell0.q_mix"], "outputs": ["q_f"], "attributes": {}},
            {"id": "k_p", "op": "matmul", "inputs": ["n0", "exotic_hybrid.cell0.k_mix"], "outputs": ["k_f"], "attributes": {}},
            {"id": "v_p", "op": "matmul", "inputs": ["n0", "exotic_hybrid.cell0.v_mix"], "outputs": ["v_f"], "attributes": {}},
            {"id": "q_r", "op": "reshape", "inputs": ["q_f"], "outputs": ["q_4d"], "attributes": {"shape": [1, seq_len, hk, dk]}},
            {"id": "k_r", "op": "reshape", "inputs": ["k_f"], "outputs": ["k_4d"], "attributes": {"shape": [1, seq_len, hk, dk]}},
            {"id": "v_r", "op": "reshape", "inputs": ["v_f"], "outputs": ["v_4d"], "attributes": {"shape": [1, seq_len, hv, dv]}},
            {"id": "v_act", "op": "silu", "inputs": ["v_4d"], "outputs": ["v_s"], "attributes": {}},
            {"id": "gdn", "op": "unfused_gated_delta", "inputs": ["q_4d", "k_4d", "v_s", "exotic_hybrid.cell0.gamma_bias", "exotic_hybrid.cell0.beta_proj"], "outputs": ["gdn_out"], "attributes": {}},
            {"id": "gdn_flat", "op": "reshape", "inputs": ["gdn_out"], "outputs": ["gdn_3d"], "attributes": {"shape": [1, seq_len, v_dim]}},
            {"id": "out_p", "op": "matmul", "inputs": ["gdn_3d", "exotic_hybrid.cell0.out_mix"], "outputs": ["mix_out"], "attributes": {}},
            {"id": "res1", "op": "add", "inputs": ["h0", "mix_out"], "outputs": ["h1"], "attributes": {}},
            {"id": "ff_up", "op": "matmul", "inputs": ["h1", "exotic_hybrid.cell0.ffn_up"], "outputs": ["ff_u"], "attributes": {}},
            {"id": "ff_half_a", "op": "slice", "inputs": ["ff_u"], "outputs": ["part_a"], "attributes": {"starts": [0, 0, 0], "ends": [1, seq_len, d_model // 2], "steps": [1, 1, 1]}},
            {"id": "ff_half_b", "op": "slice", "inputs": ["ff_u"], "outputs": ["part_b"], "attributes": {"starts": [0, 0, d_model // 2], "ends": [1, seq_len, d_model], "steps": [1, 1, 1]}},
            {"id": "act_a", "op": "gelu", "inputs": ["part_a"], "outputs": ["g_a"], "attributes": {}},
            {"id": "act_b", "op": "relu", "inputs": ["part_b"], "outputs": ["r_b"], "attributes": {}},
            {"id": "joined", "op": "concat", "inputs": ["g_a", "r_b"], "outputs": ["ff_act"], "attributes": {"axis": -1}},
            {"id": "ff_dn", "op": "matmul", "inputs": ["ff_act", "exotic_hybrid.cell0.ffn_down"], "outputs": ["ff_out"], "attributes": {}},
            {"id": "mean_shift", "op": "reduce_mean", "inputs": ["ff_out"], "outputs": ["ff_mu"], "attributes": {"axes": [-1], "keep_dims": True}},
            {"id": "scale_div", "op": "constant", "inputs": [], "outputs": ["c_two"], "attributes": {"dtype": "float32", "scalar_float": 2.0}},
            {"id": "centered", "op": "sub", "inputs": ["ff_out", "ff_mu"], "outputs": ["ff_c"], "attributes": {}},
            {"id": "scaled", "op": "div", "inputs": ["ff_c", "c_two"], "outputs": ["ff_s"], "attributes": {}},
            {"id": "res2", "op": "add", "inputs": ["h1", "ff_s"], "outputs": ["h2"], "attributes": {"layer_index": 0}},
            {"id": "cast_h", "op": "cast", "inputs": ["h2"], "outputs": ["h2_f32"], "attributes": {"dtype": "float32"}},
            {"id": "head", "op": "matmul", "inputs": ["h2_f32", "exotic_hybrid.classifier"], "outputs": ["logits"], "attributes": {}},
        ],
        "outputs": ["logits"],
        "layer_output_taps": [{"layer_index": 0, "value": "h2"}],
        "final_hidden_output": "h2",
    }
    fused = fuse_graph(unfused)
    sample_inputs = {"input_ids": ("int32", [1, seq_len], [2, 5, 7])}
    ref_out = evaluate_ir_reference(fused, {"input_ids": ([1, seq_len], [2, 5, 7])}, weights_raw)["logits"][1]
    tensors = [pack_float32_tensor(name, sh, vals) for name, (sh, vals) in weights_raw.items()]
    cfg = {"model_type": "exotic_gated_delta_hybrid", "trust_remote_code": True, "vocab_size": vocab, "hidden_size": d_model}
    return ExoticFixture(
        name="exotic_gated_delta_hybrid",
        unfused_ir=unfused,
        fused_ir=fused,
        tensors=tensors,
        quant_descriptors=[],
        config=cfg,
        sample_inputs=sample_inputs,
        reference_logits=ref_out,
        reference_greedy_tokens=_argmax_last_axis(ref_out, vocab),
        weights_float=weights_raw,
    )


def _build_exotic_moe_quantized() -> ExoticFixture:
    rng = random.Random(303)
    vocab, d_model, experts, moe_inter, top_k = 16, 32, 4, 16, 2
    seq_len = 2
    group_size = 32

    qproj_float = _rng_values(rng, d_model * d_model, 0.35)
    q_w_tensor, q_s_tensor, q_b_tensor, q_dequant = pack_affine_q4_tensor(
        "exotic_moe.block0.q_proj", d_model, d_model, qproj_float, group_size=group_size, quant_index=0
    )

    weights_float: dict[str, tuple[list[int], list[float]]] = {
        "exotic_moe.embed_matrix": ([vocab, d_model], _rng_values(rng, vocab * d_model, 0.25)),
        "exotic_moe.block0.norm_w": ([d_model], _pos_values(rng, d_model)),
        "exotic_moe.block0.norm_b": ([d_model], _rng_values(rng, d_model, 0.05)),
        "exotic_moe.block0.router_w": ([d_model, experts], _rng_values(rng, d_model * experts, 0.3)),
        "exotic_moe.block0.bank_gate": ([experts, moe_inter, d_model], _rng_values(rng, experts * moe_inter * d_model, 0.2)),
        "exotic_moe.block0.bank_up": ([experts, moe_inter, d_model], _rng_values(rng, experts * moe_inter * d_model, 0.2)),
        "exotic_moe.block0.bank_down": ([experts, d_model, moe_inter], _rng_values(rng, experts * d_model * moe_inter, 0.2)),
        "exotic_moe.block0.out_rms": ([d_model], _pos_values(rng, d_model)),
        "exotic_moe.head_w": ([d_model, vocab], _rng_values(rng, d_model * vocab, 0.25)),
    }

    ir_weights = [{"name": k, "dtype": "float32", "shape": sh} for k, (sh, _) in weights_float.items()]
    ir_weights.extend(
        [
            {"name": q_w_tensor.name, "dtype": "uint32", "shape": list(q_w_tensor.shape)},
            {"name": q_s_tensor.name, "dtype": "float32", "shape": list(q_s_tensor.shape)},
            {"name": q_b_tensor.name, "dtype": "float32", "shape": list(q_b_tensor.shape)},
        ]
    )

    unfused = {
        "ir_version": "1.0.0",
        "model_name": "exotic_moe_quantized",
        "inputs": [{"name": "input_ids", "dtype": "int32", "shape": [1, seq_len]}],
        "weights": ir_weights,
        "nodes": [
            {"id": "emb", "op": "embedding", "inputs": ["exotic_moe.embed_matrix", "input_ids"], "outputs": ["h0"], "attributes": {}},
            {"id": "ln0", "op": "unfused_layer_norm", "inputs": ["h0", "exotic_moe.block0.norm_w", "exotic_moe.block0.norm_b"], "outputs": ["n0"], "attributes": {"eps": 1e-5}},
            {
                "id": "q_proj",
                "op": "quantized_matmul",
                "inputs": ["n0", q_w_tensor.name, q_s_tensor.name, q_b_tensor.name],
                "outputs": ["q_h"],
                "attributes": {"group_size": group_size, "bits": 4, "quant_mode": "affine", "transpose_b": True},
            },
            {"id": "router_lin", "op": "matmul", "inputs": ["q_h", "exotic_moe.block0.router_w"], "outputs": ["router_logits"], "attributes": {}},
            {"id": "router_sm", "op": "softmax", "inputs": ["router_logits"], "outputs": ["router_probs"], "attributes": {"axis": -1}},
            {"id": "router_tk", "op": "topk", "inputs": ["router_probs"], "outputs": ["top_idx", "top_w"], "attributes": {"k": top_k}},
            {"id": "w_sum", "op": "reduce_sum", "inputs": ["top_w"], "outputs": ["w_denom"], "attributes": {"axes": [-1], "keep_dims": True}},
            {"id": "w_norm", "op": "div", "inputs": ["top_w", "w_denom"], "outputs": ["top_w_norm"], "attributes": {}},
            {
                "id": "moe_exec",
                "op": "expert_dispatch",
                "inputs": ["q_h", "top_idx", "top_w_norm", "exotic_moe.block0.bank_gate", "exotic_moe.block0.bank_up", "exotic_moe.block0.bank_down"],
                "outputs": ["moe_out"],
                "attributes": {"top_k": top_k, "activation": "silu", "transpose_b": True, "norm_topk_prob": True},
            },
            {"id": "res1", "op": "add", "inputs": ["h0", "moe_out"], "outputs": ["h1"], "attributes": {"layer_index": 0}},
            {"id": "out_norm", "op": "unfused_rms_norm", "inputs": ["h1", "exotic_moe.block0.out_rms"], "outputs": ["h_final"], "attributes": {"eps": 1e-5}},
            {"id": "head", "op": "matmul", "inputs": ["h_final", "exotic_moe.head_w"], "outputs": ["logits"], "attributes": {}},
        ],
        "outputs": ["logits"],
        "layer_output_taps": [{"layer_index": 0, "value": "h1"}],
        "final_hidden_output": "h_final",
    }
    fused = fuse_graph(unfused)
    sample_inputs = {"input_ids": ("int32", [1, seq_len], [3, 11])}
    dequant_map = {q_w_tensor.name: ([d_model, d_model], q_dequant)}
    ref_out = evaluate_ir_reference(
        fused,
        {"input_ids": ([1, seq_len], [3, 11])},
        weights_float,
        dequantized_weights=dequant_map,
    )["logits"][1]
    tensors = [pack_float32_tensor(name, sh, vals) for name, (sh, vals) in weights_float.items()]
    tensors.extend([q_w_tensor, q_s_tensor, q_b_tensor])
    sorted_names = sorted(t.name for t in tensors)
    name_to_idx = {name: i for i, name in enumerate(sorted_names)}
    q_desc = QuantDescriptorSpec(
        scheme="affine",
        bits=4,
        group_size=group_size,
        primary_tensor_index=name_to_idx[q_w_tensor.name],
        scale_tensor_index=name_to_idx[q_s_tensor.name],
        zero_point_tensor_index=name_to_idx[q_b_tensor.name],
    )
    cfg = {"model_type": "exotic_moe_quantized", "trust_remote_code": True, "vocab_size": vocab, "hidden_size": d_model}
    return ExoticFixture(
        name="exotic_moe_quantized",
        unfused_ir=unfused,
        fused_ir=fused,
        tensors=tensors,
        quant_descriptors=[q_desc],
        config=cfg,
        sample_inputs=sample_inputs,
        reference_logits=ref_out,
        reference_greedy_tokens=_argmax_last_axis(ref_out, vocab),
        weights_float={**weights_float, **dequant_map},
    )


def build_exotic_fixture(name: str) -> ExoticFixture:
    if name == "exotic_gated_norm_attn":
        return _build_exotic_gated_norm_attn()
    if name == "exotic_gated_delta_hybrid":
        return _build_exotic_gated_delta_hybrid()
    if name == "exotic_moe_quantized":
        return _build_exotic_moe_quantized()
    raise ValueError(f"Unknown exotic topology '{name}'. Expected one of: {', '.join(EXOTIC_TOPOLOGIES)}")

from __future__ import annotations

import argparse
import importlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np


def _optional_import(name: str) -> Any | None:
    try:
        return importlib.import_module(name)
    except Exception:
        return None


def _is_torch_tensor(x: Any) -> bool:
    return type(x).__module__.startswith("torch")


@dataclass
class GumbelMuZeroConfig:
    max_considered_actions: int = 16
    num_simulations: int = 16
    c_visit: float = 50.0
    c_scale: float = 0.1
    gumbel_scale: float = 1.0
    max_value: float = 1.0
    min_value: float = -1.0


def sequential_halving_phases(considered: int, simulations: int) -> list[tuple[int, int]]:
    if considered <= 0 or simulations <= 0:
        return []
    k = max(1, int(considered))
    num_phases = max(1, math.ceil(math.log2(k))) if k > 1 else 1
    remaining = int(simulations)
    m = k
    phases: list[tuple[int, int]] = []
    for _ in range(num_phases):
        if remaining <= 0:
            break
        survivors = min(m, remaining)
        proposed = max(1, remaining // max(1, num_phases * m))
        visits = min(proposed, remaining // max(1, survivors))
        if visits <= 0:
            break
        phases.append((survivors, visits))
        remaining -= survivors * visits
        m = max(1, m // 2)
    return phases


def _masked_softmax_np(logits: np.ndarray, legal_mask: np.ndarray | None) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    if legal_mask is not None:
        mask = np.asarray(legal_mask, dtype=bool)
        masked = np.where(mask, x, -1e9)
        row_max = np.max(masked, axis=-1, keepdims=True)
        exps = np.where(mask, np.exp(masked - row_max), 0.0)
        denom = np.sum(exps, axis=-1, keepdims=True)
        n_legal = np.sum(mask, axis=-1, keepdims=True)
        valid = denom > 0
        uniform = np.where(mask, 1.0 / np.maximum(n_legal, 1), 0.0)
        return np.where(valid, exps / np.where(valid, denom, 1.0), uniform)
    row_max = np.max(x, axis=-1, keepdims=True)
    exps = np.exp(x - row_max)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def _masked_softmax_torch(logits: Any, legal_mask: Any | None) -> Any:
    torch = importlib.import_module("torch")
    if legal_mask is not None:
        mask = legal_mask.to(dtype=torch.bool)
        masked = logits.masked_fill(~mask, -1e9)
        probs = torch.softmax(masked, dim=-1) * mask.to(dtype=logits.dtype)
        denom = probs.sum(dim=-1, keepdim=True)
        n_legal = mask.sum(dim=-1, keepdim=True).clamp(min=1).to(dtype=logits.dtype)
        uniform = mask.to(dtype=logits.dtype) / n_legal
        return torch.where(denom > 0, probs / denom.clamp(min=1e-12), uniform)
    return torch.softmax(logits, dim=-1)


def compute_mixed_value(root_value: Any, visits: Any, priors: Any, q_values: Any) -> Any:
    if _is_torch_tensor(visits) or _is_torch_tensor(q_values) or _is_torch_tensor(priors):
        torch = importlib.import_module("torch")
        rv = torch.as_tensor(root_value, dtype=torch.float32, device=q_values.device)
        v = visits.to(dtype=torch.float32)
        p = priors.to(dtype=torch.float32).clamp(min=0.0)
        q = q_values.to(dtype=torch.float32)
        sum_n = v.sum(dim=-1)
        visited = v > 0
        vis_p = torch.where(visited, p, torch.zeros_like(p))
        sum_pi = vis_p.sum(dim=-1)
        sum_pi_q = (vis_p * q).sum(dim=-1)
        valid = (sum_n > 0) & (sum_pi > 1e-12)
        safe_pi = torch.where(valid, sum_pi, torch.ones_like(sum_pi))
        vmix = (rv + (sum_n / safe_pi) * sum_pi_q) / (1.0 + sum_n)
        return torch.where(valid, vmix, rv)

    rv_np = np.asarray(root_value, dtype=np.float64)
    v_np = np.asarray(visits, dtype=np.float64)
    p_np = np.maximum(0.0, np.asarray(priors, dtype=np.float64))
    q_np = np.asarray(q_values, dtype=np.float64)
    sum_n = np.sum(v_np, axis=-1)
    visited = v_np > 0
    vis_p = np.where(visited, p_np, 0.0)
    sum_pi = np.sum(vis_p, axis=-1)
    sum_pi_q = np.sum(vis_p * q_np, axis=-1)
    valid = (sum_n > 0) & (sum_pi > 1e-12)
    safe_pi = np.where(valid, sum_pi, 1.0)
    vmix = (rv_np + (sum_n / safe_pi) * sum_pi_q) / (1.0 + sum_n)
    return np.where(valid, vmix, rv_np)


def normalize_q_values(
    q_values: Any,
    min_q: Any | None = None,
    max_q: Any | None = None,
    mask: Any | None = None,
    min_spread: float = 0.25,
) -> Any:
    if _is_torch_tensor(q_values):
        torch = importlib.import_module("torch")
        q = q_values.to(dtype=torch.float32)
        if min_q is None or max_q is None:
            if mask is not None:
                m = mask.to(dtype=torch.bool)
                q_min_src = q.masked_fill(~m, float("inf"))
                q_max_src = q.masked_fill(~m, float("-inf"))
                lo = q_min_src.min(dim=-1, keepdim=True).values
                hi = q_max_src.max(dim=-1, keepdim=True).values
            else:
                lo = q.min(dim=-1, keepdim=True).values
                hi = q.max(dim=-1, keepdim=True).values
        else:
            lo = torch.as_tensor(min_q, dtype=torch.float32, device=q.device)
            hi = torch.as_tensor(max_q, dtype=torch.float32, device=q.device)
            if lo.ndim < q.ndim:
                lo = lo.unsqueeze(-1)
                hi = hi.unsqueeze(-1)
        spread = hi - lo
        denom = spread.clamp(min=max(1e-6, float(min_spread)))
        scaled = ((q - lo) / denom).clamp(0.0, 1.0)
        fallback = (0.5 * (q + 1.0)).clamp(0.0, 1.0)
        return torch.where(spread > 1e-6, scaled, fallback)

    q_np = np.asarray(q_values, dtype=np.float64)
    if min_q is None or max_q is None:
        if mask is not None:
            m = np.asarray(mask, dtype=bool)
            lo = np.min(np.where(m, q_np, np.inf), axis=-1, keepdims=True)
            hi = np.max(np.where(m, q_np, -np.inf), axis=-1, keepdims=True)
        else:
            lo = np.min(q_np, axis=-1, keepdims=True)
            hi = np.max(q_np, axis=-1, keepdims=True)
    else:
        lo = np.asarray(min_q, dtype=np.float64)
        hi = np.asarray(max_q, dtype=np.float64)
        if lo.ndim < q_np.ndim:
            lo = lo[..., None]
            hi = hi[..., None]
    spread = hi - lo
    denom = np.maximum(spread, max(1e-6, float(min_spread)))
    scaled = np.clip((q_np - lo) / denom, 0.0, 1.0)
    fallback = np.clip(0.5 * (q_np + 1.0), 0.0, 1.0)
    return np.where(spread > 1e-6, scaled, fallback)


def sigma_transform(normalized_q: Any, max_visit: Any, config: GumbelMuZeroConfig) -> Any:
    if _is_torch_tensor(normalized_q):
        torch = importlib.import_module("torch")
        mv = torch.as_tensor(max_visit, dtype=normalized_q.dtype, device=normalized_q.device)
        if mv.ndim < normalized_q.ndim:
            mv = mv.unsqueeze(-1)
        return (config.c_visit + mv) * config.c_scale * normalized_q
    mv_np = np.asarray(max_visit, dtype=np.float64)
    q_np = np.asarray(normalized_q, dtype=np.float64)
    if mv_np.ndim < q_np.ndim:
        mv_np = mv_np[..., None]
    return (config.c_visit + mv_np) * config.c_scale * q_np


def compute_completed_q(
    root_value: Any,
    visits: Any,
    priors: Any,
    q_values: Any,
    legal_mask: Any | None = None,
    normalize: bool = True,
) -> Any:
    if _is_torch_tensor(visits) or _is_torch_tensor(q_values):
        torch = importlib.import_module("torch")
        v = visits
        p = priors
        if legal_mask is not None:
            m = legal_mask.to(dtype=torch.bool)
            v = torch.where(m, v, torch.zeros_like(v))
            p = torch.where(m, p, torch.zeros_like(p))
        vmix = compute_mixed_value(root_value, v, p, q_values)
        raw = torch.where(v > 0, q_values.to(dtype=torch.float32), vmix.unsqueeze(-1))
        if not normalize:
            return raw
        if legal_mask is not None:
            m = legal_mask.to(dtype=torch.bool)
            lo = torch.minimum(vmix.unsqueeze(-1), raw.masked_fill(~m, float("inf")).min(dim=-1, keepdim=True).values)
            hi = torch.maximum(vmix.unsqueeze(-1), raw.masked_fill(~m, float("-inf")).max(dim=-1, keepdim=True).values)
            out = normalize_q_values(raw, min_q=lo, max_q=hi, mask=m)
            return torch.where(m, out, torch.zeros_like(out))
        lo = torch.minimum(vmix.unsqueeze(-1), raw.min(dim=-1, keepdim=True).values)
        hi = torch.maximum(vmix.unsqueeze(-1), raw.max(dim=-1, keepdim=True).values)
        return normalize_q_values(raw, min_q=lo, max_q=hi)

    v_np = np.asarray(visits, dtype=np.int64)
    p_np = np.asarray(priors, dtype=np.float64)
    q_np = np.asarray(q_values, dtype=np.float64)
    if legal_mask is not None:
        m = np.asarray(legal_mask, dtype=bool)
        v_np = np.where(m, v_np, 0)
        p_np = np.where(m, p_np, 0.0)
    else:
        m = None
    vmix = np.asarray(compute_mixed_value(root_value, v_np, p_np, q_np), dtype=np.float64)
    raw = np.where(v_np > 0, q_np, vmix[..., None])
    if not normalize:
        return raw
    if m is not None:
        lo = np.minimum(vmix[..., None], np.min(np.where(m, raw, np.inf), axis=-1, keepdims=True))
        hi = np.maximum(vmix[..., None], np.max(np.where(m, raw, -np.inf), axis=-1, keepdims=True))
        out = normalize_q_values(raw, min_q=lo, max_q=hi, mask=m)
        return np.where(m, out, 0.0)
    lo = np.minimum(vmix[..., None], np.min(raw, axis=-1, keepdims=True))
    hi = np.maximum(vmix[..., None], np.max(raw, axis=-1, keepdims=True))
    return normalize_q_values(raw, min_q=lo, max_q=hi)


def compute_improved_policy(
    logits: Any,
    root_value: Any,
    visits: Any,
    q_values: Any,
    config: GumbelMuZeroConfig = GumbelMuZeroConfig(),
    legal_mask: Any | None = None,
    priors: Any | None = None,
) -> Any:
    if _is_torch_tensor(logits):
        torch = importlib.import_module("torch")
        if priors is None:
            priors = _masked_softmax_torch(logits, legal_mask)
        completed = compute_completed_q(root_value, visits, priors, q_values, legal_mask=legal_mask, normalize=True)
        if legal_mask is not None:
            v_legal = torch.where(legal_mask.to(dtype=torch.bool), visits, torch.zeros_like(visits))
        else:
            v_legal = visits
        max_visit = v_legal.max(dim=-1).values
        improved_logits = logits.to(dtype=torch.float32) + sigma_transform(completed, max_visit, config)
        return _masked_softmax_torch(improved_logits, legal_mask)

    logits_np = np.asarray(logits, dtype=np.float64)
    if priors is None:
        priors = _masked_softmax_np(logits_np, legal_mask)
    completed = compute_completed_q(root_value, visits, priors, q_values, legal_mask=legal_mask, normalize=True)
    v_np = np.asarray(visits, dtype=np.int64)
    if legal_mask is not None:
        v_np = np.where(np.asarray(legal_mask, dtype=bool), v_np, 0)
    max_visit = np.max(v_np, axis=-1)
    improved_logits = logits_np + sigma_transform(completed, max_visit, config)
    return _masked_softmax_np(improved_logits, legal_mask)


def gumbel_muzero_root_search(
    logits: Any,
    root_value: Any,
    legal_mask: Any,
    q_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    config: GumbelMuZeroConfig = GumbelMuZeroConfig(),
    rng: np.random.Generator | None = None,
    gumbels: Any | None = None,
) -> dict[str, Any]:
    use_torch = _is_torch_tensor(logits)
    logits_np = np.asarray(logits.detach().cpu() if use_torch else logits, dtype=np.float64)
    squeezed = logits_np.ndim == 1
    if squeezed:
        logits_np = logits_np[None, :]
        mask_np = np.asarray(legal_mask.detach().cpu() if _is_torch_tensor(legal_mask) else legal_mask, dtype=bool)[None, :]
        rv_np = np.asarray([float(root_value.detach().cpu().item() if _is_torch_tensor(root_value) else root_value)], dtype=np.float64)
    else:
        mask_np = np.asarray(legal_mask.detach().cpu() if _is_torch_tensor(legal_mask) else legal_mask, dtype=bool)
        rv_np = np.asarray(root_value.detach().cpu() if _is_torch_tensor(root_value) else root_value, dtype=np.float64).reshape(-1)

    bsz, num_actions = logits_np.shape
    if gumbels is None:
        gen = rng or np.random.default_rng(0)
        u = np.clip(gen.uniform(0.0, 1.0, size=(bsz, num_actions)), 1e-7, 1.0 - 1e-7)
        g_np = -np.log(-np.log(u))
    else:
        g_np = np.asarray(gumbels.detach().cpu() if _is_torch_tensor(gumbels) else gumbels, dtype=np.float64).reshape(bsz, num_actions)

    priors = _masked_softmax_np(logits_np, mask_np)
    visits = np.zeros((bsz, num_actions), dtype=np.int64)
    q_vals = np.zeros((bsz, num_actions), dtype=np.float64)

    initial_scores = np.where(mask_np, logits_np + config.gumbel_scale * g_np, -1e18)
    max_legal = int(np.max(np.sum(mask_np, axis=-1)))
    k = min(config.max_considered_actions, max_legal)
    sorted_actions = np.argsort(-initial_scores, axis=-1)[:, :k]
    phases = sequential_halving_phases(k, config.num_simulations)

    candidates = sorted_actions
    phases_executed = 0
    for survivors, visits_per_action in phases:
        active = candidates[:, :survivors]
        for _ in range(visits_per_action):
            flat_b = np.repeat(np.arange(bsz, dtype=np.int64), survivors)
            flat_a = active.reshape(-1)
            legal_step = mask_np[flat_b, flat_a]
            sim_q = np.asarray(q_fn(flat_b, flat_a), dtype=np.float64).reshape(-1)
            for b_idx, a_idx, q_item, ok in zip(flat_b, flat_a, sim_q, legal_step):
                if ok:
                    visits[b_idx, a_idx] += 1
                    n_cur = visits[b_idx, a_idx]
                    q_vals[b_idx, a_idx] += (q_item - q_vals[b_idx, a_idx]) / float(n_cur)

        phases_executed += 1
        completed = compute_completed_q(rv_np, visits, priors, q_vals, legal_mask=mask_np, normalize=True)
        max_v = np.max(visits, axis=-1)
        sig = sigma_transform(completed, max_v, config)
        full_scores = np.where(mask_np, g_np * config.gumbel_scale + logits_np + sig, -1e18)
        act_scores = np.take_along_axis(full_scores, active, axis=-1)
        order = np.argsort(-act_scores, axis=-1)
        next_keep = max(1, survivors // 2)
        candidates = np.take_along_axis(active, order[:, :next_keep], axis=-1)

    completed_final = compute_completed_q(rv_np, visits, priors, q_vals, legal_mask=mask_np, normalize=True)
    improved_policy = compute_improved_policy(
        logits_np, rv_np, visits, q_vals, config=config, legal_mask=mask_np, priors=priors
    )
    max_v_final = np.max(visits, axis=-1)
    final_scores = np.where(mask_np, g_np * config.gumbel_scale + logits_np + sigma_transform(completed_final, max_v_final, config), -1e18)
    final_cand_scores = np.take_along_axis(final_scores, candidates, axis=-1)
    best_pos = np.argmax(final_cand_scores, axis=-1)
    selected = candidates[np.arange(bsz), best_pos]
    vmix = compute_mixed_value(rv_np, visits, priors, q_vals)

    if squeezed:
        selected_out: Any = int(selected[0])
        improved_out: Any = improved_policy[0]
        completed_out: Any = completed_final[0]
        visits_out: Any = visits[0]
        vmix_out: Any = float(vmix[0])
    else:
        selected_out = selected
        improved_out = improved_policy
        completed_out = completed_final
        visits_out = visits
        vmix_out = vmix

    if use_torch:
        torch = importlib.import_module("torch")
        dev = logits.device
        selected_out = torch.as_tensor(selected_out, dtype=torch.int64, device=dev)
        improved_out = torch.as_tensor(improved_out, dtype=torch.float32, device=dev)
        completed_out = torch.as_tensor(completed_out, dtype=torch.float32, device=dev)
        visits_out = torch.as_tensor(visits_out, dtype=torch.int64, device=dev)
        vmix_out = torch.as_tensor(vmix_out, dtype=torch.float32, device=dev)

    return {
        "selected_action": selected_out,
        "improved_policy": improved_out,
        "completed_q": completed_out,
        "visits": visits_out,
        "mixed_value": vmix_out,
        "phases_executed": phases_executed,
    }


def gumbel_policy_kl_loss(
    policy_logits: Any,
    improved_policy: Any,
    legal_mask: Any | None = None,
) -> Any:
    if _is_torch_tensor(policy_logits):
        torch = importlib.import_module("torch")
        F = importlib.import_module("torch.nn.functional")
        target = improved_policy.to(dtype=policy_logits.dtype, device=policy_logits.device).clamp(min=0.0)
        if legal_mask is not None:
            mask = legal_mask.to(dtype=torch.bool, device=policy_logits.device)
            masked_logits = policy_logits.masked_fill(~mask, -1e9)
            log_pred = F.log_softmax(masked_logits, dim=-1)
            target = target * mask.to(dtype=policy_logits.dtype)
            target = target / target.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            log_target = torch.where(mask & (target > 0), torch.log(target.clamp(min=1e-12)), torch.zeros_like(target))
            kl = torch.where(mask & (target > 0), target * (log_target - log_pred), torch.zeros_like(target))
            return kl.sum(dim=-1).mean()
        log_pred = F.log_softmax(policy_logits, dim=-1)
        target = target / target.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        log_target = torch.where(target > 0, torch.log(target.clamp(min=1e-12)), torch.zeros_like(target))
        kl = torch.where(target > 0, target * (log_target - log_pred), torch.zeros_like(target))
        return kl.sum(dim=-1).mean()

    logits_np = np.asarray(policy_logits, dtype=np.float64)
    target_np = np.maximum(0.0, np.asarray(improved_policy, dtype=np.float64))
    if legal_mask is not None:
        m = np.asarray(legal_mask, dtype=bool)
        masked_logits = np.where(m, logits_np, -1e9)
        target_np = np.where(m, target_np, 0.0)
    else:
        m = np.ones_like(logits_np, dtype=bool)
        masked_logits = logits_np
    row_max = np.max(masked_logits, axis=-1, keepdims=True)
    log_pred = masked_logits - row_max - np.log(np.sum(np.exp(masked_logits - row_max), axis=-1, keepdims=True))
    target_np = target_np / np.maximum(np.sum(target_np, axis=-1, keepdims=True), 1e-12)
    pos = m & (target_np > 0)
    safe_t = np.where(pos, target_np, 1.0)
    kl = np.where(pos, target_np * (np.log(safe_t) - log_pred), 0.0)
    return float(np.mean(np.sum(kl, axis=-1)))


def run_mctx_gumbel_muzero(
    logits: Any,
    root_value: Any,
    legal_mask: Any,
    recurrent_fn: Any,
    config: GumbelMuZeroConfig = GumbelMuZeroConfig(),
    rng: np.random.Generator | None = None,
    embedding: Any | None = None,
) -> dict[str, Any]:
    jax = _optional_import("jax")
    mctx = _optional_import("mctx")
    if jax is not None and mctx is not None and embedding is not None:
        jnp = importlib.import_module("jax.numpy")
        mask = jnp.asarray(legal_mask, dtype=jnp.bool_)
        root_logits = jnp.where(mask, jnp.asarray(logits, dtype=jnp.float32), -1e9)
        root = mctx.RootFnOutput(
            prior_logits=root_logits,
            value=jnp.asarray(root_value, dtype=jnp.float32),
            embedding=embedding,
        )
        key = jax.random.PRNGKey(int((rng or np.random.default_rng(0)).integers(0, 2**31 - 1)))
        out = mctx.gumbel_muzero_policy(
            params=None,
            rng_key=key,
            root=root,
            recurrent_fn=recurrent_fn,
            num_simulations=config.num_simulations,
            max_num_considered_actions=config.max_considered_actions,
            qtransform=mctx.qtransform_completed_by_mix_value,
            gumbel_scale=config.gumbel_scale,
        )
        return {
            "backend": "mctx",
            "selected_action": np.asarray(out.action),
            "improved_policy": np.asarray(out.action_weights),
        }

    def _fallback_q(b_idx: np.ndarray, acts: np.ndarray) -> np.ndarray:
        return np.asarray(recurrent_fn(b_idx, acts), dtype=np.float64)

    res = gumbel_muzero_root_search(logits, root_value, legal_mask, _fallback_q, config=config, rng=rng)
    res["backend"] = "fallback"
    return res


def build_parity_vector() -> dict[str, Any]:
    cfg = GumbelMuZeroConfig(
        max_considered_actions=4,
        num_simulations=10,
        c_visit=50.0,
        c_scale=1.0,
        gumbel_scale=1.0,
    )
    root_value = 0.25
    actions = [3, 7, 11, 19, 42]
    logits = np.array([1.2, -0.4, 0.7, 0.1, -0.9], dtype=np.float64)
    priors = _masked_softmax_np(logits, None)
    gumbels = np.array([0.45, -0.20, 1.05, 0.30, -0.75], dtype=np.float64)
    visits = np.array([5, 0, 3, 2, 0], dtype=np.int64)
    q_values = np.array([0.60, 0.0, -0.35, 0.85, 0.0], dtype=np.float64)

    vmix = float(compute_mixed_value(root_value, visits, priors, q_values))
    completed = compute_completed_q(root_value, visits, priors, q_values, normalize=True)
    improved = compute_improved_policy(logits, root_value, visits, q_values, config=cfg, priors=priors)
    phases = sequential_halving_phases(cfg.max_considered_actions, cfg.num_simulations)

    max_v = int(np.max(visits))
    gumbel_scores = gumbels * cfg.gumbel_scale + logits + sigma_transform(completed, max_v, cfg)
    best_action = actions[int(np.argmax(gumbel_scores))]

    return {
        "config": asdict(cfg),
        "root_value": root_value,
        "stats": [
            {
                "action": int(a),
                "logit": float(l),
                "prior": float(p),
                "gumbel": float(g),
                "visits": int(n),
                "q_value": float(q),
            }
            for a, l, p, g, n, q in zip(actions, logits, priors, gumbels, visits, q_values)
        ],
        "expected_mixed_value": vmix,
        "expected_completed_q": {str(a): float(c) for a, c in zip(actions, completed)},
        "expected_improved_policy": {str(a): float(pi) for a, pi in zip(actions, improved)},
        "expected_phases": [[int(s), int(v)] for s, v in phases],
        "expected_best_action": int(best_action),
    }


def _run_smoke() -> dict[str, Any]:
    logits = np.array([0.5, -0.2, 1.1, 0.0], dtype=np.float64)
    mask = np.array([True, True, True, False], dtype=bool)
    true_q = np.array([0.9, 0.2, -0.4, 0.0], dtype=np.float64)
    cfg = GumbelMuZeroConfig(max_considered_actions=3, num_simulations=6)
    res = gumbel_muzero_root_search(
        logits, root_value=0.1, legal_mask=mask, q_fn=lambda _, a: true_q[a], config=cfg, rng=np.random.default_rng(7)
    )
    prior = _masked_softmax_np(logits, mask)
    ev_prior = float(np.sum(prior * true_q))
    ev_improved = float(np.sum(res["improved_policy"] * true_q))
    kl = gumbel_policy_kl_loss(logits, res["improved_policy"], mask)
    return {
        "selected_action": res["selected_action"],
        "phases_executed": res["phases_executed"],
        "ev_prior": ev_prior,
        "ev_improved": ev_improved,
        "policy_improved": ev_improved >= ev_prior - 1e-9,
        "kl_loss": kl,
        "mctx_installed": _optional_import("mctx") is not None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--parity-vector", action="store_true")
    args = parser.parse_args(argv)
    if not args.smoke and not args.parity_vector:
        args.smoke = True
    output: dict[str, Any] = {}
    if args.smoke:
        output["smoke"] = _run_smoke()
    if args.parity_vector:
        output["parity_vector"] = build_parity_vector()
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

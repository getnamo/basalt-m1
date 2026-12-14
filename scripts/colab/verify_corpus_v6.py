from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import chess
import numpy as np
import torch

from corpus_v6_state_model import (
    V6_ALT_WIDTH,
    V6_DOMAINS,
    V6_DOMAIN_TO_ID,
    V6_MAX_P1_STEPS,
    V6_SCHEMA_VERSION,
    compute_canonical_state_hashes_np,
    decode_obs_to_env,
    extract_heldout_hashes,
)
from envs_unified import ACTION_COUNT, OBS_LENGTH, ChessEnv, _chess_canonical_action, rubik_inverse_action


def _fail(msg: str) -> None:
    raise RuntimeError(f"[verify_corpus_v6 FAILED] {msg}")


def _check_schema_and_dtypes(corpus: dict[str, Any]) -> None:
    if not isinstance(corpus, dict):
        _fail("Corpus payload must be a dict")
    for top_k in ("p1_transitions", "p2_policy_value"):
        if top_k not in corpus:
            _fail(f"Missing top-level key '{top_k}'")

    p1 = corpus["p1_transitions"]
    p2 = corpus["p2_policy_value"]
    meta = corpus.get("meta", {})
    if meta and int(meta.get("schema_version", V6_SCHEMA_VERSION)) != V6_SCHEMA_VERSION:
        _fail(f"Expected schema_version {V6_SCHEMA_VERSION}, got {meta.get('schema_version')}")

    expected_p1 = {
        "domain_id": (1, torch.int8),
        "obs_seq": (3, torch.uint8),
        "action_seq": (2, torch.int16),
        "inv_act_seq": (2, torch.int16),
        "step_mask": (2, torch.bool),
        "is_terminal": (2, torch.bool),
        "dist_delta": (2, torch.int8),
    }
    for k, (ndim, dt) in expected_p1.items():
        if k not in p1:
            _fail(f"Missing p1_transitions['{k}']")
        t = p1[k]
        if not isinstance(t, torch.Tensor) or t.ndim != ndim or t.dtype != dt:
            _fail(f"p1_transitions['{k}'] expected ndim={ndim}, dtype={dt}; got shape={getattr(t, 'shape', None)}, dtype={getattr(t, 'dtype', None)}")

    n_p1 = p1["domain_id"].shape[0]
    if n_p1 <= 0:
        _fail("p1_transitions is empty")
    if tuple(p1["obs_seq"].shape) != (n_p1, V6_MAX_P1_STEPS + 1, OBS_LENGTH):
        _fail(f"Unexpected p1 obs_seq shape: {tuple(p1['obs_seq'].shape)}")
    for k in ("action_seq", "inv_act_seq", "step_mask", "is_terminal", "dist_delta"):
        if tuple(p1[k].shape) != (n_p1, V6_MAX_P1_STEPS):
            _fail(f"Unexpected p1 {k} shape: {tuple(p1[k].shape)}")

    expected_p2 = {
        "domain_id": (1, torch.int8),
        "obs": (2, torch.uint8),
        "next_obs": (2, torch.uint8),
        "hs_obs": (2, torch.uint8),
        "has_hs": (1, torch.bool),
        "hs_horizon": (1, torch.uint8),
        "best_action": (1, torch.int16),
        "alt_actions": (2, torch.int16),
        "alt_probs": (2, torch.float16),
        "target_type": (1, torch.int8),
        "value_target": (1, torch.float32),
        "dist_to_goal": (1, torch.int16),
        "state_hash": (1, torch.uint64),
    }
    for k, (ndim, dt) in expected_p2.items():
        if k not in p2:
            _fail(f"Missing p2_policy_value['{k}']")
        t = p2[k]
        if not isinstance(t, torch.Tensor) or t.ndim != ndim or t.dtype != dt:
            _fail(f"p2_policy_value['{k}'] expected ndim={ndim}, dtype={dt}; got shape={getattr(t, 'shape', None)}, dtype={getattr(t, 'dtype', None)}")

    n_p2 = p2["domain_id"].shape[0]
    if n_p2 <= 0:
        _fail("p2_policy_value is empty")
    for k in ("obs", "next_obs", "hs_obs"):
        if tuple(p2[k].shape) != (n_p2, OBS_LENGTH):
            _fail(f"Unexpected p2 {k} shape: {tuple(p2[k].shape)}")
    for k in ("alt_actions", "alt_probs"):
        if tuple(p2[k].shape) != (n_p2, V6_ALT_WIDTH):
            _fail(f"Unexpected p2 {k} shape: {tuple(p2[k].shape)}")


def _stratified_sample_indices(domain_ids: torch.Tensor, max_samples: int, seed: int = 2026) -> np.ndarray:
    n = domain_ids.shape[0]
    if n <= max_samples:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    d_np = domain_ids.numpy()
    present = [int(d) for d in np.unique(d_np)]
    per_d = max(1, max_samples // max(1, len(present)))
    picks: list[np.ndarray] = []
    for d in present:
        pool = np.flatnonzero(d_np == d)
        take = min(per_d, pool.size)
        picks.append(rng.choice(pool, size=take, replace=False))
    merged = np.concatenate(picks)
    if merged.size > max_samples:
        merged = rng.choice(merged, size=max_samples, replace=False)
    return np.sort(merged)


def verify_transition_and_invertibility(
    p1: dict[str, torch.Tensor],
    p2: dict[str, torch.Tensor],
    sample_size: int = 10_000,
) -> dict[str, int]:
    p1_idxs = _stratified_sample_indices(p1["domain_id"], sample_size, seed=101)
    p1_obs_np = p1["obs_seq"].numpy()
    p1_act_np = p1["action_seq"].numpy()
    p1_inv_np = p1["inv_act_seq"].numpy()
    p1_mask_np = p1["step_mask"].numpy()
    p1_term_np = p1["is_terminal"].numpy()
    p1_dom_np = p1["domain_id"].numpy()

    p1_steps_checked = 0
    rubik_inv_checked = 0

    for i in p1_idxs:
        dom = int(p1_dom_np[i])
        env = decode_obs_to_env(p1_obs_np[i, 0])
        if env.encode_obs() != p1_obs_np[i, 0].tolist():
            _fail(f"P1 row {i} (domain={V6_DOMAINS[dom]}): decode_obs_to_env roundtrip mismatch at t=0")

        for j in range(V6_MAX_P1_STEPS):
            if not bool(p1_mask_np[i, j]):
                if int(p1_act_np[i, j]) != -1 or int(p1_inv_np[i, j]) != -1:
                    _fail(f"P1 row {i} step {j}: masked step must have action_seq=-1 and inv_act_seq=-1")
                continue
            act = int(p1_act_np[i, j])
            if act < 0 or act >= ACTION_COUNT:
                _fail(f"P1 row {i} step {j}: invalid action {act}")
            if act not in env.legal_actions():
                _fail(f"P1 row {i} step {j} (domain={V6_DOMAINS[dom]}): illegal action {act}")
            env.step(act)
            pred_obs = env.encode_obs()
            exp_obs = p1_obs_np[i, j + 1].tolist()
            if pred_obs != exp_obs:
                diffs = [(k, pred_obs[k], exp_obs[k]) for k in range(OBS_LENGTH) if pred_obs[k] != exp_obs[k]]
                _fail(f"P1 row {i} step {j} (domain={V6_DOMAINS[dom]}): transition T_D(s_t, a_t) != s_{{t+1}} diffs={diffs[:6]}")
            expected_term = env.outcome != "ongoing"
            if bool(p1_term_np[i, j]) != expected_term:
                _fail(f"P1 row {i} step {j}: is_terminal={bool(p1_term_np[i, j])} != {expected_term}")
            p1_steps_checked += 1

            if dom <= 3:
                inv_a = int(p1_inv_np[i, j])
                exp_inv = rubik_inverse_action(act)
                if inv_a < 0 or inv_a != exp_inv:
                    _fail(f"P1 row {i} step {j}: Rubik inv_act_seq={inv_a} != {exp_inv}")
                env_next = decode_obs_to_env(p1_obs_np[i, j + 1])
                env_next.step(inv_a)
                back_obs = env_next.encode_obs()
                orig_obs = p1_obs_np[i, j].tolist()
                if back_obs != orig_obs:
                    _fail(f"P1 row {i} step {j} (domain={V6_DOMAINS[dom]}): invertibility T_D(s_{{t+1}}, a^-1) != s_t")
                rubik_inv_checked += 1
            else:
                if int(p1_inv_np[i, j]) != -1:
                    _fail(f"P1 row {i} step {j}: 2-player domain must have inv_act_seq == -1, got {int(p1_inv_np[i, j])}")

    p2_idxs = _stratified_sample_indices(p2["domain_id"], sample_size, seed=202)
    p2_obs_np = p2["obs"].numpy()
    p2_next_np = p2["next_obs"].numpy()
    p2_best_np = p2["best_action"].numpy()
    p2_dom_np = p2["domain_id"].numpy()

    p2_steps_checked = 0
    for i in p2_idxs:
        dom = int(p2_dom_np[i])
        act = int(p2_best_np[i])
        env = decode_obs_to_env(p2_obs_np[i])
        if env.encode_obs() != p2_obs_np[i].tolist():
            _fail(f"P2 row {i} (domain={V6_DOMAINS[dom]}): decode_obs_to_env roundtrip mismatch")
        if act not in env.legal_actions():
            _fail(f"P2 row {i} (domain={V6_DOMAINS[dom]}): best_action={act} not legal")
        env.step(act)
        pred_next = env.encode_obs()
        exp_next = p2_next_np[i].tolist()
        if pred_next != exp_next:
            diffs = [(k, pred_next[k], exp_next[k]) for k in range(OBS_LENGTH) if pred_next[k] != exp_next[k]]
            _fail(f"P2 row {i} (domain={V6_DOMAINS[dom]}): T_D(obs, best_action) != next_obs diffs={diffs[:6]}")
        p2_steps_checked += 1

    return {
        "p1_steps_checked": p1_steps_checked,
        "p2_steps_checked": p2_steps_checked,
        "rubik_inv_checked": rubik_inv_checked,
    }


def verify_subgoal_hygiene(p2: dict[str, torch.Tensor]) -> dict[str, float]:
    has_hs = p2["has_hs"].bool()
    hs_obs = p2["hs_obs"]
    hs_h = p2["hs_horizon"]

    hs_nonzero = hs_obs.abs().sum(dim=-1) > 0
    bad_true = int((has_hs & (~hs_nonzero)).sum().item())
    if bad_true > 0:
        _fail(f"Subgoal hygiene violated: {bad_true} rows have has_hs=True with all-zero hs_obs")
    bad_false_obs = int(((~has_hs) & hs_nonzero).sum().item())
    if bad_false_obs > 0:
        _fail(f"Subgoal hygiene violated: {bad_false_obs} rows have has_hs=False with non-zero hs_obs")
    bad_false_h = int(((~has_hs) & (hs_h != 0)).sum().item())
    if bad_false_h > 0:
        _fail(f"Subgoal hygiene violated: {bad_false_h} rows have has_hs=False with hs_horizon != 0")

    share = float(has_hs.float().mean().item())
    if share < 0.95:
        _fail(f"Subgoal hygiene violated: has_hs share={share:.4f} < 0.95")
    return {"has_hs_share": share}


def verify_probability_calibration(p2: dict[str, torch.Tensor]) -> dict[str, float]:
    alts = p2["alt_actions"]
    probs = p2["alt_probs"].float()
    best = p2["best_action"]
    dom = p2["domain_id"]

    if not torch.isfinite(probs).all():
        _fail("Non-finite values in alt_probs")
    if bool((probs < 0.0).any().item()):
        _fail("Negative values in alt_probs")

    invalid_slots = alts < 0
    if bool((probs[invalid_slots] != 0.0).any().item()):
        _fail("Non-zero probabilities on padded (-1) alt_actions slots")
    if bool((alts[:, 0] != best).any().item()):
        _fail("alt_actions[:, 0] != best_action on some rows")

    prob_sums = probs.sum(dim=-1)
    max_sum_err = float((prob_sums - 1.0).abs().max().item())
    if max_sum_err > 1e-3:
        _fail(f"alt_probs sum error={max_sum_err:.6f} > 1e-3")

    # Deduplication check on sampled/all valid alt_actions
    alts_np = alts.numpy()
    for i in range(alts_np.shape[0]):
        row = [int(x) for x in alts_np[i] if x >= 0]
        if len(row) != len(set(row)):
            _fail(f"Duplicate action in alt_actions at row {i}: {row}")

    r2_mask = dom == V6_DOMAIN_TO_ID["rubik_2x2"]
    r2_entropy = 0.0
    if r2_mask.any():
        r2_p = probs[r2_mask]
        safe_p = torch.clamp(r2_p, min=1e-12)
        ent = -torch.where(r2_p > 0.0, r2_p * torch.log(safe_p), torch.zeros_like(r2_p)).sum(dim=-1)
        r2_entropy = float(ent.mean().item())
        if r2_entropy > 0.75:
            _fail(f"rubik_2x2 mean Shannon entropy={r2_entropy:.4f} > 0.75 nats")

    return {"max_prob_sum_err": max_sum_err, "rubik_2x2_mean_entropy": r2_entropy}


def verify_zero_eval_leakage(
    p2: dict[str, torch.Tensor],
    heldout_hashes: set[int],
) -> dict[str, int]:
    obs_np = p2["obs"].numpy()
    stored_hashes = p2["state_hash"].numpy()
    computed = compute_canonical_state_hashes_np(obs_np)
    if not np.array_equal(stored_hashes, computed):
        _fail("Stored p2 state_hash does not match compute_canonical_state_hash(obs)")

    dom_np = p2["domain_id"].numpy()
    dist_np = p2["dist_to_goal"].numpy()
    is_trivial_r2 = (dom_np == V6_DOMAIN_TO_ID["rubik_2x2"]) & (dist_np >= 0) & (dist_np <= 2)
    non_trivial_hashes = set(int(h) for h in stored_hashes[~is_trivial_r2].tolist())
    overlap = non_trivial_hashes & heldout_hashes
    if overlap:
        _fail(f"Train/eval leakage detected: {len(overlap)} overlapping state_hash values with heldout_280")
    return {"heldout_overlap": 0, "unique_p2_hashes": len(set(int(h) for h in stored_hashes.tolist()))}


def verify_signed_values_and_terminal_rewards(
    p2: dict[str, torch.Tensor],
    run_terminal_reward_check: bool = True,
) -> dict[str, Any]:
    val = p2["value_target"]
    dom = p2["domain_id"]

    if not torch.isfinite(val).all():
        _fail("Non-finite value_target entries")
    vmin = float(val.min().item())
    vmax = float(val.max().item())
    if vmin < -1.0 - 1e-6 or vmax > 1.0 + 1e-6:
        _fail(f"value_target out of [-1.0, +1.0]: [{vmin}, {vmax}]")

    stats_2p: dict[str, dict[str, int]] = {}
    for d_name in ("chess", "chess960", "draughts100"):
        d_id = V6_DOMAIN_TO_ID[d_name]
        m = dom == d_id
        if not m.any():
            continue
        vd = val[m]
        n_neg = int((vd < -0.05).sum().item())
        n_zero = int((vd.abs() <= 0.05).sum().item())
        n_pos = int((vd > 0.05).sum().item())
        stats_2p[d_name] = {"neg": n_neg, "zero": n_zero, "pos": n_pos}
        if n_neg == 0 or n_zero == 0 or n_pos == 0:
            _fail(
                f"Signed value coverage failed for '{d_name}': neg={n_neg}, zero={n_zero}, pos={n_pos} (all three must be > 0)"
            )

    if run_terminal_reward_check:
        # 1. Verify Fool's Mate terminal perspective in ChessEnv (self-mate -> -1.0 for side-to-move)
        env = ChessEnv()
        for uci in ("f2f3", "e7e5", "g2g4", "d8h4"):
            act = _chess_canonical_action(env.board, chess.Move.from_uci(uci))
            env.step(act)
        if env.outcome != "side_to_move_lost":
            _fail("Fool's Mate check failed to reach side_to_move_lost")
        if env.heuristic_eval() != -1000.0:
            _fail("Checkmated side heuristic_eval must be -1000.0 (losing -1.0)")

        # 2. Verify train_solver_v3 signed terminal Q helper on win / draw / self-mate / illegal move
        from train_solver_v3 import compute_pgx_terminal_q

        # Pgx reward from next_state.rewards[next_player]:
        # -1.0 when root checkmated opponent -> root Q = +1.0
        #  0.0 on draw -> root Q = 0.0
        # +1.0 when root played illegal move or blundered into immediate self-mate -> root Q = -1.0
        done_t = torch.tensor([True, True, True, False], dtype=torch.bool)
        rew_t = torch.tensor([-1.0, 0.0, 1.0, 0.0], dtype=torch.float32)
        c_val = torch.tensor([0.3, 0.3, 0.3, 0.4], dtype=torch.float32)
        q_out = compute_pgx_terminal_q(done_t, rew_t, c_val)
        expected = torch.tensor([1.0, 0.0, -1.0, -0.4], dtype=torch.float32)
        if not torch.allclose(q_out, expected, atol=1e-5):
            _fail(f"compute_pgx_terminal_q failed: got {q_out.tolist()}, expected {expected.tolist()}")

    return {"val_min": vmin, "val_max": vmax, "two_player_value_counts": stats_2p}


def verify_corpus_v6(
    corpus_or_path: dict[str, Any] | str | Path,
    heldout_cache_path: str | Path | None = None,
    heldout_hashes: set[int] | None = None,
    sample_size: int = 10_000,
    run_terminal_reward_check: bool = True,
) -> dict[str, Any]:
    if isinstance(corpus_or_path, (str, Path)):
        p = Path(corpus_or_path)
        if not p.exists():
            _fail(f"Corpus file does not exist: {p}")
        corpus = torch.load(str(p), map_location="cpu", weights_only=True)
        if heldout_cache_path is None:
            cand = p.parent / "heldout_280.pkl"
            if cand.exists():
                heldout_cache_path = cand
    else:
        corpus = corpus_or_path

    _check_schema_and_dtypes(corpus)
    p1 = corpus["p1_transitions"]
    p2 = corpus["p2_policy_value"]

    h_set = heldout_hashes if heldout_hashes is not None else extract_heldout_hashes(heldout_cache_path)
    t_rep = verify_transition_and_invertibility(p1, p2, sample_size=sample_size)
    hs_rep = verify_subgoal_hygiene(p2)
    prob_rep = verify_probability_calibration(p2)
    leak_rep = verify_zero_eval_leakage(p2, h_set)
    val_rep = verify_signed_values_and_terminal_rewards(p2, run_terminal_reward_check=run_terminal_reward_check)

    return {
        "n_p1": int(p1["obs_seq"].shape[0]),
        "n_p2": int(p2["obs"].shape[0]),
        **t_rep,
        **hs_rep,
        **prob_rep,
        **leak_rep,
        **val_rep,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify TS-23 Corpus v6 Invariants")
    parser.add_argument("--path", required=True, help="Path to corpus_v6*.pt")
    parser.add_argument("--heldout-path", default="", help="Optional path to heldout_280.pkl")
    parser.add_argument("--sample-size", type=int, default=10_000)
    args = parser.parse_args(argv)

    try:
        rep = verify_corpus_v6(
            args.path,
            heldout_cache_path=args.heldout_path or None,
            sample_size=args.sample_size,
            run_terminal_reward_check=True,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1

    print("[verify_corpus_v6] PASSED ALL 6 INVARIANTS:", rep, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

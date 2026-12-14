from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from corpus_v6_state_model import (
    V6_ALT_WIDTH,
    V6_DOMAIN_TO_ID,
    V6_MAX_P1_STEPS,
    extract_heldout_hashes,
)
from corpus_v7 import V7_QUIET_THRESHOLD_CP, V7_SCHEMA_VERSION
from envs_unified import OBS_LENGTH, chess_piece_count, rubik_inverse_action
from verify_corpus_v6 import (
    _fail,
    verify_probability_calibration,
    verify_signed_values_and_terminal_rewards,
    verify_subgoal_hygiene,
    verify_transition_and_invertibility,
    verify_zero_eval_leakage,
)


def _check_v7_schema_and_dtypes(corpus: dict[str, Any]) -> None:
    if not isinstance(corpus, dict):
        _fail("Corpus v7 payload must be a dict")
    for top_k in ("p1_transitions", "p2_policy_value"):
        if top_k not in corpus:
            _fail(f"Missing top-level key '{top_k}'")

    meta = corpus.get("meta", {})
    if int(meta.get("schema_version", 0)) != V7_SCHEMA_VERSION:
        _fail(f"Expected schema_version {V7_SCHEMA_VERSION}, got {meta.get('schema_version')}")

    p1 = corpus["p1_transitions"]
    p2 = corpus["p2_policy_value"]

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
            _fail(f"p1_transitions['{k}'] expected ndim={ndim}, dtype={dt}")

    n_p1 = p1["domain_id"].shape[0]
    if n_p1 <= 0:
        _fail("p1_transitions is empty")
    if tuple(p1["obs_seq"].shape) != (n_p1, V6_MAX_P1_STEPS + 1, OBS_LENGTH):
        _fail(f"Unexpected p1 obs_seq shape: {tuple(p1['obs_seq'].shape)}")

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
        "cp_eval": (1, torch.float32),
        "qsearch_cp": (1, torch.float32),
        "wdl_z": (1, torch.float32),
        "piece_count": (1, torch.uint8),
        "is_quiet": (1, torch.bool),
        "is_endgame_mlh": (1, torch.bool),
        "subgoal_kind": (1, torch.uint8),
    }
    for k, (ndim, dt) in expected_p2.items():
        if k not in p2:
            _fail(f"Missing p2_policy_value['{k}']")
        t = p2[k]
        if not isinstance(t, torch.Tensor) or t.ndim != ndim or t.dtype != dt:
            _fail(f"p2_policy_value['{k}'] expected ndim={ndim}, dtype={dt}")

    n_p2 = p2["domain_id"].shape[0]
    if n_p2 <= 0:
        _fail("p2_policy_value is empty")
    if tuple(p2["alt_actions"].shape) != (n_p2, V6_ALT_WIDTH):
        _fail(f"Unexpected p2 alt_actions shape: {tuple(p2['alt_actions'].shape)}")


def verify_v7_nnue_and_subgoal_invariants(
    p1: dict[str, torch.Tensor],
    p2: dict[str, torch.Tensor],
) -> dict[str, Any]:
    dom = p2["domain_id"]
    cp_eval = p2["cp_eval"]
    q_cp = p2["qsearch_cp"]
    wdl_z = p2["wdl_z"]
    pc = p2["piece_count"]
    is_quiet = p2["is_quiet"].bool()
    is_mlh = p2["is_endgame_mlh"].bool()
    dist = p2["dist_to_goal"]
    has_hs = p2["has_hs"].bool()
    hs_h = p2["hs_horizon"]
    obs_np = p2["obs"].numpy()

    for name, ten in (("cp_eval", cp_eval), ("qsearch_cp", q_cp), ("wdl_z", wdl_z)):
        if not torch.isfinite(ten).all():
            _fail(f"Non-finite values in p2_policy_value['{name}']")
    if bool(((wdl_z < 0.0) | (wdl_z > 1.0)).any().item()):
        _fail("wdl_z out of [0.0, 1.0]")

    chess_stats: dict[str, Any] = {}
    for d_name in ("chess", "chess960"):
        m = dom == V6_DOMAIN_TO_ID[d_name]
        if not m.any():
            continue
        n_c = int(m.sum().item())
        mlh_m = m & is_mlh
        quiet_m = m & is_quiet & (~is_mlh)
        mlh_frac = float(mlh_m.sum().item()) / float(n_c)
        quiet_frac = float(quiet_m.sum().item()) / float(n_c)
        if not (0.05 <= mlh_frac <= 0.22):
            _fail(f"{d_name} endgame MLH fraction {mlh_frac:.3f} outside [0.05, 0.22]")
        if not (0.78 <= quiet_frac <= 0.95):
            _fail(f"{d_name} quiet fraction {quiet_frac:.3f} outside [0.78, 0.95]")

        if quiet_m.any():
            q_diffs = (cp_eval[quiet_m] - q_cp[quiet_m]).abs()
            max_q_diff = float(q_diffs.max().item())
            if max_q_diff > V7_QUIET_THRESHOLD_CP + 1e-2:
                _fail(f"{d_name} quiet filter violated: max |Eval - QSearch| = {max_q_diff:.2f} > {V7_QUIET_THRESHOLD_CP}")
            if bool((cp_eval[quiet_m].abs() >= 5000.0).any().item()):
                _fail(f"{d_name} quiet pool contains composed/deep mate scores >= 5000 cp")
        if mlh_m.any():
            if bool((dist[mlh_m] < 1).any().item()):
                _fail(f"{d_name} endgame MLH rows must have dist_to_goal >= 1")

        pc_c = pc[m]
        if bool(((pc_c < 2) | (pc_c > 32)).any().item()):
            _fail(f"{d_name} piece_count out of [2, 32]")

        idxs = torch.nonzero(m, as_tuple=False).squeeze(-1).numpy()
        for idx in idxs[: min(200, idxs.size)]:
            expected_pc = chess_piece_count(obs_np[int(idx)])
            if int(pc[int(idx)].item()) != expected_pc:
                _fail(f"{d_name} piece_count mismatch at row {idx}: stored={int(pc[int(idx)].item())} != {expected_pc}")

        cp_c = cp_eval[m]
        n_win = int((cp_c >= 75.0).sum().item())
        n_draw = int(((cp_c > -75.0) & (cp_c < 75.0)).sum().item())
        n_loss = int((cp_c <= -75.0).sum().item())
        w_f, d_f, l_f = n_win / float(n_c), n_draw / float(n_c), n_loss / float(n_c)
        if min(w_f, l_f) < 0.18 or d_f < 0.08:
            _fail(f"{d_name} W/D/L POV imbalance: W={w_f:.3f}, D={d_f:.3f}, L={l_f:.3f}")
        chess_stats[d_name] = {
            "quiet_frac": round(quiet_frac, 4),
            "mlh_frac": round(mlh_frac, 4),
            "win_frac": round(w_f, 4),
            "draw_frac": round(d_f, 4),
            "loss_frac": round(l_f, 4),
        }

    rubik_m = (dom <= 3) & has_hs
    if rubik_m.any():
        max_hs = int(hs_h[rubik_m].max().item())
        if max_hs > 8:
            _fail(f"Rubik subgoal distance-to-subgoal {max_hs} > 8")

    # Anti-cycle check on Rubik P1 action sequences (adjacent inverse pair check)
    p1_dom = p1["domain_id"].numpy()
    p1_act = p1["action_seq"].numpy()
    p1_mask = p1["step_mask"].numpy()
    for i in np.flatnonzero(p1_dom <= 3)[:5000]:
        prev_a = -1
        for j in range(V6_MAX_P1_STEPS):
            if not bool(p1_mask[i, j]):
                break
            a = int(p1_act[i, j])
            if prev_a >= 0 and rubik_inverse_action(prev_a) == a:
                _fail(f"Rubik P1 row {i} contains immediate inverse pair ({prev_a}, {a})")
            prev_a = a

    return {"chess_nnue_stats": chess_stats}


def verify_corpus_v7(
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

    _check_v7_schema_and_dtypes(corpus)
    p1 = corpus["p1_transitions"]
    p2 = corpus["p2_policy_value"]

    h_set = heldout_hashes if heldout_hashes is not None else extract_heldout_hashes(heldout_cache_path)
    t_rep = verify_transition_and_invertibility(p1, p2, sample_size=sample_size)
    hs_rep = verify_subgoal_hygiene(p2)
    prob_rep = verify_probability_calibration(p2)
    leak_rep = verify_zero_eval_leakage(p2, h_set)
    val_rep = verify_signed_values_and_terminal_rewards(p2, run_terminal_reward_check=run_terminal_reward_check)
    v7_rep = verify_v7_nnue_and_subgoal_invariants(p1, p2)

    return {
        "n_p1": int(p1["obs_seq"].shape[0]),
        "n_p2": int(p2["obs"].shape[0]),
        **t_rep,
        **hs_rep,
        **prob_rep,
        **leak_rep,
        **val_rep,
        **v7_rep,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify TS-24 Corpus v7 Invariants")
    parser.add_argument("--path", required=True, help="Path to corpus_v7*.pt")
    parser.add_argument("--heldout-path", default="", help="Optional path to heldout_280.pkl")
    parser.add_argument("--sample-size", type=int, default=10_000)
    args = parser.parse_args(argv)

    try:
        rep = verify_corpus_v7(
            args.path,
            heldout_cache_path=args.heldout_path or None,
            sample_size=args.sample_size,
            run_terminal_reward_check=True,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1

    print("[verify_corpus_v7] PASSED ALL INVARIANTS:", rep, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

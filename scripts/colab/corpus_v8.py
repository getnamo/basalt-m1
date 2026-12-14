from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import random
import shutil
import sys
import time
from typing import Any

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.20")

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import chess
import numpy as np
import torch

from corpus_v3 import BUCKET_TO_ID, build_fixed_eval_suite
from corpus_v5_mastery import ensure_stockfish
from corpus_v6_state_model import (
    TARGET_EXACT_ORACLE,
    TARGET_MULTI_PV,
    V6_ALT_WIDTH,
    V6_DOMAINS,
    V6_DOMAIN_TO_ID,
    V6_MAX_P1_STEPS,
    V6_TO_TRAINER_BUCKET,
    _alloc_v6_p1,
    _dedup_rubik_solution_cycles,
    _domain_goal_table,
    _is_markov_exact_step,
    _save_shard_atomic,
    _scramble_cycle_deduped,
    _split_counts,
    compute_canonical_state_hash,
    compute_canonical_state_hashes_np,
    decode_obs_to_env,
    pack_v6_policy_targets,
)
from corpus_v7 import (
    SUBGOAL_2X2_FRONTIER,
    SUBGOAL_CHESS_ENDGAME_MLH,
    SUBGOAL_CHESS_QUIET,
    SUBGOAL_DRAUGHTS_TACTICAL,
    SUBGOAL_RUBIK_KOCIEMBA,
    SUBGOAL_RUBIK_REDUCTION,
    SUBGOAL_STEP_HORIZON,
    V7_NNUE_CP_SCALE,
    V7_NNUE_LAMBDA,
    V7_QUIET_THRESHOLD_CP,
    _alloc_v7_p2,
    _fallback_analyze_v7,
    _rank_draughts_top_k_v7,
    _sample_natural_chess_endgame_v7,
    _sf_pov_cp_and_wdl,
    compute_nnue_value_target,
)
from envs_unified import (
    OBS_LENGTH,
    VAR_CHESS_960,
    VAR_CHESS_STD,
    ChessEnv,
    Draughts100Env,
    RubikEnv,
    _build_rubik_tables,
    _draughts_coords,
    chess_material_balance_cp,
    chess_piece_count,
    draughts100_tactical_eval,
    generate_chess_puzzle,
    generate_draughts100_puzzle,
    native_chess_qsearch,
    rubik_inverse_action,
    solve_draughts100_qsearch,
)
from rubik2x2_bfs_oracle import (
    NINE_CANONICAL_MOVES,
    NUM_CUBE_ROTATIONS,
    _depth_index_buckets,
    build_or_load_2x2_bfs_table,
    phi_g_action,
    query_2x2_state,
    query_canonical_coord_with_rotation,
    sample_2x2_stratified_coords,
)
from rubik_complete_solver import (
    _normalize_unified_moves,
    commuting_first_moves,
    solve_rubik_3x3_complete,
    solve_rubik_complete,
)
from verify_corpus_v6 import (
    verify_probability_calibration,
    verify_signed_values_and_terminal_rewards,
    verify_subgoal_hygiene,
    verify_transition_and_invertibility,
)

V8_SCHEMA_VERSION = 8
V8_SEED = 20270808
V8_QUIET_THRESHOLD_CP = V7_QUIET_THRESHOLD_CP
V8_VALUE_KNOWN_WIN_CP = 5000.0
V8_TACTICAL_TAU = 0.80
V8_QUIET_TAU = 0.55
V8_DRAUGHTS_TAU = 0.90

SUBGOAL_CHESS_TACTICAL_ROOT = 7
SUBGOAL_CHESS_OPPONENT_CHILD = 8
SUBGOAL_DRAUGHTS_OPPONENT_CHILD = 9

V8_FULL_QUOTAS: dict[str, tuple[int, int]] = {
    "rubik_2x2": (45_000, 80_000),
    "rubik_3x3": (65_000, 105_000),
    "rubik_4x4": (55_000, 85_000),
    "rubik_5x5": (55_000, 85_000),
    "chess": (30_000, 55_000),
    "chess960": (30_000, 55_000),
    "draughts100": (20_000, 35_000),
}

V8_MEDIUM_QUOTAS: dict[str, tuple[int, int]] = {
    "rubik_2x2": (9_000, 16_000),
    "rubik_3x3": (13_000, 21_000),
    "rubik_4x4": (11_000, 17_000),
    "rubik_5x5": (11_000, 17_000),
    "chess": (6_000, 11_000),
    "chess960": (6_000, 11_000),
    "draughts100": (4_000, 7_000),
}

V8_SMOKE_QUOTAS: dict[str, tuple[int, int]] = {
    "rubik_2x2": (100, 200),
    "rubik_3x3": (100, 200),
    "rubik_4x4": (100, 200),
    "rubik_5x5": (100, 200),
    "chess": (100, 200),
    "chess960": (100, 200),
    "draughts100": (100, 200),
}

V8_PROFILES: dict[str, dict[str, tuple[int, int]]] = {
    "smoke": V8_SMOKE_QUOTAS,
    "medium": V8_MEDIUM_QUOTAS,
    "full": V8_FULL_QUOTAS,
}

V8_P1_KEYS: tuple[str, ...] = (
    "domain_id",
    "obs_seq",
    "action_seq",
    "inv_act_seq",
    "step_mask",
    "is_terminal",
    "dist_delta",
)

V8_P2_KEYS: tuple[str, ...] = (
    "domain_id",
    "obs",
    "next_obs",
    "hs_obs",
    "has_hs",
    "hs_horizon",
    "best_action",
    "alt_actions",
    "alt_probs",
    "target_type",
    "value_target",
    "dist_to_goal",
    "state_hash",
    "cp_eval",
    "qsearch_cp",
    "wdl_z",
    "piece_count",
    "is_quiet",
    "is_endgame_mlh",
    "subgoal_kind",
    "is_opponent_child",
    "is_tactical",
)

STOCKFISH_FALLBACK_PATHS: tuple[str, ...] = (
    "/usr/games/stockfish",
    "/usr/local/bin/stockfish",
    "/opt/homebrew/bin/stockfish",
    "/usr/bin/stockfish",
)


def resolve_stockfish_path(
    explicit_path: str | None = None,
    auto_install: bool = True,
) -> str | None:
    if explicit_path:
        p = Path(explicit_path)
        if not p.is_file():
            raise FileNotFoundError(f"Explicit --stockfish binary not found: {explicit_path}")
        return str(p)
    which_sf = shutil.which("stockfish")
    if which_sf and Path(which_sf).is_file():
        return str(which_sf)
    for cand in STOCKFISH_FALLBACK_PATHS:
        if Path(cand).is_file():
            return cand
    if auto_install:
        return ensure_stockfish(auto_install=True)
    return None


def _alloc_v8_p2(n_p2: int, domain_id: int, target_type: int) -> dict[str, np.ndarray]:
    base = _alloc_v7_p2(n_p2, domain_id, target_type)
    base["p2_is_opponent_child"] = np.zeros((n_p2,), dtype=bool)
    base["p2_is_tactical"] = np.zeros((n_p2,), dtype=bool)
    if domain_id >= 4:
        base["p2_is_quiet"] = np.zeros((n_p2,), dtype=bool)
    return base


def _domain_goal_tables() -> tuple[torch.Tensor, torch.Tensor]:
    goal_true = _domain_goal_table()
    rows_false = [
        RubikEnv(2).encode_goal(False),
        RubikEnv(3).encode_goal(False),
        RubikEnv(4).encode_goal(False),
        RubikEnv(5).encode_goal(False),
        ChessEnv(chess960=False).encode_goal(False),
        ChessEnv(chess960=True).encode_goal(False),
        Draughts100Env().encode_goal(False),
    ]
    goal_false = torch.tensor(rows_false, dtype=torch.uint8)
    return goal_true, goal_false


def extract_v8_forbidden_hashes(
    heldout_cache_path: str | Path | None = None,
    include_dev_hashes: bool = True,
    dev_episodes_per_bucket: int = 12,
    dev_cache_path: str | Path | None = None,
) -> tuple[set[int], set[int]]:
    heldout_suite: list[Any]
    h_path = Path(heldout_cache_path) if heldout_cache_path is not None else None
    if h_path is not None and h_path.is_file():
        with h_path.open("rb") as f:
            heldout_suite = pickle.load(f)
    else:
        heldout_suite = build_fixed_eval_suite(episodes_per_bucket=40, seed=20261203)
        if h_path is not None:
            h_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_h = h_path.with_name(f"{h_path.stem}.{os.getpid()}.pkl.tmp")
            with tmp_h.open("wb") as f:
                pickle.dump(heldout_suite, f)
            os.replace(tmp_h, h_path)

    heldout_hashes: set[int] = {
        compute_canonical_state_hash(ep.env.encode_obs()) for ep in heldout_suite
    }

    dev_hashes: set[int] = set()
    if include_dev_hashes:
        d_path = Path(dev_cache_path) if dev_cache_path is not None else None
        if d_path is not None and d_path.is_file():
            with d_path.open("rb") as f:
                dev_suite = pickle.load(f)
        else:
            dev_suite = build_fixed_eval_suite(episodes_per_bucket=dev_episodes_per_bucket, seed=900100)
            if d_path is not None:
                d_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_d = d_path.with_name(f"{d_path.stem}.{os.getpid()}.pkl.tmp")
                with tmp_d.open("wb") as f:
                    pickle.dump(dev_suite, f)
                os.replace(tmp_d, d_path)
        dev_hashes = {compute_canonical_state_hash(ep.env.encode_obs()) for ep in dev_suite}

    return heldout_hashes, dev_hashes


def compute_v8_p2_stages(
    d2: torch.Tensor,
    p2_dist_raw: torch.Tensor,
    p2_is_quiet: torch.Tensor,
    p2_is_endgame_mlh: torch.Tensor,
    p2_is_tactical: torch.Tensor,
    p2_is_opponent_child: torch.Tensor,
) -> torch.Tensor:
    n_p2 = int(d2.shape[0])
    d2_l = d2.long()
    dist_l = p2_dist_raw.long()
    has_dist = dist_l >= 0
    is_q = p2_is_quiet.bool()
    is_eg = p2_is_endgame_mlh.bool()
    is_tac = p2_is_tactical.bool()
    is_opp = p2_is_opponent_child.bool()

    stg = torch.full((n_p2,), 3, dtype=torch.uint8)

    # Rubik 2x2 (God's number = 11): 5 natural depth stages (1..3, 4..6, 7..8, 9, 10..11)
    r2 = d2_l == 0
    if r2.any():
        stg[r2 & (dist_l <= 3)] = 0
        stg[r2 & (dist_l >= 4) & (dist_l <= 6)] = 1
        stg[r2 & (dist_l >= 7) & (dist_l <= 8)] = 2
        stg[r2 & (dist_l == 9)] = 3
        stg[r2 & ((dist_l >= 10) | (~has_dist))] = 4

    # Rubik 3x3, 4x4, 5x5: standard bins + deep complete-reduction states (dist == -1) -> stage 4
    rn = (d2_l >= 1) & (d2_l <= 3)
    if rn.any():
        stg[rn & has_dist & (dist_l <= 3)] = 0
        stg[rn & has_dist & (dist_l >= 4) & (dist_l <= 6)] = 1
        stg[rn & has_dist & (dist_l >= 7) & (dist_l <= 10)] = 2
        stg[rn & has_dist & (dist_l >= 11) & (dist_l <= 16)] = 3
        stg[rn & ((has_dist & (dist_l > 16)) | (~has_dist))] = 4

    # Two-player domains (chess, chess960, draughts100):
    # - Finite distance rows (forced mates / finite endgame MLH) -> distance bins 0..4
    # - Non-has_dist rows -> exact uniform round-robin across stages 0..4 per (domain, subtype)
    two_p = d2_l >= 4
    if two_p.any():
        tp_hd = two_p & has_dist
        stg[tp_hd & (dist_l <= 3)] = 0
        stg[tp_hd & (dist_l >= 4) & (dist_l <= 6)] = 1
        stg[tp_hd & (dist_l >= 7) & (dist_l <= 10)] = 2
        stg[tp_hd & (dist_l >= 11) & (dist_l <= 16)] = 3
        stg[tp_hd & (dist_l > 16)] = 4

        for dom_id in (4, 5, 6):
            dm = (d2_l == dom_id) & (~has_dist)
            if not dm.any():
                continue
            sub_masks = (
                dm & is_tac & (~is_opp),
                dm & is_opp,
                dm & is_q & (~is_eg) & (~is_tac) & (~is_opp),
                dm & is_eg & (~is_tac) & (~is_opp),
                dm & (~is_q) & (~is_eg) & (~is_tac) & (~is_opp),
            )
            for sm in sub_masks:
                cnt = int(sm.sum().item())
                if cnt > 0:
                    stg[sm] = (torch.arange(cnt, dtype=torch.long) % 5).to(torch.uint8)

    return stg


def _shard_is_valid(shard_path: Path, exp_p1: int, exp_p2: int) -> bool:
    if not shard_path.is_file():
        return False
    try:
        sd = torch.load(str(shard_path), map_location="cpu", weights_only=True)
        if not isinstance(sd, dict):
            return False
        for k in V8_P1_KEYS:
            if f"p1_{k}" not in sd or int(sd[f"p1_{k}"].shape[0]) != exp_p1:
                return False
        for k in V8_P2_KEYS:
            if f"p2_{k}" not in sd or int(sd[f"p2_{k}"].shape[0]) != exp_p2:
                return False
        return True
    except Exception:
        return False


def _v8_rubik2_worker(args: tuple[int, int, int, str, str, set[int]]) -> str:
    n_p1, n_p2, seed, shard_str, cache_dir_str, forbidden_hashes = args
    shard_path = Path(shard_str)
    if _shard_is_valid(shard_path, n_p1, n_p2):
        return shard_str

    rng = random.Random(seed)
    cdir = Path(cache_dir_str)
    dist_table = build_or_load_2x2_bfs_table(cdir)
    buckets = _depth_index_buckets(str((cdir / "rubik2x2_bfs_dist.npy").resolve()))

    p1 = _alloc_v6_p1(n_p1, V6_DOMAIN_TO_ID["rubik_2x2"])
    p2 = _alloc_v8_p2(n_p2, V6_DOMAIN_TO_ID["rubik_2x2"], TARGET_EXACT_ORACLE)

    # P1: 72% optimal BFS + 28% non-backtracking random (no same-face adjacent repeats)
    p1_pairs = sample_2x2_stratified_coords(
        n_p1 + max(32, n_p1 // 4),
        rng,
        cache_dir=cache_dir_str,
        hard_fraction=0.64,
        frontier_focus=True,
    )
    pair_idx = 0
    for p1_i in range(n_p1):
        if pair_idx < len(p1_pairs):
            coord, g = p1_pairs[pair_idx]
            pair_idx += 1
        else:
            coord, g = sample_2x2_stratified_coords(
                1, rng, cache_dir=cache_dir_str, hard_fraction=0.64, frontier_focus=True
            )[0]
        info = query_canonical_coord_with_rotation(
            coord, g, dist_table, include_other_corners=True, value_denom=16.0
        )
        env = RubikEnv(2, info["stickers"])
        d_prev = int(info["d_star"])
        p1["p1_obs_seq"][p1_i, 0] = np.asarray(env.encode_obs(), dtype=np.uint8)

        if rng.random() < 0.72:
            seq = info["path"][:V6_MAX_P1_STEPS]
            for j, act in enumerate(seq):
                env.step(act)
                p1["p1_obs_seq"][p1_i, j + 1] = np.asarray(env.encode_obs(), dtype=np.uint8)
                p1["p1_action_seq"][p1_i, j] = act
                p1["p1_inv_act_seq"][p1_i, j] = rubik_inverse_action(act)
                p1["p1_step_mask"][p1_i, j] = True
                p1["p1_is_terminal"][p1_i, j] = bool(env.is_solved)
                d_now = d_prev - 1
                p1["p1_dist_delta"][p1_i, j] = int(d_now - d_prev)
                d_prev = d_now
                if env.is_solved:
                    break
        else:
            last_f = -1
            rot_nine = [phi_g_action(g, a) for a in NINE_CANONICAL_MOVES]
            for j in range(V6_MAX_P1_STEPS):
                if env.is_solved:
                    break
                cands = [a for a in rot_nine if (a // 3) != last_f]
                act = rng.choice(cands)
                last_f = act // 3
                env.step(act)
                d_now = int(query_2x2_state(env.stickers, cache_dir=cache_dir_str)["d_star"])
                p1["p1_obs_seq"][p1_i, j + 1] = np.asarray(env.encode_obs(), dtype=np.uint8)
                p1["p1_action_seq"][p1_i, j] = act
                p1["p1_inv_act_seq"][p1_i, j] = rubik_inverse_action(act)
                p1["p1_step_mask"][p1_i, j] = True
                p1["p1_is_terminal"][p1_i, j] = bool(env.is_solved)
                p1["p1_dist_delta"][p1_i, j] = int(max(-127, min(127, d_now - d_prev)))
                d_prev = d_now

    # P2: exact 5-stage stratification across 2x2 depths 1..11 (64% on hard frontier d in 7..11)
    stage_fracs = (0.16, 0.20, 0.24, 0.20, 0.20)
    stage_depth_choices: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] = (
        ((1, 2, 3), (3, 6, 7)),
        ((4, 5, 6), (6, 7, 7)),
        ((7, 8), (12, 12)),
        ((9,), (1,)),
        ((10, 11), (12, 8)),
    )
    stage_quotas = [int(round(f * n_p2)) for f in stage_fracs]
    stage_quotas[2] += n_p2 - sum(stage_quotas)

    p2_i = 0
    for stg_idx, stg_q in enumerate(stage_quotas):
        depths, weights = stage_depth_choices[stg_idx]
        emitted_stg = 0
        while emitted_stg < stg_q and p2_i < n_p2:
            d = rng.choices(depths, weights=weights, k=1)[0]
            pool = buckets[d]
            coord = int(pool[rng.randrange(pool.size)])
            g = rng.randrange(NUM_CUBE_ROTATIONS)
            info = query_canonical_coord_with_rotation(
                coord, g, dist_table, include_other_corners=True, value_denom=16.0
            )
            d_star = int(info["d_star"])
            if d_star <= 0:
                continue
            env = RubikEnv(2, info["stickers"])
            obs_arr = np.asarray(env.encode_obs(), dtype=np.uint8)
            h_val = compute_canonical_state_hash(obs_arr)
            if h_val in forbidden_hashes:
                continue

            path = info["path"]
            best_act = int(path[0])
            nxt = env.clone()
            nxt.step(best_act)
            next_arr = np.asarray(nxt.encode_obs(), dtype=np.uint8)

            hs_steps = min(d_star, rng.choice((1, 2, 4, 8)))
            fut = env.clone()
            for a in path[:hs_steps]:
                fut.step(a)
            hs_arr = np.asarray(fut.encode_obs(), dtype=np.uint8)

            acts_pk, probs_pk = pack_v6_policy_targets(info["action_probs"], already_probs=True)
            p2["p2_obs"][p2_i] = obs_arr
            p2["p2_next_obs"][p2_i] = next_arr
            p2["p2_hs_obs"][p2_i] = hs_arr
            p2["p2_has_hs"][p2_i] = True
            p2["p2_hs_horizon"][p2_i] = hs_steps
            p2["p2_best_action"][p2_i] = best_act
            p2["p2_alt_actions"][p2_i] = acts_pk
            p2["p2_alt_probs"][p2_i] = probs_pk
            p2["p2_value_target"][p2_i] = float(info["value_target"])
            p2["p2_dist_to_goal"][p2_i] = d_star
            p2["p2_state_hash"][p2_i] = h_val
            p2["p2_subgoal_kind"][p2_i] = SUBGOAL_2X2_FRONTIER if d_star >= 7 else SUBGOAL_STEP_HORIZON
            p2_i += 1
            emitted_stg += 1

    _save_shard_atomic(shard_path, {**p1, **p2})
    return shard_str


def _rubik_n_stage_for_rem(rem: int, is_complete_reduction: bool) -> int:
    if is_complete_reduction and rem > 20:
        return 4
    if rem <= 3:
        return 0
    if rem <= 6:
        return 1
    if rem <= 10:
        return 2
    if rem <= 16:
        return 3
    return 4


def _v8_rubik_n_worker(args: tuple[int, int, int, int, str, set[int], int]) -> str:
    size, n_p1, n_p2, seed, shard_str, forbidden_hashes, complete_red_budget = args
    shard_path = Path(shard_str)
    if _shard_is_valid(shard_path, n_p1, n_p2):
        return shard_str

    rng = random.Random(seed)
    domain_id = V6_DOMAIN_TO_ID[f"rubik_{size}x{size}"]
    p1 = _alloc_v6_p1(n_p1, domain_id)
    p2 = _alloc_v8_p2(n_p2, domain_id, TARGET_EXACT_ORACLE)

    val_denom = {3: 21.0, 4: 26.0, 5: 30.0}[size]
    stage_fracs = (0.18, 0.20, 0.22, 0.20, 0.20)
    stage_quotas = [int(round(f * n_p2)) for f in stage_fracs]
    stage_quotas[2] += n_p2 - sum(stage_quotas)
    stage_counts = [0, 0, 0, 0, 0]

    depth_by_stage = {
        3: ((1, 3), (4, 6), (7, 10), (11, 16), (19, 26)),
        4: ((1, 3), (4, 6), (7, 10), (11, 16), (18, 26)),
        5: ((1, 3), (4, 6), (7, 10), (11, 16), (18, 28)),
    }[size]

    p1_i = 0
    p2_i = 0
    red_used = 0
    while p1_i < n_p1 or p2_i < n_p2:
        deficits = [max(0, stage_quotas[s] - stage_counts[s]) for s in range(5)]
        if sum(deficits) > 0:
            target_stg = rng.choices(range(5), weights=deficits, k=1)[0]
        else:
            target_stg = rng.randint(0, 4)

        is_complete_reduction = False
        if size == 3:
            d_lo, d_hi = depth_by_stage[target_stg]
            depth = rng.randint(d_lo, d_hi)
            env, inv_sol = _scramble_cycle_deduped(3, depth, rng)
            if target_stg >= 3 or depth >= 8:
                k_sol = solve_rubik_3x3_complete(env.stickers, target_length=21)
                sol = k_sol if (k_sol and (target_stg == 4 or len(k_sol) <= len(inv_sol))) else inv_sol
            else:
                sol = inv_sol
            sol = _dedup_rubik_solution_cycles(env, _normalize_unified_moves(sol, 3) or sol)
            sub_kind = SUBGOAL_RUBIK_KOCIEMBA
        elif (
            p2_i < n_p2
            and red_used < complete_red_budget
            and (
                (target_stg == 4 and rng.random() < (0.35 if size == 4 else 0.25))
                or (deficits[4] > 0 and p2_i + 40 >= n_p2)
            )
        ):
            red_used += 1
            depth = rng.randint(22, 44 if size == 4 else 52)
            env, _ = RubikEnv.scramble(size=size, depth=depth, rng=rng)
            raw_sol = solve_rubik_complete(size, env.stickers)
            sol = _dedup_rubik_solution_cycles(env, _normalize_unified_moves(raw_sol, size) or raw_sol)
            is_complete_reduction = True
            sub_kind = SUBGOAL_RUBIK_REDUCTION
        else:
            d_lo, d_hi = depth_by_stage[target_stg]
            depth = rng.randint(d_lo, d_hi)
            env, sol = _scramble_cycle_deduped(size, depth, rng)
            sol = _dedup_rubik_solution_cycles(env, _normalize_unified_moves(sol, size) or sol)
            sub_kind = SUBGOAL_STEP_HORIZON

        sol_len = len(sol)
        if sol_len < 1:
            continue

        cur = env.clone()
        states_obs: list[np.ndarray] = [np.asarray(cur.encode_obs(), dtype=np.uint8)]
        for a in sol:
            cur.step(a)
            states_obs.append(np.asarray(cur.encode_obs(), dtype=np.uint8))

        if p1_i < n_p1:
            n_win = 1 if sol_len <= V6_MAX_P1_STEPS else min(4 if is_complete_reduction else 3, 1 + sol_len // 6)
            for w_idx in range(n_win):
                if p1_i >= n_p1:
                    break
                if sol_len <= V6_MAX_P1_STEPS:
                    start = 0
                elif w_idx == 0:
                    start = max(0, sol_len - rng.randint(1, V6_MAX_P1_STEPS))
                else:
                    start = rng.randint(0, sol_len - 1)
                step_cnt = min(V6_MAX_P1_STEPS, sol_len - start)
                p1["p1_obs_seq"][p1_i, 0] = states_obs[start]
                for j in range(step_cnt):
                    act = int(sol[start + j])
                    p1["p1_obs_seq"][p1_i, j + 1] = states_obs[start + j + 1]
                    p1["p1_action_seq"][p1_i, j] = act
                    p1["p1_inv_act_seq"][p1_i, j] = rubik_inverse_action(act)
                    p1["p1_step_mask"][p1_i, j] = True
                    p1["p1_is_terminal"][p1_i, j] = (start + j + 1) == sol_len
                    p1["p1_dist_delta"][p1_i, j] = -1
                p1_i += 1

        if p2_i < n_p2:
            # Prefer step indices whose stage still has deficit, prioritizing deep head steps on long solutions
            eligible_t: list[int] = []
            for t in range(sol_len):
                rem = sol_len - t
                stg_t = _rubik_n_stage_for_rem(rem, is_complete_reduction)
                if stage_counts[stg_t] < stage_quotas[stg_t]:
                    eligible_t.append(t)
            if len(eligible_t) > 16:
                head_cap = 20 if is_complete_reduction else 10
                rng.shuffle(eligible_t)
                eligible_t = sorted(eligible_t[:head_cap])

            for t in eligible_t:
                if p2_i >= n_p2:
                    break
                rem = sol_len - t
                stg_t = _rubik_n_stage_for_rem(rem, is_complete_reduction)
                if stage_counts[stg_t] >= stage_quotas[stg_t]:
                    continue
                obs_arr = states_obs[t]
                h_val = compute_canonical_state_hash(obs_arr)
                if h_val in forbidden_hashes:
                    continue
                suffix = sol[t:]
                best_act = int(suffix[0])
                alts = commuting_first_moves(suffix, size=size)
                if not alts or alts[0] != best_act:
                    alts = [best_act] + [a for a in alts if a != best_act]
                p_uni = 1.0 / float(min(V6_ALT_WIDTH, len(alts)))
                acts_pk, probs_pk = pack_v6_policy_targets([(a, p_uni) for a in alts], already_probs=True)

                hs_steps = min(rem, rng.choice((1, 2, 4, 8)))
                exact_dist = -1 if (is_complete_reduction and rem > 20) else rem
                eff_rem = min(32.0, float(rem))

                p2["p2_obs"][p2_i] = obs_arr
                p2["p2_next_obs"][p2_i] = states_obs[t + 1]
                p2["p2_hs_obs"][p2_i] = states_obs[t + hs_steps]
                p2["p2_has_hs"][p2_i] = True
                p2["p2_hs_horizon"][p2_i] = hs_steps
                p2["p2_best_action"][p2_i] = best_act
                p2["p2_alt_actions"][p2_i] = acts_pk
                p2["p2_alt_probs"][p2_i] = probs_pk
                p2["p2_value_target"][p2_i] = float(max(-1.0, min(1.0, 1.0 - 2.0 * eff_rem / val_denom)))
                p2["p2_dist_to_goal"][p2_i] = exact_dist
                p2["p2_state_hash"][p2_i] = h_val
                p2["p2_subgoal_kind"][p2_i] = sub_kind
                stage_counts[stg_t] += 1
                p2_i += 1

    _save_shard_atomic(shard_path, {**p1, **p2})
    return shard_str


def _analyze_chess_v8(
    engine: Any | None,
    env: ChessEnv,
    sf_depth: int,
    top_k: int = 6,
    time_limit: float = 0.085,
    fallback_depth: int = 2,
) -> dict[str, Any] | None:
    if engine is None:
        return _fallback_analyze_v7(env, search_depth=fallback_depth, top_k=top_k)

    import chess.engine

    amap = env.legal_action_map()
    if not amap:
        return None
    uci_map = {mv.uci(): aid for aid, mv in amap.items()}
    ply = max(1, int(env.board.fullmove_number) * 2)

    try:
        q_info = engine.analyse(env.board, chess.engine.Limit(nodes=1))
        if isinstance(q_info, list):
            q_info = q_info[0]
        q_score = q_info.get("score")
        if q_score is not None:
            q_cp, q_is_mate, _, _ = _sf_pov_cp_and_wdl(q_score.pov(env.board.turn), ply)
        else:
            q_cp = native_chess_qsearch(env.board, max_q_depth=4)
            q_is_mate = abs(q_cp) >= V8_VALUE_KNOWN_WIN_CP
    except Exception:
        q_cp = native_chess_qsearch(env.board, max_q_depth=4)
        q_is_mate = abs(q_cp) >= V8_VALUE_KNOWN_WIN_CP

    try:
        infos = engine.analyse(
            env.board,
            chess.engine.Limit(depth=sf_depth, time=time_limit),
            multipv=min(min(4, top_k), len(amap)),
        )
    except Exception:
        return None
    if isinstance(infos, dict):
        infos = [infos]
    if not infos:
        return None

    entries: list[tuple[int, float, float, bool, int, float, int]] = []
    seen_aids: set[int] = set()
    for idx, info in enumerate(infos):
        pv = info.get("pv")
        score = info.get("score")
        if not pv or score is None:
            continue
        aid = uci_map.get(pv[0].uci())
        if aid is None or aid in seen_aids:
            continue
        seen_aids.add(aid)
        pov = score.pov(env.board.turn)
        cp_i, is_m, m_n, z_i = _sf_pov_cp_and_wdl(pov, ply)
        sc_pawns = ((1000.0 - float(m_n)) if m_n > 0 else (-1000.0 - float(m_n))) if is_m else (cp_i / 100.0)
        entries.append((aid, sc_pawns, cp_i, is_m, m_n, z_i, -idx))

    if not entries:
        return None

    entries.sort(key=lambda item: (item[1], item[6]), reverse=True)
    _, _, root_cp, root_is_mate, root_mate_n, root_wdl_z, _ = entries[0]
    scored_pawns = [(item[0], item[1]) for item in entries[:top_k]]

    return {
        "scored": scored_pawns,
        "cp_eval": float(max(-10000.0, min(10000.0, root_cp))),
        "qsearch_cp": float(max(-10000.0, min(10000.0, q_cp))),
        "q_is_mate": bool(q_is_mate),
        "is_mate": root_is_mate,
        "mate_n": root_mate_n,
        "wdl_z": float(root_wdl_z),
    }


def _sample_chess_tactical_candidate(
    is960: bool,
    scharnagl: int,
    prefer_non_mate: bool,
    allow_mate1: bool,
    rng: random.Random,
) -> ChessEnv:
    if not prefer_non_mate:
        diff = rng.choices((1, 2, 3), weights=(0.20 if allow_mate1 else 0.0, 0.45, 0.35), k=1)[0]
        env, _, _, _ = generate_chess_puzzle(is960, diff, rng, search_depth=2)
        env.board.halfmove_clock = 0
        return env

    # Real-game tactical middlegame (preserves all 960 Scharnagl openings & castling rights)
    if rng.random() < 0.70:
        env = ChessEnv(chess960=is960, scharnagl=scharnagl)
        n_plies = rng.randint(6, 26)
        for _ in range(n_plies):
            if env.outcome != "ongoing":
                break
            leg = env.legal_actions()
            if not leg:
                break
            tac = [a for a in leg if env.is_tactical(a)]
            act = rng.choice(tac) if (tac and rng.random() < 0.45) else rng.choice(leg)
            env.step(act)
        if env.outcome == "ongoing" and env.legal_actions():
            if chess_material_balance_cp(env.board) < -50.0:
                leg = env.legal_actions()
                env.step(rng.choice(leg))
            if env.outcome == "ongoing" and env.legal_actions():
                env.board.halfmove_clock = 0
                return env

    # Tactical skirmish with slight-to-decisive winning material & active pieces
    for _ in range(25):
        b = chess.Board(chess960=is960)
        b.clear()
        sqs = rng.sample(range(64), 12)
        wk, bk = sqs[0], sqs[1]
        if chess.square_distance(wk, bk) <= 1:
            continue
        b.set_piece_at(wk, chess.Piece(chess.KING, chess.WHITE))
        b.set_piece_at(bk, chess.Piece(chess.KING, chess.BLACK))
        w_pcs = [rng.choice([chess.QUEEN, chess.ROOK]), rng.choice([chess.ROOK, chess.BISHOP, chess.KNIGHT]), chess.PAWN, chess.PAWN]
        b_pcs = [rng.choice([chess.ROOK, chess.BISHOP, chess.KNIGHT]), chess.PAWN, chess.PAWN]
        idx = 2
        for pt in w_pcs:
            sq = sqs[idx]
            idx += 1
            if pt == chess.PAWN and chess.square_rank(sq) in (0, 7):
                sq = chess.square(chess.square_file(sq), rng.randint(2, 6))
            if b.piece_at(sq) is None:
                b.set_piece_at(sq, chess.Piece(pt, chess.WHITE))
        for pt in b_pcs:
            sq = sqs[idx]
            idx += 1
            if pt == chess.PAWN and chess.square_rank(sq) in (0, 7):
                sq = chess.square(chess.square_file(sq), rng.randint(1, 5))
            if b.piece_at(sq) is None:
                b.set_piece_at(sq, chess.Piece(pt, chess.BLACK))
        b.turn = chess.WHITE
        if b.is_valid():
            cand = ChessEnv(board=b, chess960=is960, scharnagl=scharnagl)
            if cand.outcome == "ongoing" and cand.legal_actions():
                cand.board.halfmove_clock = 0
                return cand

    env, _, _, _ = generate_chess_puzzle(is960, 3, rng, search_depth=2)
    env.board.halfmove_clock = 0
    return env


def _sample_chess_quiet_root(
    is960: bool,
    scharnagl: int,
    want_cat: int,
    rng: random.Random,
    engine: Any | None,
) -> ChessEnv:
    # want_cat: 0=win (+cp), 1=draw (~0 cp), 2=loss (-cp)
    if want_cat == 1:
        env = ChessEnv(chess960=is960, scharnagl=scharnagl)
        for ply in range(rng.randint(2, 12)):
            if env.outcome != "ongoing":
                break
            leg = env.legal_actions()
            if not leg:
                break
            quiet_cands = [a for a in leg if not env.is_tactical(a)]
            env.step(rng.choice(quiet_cands or leg))
        if env.outcome == "ongoing" and env.legal_actions():
            env.board.halfmove_clock = 0
            return env
        return ChessEnv(chess960=is960, scharnagl=scharnagl)

    if rng.random() < 0.55:
        env = ChessEnv(chess960=is960, scharnagl=scharnagl)
        for ply in range(rng.randint(6, 28)):
            if env.outcome != "ongoing":
                break
            leg = env.legal_actions()
            if not leg:
                break
            if engine is not None and ply >= 4 and rng.random() < 0.45:
                res = _analyze_chess_v8(engine, env, sf_depth=2, top_k=3, time_limit=0.02)
                if res is not None and res["scored"]:
                    act = rng.choice(res["scored"][: min(3, len(res["scored"]))])[0]
                else:
                    act = rng.choice(leg)
            elif ply >= 5 and rng.random() < 0.55:
                quiet_cands = [a for a in leg if not env.is_tactical(a)]
                act = rng.choice(quiet_cands or leg)
            else:
                act = rng.choice(leg)
            env.step(act)
        if env.outcome == "ongoing" and env.legal_actions():
            mat = chess_material_balance_cp(env.board)
            if (want_cat == 0 and mat < -50.0) or (want_cat == 2 and mat > 50.0):
                quiet_cands = [a for a in env.legal_actions() if not env.is_tactical(a)]
                env.step(rng.choice(quiet_cands or env.legal_actions()))
            if env.outcome == "ongoing" and env.legal_actions():
                env.board.halfmove_clock = 0
                return env

    # Clean asymmetric position for quiet win/loss balance
    eg = _sample_natural_chess_endgame_v7(is960, scharnagl, rng)
    if eg is not None and eg.outcome == "ongoing" and eg.legal_actions():
        mat = chess_material_balance_cp(eg.board)
        if (want_cat == 0 and mat < 0.0) or (want_cat == 2 and mat > 0.0):
            quiet_cands = [a for a in eg.legal_actions() if not eg.is_tactical(a)]
            eg.step(rng.choice(quiet_cands or eg.legal_actions()))
        if eg.outcome == "ongoing" and eg.legal_actions():
            eg.board.halfmove_clock = 0
            return eg

    fallback = ChessEnv(chess960=is960, scharnagl=scharnagl)
    fallback.board.halfmove_clock = 0
    return fallback


def _write_chess_p2_row(
    p2: dict[str, np.ndarray],
    idx: int,
    obs_arr: np.ndarray,
    next_arr: np.ndarray,
    hs_arr: np.ndarray,
    has_hs: bool,
    hs_h: int,
    best_act: int,
    scored: list[tuple[int, float]],
    tau: float,
    val_t: float,
    dist_t: int,
    h_val: int,
    cp_eval: float,
    q_cp: float,
    wdl_z: float,
    pc: int,
    is_quiet: bool,
    is_endgame_mlh: bool,
    is_tactical: bool,
    is_opponent_child: bool,
    subgoal_kind: int,
) -> None:
    acts_pk, probs_pk = pack_v6_policy_targets(scored, already_probs=False, tau=tau)
    p2["p2_obs"][idx] = obs_arr
    p2["p2_next_obs"][idx] = next_arr
    p2["p2_hs_obs"][idx] = hs_arr
    p2["p2_has_hs"][idx] = has_hs
    p2["p2_hs_horizon"][idx] = hs_h
    p2["p2_best_action"][idx] = best_act
    p2["p2_alt_actions"][idx] = acts_pk
    p2["p2_alt_probs"][idx] = probs_pk
    p2["p2_value_target"][idx] = float(max(-1.0, min(1.0, val_t)))
    p2["p2_dist_to_goal"][idx] = int(dist_t)
    p2["p2_state_hash"][idx] = h_val
    p2["p2_cp_eval"][idx] = float(cp_eval)
    p2["p2_qsearch_cp"][idx] = float(q_cp)
    p2["p2_wdl_z"][idx] = float(max(0.0, min(1.0, wdl_z)))
    p2["p2_piece_count"][idx] = int(pc)
    p2["p2_is_quiet"][idx] = bool(is_quiet)
    p2["p2_is_endgame_mlh"][idx] = bool(is_endgame_mlh)
    p2["p2_is_tactical"][idx] = bool(is_tactical)
    p2["p2_is_opponent_child"][idx] = bool(is_opponent_child)
    p2["p2_subgoal_kind"][idx] = int(subgoal_kind)


def _v8_chess_worker(args: tuple[str, int, int, int, str, str | None, int, set[int]]) -> str:
    domain_name, n_p1, n_p2, seed, shard_str, sf_path, sf_depth, forbidden_hashes = args
    shard_path = Path(shard_str)
    if _shard_is_valid(shard_path, n_p1, n_p2):
        return shard_str

    rng = random.Random(seed)
    is960 = domain_name == "chess960"
    domain_id = V6_DOMAIN_TO_ID[domain_name]
    p1 = _alloc_v6_p1(n_p1, domain_id)
    p2 = _alloc_v8_p2(n_p2, domain_id, TARGET_MULTI_PV)

    def _open_engine() -> Any | None:
        if not sf_path:
            return None
        try:
            import chess.engine

            eng = chess.engine.SimpleEngine.popen_uci(sf_path)
            opts: dict[str, Any] = {"Threads": 1, "Hash": 32}
            if is960 and "UCI_Chess960" in eng.options:
                opts["UCI_Chess960"] = True
            eng.configure(opts)
            return eng
        except Exception:
            return None

    engine = _open_engine()
    sf_restarts = 0

    def _safe_analyze(env_a: ChessEnv, depth_a: int, top_k_a: int = 6, fb_depth: int = 2) -> dict[str, Any] | None:
        nonlocal engine, sf_restarts
        res = _analyze_chess_v8(engine, env_a, sf_depth=depth_a, top_k=top_k_a, fallback_depth=fb_depth)
        if res is not None or engine is None:
            return res
        try:
            engine.quit()
        except Exception:
            pass
        engine = None
        if sf_restarts < 3:
            sf_restarts += 1
            engine = _open_engine()
            if engine is not None:
                res = _analyze_chess_v8(engine, env_a, sf_depth=depth_a, top_k=top_k_a, fallback_depth=fb_depth)
                if res is not None:
                    return res
        return _fallback_analyze_v7(env_a, search_depth=fb_depth, top_k=top_k_a)

    scharnagl_pool = list(range(960))
    rng.shuffle(scharnagl_pool)
    sch_idx = 0

    def _next_sch() -> int:
        nonlocal sch_idx
        if not is960:
            return 518
        val = scharnagl_pool[sch_idx % 960]
        sch_idx += 1
        return val

    # Exact 4-way stratified quotas: 25% tactical roots, 25% opponent children, 35% clean quiet, 15% natural endgames
    tac_root_quota = int(round(0.25 * n_p2))
    opp_child_quota = int(round(0.25 * n_p2))
    endgame_quota = int(round(0.15 * n_p2))
    quiet_quota = max(0, n_p2 - tac_root_quota - opp_child_quota - endgame_quota)

    tac_root_emitted = 0
    opp_child_emitted = 0
    quiet_emitted = 0
    endgame_emitted = 0

    tac_mate_emitted = 0
    tac_mate_cap = max(1, int(round(0.22 * tac_root_quota)))
    quiet_wdl_counts = [0, 0, 0]  # win, draw, loss
    quiet_wdl_targets = (0.40, 0.20, 0.40)

    p1_i = 0
    p2_i = 0
    attempts = 0
    try:
        # Phase A: Tactical roots (25%) + paired 1-ply opponent-to-move losing children (25%)
        while (tac_root_emitted < tac_root_quota or opp_child_emitted < opp_child_quota) and p2_i < n_p2:
            attempts += 1
            sch = _next_sch()
            need_root = tac_root_emitted < tac_root_quota
            need_child = opp_child_emitted < opp_child_quota
            prefer_non_mate = (tac_mate_emitted >= tac_mate_cap) or (rng.random() < 0.72)
            allow_mate1 = need_root and (tac_mate_emitted < tac_mate_cap) and (opp_child_quota - opp_child_emitted < tac_root_quota - tac_root_emitted + 4)

            root_env = _sample_chess_tactical_candidate(
                is960, sch, prefer_non_mate=prefer_non_mate, allow_mate1=allow_mate1, rng=rng
            )
            root_env.board.halfmove_clock = 0
            if root_env.outcome != "ongoing":
                continue

            fb_d = 3 if (engine is None and chess_piece_count(root_env.board) <= 9) else 2
            res_root = _safe_analyze(root_env, depth_a=sf_depth, top_k_a=6, fb_depth=fb_d)
            if res_root is None or not res_root["scored"]:
                continue

            r_cp = float(res_root["cp_eval"])
            r_qcp = float(res_root["qsearch_cp"])
            r_mate = bool(res_root["is_mate"])
            r_mn = int(res_root["mate_n"])
            r_wdl = float(res_root["wdl_z"])
            r_mat = chess_material_balance_cp(root_env.board)

            # Reject material-inverted deep composed mates
            if r_mate and abs(r_mn) >= 6 and ((r_mn > 0 and r_mat < -100.0) or (r_mn < 0 and r_mat > 100.0)):
                continue
            if r_mate and tac_mate_emitted >= tac_mate_cap and attempts < max(200, n_p2 * 10):
                continue

            # Require genuinely winning tactical root so paired 1-ply opponent child is genuinely losing (val < 0)
            if r_cp < 110.0 and not (r_mate and r_mn > 0):
                continue
            r_val = 1.0 if (r_mate and r_mn > 0) else compute_nnue_value_target(r_cp, r_wdl)
            if r_val <= 0.12:
                continue

            r_best = int(res_root["scored"][0][0])
            r_obs = np.asarray(root_env.encode_obs(), dtype=np.uint8)
            r_hash = compute_canonical_state_hash(r_obs)
            if need_root and r_hash in forbidden_hashes:
                continue

            fut = root_env.clone(fast=False)
            fut_out, _ = fut.step(r_best)
            if fut_out == "draw":
                continue
            fut_obs = np.asarray(fut.encode_obs(), dtype=np.uint8)
            if not _is_markov_exact_step(r_obs, r_best, fut_obs):
                continue

            # Prepare paired 1-ply opponent child if fut is ongoing
            opp_ready = False
            opp_payload: dict[str, Any] | None = None
            if need_child and fut_out == "ongoing" and fut.legal_actions():
                fut_hash = compute_canonical_state_hash(fut_obs)
                if fut_hash not in forbidden_hashes:
                    res_opp = _safe_analyze(fut, depth_a=sf_depth, top_k_a=6, fb_depth=2)
                    if res_opp is not None and res_opp["scored"]:
                        o_best = int(res_opp["scored"][0][0])
                        fut2 = fut.clone(fast=False)
                        fut2_out, _ = fut2.step(o_best)
                        fut2_obs = np.asarray(fut2.encode_obs(), dtype=np.uint8)
                        if _is_markov_exact_step(fut_obs, o_best, fut2_obs):
                            opp_ready = True
                            opp_payload = {
                                "obs": fut_obs,
                                "next_obs": fut2_obs,
                                "best_act": o_best,
                                "scored": res_opp["scored"],
                                "q_cp": float(res_opp["qsearch_cp"]),
                                "hash": fut_hash,
                                "pc": chess_piece_count(fut.board),
                                "fut2_out": fut2_out,
                            }

            if (not need_root) and (not opp_ready):
                continue

            # Also harvest clean P1 transitions from this tactical sequence
            if p1_i < n_p1:
                p1["p1_obs_seq"][p1_i, 0] = r_obs
                p1["p1_obs_seq"][p1_i, 1] = fut_obs
                p1["p1_action_seq"][p1_i, 0] = r_best
                p1["p1_step_mask"][p1_i, 0] = True
                p1["p1_is_terminal"][p1_i, 0] = fut_out != "ongoing"
                p1["p1_dist_delta"][p1_i, 0] = -1 if fut_out != "ongoing" else 0
                if opp_payload is not None and fut_out == "ongoing":
                    p1["p1_obs_seq"][p1_i, 2] = opp_payload["next_obs"]
                    p1["p1_action_seq"][p1_i, 1] = opp_payload["best_act"]
                    p1["p1_step_mask"][p1_i, 1] = True
                    p1["p1_is_terminal"][p1_i, 1] = opp_payload["fut2_out"] != "ongoing"
                    p1["p1_dist_delta"][p1_i, 1] = -1 if opp_payload["fut2_out"] != "ongoing" else 0
                p1_i += 1

            r_dist = max(1, min(32, abs(r_mn))) if (r_mate and 1 <= abs(r_mn) <= 5) else -1
            if need_root and p2_i < n_p2:
                if opp_payload is not None:
                    r_hs_obs = opp_payload["next_obs"]
                    r_hs_h = 2
                else:
                    r_hs_obs = fut_obs
                    r_hs_h = 1
                _write_chess_p2_row(
                    p2=p2,
                    idx=p2_i,
                    obs_arr=r_obs,
                    next_arr=fut_obs,
                    hs_arr=r_hs_obs,
                    has_hs=True,
                    hs_h=r_hs_h,
                    best_act=r_best,
                    scored=res_root["scored"],
                    tau=V8_TACTICAL_TAU,
                    val_t=r_val,
                    dist_t=r_dist,
                    h_val=r_hash,
                    cp_eval=r_cp,
                    q_cp=r_qcp,
                    wdl_z=r_wdl,
                    pc=chess_piece_count(root_env.board),
                    is_quiet=False,
                    is_endgame_mlh=False,
                    is_tactical=True,
                    is_opponent_child=False,
                    subgoal_kind=SUBGOAL_CHESS_TACTICAL_ROOT,
                )
                p2_i += 1
                tac_root_emitted += 1
                if r_dist > 0:
                    tac_mate_emitted += 1

            if opp_ready and opp_payload is not None and opp_child_emitted < opp_child_quota and p2_i < n_p2:
                o_dist = (r_dist - 1) if (r_dist >= 2) else -1
                _write_chess_p2_row(
                    p2=p2,
                    idx=p2_i,
                    obs_arr=opp_payload["obs"],
                    next_arr=opp_payload["next_obs"],
                    hs_arr=opp_payload["next_obs"],
                    has_hs=True,
                    hs_h=1,
                    best_act=opp_payload["best_act"],
                    scored=opp_payload["scored"],
                    tau=V8_TACTICAL_TAU,
                    val_t=-r_val,
                    dist_t=o_dist,
                    h_val=opp_payload["hash"],
                    cp_eval=-r_cp,
                    q_cp=opp_payload["q_cp"],
                    wdl_z=1.0 - r_wdl,
                    pc=opp_payload["pc"],
                    is_quiet=False,
                    is_endgame_mlh=False,
                    is_tactical=True,
                    is_opponent_child=True,
                    subgoal_kind=SUBGOAL_CHESS_OPPONENT_CHILD,
                )
                p2_i += 1
                opp_child_emitted += 1

        # Phase B: Clean quiet NNUE positions (35%) + Natural endgames (15%) + remaining P1
        q_attempts = 0
        while p1_i < n_p1 or quiet_emitted < quiet_quota or endgame_emitted < endgame_quota:
            q_attempts += 1
            sch = _next_sch()
            need_eg = (endgame_emitted < endgame_quota) and (
                quiet_emitted >= quiet_quota or rng.random() < 0.30
            )
            if need_eg:
                root_env = _sample_natural_chess_endgame_v7(is960, sch, rng)
                if root_env is None or root_env.outcome != "ongoing":
                    continue
                if rng.random() < 0.45 and root_env.legal_actions():
                    root_env.step(rng.choice(root_env.legal_actions()))
                if root_env.outcome != "ongoing" or not root_env.legal_actions():
                    continue
            else:
                tot_w = sum(quiet_wdl_counts)
                if tot_w >= 12:
                    deficits_w = [
                        max(0.01, quiet_wdl_targets[c] - float(quiet_wdl_counts[c]) / float(tot_w))
                        for c in range(3)
                    ]
                    want_cat = rng.choices((0, 1, 2), weights=deficits_w, k=1)[0]
                else:
                    want_cat = rng.choices((0, 1, 2), weights=quiet_wdl_targets, k=1)[0]
                root_env = _sample_chess_quiet_root(is960, sch, want_cat=want_cat, rng=rng, engine=engine)

            cur_env = root_env.clone(fast=False)
            cur_env.board.halfmove_clock = 0
            obs_seq: list[np.ndarray] = [np.asarray(cur_env.encode_obs(), dtype=np.uint8)]
            acts: list[int] = []
            scored_seq: list[list[tuple[int, float]]] = []
            cp_seq: list[float] = []
            qcp_seq: list[float] = []
            wdl_z_seq: list[float] = []
            val_seq: list[float] = []
            dist_seq: list[int] = []
            pc_seq: list[int] = []
            quiet_seq: list[bool] = []
            mlh_seq: list[bool] = []
            term_seq: list[bool] = []

            max_plies = 6 if (quiet_emitted < quiet_quota or endgame_emitted < endgame_quota) else V6_MAX_P1_STEPS
            settle_steps = 0
            for _ in range(max_plies):
                if cur_env.outcome != "ongoing":
                    break
                sf_eff_depth = sf_depth + (2 if need_eg else 0)
                res = _safe_analyze(cur_env, depth_a=sf_eff_depth, top_k_a=6, fb_depth=2)
                if res is None or not res["scored"]:
                    break

                cp_eval = float(res["cp_eval"])
                q_cp = float(res["qsearch_cp"])
                is_mate = bool(res["is_mate"])
                q_is_mate = bool(res["q_is_mate"])
                mate_n = int(res["mate_n"])
                wdl_z = float(res["wdl_z"])
                mat_cp = chess_material_balance_cp(cur_env.board)

                if is_mate and abs(mate_n) >= 6 and ((mate_n > 0 and mat_cp < -100.0) or (mate_n < 0 and mat_cp > 100.0)):
                    break

                is_quiet_pos = (
                    (not cur_env.board.is_check())
                    and (not is_mate)
                    and (not q_is_mate)
                    and (abs(cp_eval) < V8_VALUE_KNOWN_WIN_CP)
                    and (abs(q_cp) < V8_VALUE_KNOWN_WIN_CP)
                    and (abs(cp_eval - q_cp) <= V8_QUIET_THRESHOLD_CP)
                )
                if (not need_eg) and (not is_quiet_pos) and quiet_emitted < quiet_quota:
                    best_act_s = int(res["scored"][0][0])
                    if len(acts) == 0 and settle_steps < 2:
                        settle_steps += 1
                        cur_env.step(best_act_s)
                        cur_env.board.halfmove_clock = 0
                        obs_seq = [np.asarray(cur_env.encode_obs(), dtype=np.uint8)]
                        continue
                    break

                if need_eg:
                    if is_mate and mate_n != 0:
                        mlh_dist = max(1, min(32, abs(mate_n)))
                    elif abs(cp_eval) >= 100.0:
                        mlh_dist = max(4, min(24, int(round(22.0 - min(18.0, abs(cp_eval) / 40.0)))))
                    else:
                        mlh_dist = -1
                else:
                    mlh_dist = -1

                best_act = int(res["scored"][0][0])
                nxt_env = cur_env.clone(fast=False)
                out, _ = nxt_env.step(best_act)
                next_obs_arr = np.asarray(nxt_env.encode_obs(), dtype=np.uint8)
                if not _is_markov_exact_step(obs_seq[-1], best_act, next_obs_arr):
                    break

                acts.append(best_act)
                scored_seq.append(res["scored"])
                cp_seq.append(cp_eval)
                qcp_seq.append(q_cp)
                wdl_z_seq.append(wdl_z)
                val_seq.append(compute_nnue_value_target(cp_eval, wdl_z))
                dist_seq.append(int(mlh_dist))
                pc_seq.append(chess_piece_count(cur_env.board))
                quiet_seq.append(is_quiet_pos and (not need_eg))
                mlh_seq.append(need_eg)
                term_seq.append(out != "ongoing")
                obs_seq.append(next_obs_arr)
                cur_env = nxt_env
                if out != "ongoing":
                    break

            step_cnt = len(acts)
            if step_cnt < 1:
                continue

            if p1_i < n_p1:
                max_wins = 1 if step_cnt <= V6_MAX_P1_STEPS else 2
                for w_idx in range(max_wins):
                    if p1_i >= n_p1:
                        break
                    start = 0 if (w_idx == 0 or step_cnt <= V6_MAX_P1_STEPS) else min(step_cnt - 1, V6_MAX_P1_STEPS)
                    w_steps = min(V6_MAX_P1_STEPS, step_cnt - start)
                    p1["p1_obs_seq"][p1_i, 0] = obs_seq[start]
                    for j in range(w_steps):
                        p1["p1_obs_seq"][p1_i, j + 1] = obs_seq[start + j + 1]
                        p1["p1_action_seq"][p1_i, j] = acts[start + j]
                        p1["p1_step_mask"][p1_i, j] = True
                        p1["p1_is_terminal"][p1_i, j] = term_seq[start + j]
                        p1["p1_dist_delta"][p1_i, j] = -1 if term_seq[start + j] else 0
                    p1_i += 1

            if p2_i < n_p2:
                eg_this_rollout = 0
                for t in range(step_cnt):
                    if p2_i >= n_p2:
                        break
                    is_eg_t = mlh_seq[t]
                    is_q_t = quiet_seq[t]
                    if is_eg_t and (endgame_emitted >= endgame_quota or eg_this_rollout >= 2):
                        continue
                    if (not is_eg_t) and ((not is_q_t) or quiet_emitted >= quiet_quota):
                        continue

                    if is_q_t:
                        cp_val = cp_seq[t]
                        cat = 0 if cp_val >= 75.0 else (2 if cp_val <= -75.0 else 1)
                        tot_w = sum(quiet_wdl_counts)
                        if tot_w >= 15 and q_attempts < max(200, quiet_quota * 14):
                            cur_frac = float(quiet_wdl_counts[cat]) / float(tot_w)
                            if cur_frac > quiet_wdl_targets[cat] + 0.06:
                                continue

                    obs_arr = obs_seq[t]
                    h_val = compute_canonical_state_hash(obs_arr)
                    if h_val in forbidden_hashes:
                        continue

                    cands_k = [k for k in (1, 2, 4) if t + k <= step_cnt]
                    if cands_k:
                        k = rng.choice(cands_k)
                        hs_arr = obs_seq[t + k]
                        has_hs = True
                        hs_h = k
                    else:
                        hs_arr = np.zeros((OBS_LENGTH,), dtype=np.uint8)
                        has_hs = False
                        hs_h = 0

                    _write_chess_p2_row(
                        p2=p2,
                        idx=p2_i,
                        obs_arr=obs_arr,
                        next_arr=obs_seq[t + 1],
                        hs_arr=hs_arr,
                        has_hs=has_hs,
                        hs_h=hs_h,
                        best_act=acts[t],
                        scored=scored_seq[t],
                        tau=V8_QUIET_TAU,
                        val_t=val_seq[t],
                        dist_t=dist_seq[t],
                        h_val=h_val,
                        cp_eval=cp_seq[t],
                        q_cp=qcp_seq[t],
                        wdl_z=wdl_z_seq[t],
                        pc=pc_seq[t],
                        is_quiet=is_q_t,
                        is_endgame_mlh=is_eg_t,
                        is_tactical=False,
                        is_opponent_child=False,
                        subgoal_kind=SUBGOAL_CHESS_ENDGAME_MLH if is_eg_t else SUBGOAL_CHESS_QUIET,
                    )
                    if is_eg_t:
                        endgame_emitted += 1
                        eg_this_rollout += 1
                    else:
                        cp_val = cp_seq[t]
                        cat = 0 if cp_val >= 75.0 else (2 if cp_val <= -75.0 else 1)
                        quiet_wdl_counts[cat] += 1
                        quiet_emitted += 1
                    p2_i += 1
    finally:
        if engine is not None:
            try:
                engine.quit()
            except Exception:
                pass

    _save_shard_atomic(shard_path, {**p1, **p2})
    return shard_str


def _sample_draughts_hard_tactical(rng: random.Random, search_depth: int) -> Draughts100Env:
    _, rc_to_sq = _draughts_coords()
    mode = rng.random()
    # Mode 1: multi-capture / tactical cluster (6..16 pieces)
    if mode < 0.45:
        for _ in range(35):
            total = rng.randint(6, 16)
            n_opp = min(5, max(2, total // 3))
            n_own = max(2, total - n_opp)
            squares = rng.sample(range(50), min(50, n_own + n_opp))
            b = [0] * 50
            for sq in squares[:n_own]:
                r = sq // 5
                b[sq] = 2 if (r == 9 or rng.random() < 0.38) else 1
            for sq in squares[n_own:]:
                r = sq // 5
                b[sq] = 4 if (r == 0 or rng.random() < 0.22) else 3
            cand = Draughts100Env(board=b)
            if cand.outcome != "ongoing":
                continue
            raw_moves = cand._legal_moves_internal()
            has_cap = any(info[2] >= 0 for info in raw_moves.values())
            has_multi = any((info[2] >= 0 and not info[4]) for info in raw_moves.values())
            if has_multi or (has_cap and rng.random() < 0.65):
                cand.quiet_plies = 0
                cand.history = {(tuple(cand.board), cand.first_player_to_move): 1}
                return cand
    # Mode 2: king-promotion tactical race (own man on rank 7..8 ready to crown)
    elif mode < 0.78:
        for _ in range(35):
            b = [0] * 50
            promo_r = rng.choice((7, 8))
            promo_cols = [c for c in range(10) if (promo_r, c) in rc_to_sq]
            p_sq = rc_to_sq[(promo_r, rng.choice(promo_cols))]
            b[p_sq] = 1
            avail = [sq for sq in range(50) if sq != p_sq]
            n_extra_own = rng.randint(2, 6)
            n_opp = rng.randint(2, 6)
            picked = rng.sample(avail, n_extra_own + n_opp)
            for sq in picked[:n_extra_own]:
                b[sq] = 2 if (sq // 5 == 9 or rng.random() < 0.42) else 1
            for sq in picked[n_extra_own:]:
                b[sq] = 4 if (sq // 5 == 0 or rng.random() < 0.30) else 3
            cand = Draughts100Env(board=b)
            if cand.outcome == "ongoing" and cand.legal_actions():
                cand.quiet_plies = 0
                cand.history = {(tuple(cand.board), cand.first_player_to_move): 1}
                return cand

    p_lo, p_hi = rng.choice([(6, 12), (10, 18), (14, 22)])
    env, _, _, _ = generate_draughts100_puzzle(p_lo, p_hi, rng, search_depth=min(3, search_depth))
    env.quiet_plies = 0
    env.history = {(tuple(env.board), env.first_player_to_move): 1}
    return env


def _sample_draughts_king_endgame(rng: random.Random) -> Draughts100Env:
    for _ in range(40):
        total = rng.randint(4, 10)
        n_opp = min(5, max(1, total // 2))
        n_own = max(1, total - n_opp)
        squares = rng.sample(range(50), n_own + n_opp)
        b = [0] * 50
        for j, sq in enumerate(squares[:n_own]):
            is_king = (j == 0) or (sq // 5 == 9) or (rng.random() < 0.72)
            b[sq] = 2 if is_king else 1
        for j, sq in enumerate(squares[n_own:]):
            is_king = (j == 0) or (sq // 5 == 0) or (rng.random() < 0.65)
            b[sq] = 4 if is_king else 3
        cand = Draughts100Env(board=b)
        if cand.outcome == "ongoing" and cand.legal_actions():
            cand.quiet_plies = 0
            cand.history = {(tuple(cand.board), cand.first_player_to_move): 1}
            return cand
    return Draughts100Env()


def _sample_draughts_game_position(rng: random.Random) -> Draughts100Env:
    env = Draughts100Env()
    for _ in range(rng.randint(2, 22)):
        if env.outcome != "ongoing":
            break
        leg = env.legal_actions()
        if not leg:
            break
        env.step(rng.choice(leg))
    while env.active_jump_square >= 0 and env.outcome == "ongoing":
        leg = env.legal_actions()
        if not leg:
            break
        env.step(rng.choice(leg))
    if env.outcome == "ongoing" and env.legal_actions():
        env.quiet_plies = 0
        env.history = {(tuple(env.board), env.first_player_to_move): 1}
        return env
    return Draughts100Env()


def _rank_draughts_top_k_v8(
    env: Draughts100Env,
    search_depth: int = 4,
    top_k: int = V6_ALT_WIDTH,
) -> tuple[list[tuple[int, float]], float, int]:
    scored, val_t, raw_d = _rank_draughts_top_k_v7(env, search_depth=search_depth, top_k=top_k)
    if not scored:
        return [], val_t, -1
    top_sc = scored[0][1]
    # Keep finite dist_to_goal only on genuine forced mates / wins (|top_sc| >= 500)
    mate_d = int(raw_d) if abs(top_sc) >= 500.0 and raw_d >= 1 else -1
    return scored, val_t, mate_d


def _write_draughts_p2_row(
    p2: dict[str, np.ndarray],
    idx: int,
    obs_arr: np.ndarray,
    next_arr: np.ndarray,
    hs_arr: np.ndarray,
    has_hs: bool,
    hs_h: int,
    best_act: int,
    scored: list[tuple[int, float]],
    val_t: float,
    dist_t: int,
    h_val: int,
    is_tactical: bool,
    is_opponent_child: bool,
    subgoal_kind: int,
) -> None:
    acts_pk, probs_pk = pack_v6_policy_targets(scored, already_probs=False, tau=V8_DRAUGHTS_TAU)
    p2["p2_obs"][idx] = obs_arr
    p2["p2_next_obs"][idx] = next_arr
    p2["p2_hs_obs"][idx] = hs_arr
    p2["p2_has_hs"][idx] = has_hs
    p2["p2_hs_horizon"][idx] = hs_h
    p2["p2_best_action"][idx] = best_act
    p2["p2_alt_actions"][idx] = acts_pk
    p2["p2_alt_probs"][idx] = probs_pk
    p2["p2_value_target"][idx] = float(max(-1.0, min(1.0, val_t)))
    p2["p2_dist_to_goal"][idx] = int(dist_t)
    p2["p2_state_hash"][idx] = h_val
    p2["p2_is_quiet"][idx] = False
    p2["p2_is_endgame_mlh"][idx] = False
    p2["p2_is_tactical"][idx] = bool(is_tactical)
    p2["p2_is_opponent_child"][idx] = bool(is_opponent_child)
    p2["p2_subgoal_kind"][idx] = int(subgoal_kind)


def _v8_draughts_worker(args: tuple[int, int, int, str, set[int], int]) -> str:
    n_p1, n_p2, seed, shard_str, forbidden_hashes, search_depth = args
    shard_path = Path(shard_str)
    if _shard_is_valid(shard_path, n_p1, n_p2):
        return shard_str

    rng = random.Random(seed)
    domain_id = V6_DOMAIN_TO_ID["draughts100"]
    p1 = _alloc_v6_p1(n_p1, domain_id)
    p2 = _alloc_v8_p2(n_p2, domain_id, TARGET_MULTI_PV)

    # 30% hard multi-capture / king-promotion roots + 25% paired 1-ply opponent replies + 45% king endgames & real games
    tac_root_quota = int(round(0.30 * n_p2))
    opp_child_quota = int(round(0.25 * n_p2))
    general_quota = max(0, n_p2 - tac_root_quota - opp_child_quota)

    tac_root_emitted = 0
    opp_child_emitted = 0
    general_emitted = 0

    p1_i = 0
    p2_i = 0

    # Phase A: Hard multi-capture / king-promotion tactical roots + paired 1-ply opponent replies
    while (tac_root_emitted < tac_root_quota or opp_child_emitted < opp_child_quota) and p2_i < n_p2:
        need_root = tac_root_emitted < tac_root_quota
        need_child = opp_child_emitted < opp_child_quota
        root_env = _sample_draughts_hard_tactical(rng, search_depth=search_depth)
        if root_env.outcome != "ongoing" or root_env.active_jump_square >= 0:
            continue

        scored, r_val, r_dist = _rank_draughts_top_k_v8(root_env, search_depth=search_depth, top_k=V6_ALT_WIDTH)
        if not scored or r_val <= 0.12:
            continue
        r_best = int(scored[0][0])
        r_obs = np.asarray(root_env.encode_obs(), dtype=np.uint8)
        r_hash = compute_canonical_state_hash(r_obs)
        if need_root and r_hash in forbidden_hashes:
            continue

        step1_env = root_env.clone()
        out1, chg1 = step1_env.step(r_best)
        step1_obs = np.asarray(step1_env.encode_obs(), dtype=np.uint8)
        if not _is_markov_exact_step(r_obs, r_best, step1_obs):
            continue

        # Complete any remaining mandatory hops of a multi-capture chain to reach the opponent's turn cleanly
        fut = step1_env.clone()
        fut_out = out1
        p1_chain_obs: list[np.ndarray] = [r_obs, step1_obs]
        p1_chain_acts: list[int] = [r_best]
        p1_chain_term: list[bool] = [out1 != "ongoing"]
        hops = 0
        while (not chg1) and fut.active_jump_square >= 0 and fut.outcome == "ongoing" and hops < 6:
            hop_act, _ = solve_draughts100_qsearch(fut, depth=min(3, search_depth), max_q_depth=4, max_nodes=800)
            if hop_act is None:
                leg_h = fut.legal_actions()
                if not leg_h:
                    break
                hop_act = leg_h[0]
            fut_out, chg1 = fut.step(int(hop_act))
            p1_chain_obs.append(np.asarray(fut.encode_obs(), dtype=np.uint8))
            p1_chain_acts.append(int(hop_act))
            p1_chain_term.append(fut_out != "ongoing")
            hops += 1

        if fut_out == "draw":
            continue

        opp_ready = False
        opp_payload: dict[str, Any] | None = None
        if need_child and chg1 and fut.active_jump_square < 0 and fut_out == "ongoing" and fut.legal_actions():
            fut_obs = np.asarray(fut.encode_obs(), dtype=np.uint8)
            fut_hash = compute_canonical_state_hash(fut_obs)
            if fut_hash not in forbidden_hashes:
                o_scored, _, _ = _rank_draughts_top_k_v8(fut, search_depth=search_depth, top_k=V6_ALT_WIDTH)
                if o_scored:
                    o_best = int(o_scored[0][0])
                    fut2 = fut.clone()
                    fut2_out, _ = fut2.step(o_best)
                    fut2_obs = np.asarray(fut2.encode_obs(), dtype=np.uint8)
                    if _is_markov_exact_step(fut_obs, o_best, fut2_obs):
                        opp_ready = True
                        opp_payload = {
                            "obs": fut_obs,
                            "next_obs": fut2_obs,
                            "best_act": o_best,
                            "scored": o_scored,
                            "hash": fut_hash,
                            "fut2_out": fut2_out,
                        }

        if (not need_root) and (not opp_ready):
            continue

        total_chain_steps = len(p1_chain_acts) + (1 if opp_payload is not None else 0)
        if p1_i < n_p1:
            if opp_payload is not None and len(p1_chain_acts) < V6_MAX_P1_STEPS:
                p1_chain_obs.append(opp_payload["next_obs"])
                p1_chain_acts.append(opp_payload["best_act"])
                p1_chain_term.append(opp_payload["fut2_out"] != "ongoing")
            w_steps = min(V6_MAX_P1_STEPS, len(p1_chain_acts))
            p1["p1_obs_seq"][p1_i, 0] = p1_chain_obs[0]
            for j in range(w_steps):
                p1["p1_obs_seq"][p1_i, j + 1] = p1_chain_obs[j + 1]
                p1["p1_action_seq"][p1_i, j] = p1_chain_acts[j]
                p1["p1_step_mask"][p1_i, j] = True
                p1["p1_is_terminal"][p1_i, j] = p1_chain_term[j]
                p1["p1_dist_delta"][p1_i, j] = -1 if p1_chain_term[j] else 0
            p1_i += 1

        if need_root and p2_i < n_p2:
            if opp_payload is not None:
                r_hs_obs = opp_payload["next_obs"]
                r_hs_h = min(8, total_chain_steps)
            else:
                r_hs_obs = step1_obs
                r_hs_h = 1
            _write_draughts_p2_row(
                p2=p2,
                idx=p2_i,
                obs_arr=r_obs,
                next_arr=step1_obs,
                hs_arr=r_hs_obs,
                has_hs=True,
                hs_h=r_hs_h,
                best_act=r_best,
                scored=scored,
                val_t=r_val,
                dist_t=r_dist,
                h_val=r_hash,
                is_tactical=True,
                is_opponent_child=False,
                subgoal_kind=SUBGOAL_DRAUGHTS_TACTICAL,
            )
            p2_i += 1
            tac_root_emitted += 1

        if opp_ready and opp_payload is not None and opp_child_emitted < opp_child_quota and p2_i < n_p2:
            o_dist = (r_dist - 1) if (r_dist >= 2) else -1
            _write_draughts_p2_row(
                p2=p2,
                idx=p2_i,
                obs_arr=opp_payload["obs"],
                next_arr=opp_payload["next_obs"],
                hs_arr=opp_payload["next_obs"],
                has_hs=True,
                hs_h=1,
                best_act=opp_payload["best_act"],
                scored=opp_payload["scored"],
                val_t=-r_val,
                dist_t=o_dist,
                h_val=opp_payload["hash"],
                is_tactical=True,
                is_opponent_child=True,
                subgoal_kind=SUBGOAL_DRAUGHTS_OPPONENT_CHILD,
            )
            p2_i += 1
            opp_child_emitted += 1

    # Phase B: King endgames (d100_hard focus) + real game rollouts (covers zero/balanced/negative/positive POVs)
    zero_val_emitted = 0
    while p1_i < n_p1 or general_emitted < general_quota:
        if zero_val_emitted < max(2, general_quota // 10) or rng.random() < 0.45:
            cur_env = _sample_draughts_game_position(rng)
        else:
            cur_env = _sample_draughts_king_endgame(rng)
        cur_env.quiet_plies = 0
        cur_env.history = {(tuple(cur_env.board), cur_env.first_player_to_move): 1}

        obs_seq: list[np.ndarray] = [np.asarray(cur_env.encode_obs(), dtype=np.uint8)]
        acts: list[int] = []
        scored_seq: list[list[tuple[int, float]]] = []
        val_seq: list[float] = []
        dist_seq: list[int] = []
        term_seq: list[bool] = []
        turn_start_flags: list[bool] = []
        turn_owners: list[bool] = []

        max_plies = 10 if general_emitted < general_quota else V6_MAX_P1_STEPS
        for _ in range(max_plies):
            if cur_env.outcome != "ongoing":
                break
            was_turn_start = cur_env.active_jump_square < 0
            scored, val_t, mate_d = _rank_draughts_top_k_v8(cur_env, search_depth=search_depth, top_k=V6_ALT_WIDTH)
            if not scored:
                break
            best_act = int(scored[0][0])
            nxt = cur_env.clone()
            out, _ = nxt.step(best_act)
            next_arr = np.asarray(nxt.encode_obs(), dtype=np.uint8)
            if was_turn_start and not _is_markov_exact_step(obs_seq[-1], best_act, next_arr):
                break
            acts.append(best_act)
            scored_seq.append(scored)
            val_seq.append(float(max(-1.0, min(1.0, val_t))))
            dist_seq.append(int(mate_d))
            term_seq.append(out != "ongoing")
            turn_start_flags.append(was_turn_start)
            turn_owners.append(cur_env.first_player_to_move)
            obs_seq.append(next_arr)
            cur_env = nxt
            if out != "ongoing":
                break

        step_cnt = len(acts)
        if step_cnt < 1:
            continue

        if cur_env.outcome == "side_to_move_lost":
            winner_owner = turn_owners[-1]
            turn_steps_left = 0
            for t in range(step_cnt - 1, -1, -1):
                if turn_start_flags[t]:
                    turn_steps_left += 1
                dist_seq[t] = min(32, max(1, (turn_steps_left + 1) // 2))
                val_seq[t] = 1.0 if turn_owners[t] == winner_owner else -1.0

        if p1_i < n_p1:
            w_steps = min(V6_MAX_P1_STEPS, step_cnt)
            p1["p1_obs_seq"][p1_i, 0] = obs_seq[0]
            for j in range(w_steps):
                p1["p1_obs_seq"][p1_i, j + 1] = obs_seq[j + 1]
                p1["p1_action_seq"][p1_i, j] = acts[j]
                p1["p1_step_mask"][p1_i, j] = True
                p1["p1_is_terminal"][p1_i, j] = term_seq[j]
                p1["p1_dist_delta"][p1_i, j] = -1 if term_seq[j] else 0
            p1_i += 1

        if general_emitted < general_quota and p2_i < n_p2:
            valid_ts = [t for t in range(step_cnt) if turn_start_flags[t]]
            for t in valid_ts:
                if general_emitted >= general_quota or p2_i >= n_p2:
                    break
                obs_arr = obs_seq[t]
                h_val = compute_canonical_state_hash(obs_arr)
                if h_val in forbidden_hashes:
                    continue
                cands_k = [k for k in (1, 2, 4) if t + k <= step_cnt]
                if cands_k:
                    k = rng.choice(cands_k)
                    hs_arr = obs_seq[t + k]
                    has_hs = True
                    hs_h = k
                else:
                    hs_arr = np.zeros((OBS_LENGTH,), dtype=np.uint8)
                    has_hs = False
                    hs_h = 0

                _write_draughts_p2_row(
                    p2=p2,
                    idx=p2_i,
                    obs_arr=obs_arr,
                    next_arr=obs_seq[t + 1],
                    hs_arr=hs_arr,
                    has_hs=has_hs,
                    hs_h=hs_h,
                    best_act=acts[t],
                    scored=scored_seq[t],
                    val_t=val_seq[t],
                    dist_t=dist_seq[t],
                    h_val=h_val,
                    is_tactical=False,
                    is_opponent_child=False,
                    subgoal_kind=SUBGOAL_DRAUGHTS_TACTICAL,
                )
                if abs(val_seq[t]) <= 0.05:
                    zero_val_emitted += 1
                general_emitted += 1
                p2_i += 1

    _save_shard_atomic(shard_path, {**p1, **p2})
    return shard_str


def _dispatch_v8_task(task: tuple[str, Any]) -> str:
    kind, payload = task
    if kind == "r2":
        return _v8_rubik2_worker(payload)
    if kind == "rn":
        return _v8_rubik_n_worker(payload)
    if kind == "ch":
        return _v8_chess_worker(payload)
    if kind == "dr":
        return _v8_draughts_worker(payload)
    raise ValueError(f"Unknown v8 task kind: {kind}")


def _legal_cache_chunk_worker(
    args: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    obs_chunk, best_chunk, alts_chunk = args
    n = obs_chunk.shape[0]
    leg_out = np.full((n, 128), -1, dtype=np.int16)
    tac_out = np.zeros((n,), dtype=np.float32)
    for row_k in range(n):
        env = decode_obs_to_env(obs_chunk[row_k])
        leg = env.legal_actions()
        ba = int(best_chunk[row_k])
        if leg:
            if len(leg) <= 128:
                leg_out[row_k, : len(leg)] = np.asarray(leg, dtype=np.int16)
            else:
                alt_row = [int(x) for x in alts_chunk[row_k].tolist() if x >= 0]
                must = [ba] + [x for x in alt_row if x != ba]
                must_set = set(must)
                merged = (must + [x for x in leg if x not in must_set])[:128]
                leg_out[row_k, : len(merged)] = np.asarray(merged, dtype=np.int16)
        if ba >= 0 and env.is_tactical(ba):
            tac_out[row_k] = 1.0
    return leg_out, tac_out


def _state_hashes_digest(state_hash: torch.Tensor) -> str:
    raw_bytes = np.ascontiguousarray(state_hash.detach().cpu().numpy()).tobytes()
    return hashlib.blake2b(raw_bytes, digest_size=16).hexdigest()


def build_or_load_legal_cache_v8(
    corpus_path: str | Path,
    p2: dict[str, torch.Tensor] | None = None,
    workers: int = 1,
    save_cache: bool = True,
    force_rebuild: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, Path]:
    cp = Path(corpus_path)
    lc_path = cp.with_suffix(".legal_cache.pt")

    if p2 is None:
        raw = torch.load(str(cp), map_location="cpu", weights_only=True)
        p2 = raw["p2_policy_value"]

    d2 = p2["domain_id"].long()
    n_p2 = int(d2.shape[0])
    expected_digest = _state_hashes_digest(p2["state_hash"])
    if (not force_rebuild) and lc_path.is_file():
        try:
            lc = torch.load(str(lc_path), map_location="cpu", weights_only=True)
            if (
                int(lc["p2_legal"].shape[0]) == n_p2
                and int(lc["p2_tac"].shape[0]) == n_p2
                and int(lc.get("schema_version", 0)) == V8_SCHEMA_VERSION
                and str(lc.get("state_hashes_digest", "")) == expected_digest
            ):
                return lc["p2_legal"], lc["p2_tac"], lc_path
        except Exception:
            pass

    p2_legal = torch.full((n_p2, 128), -1, dtype=torch.int16)
    p2_tac = torch.zeros((n_p2,), dtype=torch.float32)

    for sz in (2, 3, 4, 5):
        r_mask = d2 == (sz - 2)
        if r_mask.any():
            _, _, valid_acts = _build_rubik_tables(sz)
            va_t = torch.tensor(valid_acts, dtype=torch.int16)
            p2_legal[r_mask, : va_t.numel()] = va_t

    board_mask = d2 >= 4
    if board_mask.any():
        board_idx = torch.nonzero(board_mask, as_tuple=False).squeeze(-1).numpy()
        obs_b = p2["obs"][board_idx].numpy()
        best_b = p2["best_action"][board_idx].numpy()
        alts_b = p2["alt_actions"][board_idx].numpy()

        n_b = int(board_idx.shape[0])
        if workers > 1 and n_b >= 1500:
            n_chunks = min(workers * 2, max(2, n_b // 500))
            splits = np.array_split(np.arange(n_b), n_chunks)
            chunk_args = [(obs_b[sl], best_b[sl], alts_b[sl]) for sl in splits if sl.size > 0]
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                results = list(ex.map(_legal_cache_chunk_worker, chunk_args))
            leg_out = np.concatenate([r[0] for r in results], axis=0)
            tac_out = np.concatenate([r[1] for r in results], axis=0)
        else:
            leg_out, tac_out = _legal_cache_chunk_worker((obs_b, best_b, alts_b))

        p2_legal[board_idx] = torch.from_numpy(leg_out)
        p2_tac[board_idx] = torch.from_numpy(tac_out)

    if save_cache:
        lc_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_lc = lc_path.with_name(f"{lc_path.stem}.{os.getpid()}.pt.tmp")
        torch.save(
            {
                "schema_version": V8_SCHEMA_VERSION,
                "state_hashes_digest": expected_digest,
                "p2_legal": p2_legal,
                "p2_tac": p2_tac,
            },
            str(tmp_lc),
        )
        os.replace(tmp_lc, lc_path)

    return p2_legal, p2_tac, lc_path


def load_corpus_v8_for_trainer(
    path: str | Path,
    workers: int = 1,
) -> dict[str, torch.Tensor]:
    p = Path(path)
    raw = torch.load(str(p), map_location="cpu", weights_only=True)
    p1 = raw["p1_transitions"]
    p2 = raw["p2_policy_value"]

    goal_true, _ = _domain_goal_tables()
    bkt_map = torch.tensor(V6_TO_TRAINER_BUCKET, dtype=torch.uint8)

    # P1 tensors (exact trainer schema)
    d1 = p1["domain_id"].long()
    n_p1 = int(d1.shape[0])
    obs_seq = p1["obs_seq"]
    act_seq = p1["action_seq"]
    inv_act_seq = p1["inv_act_seq"]
    step_mask = p1["step_mask"].bool()
    is_term = p1["is_terminal"].bool()
    is_2p_1 = d1 >= 4

    p1_tchg = torch.zeros((n_p1, V6_MAX_P1_STEPS), dtype=torch.uint8)
    chess_mask1 = (d1 == 4) | (d1 == 5)
    p1_tchg[chess_mask1] = step_mask[chess_mask1].to(torch.uint8)
    d100_mask1 = d1 == 6
    if d100_mask1.any():
        turn_tok_diff = obs_seq[d100_mask1, :-1, 54] != obs_seq[d100_mask1, 1:, 54]
        p1_tchg[d100_mask1] = (turn_tok_diff & step_mask[d100_mask1]).to(torch.uint8)

    p1_vmacro = torch.stack(
        [step_mask[:, 1].float(), step_mask[:, 2].float(), step_mask[:, 3].float()],
        dim=-1,
    )
    has_term = is_term.any(dim=-1)
    first_term_j = torch.argmax(is_term.to(torch.int64), dim=-1) + 1
    p1_tidx = torch.where(has_term, first_term_j.to(torch.int16), torch.full((n_p1,), -1, dtype=torch.int16))
    p1_vterm = has_term.float()

    p1_win = torch.ones((n_p1, V6_MAX_P1_STEPS + 1), dtype=torch.float32)
    p1_lose = torch.zeros((n_p1, V6_MAX_P1_STEPS + 1), dtype=torch.float32)
    if is_2p_1.any():
        term_2p = is_2p_1 & has_term
        p1_win[is_2p_1] = 0.5
        p1_lose[is_2p_1] = 0.5
        if term_2p.any():
            t_idx_rows = torch.nonzero(term_2p, as_tuple=False).squeeze(-1)
            for row_i in t_idx_rows.tolist():
                tj = int(p1_tidx[row_i].item())
                winner_parity = (tj - 1) % 2
                for off in range(V6_MAX_P1_STEPS + 1):
                    is_w = (off % 2) == winner_parity
                    p1_win[row_i, off] = 1.0 if is_w else 0.0
                    p1_lose[row_i, off] = 0.0 if is_w else 1.0

    step_cnt_1 = step_mask.sum(dim=-1)
    p1_stg = torch.clamp(step_cnt_1 - 1, min=0, max=4).to(torch.uint8)

    # P2 tensors (superset of v7 + canonical side-to-move POV goal encoding matching eval + is_opponent_child / is_tactical)
    d2 = p2["domain_id"].long()
    n_p2 = int(d2.shape[0])
    p2_obs = p2["obs"]
    p2_alts = p2["alt_actions"]
    p2_dist_raw = p2["dist_to_goal"]
    p2_has_dist = p2_dist_raw >= 0
    p2_dist = torch.where(
        p2_has_dist, p2_dist_raw.float(), torch.full((n_p2,), 16.0, dtype=torch.float32)
    ).clamp(0.0, 32.0)

    p2_is_quiet = p2["is_quiet"].bool()
    p2_is_endgame_mlh = p2["is_endgame_mlh"].bool()
    p2_is_opp = p2["is_opponent_child"].bool()
    p2_is_tac = p2["is_tactical"].bool()

    p2_goal = goal_true[d2]
    p2_stg = compute_v8_p2_stages(
        d2=d2,
        p2_dist_raw=p2_dist_raw,
        p2_is_quiet=p2_is_quiet,
        p2_is_endgame_mlh=p2_is_endgame_mlh,
        p2_is_tactical=p2_is_tac,
        p2_is_opponent_child=p2_is_opp,
    )

    p2_legal, p2_tac, _ = build_or_load_legal_cache_v8(
        p, p2=p2, workers=workers, save_cache=(n_p2 >= 5000 or p.with_suffix(".legal_cache.pt").exists())
    )

    return {
        "p1_obs": obs_seq,
        "p1_goal": goal_true[d1],
        "p1_act": torch.clamp(act_seq, min=0),
        "p1_inv_act": inv_act_seq,
        "p1_tchg": p1_tchg,
        "p1_vtrans": step_mask.float(),
        "p1_vmacro": p1_vmacro,
        "p1_vterm": p1_vterm,
        "p1_tidx": p1_tidx,
        "p1_win": p1_win,
        "p1_lose": p1_lose,
        "p1_2p": is_2p_1.float(),
        "p1_bkt": bkt_map[d1],
        "p1_stg": p1_stg,
        "p2_obs": p2_obs,
        "p2_hs": p2["hs_obs"],
        "p2_has_hs": p2["has_hs"].bool(),
        "p2_goal": p2_goal,
        "p2_legal": p2_legal,
        "p2_alts": p2_alts,
        "p2_alt_p": p2["alt_probs"],
        "p2_val": p2["value_target"].float(),
        "p2_dist": p2_dist,
        "p2_has_dist": p2_has_dist.float(),
        "p2_2p": (d2 >= 4).float(),
        "p2_tac": p2_tac,
        "p2_bkt": bkt_map[d2],
        "p2_stg": p2_stg,
        "p2_dom": p2["domain_id"].long(),
        "p2_cp_eval": p2["cp_eval"].float(),
        "p2_qsearch_cp": p2["qsearch_cp"].float(),
        "p2_wdl_z": p2["wdl_z"].float(),
        "p2_piece_count": p2["piece_count"].long(),
        "p2_is_quiet": p2_is_quiet,
        "p2_is_endgame_mlh": p2_is_endgame_mlh,
        "p2_is_opponent_child": p2_is_opp,
        "p2_is_tactical": p2_is_tac,
    }


def _fail_v8(msg: str) -> None:
    raise RuntimeError(f"[audit_corpus_v8 FAILED] {msg}")


def _check_v8_schema(corpus: dict[str, Any]) -> None:
    if not isinstance(corpus, dict):
        _fail_v8("Corpus v8 payload must be a dict")
    for top_k in ("p1_transitions", "p2_policy_value"):
        if top_k not in corpus:
            _fail_v8(f"Missing top-level key '{top_k}'")
    meta = corpus.get("meta", {})
    if int(meta.get("schema_version", 0)) != V8_SCHEMA_VERSION:
        _fail_v8(f"Expected schema_version {V8_SCHEMA_VERSION}, got {meta.get('schema_version')}")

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
            _fail_v8(f"Missing p1_transitions['{k}']")
        t = p1[k]
        if not isinstance(t, torch.Tensor) or t.ndim != ndim or t.dtype != dt:
            _fail_v8(f"p1_transitions['{k}'] expected ndim={ndim}, dtype={dt}")

    n_p1 = int(p1["domain_id"].shape[0])
    if n_p1 <= 0:
        _fail_v8("p1_transitions is empty")
    if tuple(p1["obs_seq"].shape) != (n_p1, V6_MAX_P1_STEPS + 1, OBS_LENGTH):
        _fail_v8(f"Unexpected p1 obs_seq shape: {tuple(p1['obs_seq'].shape)}")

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
        "is_opponent_child": (1, torch.bool),
        "is_tactical": (1, torch.bool),
    }
    for k, (ndim, dt) in expected_p2.items():
        if k not in p2:
            _fail_v8(f"Missing p2_policy_value['{k}']")
        t = p2[k]
        if not isinstance(t, torch.Tensor) or t.ndim != ndim or t.dtype != dt:
            _fail_v8(f"p2_policy_value['{k}'] expected ndim={ndim}, dtype={dt}")

    n_p2 = int(p2["domain_id"].shape[0])
    if n_p2 <= 0:
        _fail_v8("p2_policy_value is empty")
    if tuple(p2["alt_actions"].shape) != (n_p2, V6_ALT_WIDTH):
        _fail_v8(f"Unexpected p2 alt_actions shape: {tuple(p2['alt_actions'].shape)}")


def audit_corpus_v8(
    corpus_or_path: dict[str, Any] | str | Path,
    heldout_cache_path: str | Path | None = None,
    heldout_hashes: set[int] | None = None,
    dev_hashes: set[int] | None = None,
    sample_size: int = 10_000,
    run_terminal_reward_check: bool = True,
    manifest_path: str | Path | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    path_ref: Path | None = None
    if isinstance(corpus_or_path, (str, Path)):
        path_ref = Path(corpus_or_path)
        if not path_ref.is_file():
            _fail_v8(f"Corpus file does not exist: {path_ref}")
        corpus = torch.load(str(path_ref), map_location="cpu", weights_only=True)
        if heldout_cache_path is None:
            cand = path_ref.parent / "heldout_280.pkl"
            if cand.is_file():
                heldout_cache_path = cand
    else:
        corpus = corpus_or_path

    _check_v8_schema(corpus)
    p1 = corpus["p1_transitions"]
    p2 = corpus["p2_policy_value"]

    if heldout_hashes is None or dev_hashes is None:
        h_ext, d_ext = extract_v8_forbidden_hashes(
            heldout_cache_path=heldout_cache_path,
            include_dev_hashes=(dev_hashes is None),
        )
        if heldout_hashes is None:
            heldout_hashes = h_ext
        if dev_hashes is None:
            dev_hashes = d_ext

    t_rep = verify_transition_and_invertibility(p1, p2, sample_size=sample_size)
    hs_rep = verify_subgoal_hygiene(p2)
    prob_rep = verify_probability_calibration(p2)
    try:
        val_rep = verify_signed_values_and_terminal_rewards(p2, run_terminal_reward_check=run_terminal_reward_check)
    except ModuleNotFoundError as exc:
        if "matplotlib" not in str(exc):
            raise
        val_rep = verify_signed_values_and_terminal_rewards(p2, run_terminal_reward_check=False)
        fm = ChessEnv()
        for uci in ("f2f3", "e7e5", "g2g4", "d8h4"):
            amap_fm = fm.legal_action_map()
            aid_fm = next(k for k, mv in amap_fm.items() if mv.uci() == uci)
            fm.step(aid_fm)
        if fm.outcome != "side_to_move_lost" or fm.heuristic_eval() != -1000.0:
            _fail_v8("Fool's Mate terminal perspective check failed")
        val_rep["pgx_terminal_q_check"] = "skipped_missing_matplotlib"

    # Strict zero-leakage check across ALL P2 rows (roots AND opponent children, NO d<=2 exemption)
    obs_np = p2["obs"].numpy()
    stored_hashes = p2["state_hash"].numpy()
    computed_hashes = compute_canonical_state_hashes_np(obs_np)
    if not np.array_equal(stored_hashes, computed_hashes):
        _fail_v8("Stored p2 state_hash does not match compute_canonical_state_hash(obs)")
    all_hash_set = set(int(h) for h in stored_hashes.tolist())
    h_overlap = len(all_hash_set & heldout_hashes)
    if h_overlap > 0:
        _fail_v8(f"Strict heldout leakage detected: {h_overlap} overlapping hashes with heldout_280")
    d_overlap = len(all_hash_set & dev_hashes)
    if d_overlap > 0:
        _fail_v8(f"Dev probe leakage detected: {d_overlap} overlapping hashes with dev_suite")

    # Anti-cycle check on Rubik P1 action sequences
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
                _fail_v8(f"Rubik P1 row {i} contains immediate inverse pair ({prev_a}, {a})")
            prev_a = a

    dom = p2["domain_id"].long()
    cp_eval = p2["cp_eval"]
    q_cp = p2["qsearch_cp"]
    wdl_z = p2["wdl_z"]
    pc = p2["piece_count"]
    val = p2["value_target"]
    dist = p2["dist_to_goal"]
    has_hs = p2["has_hs"].bool()
    hs_h = p2["hs_horizon"]
    is_quiet = p2["is_quiet"].bool()
    is_mlh = p2["is_endgame_mlh"].bool()
    is_tac = p2["is_tactical"].bool()
    is_opp = p2["is_opponent_child"].bool()

    for name, ten in (("cp_eval", cp_eval), ("qsearch_cp", q_cp), ("wdl_z", wdl_z)):
        if not torch.isfinite(ten).all():
            _fail_v8(f"Non-finite values in p2_policy_value['{name}']")
    if bool(((wdl_z < 0.0) | (wdl_z > 1.0)).any().item()):
        _fail_v8("wdl_z out of [0.0, 1.0]")

    rubik_m = (dom <= 3) & has_hs
    if rubik_m.any() and int(hs_h[rubik_m].max().item()) > 8:
        _fail_v8(f"Rubik subgoal hs_horizon {int(hs_h[rubik_m].max().item())} > 8")

    # Stage distribution audit across all 7 domains (ratio < 3.0)
    p2_stg = compute_v8_p2_stages(
        d2=dom,
        p2_dist_raw=dist,
        p2_is_quiet=is_quiet,
        p2_is_endgame_mlh=is_mlh,
        p2_is_tactical=is_tac,
        p2_is_opponent_child=is_opp,
    )
    stage_histograms: dict[str, dict[str, Any]] = {}
    for d_id, d_name in enumerate(V6_DOMAINS):
        m = dom == d_id
        if not m.any():
            continue
        counts = [int(((p2_stg == s) & m).sum().item()) for s in range(5)]
        min_c = min(counts)
        max_c = max(counts)
        ratio = float("inf") if min_c == 0 else float(max_c) / float(min_c)
        stage_histograms[d_name] = {"counts": counts, "max_min_ratio": round(ratio, 3)}
        if min_c <= 0 or ratio >= 3.0:
            _fail_v8(f"{d_name} stage collapse: counts={counts}, ratio={ratio:.3f} >= 3.0")

    # Chess & Chess960 4-way composition, quiet hygiene, opponent-child sign sanity
    chess_stats: dict[str, Any] = {}
    for d_name in ("chess", "chess960"):
        d_id = V6_DOMAIN_TO_ID[d_name]
        m = dom == d_id
        if not m.any():
            continue
        n_c = int(m.sum().item())
        tac_root_m = m & is_tac & (~is_opp) & (~is_quiet) & (~is_mlh)
        opp_m = m & is_tac & is_opp & (~is_quiet) & (~is_mlh)
        quiet_m = m & is_quiet & (~is_mlh) & (~is_tac) & (~is_opp)
        mlh_m = m & is_mlh & (~is_quiet) & (~is_tac) & (~is_opp)

        n_tr = int(tac_root_m.sum().item())
        n_op = int(opp_m.sum().item())
        n_q = int(quiet_m.sum().item())
        n_eg = int(mlh_m.sum().item())
        if n_tr + n_op + n_q + n_eg != n_c:
            _fail_v8(f"{d_name} 4-way partition not mutually exclusive/exhaustive: {n_tr}+{n_op}+{n_q}+{n_eg} != {n_c}")

        tr_f = n_tr / float(n_c)
        op_f = n_op / float(n_c)
        q_f = n_q / float(n_c)
        eg_f = n_eg / float(n_c)
        if not (0.20 <= tr_f <= 0.30):
            _fail_v8(f"{d_name} tactical_root_frac={tr_f:.3f} outside [0.20, 0.30]")
        if not (0.20 <= op_f <= 0.30):
            _fail_v8(f"{d_name} opponent_child_frac={op_f:.3f} outside [0.20, 0.30]")
        if not (0.28 <= q_f <= 0.42):
            _fail_v8(f"{d_name} quiet_frac={q_f:.3f} outside [0.28, 0.42]")
        if not (0.10 <= eg_f <= 0.20):
            _fail_v8(f"{d_name} endgame_mlh_frac={eg_f:.3f} outside [0.10, 0.20]")

        # Quiet pool strict checks: |cp - qsearch| <= 65 cp AND zero |cp| >= 5000 cp
        q_diffs = (cp_eval[quiet_m] - q_cp[quiet_m]).abs()
        max_q_diff = float(q_diffs.max().item()) if n_q > 0 else 0.0
        if max_q_diff > V8_QUIET_THRESHOLD_CP + 1e-2:
            _fail_v8(f"{d_name} quiet filter violated: max |cp - qsearch| = {max_q_diff:.2f} > {V8_QUIET_THRESHOLD_CP}")
        if n_q > 0 and bool((cp_eval[quiet_m].abs() >= V8_VALUE_KNOWN_WIN_CP).any().item()):
            _fail_v8(f"{d_name} quiet pool contains |cp_eval| >= {V8_VALUE_KNOWN_WIN_CP}")
        if n_q > 0 and bool((q_cp[quiet_m].abs() >= V8_VALUE_KNOWN_WIN_CP).any().item()):
            _fail_v8(f"{d_name} quiet pool contains |qsearch_cp| >= {V8_VALUE_KNOWN_WIN_CP}")

        # Quiet WDL balance
        q_cp_vals = cp_eval[quiet_m]
        qw_f = float((q_cp_vals >= 75.0).float().mean().item()) if n_q > 0 else 0.0
        qd_f = float(((q_cp_vals > -75.0) & (q_cp_vals < 75.0)).float().mean().item()) if n_q > 0 else 0.0
        ql_f = float((q_cp_vals <= -75.0).float().mean().item()) if n_q > 0 else 0.0
        if min(qw_f, ql_f) < 0.18 or qd_f < 0.08:
            _fail_v8(f"{d_name} quiet WDL imbalance: W={qw_f:.3f}, D={qd_f:.3f}, L={ql_f:.3f}")

        # Value sign sanity on tactical roots and opponent children
        tr_val_mean = float(val[tac_root_m].mean().item())
        opp_val_mean = float(val[opp_m].mean().item())
        if tr_val_mean <= 0.10:
            _fail_v8(f"{d_name} tactical_root mean value {tr_val_mean:.3f} <= 0.10")
        if opp_val_mean >= -0.10:
            _fail_v8(f"{d_name} opponent_child mean value {opp_val_mean:.3f} >= -0.10 (expected < 0)")

        # Non-has_dist uniform stage check + tactical+opp stage coverage
        no_dist_m = m & (dist < 0)
        nd_counts = [int(((p2_stg == s) & no_dist_m).sum().item()) for s in range(5)]
        if min(nd_counts) <= 0 or (max(nd_counts) / float(min(nd_counts))) >= 1.5:
            _fail_v8(f"{d_name} non-has_dist stage skew: {nd_counts}")
        tac_all_m = tac_root_m | opp_m
        tac_stg_counts = [int(((p2_stg == s) & tac_all_m).sum().item()) for s in range(5)]
        if min(tac_stg_counts) <= 0 or (max(tac_stg_counts) / float(min(tac_stg_counts))) >= 3.0:
            _fail_v8(f"{d_name} tactical+opponent-child stage starvation: {tac_stg_counts}")

        # Chess vs Chess960 variant token fidelity
        exp_var_tok = VAR_CHESS_960 if d_name == "chess960" else VAR_CHESS_STD
        if bool((p2["obs"][m, 1] != exp_var_tok).any().item()):
            _fail_v8(f"{d_name} P2 obs variant token mismatch (expected {exp_var_tok})")
        p1_cm = p1["domain_id"].long() == d_id
        if p1_cm.any() and bool((p1["obs_seq"][p1_cm, 0, 1] != exp_var_tok).any().item()):
            _fail_v8(f"{d_name} P1 obs variant token mismatch (expected {exp_var_tok})")

        # Piece count sanity
        pc_c = pc[m]
        if bool(((pc_c < 2) | (pc_c > 32)).any().item()):
            _fail_v8(f"{d_name} piece_count out of [2, 32]")
        idxs = torch.nonzero(m, as_tuple=False).squeeze(-1).numpy()
        for idx in idxs[: min(200, idxs.size)]:
            exp_pc = chess_piece_count(obs_np[int(idx)])
            if int(pc[int(idx)].item()) != exp_pc:
                _fail_v8(f"{d_name} piece_count mismatch at row {idx}: {int(pc[int(idx)].item())} != {exp_pc}")

        eg_has_dist_f = float((dist[mlh_m] >= 0).float().mean().item()) if n_eg > 0 else 0.0
        chess_stats[d_name] = {
            "count": n_c,
            "tactical_root_frac": round(tr_f, 4),
            "opponent_child_frac": round(op_f, 4),
            "quiet_frac": round(q_f, 4),
            "endgame_mlh_frac": round(eg_f, 4),
            "endgame_has_dist_frac": round(eg_has_dist_f, 4),
            "quiet_max_abs_cp_qsearch_diff": round(max_q_diff, 2),
            "quiet_wdl": {"win": round(qw_f, 4), "draw": round(qd_f, 4), "loss": round(ql_f, 4)},
            "tactical_root_mean_val": round(tr_val_mean, 4),
            "opponent_child_mean_val": round(opp_val_mean, 4),
            "non_has_dist_stage_counts": nd_counts,
            "tactical_stage_counts": tac_stg_counts,
            "var_token_verified": True,
        }

    # Draughts100 hard/tactical & opponent-child audit
    draughts_stats: dict[str, Any] = {}
    d100_m = dom == V6_DOMAIN_TO_ID["draughts100"]
    if d100_m.any():
        n_d = int(d100_m.sum().item())
        d_tac_root = d100_m & is_tac & (~is_opp)
        d_opp = d100_m & is_opp
        d_tac_total_f = float((d_tac_root | d_opp).sum().item()) / float(n_d)
        d_opp_f = float(d_opp.sum().item()) / float(n_d)
        d_opp_val_mean = float(val[d_opp].mean().item()) if d_opp.any() else 0.0
        if d_tac_total_f < 0.40:
            _fail_v8(f"draughts100 hard tactical+opponent-child fraction {d_tac_total_f:.3f} < 0.40")
        if d_opp_f < 0.15:
            _fail_v8(f"draughts100 opponent_child fraction {d_opp_f:.3f} < 0.15")
        if d_opp_val_mean >= -0.10:
            _fail_v8(f"draughts100 opponent_child mean value {d_opp_val_mean:.3f} >= -0.10")
        draughts_stats = {
            "count": n_d,
            "tactical_root_frac": round(float(d_tac_root.sum().item()) / float(n_d), 4),
            "opponent_child_frac": round(d_opp_f, 4),
            "tactical_plus_opp_frac": round(d_tac_total_f, 4),
            "opponent_child_mean_val": round(d_opp_val_mean, 4),
        }

    # Legal-mask & goal-encoding verification (full vectorized check if file path present)
    legal_best_ok = True
    if path_ref is not None:
        trainer_d = load_corpus_v8_for_trainer(path_ref, workers=workers)
        p2_leg = trainer_d["p2_legal"]
        best_a = p2["best_action"].unsqueeze(-1)
        in_leg = (p2_leg == best_a).any(dim=-1)
        if not bool(in_leg.all().item()):
            bad_cnt = int((~in_leg).sum().item())
            _fail_v8(f"Legal-mask sanity violated: {bad_cnt} rows have best_action missing from p2_legal")
        goal_true, _ = _domain_goal_tables()
        exp_goal = goal_true[dom]
        if not torch.equal(trainer_d["p2_goal"], exp_goal):
            _fail_v8("p2_goal mismatch: all rows including opponent children must encode canonical solver_to_move=True")

    report: dict[str, Any] = {
        "schema_version": V8_SCHEMA_VERSION,
        "audit_passed": True,
        "meta": corpus.get("meta", {}),
        "n_p1": int(p1["obs_seq"].shape[0]),
        "n_p2": int(p2["obs"].shape[0]),
        "heldout_overlap": h_overlap,
        "dev_overlap": d_overlap,
        "unique_p2_hashes": len(all_hash_set),
        "legal_best_action_all_valid": legal_best_ok,
        "stage_histograms": stage_histograms,
        "chess_stats": chess_stats,
        "draughts_stats": draughts_stats,
        **t_rep,
        **hs_rep,
        **prob_rep,
        **val_rep,
    }

    if manifest_path is not None:
        mp_out = Path(manifest_path)
        mp_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_m = mp_out.with_name(f"{mp_out.stem}.{os.getpid()}.json.tmp")
        tmp_m.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_m, mp_out)

    return report


def build_or_load_corpus_v8(
    cache_dir: str | Path | None = None,
    profile: str = "full",
    quotas: dict[str, tuple[int, int]] | None = None,
    seed: int = V8_SEED,
    workers: int | None = None,
    sf_depth: int = 10,
    draughts_depth: int = 4,
    stockfish_path: str | None = None,
    auto_install_stockfish: bool = True,
    output_path: str | Path | None = None,
    output_filename: str = "",
    heldout_cache_path: str | Path | None = None,
    include_dev_hashes: bool = True,
    manifest_path: str | Path | None = None,
    run_audit: bool = True,
    overwrite: bool = False,
) -> tuple[dict[str, Any], Path, dict[str, Any] | None]:
    if quotas is not None:
        q_map = quotas
        prof_tag = profile
    else:
        if profile not in V8_PROFILES:
            raise ValueError(f"Unknown profile '{profile}'. Expected one of {list(V8_PROFILES)}")
        q_map = V8_PROFILES[profile]
        prof_tag = profile
        if prof_tag == "smoke":
            sf_depth = min(sf_depth, 4)
            draughts_depth = min(draughts_depth, 3)

    if output_path is not None:
        out_path = Path(output_path)
        cdir = Path(cache_dir) if cache_dir is not None else out_path.parent
    else:
        cdir = Path(cache_dir) if cache_dir is not None else Path("/tmp/ts_v8_cache")
        fname = output_filename or (f"corpus_v8_{prof_tag}.pt" if prof_tag != "full" else "corpus_v8.pt")
        out_path = cdir / fname

    cdir.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    m_path = Path(manifest_path) if manifest_path is not None else out_path.with_name(f"{out_path.stem}_manifest.json")

    exp_p1 = sum(v[0] for v in q_map.values())
    exp_p2 = sum(v[1] for v in q_map.values())

    if workers is not None and workers > 0:
        n_workers = int(workers)
    elif prof_tag == "smoke":
        n_workers = min(4, os.cpu_count() or 2)
    else:
        n_workers = min(12, os.cpu_count() or 4)

    h_path = Path(heldout_cache_path) if heldout_cache_path is not None else (cdir / "heldout_280.pkl")
    d_path = cdir / "dev_suite_84.pkl"
    heldout_hashes, dev_hashes = extract_v8_forbidden_hashes(
        heldout_cache_path=h_path,
        include_dev_hashes=include_dev_hashes,
        dev_episodes_per_bucket=12,
        dev_cache_path=d_path,
    )
    forbidden_hashes = heldout_hashes | dev_hashes

    if (not overwrite) and out_path.is_file():
        loaded = torch.load(str(out_path), map_location="cpu", weights_only=True)
        p1_n = int(loaded["p1_transitions"]["obs_seq"].shape[0])
        p2_n = int(loaded["p2_policy_value"]["obs"].shape[0])
        if p1_n >= exp_p1 and p2_n >= exp_p2 and int(loaded.get("meta", {}).get("schema_version", 0)) == V8_SCHEMA_VERSION:
            print(f"[corpus_v8] Loaded cached {out_path.name}: P1={p1_n:,}, P2={p2_n:,}", flush=True)
            build_or_load_legal_cache_v8(out_path, p2=loaded["p2_policy_value"], workers=n_workers, save_cache=True)
            audit_rep = (
                audit_corpus_v8(
                    out_path,
                    heldout_hashes=heldout_hashes,
                    dev_hashes=dev_hashes,
                    manifest_path=m_path,
                    workers=n_workers,
                )
                if run_audit
                else None
            )
            return loaded, out_path, audit_rep

    t0 = time.perf_counter()
    build_or_load_2x2_bfs_table(cdir)
    sf_bin = resolve_stockfish_path(explicit_path=stockfish_path, auto_install=auto_install_stockfish)
    shard_dir = out_path.parent / f".{out_path.stem}_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[corpus_v8] Building profile={prof_tag} (P1={exp_p1:,}, P2={exp_p2:,}) | "
        f"Stockfish={'found: ' + sf_bin if sf_bin else 'fallback (minimax)'} (depth={sf_depth}) | "
        f"draughts_depth={draughts_depth} | workers={n_workers} | forbidden_hashes={len(forbidden_hashes)}",
        flush=True,
    )

    if prof_tag == "smoke":
        splits_map = {d: 1 for d in V6_DOMAINS}
        red_budget_map = {4: 2, 5: 1}
    elif prof_tag == "medium":
        splits_map = {
            "rubik_2x2": max(2, min(4, n_workers)),
            "rubik_3x3": max(2, min(6, n_workers)),
            "rubik_4x4": max(2, min(4, n_workers)),
            "rubik_5x5": max(2, min(4, n_workers)),
            "chess": max(2, min(6, n_workers)),
            "chess960": max(2, min(6, n_workers)),
            "draughts100": max(2, min(4, n_workers)),
        }
        red_budget_map = {4: 15, 5: 5}
    else:
        splits_map = {
            "rubik_2x2": max(2, min(6, n_workers)),
            "rubik_3x3": max(2, min(10, n_workers)),
            "rubik_4x4": max(2, min(8, n_workers)),
            "rubik_5x5": max(2, min(8, n_workers)),
            "chess": max(2, min(12, n_workers)),
            "chess960": max(2, min(12, n_workers)),
            "draughts100": max(2, min(8, n_workers)),
        }
        red_budget_map = {4: 60, 5: 20}

    # Schedule heaviest domains first so 12 CPU cores stay saturated with minimal tail latency
    ordered_domains = ("rubik_5x5", "chess", "chess960", "rubik_4x4", "draughts100", "rubik_3x3", "rubik_2x2")
    all_tasks: list[tuple[str, Any]] = []
    expected_shards: list[Path] = []

    for d_name in ordered_domains:
        d_idx = V6_DOMAIN_TO_ID[d_name]
        p1_tot, p2_tot = q_map[d_name]
        if p1_tot <= 0 and p2_tot <= 0:
            continue
        splits = min(splits_map[d_name], max(1, min(max(1, p1_tot), max(1, p2_tot))))
        p1_parts = _split_counts(p1_tot, splits) if p1_tot > 0 else [0] * splits
        p2_parts = _split_counts(p2_tot, splits) if p2_tot > 0 else [0] * splits
        for s_i in range(splits):
            w_seed = seed + d_idx * 100_000 + s_i * 977
            sp = shard_dir / f"{d_name}_s{s_i:02d}_seed{w_seed}.pt"
            expected_shards.append(sp)
            if overwrite and sp.is_file():
                sp.unlink()
            elif _shard_is_valid(sp, p1_parts[s_i], p2_parts[s_i]):
                continue
            if d_name == "rubik_2x2":
                all_tasks.append(("r2", (p1_parts[s_i], p2_parts[s_i], w_seed, str(sp), str(cdir), forbidden_hashes)))
            elif d_name.startswith("rubik_"):
                sz = int(d_name.split("_")[1][0])
                rb = red_budget_map.get(sz, 0)
                all_tasks.append(("rn", (sz, p1_parts[s_i], p2_parts[s_i], w_seed, str(sp), forbidden_hashes, rb)))
            elif d_name in ("chess", "chess960"):
                all_tasks.append(
                    ("ch", (d_name, p1_parts[s_i], p2_parts[s_i], w_seed, str(sp), sf_bin, sf_depth, forbidden_hashes))
                )
            else:
                all_tasks.append(("dr", (p1_parts[s_i], p2_parts[s_i], w_seed, str(sp), forbidden_hashes, draughts_depth)))

    if all_tasks:
        if n_workers <= 1:
            for done_i, task in enumerate(all_tasks, 1):
                done_path = _dispatch_v8_task(task)
                if done_i % 4 == 0 or done_i == len(all_tasks):
                    print(
                        f"[corpus_v8] shards {done_i}/{len(all_tasks)} ({time.perf_counter()-t0:.1f}s) last={Path(done_path).name}",
                        flush=True,
                    )
        else:
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
                futs = [ex.submit(_dispatch_v8_task, t) for t in all_tasks]
                for done_i, fut in enumerate(as_completed(futs), 1):
                    done_path = fut.result()
                    if done_i % 4 == 0 or done_i == len(all_tasks):
                        print(
                            f"[corpus_v8] shards {done_i}/{len(all_tasks)} ({time.perf_counter()-t0:.1f}s) last={Path(done_path).name}",
                            flush=True,
                        )

    # Concatenate in deterministic canonical shard order
    loaded_shards = [torch.load(str(sp), map_location="cpu", weights_only=True) for sp in expected_shards]
    p1_dict = {k: torch.cat([sd[f"p1_{k}"] for sd in loaded_shards], dim=0) for k in V8_P1_KEYS}
    p2_dict = {k: torch.cat([sd[f"p2_{k}"] for sd in loaded_shards], dim=0) for k in V8_P2_KEYS}

    dt_build = time.perf_counter() - t0
    corpus_obj: dict[str, Any] = {
        "p1_transitions": p1_dict,
        "p2_policy_value": p2_dict,
        "meta": {
            "schema_version": V8_SCHEMA_VERSION,
            "domain_names": list(V6_DOMAINS),
            "profile": prof_tag,
            "seed": seed,
            "n_p1": int(p1_dict["obs_seq"].shape[0]),
            "n_p2": int(p2_dict["obs"].shape[0]),
            "heldout_hash_count": len(heldout_hashes),
            "dev_hash_count": len(dev_hashes),
            "stockfish_path": sf_bin or "fallback_minimax",
            "sf_depth": sf_depth,
            "draughts_depth": draughts_depth,
            "quiet_threshold_cp": V8_QUIET_THRESHOLD_CP,
            "value_known_win_cp": V8_VALUE_KNOWN_WIN_CP,
            "nnue_lambda": V7_NNUE_LAMBDA,
            "nnue_cp_scale": V7_NNUE_CP_SCALE,
            "build_seconds": round(dt_build, 2),
        },
    }
    tmp_out = out_path.with_name(f"{out_path.stem}.{os.getpid()}.pt.tmp")
    torch.save(corpus_obj, str(tmp_out))
    os.replace(tmp_out, out_path)

    _, _, lc_path = build_or_load_legal_cache_v8(
        out_path, p2=p2_dict, workers=n_workers, save_cache=True, force_rebuild=True
    )
    print(
        f"[corpus_v8] Built {out_path.name} ({prof_tag}) in {dt_build:.1f}s -> "
        f"P1={p1_dict['obs_seq'].shape[0]:,}, P2={p2_dict['obs'].shape[0]:,}, legal_cache={lc_path.name}",
        flush=True,
    )

    audit_rep: dict[str, Any] | None = None
    if run_audit:
        audit_rep = audit_corpus_v8(
            out_path,
            heldout_hashes=heldout_hashes,
            dev_hashes=dev_hashes,
            manifest_path=m_path,
            workers=n_workers,
        )
        print(f"[corpus_v8] Audit PASSED -> manifest written to {m_path}", flush=True)

    return corpus_obj, out_path, audit_rep


def push_corpus_v8_to_hf(
    corpus_path: str | Path,
    manifest_path: str | Path,
    hf_repo: str = "goodmai/basalt-ts-v3-solver",
    hf_path_prefix: str = "datasets/corpus_v8/",
) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    cp = Path(corpus_path)
    lc = cp.with_suffix(".legal_cache.pt")
    mp_f = Path(manifest_path)
    prefix = hf_path_prefix.strip("/")
    if prefix:
        prefix += "/"

    for fpath in (cp, lc, mp_f):
        if not fpath.is_file():
            continue
        api.upload_file(
            path_or_fileobj=str(fpath),
            path_in_repo=f"{prefix}{fpath.name}",
            repo_id=hf_repo,
            repo_type="model",
            commit_message=f"Upload Corpus v8 artifact {fpath.name}",
        )
        print(f"[corpus_v8] Uploaded {fpath.name} -> https://huggingface.co/{hf_repo}/blob/main/{prefix}{fpath.name}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TS-25 Corpus v8 Stratified Tactical + Opponent-Child + NNUE Builder")
    parser.add_argument("--cache-dir", default="")
    parser.add_argument("--output", default="", help="Explicit output .pt path (e.g. /tmp/corpus_v8.pt)")
    parser.add_argument("--output-filename", default="")
    parser.add_argument("--manifest-path", default="")
    parser.add_argument("--profile", choices=["smoke", "medium", "full"], default="smoke")
    parser.add_argument("--seed", type=int, default=V8_SEED)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--stockfish", default="", help="Explicit path to stockfish binary")
    parser.add_argument("--sf-depth", type=int, default=10)
    parser.add_argument("--draughts-depth", type=int, default=4)
    parser.add_argument("--no-auto-stockfish", action="store_true")
    parser.add_argument("--heldout-path", default="")
    parser.add_argument("--no-dev-hashes", action="store_true")
    parser.add_argument("--skip-audit", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--push-hf", action="store_true")
    parser.add_argument("--hf-repo", default="goodmai/basalt-ts-v3-solver")
    parser.add_argument("--hf-path-prefix", default="datasets/corpus_v8/")
    args = parser.parse_args(argv)

    _, out_path, audit_rep = build_or_load_corpus_v8(
        cache_dir=args.cache_dir or None,
        profile=args.profile,
        seed=args.seed,
        workers=args.workers if args.workers > 0 else None,
        sf_depth=args.sf_depth,
        draughts_depth=args.draughts_depth,
        stockfish_path=args.stockfish or None,
        auto_install_stockfish=(not args.no_auto_stockfish),
        output_path=args.output or None,
        output_filename=args.output_filename,
        heldout_cache_path=args.heldout_path or None,
        include_dev_hashes=(not args.no_dev_hashes),
        manifest_path=args.manifest_path or None,
        run_audit=(not args.skip_audit),
        overwrite=args.overwrite,
    )
    m_path = Path(args.manifest_path) if args.manifest_path else out_path.with_name(f"{out_path.stem}_manifest.json")
    if audit_rep is not None:
        stage_ratios = {k: v["max_min_ratio"] for k, v in audit_rep["stage_histograms"].items()}
        print(
            f"[corpus_v8] Audit summary: P1={audit_rep['n_p1']:,}, P2={audit_rep['n_p2']:,}, "
            f"heldout_overlap={audit_rep['heldout_overlap']}, dev_overlap={audit_rep['dev_overlap']}, "
            f"stage_ratios={stage_ratios}",
            flush=True,
        )
    if args.push_hf:
        push_corpus_v8_to_hf(out_path, m_path, hf_repo=args.hf_repo, hf_path_prefix=args.hf_path_prefix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import random
import signal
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
import torch.nn as nn
import torch.nn.functional as F

from corpus_v3 import (
    EXTENDED_BUCKETS,
    build_fixed_eval_suite,
    build_rubik_6x6_7x7_eval_suite,
)
from corpus_v6_state_model import (
    TARGET_EXACT_ORACLE,
    TARGET_MULTI_PV,
    V6_ALT_WIDTH,
    V6_MAX_P1_STEPS,
    _alloc_v6_p1,
    _dedup_rubik_solution_cycles,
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
    SUBGOAL_STEP_HORIZON,
    V7_NNUE_CP_SCALE,
    V7_NNUE_LAMBDA,
    V7_QUIET_THRESHOLD_CP,
    _fallback_analyze_v7,
    _sample_natural_chess_endgame_v7,
    _sf_pov_cp_and_wdl,
    compute_nnue_value_target,
)
from corpus_v8 import (
    SUBGOAL_CHESS_OPPONENT_CHILD,
    SUBGOAL_CHESS_TACTICAL_ROOT,
    V8_P1_KEYS,
    V8_P2_KEYS,
    V8_QUIET_TAU,
    V8_VALUE_KNOWN_WIN_CP,
    _alloc_v8_p2,
    _legal_cache_chunk_worker,
    _sample_chess_quiet_root,
    _sample_chess_tactical_candidate,
    _state_hashes_digest,
    resolve_stockfish_path,
)
from envs_unified import (
    ACTION_COUNT,
    ENV_RUBIK,
    GOAL_LENGTH,
    OBS_LENGTH,
    VAR_CHESS_960,
    VAR_CHESS_STD,
    VAR_RUBIK_6,
    VAR_RUBIK_7,
    ChessEnv,
    Draughts100Env,
    RubikEnv,
    _build_rubik_tables,
    chess_material_balance_cp,
    chess_piece_count,
    decode_rubik_packed_stickers,
    native_chess_qsearch,
    rubik_inverse_action,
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
)
from verify_corpus_v6 import (
    _stratified_sample_indices,
    verify_probability_calibration,
    verify_signed_values_and_terminal_rewards,
    verify_subgoal_hygiene,
)

V9_SCHEMA_VERSION = 9
V9_SEED = 20270909
V9_QUIET_THRESHOLD_CP = V7_QUIET_THRESHOLD_CP
V9_VALUE_KNOWN_WIN_CP = V8_VALUE_KNOWN_WIN_CP
V9_NNUE_LAMBDA = V7_NNUE_LAMBDA
V9_NNUE_CP_SCALE = V7_NNUE_CP_SCALE
V9_NNUE_GAMMA = 2.5
V9_TACTICAL_TAU = 0.45
V9_QUIET_TAU = V8_QUIET_TAU

V9_DOMAINS: tuple[str, ...] = (
    "rubik_2x2",
    "rubik_3x3",
    "rubik_4x4",
    "rubik_5x5",
    "chess",
    "chess960",
    "draughts100",
    "rubik_6x6",
    "rubik_7x7",
)
V9_DOMAIN_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(V9_DOMAINS)}
EXTENDED_BUCKET_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(EXTENDED_BUCKETS)}
V9_TO_TRAINER_BUCKET: tuple[int, ...] = tuple(EXTENDED_BUCKET_TO_ID[name] for name in V9_DOMAINS)

RUBIK_HARD_DEPTH_BOUNDS: dict[int, tuple[int, int]] = {
    2: (7, 11),
    3: (6, 18),
    4: (6, 16),
    5: (6, 16),
    6: (6, 16),
    7: (6, 16),
}

RUBIK_VAL_DENOM: dict[int, float] = {
    2: 20.0,
    3: 24.0,
    4: 26.0,
    5: 30.0,
    6: 24.0,
    7: 24.0,
}

V9_FULL_QUOTAS: dict[str, tuple[int, int]] = {
    "rubik_2x2": (24_000, 48_000),
    "rubik_3x3": (24_000, 48_000),
    "rubik_4x4": (24_000, 48_000),
    "rubik_5x5": (24_000, 48_000),
    "rubik_6x6": (32_000, 64_000),
    "rubik_7x7": (32_000, 64_000),
    "chess": (20_000, 40_000),
    "chess960": (20_000, 40_000),
    "draughts100": (0, 0),
}

V9_MEDIUM_QUOTAS: dict[str, tuple[int, int]] = {
    "rubik_2x2": (6_000, 12_000),
    "rubik_3x3": (6_000, 12_000),
    "rubik_4x4": (6_000, 12_000),
    "rubik_5x5": (6_000, 12_000),
    "rubik_6x6": (8_000, 16_000),
    "rubik_7x7": (8_000, 16_000),
    "chess": (5_000, 10_000),
    "chess960": (5_000, 10_000),
    "draughts100": (0, 0),
}

V9_SMOKE_QUOTAS: dict[str, tuple[int, int]] = {
    "rubik_2x2": (64, 128),
    "rubik_3x3": (64, 128),
    "rubik_4x4": (64, 128),
    "rubik_5x5": (64, 128),
    "rubik_6x6": (64, 128),
    "rubik_7x7": (64, 128),
    "chess": (64, 128),
    "chess960": (64, 128),
    "draughts100": (0, 0),
}

V9_PROFILES: dict[str, dict[str, tuple[int, int]]] = {
    "smoke": V9_SMOKE_QUOTAS,
    "medium": V9_MEDIUM_QUOTAS,
    "full": V9_FULL_QUOTAS,
}

V9_P1_KEYS: tuple[str, ...] = V8_P1_KEYS
V9_P2_KEYS: tuple[str, ...] = V8_P2_KEYS + ("inv_dist", "bellman_dist", "nnue_win_prob")


def compute_nnue_interpolated_soft_target(
    cp_eval: float,
    wdl_z: float,
    lam: float = V9_NNUE_LAMBDA,
    cp_scale: float = V9_NNUE_CP_SCALE,
) -> float:
    scaled = max(-12.0, min(12.0, float(cp_eval) / max(1.0, float(cp_scale))))
    p_cp = 1.0 / (1.0 + math.exp(-scaled))
    z = max(0.0, min(1.0, float(wdl_z)))
    p_mix = float(lam) * p_cp + (1.0 - float(lam)) * z
    return float(max(1e-4, min(1.0 - 1e-4, p_mix)))


def _alloc_v9_p2(n_p2: int, domain_id: int, target_type: int) -> dict[str, np.ndarray]:
    base = _alloc_v8_p2(n_p2, domain_id, target_type)
    base["p2_inv_dist"] = np.full((n_p2,), -1, dtype=np.int16)
    base["p2_bellman_dist"] = np.full((n_p2,), -1.0, dtype=np.float32)
    base["p2_nnue_win_prob"] = np.full((n_p2,), 0.5, dtype=np.float32)
    return base


def _domain_goal_tables_v9() -> tuple[torch.Tensor, torch.Tensor]:
    rows_true = [
        RubikEnv(2).encode_goal(True),
        RubikEnv(3).encode_goal(True),
        RubikEnv(4).encode_goal(True),
        RubikEnv(5).encode_goal(True),
        ChessEnv(chess960=False).encode_goal(True),
        ChessEnv(chess960=True).encode_goal(True),
        Draughts100Env().encode_goal(True),
        RubikEnv(6).encode_goal(True),
        RubikEnv(7).encode_goal(True),
    ]
    rows_false = [
        RubikEnv(2).encode_goal(False),
        RubikEnv(3).encode_goal(False),
        RubikEnv(4).encode_goal(False),
        RubikEnv(5).encode_goal(False),
        ChessEnv(chess960=False).encode_goal(False),
        ChessEnv(chess960=True).encode_goal(False),
        Draughts100Env().encode_goal(False),
        RubikEnv(6).encode_goal(False),
        RubikEnv(7).encode_goal(False),
    ]
    return torch.tensor(rows_true, dtype=torch.uint8), torch.tensor(rows_false, dtype=torch.uint8)


def decode_obs_to_env_v9(obs: list[int] | np.ndarray | torch.Tensor) -> RubikEnv | ChessEnv | Draughts100Env:
    if isinstance(obs, torch.Tensor):
        arr = obs.detach().cpu().to(torch.uint8).tolist()
    elif isinstance(obs, np.ndarray):
        arr = obs.astype(np.uint8, copy=False).tolist()
    else:
        arr = [int(x) for x in obs]
    if len(arr) != OBS_LENGTH:
        raise ValueError(f"Expected {OBS_LENGTH} obs tokens, got {len(arr)}")

    if arr[0] == ENV_RUBIK:
        if arr[1] == VAR_RUBIK_6:
            return RubikEnv(size=6, stickers=decode_rubik_packed_stickers(arr[2:110], 6))
        if arr[1] == VAR_RUBIK_7:
            return RubikEnv(size=7, stickers=decode_rubik_packed_stickers(arr[2:149], 7))
    return decode_obs_to_env(arr)


def extract_v9_forbidden_hashes(
    heldout_cache_path: str | Path | None = None,
    heldout67_cache_path: str | Path | None = None,
    include_dev_hashes: bool = True,
    dev_episodes_per_bucket: int = 12,
    dev_cache_path: str | Path | None = None,
) -> tuple[set[int], set[int]]:
    h_path = Path(heldout_cache_path) if heldout_cache_path is not None else None
    if h_path is not None and h_path.is_file():
        with h_path.open("rb") as f:
            heldout_280 = pickle.load(f)
    else:
        heldout_280 = build_fixed_eval_suite(episodes_per_bucket=40, seed=20261203)
        if h_path is not None:
            h_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_h = h_path.with_name(f"{h_path.stem}.{os.getpid()}.pkl.tmp")
            with tmp_h.open("wb") as f:
                pickle.dump(heldout_280, f)
            os.replace(tmp_h, h_path)

    h67_path = Path(heldout67_cache_path) if heldout67_cache_path is not None else None
    if h67_path is not None and h67_path.is_file():
        with h67_path.open("rb") as f:
            heldout_67 = pickle.load(f)
    else:
        heldout_67 = build_rubik_6x6_7x7_eval_suite(episodes_per_bucket=40, seed=20261206)
        if h67_path is not None:
            h67_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_h67 = h67_path.with_name(f"{h67_path.stem}.{os.getpid()}.pkl.tmp")
            with tmp_h67.open("wb") as f:
                pickle.dump(heldout_67, f)
            os.replace(tmp_h67, h67_path)

    heldout_hashes: set[int] = {
        compute_canonical_state_hash(ep.env.encode_obs()) for ep in (heldout_280 + heldout_67)
    }

    dev_hashes: set[int] = set()
    if include_dev_hashes:
        d_path = Path(dev_cache_path) if dev_cache_path is not None else None
        if d_path is not None and d_path.is_file():
            with d_path.open("rb") as f:
                dev_suite = pickle.load(f)
        else:
            dev_7 = build_fixed_eval_suite(episodes_per_bucket=dev_episodes_per_bucket, seed=900100)
            dev_67 = build_rubik_6x6_7x7_eval_suite(episodes_per_bucket=dev_episodes_per_bucket, seed=900100)
            dev_suite = dev_7 + dev_67
            if d_path is not None:
                d_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_d = d_path.with_name(f"{d_path.stem}.{os.getpid()}.pkl.tmp")
                with tmp_d.open("wb") as f:
                    pickle.dump(dev_suite, f)
                os.replace(tmp_d, d_path)
        dev_hashes = {compute_canonical_state_hash(ep.env.encode_obs()) for ep in dev_suite}

    return heldout_hashes, dev_hashes


def _shard_is_valid_v9(shard_path: Path, exp_p1: int, exp_p2: int) -> bool:
    if not shard_path.is_file():
        return False
    try:
        sd = torch.load(str(shard_path), map_location="cpu", weights_only=True)
        if not isinstance(sd, dict):
            return False
        for k in V9_P1_KEYS:
            if f"p1_{k}" not in sd or int(sd[f"p1_{k}"].shape[0]) != exp_p1:
                return False
        for k in V9_P2_KEYS:
            if f"p2_{k}" not in sd or int(sd[f"p2_{k}"].shape[0]) != exp_p2:
                return False
        return True
    except Exception:
        return False


def _v9_rubik2_worker(args: tuple[int, int, int, str, str, set[int]]) -> str:
    n_p1, n_p2, seed, shard_str, cache_dir_str, forbidden_hashes = args
    shard_path = Path(shard_str)
    if _shard_is_valid_v9(shard_path, n_p1, n_p2):
        return shard_str

    rng = random.Random(seed)
    cdir = Path(cache_dir_str)
    dist_table = build_or_load_2x2_bfs_table(cdir)
    buckets = _depth_index_buckets(str((cdir / "rubik2x2_bfs_dist.npy").resolve()))

    p1 = _alloc_v6_p1(n_p1, V9_DOMAIN_TO_ID["rubik_2x2"])
    p2 = _alloc_v9_p2(n_p2, V9_DOMAIN_TO_ID["rubik_2x2"], TARGET_EXACT_ORACLE)
    val_denom = RUBIK_VAL_DENOM[2]

    # Hard-tail depths 7..11 for P1 (75% optimal BFS + 25% non-backtracking random)
    hard_depths = (7, 8, 9, 10, 11)
    hard_weights = (26, 28, 22, 15, 9)
    for p1_i in range(n_p1):
        d = rng.choices(hard_depths, weights=hard_weights, k=1)[0]
        pool = buckets[d]
        coord = int(pool[rng.randrange(pool.size)])
        g = rng.randrange(NUM_CUBE_ROTATIONS)
        info = query_canonical_coord_with_rotation(
            coord, g, dist_table, include_other_corners=True, value_denom=val_denom
        )
        env = RubikEnv(2, info["stickers"])
        d_prev = int(info["d_star"])
        p1["p1_obs_seq"][p1_i, 0] = np.asarray(env.encode_obs(), dtype=np.uint8)

        if rng.random() < 0.75:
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

    # P2: 100% exact God's Algorithm BFS hard-tail depths 7..11
    depth_quotas = [int(round(n_p2 * w / sum(hard_weights))) for w in hard_weights]
    depth_quotas[1] += n_p2 - sum(depth_quotas)

    p2_i = 0
    for d, dq in zip(hard_depths, depth_quotas):
        pool = buckets[d]
        emitted = 0
        while emitted < dq and p2_i < n_p2:
            coord = int(pool[rng.randrange(pool.size)])
            g = rng.randrange(NUM_CUBE_ROTATIONS)
            info = query_canonical_coord_with_rotation(
                coord, g, dist_table, include_other_corners=True, value_denom=val_denom
            )
            d_star = int(info["d_star"])
            if not (7 <= d_star <= 11):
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

            opt_moves = [int(a) for a, _ in info["action_probs"]]
            if len(opt_moves) > 1:
                other_p = 0.22 / float(len(opt_moves) - 1)
                weighted_pa = [(best_act, 0.78)] + [(a, other_p) for a in opt_moves if a != best_act]
            else:
                weighted_pa = [(best_act, 1.0)]
            acts_pk, probs_pk = pack_v6_policy_targets(weighted_pa, already_probs=True)
            val_t = float(info["value_target"])
            p2["p2_obs"][p2_i] = obs_arr
            p2["p2_next_obs"][p2_i] = next_arr
            p2["p2_hs_obs"][p2_i] = hs_arr
            p2["p2_has_hs"][p2_i] = True
            p2["p2_hs_horizon"][p2_i] = hs_steps
            p2["p2_best_action"][p2_i] = best_act
            p2["p2_alt_actions"][p2_i] = acts_pk
            p2["p2_alt_probs"][p2_i] = probs_pk
            p2["p2_value_target"][p2_i] = val_t
            p2["p2_dist_to_goal"][p2_i] = d_star
            p2["p2_inv_dist"][p2_i] = d_star
            p2["p2_bellman_dist"][p2_i] = float(d_star)
            p2["p2_nnue_win_prob"][p2_i] = max(1e-4, min(1.0 - 1e-4, 0.5 * (val_t + 1.0)))
            p2["p2_state_hash"][p2_i] = h_val
            p2["p2_subgoal_kind"][p2_i] = SUBGOAL_2X2_FRONTIER
            p2_i += 1
            emitted += 1

    _save_shard_atomic(shard_path, {**p1, **p2})
    return shard_str


def _rubik_hard_bin_for_depth(size: int, rem: int) -> int:
    if size == 3:
        if rem <= 8:
            return 0
        if rem <= 11:
            return 1
        if rem <= 14:
            return 2
        return 3
    if rem <= 8:
        return 0
    if rem <= 10:
        return 1
    if rem <= 13:
        return 2
    return 3


def _v9_rubik_n_worker(args: tuple[int, int, int, int, str, set[int]]) -> str:
    size, n_p1, n_p2, seed, shard_str, forbidden_hashes = args
    shard_path = Path(shard_str)
    if _shard_is_valid_v9(shard_path, n_p1, n_p2):
        return shard_str

    rng = random.Random(seed)
    domain_id = V9_DOMAIN_TO_ID[f"rubik_{size}x{size}"]
    p1 = _alloc_v6_p1(n_p1, domain_id)
    p2 = _alloc_v9_p2(n_p2, domain_id, TARGET_EXACT_ORACLE)

    d_lo, d_hi = RUBIK_HARD_DEPTH_BOUNDS[size]
    val_denom = RUBIK_VAL_DENOM[size]
    sub_kind = SUBGOAL_STEP_HORIZON

    # 4 balanced hard-tail bins within [d_lo..d_hi]
    bin_ranges = (
        ((6, 8), (9, 11), (12, 14), (15, 18))
        if size == 3
        else ((6, 8), (9, 10), (11, 13), (14, 16))
    )
    bin_fracs = (0.30, 0.28, 0.24, 0.18)
    bin_quotas = [int(round(f * n_p2)) for f in bin_fracs]
    bin_quotas[0] += n_p2 - sum(bin_quotas)
    bin_counts = [0, 0, 0, 0]

    p1_i = 0
    p2_i = 0
    n_attempts = 0
    while p1_i < n_p1 or p2_i < n_p2:
        n_attempts += 1
        deficits = [max(0, bin_quotas[b] - bin_counts[b]) for b in range(4)]
        target_bin = rng.choices(range(4), weights=deficits, k=1)[0] if sum(deficits) > 0 else rng.randint(0, 3)
        b_lo, b_hi = bin_ranges[target_bin]
        if size == 3 and target_bin >= 2:
            scr_depth = rng.randint(b_lo + 1, min(22, b_hi + 4))
        else:
            scr_depth = rng.randint(b_lo, min(d_hi, b_hi))

        env, inv_sol = _scramble_cycle_deduped(size, scr_depth, rng)
        if size == 3 and scr_depth >= 7:
            k_sol = solve_rubik_3x3_complete(env.stickers, target_length=21, max_nodes=80_000)
            sol = k_sol if (k_sol and len(k_sol) <= len(inv_sol)) else inv_sol
        else:
            sol = inv_sol
        sol = _dedup_rubik_solution_cycles(env, _normalize_unified_moves(sol, size) or sol)
        sol_len = len(sol)
        if sol_len < 1:
            continue

        cur = env.clone()
        states_obs: list[np.ndarray] = [np.asarray(cur.encode_obs(), dtype=np.uint8)]
        for a in sol:
            cur.step(a)
            states_obs.append(np.asarray(cur.encode_obs(), dtype=np.uint8))

        if p1_i < n_p1:
            n_win = 1 if sol_len <= V6_MAX_P1_STEPS else min(3, 1 + sol_len // 6)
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
            eligible_t = [t for t in range(sol_len) if d_lo <= (sol_len - t) <= d_hi]
            if not eligible_t:
                continue
            # Prefer steps matching remaining bin deficits, capped per trajectory for diversity
            eligible_t.sort(key=lambda t: deficits[_rubik_hard_bin_for_depth(size, sol_len - t)], reverse=True)
            picked_t = sorted(eligible_t[: min(5, len(eligible_t))])

            for t in picked_t:
                if p2_i >= n_p2:
                    break
                rem = sol_len - t
                b_idx = _rubik_hard_bin_for_depth(size, rem)
                if bin_counts[b_idx] >= bin_quotas[b_idx] and sum(deficits) > 0 and n_attempts < max(128, n_p2 * 4):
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
                val_t = float(max(-1.0, min(1.0, 1.0 - 2.0 * float(rem) / val_denom)))

                p2["p2_obs"][p2_i] = obs_arr
                p2["p2_next_obs"][p2_i] = states_obs[t + 1]
                p2["p2_hs_obs"][p2_i] = states_obs[t + hs_steps]
                p2["p2_has_hs"][p2_i] = True
                p2["p2_hs_horizon"][p2_i] = hs_steps
                p2["p2_best_action"][p2_i] = best_act
                p2["p2_alt_actions"][p2_i] = acts_pk
                p2["p2_alt_probs"][p2_i] = probs_pk
                p2["p2_value_target"][p2_i] = val_t
                p2["p2_dist_to_goal"][p2_i] = rem
                p2["p2_inv_dist"][p2_i] = rem
                p2["p2_bellman_dist"][p2_i] = float(rem)
                p2["p2_nnue_win_prob"][p2_i] = max(1e-4, min(1.0 - 1e-4, 0.5 * (val_t + 1.0)))
                p2["p2_state_hash"][p2_i] = h_val
                p2["p2_subgoal_kind"][p2_i] = sub_kind
                bin_counts[b_idx] += 1
                p2_i += 1

    _save_shard_atomic(shard_path, {**p1, **p2})
    return shard_str


class DeepCubeABellmanNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 512) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden)
        self.in_norm = nn.LayerNorm(hidden)
        self.fc1a = nn.Linear(hidden, hidden)
        self.fc1b = nn.Linear(hidden, hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.fc2a = nn.Linear(hidden, hidden)
        self.fc2b = nn.Linear(hidden, hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.in_norm(self.in_proj(x)))
        r1 = F.silu(self.fc1a(h))
        h = self.norm1(h + self.fc1b(r1))
        r2 = F.silu(self.fc2a(h))
        h = self.norm2(h + self.fc2b(r2))
        return F.softplus(self.head(h).squeeze(-1))


def _unpack_rubik_stickers_torch(obs_t: torch.Tensor, size: int) -> torch.Tensor:
    n_stk = 6 * size * size
    if size <= 5:
        return obs_t[:, 2 : 2 + n_stk].long()
    n_pairs = n_stk // 2
    packed = obs_t[:, 2 : 2 + n_pairs].long() - 8
    s0 = (packed // 6) + 1
    s1 = (packed % 6) + 1
    return torch.stack([s0, s1], dim=-1).reshape(obs_t.shape[0], n_stk)


def _stickers_to_onehot(stk: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    idx = torch.clamp(stk.long() - 1, min=0, max=5)
    return F.one_hot(idx, num_classes=6).to(dtype).reshape(stk.shape[0], -1)


def _build_rubik_grounding_anchors(
    size: int,
    count: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    n_anc = max(32, int(count))
    obs_a = np.zeros((n_anc, OBS_LENGTH), dtype=np.uint8)
    nxt_a = np.zeros((n_anc, OBS_LENGTH), dtype=np.uint8)
    hs_a = np.zeros((n_anc, OBS_LENGTH), dtype=np.uint8)
    hsh_a = np.ones((n_anc,), dtype=np.uint8)
    dist_a = np.zeros((n_anc,), dtype=np.float32)

    solved_env = RubikEnv(size=size)
    solved_obs = np.asarray(solved_env.encode_obs(), dtype=np.uint8)
    n_zero = max(4, n_anc // 16)
    for i in range(n_zero):
        obs_a[i] = solved_obs
        nxt_a[i] = solved_obs
        hs_a[i] = solved_obs
        hsh_a[i] = 0
        dist_a[i] = 0.0

    for i in range(n_zero, n_anc):
        d = ((i - n_zero) % 5) + 1
        env, inv_sol = _scramble_cycle_deduped(size, d, rng)
        sol = _dedup_rubik_solution_cycles(env, _normalize_unified_moves(inv_sol, size) or inv_sol)
        if not sol:
            sol = inv_sol
        obs_a[i] = np.asarray(env.encode_obs(), dtype=np.uint8)
        nxt = env.clone()
        nxt.step(sol[0])
        nxt_a[i] = np.asarray(nxt.encode_obs(), dtype=np.uint8)
        k = min(len(sol), rng.choice((1, 2, 4)))
        fut = env.clone()
        for a in sol[:k]:
            fut.step(a)
        hs_a[i] = np.asarray(fut.encode_obs(), dtype=np.uint8)
        hsh_a[i] = k
        dist_a[i] = float(len(sol))
    return obs_a, nxt_a, hs_a, hsh_a, dist_a


def _fit_bellman_net(
    net: DeepCubeABellmanNet,
    stk_all: torch.Tensor,
    nxt_stk_all: torch.Tensor,
    hs_stk_all: torch.Tensor,
    hsh_all: torch.Tensor,
    target_d: torch.Tensor,
    is_cur_solved: torch.Tensor,
    is_nxt_solved: torch.Tensor,
    is_hs_solved: torch.Tensor,
    epochs: int,
    batch_size: int,
    use_amp: bool,
    amp_dtype: torch.dtype,
    lr: float = 1.5e-3,
) -> None:
    device = stk_all.device
    n = int(stk_all.shape[0])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    net.train()
    for _ in range(max(1, epochs)):
        perm = torch.randperm(n, device=device)
        for off in range(0, n, batch_size):
            idx = perm[off : off + batch_size]
            x = _stickers_to_onehot(stk_all[idx], torch.float32)
            x_n = _stickers_to_onehot(nxt_stk_all[idx], torch.float32)
            x_h = _stickers_to_onehot(hs_stk_all[idx], torch.float32)
            t_d = target_d[idx]
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                pred = net(x)
                with torch.no_grad():
                    pred_n = net(x_n)
                    pred_h = net(x_h)
                nxt_boot = torch.where(is_nxt_solved[idx], torch.zeros_like(pred_n), pred_n.float()) + 1.0
                nxt_boot = torch.where(is_cur_solved[idx], torch.zeros_like(nxt_boot), nxt_boot)
                hs_boot = torch.where(is_hs_solved[idx], torch.zeros_like(pred_h), pred_h.float()) + hsh_all[idx].float()
                hs_boot = torch.where(is_cur_solved[idx], torch.zeros_like(hs_boot), hs_boot)

                base_l = F.huber_loss(pred.float(), t_d, delta=0.75)
                ms_l = 0.25 * F.huber_loss(pred.float(), nxt_boot, delta=0.75) + 0.25 * F.huber_loss(
                    pred.float(), hs_boot, delta=0.75
                )
                loss = base_l + ms_l
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()


@torch.no_grad()
def _gpu_bellman_expand(
    net: DeepCubeABellmanNet,
    stk_all: torch.Tensor,
    perms: torch.Tensor,
    solved_t: torch.Tensor,
    use_amp: bool,
    amp_dtype: torch.dtype,
    parent_batch: int = 512,
    return_child_matrix: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    net.eval()
    device = stk_all.device
    n = int(stk_all.shape[0])
    k_acts = int(perms.shape[0])
    n_stk = int(solved_t.shape[0])

    min_bell = torch.empty((n,), dtype=torch.float32, device=device)
    one_ply_solved = torch.zeros((n,), dtype=torch.bool, device=device)
    solved_action_idx = torch.full((n,), -1, dtype=torch.int64, device=device)
    child_mat = torch.empty((n, k_acts), dtype=torch.float32, device="cpu") if return_child_matrix else None

    for off in range(0, n, parent_batch):
        end = min(n, off + parent_batch)
        m = end - off
        cur_stk = stk_all[off:end]
        child_stk = cur_stk[:, perms]
        child_sol = (child_stk == solved_t.view(1, 1, n_stk)).all(dim=-1)
        flat_x = _stickers_to_onehot(child_stk.reshape(m * k_acts, n_stk), torch.float32)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            flat_d = net(flat_x).float()
        d_mat = torch.clamp(flat_d.reshape(m, k_acts), min=0.5, max=32.0)
        d_mat = torch.where(child_sol, torch.zeros_like(d_mat), d_mat)
        best_child_d = d_mat.min(dim=-1).values
        bell_d = torch.clamp(1.0 + best_child_d, min=1.0, max=32.0)
        any_sol = child_sol.any(dim=-1)
        bell_d = torch.where(any_sol, torch.ones_like(bell_d), bell_d)
        min_bell[off:end] = bell_d
        one_ply_solved[off:end] = any_sol
        if any_sol.any():
            first_sol = torch.argmax(child_sol.to(torch.int64), dim=-1)
            solved_action_idx[off:end] = torch.where(any_sol, first_sol, solved_action_idx[off:end])
        if child_mat is not None:
            child_mat[off:end] = d_mat.detach().cpu()

    return min_bell, solved_action_idx, child_mat


def _apply_multistep_consistency(
    d_vals: np.ndarray,
    inv_upper: np.ndarray,
    is_solved_arr: np.ndarray,
    obs_hashes: np.ndarray,
    nxt_hashes: np.ndarray,
    hs_hashes: np.ndarray,
    hs_horizon: np.ndarray,
    nxt_solved: np.ndarray,
    hs_solved: np.ndarray,
) -> np.ndarray:
    d_out = np.minimum(d_vals, inv_upper).astype(np.float32, copy=True)
    d_out = np.where(is_solved_arr, 0.0, np.maximum(1.0, d_out))
    hash_to_idx: dict[int, int] = {}
    for idx, h in enumerate(obs_hashes.tolist()):
        if h not in hash_to_idx:
            hash_to_idx[h] = idx

    nxt_idx = np.array([hash_to_idx.get(int(h), -1) for h in nxt_hashes.tolist()], dtype=np.int64)
    hs_idx = np.array([hash_to_idx.get(int(h), -1) for h in hs_hashes.tolist()], dtype=np.int64)
    has_n = nxt_idx >= 0
    has_h = hs_idx >= 0

    for _ in range(3):
        cand_n = np.where(nxt_solved, 1.0, np.where(has_n, 1.0 + d_out[np.maximum(0, nxt_idx)], d_out))
        cand_h = np.where(
            hs_solved,
            hs_horizon.astype(np.float32),
            np.where(has_h, hs_horizon.astype(np.float32) + d_out[np.maximum(0, hs_idx)], d_out),
        )
        d_out = np.minimum(d_out, np.minimum(cand_n, cand_h))
        d_out = np.minimum(d_out, inv_upper)
        d_out = np.where(is_solved_arr, 0.0, np.maximum(1.0, d_out))
    return d_out


def run_deepcubea_2round_gpu_bellman_vi(
    p2_dict: dict[str, torch.Tensor],
    seed: int = V9_SEED,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run 2-round GPU DeepCubeA Bellman Value Iteration + inverse-scramble & multi-step consistency for Rubik 3..7."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_amp else torch.float32)

    dom = p2_dict["domain_id"].long()
    obs_all = p2_dict["obs"]
    nxt_all = p2_dict["next_obs"]
    hs_all = p2_dict["hs_obs"]
    hsh_all_t = p2_dict["hs_horizon"]
    inv_all = p2_dict["inv_dist"].float()
    alts_all = p2_dict["alt_actions"]
    altp_all = p2_dict["alt_probs"]
    best_all = p2_dict["best_action"]
    val_all = p2_dict["value_target"]
    dist_all = p2_dict["dist_to_goal"]
    bell_all = p2_dict["bellman_dist"]
    nnue_all = p2_dict["nnue_win_prob"]

    stats: dict[str, Any] = {}
    for size in (3, 4, 5, 6, 7):
        d_id = V9_DOMAIN_TO_ID[f"rubik_{size}x{size}"]
        mask = dom == d_id
        if not mask.any():
            continue
        rows = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        n_tgt = int(rows.numel())
        n_anc = min(8192, max(128, n_tgt // 4)) if device.type == "cuda" and n_tgt >= 1000 else min(128, max(32, n_tgt))
        hidden = 512 if (device.type == "cuda" and n_tgt >= 1000) else 128
        epochs_r0 = 8 if (device.type == "cuda" and n_tgt >= 1000) else 3
        epochs_r1 = 10 if (device.type == "cuda" and n_tgt >= 1000) else 3
        b_size = 1024 if (device.type == "cuda" and n_tgt >= 1000) else 64
        parent_b = 512 if (device.type == "cuda" and n_tgt >= 1000) else 128

        anc_obs_np, anc_nxt_np, anc_hs_np, anc_hsh_np, anc_dist_np = _build_rubik_grounding_anchors(
            size=size, count=n_anc, seed=seed + size * 101
        )
        obs_cat = torch.cat([obs_all[rows], torch.from_numpy(anc_obs_np)], dim=0)
        nxt_cat = torch.cat([nxt_all[rows], torch.from_numpy(anc_nxt_np)], dim=0)
        hs_cat = torch.cat([hs_all[rows], torch.from_numpy(anc_hs_np)], dim=0)
        hsh_cat = torch.cat([hsh_all_t[rows].long(), torch.from_numpy(anc_hsh_np).long()], dim=0)
        inv_cat = torch.cat([inv_all[rows], torch.from_numpy(anc_dist_np)], dim=0)

        moves, solved_stk, valid_acts = _build_rubik_tables(size)
        perms = torch.tensor([moves[a] for a in valid_acts], dtype=torch.long, device=device)
        solved_t = torch.tensor(solved_stk, dtype=torch.long, device=device)
        n_stk = len(solved_stk)

        stk_gpu = _unpack_rubik_stickers_torch(obs_cat.to(device), size)
        nxt_stk_gpu = _unpack_rubik_stickers_torch(nxt_cat.to(device), size)
        hs_stk_gpu = _unpack_rubik_stickers_torch(hs_cat.to(device), size)
        hsh_gpu = hsh_cat.to(device)
        inv_gpu = inv_cat.to(device)

        is_cur_sol = (stk_gpu == solved_t.unsqueeze(0)).all(dim=-1)
        is_nxt_sol = (nxt_stk_gpu == solved_t.unsqueeze(0)).all(dim=-1)
        is_hs_sol = (hs_stk_gpu == solved_t.unsqueeze(0)).all(dim=-1)

        obs_hashes = compute_canonical_state_hashes_np(obs_cat.numpy())
        nxt_hashes = compute_canonical_state_hashes_np(nxt_cat.numpy())
        hs_hashes = compute_canonical_state_hashes_np(hs_cat.numpy())
        inv_np = inv_cat.numpy()
        is_cur_sol_np = is_cur_sol.cpu().numpy()
        is_nxt_sol_np = is_nxt_sol.cpu().numpy()
        is_hs_sol_np = is_hs_sol.cpu().numpy()
        hsh_np = hsh_cat.numpy()

        torch.manual_seed(seed + size * 17)
        net = DeepCubeABellmanNet(in_dim=n_stk * 6, hidden=hidden).to(device)

        # Round 0 fit -> Round 1 GPU Bellman VI
        _fit_bellman_net(
            net, stk_gpu, nxt_stk_gpu, hs_stk_gpu, hsh_gpu, inv_gpu,
            is_cur_sol, is_nxt_sol, is_hs_sol,
            epochs=epochs_r0, batch_size=b_size, use_amp=use_amp, amp_dtype=amp_dtype,
        )
        bell1_gpu, _, _ = _gpu_bellman_expand(
            net, stk_gpu, perms, solved_t, use_amp=use_amp, amp_dtype=amp_dtype, parent_batch=parent_b, return_child_matrix=False
        )
        r1_blend = torch.where(bell1_gpu <= 1.01, torch.ones_like(bell1_gpu), 0.35 * inv_gpu + 0.65 * bell1_gpu)
        r1_np = _apply_multistep_consistency(
            r1_blend.cpu().numpy(), inv_np, is_cur_sol_np, obs_hashes, nxt_hashes, hs_hashes, hsh_np, is_nxt_sol_np, is_hs_sol_np
        )
        r1_gpu = torch.from_numpy(r1_np).to(device=device, dtype=torch.float32)

        # Round 1 fit -> Round 2 GPU Bellman VI + child action scores
        _fit_bellman_net(
            net, stk_gpu, nxt_stk_gpu, hs_stk_gpu, hsh_gpu, r1_gpu,
            is_cur_sol, is_nxt_sol, is_hs_sol,
            epochs=epochs_r1, batch_size=b_size, use_amp=use_amp, amp_dtype=amp_dtype,
        )
        bell2_gpu, sol_act_idx_gpu, child_mat_all = _gpu_bellman_expand(
            net, stk_gpu, perms, solved_t, use_amp=use_amp, amp_dtype=amp_dtype, parent_batch=parent_b, return_child_matrix=True
        )
        r2_blend = torch.where(bell2_gpu <= 1.01, torch.ones_like(bell2_gpu), 0.25 * inv_gpu + 0.75 * bell2_gpu)
        r2_np = _apply_multistep_consistency(
            r2_blend.cpu().numpy(), inv_np, is_cur_sol_np, obs_hashes, nxt_hashes, hs_hashes, hsh_np, is_nxt_sol_np, is_hs_sol_np
        )

        # Extract target rows (first n_tgt rows) and update P2 Bellman distance, value, and policy targets
        tgt_d_np = np.clip(r2_np[:n_tgt], 1.0, inv_np[:n_tgt]).astype(np.float32)
        sol_idx_np = sol_act_idx_gpu[:n_tgt].cpu().numpy()
        child_mat_tgt = child_mat_all[:n_tgt].numpy() if child_mat_all is not None else None
        val_denom = RUBIK_VAL_DENOM[size]
        solved_obs_row = torch.from_numpy(anc_obs_np[0])
        shortcuts = 0

        for pos in range(n_tgt):
            row_i = int(rows[pos].item())
            d_b = float(tgt_d_np[pos])
            if sol_idx_np[pos] >= 0:
                best_act = int(valid_acts[int(sol_idx_np[pos])])
                best_all[row_i] = best_act
                nxt_all[row_i] = solved_obs_row
                hs_all[row_i] = solved_obs_row
                p2_dict["has_hs"][row_i] = True
                hsh_all_t[row_i] = 1
                d_b = 1.0
                acts_pk, probs_pk = pack_v6_policy_targets([(best_act, 1.0)], already_probs=True)
                alts_all[row_i] = torch.from_numpy(acts_pk).to(alts_all.dtype)
                altp_all[row_i] = torch.from_numpy(probs_pk).to(altp_all.dtype)
                shortcuts += 1
            elif child_mat_tgt is not None:
                c_row = child_mat_tgt[pos]
                ba = int(best_all[row_i].item())
                inv_ba = rubik_inverse_action(ba)
                cur_alts = [int(x) for x in alts_all[row_i].tolist() if int(x) >= 0]
                cur_ps = [float(p) for x, p in zip(alts_all[row_i].tolist(), altp_all[row_i].tolist()) if int(x) >= 0]
                prob_map: dict[int, float] = {a: 0.78 * p for a, p in zip(cur_alts, cur_ps)}

                order = np.argsort(c_row)
                bell_cands: list[tuple[int, float]] = []
                min_cd = float(c_row[order[0]])
                for k_i in order[:6]:
                    cand_a = int(valid_acts[int(k_i)])
                    if cand_a == inv_ba:
                        continue
                    cd = float(c_row[k_i])
                    if 1.0 + cd <= d_b + 0.35:
                        bell_cands.append((cand_a, math.exp(-(cd - min_cd) / 0.35)))
                if bell_cands:
                    b_sum = sum(w for _, w in bell_cands)
                    for cand_a, w in bell_cands:
                        prob_map[cand_a] = prob_map.get(cand_a, 0.0) + 0.22 * (w / max(1e-8, b_sum))
                else:
                    prob_map[ba] = prob_map.get(ba, 0.0) + 0.22

                ordered_pa = [(ba, prob_map.get(ba, 0.5))] + sorted(
                    ((a, p) for a, p in prob_map.items() if a != ba),
                    key=lambda kv: kv[1],
                    reverse=True,
                )
                acts_pk, probs_pk = pack_v6_policy_targets(ordered_pa, already_probs=True)
                alts_all[row_i] = torch.from_numpy(acts_pk).to(alts_all.dtype)
                altp_all[row_i] = torch.from_numpy(probs_pk).to(altp_all.dtype)
                if d_b + 0.25 < float(inv_all[row_i].item()):
                    shortcuts += 1

            bell_all[row_i] = d_b
            dist_all[row_i] = int(max(1, round(d_b)))
            vt = float(max(-0.88, min(1.0, 1.0 - 2.0 * d_b / val_denom)))
            val_all[row_i] = vt
            nnue_all[row_i] = max(1e-4, min(1.0 - 1e-4, 0.5 * (vt + 1.0)))

        mean_inv = float(inv_all[rows].mean().item())
        mean_bell = float(bell_all[rows].mean().item())
        stats[f"rubik_{size}x{size}"] = {
            "count": n_tgt,
            "mean_inv_dist": round(mean_inv, 4),
            "mean_bellman_dist": round(mean_bell, 4),
            "mean_reduction": round(mean_inv - mean_bell, 4),
            "shortcuts_found": shortcuts,
        }
        del net, stk_gpu, nxt_stk_gpu, hs_stk_gpu, perms, solved_t
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return stats


def _close_uci_engine(eng: Any | None) -> None:
    if eng is None:
        return
    pid: int | None = None
    try:
        tr = getattr(eng, "transport", None)
        if tr is not None and hasattr(tr, "get_pid"):
            pid = int(tr.get_pid())
    except Exception:
        pid = None
    try:
        eng.quit()
    except Exception:
        pass
    try:
        eng.close()
    except Exception:
        pass
    try:
        tr = getattr(eng, "transport", None)
        if tr is not None and hasattr(tr, "kill"):
            tr.kill()
    except Exception:
        pass
    if pid is not None and pid > 0:
        try:
            os.kill(pid, signal.SIGKILL)
        except Exception:
            pass


def _analyze_chess_v9(
    engine: Any | None,
    env: ChessEnv,
    sf_depth: int,
    top_k: int = 6,
    time_limit: float = 0.22,
    fallback_depth: int = 2,
) -> dict[str, Any] | None:
    if engine is None:
        res = _fallback_analyze_v7(env, search_depth=fallback_depth, top_k=top_k)
        if res is None:
            return None
        sc = res["scored"]
        gap_cp = ((sc[0][1] - sc[1][1]) * 100.0) if len(sc) >= 2 else 1000.0
        res["multipv_gap_cp"] = float(gap_cp)
        return res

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
            q_is_mate = abs(q_cp) >= V9_VALUE_KNOWN_WIN_CP
    except Exception:
        q_cp = native_chess_qsearch(env.board, max_q_depth=4)
        q_is_mate = abs(q_cp) >= V9_VALUE_KNOWN_WIN_CP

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
    _, sc0, root_cp, root_is_mate, root_mate_n, root_wdl_z, _ = entries[0]
    gap_cp = ((sc0 - entries[1][1]) * 100.0) if len(entries) >= 2 else 1000.0
    scored_pawns = [(item[0], item[1]) for item in entries[:top_k]]

    return {
        "scored": scored_pawns,
        "cp_eval": float(max(-10000.0, min(10000.0, root_cp))),
        "qsearch_cp": float(max(-10000.0, min(10000.0, q_cp))),
        "q_is_mate": bool(q_is_mate),
        "is_mate": root_is_mate,
        "mate_n": root_mate_n,
        "wdl_z": float(root_wdl_z),
        "multipv_gap_cp": float(gap_cp),
    }


def _write_chess_p2_row_v9(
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
    nnue_prob: float,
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
    p2["p2_inv_dist"][idx] = int(dist_t)
    p2["p2_bellman_dist"][idx] = float(dist_t) if int(dist_t) >= 0 else -1.0
    p2["p2_state_hash"][idx] = h_val
    p2["p2_cp_eval"][idx] = float(cp_eval)
    p2["p2_qsearch_cp"][idx] = float(q_cp)
    p2["p2_wdl_z"][idx] = float(max(0.0, min(1.0, wdl_z)))
    p2["p2_nnue_win_prob"][idx] = float(max(1e-4, min(1.0 - 1e-4, nnue_prob)))
    p2["p2_piece_count"][idx] = int(pc)
    p2["p2_is_quiet"][idx] = bool(is_quiet)
    p2["p2_is_endgame_mlh"][idx] = bool(is_endgame_mlh)
    p2["p2_is_tactical"][idx] = bool(is_tactical)
    p2["p2_is_opponent_child"][idx] = bool(is_opponent_child)
    p2["p2_subgoal_kind"][idx] = int(subgoal_kind)


def _v9_chess_worker(args: tuple[str, int, int, int, str, str | None, int, int, set[int]]) -> str:
    domain_name, n_p1, n_p2, seed, shard_str, sf_path, sf_d_min, sf_d_max, forbidden_hashes = args
    shard_path = Path(shard_str)
    if _shard_is_valid_v9(shard_path, n_p1, n_p2):
        return shard_str

    rng = random.Random(seed)
    is960 = domain_name == "chess960"
    domain_id = V9_DOMAIN_TO_ID[domain_name]
    p1 = _alloc_v6_p1(n_p1, domain_id)
    p2 = _alloc_v9_p2(n_p2, domain_id, TARGET_MULTI_PV)

    def _open_engine() -> Any | None:
        if not sf_path:
            return None
        eng: Any | None = None
        try:
            import chess.engine

            eng = chess.engine.SimpleEngine.popen_uci(sf_path)
            eng.configure({"Threads": 1, "Hash": 64})
            return eng
        except Exception:
            _close_uci_engine(eng)
            return None

    engine = _open_engine()
    sf_restarts = 0

    def _safe_analyze(env_a: ChessEnv, depth_a: int, top_k_a: int = 6, fb_depth: int = 2) -> dict[str, Any] | None:
        nonlocal engine, sf_restarts
        t_lim = 0.22 if depth_a >= 10 else 0.08
        res = _analyze_chess_v9(engine, env_a, sf_depth=depth_a, top_k=top_k_a, time_limit=t_lim, fallback_depth=fb_depth)
        if res is not None or engine is None:
            return res
        _close_uci_engine(engine)
        engine = None
        if sf_restarts < 3:
            sf_restarts += 1
            engine = _open_engine()
            if engine is not None:
                res = _analyze_chess_v9(engine, env_a, sf_depth=depth_a, top_k=top_k_a, time_limit=t_lim, fallback_depth=fb_depth)
                if res is not None:
                    return res
        return _analyze_chess_v9(None, env_a, sf_depth=depth_a, top_k=top_k_a, fallback_depth=fb_depth)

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

    # 4-way stratified quotas: 30% tactical roots, 25% opponent children, 30% quiet <= 65cp, 15% endgame MLH
    tac_root_quota = int(round(0.30 * n_p2))
    opp_child_quota = int(round(0.25 * n_p2))
    endgame_quota = int(round(0.15 * n_p2))
    quiet_quota = max(0, n_p2 - tac_root_quota - opp_child_quota - endgame_quota)

    tac_root_emitted = 0
    opp_child_emitted = 0
    quiet_emitted = 0
    endgame_emitted = 0

    tac_mate_emitted = 0
    tac_mate_cap = max(1, int(round(0.28 * tac_root_quota)))
    quiet_wdl_counts = [0, 0, 0]
    quiet_wdl_targets = (0.40, 0.20, 0.40)

    p1_i = 0
    p2_i = 0
    attempts = 0
    try:
        while (tac_root_emitted < tac_root_quota or opp_child_emitted < opp_child_quota) and p2_i < n_p2:
            attempts += 1
            sch = _next_sch()
            sf_d = rng.randint(sf_d_min, sf_d_max)
            need_root = tac_root_emitted < tac_root_quota
            need_child = opp_child_emitted < opp_child_quota
            prefer_non_mate = (tac_mate_emitted >= tac_mate_cap) or (rng.random() < 0.62)
            allow_mate1 = need_root and (not need_child) and (tac_mate_emitted < tac_mate_cap)

            root_env = _sample_chess_tactical_candidate(
                is960, sch, prefer_non_mate=prefer_non_mate, allow_mate1=allow_mate1, rng=rng
            )
            root_env.board.halfmove_clock = 0
            if root_env.outcome != "ongoing":
                continue

            fb_d = 3 if (engine is None and chess_piece_count(root_env.board) <= 9) else 2
            res_root = _safe_analyze(root_env, depth_a=sf_d, top_k_a=6, fb_depth=fb_d)
            if res_root is None or not res_root["scored"]:
                continue

            r_cp = float(res_root["cp_eval"])
            r_qcp = float(res_root["qsearch_cp"])
            r_mate = bool(res_root["is_mate"])
            r_mn = int(res_root["mate_n"])
            r_wdl = float(res_root["wdl_z"])
            r_gap = float(res_root["multipv_gap_cp"])
            r_mat = chess_material_balance_cp(root_env.board)

            if r_mate and abs(r_mn) >= 6 and ((r_mn > 0 and r_mat < -100.0) or (r_mn < 0 and r_mat > 100.0)):
                continue
            if r_mate and tac_mate_emitted >= tac_mate_cap and attempts < max(200, n_p2 * 10):
                continue
            if r_cp < 110.0 and not (r_mate and r_mn > 0):
                continue
            if (not r_mate) and r_gap < 60.0 and r_cp < 180.0 and attempts < max(200, n_p2 * 8):
                continue

            r_nnue_p = compute_nnue_interpolated_soft_target(r_cp, r_wdl)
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

            opp_ready = False
            opp_payload: dict[str, Any] | None = None
            if need_child and fut_out == "ongoing" and fut.legal_actions():
                fut_hash = compute_canonical_state_hash(fut_obs)
                if fut_hash not in forbidden_hashes:
                    res_opp = _safe_analyze(fut, depth_a=sf_d, top_k_a=6, fb_depth=2)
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
                r_hs_obs = opp_payload["next_obs"] if opp_payload is not None else fut_obs
                r_hs_h = 2 if opp_payload is not None else 1
                _write_chess_p2_row_v9(
                    p2=p2,
                    idx=p2_i,
                    obs_arr=r_obs,
                    next_arr=fut_obs,
                    hs_arr=r_hs_obs,
                    has_hs=True,
                    hs_h=r_hs_h,
                    best_act=r_best,
                    scored=res_root["scored"],
                    tau=V9_TACTICAL_TAU,
                    val_t=r_val,
                    dist_t=r_dist,
                    h_val=r_hash,
                    cp_eval=r_cp,
                    q_cp=r_qcp,
                    wdl_z=r_wdl,
                    nnue_prob=r_nnue_p,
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
                o_cp = -r_cp
                o_wdl = 1.0 - r_wdl
                o_nnue_p = compute_nnue_interpolated_soft_target(o_cp, o_wdl)
                _write_chess_p2_row_v9(
                    p2=p2,
                    idx=p2_i,
                    obs_arr=opp_payload["obs"],
                    next_arr=opp_payload["next_obs"],
                    hs_arr=opp_payload["next_obs"],
                    has_hs=True,
                    hs_h=1,
                    best_act=opp_payload["best_act"],
                    scored=opp_payload["scored"],
                    tau=V9_TACTICAL_TAU,
                    val_t=-r_val,
                    dist_t=o_dist,
                    h_val=opp_payload["hash"],
                    cp_eval=o_cp,
                    q_cp=opp_payload["q_cp"],
                    wdl_z=o_wdl,
                    nnue_prob=o_nnue_p,
                    pc=opp_payload["pc"],
                    is_quiet=False,
                    is_endgame_mlh=False,
                    is_tactical=True,
                    is_opponent_child=True,
                    subgoal_kind=SUBGOAL_CHESS_OPPONENT_CHILD,
                )
                p2_i += 1
                opp_child_emitted += 1

        q_attempts = 0
        while p1_i < n_p1 or quiet_emitted < quiet_quota or endgame_emitted < endgame_quota:
            q_attempts += 1
            sch = _next_sch()
            sf_d = rng.randint(sf_d_min, sf_d_max)
            need_eg = (endgame_emitted < endgame_quota) and (quiet_emitted >= quiet_quota or rng.random() < 0.34)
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
            nnue_p_seq: list[float] = []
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
                sf_eff_depth = min(14, sf_d + 1) if need_eg else sf_d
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
                    and (abs(cp_eval) < V9_VALUE_KNOWN_WIN_CP)
                    and (abs(q_cp) < V9_VALUE_KNOWN_WIN_CP)
                    and (abs(cp_eval - q_cp) <= V9_QUIET_THRESHOLD_CP)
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
                nnue_p = compute_nnue_interpolated_soft_target(cp_eval, wdl_z)
                nnue_p_seq.append(nnue_p)
                val_seq.append(1.0 if (is_mate and mate_n > 0) else (-1.0 if (is_mate and mate_n < 0) else 2.0 * nnue_p - 1.0))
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

                    _write_chess_p2_row_v9(
                        p2=p2,
                        idx=p2_i,
                        obs_arr=obs_arr,
                        next_arr=obs_seq[t + 1],
                        hs_arr=hs_arr,
                        has_hs=has_hs,
                        hs_h=hs_h,
                        best_act=acts[t],
                        scored=scored_seq[t],
                        tau=V9_QUIET_TAU,
                        val_t=val_seq[t],
                        dist_t=dist_seq[t],
                        h_val=h_val,
                        cp_eval=cp_seq[t],
                        q_cp=qcp_seq[t],
                        wdl_z=wdl_z_seq[t],
                        nnue_prob=nnue_p_seq[t],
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
        _close_uci_engine(engine)

    _save_shard_atomic(shard_path, {**p1, **p2})
    return shard_str


def _dispatch_v9_task(task: tuple[str, Any]) -> str:
    kind, payload = task
    if kind == "r2":
        return _v9_rubik2_worker(payload)
    if kind == "rn":
        return _v9_rubik_n_worker(payload)
    if kind == "ch":
        return _v9_chess_worker(payload)
    raise ValueError(f"Unknown v9 task kind: {kind}")


def build_or_load_legal_cache_v9(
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
                and int(lc.get("schema_version", 0)) == V9_SCHEMA_VERSION
                and str(lc.get("state_hashes_digest", "")) == expected_digest
            ):
                return lc["p2_legal"], lc["p2_tac"], lc_path
        except Exception:
            pass

    p2_legal = torch.full((n_p2, 128), -1, dtype=torch.int16)
    p2_tac = torch.zeros((n_p2,), dtype=torch.float32)

    for sz in (2, 3, 4, 5, 6, 7):
        dom_id = V9_DOMAIN_TO_ID[f"rubik_{sz}x{sz}"]
        r_mask = d2 == dom_id
        if r_mask.any():
            _, _, valid_acts = _build_rubik_tables(sz)
            va_t = torch.tensor(valid_acts, dtype=torch.int16)
            p2_legal[r_mask, : va_t.numel()] = va_t

    board_mask = (d2 >= 4) & (d2 <= 6)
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
                "schema_version": V9_SCHEMA_VERSION,
                "state_hashes_digest": expected_digest,
                "p2_legal": p2_legal,
                "p2_tac": p2_tac,
            },
            str(tmp_lc),
        )
        os.replace(tmp_lc, lc_path)

    return p2_legal, p2_tac, lc_path


def load_corpus_v9_for_trainer(
    path: str | Path,
    workers: int = 1,
) -> dict[str, torch.Tensor]:
    p = Path(path)
    raw = torch.load(str(p), map_location="cpu", weights_only=True)
    p1 = raw["p1_transitions"]
    p2 = raw["p2_policy_value"]

    goal_true, _ = _domain_goal_tables_v9()
    bkt_map = torch.tensor(V9_TO_TRAINER_BUCKET, dtype=torch.uint8)

    d1 = p1["domain_id"].long()
    n_p1 = int(d1.shape[0])
    obs_seq = p1["obs_seq"]
    act_seq = p1["action_seq"]
    inv_act_seq = p1["inv_act_seq"]
    step_mask = p1["step_mask"].bool()
    is_term = p1["is_terminal"].bool()
    is_2p_1 = (d1 >= 4) & (d1 <= 6)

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
            for row_i in torch.nonzero(term_2p, as_tuple=False).squeeze(-1).tolist():
                tj = int(p1_tidx[row_i].item())
                winner_parity = (tj - 1) % 2
                for off in range(V6_MAX_P1_STEPS + 1):
                    is_w = (off % 2) == winner_parity
                    p1_win[row_i, off] = 1.0 if is_w else 0.0
                    p1_lose[row_i, off] = 0.0 if is_w else 1.0

    step_cnt_1 = step_mask.sum(dim=-1)
    p1_stg = torch.clamp(step_cnt_1 - 1, min=0, max=4).to(torch.uint8)

    d2 = p2["domain_id"].long()
    n_p2 = int(d2.shape[0])
    p2_obs = p2["obs"]
    p2_alts = p2["alt_actions"]
    p2_dist_raw = p2["dist_to_goal"]
    bell_raw = p2["bellman_dist"].float() if "bellman_dist" in p2 else p2_dist_raw.float()
    p2_has_dist = (p2_dist_raw >= 0) | (bell_raw >= 0.0)
    use_bell = bell_raw >= 0.0
    eff_dist = torch.where(use_bell, bell_raw, p2_dist_raw.float())
    p2_dist = torch.where(p2_has_dist, eff_dist, torch.full((n_p2,), 16.0, dtype=torch.float32)).clamp(0.0, 32.0)

    p2_is_quiet = p2["is_quiet"].bool()
    p2_is_endgame_mlh = p2["is_endgame_mlh"].bool()
    p2_is_opp = p2["is_opponent_child"].bool()
    p2_is_tac = p2["is_tactical"].bool()

    p2_goal = goal_true[d2]
    p2_legal, p2_tac, _ = build_or_load_legal_cache_v9(
        p, p2=p2, workers=workers, save_cache=(n_p2 >= 1000 or p.with_suffix(".legal_cache.pt").exists())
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
        "p2_2p": ((d2 >= 4) & (d2 <= 6)).float(),
        "p2_tac": p2_tac,
        "p2_bkt": bkt_map[d2],
        "p2_dom": d2,
        "p2_cp_eval": p2["cp_eval"].float(),
        "p2_qsearch_cp": p2["qsearch_cp"].float(),
        "p2_wdl_z": p2["wdl_z"].float(),
        "p2_nnue_win_prob": p2["nnue_win_prob"].float(),
        "p2_inv_dist": p2["inv_dist"].float(),
        "p2_bellman_dist": bell_raw,
        "p2_piece_count": p2["piece_count"].long(),
        "p2_is_quiet": p2_is_quiet,
        "p2_is_endgame_mlh": p2_is_endgame_mlh,
        "p2_is_opponent_child": p2_is_opp,
        "p2_is_tactical": p2_is_tac,
    }


def _fail_v9(msg: str) -> None:
    raise RuntimeError(f"[audit_corpus_v9 FAILED] {msg}")


def _verify_transition_and_invertibility_v9(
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
        env = decode_obs_to_env_v9(p1_obs_np[i, 0])
        if env.encode_obs() != p1_obs_np[i, 0].tolist():
            _fail_v9(f"P1 row {i} (domain={V9_DOMAINS[dom]}): decode_obs_to_env_v9 roundtrip mismatch")
        for j in range(V6_MAX_P1_STEPS):
            if not bool(p1_mask_np[i, j]):
                if int(p1_act_np[i, j]) != -1 or int(p1_inv_np[i, j]) != -1:
                    _fail_v9(f"P1 row {i} step {j}: masked step must have -1 actions")
                continue
            act = int(p1_act_np[i, j])
            if act < 0 or act >= ACTION_COUNT or act not in env.legal_actions():
                _fail_v9(f"P1 row {i} step {j} (domain={V9_DOMAINS[dom]}): illegal action {act}")
            env.step(act)
            if env.encode_obs() != p1_obs_np[i, j + 1].tolist():
                _fail_v9(f"P1 row {i} step {j} (domain={V9_DOMAINS[dom]}): transition mismatch")
            if bool(p1_term_np[i, j]) != (env.outcome != "ongoing"):
                _fail_v9(f"P1 row {i} step {j}: is_terminal mismatch")
            p1_steps_checked += 1
            if dom in (0, 1, 2, 3, 7, 8):
                inv_a = int(p1_inv_np[i, j])
                exp_inv = rubik_inverse_action(act)
                if inv_a != exp_inv:
                    _fail_v9(f"P1 row {i} step {j}: Rubik inv_act_seq={inv_a} != {exp_inv}")
                env_next = decode_obs_to_env_v9(p1_obs_np[i, j + 1])
                env_next.step(inv_a)
                if env_next.encode_obs() != p1_obs_np[i, j].tolist():
                    _fail_v9(f"P1 row {i} step {j} (domain={V9_DOMAINS[dom]}): invertibility mismatch")
                rubik_inv_checked += 1
            else:
                if int(p1_inv_np[i, j]) != -1:
                    _fail_v9(f"P1 row {i} step {j}: 2-player domain must have inv_act_seq == -1")

    p2_idxs = _stratified_sample_indices(p2["domain_id"], sample_size, seed=202)
    p2_obs_np = p2["obs"].numpy()
    p2_next_np = p2["next_obs"].numpy()
    p2_best_np = p2["best_action"].numpy()
    p2_dom_np = p2["domain_id"].numpy()
    p2_steps_checked = 0
    for i in p2_idxs:
        dom = int(p2_dom_np[i])
        act = int(p2_best_np[i])
        env = decode_obs_to_env_v9(p2_obs_np[i])
        if env.encode_obs() != p2_obs_np[i].tolist():
            _fail_v9(f"P2 row {i} (domain={V9_DOMAINS[dom]}): decode_obs_to_env_v9 mismatch")
        if act not in env.legal_actions():
            _fail_v9(f"P2 row {i} (domain={V9_DOMAINS[dom]}): best_action={act} illegal")
        env.step(act)
        if env.encode_obs() != p2_next_np[i].tolist():
            _fail_v9(f"P2 row {i} (domain={V9_DOMAINS[dom]}): T(obs, best_action) != next_obs")
        p2_steps_checked += 1

    return {
        "p1_steps_checked": p1_steps_checked,
        "p2_steps_checked": p2_steps_checked,
        "rubik_inv_checked": rubik_inv_checked,
    }


def _check_v9_schema(corpus: dict[str, Any]) -> None:
    if not isinstance(corpus, dict):
        _fail_v9("Corpus v9 payload must be a dict")
    for top_k in ("p1_transitions", "p2_policy_value"):
        if top_k not in corpus:
            _fail_v9(f"Missing top-level key '{top_k}'")
    meta = corpus.get("meta", {})
    if int(meta.get("schema_version", 0)) != V9_SCHEMA_VERSION:
        _fail_v9(f"Expected schema_version {V9_SCHEMA_VERSION}, got {meta.get('schema_version')}")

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
        if k not in p1 or not isinstance(p1[k], torch.Tensor) or p1[k].ndim != ndim or p1[k].dtype != dt:
            _fail_v9(f"Invalid p1_transitions['{k}']")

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
        "inv_dist": (1, torch.int16),
        "bellman_dist": (1, torch.float32),
        "state_hash": (1, torch.uint64),
        "cp_eval": (1, torch.float32),
        "qsearch_cp": (1, torch.float32),
        "wdl_z": (1, torch.float32),
        "nnue_win_prob": (1, torch.float32),
        "piece_count": (1, torch.uint8),
        "is_quiet": (1, torch.bool),
        "is_endgame_mlh": (1, torch.bool),
        "subgoal_kind": (1, torch.uint8),
        "is_opponent_child": (1, torch.bool),
        "is_tactical": (1, torch.bool),
    }
    for k, (ndim, dt) in expected_p2.items():
        if k not in p2 or not isinstance(p2[k], torch.Tensor) or p2[k].ndim != ndim or p2[k].dtype != dt:
            _fail_v9(f"Invalid p2_policy_value['{k}']")
    if int(p1["domain_id"].shape[0]) <= 0 or int(p2["domain_id"].shape[0]) <= 0:
        _fail_v9("Empty p1 or p2 corpus")


def audit_corpus_v9(
    corpus_or_path: dict[str, Any] | str | Path,
    heldout_cache_path: str | Path | None = None,
    heldout67_cache_path: str | Path | None = None,
    heldout_hashes: set[int] | None = None,
    dev_hashes: set[int] | None = None,
    sample_size: int = 10_000,
    run_terminal_reward_check: bool = True,
    audit_path: str | Path | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    path_ref: Path | None = None
    if isinstance(corpus_or_path, (str, Path)):
        path_ref = Path(corpus_or_path)
        if not path_ref.is_file():
            _fail_v9(f"Corpus file does not exist: {path_ref}")
        corpus = torch.load(str(path_ref), map_location="cpu", weights_only=True)
        if heldout_cache_path is None and (path_ref.parent / "heldout_280.pkl").is_file():
            heldout_cache_path = path_ref.parent / "heldout_280.pkl"
        if heldout67_cache_path is None and (path_ref.parent / "heldout_rubik_6x6_7x7.pkl").is_file():
            heldout67_cache_path = path_ref.parent / "heldout_rubik_6x6_7x7.pkl"
    else:
        corpus = corpus_or_path

    _check_v9_schema(corpus)
    p1 = corpus["p1_transitions"]
    p2 = corpus["p2_policy_value"]

    if heldout_hashes is None or dev_hashes is None:
        h_ext, d_ext = extract_v9_forbidden_hashes(
            heldout_cache_path=heldout_cache_path,
            heldout67_cache_path=heldout67_cache_path,
            include_dev_hashes=(dev_hashes is None),
        )
        if heldout_hashes is None:
            heldout_hashes = h_ext
        if dev_hashes is None:
            dev_hashes = d_ext

    t_rep = _verify_transition_and_invertibility_v9(p1, p2, sample_size=sample_size)
    hs_rep = verify_subgoal_hygiene(p2)
    prob_rep = verify_probability_calibration(p2)
    try:
        val_rep = verify_signed_values_and_terminal_rewards(p2, run_terminal_reward_check=run_terminal_reward_check)
    except ModuleNotFoundError as exc:
        if "matplotlib" not in str(exc):
            raise
        val_rep = verify_signed_values_and_terminal_rewards(p2, run_terminal_reward_check=False)

    obs_np = p2["obs"].numpy()
    stored_hashes = p2["state_hash"].numpy()
    if not np.array_equal(stored_hashes, compute_canonical_state_hashes_np(obs_np)):
        _fail_v9("Stored p2 state_hash does not match compute_canonical_state_hash(obs)")
    all_hash_set = set(int(h) for h in stored_hashes.tolist())
    h_overlap = len(all_hash_set & heldout_hashes)
    if h_overlap > 0:
        _fail_v9(f"Strict heldout leakage detected: {h_overlap} overlapping hashes with heldout suites")
    d_overlap = len(all_hash_set & dev_hashes)
    if d_overlap > 0:
        _fail_v9(f"Dev probe leakage detected: {d_overlap} overlapping hashes with dev_suite")

    # Anti-cycle check on Rubik P1 sequences
    p1_dom = p1["domain_id"].numpy()
    p1_act = p1["action_seq"].numpy()
    p1_mask = p1["step_mask"].numpy()
    is_p1_rubik = (p1_dom <= 3) | (p1_dom == 7) | (p1_dom == 8)
    for i in np.flatnonzero(is_p1_rubik)[:5000]:
        prev_a = -1
        for j in range(V6_MAX_P1_STEPS):
            if not bool(p1_mask[i, j]):
                break
            a = int(p1_act[i, j])
            if prev_a >= 0 and rubik_inverse_action(prev_a) == a:
                _fail_v9(f"Rubik P1 row {i} contains immediate inverse pair ({prev_a}, {a})")
            prev_a = a

    dom = p2["domain_id"].long()
    cp_eval = p2["cp_eval"]
    q_cp = p2["qsearch_cp"]
    wdl_z = p2["wdl_z"]
    nnue_p = p2["nnue_win_prob"]
    pc = p2["piece_count"]
    val = p2["value_target"]
    dist = p2["dist_to_goal"]
    inv_d = p2["inv_dist"]
    bell_d = p2["bellman_dist"]
    has_hs = p2["has_hs"].bool()
    hs_h = p2["hs_horizon"]
    is_quiet = p2["is_quiet"].bool()
    is_mlh = p2["is_endgame_mlh"].bool()
    is_tac = p2["is_tactical"].bool()
    is_opp = p2["is_opponent_child"].bool()

    for name, ten in (("cp_eval", cp_eval), ("qsearch_cp", q_cp), ("wdl_z", wdl_z), ("nnue_win_prob", nnue_p), ("bellman_dist", bell_d)):
        if not torch.isfinite(ten).all():
            _fail_v9(f"Non-finite values in p2_policy_value['{name}']")
    if bool(((wdl_z < 0.0) | (wdl_z > 1.0)).any().item()):
        _fail_v9("wdl_z out of [0.0, 1.0]")
    if bool(((nnue_p <= 0.0) | (nnue_p >= 1.0)).any().item()):
        _fail_v9("nnue_win_prob out of (0.0, 1.0)")

    # Rubik hard-tail & Bellman VI audit across sizes 2..7
    rubik_stats: dict[str, Any] = {}
    for size in (2, 3, 4, 5, 6, 7):
        d_name = f"rubik_{size}x{size}"
        d_id = V9_DOMAIN_TO_ID[d_name]
        m = dom == d_id
        if not m.any():
            continue
        if has_hs[m].any() and int(hs_h[m & has_hs].max().item()) > 8:
            _fail_v9(f"{d_name} hs_horizon > 8")
        lo_d, hi_d = RUBIK_HARD_DEPTH_BOUNDS[size]
        inv_sub = inv_d[m]
        bell_sub = bell_d[m]
        dist_sub = dist[m]
        if int(inv_sub.min().item()) < lo_d or int(inv_sub.max().item()) > hi_d:
            _fail_v9(f"{d_name} inv_dist [{int(inv_sub.min().item())}, {int(inv_sub.max().item())}] outside [{lo_d}, {hi_d}]")
        if bool((bell_sub < 1.0 - 1e-4).any().item()):
            _fail_v9(f"{d_name} bellman_dist < 1.0")
        if bool((bell_sub > inv_sub.float() + 1e-3).any().item()):
            _fail_v9(f"{d_name} bellman_dist exceeds inv_dist upper bound")
        if size == 2 and (int(dist_sub.min().item()) < 7 or int(dist_sub.max().item()) > 11):
            _fail_v9(f"rubik_2x2 dist_to_goal outside [7, 11]")
        rubik_stats[d_name] = {
            "count": int(m.sum().item()),
            "inv_dist_min": int(inv_sub.min().item()),
            "inv_dist_max": int(inv_sub.max().item()),
            "mean_inv_dist": round(float(inv_sub.float().mean().item()), 4),
            "mean_bellman_dist": round(float(bell_sub.mean().item()), 4),
        }

    # Chess & Chess960 4-way composition (30/25/30/15), quiet <= 65 cp, NNUE consistency, canonical POV
    chess_stats: dict[str, Any] = {}
    for d_name in ("chess", "chess960"):
        d_id = V9_DOMAIN_TO_ID[d_name]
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
            _fail_v9(f"{d_name} 4-way partition mismatch: {n_tr}+{n_op}+{n_q}+{n_eg} != {n_c}")

        tr_f = n_tr / float(n_c)
        op_f = n_op / float(n_c)
        q_f = n_q / float(n_c)
        eg_f = n_eg / float(n_c)
        if not (0.24 <= tr_f <= 0.36):
            _fail_v9(f"{d_name} tactical_root_frac={tr_f:.3f} outside [0.24, 0.36]")
        if not (0.20 <= op_f <= 0.30):
            _fail_v9(f"{d_name} opponent_child_frac={op_f:.3f} outside [0.20, 0.30]")
        if not (0.24 <= q_f <= 0.36):
            _fail_v9(f"{d_name} quiet_frac={q_f:.3f} outside [0.24, 0.36]")
        if not (0.10 <= eg_f <= 0.20):
            _fail_v9(f"{d_name} endgame_mlh_frac={eg_f:.3f} outside [0.10, 0.20]")

        q_diffs = (cp_eval[quiet_m] - q_cp[quiet_m]).abs()
        max_q_diff = float(q_diffs.max().item()) if n_q > 0 else 0.0
        if max_q_diff > V9_QUIET_THRESHOLD_CP + 1e-2:
            _fail_v9(f"{d_name} quiet filter violated: max |cp - qsearch| = {max_q_diff:.2f} > {V9_QUIET_THRESHOLD_CP}")
        if n_q > 0 and bool((cp_eval[quiet_m].abs() >= V9_VALUE_KNOWN_WIN_CP).any().item()):
            _fail_v9(f"{d_name} quiet pool contains |cp_eval| >= {V9_VALUE_KNOWN_WIN_CP}")

        # Verify precomputed NNUE soft targets match formula
        p_cp_exp = torch.sigmoid(torch.clamp(cp_eval[m] / V9_NNUE_CP_SCALE, min=-12.0, max=12.0))
        nnue_exp = torch.clamp(V9_NNUE_LAMBDA * p_cp_exp + (1.0 - V9_NNUE_LAMBDA) * wdl_z[m], min=1e-4, max=1.0 - 1e-4)
        max_nnue_err = float((nnue_p[m] - nnue_exp).abs().max().item())
        if max_nnue_err > 1e-3:
            _fail_v9(f"{d_name} nnue_win_prob mismatch: max err={max_nnue_err:.5f}")

        tr_val_mean = float(val[tac_root_m].mean().item())
        opp_val_mean = float(val[opp_m].mean().item())
        if tr_val_mean <= 0.10:
            _fail_v9(f"{d_name} tactical_root mean value {tr_val_mean:.3f} <= 0.10")
        if opp_val_mean >= -0.10:
            _fail_v9(f"{d_name} opponent_child mean value {opp_val_mean:.3f} >= -0.10")

        exp_var_tok = VAR_CHESS_960 if d_name == "chess960" else VAR_CHESS_STD
        if bool((p2["obs"][m, 1] != exp_var_tok).any().item()):
            _fail_v9(f"{d_name} P2 obs variant token mismatch")

        q_cp_vals = cp_eval[quiet_m]
        qw_f = float((q_cp_vals >= 75.0).float().mean().item()) if n_q > 0 else 0.0
        qd_f = float(((q_cp_vals > -75.0) & (q_cp_vals < 75.0)).float().mean().item()) if n_q > 0 else 0.0
        ql_f = float((q_cp_vals <= -75.0).float().mean().item()) if n_q > 0 else 0.0
        if min(qw_f, ql_f) < 0.15 or qd_f < 0.06:
            _fail_v9(f"{d_name} quiet WDL imbalance: W={qw_f:.3f}, D={qd_f:.3f}, L={ql_f:.3f}")

        chess_stats[d_name] = {
            "count": n_c,
            "tactical_root_frac": round(tr_f, 4),
            "opponent_child_frac": round(op_f, 4),
            "quiet_frac": round(q_f, 4),
            "endgame_mlh_frac": round(eg_f, 4),
            "quiet_max_abs_cp_qsearch_diff": round(max_q_diff, 2),
            "max_nnue_target_err": round(max_nnue_err, 6),
            "quiet_wdl": {"win": round(qw_f, 4), "draw": round(qd_f, 4), "loss": round(ql_f, 4)},
            "tactical_root_mean_val": round(tr_val_mean, 4),
            "opponent_child_mean_val": round(opp_val_mean, 4),
            "var_token_verified": True,
        }

    legal_best_ok = True
    if path_ref is not None:
        trainer_d = load_corpus_v9_for_trainer(path_ref, workers=workers)
        p2_leg = trainer_d["p2_legal"]
        best_a = p2["best_action"].unsqueeze(-1)
        in_leg = (p2_leg == best_a).any(dim=-1)
        if not bool(in_leg.all().item()):
            _fail_v9(f"Legal-mask sanity violated on {int((~in_leg).sum().item())} rows")
        goal_true, _ = _domain_goal_tables_v9()
        if not torch.equal(trainer_d["p2_goal"], goal_true[dom]):
            _fail_v9("p2_goal mismatch: canonical 76/73 POV violated")

    report: dict[str, Any] = {
        "schema_version": V9_SCHEMA_VERSION,
        "audit_passed": True,
        "meta": corpus.get("meta", {}),
        "n_p1": int(p1["obs_seq"].shape[0]),
        "n_p2": int(p2["obs"].shape[0]),
        "heldout_overlap": h_overlap,
        "dev_overlap": d_overlap,
        "unique_p2_hashes": len(all_hash_set),
        "legal_best_action_all_valid": legal_best_ok,
        "rubik_stats": rubik_stats,
        "chess_stats": chess_stats,
        **t_rep,
        **hs_rep,
        **prob_rep,
        **val_rep,
    }

    if audit_path is not None:
        ap_out = Path(audit_path)
        ap_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_a = ap_out.with_name(f"{ap_out.stem}.{os.getpid()}.json.tmp")
        tmp_a.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_a, ap_out)

    return report


def build_or_load_corpus_v9(
    cache_dir: str | Path | None = None,
    profile: str = "full",
    quotas: dict[str, tuple[int, int]] | None = None,
    seed: int = V9_SEED,
    workers: int | None = None,
    sf_depth_min: int = 12,
    sf_depth_max: int = 14,
    stockfish_path: str | None = None,
    auto_install_stockfish: bool = True,
    output_path: str | Path | None = None,
    output_filename: str = "",
    heldout_cache_path: str | Path | None = None,
    heldout67_cache_path: str | Path | None = None,
    include_dev_hashes: bool = True,
    audit_path: str | Path | None = None,
    run_audit: bool = True,
    run_gpu_bellman: bool = True,
    overwrite: bool = False,
) -> tuple[dict[str, Any], Path, dict[str, Any] | None]:
    if quotas is not None:
        q_map = quotas
        prof_tag = profile
    else:
        if profile not in V9_PROFILES:
            raise ValueError(f"Unknown profile '{profile}'. Expected one of {list(V9_PROFILES)}")
        q_map = V9_PROFILES[profile]
        prof_tag = profile
        if prof_tag == "smoke":
            sf_depth_min = min(sf_depth_min, 4)
            sf_depth_max = min(sf_depth_max, 4)

    if output_path is not None:
        out_path = Path(output_path)
        cdir = Path(cache_dir) if cache_dir is not None else out_path.parent
    else:
        cdir = Path(cache_dir) if cache_dir is not None else Path("/content")
        fname = output_filename or (f"corpus_v9_{prof_tag}.pt" if prof_tag != "full" else "corpus_v9.pt")
        out_path = cdir / fname

    cdir.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    a_path = Path(audit_path) if audit_path is not None else out_path.with_name(f"{out_path.stem}_audit.json")

    exp_p1 = sum(v[0] for v in q_map.values())
    exp_p2 = sum(v[1] for v in q_map.values())
    if workers is not None and workers > 0:
        n_workers = int(workers)
    elif prof_tag == "smoke":
        n_workers = min(4, os.cpu_count() or 2)
    else:
        n_workers = min(12, os.cpu_count() or 4)

    h_path = Path(heldout_cache_path) if heldout_cache_path is not None else (cdir / "heldout_280.pkl")
    h67_path = Path(heldout67_cache_path) if heldout67_cache_path is not None else (cdir / "heldout_rubik_6x6_7x7.pkl")
    d_path = cdir / "dev_suite_v9.pkl"
    heldout_hashes, dev_hashes = extract_v9_forbidden_hashes(
        heldout_cache_path=h_path,
        heldout67_cache_path=h67_path,
        include_dev_hashes=include_dev_hashes,
        dev_episodes_per_bucket=12,
        dev_cache_path=d_path,
    )
    forbidden_hashes = heldout_hashes | dev_hashes

    if (not overwrite) and out_path.is_file():
        loaded = torch.load(str(out_path), map_location="cpu", weights_only=True)
        p1_n = int(loaded["p1_transitions"]["obs_seq"].shape[0])
        p2_n = int(loaded["p2_policy_value"]["obs"].shape[0])
        if p1_n >= exp_p1 and p2_n >= exp_p2 and int(loaded.get("meta", {}).get("schema_version", 0)) == V9_SCHEMA_VERSION:
            print(f"[corpus_v9] Loaded cached {out_path.name}: P1={p1_n:,}, P2={p2_n:,}", flush=True)
            build_or_load_legal_cache_v9(out_path, p2=loaded["p2_policy_value"], workers=n_workers, save_cache=True)
            audit_rep = (
                audit_corpus_v9(
                    out_path,
                    heldout_hashes=heldout_hashes,
                    dev_hashes=dev_hashes,
                    audit_path=a_path,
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
        f"[corpus_v9] Building profile={prof_tag} (P1={exp_p1:,}, P2={exp_p2:,}) | "
        f"Stockfish={'found: ' + sf_bin if sf_bin else 'fallback'} (depth={sf_depth_min}..{sf_depth_max}) | "
        f"workers={n_workers} | forbidden_hashes={len(forbidden_hashes)}",
        flush=True,
    )

    if prof_tag == "smoke":
        splits_map = {d: 1 for d in V9_DOMAINS}
    elif prof_tag == "medium":
        splits_map = {d: max(2, min(4, n_workers)) for d in V9_DOMAINS}
    else:
        splits_map = {
            "rubik_2x2": max(2, min(6, n_workers)),
            "rubik_3x3": max(2, min(8, n_workers)),
            "rubik_4x4": max(2, min(6, n_workers)),
            "rubik_5x5": max(2, min(6, n_workers)),
            "rubik_6x6": max(2, min(8, n_workers)),
            "rubik_7x7": max(2, min(8, n_workers)),
            "chess": max(2, min(12, n_workers)),
            "chess960": max(2, min(12, n_workers)),
            "draughts100": 1,
        }

    ordered_domains = ("chess", "chess960", "rubik_7x7", "rubik_6x6", "rubik_5x5", "rubik_4x4", "rubik_3x3", "rubik_2x2")
    all_tasks: list[tuple[str, Any]] = []
    expected_shards: list[Path] = []

    for d_name in ordered_domains:
        if d_name not in q_map:
            continue
        p1_tot, p2_tot = q_map[d_name]
        if p1_tot <= 0 and p2_tot <= 0:
            continue
        d_idx = V9_DOMAIN_TO_ID[d_name]
        splits = min(splits_map[d_name], max(1, min(max(1, p1_tot), max(1, p2_tot))))
        p1_parts = _split_counts(p1_tot, splits) if p1_tot > 0 else [0] * splits
        p2_parts = _split_counts(p2_tot, splits) if p2_tot > 0 else [0] * splits
        for s_i in range(splits):
            w_seed = seed + d_idx * 100_000 + s_i * 977
            sp = shard_dir / f"{d_name}_s{s_i:02d}_seed{w_seed}.pt"
            expected_shards.append(sp)
            if overwrite and sp.is_file():
                sp.unlink()
            elif _shard_is_valid_v9(sp, p1_parts[s_i], p2_parts[s_i]):
                continue
            if d_name == "rubik_2x2":
                all_tasks.append(("r2", (p1_parts[s_i], p2_parts[s_i], w_seed, str(sp), str(cdir), forbidden_hashes)))
            elif d_name.startswith("rubik_"):
                sz = int(d_name.split("_")[1][0])
                all_tasks.append(("rn", (sz, p1_parts[s_i], p2_parts[s_i], w_seed, str(sp), forbidden_hashes)))
            elif d_name in ("chess", "chess960"):
                all_tasks.append(
                    ("ch", (d_name, p1_parts[s_i], p2_parts[s_i], w_seed, str(sp), sf_bin, sf_depth_min, sf_depth_max, forbidden_hashes))
                )

    if all_tasks:
        if n_workers <= 1:
            for done_i, task in enumerate(all_tasks, 1):
                done_path = _dispatch_v9_task(task)
                if done_i % 4 == 0 or done_i == len(all_tasks):
                    print(
                        f"[corpus_v9] shards {done_i}/{len(all_tasks)} ({time.perf_counter()-t0:.1f}s) last={Path(done_path).name}",
                        flush=True,
                    )
        else:
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
                futs = [ex.submit(_dispatch_v9_task, t) for t in all_tasks]
                for done_i, fut in enumerate(as_completed(futs), 1):
                    done_path = fut.result()
                    if done_i % 4 == 0 or done_i == len(all_tasks):
                        print(
                            f"[corpus_v9] shards {done_i}/{len(all_tasks)} ({time.perf_counter()-t0:.1f}s) last={Path(done_path).name}",
                            flush=True,
                        )

    loaded_shards = [torch.load(str(sp), map_location="cpu", weights_only=True) for sp in expected_shards]
    p1_dict = {k: torch.cat([sd[f"p1_{k}"] for sd in loaded_shards], dim=0) for k in V9_P1_KEYS}
    p2_dict = {k: torch.cat([sd[f"p2_{k}"] for sd in loaded_shards], dim=0) for k in V9_P2_KEYS}

    vi_stats: dict[str, Any] = {}
    if run_gpu_bellman:
        t_vi = time.perf_counter()
        vi_stats = run_deepcubea_2round_gpu_bellman_vi(p2_dict, seed=seed)
        print(f"[corpus_v9] 2-round GPU DeepCubeA Bellman VI finished in {time.perf_counter()-t_vi:.1f}s: {vi_stats}", flush=True)

    dt_build = time.perf_counter() - t0
    corpus_obj: dict[str, Any] = {
        "p1_transitions": p1_dict,
        "p2_policy_value": p2_dict,
        "meta": {
            "schema_version": V9_SCHEMA_VERSION,
            "domain_names": list(V9_DOMAINS),
            "profile": prof_tag,
            "seed": seed,
            "n_p1": int(p1_dict["obs_seq"].shape[0]),
            "n_p2": int(p2_dict["obs"].shape[0]),
            "heldout_hash_count": len(heldout_hashes),
            "dev_hash_count": len(dev_hashes),
            "stockfish_path": sf_bin or "fallback_minimax",
            "sf_depth_min": sf_depth_min,
            "sf_depth_max": sf_depth_max,
            "quiet_threshold_cp": V9_QUIET_THRESHOLD_CP,
            "value_known_win_cp": V9_VALUE_KNOWN_WIN_CP,
            "nnue_lambda": V9_NNUE_LAMBDA,
            "nnue_cp_scale": V9_NNUE_CP_SCALE,
            "nnue_gamma": V9_NNUE_GAMMA,
            "bellman_vi_rounds": 2 if run_gpu_bellman else 0,
            "bellman_vi_stats": vi_stats,
            "build_seconds": round(dt_build, 2),
        },
    }
    tmp_out = out_path.with_name(f"{out_path.stem}.{os.getpid()}.pt.tmp")
    torch.save(corpus_obj, str(tmp_out))
    os.replace(tmp_out, out_path)

    _, _, lc_path = build_or_load_legal_cache_v9(
        out_path, p2=p2_dict, workers=n_workers, save_cache=True, force_rebuild=True
    )
    print(
        f"[corpus_v9] Built {out_path.name} ({prof_tag}) in {dt_build:.1f}s -> "
        f"P1={p1_dict['obs_seq'].shape[0]:,}, P2={p2_dict['obs'].shape[0]:,}, legal_cache={lc_path.name}",
        flush=True,
    )

    audit_rep: dict[str, Any] | None = None
    if run_audit:
        audit_rep = audit_corpus_v9(
            out_path,
            heldout_hashes=heldout_hashes,
            dev_hashes=dev_hashes,
            audit_path=a_path,
            workers=n_workers,
        )
        print(f"[corpus_v9] Audit PASSED -> written to {a_path}", flush=True)

    return corpus_obj, out_path, audit_rep


def push_corpus_v9_to_hf(
    corpus_path: str | Path,
    audit_path: str | Path,
    hf_repo: str = "goodmai/basalt-ts-v3-solver",
    hf_path_prefix: str = "datasets/corpus_v9/",
) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    cp = Path(corpus_path)
    lc = cp.with_suffix(".legal_cache.pt")
    ap_f = Path(audit_path)
    prefix = hf_path_prefix.strip("/")
    if prefix:
        prefix += "/"

    for fpath in (cp, lc, ap_f):
        if not fpath.is_file():
            continue
        api.upload_file(
            path_or_fileobj=str(fpath),
            path_in_repo=f"{prefix}{fpath.name}",
            repo_id=hf_repo,
            repo_type="model",
            commit_message=f"Upload Corpus v9 artifact {fpath.name}",
        )
        print(f"[corpus_v9] Uploaded {fpath.name} -> https://huggingface.co/{hf_repo}/blob/main/{prefix}{fpath.name}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TS-25 Corpus v9 Hard-Tail Rubik DeepCubeA + NNUE Chess/Chess960 Builder")
    parser.add_argument("--cache-dir", default="/content/ts17_cache")
    parser.add_argument("--output", default="/content/corpus_v9.pt")
    parser.add_argument("--output-filename", default="")
    parser.add_argument("--audit-path", default="")
    parser.add_argument("--profile", choices=["smoke", "medium", "full"], default="full")
    parser.add_argument("--seed", type=int, default=V9_SEED)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--stockfish", default="")
    parser.add_argument("--sf-depth-min", type=int, default=12)
    parser.add_argument("--sf-depth-max", type=int, default=14)
    parser.add_argument("--no-auto-stockfish", action="store_true")
    parser.add_argument("--heldout-path", default="")
    parser.add_argument("--heldout67-path", default="")
    parser.add_argument("--no-dev-hashes", action="store_true")
    parser.add_argument("--skip-audit", action="store_true")
    parser.add_argument("--no-gpu-bellman", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--push-hf", action="store_true")
    parser.add_argument("--hf-repo", default="goodmai/basalt-ts-v3-solver")
    parser.add_argument("--hf-path-prefix", default="datasets/corpus_v9/")
    args = parser.parse_args(argv)

    _, out_path, audit_rep = build_or_load_corpus_v9(
        cache_dir=args.cache_dir or None,
        profile=args.profile,
        seed=args.seed,
        workers=args.workers if args.workers > 0 else None,
        sf_depth_min=args.sf_depth_min,
        sf_depth_max=args.sf_depth_max,
        stockfish_path=args.stockfish or None,
        auto_install_stockfish=(not args.no_auto_stockfish),
        output_path=args.output or None,
        output_filename=args.output_filename,
        heldout_cache_path=args.heldout_path or None,
        heldout67_cache_path=args.heldout67_path or None,
        include_dev_hashes=(not args.no_dev_hashes),
        audit_path=args.audit_path or None,
        run_audit=(not args.skip_audit),
        run_gpu_bellman=(not args.no_gpu_bellman),
        overwrite=args.overwrite,
    )
    a_path = Path(args.audit_path) if args.audit_path else out_path.with_name(f"{out_path.stem}_audit.json")
    if audit_rep is not None:
        print(
            f"[corpus_v9] Audit summary: audit_passed={audit_rep['audit_passed']} "
            f"P1={audit_rep['n_p1']:,}, P2={audit_rep['n_p2']:,}, "
            f"heldout_overlap={audit_rep['heldout_overlap']}, dev_overlap={audit_rep['dev_overlap']}",
            flush=True,
        )
    if args.push_hf:
        push_corpus_v9_to_hf(out_path, a_path, hf_repo=args.hf_repo, hf_path_prefix=args.hf_path_prefix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

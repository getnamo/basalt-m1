from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import pickle
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from envs_unified import (
    ACTION_COUNT,
    GOAL_LENGTH,
    OBS_LENGTH,
    ChessEnv,
    Draughts100Env,
    EvalEpisodeSpec,
    RubikEnv,
    generate_chess_puzzle,
    generate_draughts100_puzzle,
    rubik_inverse_action,
    solve_chess,
    solve_draughts100,
)
from rubik_complete_solver import (
    _normalize_unified_moves,
    commuting_first_moves,
    solve_rubik_complete,
)

BUCKETS: list[str] = [
    "rubik_2x2",
    "rubik_3x3",
    "rubik_4x4",
    "rubik_5x5",
    "draughts100",
    "chess",
    "chess960",
]
EXTENDED_BUCKETS: list[str] = BUCKETS + ["rubik_6x6", "rubik_7x7"]
BUCKET_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(BUCKETS)}

MAX_P1_LEN = 8
MAX_LEGAL_PACK = 128
MAX_ALT_TARGETS = 6

# Curriculum stage -> Rubik scramble depth range & board difficulties
RUBIK_STAGE_DEPTHS: dict[int, tuple[int, int]] = {
    0: (1, 3),
    1: (1, 6),
    2: (1, 10),
    3: (1, 16),
    4: (1, 22),
}


@dataclass
class HeldOutEpisode:
    bucket: str
    env_name: str
    difficulty: str
    difficulty_level: int
    env: Any
    oracle_action: int
    oracle_distance: float
    oracle_value: float
    is_tactical: bool
    max_steps: int
    solution_path: list[int] | None = None


def build_fixed_eval_suite(
    episodes_per_bucket: int = 40,
    seed: int = 20261203,
) -> list[HeldOutEpisode]:
    rng = random.Random(seed)
    suite: list[HeldOutEpisode] = []

    # 1. Rubik 2x2..5x5: exact depths 1..8 stratified evenly (5 per depth at 40/bucket)
    for size in (2, 3, 4, 5):
        bucket = f"rubik_{size}x{size}"
        for idx in range(episodes_per_bucket):
            depth = (idx % 8) + 1
            env, inv_sol = RubikEnv.scramble(size=size, depth=depth, rng=rng)
            if size in (2, 3):
                sol = solve_rubik_complete(size, env.stickers)
                if len(sol) > len(inv_sol):
                    sol = inv_sol
            else:
                sol = _normalize_unified_moves(inv_sol, size)
            if not sol:
                sol = inv_sol
            d_star = float(len(sol))
            diff_lbl = "easy" if depth <= 3 else ("medium" if depth <= 6 else "hard")
            suite.append(
                HeldOutEpisode(
                    bucket=bucket,
                    env_name="rubik",
                    difficulty=diff_lbl,
                    difficulty_level=depth,
                    env=env,
                    oracle_action=sol[0],
                    oracle_distance=d_star,
                    oracle_value=max(-1.0, 1.0 - 2.0 * d_star / 20.0),
                    is_tactical=False,
                    max_steps=max(10, int(d_star) * 2 + 4),
                    solution_path=list(sol),
                )
            )

    # 2. Draughts100: realistic piece ranges across easy / medium / hard
    piece_tiers = [(3, 6, 2, "easy"), (7, 13, 2, "medium"), (14, 22, 3, "hard")]
    for idx in range(episodes_per_bucket):
        p_lo, p_hi, s_d, diff_lbl = piece_tiers[idx % 3]
        env, act, val, dist = generate_draughts100_puzzle(p_lo, p_hi, rng, search_depth=s_d)
        suite.append(
            HeldOutEpisode(
                bucket="draughts100",
                env_name="draughts100",
                difficulty=diff_lbl,
                difficulty_level=(idx % 3) + 1,
                env=env,
                oracle_action=act,
                oracle_distance=dist,
                oracle_value=val,
                is_tactical=env.is_tactical(act),
                max_steps=24,
            )
        )

    # 3. Rapid Chess & Chess960: tactical depths 1..3
    diff_labels = {1: "easy", 2: "medium", 3: "hard"}
    for is960, bucket in ((False, "chess"), (True, "chess960")):
        for idx in range(episodes_per_bucket):
            diff = (idx % 3) + 1
            s_d = 1 if diff == 1 else (2 if diff == 2 else 3)
            env, act, val, dist = generate_chess_puzzle(is960, diff, rng, search_depth=s_d)
            suite.append(
                HeldOutEpisode(
                    bucket=bucket,
                    env_name=bucket,
                    difficulty=diff_labels[diff],
                    difficulty_level=diff,
                    env=env,
                    oracle_action=act,
                    oracle_distance=dist,
                    oracle_value=val,
                    is_tactical=env.is_tactical(act),
                    max_steps=20,
                )
            )

    return suite


def build_or_load_heldout_280(
    cache_path: str | Path,
    episodes_per_bucket: int = 40,
    seed: int = 20261203,
) -> list[HeldOutEpisode]:
    p = Path(cache_path)
    if p.exists():
        with p.open("rb") as f:
            data = pickle.load(f)
        if isinstance(data, list) and len(data) == episodes_per_bucket * len(BUCKETS):
            return data
    suite = build_fixed_eval_suite(episodes_per_bucket=episodes_per_bucket, seed=seed)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as f:
        pickle.dump(suite, f)
    return suite


def build_rubik_6x6_7x7_eval_suite(
    episodes_per_bucket: int = 40,
    seed: int = 20261206,
) -> list[HeldOutEpisode]:
    rng = random.Random(seed)
    suite: list[HeldOutEpisode] = []
    for size in (6, 7):
        bucket = f"rubik_{size}x{size}"
        for idx in range(episodes_per_bucket):
            depth = (idx % 8) + 1
            env, inv_sol = RubikEnv.scramble(size=size, depth=depth, rng=rng)
            sol = _normalize_unified_moves(inv_sol, size) or inv_sol
            d_star = float(len(sol))
            diff_lbl = "easy" if depth <= 3 else ("medium" if depth <= 6 else "hard")
            suite.append(
                HeldOutEpisode(
                    bucket=bucket,
                    env_name="rubik",
                    difficulty=diff_lbl,
                    difficulty_level=depth,
                    env=env,
                    oracle_action=sol[0],
                    oracle_distance=d_star,
                    oracle_value=max(-1.0, 1.0 - 2.0 * d_star / 20.0),
                    is_tactical=False,
                    max_steps=max(16, int(d_star) * 2 + 4),
                    solution_path=list(sol),
                )
            )
    return suite


def build_or_load_rubik_6x6_7x7_heldout(
    cache_path: str | Path,
    episodes_per_bucket: int = 40,
    seed: int = 20261206,
) -> list[HeldOutEpisode]:
    p = Path(cache_path)
    if p.exists():
        with p.open("rb") as f:
            data = pickle.load(f)
        if isinstance(data, list) and len(data) == episodes_per_bucket * 2:
            return data
    suite = build_rubik_6x6_7x7_eval_suite(episodes_per_bucket=episodes_per_bucket, seed=seed)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as f:
        pickle.dump(suite, f)
    return suite


def _pack_legal_actions(legal: list[int], oracle_primary: int, alts: list[int]) -> np.ndarray:
    arr = np.full((MAX_LEGAL_PACK,), -1, dtype=np.int16)
    if not legal:
        arr[0] = oracle_primary
        return arr
    if len(legal) <= MAX_LEGAL_PACK:
        arr[: len(legal)] = np.asarray(legal, dtype=np.int16)
        return arr
    must = [oracle_primary] + [a for a in alts if a != oracle_primary]
    must_set = set(must)
    rest = [a for a in legal if a not in must_set]
    merged = (must + rest)[:MAX_LEGAL_PACK]
    arr[: len(merged)] = np.asarray(merged, dtype=np.int16)
    return arr


def _pack_alt_targets(primary: int, alts: list[int]) -> tuple[np.ndarray, np.ndarray]:
    acts = np.full((MAX_ALT_TARGETS,), -1, dtype=np.int16)
    probs = np.zeros((MAX_ALT_TARGETS,), dtype=np.float16)
    uniq = []
    for a in [primary] + alts:
        if a >= 0 and a not in uniq:
            uniq.append(a)
        if len(uniq) >= MAX_ALT_TARGETS:
            break
    if not uniq:
        uniq = [primary]
    k = len(uniq)
    acts[:k] = np.asarray(uniq, dtype=np.int16)
    probs[:k] = np.float16(0.95 / float(k))
    return acts, probs


def _pack_weighted_targets(scored_moves: list[tuple[int, float]]) -> tuple[np.ndarray, np.ndarray]:
    acts = np.full((MAX_ALT_TARGETS,), -1, dtype=np.int16)
    probs = np.zeros((MAX_ALT_TARGETS,), dtype=np.float16)
    if not scored_moves:
        return acts, probs
    dedup: list[tuple[int, float]] = []
    seen: set[int] = set()
    for a, sc in scored_moves:
        if a >= 0 and a not in seen:
            seen.add(a)
            dedup.append((int(a), float(sc)))
        if len(dedup) >= MAX_ALT_TARGETS:
            break
    best_sc = dedup[0][1]
    raw_w: list[float] = []
    for _, sc in dedup:
        if best_sc >= 500.0 and sc < 500.0:
            raw_w.append(0.03 if sc >= 0.0 else 0.005)
        else:
            raw_w.append(float(np.exp(max(-20.0, (sc - best_sc) / 1.5))))
    s_w = sum(raw_w)
    if s_w <= 0.0:
        raw_w = [1.0] + [0.0] * (len(dedup) - 1)
        s_w = 1.0
    for idx, ((a, _), w) in enumerate(zip(dedup, raw_w)):
        acts[idx] = a
        probs[idx] = np.float16(0.95 * w / s_w)
    return acts, probs


def rank_chess_top_moves(
    env: ChessEnv,
    search_depth: int = 3,
    top_k: int = 3,
    known_best: tuple[int, float] | None = None,
) -> list[tuple[int, float]]:
    amap = env.legal_action_map()
    if not amap:
        return []
    if known_best is not None and known_best[0] in amap:
        best_act, best_val = int(known_best[0]), float(known_best[1])
    else:
        best_act_opt, best_val = solve_chess(env, depth=search_depth)
        if best_act_opt is None:
            return []
        best_act = int(best_act_opt)
    if len(amap) == 1:
        return [(best_act, float(best_val))]

    others = [a for a in amap if a != best_act]
    others.sort(
        key=lambda a: (
            0 if env.board.gives_check(amap[a]) else (1 if env.board.is_capture(amap[a]) else 2)
        )
    )
    scored: list[tuple[int, float]] = [(best_act, float(best_val))]
    for act in others[:4]:
        nxt = env.clone(fast=True)
        out, _ = nxt.step(act)
        if out == "side_to_move_lost":
            val = 1000.0 + float(search_depth)
        elif out == "draw":
            val = 0.0
        else:
            _, opp_best = solve_chess(nxt, depth=1)
            val = -float(opp_best)
        scored.append((act, val))
    scored.sort(key=lambda kv: (1 if kv[0] == best_act and kv[1] >= best_val - 1e-6 else 0, kv[1]), reverse=True)
    return scored[:top_k]


def _gen_rubik_worker(args: tuple[int, int, int, int, int]) -> dict[str, np.ndarray]:
    size, n_p1_target, n_p2_target, worker_seed, full_reduction_budget = args
    rng = random.Random(worker_seed)
    b_id = BUCKET_TO_ID[f"rubik_{size}x{size}"]

    p1_obs = np.zeros((n_p1_target, MAX_P1_LEN + 1, OBS_LENGTH), dtype=np.uint8)
    p1_goal = np.zeros((n_p1_target, GOAL_LENGTH), dtype=np.uint8)
    p1_act = np.zeros((n_p1_target, MAX_P1_LEN), dtype=np.int16)
    p1_tchg = np.zeros((n_p1_target, MAX_P1_LEN), dtype=np.uint8)
    p1_vtrans = np.zeros((n_p1_target, MAX_P1_LEN), dtype=np.float32)
    p1_vmacro = np.zeros((n_p1_target, 3), dtype=np.float32)
    p1_vterm = np.zeros((n_p1_target,), dtype=np.float32)
    p1_tidx = np.full((n_p1_target,), -1, dtype=np.int16)
    p1_win = np.ones((n_p1_target, MAX_P1_LEN + 1), dtype=np.float32)
    p1_lose = np.zeros((n_p1_target, MAX_P1_LEN + 1), dtype=np.float32)
    p1_2p = np.zeros((n_p1_target,), dtype=np.float32)
    p1_bkt = np.full((n_p1_target,), b_id, dtype=np.uint8)
    p1_stg = np.zeros((n_p1_target,), dtype=np.uint8)

    p2_obs = np.zeros((n_p2_target, OBS_LENGTH), dtype=np.uint8)
    p2_hs = np.zeros((n_p2_target, OBS_LENGTH), dtype=np.uint8)
    p2_goal = np.zeros((n_p2_target, GOAL_LENGTH), dtype=np.uint8)
    p2_legal = np.full((n_p2_target, MAX_LEGAL_PACK), -1, dtype=np.int16)
    p2_alts = np.full((n_p2_target, MAX_ALT_TARGETS), -1, dtype=np.int16)
    p2_alt_p = np.zeros((n_p2_target, MAX_ALT_TARGETS), dtype=np.float16)
    p2_val = np.zeros((n_p2_target,), dtype=np.float32)
    p2_dist = np.zeros((n_p2_target,), dtype=np.float32)
    p2_2p = np.zeros((n_p2_target,), dtype=np.float32)
    p2_tac = np.zeros((n_p2_target,), dtype=np.float32)
    p2_bkt = np.full((n_p2_target,), b_id, dtype=np.uint8)
    p2_stg = np.zeros((n_p2_target,), dtype=np.uint8)

    p1_i = 0
    p2_i = 0
    reductions_done = 0

    # Arbitrary scramble depth for staged full-reduction episodes
    full_depth_map = {2: 30, 3: 50, 4: 80, 5: 100}

    while p1_i < n_p1_target or p2_i < n_p2_target:
        # Decide whether to build a full staged reduction trajectory or curriculum inverse/optimal trajectory
        use_full = (reductions_done < full_reduction_budget) and (rng.random() < 0.25 or size in (2, 3))
        if use_full and size in (2, 3):
            stage = 4
            depth = rng.randint(6, full_depth_map[size])
            env, inv_sol = RubikEnv.scramble(size=size, depth=depth, rng=rng)
            sol = solve_rubik_complete(size, env.stickers)
            if not sol:
                sol = inv_sol
            reductions_done += 1
        elif use_full and size in (4, 5):
            stage = 4
            depth = rng.randint(18, full_depth_map[size])
            env, inv_sol = RubikEnv.scramble(size=size, depth=depth, rng=rng)
            sol = solve_rubik_complete(size, env.stickers)
            if not sol:
                sol = _normalize_unified_moves(inv_sol, size)
            reductions_done += 1
        else:
            stage = rng.randint(0, 4)
            d_lo, d_hi = RUBIK_STAGE_DEPTHS[stage]
            depth = rng.randint(d_lo, d_hi)
            env, inv_sol = RubikEnv.scramble(size=size, depth=depth, rng=rng)
            if size == 2:
                sol = solve_rubik_complete(2, env.stickers)
            elif size == 3 and depth >= 8:
                sol = solve_rubik_complete(3, env.stickers)
            else:
                sol = _normalize_unified_moves(inv_sol, size)
            if not sol:
                sol = inv_sol

        goal_tok = np.asarray(env.encode_goal(), dtype=np.uint8)
        # Replay solution once to collect states along path
        states_obs: list[np.ndarray] = [np.asarray(env.encode_obs(), dtype=np.uint8)]
        legals: list[list[int]] = [env.legal_actions()]
        cur = env.clone()
        for a in sol:
            cur.step(a)
            states_obs.append(np.asarray(cur.encode_obs(), dtype=np.uint8))
            legals.append(cur.legal_actions())

        sol_len = len(sol)
        if sol_len < 1:
            continue

        # Record Phase-1 windows (bias 50% to terminal tail reaching solved!)
        if p1_i < n_p1_target:
            n_windows = 1 if sol_len <= MAX_P1_LEN else min(3, 1 + sol_len // 12)
            for w_idx in range(n_windows):
                if p1_i >= n_p1_target:
                    break
                if sol_len <= MAX_P1_LEN:
                    start = 0
                elif w_idx == 0:
                    start = max(0, sol_len - rng.randint(2, MAX_P1_LEN))
                else:
                    start = rng.randint(0, sol_len - 1)
                step_cnt = min(MAX_P1_LEN, sol_len - start)
                p1_goal[p1_i] = goal_tok
                p1_stg[p1_i] = stage
                for off in range(MAX_P1_LEN + 1):
                    idx = min(start + off, sol_len)
                    p1_obs[p1_i, off] = states_obs[idx]
                for off in range(step_cnt):
                    p1_act[p1_i, off] = sol[start + off]
                    p1_vtrans[p1_i, off] = 1.0
                for slot, m in enumerate((2, 3, 4)):
                    if step_cnt >= m:
                        p1_vmacro[p1_i, slot] = 1.0
                if start + step_cnt == sol_len:
                    p1_vterm[p1_i] = 1.0
                    p1_tidx[p1_i] = step_cnt
                p1_i += 1

        # Record Phase-2 transitions along the solution
        if p2_i < n_p2_target:
            # On very long 4x4/5x5 reductions (~120 moves), subsample ~24 evenly-spaced+tail steps so dataset stays balanced
            if sol_len > 28:
                indices = sorted(set(list(range(max(0, sol_len - 12), sol_len)) + rng.sample(range(sol_len), 14)))
            else:
                indices = list(range(sol_len))
            for step_idx in indices:
                if p2_i >= n_p2_target:
                    break
                rem = sol_len - step_idx
                if rem <= 3:
                    st_tier = 0
                elif rem <= 6:
                    st_tier = 1
                elif rem <= 10:
                    st_tier = 2
                elif rem <= 16:
                    st_tier = 3
                else:
                    st_tier = 4
                fut_off = max(1, rem // 2)
                hs_idx = min(sol_len, step_idx + fut_off)
                suffix = sol[step_idx:]
                primary = suffix[0]
                alts = commuting_first_moves(suffix, size=size)
                acts_pk, probs_pk = _pack_alt_targets(primary, alts)
                p2_obs[p2_i] = states_obs[step_idx]
                p2_hs[p2_i] = states_obs[hs_idx]
                p2_goal[p2_i] = goal_tok
                p2_legal[p2_i] = _pack_legal_actions(legals[step_idx], primary, alts)
                p2_alts[p2_i] = acts_pk
                p2_alt_p[p2_i] = probs_pk
                p2_val[p2_i] = max(-1.0, 1.0 - 2.0 * float(rem) / 24.0)
                p2_dist[p2_i] = float(rem)
                p2_stg[p2_i] = st_tier
                p2_i += 1

    return {
        "p1_obs": p1_obs,
        "p1_goal": p1_goal,
        "p1_act": p1_act,
        "p1_tchg": p1_tchg,
        "p1_vtrans": p1_vtrans,
        "p1_vmacro": p1_vmacro,
        "p1_vterm": p1_vterm,
        "p1_tidx": p1_tidx,
        "p1_win": p1_win,
        "p1_lose": p1_lose,
        "p1_2p": p1_2p,
        "p1_bkt": p1_bkt,
        "p1_stg": p1_stg,
        "p2_obs": p2_obs,
        "p2_hs": p2_hs,
        "p2_goal": p2_goal,
        "p2_legal": p2_legal,
        "p2_alts": p2_alts,
        "p2_alt_p": p2_alt_p,
        "p2_val": p2_val,
        "p2_dist": p2_dist,
        "p2_2p": p2_2p,
        "p2_tac": p2_tac,
        "p2_bkt": p2_bkt,
        "p2_stg": p2_stg,
    }


def _gen_board_worker(args: tuple[str, int, int, int]) -> dict[str, np.ndarray]:
    bucket, n_p1_target, n_p2_target, worker_seed = args
    rng = random.Random(worker_seed)
    b_id = BUCKET_TO_ID[bucket]

    p1_obs = np.zeros((n_p1_target, MAX_P1_LEN + 1, OBS_LENGTH), dtype=np.uint8)
    p1_goal = np.zeros((n_p1_target, GOAL_LENGTH), dtype=np.uint8)
    p1_act = np.zeros((n_p1_target, MAX_P1_LEN), dtype=np.int16)
    p1_tchg = np.zeros((n_p1_target, MAX_P1_LEN), dtype=np.uint8)
    p1_vtrans = np.zeros((n_p1_target, MAX_P1_LEN), dtype=np.float32)
    p1_vmacro = np.zeros((n_p1_target, 3), dtype=np.float32)
    p1_vterm = np.zeros((n_p1_target,), dtype=np.float32)
    p1_tidx = np.full((n_p1_target,), -1, dtype=np.int16)
    p1_win = np.zeros((n_p1_target, MAX_P1_LEN + 1), dtype=np.float32)
    p1_lose = np.zeros((n_p1_target, MAX_P1_LEN + 1), dtype=np.float32)
    p1_2p = np.ones((n_p1_target,), dtype=np.float32)
    p1_bkt = np.full((n_p1_target,), b_id, dtype=np.uint8)
    p1_stg = np.zeros((n_p1_target,), dtype=np.uint8)

    p2_obs = np.zeros((n_p2_target, OBS_LENGTH), dtype=np.uint8)
    p2_hs = np.zeros((n_p2_target, OBS_LENGTH), dtype=np.uint8)
    p2_goal = np.zeros((n_p2_target, GOAL_LENGTH), dtype=np.uint8)
    p2_legal = np.full((n_p2_target, MAX_LEGAL_PACK), -1, dtype=np.int16)
    p2_alts = np.full((n_p2_target, MAX_ALT_TARGETS), -1, dtype=np.int16)
    p2_alt_p = np.zeros((n_p2_target, MAX_ALT_TARGETS), dtype=np.float16)
    p2_val = np.zeros((n_p2_target,), dtype=np.float32)
    p2_dist = np.zeros((n_p2_target,), dtype=np.float32)
    p2_2p = np.ones((n_p2_target,), dtype=np.float32)
    p2_tac = np.zeros((n_p2_target,), dtype=np.float32)
    p2_bkt = np.full((n_p2_target,), b_id, dtype=np.uint8)
    p2_stg = np.zeros((n_p2_target,), dtype=np.uint8)

    p1_i = 0
    p2_i = 0

    while p1_i < n_p1_target or p2_i < n_p2_target:
        stage = rng.randint(0, 4)
        if bucket == "draughts100":
            ranges = [(2, 5, 2), (4, 8, 2), (6, 12, 2), (10, 18, 2), (14, 24, 3)]
            p_lo, p_hi, s_d = ranges[stage]
            env, first_act, v0, d0 = generate_draughts100_puzzle(p_lo, p_hi, rng, search_depth=s_d)
            solve_fn = lambda st, d=s_d: solve_draughts100(st, depth=d)
        else:
            is960 = bucket == "chess960"
            diff = 1 if stage == 0 else (2 if stage <= 2 else 3)
            s_d = 1 if diff == 1 else (2 if diff == 2 else 3)
            env, first_act, v0, d0 = generate_chess_puzzle(is960, diff, rng, search_depth=s_d)
            solve_fn = lambda st, d=s_d: solve_chess(st, depth=d)

        goal_tok = np.asarray(env.encode_goal(solver_to_move=True), dtype=np.uint8)
        obs_seq = [np.asarray(env.encode_obs(), dtype=np.uint8)]
        acts: list[int] = []
        t_chg: list[bool] = []
        to_move_first: list[bool] = [True]
        legals_seq: list[list[int]] = []
        tac_seq: list[bool] = []
        val_seq: list[float] = [float(v0)]
        dist_seq: list[float] = [float(d0)]

        first_player = True
        cur_act: int | None = first_act
        cur_env = env.clone()
        for _ in range(MAX_P1_LEN):
            if cur_env.outcome != "ongoing":
                break
            if cur_act is None:
                if first_player:
                    cur_act, _ = solve_fn(cur_env)
                else:
                    # Opponent plays depth=1 defense so trajectory reflects real game continuation
                    cur_act, _ = (
                        solve_draughts100(cur_env, depth=1)
                        if bucket == "draughts100"
                        else solve_chess(cur_env, depth=1)
                    )
            if cur_act is None:
                break
            legals_seq.append(cur_env.legal_actions())
            tac_seq.append(bool(cur_env.is_tactical(cur_act)))
            acts.append(cur_act)
            out, chg = cur_env.step(cur_act)
            t_chg.append(chg)
            if chg:
                first_player = not first_player
            to_move_first.append(first_player)
            obs_seq.append(np.asarray(cur_env.encode_obs(), dtype=np.uint8))
            next_d = max(0.0, dist_seq[-1] - (1.0 if not chg or first_player else 0.0))
            dist_seq.append(next_d)
            if out == "side_to_move_lost":
                val_seq.append(-1.0)
            elif out == "draw":
                val_seq.append(0.0)
            else:
                denom = 6.0 if bucket == "draughts100" else 10.0
                val_seq.append(max(-1.0, min(1.0, cur_env.heuristic_eval() / denom)))
            cur_act = None

        step_cnt = len(acts)
        if step_cnt < 1:
            continue
        decisive = cur_env.outcome == "side_to_move_lost"
        winner_is_first = (not first_player) if decisive else True

        if p1_i < n_p1_target:
            p1_goal[p1_i] = goal_tok
            p1_stg[p1_i] = stage
            for off in range(MAX_P1_LEN + 1):
                idx = min(off, step_cnt)
                p1_obs[p1_i, off] = obs_seq[idx]
                if off <= step_cnt:
                    w_m = 1.0 if (to_move_first[idx] == winner_is_first) else 0.0
                    p1_win[p1_i, off] = w_m
                    p1_lose[p1_i, off] = 1.0 - w_m
            for off in range(step_cnt):
                p1_act[p1_i, off] = acts[off]
                p1_tchg[p1_i, off] = 1 if t_chg[off] else 0
                p1_vtrans[p1_i, off] = 1.0
            for slot, m in enumerate((2, 3, 4)):
                if step_cnt >= m:
                    p1_vmacro[p1_i, slot] = 1.0
            if decisive:
                p1_vterm[p1_i] = 1.0
                p1_tidx[p1_i] = step_cnt
            p1_i += 1

        # Add solver-turn transitions (and decisive final-winning moves) to Phase-2
        if p2_i < n_p2_target:
            for s_idx in range(step_cnt):
                if not to_move_first[s_idx]:
                    continue
                if p2_i >= n_p2_target:
                    break
                # Compute remaining moves to decisive win if decisive
                if decisive and winner_is_first:
                    rem_moves = float(max(1, (step_cnt - s_idx + 1) // 2))
                    t_val = 1.0
                else:
                    rem_moves = float(max(1.0, dist_seq[s_idx]))
                    t_val = float(val_seq[s_idx])
                hs_idx = min(step_cnt, s_idx + 1)
                acts_pk, probs_pk = _pack_alt_targets(acts[s_idx], [])
                p2_obs[p2_i] = obs_seq[s_idx]
                p2_hs[p2_i] = obs_seq[hs_idx]
                p2_goal[p2_i] = goal_tok
                p2_legal[p2_i] = _pack_legal_actions(legals_seq[s_idx], acts[s_idx], [])
                p2_alts[p2_i] = acts_pk
                p2_alt_p[p2_i] = probs_pk
                p2_val[p2_i] = t_val
                p2_dist[p2_i] = rem_moves
                p2_tac[p2_i] = 1.0 if tac_seq[s_idx] else 0.0
                p2_stg[p2_i] = stage
                p2_i += 1

    return {
        "p1_obs": p1_obs,
        "p1_goal": p1_goal,
        "p1_act": p1_act,
        "p1_tchg": p1_tchg,
        "p1_vtrans": p1_vtrans,
        "p1_vmacro": p1_vmacro,
        "p1_vterm": p1_vterm,
        "p1_tidx": p1_tidx,
        "p1_win": p1_win,
        "p1_lose": p1_lose,
        "p1_2p": p1_2p,
        "p1_bkt": p1_bkt,
        "p1_stg": p1_stg,
        "p2_obs": p2_obs,
        "p2_hs": p2_hs,
        "p2_goal": p2_goal,
        "p2_legal": p2_legal,
        "p2_alts": p2_alts,
        "p2_alt_p": p2_alt_p,
        "p2_val": p2_val,
        "p2_dist": p2_dist,
        "p2_2p": p2_2p,
        "p2_tac": p2_tac,
        "p2_bkt": p2_bkt,
        "p2_stg": p2_stg,
    }


def build_or_load_corpus_v3(
    cache_path: str | Path,
    p1_total: int = 56_000,
    p2_total: int = 280_000,
    seed: int = 20261203,
    workers: int | None = None,
    full_reduction_per_size: int = 120,
) -> dict[str, torch.Tensor]:
    cpath = Path(cache_path)
    if cpath.exists():
        data = torch.load(str(cpath), map_location="cpu", weights_only=True)
        if data["p1_obs"].shape[0] >= p1_total and data["p2_obs"].shape[0] >= p2_total:
            print(
                f"[corpus_v3] Loaded cached corpus: P1={data['p1_obs'].shape[0]}, P2={data['p2_obs'].shape[0]}",
                flush=True,
            )
            return data

    t0 = time.perf_counter()
    n_workers = workers or max(1, min(os.cpu_count() or 2, 16))
    p1_per_b = (p1_total + len(BUCKETS) - 1) // len(BUCKETS)
    p2_per_b = (p2_total + len(BUCKETS) - 1) // len(BUCKETS)

    tasks_rubik: list[tuple[int, int, int, int, int]] = []
    tasks_board: list[tuple[str, int, int, int]] = []

    splits_per_b = max(1, n_workers // len(BUCKETS))
    if n_workers >= len(BUCKETS):
        splits_per_b = max(2, n_workers // len(BUCKETS))

    for b_idx, bname in enumerate(BUCKETS):
        p1_chunk = (p1_per_b + splits_per_b - 1) // splits_per_b
        p2_chunk = (p2_per_b + splits_per_b - 1) // splits_per_b
        if bname.startswith("rubik_"):
            sz = int(bname.split("_")[1][0])
            size_cap = 32 if sz == 5 else (120 if sz == 4 else full_reduction_per_size * 4)
            red_chunk = max(1, min(full_reduction_per_size, size_cap) // splits_per_b)
        else:
            red_chunk = 0
        for s_i in range(splits_per_b):
            w_seed = seed + b_idx * 1000 + s_i * 37
            if bname.startswith("rubik_"):
                sz = int(bname.split("_")[1][0])
                tasks_rubik.append((sz, p1_chunk, p2_chunk, w_seed, red_chunk))
            else:
                tasks_board.append((bname, p1_chunk, p2_chunk, w_seed))

    print(
        f"[corpus_v3] Generating >= {p1_total} P1 & >= {p2_total} P2 across 7 buckets using {n_workers} workers...",
        flush=True,
    )
    results: list[dict[str, np.ndarray]] = []
    if n_workers == 1:
        for t in tasks_rubik:
            results.append(_gen_rubik_worker(t))
        for t in tasks_board:
            results.append(_gen_board_worker(t))
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_workers) as pool:
            r_res = pool.map_async(_gen_rubik_worker, tasks_rubik)
            b_res = pool.map_async(_gen_board_worker, tasks_board)
            results.extend(r_res.get())
            results.extend(b_res.get())

    merged: dict[str, torch.Tensor] = {}
    keys = list(results[0].keys())
    for k in keys:
        arr = np.concatenate([r[k] for r in results], axis=0)
        merged[k] = torch.from_numpy(arr)

    cpath.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged, str(cpath))
    dt = time.perf_counter() - t0
    print(
        f"[corpus_v3] Built corpus in {dt:.1f}s -> P1={merged['p1_obs'].shape[0]}, P2={merged['p2_obs'].shape[0]}, saved {cpath}",
        flush=True,
    )
    return merged


def _gen_chess_boost_worker(args: tuple[str, int, int]) -> dict[str, np.ndarray]:
    bucket, n_p2_target, worker_seed = args
    rng = random.Random(worker_seed)
    b_id = BUCKET_TO_ID[bucket]
    is960 = bucket == "chess960"

    p2_obs = np.zeros((n_p2_target, OBS_LENGTH), dtype=np.uint8)
    p2_hs = np.zeros((n_p2_target, OBS_LENGTH), dtype=np.uint8)
    p2_goal = np.zeros((n_p2_target, GOAL_LENGTH), dtype=np.uint8)
    p2_legal = np.full((n_p2_target, MAX_LEGAL_PACK), -1, dtype=np.int16)
    p2_alts = np.full((n_p2_target, MAX_ALT_TARGETS), -1, dtype=np.int16)
    p2_alt_p = np.zeros((n_p2_target, MAX_ALT_TARGETS), dtype=np.float16)
    p2_val = np.zeros((n_p2_target,), dtype=np.float32)
    p2_dist = np.zeros((n_p2_target,), dtype=np.float32)
    p2_2p = np.ones((n_p2_target,), dtype=np.float32)
    p2_tac = np.zeros((n_p2_target,), dtype=np.float32)
    p2_bkt = np.full((n_p2_target,), b_id, dtype=np.uint8)
    p2_stg = np.zeros((n_p2_target,), dtype=np.uint8)

    p2_i = 0
    while p2_i < n_p2_target:
        diff = 2 if rng.random() < 0.55 else 3
        s_d = 2 if diff == 2 else 3
        env, first_act, v0, d0 = generate_chess_puzzle(is960, diff, rng, search_depth=s_d)
        goal_tok = np.asarray(env.encode_goal(solver_to_move=True), dtype=np.uint8)

        cur_env = env.clone(fast=True)
        first_player = True
        obs_seq = [np.asarray(cur_env.encode_obs(), dtype=np.uint8)]
        legal_seq: list[list[int]] = []
        ranked_seq: list[list[tuple[int, float]]] = []
        tac_seq: list[bool] = []
        acts: list[int] = []
        to_move_first: list[bool] = [True]
        val_seq: list[float] = [float(v0)]
        dist_seq: list[float] = [float(d0)]

        cur_act: int | None = first_act
        for ply in range(6):
            if cur_env.outcome != "ongoing":
                break
            if first_player:
                kb = (cur_act, v0) if (ply == 0 and cur_act is not None) else None
                follow_d = s_d if ply == 0 else min(2, s_d)
                ranked = rank_chess_top_moves(cur_env, search_depth=follow_d, top_k=3, known_best=kb)
                if not ranked:
                    break
                if cur_act is None:
                    cur_act = ranked[0][0]
                elif ranked[0][0] != cur_act and ply == 0:
                    ranked = [(cur_act, ranked[0][1] + 0.01)] + [kv for kv in ranked if kv[0] != cur_act][:2]
                ranked_seq.append(ranked)
            else:
                ranked_seq.append([])
                if cur_act is None:
                    cur_act, _ = solve_chess(cur_env, depth=1)
            if cur_act is None:
                break
            legal_seq.append(cur_env.legal_actions())
            tac_seq.append(bool(cur_env.is_tactical(cur_act)))
            acts.append(cur_act)
            out, chg = cur_env.step(cur_act)
            if chg:
                first_player = not first_player
            to_move_first.append(first_player)
            obs_seq.append(np.asarray(cur_env.encode_obs(), dtype=np.uint8))
            next_d = max(0.0, dist_seq[-1] - (1.0 if not chg or first_player else 0.0))
            dist_seq.append(next_d)
            if out == "side_to_move_lost":
                val_seq.append(-1.0)
            elif out == "draw":
                val_seq.append(0.0)
            else:
                val_seq.append(max(-1.0, min(1.0, cur_env.heuristic_eval() / 10.0)))
            cur_act = None

        step_cnt = len(acts)
        if step_cnt < 1:
            continue
        decisive = cur_env.outcome == "side_to_move_lost"
        winner_is_first = (not first_player) if decisive else True

        for s_idx in range(step_cnt):
            if not to_move_first[s_idx] or not ranked_seq[s_idx]:
                continue
            if p2_i >= n_p2_target:
                break
            if decisive and winner_is_first:
                rem_moves = float(max(1, (step_cnt - s_idx + 1) // 2))
                t_val = 1.0
            else:
                rem_moves = float(max(1.0, dist_seq[s_idx]))
                t_val = float(val_seq[s_idx])
            hs_idx = min(step_cnt, s_idx + 2 if s_idx + 2 <= step_cnt else step_cnt)
            ranked = ranked_seq[s_idx]
            acts_pk, probs_pk = _pack_weighted_targets(ranked)
            alt_ids = [a for a, _ in ranked[1:]]
            p2_obs[p2_i] = obs_seq[s_idx]
            p2_hs[p2_i] = obs_seq[hs_idx]
            p2_goal[p2_i] = goal_tok
            p2_legal[p2_i] = _pack_legal_actions(legal_seq[s_idx], ranked[0][0], alt_ids)
            p2_alts[p2_i] = acts_pk
            p2_alt_p[p2_i] = probs_pk
            p2_val[p2_i] = t_val
            p2_dist[p2_i] = min(32.0, rem_moves)
            p2_tac[p2_i] = 1.0 if tac_seq[s_idx] else 0.0
            p2_stg[p2_i] = 2 if diff == 2 else 3
            p2_i += 1

    return {
        "p2_obs": p2_obs,
        "p2_hs": p2_hs,
        "p2_goal": p2_goal,
        "p2_legal": p2_legal,
        "p2_alts": p2_alts,
        "p2_alt_p": p2_alt_p,
        "p2_val": p2_val,
        "p2_dist": p2_dist,
        "p2_2p": p2_2p,
        "p2_tac": p2_tac,
        "p2_bkt": p2_bkt,
        "p2_stg": p2_stg,
    }


def _gen_rubik_boost_worker(args: tuple[int, int, int]) -> dict[str, np.ndarray]:
    size, n_p2_target, worker_seed = args
    rng = random.Random(worker_seed)
    b_id = BUCKET_TO_ID[f"rubik_{size}x{size}"]

    p2_obs = np.zeros((n_p2_target, OBS_LENGTH), dtype=np.uint8)
    p2_hs = np.zeros((n_p2_target, OBS_LENGTH), dtype=np.uint8)
    p2_goal = np.zeros((n_p2_target, GOAL_LENGTH), dtype=np.uint8)
    p2_legal = np.full((n_p2_target, MAX_LEGAL_PACK), -1, dtype=np.int16)
    p2_alts = np.full((n_p2_target, MAX_ALT_TARGETS), -1, dtype=np.int16)
    p2_alt_p = np.zeros((n_p2_target, MAX_ALT_TARGETS), dtype=np.float16)
    p2_val = np.zeros((n_p2_target,), dtype=np.float32)
    p2_dist = np.zeros((n_p2_target,), dtype=np.float32)
    p2_2p = np.zeros((n_p2_target,), dtype=np.float32)
    p2_tac = np.zeros((n_p2_target,), dtype=np.float32)
    p2_bkt = np.full((n_p2_target,), b_id, dtype=np.uint8)
    p2_stg = np.zeros((n_p2_target,), dtype=np.uint8)

    p2_i = 0
    while p2_i < n_p2_target:
        depth = rng.randint(4, 12)
        env, inv_sol = RubikEnv.scramble(size=size, depth=depth, rng=rng)
        norm_inv = _normalize_unified_moves(inv_sol, size)
        if size == 3 and (not norm_inv or len(norm_inv) > 10):
            c_sol = solve_rubik_complete(3, env.stickers)
            sol = norm_inv if (norm_inv and len(norm_inv) <= len(c_sol)) else c_sol
        else:
            sol = norm_inv
        if not sol:
            sol = inv_sol

        goal_tok = np.asarray(env.encode_goal(), dtype=np.uint8)
        states_obs: list[np.ndarray] = [np.asarray(env.encode_obs(), dtype=np.uint8)]
        legals: list[list[int]] = [env.legal_actions()]
        cur = env.clone()
        for a in sol:
            cur.step(a)
            states_obs.append(np.asarray(cur.encode_obs(), dtype=np.uint8))
            legals.append(cur.legal_actions())

        sol_len = len(sol)
        for step_idx in range(sol_len):
            if p2_i >= n_p2_target:
                break
            rem = sol_len - step_idx
            st_tier = 0 if rem <= 3 else (1 if rem <= 6 else (2 if rem <= 10 else 3))
            fut_off = max(1, rem // 2)
            hs_idx = min(sol_len, step_idx + fut_off)
            suffix = sol[step_idx:]
            primary = suffix[0]
            alts = commuting_first_moves(suffix, size=size)
            acts_pk, probs_pk = _pack_alt_targets(primary, alts)
            p2_obs[p2_i] = states_obs[step_idx]
            p2_hs[p2_i] = states_obs[hs_idx]
            p2_goal[p2_i] = goal_tok
            p2_legal[p2_i] = _pack_legal_actions(legals[step_idx], primary, alts)
            p2_alts[p2_i] = acts_pk
            p2_alt_p[p2_i] = probs_pk
            p2_val[p2_i] = max(-1.0, 1.0 - 2.0 * float(rem) / 24.0)
            p2_dist[p2_i] = float(min(32, rem))
            p2_stg[p2_i] = st_tier
            p2_i += 1

    return {
        "p2_obs": p2_obs,
        "p2_hs": p2_hs,
        "p2_goal": p2_goal,
        "p2_legal": p2_legal,
        "p2_alts": p2_alts,
        "p2_alt_p": p2_alt_p,
        "p2_val": p2_val,
        "p2_dist": p2_dist,
        "p2_2p": p2_2p,
        "p2_tac": p2_tac,
        "p2_bkt": p2_bkt,
        "p2_stg": p2_stg,
    }


def build_or_load_corpus_v4_boost(
    cache_path: str | Path,
    chess_total: int = 50_000,
    rubik_total: int = 70_000,
    seed: int = 20269999,
    workers: int | None = None,
) -> dict[str, torch.Tensor]:
    cpath = Path(cache_path)
    min_expected = chess_total + rubik_total
    if cpath.exists():
        data = torch.load(str(cpath), map_location="cpu", weights_only=True)
        if data["p2_obs"].shape[0] >= min_expected:
            print(
                f"[corpus_v4_boost] Loaded cached boost: P2={data['p2_obs'].shape[0]}",
                flush=True,
            )
            return data

    t0 = time.perf_counter()
    n_workers = workers or max(1, min(os.cpu_count() or 2, 16))
    chess_splits = max(12, n_workers)
    rubik_splits = max(4, n_workers // 2)

    tasks_chess: list[tuple[str, int, int]] = []
    chess_per_b = (chess_total + 1) // 2
    for b_idx, bname in enumerate(("chess", "chess960")):
        chunk = (chess_per_b + chess_splits - 1) // chess_splits
        for s_i in range(chess_splits):
            tasks_chess.append((bname, chunk, seed + b_idx * 5000 + s_i * 41))

    tasks_rubik: list[tuple[int, int, int]] = []
    rubik_per_b = (rubik_total + 2) // 3
    for r_idx, sz in enumerate((3, 4, 5)):
        chunk = (rubik_per_b + rubik_splits - 1) // rubik_splits
        for s_i in range(rubik_splits):
            tasks_rubik.append((sz, chunk, seed + 20_000 + r_idx * 5000 + s_i * 53))

    print(
        f"[corpus_v4_boost] Generating +{chess_total} chess/960 (diff 2/3) & +{rubik_total} rubik 3x3/4x4/5x5 (d=4..12) with {n_workers} workers...",
        flush=True,
    )
    results: list[dict[str, np.ndarray]] = []
    if n_workers == 1:
        for t in tasks_chess:
            results.append(_gen_chess_boost_worker(t))
        for t in tasks_rubik:
            results.append(_gen_rubik_boost_worker(t))
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_workers) as pool:
            for done_c, r in enumerate(pool.imap_unordered(_gen_chess_boost_worker, tasks_chess), 1):
                results.append(r)
                if done_c % 4 == 0 or done_c == len(tasks_chess):
                    print(f"[corpus_v4_boost] chess shards {done_c}/{len(tasks_chess)} ({time.perf_counter()-t0:.1f}s)", flush=True)
            for done_r, r in enumerate(pool.imap_unordered(_gen_rubik_boost_worker, tasks_rubik), 1):
                results.append(r)
                if done_r % 6 == 0 or done_r == len(tasks_rubik):
                    print(f"[corpus_v4_boost] rubik shards {done_r}/{len(tasks_rubik)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    merged: dict[str, torch.Tensor] = {}
    for k in results[0].keys():
        merged[k] = torch.from_numpy(np.concatenate([r[k] for r in results], axis=0))

    cpath.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged, str(cpath))
    dt = time.perf_counter() - t0
    print(
        f"[corpus_v4_boost] Built boost in {dt:.1f}s -> P2={merged['p2_obs'].shape[0]}, saved {cpath}",
        flush=True,
    )
    return merged


if __name__ == "__main__":
    import corpus_v3 as _self_mod

    parser = argparse.ArgumentParser(description="TS-14 v3 Scaled Corpus & Held-Out Benchmark")
    parser.add_argument("--cache-dir", default="/tmp/ts17_cache_test")
    parser.add_argument("--p1-total", type=int, default=56000)
    parser.add_argument("--p2-total", type=int, default=280000)
    parser.add_argument("--eval-per-bucket", type=int, default=40)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--boost", action="store_true")
    args = parser.parse_args()

    cdir = Path(args.cache_dir)
    if args.smoke:
        suite = _self_mod.build_or_load_heldout_280(cdir / "heldout_280.pkl", episodes_per_bucket=args.eval_per_bucket)
        corp = _self_mod.build_or_load_corpus_v3(
            cdir / "corpus_smoke.pt", p1_total=700, p2_total=3500, full_reduction_per_size=4
        )
        print("Smoke corpus ok:", len(suite), corp["p1_obs"].shape, corp["p2_obs"].shape)
    else:
        suite = _self_mod.build_or_load_heldout_280(cdir / "heldout_280.pkl", episodes_per_bucket=args.eval_per_bucket)
        corp = _self_mod.build_or_load_corpus_v3(
            cdir / "corpus_v3.pt", p1_total=args.p1_total, p2_total=args.p2_total
        )
        print("Full corpus ok:", len(suite), corp["p1_obs"].shape, corp["p2_obs"].shape)
    if args.boost:
        boost = _self_mod.build_or_load_corpus_v4_boost(
            cdir / "corpus_v4_boost.pt",
            chess_total=700 if args.smoke else 50000,
            rubik_total=900 if args.smoke else 70000,
        )
        print("Boost corpus ok:", boost["p2_obs"].shape)

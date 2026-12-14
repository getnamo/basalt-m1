from __future__ import annotations

import argparse
import hashlib
import math
import multiprocessing as mp
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.20")

import random
import time
from pathlib import Path
from typing import Any

import chess
import numpy as np
import torch

from corpus_v3 import BUCKET_TO_ID, build_fixed_eval_suite, build_or_load_heldout_280
from corpus_v5_mastery import _generate_chess_endgame, _stockfish_analyze_top_k, ensure_stockfish
from envs_unified import (
    ACTION_COUNT,
    ENV_CHESS,
    ENV_DRAUGHTS100,
    ENV_RUBIK,
    GOAL_LENGTH,
    OBS_LENGTH,
    VAR_CHESS_960,
    VAR_CHESS_STD,
    VAR_DRAUGHTS100,
    VAR_RUBIK_2,
    ChessEnv,
    Draughts100Env,
    RubikEnv,
    _build_rubik_tables,
    generate_chess_puzzle,
    generate_draughts100_puzzle,
    rubik_inverse_action,
    solve_chess,
    solve_draughts100,
)
from rubik2x2_bfs_oracle import (
    NINE_CANONICAL_MOVES,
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

V6_SCHEMA_VERSION = 6
V6_MAX_P1_STEPS = 4
V6_ALT_WIDTH = 8
V6_SEED = 20270606

V6_DOMAINS: tuple[str, ...] = (
    "rubik_2x2",
    "rubik_3x3",
    "rubik_4x4",
    "rubik_5x5",
    "chess",
    "chess960",
    "draughts100",
)
V6_DOMAIN_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(V6_DOMAINS)}

# Maps v6 domain_id (0..6) -> corpus_v3 BUCKET_TO_ID (0..6)
V6_TO_TRAINER_BUCKET: tuple[int, ...] = tuple(BUCKET_TO_ID[name] for name in V6_DOMAINS)

V6_FULL_QUOTAS: dict[str, tuple[int, int]] = {
    "rubik_2x2": (70_000, 110_000),
    "rubik_3x3": (110_000, 160_000),
    "rubik_4x4": (75_000, 105_000),
    "rubik_5x5": (85_000, 125_000),
    "chess": (45_000, 85_000),
    "chess960": (45_000, 80_000),
    "draughts100": (20_000, 35_000),
}

V6_SMOKE_QUOTAS: dict[str, tuple[int, int]] = {
    "rubik_2x2": (100, 200),
    "rubik_3x3": (100, 200),
    "rubik_4x4": (100, 200),
    "rubik_5x5": (100, 200),
    "chess": (100, 200),
    "chess960": (100, 200),
    "draughts100": (100, 200),
}

TARGET_EXACT_ORACLE = 0
TARGET_MULTI_PV = 1
TARGET_GUMBEL_SP = 2


def compute_canonical_state_hash(obs_row: bytes | bytearray | memoryview | list[int] | np.ndarray | torch.Tensor) -> int:
    if isinstance(obs_row, torch.Tensor):
        raw = bytes(obs_row.detach().cpu().to(torch.uint8).numpy().tobytes())
    elif isinstance(obs_row, np.ndarray):
        raw = obs_row.astype(np.uint8, copy=False).tobytes()
    elif isinstance(obs_row, (bytes, bytearray, memoryview)):
        raw = bytes(obs_row)
    else:
        raw = bytes(int(x) & 0xFF for x in obs_row)
    if len(raw) != OBS_LENGTH:
        raise ValueError(f"Expected {OBS_LENGTH}-byte observation, got {len(raw)}")
    digest = hashlib.blake2b(raw, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def compute_canonical_state_hashes_np(obs_arr: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(obs_arr, dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[1] != OBS_LENGTH:
        raise ValueError(f"Expected shape (N, {OBS_LENGTH}), got {arr.shape}")
    out = np.empty((arr.shape[0],), dtype=np.uint64)
    for i in range(arr.shape[0]):
        out[i] = int.from_bytes(
            hashlib.blake2b(arr[i].tobytes(), digest_size=8).digest(),
            byteorder="little",
            signed=False,
        )
    return out


def extract_heldout_hashes(
    heldout_cache_path: str | Path | None = None,
    episodes_per_bucket: int = 40,
    seed: int = 20261203,
) -> set[int]:
    if heldout_cache_path is not None and Path(heldout_cache_path).exists():
        suite = build_or_load_heldout_280(heldout_cache_path, episodes_per_bucket=episodes_per_bucket, seed=seed)
    elif heldout_cache_path is not None:
        suite = build_or_load_heldout_280(heldout_cache_path, episodes_per_bucket=episodes_per_bucket, seed=seed)
    else:
        suite = build_fixed_eval_suite(episodes_per_bucket=episodes_per_bucket, seed=seed)

    hashes: set[int] = set()
    for ep in suite:
        if ep.bucket == "rubik_2x2" and float(ep.oracle_distance) <= 2.0:
            continue
        hashes.add(compute_canonical_state_hash(ep.env.encode_obs()))
    return hashes


def decode_obs_to_env(obs: list[int] | np.ndarray | torch.Tensor) -> RubikEnv | ChessEnv | Draughts100Env:
    if isinstance(obs, torch.Tensor):
        arr = obs.detach().cpu().to(torch.uint8).tolist()
    elif isinstance(obs, np.ndarray):
        arr = obs.astype(np.uint8, copy=False).tolist()
    else:
        arr = [int(x) for x in obs]
    if len(arr) != OBS_LENGTH:
        raise ValueError(f"Expected {OBS_LENGTH} obs tokens, got {len(arr)}")

    env_tok = arr[0]
    var_tok = arr[1]
    if env_tok == ENV_RUBIK:
        size = (var_tok - VAR_RUBIK_2) + 2
        if size not in (2, 3, 4, 5):
            raise ValueError(f"Unsupported Rubik variant token {var_tok}")
        n_st = 6 * size * size
        return RubikEnv(size=size, stickers=arr[2 : 2 + n_st])

    if env_tok == ENV_CHESS:
        if var_tok not in (VAR_CHESS_STD, VAR_CHESS_960):
            raise ValueError(f"Unsupported Chess variant token {var_tok}")
        is960 = var_tok == VAR_CHESS_960
        b = chess.Board(chess960=is960)
        b.clear()
        for c_sq in range(64):
            tok = arr[2 + c_sq] - 75
            if 1 <= tok <= 6:
                b.set_piece_at(c_sq, chess.Piece(tok, chess.WHITE))
            elif 7 <= tok <= 12:
                b.set_piece_at(c_sq, chess.Piece(tok - 6, chess.BLACK))
        b.turn = chess.WHITE
        c_str = (
            ("K" if arr[66] == 89 else "")
            + ("Q" if arr[67] == 89 else "")
            + ("k" if arr[68] == 89 else "")
            + ("q" if arr[69] == 89 else "")
        )
        b.set_castling_fen(c_str or "-")
        ep_tok = arr[70] - 75
        if ep_tok >= 16:
            b.ep_square = chess.square(ep_tok - 16, 5)
        hm_bucket = max(0, arr[71] - 99)
        b.halfmove_clock = hm_bucket * 10
        return ChessEnv(board=b, chess960=is960)

    if env_tok == ENV_DRAUGHTS100:
        if var_tok != VAR_DRAUGHTS100:
            raise ValueError(f"Unsupported Draughts100 variant token {var_tok}")
        board = [arr[2 + sq] - 8 for sq in range(50)]
        act_sq = -1 if arr[52] == 13 else (arr[52] - 14)
        qp = max(0, (arr[53] - 64) * 10)
        first_p = arr[54] == 73
        return Draughts100Env(
            board=board,
            first_player_to_move=first_p,
            active_jump_square=act_sq,
            quiet_plies=qp,
        )

    raise ValueError(f"Unknown env token {env_tok}")


def pack_v6_policy_targets(
    moves_and_values: list[tuple[int, float]],
    already_probs: bool = False,
    tau: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    acts = np.full((V6_ALT_WIDTH,), -1, dtype=np.int16)
    probs = np.zeros((V6_ALT_WIDTH,), dtype=np.float16)
    dedup: list[tuple[int, float]] = []
    seen: set[int] = set()
    for a, v in moves_and_values:
        ai = int(a)
        if ai >= 0 and ai not in seen:
            seen.add(ai)
            dedup.append((ai, float(v)))
        if len(dedup) >= V6_ALT_WIDTH:
            break
    if not dedup:
        return acts, probs

    if already_probs:
        w = np.asarray([max(0.0, v) for _, v in dedup], dtype=np.float64)
        s = float(w.sum())
        if s <= 0.0:
            w = np.zeros((len(dedup),), dtype=np.float64)
            w[0] = 1.0
        else:
            w = w / s
    else:
        best_sc = dedup[0][1]
        raw_w: list[float] = []
        for _, sc in dedup:
            if best_sc >= 500.0 and sc < 500.0:
                raw_w.append(0.004 if sc >= 0.0 else 0.001)
            else:
                raw_w.append(float(math.exp(max(-20.0, min(0.0, (sc - best_sc) / max(1e-3, tau))))))
        w = np.asarray(raw_w, dtype=np.float64)
        s = float(w.sum())
        w = w / s if s > 0.0 else np.asarray([1.0] + [0.0] * (len(dedup) - 1), dtype=np.float64)

    for i, (ai, _) in enumerate(dedup):
        acts[i] = ai
    p16 = w.astype(np.float16)
    if len(dedup) == 1:
        p16[0] = np.float16(1.0)
    else:
        tail_sum = float(p16[1:].astype(np.float64).sum())
        rem0 = max(0.0, min(1.0, 1.0 - tail_sum))
        p16[0] = np.float16(rem0)
        if tail_sum > 1.0:
            p16[1:] = (w[1:] * (0.999 / max(1e-12, float(w[1:].sum())))).astype(np.float16)
            p16[0] = np.float16(max(0.0, 1.0 - float(p16[1:].astype(np.float64).sum())))
    probs[: len(dedup)] = p16
    return acts, probs


def _alloc_v6_p1(n_p1: int, domain_id: int) -> dict[str, np.ndarray]:
    return {
        "p1_domain_id": np.full((n_p1,), domain_id, dtype=np.int8),
        "p1_obs_seq": np.zeros((n_p1, V6_MAX_P1_STEPS + 1, OBS_LENGTH), dtype=np.uint8),
        "p1_action_seq": np.full((n_p1, V6_MAX_P1_STEPS), -1, dtype=np.int16),
        "p1_inv_act_seq": np.full((n_p1, V6_MAX_P1_STEPS), -1, dtype=np.int16),
        "p1_step_mask": np.zeros((n_p1, V6_MAX_P1_STEPS), dtype=bool),
        "p1_is_terminal": np.zeros((n_p1, V6_MAX_P1_STEPS), dtype=bool),
        "p1_dist_delta": np.zeros((n_p1, V6_MAX_P1_STEPS), dtype=np.int8),
    }


def _alloc_v6_p2(n_p2: int, domain_id: int, target_type: int) -> dict[str, np.ndarray]:
    return {
        "p2_domain_id": np.full((n_p2,), domain_id, dtype=np.int8),
        "p2_obs": np.zeros((n_p2, OBS_LENGTH), dtype=np.uint8),
        "p2_next_obs": np.zeros((n_p2, OBS_LENGTH), dtype=np.uint8),
        "p2_hs_obs": np.zeros((n_p2, OBS_LENGTH), dtype=np.uint8),
        "p2_has_hs": np.zeros((n_p2,), dtype=bool),
        "p2_hs_horizon": np.zeros((n_p2,), dtype=np.uint8),
        "p2_best_action": np.full((n_p2,), -1, dtype=np.int16),
        "p2_alt_actions": np.full((n_p2, V6_ALT_WIDTH), -1, dtype=np.int16),
        "p2_alt_probs": np.zeros((n_p2, V6_ALT_WIDTH), dtype=np.float16),
        "p2_target_type": np.full((n_p2,), target_type, dtype=np.int8),
        "p2_value_target": np.zeros((n_p2,), dtype=np.float32),
        "p2_dist_to_goal": np.full((n_p2,), -1, dtype=np.int16),
        "p2_state_hash": np.zeros((n_p2,), dtype=np.uint64),
    }


def _save_shard_atomic(shard_path: Path, arrays: dict[str, np.ndarray]) -> None:
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = shard_path.with_name(f"{shard_path.stem}.{os.getpid()}.pt.tmp")
    torch.save({k: torch.from_numpy(v) for k, v in arrays.items()}, str(tmp_path))
    os.replace(tmp_path, shard_path)


def _dedup_rubik_solution_cycles(env_start: RubikEnv, sol: list[int]) -> list[int]:
    cur = env_start.clone()
    seen: dict[bytes, int] = {bytes(cur.stickers): 0}
    kept: list[int] = []
    for a in sol:
        cur.step(a)
        key = bytes(cur.stickers)
        if key in seen:
            prev_idx = seen[key]
            kept = kept[:prev_idx]
            cur = env_start.clone()
            seen = {bytes(cur.stickers): 0}
            for ka in kept:
                cur.step(ka)
                seen[bytes(cur.stickers)] = len(seen)
        else:
            kept.append(a)
            seen[key] = len(kept)
    return kept


def _scramble_cycle_deduped(size: int, depth: int, rng: random.Random) -> tuple[RubikEnv, list[int]]:
    env = RubikEnv(size=size)
    seen: dict[bytes, int] = {bytes(env.stickers): 0}
    applied: list[int] = []
    last_key: tuple[int, int] | None = None
    attempts = 0
    while len(applied) < depth and attempts < depth * 4:
        attempts += 1
        cands = [a for a in env.valid_actions if (a // 18, (a % 18) // 3) != last_key]
        a = rng.choice(cands)
        nxt = env.clone()
        nxt.step(a)
        key = bytes(nxt.stickers)
        if key in seen:
            continue
        env = nxt
        applied.append(a)
        seen[key] = len(applied)
        last_key = (a // 18, (a % 18) // 3)
    if not applied:
        return RubikEnv.scramble(size=size, depth=max(1, depth), rng=rng)
    inv_sol = [rubik_inverse_action(a) for a in reversed(applied)]
    norm_sol = _normalize_unified_moves(inv_sol, size)
    if norm_sol:
        chk = env.clone()
        for a in norm_sol:
            chk.step(a)
        if chk.is_solved:
            sol = _dedup_rubik_solution_cycles(env, norm_sol)
            if sol:
                return env, sol
    return env, inv_sol


def _v6_rubik2_worker(args: tuple[int, int, int, str, str, set[int]]) -> str:
    n_p1, n_p2, seed, shard_str, cache_dir_str, heldout_hashes = args
    shard_path = Path(shard_str)
    if shard_path.exists():
        return shard_str

    rng = random.Random(seed)
    dist_table = build_or_load_2x2_bfs_table(cache_dir_str)
    p1 = _alloc_v6_p1(n_p1, V6_DOMAIN_TO_ID["rubik_2x2"])
    p2 = _alloc_v6_p2(n_p2, V6_DOMAIN_TO_ID["rubik_2x2"], TARGET_EXACT_ORACLE)

    # P1: 70% optimal BFS trajectories + 30% non-backtracking random trajectories with exact dist_delta
    p1_i = 0
    p1_pairs = sample_2x2_stratified_coords(n_p1 + max(32, n_p1 // 4), rng, cache_dir=cache_dir_str)
    pair_idx = 0
    while p1_i < n_p1:
        if pair_idx < len(p1_pairs):
            coord, g = p1_pairs[pair_idx]
            pair_idx += 1
        else:
            coord, g = sample_2x2_stratified_coords(1, rng, cache_dir=cache_dir_str)[0]
        info = query_canonical_coord_with_rotation(coord, g, dist_table)
        env = RubikEnv(2, info["stickers"])
        d_prev = info["d_star"]
        p1["p1_obs_seq"][p1_i, 0] = np.asarray(env.encode_obs(), dtype=np.uint8)

        if rng.random() < 0.70:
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
                d_now = query_2x2_state(env.stickers, cache_dir=cache_dir_str)["d_star"]
                p1["p1_obs_seq"][p1_i, j + 1] = np.asarray(env.encode_obs(), dtype=np.uint8)
                p1["p1_action_seq"][p1_i, j] = act
                p1["p1_inv_act_seq"][p1_i, j] = rubik_inverse_action(act)
                p1["p1_step_mask"][p1_i, j] = True
                p1["p1_is_terminal"][p1_i, j] = bool(env.is_solved)
                p1["p1_dist_delta"][p1_i, j] = int(max(-127, min(127, d_now - d_prev)))
                d_prev = d_now
        p1_i += 1

    # P2: stratified 60% in [7..11], 40% in [1..6], 24-symmetry Phi_g conjugated
    p2_i = 0
    while p2_i < n_p2:
        batch_pairs = sample_2x2_stratified_coords(min(256, (n_p2 - p2_i) + 16), rng, cache_dir=cache_dir_str)
        for coord, g in batch_pairs:
            if p2_i >= n_p2:
                break
            info = query_canonical_coord_with_rotation(coord, g, dist_table)
            d_star = int(info["d_star"])
            if d_star <= 0:
                continue
            env = RubikEnv(2, info["stickers"])
            obs_arr = np.asarray(env.encode_obs(), dtype=np.uint8)
            h_val = compute_canonical_state_hash(obs_arr)
            if d_star > 2 and h_val in heldout_hashes:
                continue

            path = info["path"]
            best_act = int(path[0])
            nxt = env.clone()
            nxt.step(best_act)
            next_arr = np.asarray(nxt.encode_obs(), dtype=np.uint8)

            k = rng.choice((1, 2, 4, 8))
            hs_steps = min(d_star, k)
            fut = env.clone()
            for a in path[:hs_steps]:
                fut.step(a)
            hs_arr = np.asarray(fut.encode_obs(), dtype=np.uint8)

            acts_pk, probs_pk = pack_v6_policy_targets(info["action_probs"], already_probs=True)
            p2["p2_obs"][p2_i] = obs_arr
            p2["p2_next_obs"][p2_i] = next_arr
            p2["p2_hs_obs"][p2_i] = hs_arr
            p2["p2_has_hs"][p2_i] = True
            p2["p2_hs_horizon"][p2_i] = k
            p2["p2_best_action"][p2_i] = best_act
            p2["p2_alt_actions"][p2_i] = acts_pk
            p2["p2_alt_probs"][p2_i] = probs_pk
            p2["p2_value_target"][p2_i] = float(info["value_target"])
            p2["p2_dist_to_goal"][p2_i] = d_star
            p2["p2_state_hash"][p2_i] = h_val
            p2_i += 1

    _save_shard_atomic(shard_path, {**p1, **p2})
    return shard_str


def _v6_rubik_n_worker(args: tuple[int, int, int, int, str, set[int]]) -> str:
    size, n_p1, n_p2, seed, shard_str, heldout_hashes = args
    shard_path = Path(shard_str)
    if shard_path.exists():
        return shard_str

    rng = random.Random(seed)
    domain_id = V6_DOMAIN_TO_ID[f"rubik_{size}x{size}"]
    p1 = _alloc_v6_p1(n_p1, domain_id)
    p2 = _alloc_v6_p2(n_p2, domain_id, TARGET_EXACT_ORACLE)

    max_d_map = {3: 20, 4: 24, 5: 28}
    val_denom_map = {3: 21.0, 4: 24.0, 5: 28.0}
    max_d = max_d_map[size]
    val_denom = val_denom_map[size]

    p1_i = 0
    p2_i = 0
    while p1_i < n_p1 or p2_i < n_p2:
        if size == 3:
            if rng.random() < 0.40:
                depth = rng.randint(1, 12)
                env, inv_sol = _scramble_cycle_deduped(3, depth, rng)
                if depth >= 8:
                    k_sol = solve_rubik_3x3_complete(env.stickers, target_length=21)
                    sol = k_sol if len(k_sol) < len(inv_sol) else inv_sol
                else:
                    sol = inv_sol
            else:
                depth = rng.randint(13, max_d)
                env, inv_sol = _scramble_cycle_deduped(3, depth, rng)
                k_sol = solve_rubik_3x3_complete(env.stickers, target_length=21)
                sol = k_sol if len(k_sol) <= len(inv_sol) else inv_sol
            sol = _dedup_rubik_solution_cycles(env, sol)
        else:
            depth = rng.randint(1, max_d)
            env, sol = _scramble_cycle_deduped(size, depth, rng)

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
            if sol_len > 14:
                step_indices = sorted(
                    set(list(range(max(0, sol_len - 6), sol_len)) + rng.sample(range(sol_len), 8))
                )
            else:
                step_indices = list(range(sol_len))
            for t in step_indices:
                if p2_i >= n_p2:
                    break
                obs_arr = states_obs[t]
                h_val = compute_canonical_state_hash(obs_arr)
                if h_val in heldout_hashes:
                    continue
                suffix = sol[t:]
                best_act = int(suffix[0])
                alts = commuting_first_moves(suffix, size=size)
                if not alts or alts[0] != best_act:
                    alts = [best_act] + [a for a in alts if a != best_act]
                p_uni = 1.0 / float(min(V6_ALT_WIDTH, len(alts)))
                acts_pk, probs_pk = pack_v6_policy_targets([(a, p_uni) for a in alts], already_probs=True)

                rem = sol_len - t
                k = rng.choice((1, 2, 4, 8))
                hs_idx = min(sol_len, t + k)
                p2["p2_obs"][p2_i] = obs_arr
                p2["p2_next_obs"][p2_i] = states_obs[t + 1]
                p2["p2_hs_obs"][p2_i] = states_obs[hs_idx]
                p2["p2_has_hs"][p2_i] = True
                p2["p2_hs_horizon"][p2_i] = k
                p2["p2_best_action"][p2_i] = best_act
                p2["p2_alt_actions"][p2_i] = acts_pk
                p2["p2_alt_probs"][p2_i] = probs_pk
                p2["p2_value_target"][p2_i] = float(max(-1.0, min(1.0, 1.0 - 2.0 * float(rem) / val_denom)))
                p2["p2_dist_to_goal"][p2_i] = rem
                p2["p2_state_hash"][p2_i] = h_val
                p2_i += 1

    _save_shard_atomic(shard_path, {**p1, **p2})
    return shard_str


def _rank_chess_top_k_fallback(
    env: ChessEnv,
    search_depth: int = 2,
    top_k: int = V6_ALT_WIDTH,
) -> tuple[list[tuple[int, float]], float, int]:
    amap = env.legal_action_map()
    if not amap:
        return [], -1.0 if env.board.is_checkmate() else 0.0, -1
    if len(amap) == 1:
        only_act = next(iter(amap.keys()))
        nxt = env.clone(fast=True)
        out, _ = nxt.step(only_act)
        if out == "side_to_move_lost":
            return [(only_act, 1001.0)], 1.0, 1
        if out == "draw":
            return [(only_act, 0.0)], 0.0, -1
        ev = max(-1.0, min(1.0, math.tanh(env.heuristic_eval() / 4.0)))
        return [(only_act, env.heuristic_eval())], ev, -1

    best_act_opt, best_sc = solve_chess(env, depth=search_depth)
    if best_act_opt is None:
        return [], 0.0, -1
    best_act = int(best_act_opt)

    others = [a for a in amap if a != best_act]
    others.sort(
        key=lambda a: (0 if env.board.gives_check(amap[a]) else (1 if env.board.is_capture(amap[a]) else 2))
    )
    scored: list[tuple[int, float]] = [(best_act, float(best_sc))]
    for act in others[: max(top_k - 1, 7)]:
        nxt = env.clone(fast=True)
        out, _ = nxt.step(act)
        if out == "side_to_move_lost":
            sc = 1000.0 + float(search_depth)
        elif out == "draw":
            sc = 0.0
        else:
            _, opp_sc = solve_chess(nxt, depth=1)
            sc = -float(opp_sc)
        scored.append((act, sc))

    scored.sort(key=lambda kv: (1 if kv[0] == best_act and kv[1] >= best_sc - 1e-6 else 0, kv[1]), reverse=True)
    top_sc = scored[0][1]
    if top_sc >= 500.0:
        val_t = 1.0
        plies = max(1, int(round(1000.0 + search_depth - top_sc)))
        mate_dist = max(1, (plies + 1) // 2)
    elif top_sc <= -500.0:
        val_t = -1.0
        mate_dist = -1
    else:
        val_t = float(max(-1.0, min(1.0, math.tanh(top_sc / 4.0))))
        mate_dist = -1
    return scored[:top_k], val_t, mate_dist


def _sample_chess_position(
    is960: bool,
    scharnagl: int,
    phase_pick: float,
    rng: random.Random,
) -> ChessEnv:
    if phase_pick < 0.20:
        # Opening: 2..10 plies from starting position
        env = ChessEnv(chess960=is960, scharnagl=scharnagl)
        n_plies = rng.randint(2, 10)
        for _ in range(n_plies):
            leg = env.legal_actions()
            if not leg:
                break
            env.step(rng.choice(leg))
        if env.outcome == "ongoing" and env.legal_actions():
            env.board.halfmove_clock = 0
            return env

    if phase_pick < 0.70:
        # Middlegame: 50% randomized 14..38 ply games, 50% tactical middlegame (either side to move)
        if rng.random() < 0.55:
            env = ChessEnv(chess960=is960, scharnagl=scharnagl)
            n_plies = rng.randint(14, 38)
            for _ in range(n_plies):
                leg = env.legal_actions()
                if not leg:
                    break
                tac = [a for a in leg if env.is_tactical(a)]
                a = rng.choice(tac) if (tac and rng.random() < 0.40) else rng.choice(leg)
                env.step(a)
            if env.outcome == "ongoing" and env.legal_actions():
                env.board.halfmove_clock = 0
                return env
        diff = 2 if rng.random() < 0.50 else 3
        env, act, _, _ = generate_chess_puzzle(is960, diff, rng, search_depth=2)
        if rng.random() < 0.35 and env.outcome == "ongoing":
            # Step 1 tactical move so defender (negative POV) also enters the training distribution
            env.step(act)
        if env.outcome == "ongoing" and env.legal_actions():
            env.board.halfmove_clock = 0
            return env

    # Endgame (30%): mix of balanced/imbalanced endgames & attacker/defender turns
    for _ in range(20):
        eg = _generate_chess_endgame(is960, rng)
        if eg is not None and eg.outcome == "ongoing":
            if rng.random() < 0.45:
                # Mirror colors so side-to-move can be the defending (negative value) side
                b = eg.board.mirror()
                eg = ChessEnv(board=b, chess960=is960, scharnagl=scharnagl)
            elif rng.random() < 0.30:
                # Equalize material by adding matching piece to Black for near-zero value targets
                b = eg.board.copy(stack=False)
                for sq, piece in list(b.piece_map().items()):
                    if piece.color == chess.WHITE and piece.piece_type in (chess.QUEEN, chess.ROOK):
                        empty = [s for s in range(64) if b.piece_at(s) is None]
                        if empty:
                            b.set_piece_at(rng.choice(empty), chess.Piece(piece.piece_type, chess.BLACK))
                        break
                if b.is_valid():
                    eg = ChessEnv(board=b, chess960=is960, scharnagl=scharnagl)
            if eg.outcome == "ongoing" and eg.legal_actions():
                eg.board.halfmove_clock = 0
                return eg

    env = ChessEnv(chess960=is960, scharnagl=scharnagl)
    env.board.halfmove_clock = 0
    return env


def _is_markov_exact_step(obs_arr: np.ndarray, act: int, next_arr: np.ndarray) -> bool:
    try:
        rec = decode_obs_to_env(obs_arr)
        if not np.array_equal(np.asarray(rec.encode_obs(), dtype=np.uint8), obs_arr):
            return False
        if act not in rec.legal_actions():
            return False
        rec.step(int(act))
        return bool(np.array_equal(np.asarray(rec.encode_obs(), dtype=np.uint8), next_arr))
    except Exception:
        return False


def _v6_chess_worker(args: tuple[str, int, int, int, str, str | None, int, set[int]]) -> str:
    domain_name, n_p1, n_p2, seed, shard_str, sf_path, sf_depth, heldout_hashes = args
    shard_path = Path(shard_str)
    if shard_path.exists():
        return shard_str

    rng = random.Random(seed)
    is960 = domain_name == "chess960"
    domain_id = V6_DOMAIN_TO_ID[domain_name]
    p1 = _alloc_v6_p1(n_p1, domain_id)
    p2 = _alloc_v6_p2(n_p2, domain_id, TARGET_MULTI_PV)

    engine = None
    if sf_path:
        try:
            import chess.engine

            engine = chess.engine.SimpleEngine.popen_uci(sf_path)
            engine.configure({"Threads": 1, "Hash": 32})
        except Exception:
            engine = None

    scharnagl_pool = list(range(960))
    rng.shuffle(scharnagl_pool)
    sch_idx = 0

    p1_i = 0
    p2_i = 0
    try:
        while p1_i < n_p1 or p2_i < n_p2:
            if is960:
                sch = scharnagl_pool[sch_idx % 960]
                sch_idx += 1
            else:
                sch = 518
            root_env = _sample_chess_position(is960, sch, rng.random(), rng)
            cur_env = root_env.clone(fast=False)
            cur_env.board.halfmove_clock = 0

            obs_seq: list[np.ndarray] = [np.asarray(cur_env.encode_obs(), dtype=np.uint8)]
            acts: list[int] = []
            scored_seq: list[list[tuple[int, float]]] = []
            val_seq: list[float] = []
            dist_seq: list[int] = []
            term_seq: list[bool] = []

            max_plies = 9 if p2_i < n_p2 else V6_MAX_P1_STEPS
            for ply in range(max_plies):
                if cur_env.outcome != "ongoing":
                    break
                sf_res = (
                    _stockfish_analyze_top_k(engine, cur_env, sf_depth=sf_depth, top_k=V6_ALT_WIDTH)
                    if engine is not None
                    else None
                )
                if sf_res is not None:
                    scored, val_t, est_d = sf_res
                    # _stockfish_analyze_top_k returns mate distance or heuristic 4/8/16; keep exact mate or -1
                    mate_d = int(est_d) if abs(val_t) >= 0.999 and scored[0][1] >= 500.0 else -1
                else:
                    scored, val_t, mate_d = _rank_chess_top_k_fallback(cur_env, search_depth=2, top_k=V6_ALT_WIDTH)
                if not scored:
                    break
                # Pick best action (or occasionally sample top-2 during rollout to diversify, while storing best_act=scored[0][0])
                best_act = int(scored[0][0])
                nxt_env = cur_env.clone(fast=False)
                out, _ = nxt_env.step(best_act)
                next_obs_arr = np.asarray(nxt_env.encode_obs(), dtype=np.uint8)
                if not _is_markov_exact_step(obs_seq[-1], best_act, next_obs_arr):
                    break
                acts.append(best_act)
                scored_seq.append(scored)
                val_seq.append(float(max(-1.0, min(1.0, val_t))))
                dist_seq.append(int(mate_d))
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
                # Keep >= 95% has_hs by emitting plies with k in {2,4} reachable, and ~2% terminal-edge !has_hs
                emit_limit = step_cnt if (step_cnt <= 2 or rng.random() < 0.04) else max(1, step_cnt - 2)
                for t in range(emit_limit):
                    if p2_i >= n_p2:
                        break
                    obs_arr = obs_seq[t]
                    h_val = compute_canonical_state_hash(obs_arr)
                    if h_val in heldout_hashes:
                        continue
                    cands_k = [k for k in (2, 4) if t + k <= step_cnt]
                    if cands_k:
                        k = rng.choice(cands_k)
                        hs_arr = obs_seq[t + k]
                        has_hs = True
                        hs_h = k
                    else:
                        hs_arr = np.zeros((OBS_LENGTH,), dtype=np.uint8)
                        has_hs = False
                        hs_h = 0

                    acts_pk, probs_pk = pack_v6_policy_targets(scored_seq[t], already_probs=False, tau=1.5)
                    p2["p2_obs"][p2_i] = obs_arr
                    p2["p2_next_obs"][p2_i] = obs_seq[t + 1]
                    p2["p2_hs_obs"][p2_i] = hs_arr
                    p2["p2_has_hs"][p2_i] = has_hs
                    p2["p2_hs_horizon"][p2_i] = hs_h
                    p2["p2_best_action"][p2_i] = acts[t]
                    p2["p2_alt_actions"][p2_i] = acts_pk
                    p2["p2_alt_probs"][p2_i] = probs_pk
                    p2["p2_value_target"][p2_i] = val_seq[t]
                    p2["p2_dist_to_goal"][p2_i] = dist_seq[t]
                    p2["p2_state_hash"][p2_i] = h_val
                    p2_i += 1
    finally:
        if engine is not None:
            try:
                engine.quit()
            except Exception:
                pass

    _save_shard_atomic(shard_path, {**p1, **p2})
    return shard_str


def _rank_draughts_top_k(
    env: Draughts100Env,
    search_depth: int = 2,
    top_k: int = V6_ALT_WIDTH,
) -> tuple[list[tuple[int, float]], float, int]:
    actions = env.legal_actions()
    if not actions:
        return [], -1.0 if env.outcome == "side_to_move_lost" else 0.0, -1
    if len(actions) == 1:
        only = actions[0]
        nxt = env.clone()
        out, chg = nxt.step(only)
        if out == "side_to_move_lost" and chg:
            return [(only, 1001.0)], 1.0, 1
        if out == "draw":
            return [(only, 0.0)], 0.0, -1
        ev = max(-1.0, min(1.0, math.tanh(env.heuristic_eval() / 4.0)))
        return [(only, env.heuristic_eval())], ev, -1

    best_act, best_sc = solve_draughts100(env, depth=search_depth)
    if best_act is None:
        best_act = actions[0]
        best_sc = env.heuristic_eval()

    others = [a for a in actions if a != best_act]
    others.sort(key=lambda a: (0 if env.is_tactical(a) else 1))
    scored: list[tuple[int, float]] = [(int(best_act), float(best_sc))]
    for act in others[: max(top_k - 1, 7)]:
        nxt = env.clone()
        out, chg = nxt.step(act)
        if out == "side_to_move_lost":
            sc = 1000.0 + float(search_depth) if chg else -1000.0
        elif out == "draw":
            sc = 0.0
        else:
            _, child_sc = solve_draughts100(nxt, depth=1)
            sc = -float(child_sc) if chg else float(child_sc)
        scored.append((int(act), float(sc)))

    scored.sort(key=lambda kv: (1 if kv[0] == best_act and kv[1] >= best_sc - 1e-6 else 0, kv[1]), reverse=True)
    top_sc = scored[0][1]
    if top_sc >= 500.0:
        val_t = 1.0
        mate_d = max(1, int(round(1000.0 + search_depth - top_sc)) + 1)
    elif top_sc <= -500.0:
        val_t = -1.0
        mate_d = -1
    else:
        val_t = float(max(-1.0, min(1.0, math.tanh(top_sc / 4.0))))
        mate_d = -1
    return scored[:top_k], val_t, mate_d


def _sample_draughts_position(rng: random.Random) -> Draughts100Env:
    r = rng.random()
    if r < 0.45:
        # Real game position from start with 2..20 varied plies (clean balanced + diverging games)
        env = Draughts100Env()
        plies = rng.randint(2, 20)
        for _ in range(plies):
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
            env.quiet_plies = (env.quiet_plies // 10) * 10
            env.history = {(tuple(env.board), env.first_player_to_move): 1}
            return env
    p_lo, p_hi = rng.choice([(4, 9), (10, 16), (16, 24)])
    env, first_act, _, _ = generate_draughts100_puzzle(p_lo, p_hi, rng, search_depth=2)
    if rng.random() < 0.45 and env.outcome == "ongoing":
        # Step 1+ plies so defender (negative POV) or balanced position also appears
        env.step(first_act)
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


def _v6_draughts_worker(args: tuple[int, int, int, str, set[int]]) -> str:
    n_p1, n_p2, seed, shard_str, heldout_hashes = args
    shard_path = Path(shard_str)
    if shard_path.exists():
        return shard_str

    rng = random.Random(seed)
    domain_id = V6_DOMAIN_TO_ID["draughts100"]
    p1 = _alloc_v6_p1(n_p1, domain_id)
    p2 = _alloc_v6_p2(n_p2, domain_id, TARGET_MULTI_PV)

    p1_i = 0
    p2_i = 0
    while p1_i < n_p1 or p2_i < n_p2:
        cur_env = _sample_draughts_position(rng)
        cur_env.quiet_plies = 0
        cur_env.history = {(tuple(cur_env.board), cur_env.first_player_to_move): 1}

        obs_seq: list[np.ndarray] = [np.asarray(cur_env.encode_obs(), dtype=np.uint8)]
        acts: list[int] = []
        scored_seq: list[list[tuple[int, float]]] = []
        val_seq: list[float] = []
        dist_seq: list[int] = []
        term_seq: list[bool] = []
        turn_start_flags: list[bool] = []

        max_plies = 9 if p2_i < n_p2 else V6_MAX_P1_STEPS
        for _ in range(max_plies):
            if cur_env.outcome != "ongoing":
                break
            was_turn_start = cur_env.active_jump_square < 0
            scored, val_t, mate_d = _rank_draughts_top_k(cur_env, search_depth=2, top_k=V6_ALT_WIDTH)
            if not scored:
                break
            best_act = int(scored[0][0])
            nxt = cur_env.clone()
            out, _ = nxt.step(best_act)
            next_arr = np.asarray(nxt.encode_obs(), dtype=np.uint8)
            # Only require independent decode Markov exactness when starting from active_jump_square == -1
            if was_turn_start and not _is_markov_exact_step(obs_seq[-1], best_act, next_arr):
                break
            acts.append(best_act)
            scored_seq.append(scored)
            val_seq.append(float(max(-1.0, min(1.0, val_t))))
            dist_seq.append(int(mate_d))
            term_seq.append(out != "ongoing")
            turn_start_flags.append(was_turn_start)
            obs_seq.append(next_arr)
            cur_env = nxt
            if out != "ongoing":
                break

        step_cnt = len(acts)
        if step_cnt < 1:
            continue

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

        if p2_i < n_p2:
            valid_ts = [t for t in range(step_cnt) if turn_start_flags[t]]
            for idx_pos, t in enumerate(valid_ts):
                if p2_i >= n_p2:
                    break
                # Keep >= 95% has_hs
                if t >= step_cnt - 1 and len(valid_ts) > 1 and rng.random() > 0.04:
                    continue
                obs_arr = obs_seq[t]
                h_val = compute_canonical_state_hash(obs_arr)
                if h_val in heldout_hashes:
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

                acts_pk, probs_pk = pack_v6_policy_targets(scored_seq[t], already_probs=False, tau=1.5)
                p2["p2_obs"][p2_i] = obs_arr
                p2["p2_next_obs"][p2_i] = obs_seq[t + 1]
                p2["p2_hs_obs"][p2_i] = hs_arr
                p2["p2_has_hs"][p2_i] = has_hs
                p2["p2_hs_horizon"][p2_i] = hs_h
                p2["p2_best_action"][p2_i] = acts[t]
                p2["p2_alt_actions"][p2_i] = acts_pk
                p2["p2_alt_probs"][p2_i] = probs_pk
                p2["p2_value_target"][p2_i] = val_seq[t]
                p2["p2_dist_to_goal"][p2_i] = dist_seq[t]
                p2["p2_state_hash"][p2_i] = h_val
                p2_i += 1

    _save_shard_atomic(shard_path, {**p1, **p2})
    return shard_str


def _split_counts(total: int, splits: int) -> list[int]:
    if splits <= 0 or total <= 0:
        return []
    base = total // splits
    rem = total % splits
    return [base + (1 if i < rem else 0) for i in range(splits)]


def build_or_load_corpus_v6(
    cache_dir: str | Path,
    profile: str = "full",
    quotas: dict[str, tuple[int, int]] | None = None,
    seed: int = V6_SEED,
    workers: int | None = None,
    sf_depth: int = 14,
    auto_install_stockfish: bool = True,
    output_filename: str = "",
    heldout_cache_path: str | Path | None = None,
) -> tuple[dict[str, Any], Path]:
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    if quotas is not None:
        q_map = quotas
        prof_tag = profile
    elif profile == "smoke":
        q_map = V6_SMOKE_QUOTAS
        prof_tag = "smoke"
        if sf_depth >= 14:
            sf_depth = 6
    else:
        q_map = V6_FULL_QUOTAS
        prof_tag = "full"

    if not output_filename:
        output_filename = "corpus_v6_smoke.pt" if prof_tag == "smoke" else "corpus_v6_state_model.pt"
    out_path = cdir / output_filename
    exp_p1 = sum(v[0] for v in q_map.values())
    exp_p2 = sum(v[1] for v in q_map.values())

    if out_path.exists():
        loaded = torch.load(str(out_path), map_location="cpu", weights_only=True)
        p1_n = loaded["p1_transitions"]["obs_seq"].shape[0]
        p2_n = loaded["p2_policy_value"]["obs"].shape[0]
        if p1_n >= exp_p1 and p2_n >= exp_p2:
            print(f"[corpus_v6] Loaded cached {out_path.name}: P1={p1_n}, P2={p2_n}", flush=True)
            return loaded, out_path

    t0 = time.perf_counter()
    # Prebuild 2x2 BFS table before spawning workers so all workers load instantaneously
    build_or_load_2x2_bfs_table(cdir)
    h_path = Path(heldout_cache_path) if heldout_cache_path is not None else (cdir / "heldout_280.pkl")
    heldout_hashes = extract_heldout_hashes(h_path if h_path.exists() else None)

    n_workers = workers if workers is not None and workers > 0 else max(1, min(os.cpu_count() or 2, 16))
    if prof_tag == "smoke" and workers is None:
        n_workers = min(4, n_workers)

    sf_path = ensure_stockfish(auto_install=auto_install_stockfish)
    shard_dir = cdir / f"v6_shards_{prof_tag}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[corpus_v6] Building profile={prof_tag} (P1={exp_p1:,}, P2={exp_p2:,}) | "
        f"Stockfish={'found: ' + sf_path if sf_path else 'fallback'} (depth={sf_depth}) | workers={n_workers}",
        flush=True,
    )

    splits_map = {
        "rubik_2x2": 1 if prof_tag == "smoke" else max(2, min(6, n_workers)),
        "rubik_3x3": 1 if prof_tag == "smoke" else max(2, min(12, n_workers)),
        "rubik_4x4": 1 if prof_tag == "smoke" else max(2, min(8, n_workers)),
        "rubik_5x5": 1 if prof_tag == "smoke" else max(2, min(8, n_workers)),
        "chess": 1 if prof_tag == "smoke" else max(2, min(12, n_workers)),
        "chess960": 1 if prof_tag == "smoke" else max(2, min(12, n_workers)),
        "draughts100": 1 if prof_tag == "smoke" else max(2, min(6, n_workers)),
    }

    r2_tasks: list[tuple[int, int, int, str, str, set[int]]] = []
    rn_tasks: list[tuple[int, int, int, int, str, set[int]]] = []
    ch_tasks: list[tuple[str, int, int, int, str, str | None, int, set[int]]] = []
    dr_tasks: list[tuple[int, int, int, str, set[int]]] = []
    expected_shards: list[Path] = []

    for d_idx, d_name in enumerate(V6_DOMAINS):
        p1_tot, p2_tot = q_map[d_name]
        if p1_tot <= 0 and p2_tot <= 0:
            continue
        splits = min(splits_map[d_name], max(1, min(max(1, p1_tot), max(1, p2_tot))))
        p1_parts = _split_counts(p1_tot, splits) if p1_tot > 0 else [0] * splits
        p2_parts = _split_counts(p2_tot, splits) if p2_tot > 0 else [0] * splits
        for s_i in range(splits):
            w_seed = seed + d_idx * 100_000 + s_i * 977
            sp = shard_dir / f"{d_name}_s{s_i:02d}.pt"
            expected_shards.append(sp)
            if sp.exists():
                continue
            if d_name == "rubik_2x2":
                r2_tasks.append((p1_parts[s_i], p2_parts[s_i], w_seed, str(sp), str(cdir), heldout_hashes))
            elif d_name.startswith("rubik_"):
                sz = int(d_name.split("_")[1][0])
                rn_tasks.append((sz, p1_parts[s_i], p2_parts[s_i], w_seed, str(sp), heldout_hashes))
            elif d_name in ("chess", "chess960"):
                ch_tasks.append((d_name, p1_parts[s_i], p2_parts[s_i], w_seed, str(sp), sf_path, sf_depth, heldout_hashes))
            else:
                dr_tasks.append((p1_parts[s_i], p2_parts[s_i], w_seed, str(sp), heldout_hashes))

    todo = len(r2_tasks) + len(rn_tasks) + len(ch_tasks) + len(dr_tasks)
    if todo > 0:
        if n_workers <= 1:
            for t in r2_tasks:
                _v6_rubik2_worker(t)
            for t in rn_tasks:
                _v6_rubik_n_worker(t)
            for t in ch_tasks:
                _v6_chess_worker(t)
            for t in dr_tasks:
                _v6_draughts_worker(t)
        else:
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=n_workers) as pool:
                if r2_tasks:
                    for done_i, _ in enumerate(pool.imap_unordered(_v6_rubik2_worker, r2_tasks), 1):
                        if done_i % 2 == 0 or done_i == len(r2_tasks):
                            print(f"[corpus_v6] rubik_2x2 shards {done_i}/{len(r2_tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)
                if rn_tasks:
                    for done_i, _ in enumerate(pool.imap_unordered(_v6_rubik_n_worker, rn_tasks), 1):
                        if done_i % 4 == 0 or done_i == len(rn_tasks):
                            print(f"[corpus_v6] rubik_3/4/5 shards {done_i}/{len(rn_tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)
                if ch_tasks:
                    for done_i, _ in enumerate(pool.imap_unordered(_v6_chess_worker, ch_tasks), 1):
                        if done_i % 4 == 0 or done_i == len(ch_tasks):
                            print(f"[corpus_v6] chess/960 shards {done_i}/{len(ch_tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)
                if dr_tasks:
                    for done_i, _ in enumerate(pool.imap_unordered(_v6_draughts_worker, dr_tasks), 1):
                        if done_i % 2 == 0 or done_i == len(dr_tasks):
                            print(f"[corpus_v6] draughts100 shards {done_i}/{len(dr_tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    loaded_shards = [torch.load(str(sp), map_location="cpu", weights_only=True) for sp in expected_shards]
    p1_keys = ["domain_id", "obs_seq", "action_seq", "inv_act_seq", "step_mask", "is_terminal", "dist_delta"]
    p2_keys = [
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
    ]
    p1_dict = {k: torch.cat([sd[f"p1_{k}"] for sd in loaded_shards], dim=0) for k in p1_keys}
    p2_dict = {k: torch.cat([sd[f"p2_{k}"] for sd in loaded_shards], dim=0) for k in p2_keys}

    corpus_obj: dict[str, Any] = {
        "p1_transitions": p1_dict,
        "p2_policy_value": p2_dict,
        "meta": {
            "schema_version": V6_SCHEMA_VERSION,
            "domain_names": list(V6_DOMAINS),
            "profile": prof_tag,
            "n_p1": int(p1_dict["obs_seq"].shape[0]),
            "n_p2": int(p2_dict["obs"].shape[0]),
            "heldout_hash_count": len(heldout_hashes),
        },
    }
    tmp_out = out_path.with_name(f"{out_path.stem}.{os.getpid()}.pt.tmp")
    torch.save(corpus_obj, str(tmp_out))
    os.replace(tmp_out, out_path)
    dt = time.perf_counter() - t0
    print(
        f"[corpus_v6] Built {out_path.name} ({prof_tag}) in {dt:.1f}s -> "
        f"P1={p1_dict['obs_seq'].shape[0]:,}, P2={p2_dict['obs'].shape[0]:,}",
        flush=True,
    )
    return corpus_obj, out_path


def _domain_goal_table() -> torch.Tensor:
    rows = [
        RubikEnv(2).encode_goal(True),
        RubikEnv(3).encode_goal(True),
        RubikEnv(4).encode_goal(True),
        RubikEnv(5).encode_goal(True),
        ChessEnv(chess960=False).encode_goal(True),
        ChessEnv(chess960=True).encode_goal(True),
        Draughts100Env().encode_goal(True),
    ]
    return torch.tensor(rows, dtype=torch.uint8)


def load_corpus_v6_for_trainer(
    path: str | Path,
) -> dict[str, torch.Tensor]:
    p = Path(path)
    raw = torch.load(str(p), map_location="cpu", weights_only=True)
    p1 = raw["p1_transitions"]
    p2 = raw["p2_policy_value"]

    goal_tbl = _domain_goal_table()
    bkt_map = torch.tensor(V6_TO_TRAINER_BUCKET, dtype=torch.uint8)

    # P1 tensors
    d1 = p1["domain_id"].long()
    n_p1 = d1.shape[0]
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
    # First index j in 0..3 where is_term is True -> terminal obs index is j+1
    first_term_j = torch.argmax(is_term.to(torch.int64), dim=-1) + 1
    p1_tidx = torch.where(has_term, first_term_j.to(torch.int16), torch.full((n_p1,), -1, dtype=torch.int16))
    p1_vterm = has_term.float()

    p1_win = torch.ones((n_p1, V6_MAX_P1_STEPS + 1), dtype=torch.float32)
    p1_lose = torch.zeros((n_p1, V6_MAX_P1_STEPS + 1), dtype=torch.float32)
    if is_2p_1.any():
        # Alternate turn polarity around winning terminal ply (last mover before side_to_move_lost won)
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

    # P2 tensors
    d2 = p2["domain_id"].long()
    n_p2 = d2.shape[0]
    p2_obs = p2["obs"]
    p2_best = p2["best_action"].long()
    p2_alts = p2["alt_actions"]
    p2_dist_raw = p2["dist_to_goal"]
    p2_has_dist = p2_dist_raw >= 0
    p2_dist = torch.where(p2_has_dist, p2_dist_raw.float(), torch.full((n_p2,), 16.0, dtype=torch.float32)).clamp(0.0, 32.0)

    p2_stg = torch.full((n_p2,), 3, dtype=torch.uint8)
    p2_stg[p2_has_dist & (p2_dist_raw <= 3)] = 0
    p2_stg[p2_has_dist & (p2_dist_raw >= 4) & (p2_dist_raw <= 6)] = 1
    p2_stg[p2_has_dist & (p2_dist_raw >= 7) & (p2_dist_raw <= 10)] = 2
    p2_stg[p2_has_dist & (p2_dist_raw >= 11) & (p2_dist_raw <= 16)] = 3
    p2_stg[p2_has_dist & (p2_dist_raw > 16)] = 4

    legal_cache_path = p.with_suffix(".legal_cache.pt")
    p2_legal = None
    p2_tac = None
    if legal_cache_path.exists():
        lc = torch.load(str(legal_cache_path), map_location="cpu", weights_only=True)
        if lc["p2_legal"].shape[0] == n_p2 and lc["p2_tac"].shape[0] == n_p2:
            p2_legal = lc["p2_legal"]
            p2_tac = lc["p2_tac"]

    if p2_legal is None or p2_tac is None:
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
            obs_board_np = p2_obs[board_idx].numpy()
            best_board_np = p2_best[board_idx].numpy()
            leg_out = np.full((board_idx.shape[0], 128), -1, dtype=np.int16)
            tac_out = np.zeros((board_idx.shape[0],), dtype=np.float32)
            for row_k in range(board_idx.shape[0]):
                env = decode_obs_to_env(obs_board_np[row_k])
                leg = env.legal_actions()
                ba = int(best_board_np[row_k])
                if leg:
                    if len(leg) <= 128:
                        leg_out[row_k, : len(leg)] = np.asarray(leg, dtype=np.int16)
                    else:
                        alt_row = [int(x) for x in p2_alts[int(board_idx[row_k])].tolist() if x >= 0]
                        must = [ba] + [x for x in alt_row if x != ba]
                        must_set = set(must)
                        merged = (must + [x for x in leg if x not in must_set])[:128]
                        leg_out[row_k, : len(merged)] = np.asarray(merged, dtype=np.int16)
                if ba >= 0 and env.is_tactical(ba):
                    tac_out[row_k] = 1.0
            p2_legal[board_idx] = torch.from_numpy(leg_out)
            p2_tac[board_idx] = torch.from_numpy(tac_out)
        if n_p2 >= 5000:
            tmp_lc = legal_cache_path.with_name(f"{legal_cache_path.stem}.{os.getpid()}.pt.tmp")
            torch.save({"p2_legal": p2_legal, "p2_tac": p2_tac}, str(tmp_lc))
            os.replace(tmp_lc, legal_cache_path)

    return {
        "p1_obs": obs_seq,
        "p1_goal": goal_tbl[d1],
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
        "p2_goal": goal_tbl[d2],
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
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TS-23 Corpus v6 Explicit State Transition Builder")
    parser.add_argument("--cache-dir", default="/tmp/ts_v6_cache")
    parser.add_argument("--profile", choices=["full", "smoke"], default="smoke")
    parser.add_argument("--output-filename", default="")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--sf-depth", type=int, default=14)
    parser.add_argument("--no-auto-stockfish", action="store_true")
    parser.add_argument("--heldout-path", default="")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)

    corp, out_path = build_or_load_corpus_v6(
        cache_dir=args.cache_dir,
        profile=args.profile,
        workers=args.workers if args.workers > 0 else None,
        sf_depth=args.sf_depth,
        auto_install_stockfish=(not args.no_auto_stockfish),
        output_filename=args.output_filename,
        heldout_cache_path=args.heldout_path or None,
    )
    if args.verify:
        from verify_corpus_v6 import verify_corpus_v6

        rep = verify_corpus_v6(out_path, heldout_cache_path=args.heldout_path or None)
        print("[corpus_v6] Verification report:", rep, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

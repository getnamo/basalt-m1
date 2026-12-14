from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.20")

import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import chess
import numpy as np
import torch

from corpus_v3 import (
    BUCKET_TO_ID,
    BUCKETS,
    MAX_ALT_TARGETS,
    MAX_LEGAL_PACK,
    MAX_P1_LEN,
    _pack_alt_targets,
    _pack_legal_actions,
    _pack_weighted_targets,
    rank_chess_top_moves,
)
from envs_unified import (
    GOAL_LENGTH,
    OBS_LENGTH,
    ChessEnv,
    Draughts100Env,
    RubikEnv,
    generate_chess_puzzle,
    generate_draughts100_puzzle,
    solve_chess,
    solve_draughts100,
)
from rubik_complete_solver import (
    _normalize_unified_moves,
    commuting_first_moves,
    solve_rubik_complete,
)

V5_SEED = 20270505

V5_QUOTAS: dict[str, tuple[int, int]] = {
    "rubik_2x2": (6_000, 40_000),
    "rubik_3x3": (8_000, 70_000),
    "rubik_4x4": (8_000, 65_000),
    "rubik_5x5": (8_000, 65_000),
    "draughts100": (10_000, 40_000),
    "chess": (10_000, 80_000),
    "chess960": (10_000, 80_000),
}

V5_30K_QUOTAS: dict[str, tuple[int, int]] = {
    "rubik_2x2": (3_500, 28_000),
    "rubik_3x3": (5_000, 48_000),
    "rubik_4x4": (4_500, 44_000),
    "rubik_5x5": (4_500, 44_000),
    "draughts100": (3_500, 20_000),
    "chess": (4_500, 42_000),
    "chess960": (4_500, 38_000),
}

RUBIK_V5_DEPTHS: dict[int, tuple[int, int]] = {
    2: (4, 11),
    3: (4, 14),
    4: (4, 14),
    5: (4, 14),
}


def ensure_stockfish(auto_install: bool = True) -> str | None:
    candidates = [
        shutil.which("stockfish"),
        "/usr/games/stockfish",
        "/usr/bin/stockfish",
        "/usr/local/bin/stockfish",
        "/opt/homebrew/bin/stockfish",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return str(c)
    if auto_install and sys.platform.startswith("linux") and hasattr(os, "geteuid") and os.geteuid() == 0:
        try:
            subprocess.run(["apt-get", "update", "-qq"], check=False, timeout=90)
            subprocess.run(["apt-get", "install", "-y", "-qq", "stockfish"], check=False, timeout=180)
        except Exception:
            pass
        for c in [shutil.which("stockfish"), "/usr/games/stockfish", "/usr/bin/stockfish"]:
            if c and Path(c).exists():
                return str(c)
    return None


def _alloc_p1_arrays(n_p1: int, bucket_id: int) -> dict[str, np.ndarray]:
    return {
        "p1_obs": np.zeros((n_p1, MAX_P1_LEN + 1, OBS_LENGTH), dtype=np.uint8),
        "p1_goal": np.zeros((n_p1, GOAL_LENGTH), dtype=np.uint8),
        "p1_act": np.zeros((n_p1, MAX_P1_LEN), dtype=np.int16),
        "p1_tchg": np.zeros((n_p1, MAX_P1_LEN), dtype=np.uint8),
        "p1_vtrans": np.zeros((n_p1, MAX_P1_LEN), dtype=np.float32),
        "p1_vmacro": np.zeros((n_p1, 3), dtype=np.float32),
        "p1_vterm": np.zeros((n_p1,), dtype=np.float32),
        "p1_tidx": np.full((n_p1,), -1, dtype=np.int16),
        "p1_win": np.zeros((n_p1, MAX_P1_LEN + 1), dtype=np.float32),
        "p1_lose": np.zeros((n_p1, MAX_P1_LEN + 1), dtype=np.float32),
        "p1_2p": np.zeros((n_p1,), dtype=np.float32),
        "p1_bkt": np.full((n_p1,), bucket_id, dtype=np.uint8),
        "p1_stg": np.zeros((n_p1,), dtype=np.uint8),
    }


def _alloc_p2_arrays(n_p2: int, bucket_id: int, is_two_player: bool) -> dict[str, np.ndarray]:
    return {
        "p2_obs": np.zeros((n_p2, OBS_LENGTH), dtype=np.uint8),
        "p2_hs": np.zeros((n_p2, OBS_LENGTH), dtype=np.uint8),
        "p2_goal": np.zeros((n_p2, GOAL_LENGTH), dtype=np.uint8),
        "p2_legal": np.full((n_p2, MAX_LEGAL_PACK), -1, dtype=np.int16),
        "p2_alts": np.full((n_p2, MAX_ALT_TARGETS), -1, dtype=np.int16),
        "p2_alt_p": np.zeros((n_p2, MAX_ALT_TARGETS), dtype=np.float16),
        "p2_val": np.zeros((n_p2,), dtype=np.float32),
        "p2_dist": np.zeros((n_p2,), dtype=np.float32),
        "p2_2p": np.ones((n_p2,), dtype=np.float32) if is_two_player else np.zeros((n_p2,), dtype=np.float32),
        "p2_tac": np.zeros((n_p2,), dtype=np.float32),
        "p2_bkt": np.full((n_p2,), bucket_id, dtype=np.uint8),
        "p2_stg": np.zeros((n_p2,), dtype=np.uint8),
    }


def _save_shard_atomic(shard_path: Path, arrays: dict[str, np.ndarray]) -> None:
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = shard_path.with_suffix(".pt.tmp")
    torch_dict = {k: torch.from_numpy(v) for k, v in arrays.items()}
    torch.save(torch_dict, str(tmp_path))
    os.replace(tmp_path, shard_path)


def _v5_rubik_worker(args: tuple[int, int, int, int, str, int]) -> str:
    size, n_p1_target, n_p2_target, worker_seed, shard_str, full_red_budget = args
    shard_path = Path(shard_str)
    if shard_path.exists():
        return shard_str

    rng = random.Random(worker_seed)
    b_id = BUCKET_TO_ID[f"rubik_{size}x{size}"]
    d_lo, d_hi = RUBIK_V5_DEPTHS[size]

    p1 = _alloc_p1_arrays(n_p1_target, b_id)
    p1["p1_win"].fill(1.0)
    p2 = _alloc_p2_arrays(n_p2_target, b_id, is_two_player=False)

    p1_i = 0
    p2_i = 0
    red_used = 0

    while p1_i < n_p1_target or p2_i < n_p2_target:
        use_full_red = (size in (4, 5)) and (red_used < full_red_budget) and (rng.random() < 0.02)
        if use_full_red:
            red_used += 1
            depth = rng.randint(14, 24)
            env, _ = RubikEnv.scramble(size=size, depth=depth, rng=rng)
            sol = solve_rubik_complete(size, env.stickers)
            if not sol:
                continue
            stg_base = 4
        else:
            depth = rng.randint(d_lo, d_hi)
            env, inv_sol = RubikEnv.scramble(size=size, depth=depth, rng=rng)
            norm_inv = _normalize_unified_moves(inv_sol, size)
            if size == 2:
                c_sol = solve_rubik_complete(2, env.stickers)
                sol = c_sol if (c_sol and (not norm_inv or len(c_sol) <= len(norm_inv))) else norm_inv
            elif size == 3 and (not norm_inv or len(norm_inv) > 10):
                c_sol = solve_rubik_complete(3, env.stickers)
                sol = c_sol if (c_sol and (not norm_inv or len(c_sol) <= len(norm_inv))) else norm_inv
            else:
                sol = norm_inv
            if not sol:
                sol = inv_sol
            stg_base = 1 if depth <= 6 else (2 if depth <= 10 else 3)

        sol_len = len(sol)
        if sol_len < 1:
            continue

        goal_tok = np.asarray(env.encode_goal(), dtype=np.uint8)
        states_obs: list[np.ndarray] = [np.asarray(env.encode_obs(), dtype=np.uint8)]
        legals: list[list[int]] = [env.legal_actions()]
        cur = env.clone()
        for a in sol:
            cur.step(a)
            states_obs.append(np.asarray(cur.encode_obs(), dtype=np.uint8))
            legals.append(cur.legal_actions())

        if p1_i < n_p1_target:
            n_win = 1 if sol_len <= MAX_P1_LEN else 2
            for w_idx in range(n_win):
                if p1_i >= n_p1_target:
                    break
                if sol_len <= MAX_P1_LEN:
                    start = 0
                elif w_idx == 0:
                    start = max(0, sol_len - rng.randint(2, MAX_P1_LEN))
                else:
                    start = rng.randint(0, sol_len - 1)
                step_cnt = min(MAX_P1_LEN, sol_len - start)
                p1["p1_goal"][p1_i] = goal_tok
                p1["p1_stg"][p1_i] = min(4, stg_base)
                for off in range(MAX_P1_LEN + 1):
                    idx = min(start + off, sol_len)
                    p1["p1_obs"][p1_i, off] = states_obs[idx]
                for off in range(step_cnt):
                    p1["p1_act"][p1_i, off] = sol[start + off]
                    p1["p1_vtrans"][p1_i, off] = 1.0
                for slot, m in enumerate((2, 3, 4)):
                    if step_cnt >= m:
                        p1["p1_vmacro"][p1_i, slot] = 1.0
                if start + step_cnt == sol_len:
                    p1["p1_vterm"][p1_i] = 1.0
                    p1["p1_tidx"][p1_i] = step_cnt
                p1_i += 1

        if p2_i < n_p2_target:
            if sol_len > 24:
                step_indices = sorted(
                    set(list(range(max(0, sol_len - 12), sol_len)) + rng.sample(range(sol_len), 12))
                )
            else:
                step_indices = list(range(sol_len))
            for step_idx in step_indices:
                if p2_i >= n_p2_target:
                    break
                rem = sol_len - step_idx
                st_tier = 0 if rem <= 3 else (1 if rem <= 6 else (2 if rem <= 10 else (3 if rem <= 14 else 4)))
                fut_off = max(1, rem // 2)
                hs_idx = min(sol_len, step_idx + fut_off)
                suffix = sol[step_idx:]
                primary = suffix[0]
                alts = commuting_first_moves(suffix, size=size)
                acts_pk, probs_pk = _pack_alt_targets(primary, alts)
                rem_clamped = float(min(32, rem))
                p2["p2_obs"][p2_i] = states_obs[step_idx]
                p2["p2_hs"][p2_i] = states_obs[hs_idx]
                p2["p2_goal"][p2_i] = goal_tok
                p2["p2_legal"][p2_i] = _pack_legal_actions(legals[step_idx], primary, alts)
                p2["p2_alts"][p2_i] = acts_pk
                p2["p2_alt_p"][p2_i] = probs_pk
                p2["p2_val"][p2_i] = max(-1.0, 1.0 - 2.0 * rem_clamped / 24.0)
                p2["p2_dist"][p2_i] = rem_clamped
                p2["p2_stg"][p2_i] = st_tier
                p2_i += 1

    merged = {**p1, **p2}
    _save_shard_atomic(shard_path, merged)
    return shard_str


def _generate_chess_endgame(is960: bool, rng: random.Random) -> ChessEnv | None:
    templates = [
        [chess.QUEEN],
        [chess.ROOK],
        [chess.ROOK, chess.PAWN],
        [chess.QUEEN, chess.PAWN],
        [chess.BISHOP, chess.BISHOP],
        [chess.ROOK, chess.KNIGHT],
    ]
    def_templates = [
        [],
        [chess.PAWN],
        [chess.ROOK],
        [chess.KNIGHT, chess.PAWN],
    ]
    for _ in range(40):
        b = chess.Board(chess960=is960)
        b.clear()
        sqs = rng.sample(range(64), 10)
        wk = sqs[0]
        bk = sqs[1]
        if chess.square_distance(wk, bk) <= 1:
            continue
        b.set_piece_at(wk, chess.Piece(chess.KING, chess.WHITE))
        b.set_piece_at(bk, chess.Piece(chess.KING, chess.BLACK))
        idx = 2
        for pt in rng.choice(templates):
            sq = sqs[idx]
            idx += 1
            if pt == chess.PAWN and chess.square_rank(sq) in (0, 7):
                sq = chess.square(chess.square_file(sq), rng.randint(2, 6))
            if b.piece_at(sq) is not None:
                continue
            b.set_piece_at(sq, chess.Piece(pt, chess.WHITE))
        for pt in rng.choice(def_templates):
            sq = sqs[idx]
            idx += 1
            if pt == chess.PAWN and chess.square_rank(sq) in (0, 7):
                sq = chess.square(chess.square_file(sq), rng.randint(1, 5))
            if b.piece_at(sq) is not None:
                continue
            b.set_piece_at(sq, chess.Piece(pt, chess.BLACK))
        b.turn = chess.WHITE
        if not b.is_valid():
            continue
        env = ChessEnv(board=b, chess960=is960)
        if env.outcome == "ongoing" and len(env.legal_actions()) > 0:
            return env
    return None


def _stockfish_analyze_top_k(
    engine: Any,
    env: ChessEnv,
    sf_depth: int,
    top_k: int = 4,
) -> tuple[list[tuple[int, float]], float, float] | None:
    import chess.engine

    amap = env.legal_action_map()
    if not amap:
        return None
    uci_map = {mv.uci(): aid for aid, mv in amap.items()}
    try:
        infos = engine.analyse(env.board, chess.engine.Limit(depth=sf_depth), multipv=min(top_k, len(amap)))
    except Exception:
        return None
    if isinstance(infos, dict):
        infos = [infos]
    if not infos:
        return None

    scored: list[tuple[int, float]] = []
    best_val = 0.0
    best_dist = 16.0
    for idx, info in enumerate(infos):
        pv = info.get("pv")
        if not pv:
            continue
        mv = pv[0]
        aid = uci_map.get(mv.uci())
        if aid is None:
            continue
        score = info.get("score")
        if score is None:
            continue
        pov = score.pov(env.board.turn)
        if pov.is_mate():
            m = pov.mate() or 1
            if m > 0:
                sc = 1000.0 - float(m)
                val_i = 1.0
                dist_i = float(min(32, max(1, m)))
            else:
                sc = -1000.0 - float(m)
                val_i = -1.0
                dist_i = 32.0
        else:
            cp = float(pov.score(mate_score=10000) or 0) / 100.0
            sc = cp
            val_i = float(max(-1.0, min(1.0, math.tanh(cp / 4.0))))
            dist_i = float(min(32.0, 4.0 if abs(cp) >= 5.0 else (8.0 if abs(cp) >= 2.0 else 16.0)))
        if idx == 0:
            best_val = val_i
            best_dist = dist_i
        scored.append((aid, sc))

    if not scored:
        return None
    return scored[:top_k], best_val, best_dist


def _v5_chess_worker(args: tuple[str, int, int, int, str, str | None, int]) -> str:
    bucket, n_p1_target, n_p2_target, worker_seed, shard_str, stockfish_path, sf_depth = args
    shard_path = Path(shard_str)
    if shard_path.exists():
        return shard_str

    rng = random.Random(worker_seed)
    b_id = BUCKET_TO_ID[bucket]
    is960 = bucket == "chess960"

    p1 = _alloc_p1_arrays(n_p1_target, b_id)
    p1["p1_2p"].fill(1.0)
    p2 = _alloc_p2_arrays(n_p2_target, b_id, is_two_player=True)

    engine = None
    if stockfish_path:
        try:
            import chess.engine

            engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
            engine.configure({"Threads": 1, "Hash": 32})
        except Exception:
            engine = None

    p1_i = 0
    p2_i = 0
    try:
        while p1_i < n_p1_target or p2_i < n_p2_target:
            r_kind = rng.random()
            if r_kind < 0.25:
                diff = 1
                env, first_act, v0, d0 = generate_chess_puzzle(is960, 1, rng, search_depth=1)
                stage = 0
            elif r_kind < 0.60:
                diff = 2
                env, first_act, v0, d0 = generate_chess_puzzle(is960, 2, rng, search_depth=2)
                stage = 2
            elif r_kind < 0.85:
                diff = 3
                env, first_act, v0, d0 = generate_chess_puzzle(is960, 3, rng, search_depth=3)
                stage = 3
            else:
                eg_env = _generate_chess_endgame(is960, rng)
                if eg_env is not None:
                    env = eg_env
                    first_act = None
                    v0 = 0.6
                    d0 = 10.0
                    diff = 3
                    stage = 3
                else:
                    diff = 2
                    env, first_act, v0, d0 = generate_chess_puzzle(is960, 2, rng, search_depth=2)
                    stage = 2

            goal_tok = np.asarray(env.encode_goal(solver_to_move=True), dtype=np.uint8)
            cur_env = env.clone(fast=True)
            first_player = True
            obs_seq = [np.asarray(cur_env.encode_obs(), dtype=np.uint8)]
            legal_seq: list[list[int]] = []
            ranked_seq: list[list[tuple[int, float]]] = []
            tac_seq: list[bool] = []
            acts: list[int] = []
            t_chg: list[bool] = []
            to_move_first: list[bool] = [True]
            val_seq: list[float] = [float(v0)]
            dist_seq: list[float] = [float(min(32.0, d0))]

            cur_act: int | None = first_act
            max_plies = 10 if (p2_i < n_p2_target) else MAX_P1_LEN
            for ply in range(max_plies):
                if cur_env.outcome != "ongoing":
                    break
                if first_player:
                    sf_res = _stockfish_analyze_top_k(engine, cur_env, sf_depth=sf_depth, top_k=4) if engine else None
                    if sf_res is not None:
                        ranked, v_est, d_est = sf_res
                        val_seq[ply] = v_est
                        dist_seq[ply] = min(32.0, d_est)
                        cur_act = ranked[0][0]
                    else:
                        kb = (cur_act, float(v0)) if (ply == 0 and cur_act is not None) else None
                        ranked = rank_chess_top_moves(
                            cur_env,
                            search_depth=(1 if diff == 1 else 2),
                            top_k=3,
                            known_best=kb,
                        )
                        if not ranked:
                            break
                        if cur_act is None:
                            cur_act = ranked[0][0]
                    ranked_seq.append(ranked)
                else:
                    ranked_seq.append([])
                    if cur_act is None:
                        if engine is not None:
                            sf_opp = _stockfish_analyze_top_k(engine, cur_env, sf_depth=max(3, sf_depth - 2), top_k=1)
                            cur_act = sf_opp[0][0][0] if sf_opp is not None else None
                        if cur_act is None:
                            cur_act, _ = solve_chess(cur_env, depth=1)
                if cur_act is None:
                    break
                legal_seq.append(cur_env.legal_actions())
                tac_seq.append(bool(cur_env.is_tactical(cur_act)))
                acts.append(cur_act)
                out, chg = cur_env.step(cur_act)
                t_chg.append(chg)
                if chg:
                    first_player = not first_player
                to_move_first.append(first_player)
                obs_seq.append(np.asarray(cur_env.encode_obs(), dtype=np.uint8))
                next_d = max(1.0, dist_seq[-1] - (1.0 if not chg or first_player else 0.0))
                dist_seq.append(min(32.0, next_d))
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

            if p1_i < n_p1_target:
                w_steps = min(MAX_P1_LEN, step_cnt)
                p1["p1_goal"][p1_i] = goal_tok
                p1["p1_stg"][p1_i] = stage
                for off in range(MAX_P1_LEN + 1):
                    idx = min(off, w_steps)
                    p1["p1_obs"][p1_i, off] = obs_seq[idx]
                    w_m = 1.0 if (to_move_first[idx] == winner_is_first) else 0.0
                    p1["p1_win"][p1_i, off] = w_m
                    p1["p1_lose"][p1_i, off] = 1.0 - w_m
                for off in range(w_steps):
                    p1["p1_act"][p1_i, off] = acts[off]
                    p1["p1_tchg"][p1_i, off] = 1 if t_chg[off] else 0
                    p1["p1_vtrans"][p1_i, off] = 1.0
                for slot, m in enumerate((2, 3, 4)):
                    if w_steps >= m:
                        p1["p1_vmacro"][p1_i, slot] = 1.0
                if decisive and step_cnt <= MAX_P1_LEN:
                    p1["p1_vterm"][p1_i] = 1.0
                    p1["p1_tidx"][p1_i] = step_cnt
                p1_i += 1

            if p2_i < n_p2_target:
                for s_idx in range(step_cnt):
                    if not to_move_first[s_idx] or not ranked_seq[s_idx]:
                        continue
                    if p2_i >= n_p2_target:
                        break
                    if decisive and winner_is_first:
                        rem_moves = float(min(32, max(1, (step_cnt - s_idx + 1) // 2)))
                        t_val = 1.0
                    else:
                        rem_moves = float(min(32.0, max(1.0, dist_seq[s_idx])))
                        t_val = float(val_seq[s_idx])
                    hs_idx = min(step_cnt, s_idx + 2 if s_idx + 2 <= step_cnt else step_cnt)
                    ranked = ranked_seq[s_idx]
                    acts_pk, probs_pk = _pack_weighted_targets(ranked)
                    alt_ids = [a for a, _ in ranked[1:]]
                    p2["p2_obs"][p2_i] = obs_seq[s_idx]
                    p2["p2_hs"][p2_i] = obs_seq[hs_idx]
                    p2["p2_goal"][p2_i] = goal_tok
                    p2["p2_legal"][p2_i] = _pack_legal_actions(legal_seq[s_idx], ranked[0][0], alt_ids)
                    p2["p2_alts"][p2_i] = acts_pk
                    p2["p2_alt_p"][p2_i] = probs_pk
                    p2["p2_val"][p2_i] = t_val
                    p2["p2_dist"][p2_i] = rem_moves
                    p2["p2_tac"][p2_i] = 1.0 if tac_seq[s_idx] else 0.0
                    p2["p2_stg"][p2_i] = min(4, stage)
                    p2_i += 1
    finally:
        if engine is not None:
            try:
                engine.quit()
            except Exception:
                pass

    merged = {**p1, **p2}
    _save_shard_atomic(shard_path, merged)
    return shard_str


def _generate_draughts_king_endgame(rng: random.Random) -> tuple[Draughts100Env, int, float, float]:
    for _ in range(35):
        n_own = rng.randint(2, 5)
        n_opp = rng.randint(1, 3)
        squares = rng.sample(range(50), n_own + n_opp)
        b = [0] * 50
        for sq in squares[:n_own]:
            b[sq] = 2 if rng.random() < 0.78 else 1
        for sq in squares[n_own:]:
            b[sq] = 4 if rng.random() < 0.50 else 3
        env = Draughts100Env(board=b)
        if env.outcome != "ongoing":
            continue
        s_d = 4 if len(env.legal_actions()) <= 10 else 3
        act, val = solve_draughts100(env, depth=s_d)
        if act is not None and val > 1.2:
            if val > 500.0:
                est_dist = max(1.0, min(32.0, float(1000.0 + s_d - val) + 1.0))
                v_norm = 1.0
            else:
                est_dist = float(min(32, max(2, int(16.0 - min(12.0, val * 1.1)))))
                v_norm = float(max(-1.0, min(1.0, val / 6.0)))
            return env, act, v_norm, est_dist
    return generate_draughts100_puzzle(14, 24, rng, search_depth=3)


def _v5_draughts_worker(args: tuple[int, int, int, str]) -> str:
    n_p1_target, n_p2_target, worker_seed, shard_str = args
    shard_path = Path(shard_str)
    if shard_path.exists():
        return shard_str

    rng = random.Random(worker_seed)
    b_id = BUCKET_TO_ID["draughts100"]
    p1 = _alloc_p1_arrays(n_p1_target, b_id)
    p1["p1_2p"].fill(1.0)
    p2 = _alloc_p2_arrays(n_p2_target, b_id, is_two_player=True)

    p1_i = 0
    p2_i = 0
    while p1_i < n_p1_target or p2_i < n_p2_target:
        r_k = rng.random()
        if r_k < 0.50:
            env, first_act, v0, d0 = generate_draughts100_puzzle(14, 24, rng, search_depth=3)
            s_d = 3
            stage = 4
        elif r_k < 0.80:
            env, first_act, v0, d0 = generate_draughts100_puzzle(9, 16, rng, search_depth=3)
            s_d = 3
            stage = 3
        else:
            env, first_act, v0, d0 = _generate_draughts_king_endgame(rng)
            s_d = 3
            stage = 2

        goal_tok = np.asarray(env.encode_goal(solver_to_move=True), dtype=np.uint8)
        obs_seq = [np.asarray(env.encode_obs(), dtype=np.uint8)]
        acts: list[int] = []
        t_chg: list[bool] = []
        to_move_first: list[bool] = [True]
        legals_seq: list[list[int]] = []
        tac_seq: list[bool] = []
        val_seq: list[float] = [float(v0)]
        dist_seq: list[float] = [float(min(32.0, d0))]

        first_player = True
        cur_act: int | None = first_act
        cur_env = env.clone()
        for _ in range(MAX_P1_LEN):
            if cur_env.outcome != "ongoing":
                break
            if cur_act is None:
                if first_player:
                    d_use = 4 if len(cur_env.legal_actions()) <= 10 else s_d
                    cur_act, _ = solve_draughts100(cur_env, depth=d_use)
                else:
                    cur_act, _ = solve_draughts100(cur_env, depth=1)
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
            next_d = max(1.0, dist_seq[-1] - (1.0 if not chg or first_player else 0.0))
            dist_seq.append(min(32.0, next_d))
            if out == "side_to_move_lost":
                val_seq.append(-1.0)
            elif out == "draw":
                val_seq.append(0.0)
            else:
                val_seq.append(max(-1.0, min(1.0, cur_env.heuristic_eval() / 6.0)))
            cur_act = None

        step_cnt = len(acts)
        if step_cnt < 1:
            continue
        decisive = cur_env.outcome == "side_to_move_lost"
        winner_is_first = (not first_player) if decisive else True

        if p1_i < n_p1_target:
            p1["p1_goal"][p1_i] = goal_tok
            p1["p1_stg"][p1_i] = stage
            for off in range(MAX_P1_LEN + 1):
                idx = min(off, step_cnt)
                p1["p1_obs"][p1_i, off] = obs_seq[idx]
                w_m = 1.0 if (to_move_first[idx] == winner_is_first) else 0.0
                p1["p1_win"][p1_i, off] = w_m
                p1["p1_lose"][p1_i, off] = 1.0 - w_m
            for off in range(step_cnt):
                p1["p1_act"][p1_i, off] = acts[off]
                p1["p1_tchg"][p1_i, off] = 1 if t_chg[off] else 0
                p1["p1_vtrans"][p1_i, off] = 1.0
            for slot, m in enumerate((2, 3, 4)):
                if step_cnt >= m:
                    p1["p1_vmacro"][p1_i, slot] = 1.0
            if decisive:
                p1["p1_vterm"][p1_i] = 1.0
                p1["p1_tidx"][p1_i] = step_cnt
            p1_i += 1

        if p2_i < n_p2_target:
            for s_idx in range(step_cnt):
                if not to_move_first[s_idx]:
                    continue
                if p2_i >= n_p2_target:
                    break
                if decisive and winner_is_first:
                    rem_moves = float(min(32, max(1, (step_cnt - s_idx + 1) // 2)))
                    t_val = 1.0
                else:
                    rem_moves = float(min(32.0, max(1.0, dist_seq[s_idx])))
                    t_val = float(val_seq[s_idx])
                hs_idx = min(step_cnt, s_idx + 1)
                acts_pk, probs_pk = _pack_alt_targets(acts[s_idx], [])
                p2["p2_obs"][p2_i] = obs_seq[s_idx]
                p2["p2_hs"][p2_i] = obs_seq[hs_idx]
                p2["p2_goal"][p2_i] = goal_tok
                p2["p2_legal"][p2_i] = _pack_legal_actions(legals_seq[s_idx], acts[s_idx], [])
                p2["p2_alts"][p2_i] = acts_pk
                p2["p2_alt_p"][p2_i] = probs_pk
                p2["p2_val"][p2_i] = t_val
                p2["p2_dist"][p2_i] = rem_moves
                p2["p2_tac"][p2_i] = 1.0 if tac_seq[s_idx] else 0.0
                p2["p2_stg"][p2_i] = stage
                p2_i += 1

    merged = {**p1, **p2}
    _save_shard_atomic(shard_path, merged)
    return shard_str


def _split_counts(total: int, splits: int) -> list[int]:
    if splits <= 0 or total <= 0:
        return []
    base = total // splits
    rem = total % splits
    return [base + (1 if i < rem else 0) for i in range(splits)]


def _generate_pgx_chess_gpu_p1(
    n_p1_target: int,
    seed: int,
    shard_path: Path,
) -> dict[str, torch.Tensor] | None:
    if n_p1_target <= 0:
        return None
    if shard_path.exists():
        return torch.load(str(shard_path), map_location="cpu", weights_only=True)

    from pgx_ludax_adapter import (
        PgxBatchAdapter,
        detect_backends,
        jax_to_torch_dlpack,
        torch_to_jax_dlpack,
    )

    backends = detect_backends()
    if not (backends.get("pgx") and backends.get("jax")):
        return None

    t0 = time.perf_counter()
    bsz = min(64, max(8, n_p1_target))
    dev_str = "cuda" if (torch.cuda.is_available() and backends.get("jax_gpu")) else "cpu"
    adapter = PgxBatchAdapter("chess", batch_size=bsz, seed=seed, output_backend="torch", device=dev_str)
    b_id = BUCKET_TO_ID["chess"]
    p1 = _alloc_p1_arrays(n_p1_target, b_id)
    p1["p1_2p"].fill(1.0)
    rng_np = np.random.default_rng(seed)

    # Verify zero-copy DLPack bridge roundtrip cleanly once
    cur_step = adapter._format_step(adapter.state, solver_to_move=True)
    obs_probe = cur_step.obs.to(torch.int32).contiguous()
    if obs_probe.device.type == "cpu" or backends.get("jax_gpu"):
        roundtrip_obs = jax_to_torch_dlpack(torch_to_jax_dlpack(obs_probe))
        assert tuple(roundtrip_obs.shape) == (bsz, OBS_LENGTH)

    p1_i = 0
    while p1_i < n_p1_target:
        adapter.reset()
        # Diversify opening depth on Pgx GPU before recording 8-step JEPA trajectory
        warmup_plies = int(rng_np.integers(2, 12))
        cur_step = adapter._format_step(adapter.state, solver_to_move=True)
        for _ in range(warmup_plies):
            lmask_cpu = cur_step.legal_mask.detach().cpu().numpy()
            acts_w = np.zeros((bsz,), dtype=np.int64)
            for r in range(bsz):
                valid_a = np.flatnonzero(lmask_cpu[r])
                acts_w[r] = int(valid_a[int(rng_np.integers(0, len(valid_a)))]) if len(valid_a) > 0 else 0
            cur_step = adapter.step(acts_w, solver_to_move=True)

        obs_seq = np.zeros((bsz, MAX_P1_LEN + 1, OBS_LENGTH), dtype=np.uint8)
        act_seq = np.zeros((bsz, MAX_P1_LEN), dtype=np.int16)
        vtrans_seq = np.zeros((bsz, MAX_P1_LEN), dtype=np.float32)
        tchg_seq = np.zeros((bsz, MAX_P1_LEN), dtype=np.uint8)
        alive = np.ones((bsz,), dtype=bool)
        decisive = np.zeros((bsz,), dtype=bool)
        term_step = np.full((bsz,), MAX_P1_LEN, dtype=np.int16)
        winner_first = np.ones((bsz,), dtype=bool)

        obs_seq[:, 0] = np.clip(cur_step.obs.detach().cpu().numpy(), 0, 255).astype(np.uint8)
        goal_0 = np.clip(cur_step.goal.detach().cpu().numpy(), 0, 255).astype(np.uint8)
        term_0 = cur_step.metadata["terminated"] | cur_step.metadata["truncated"]
        alive &= ~term_0

        for off in range(MAX_P1_LEN):
            lmask_cpu = cur_step.legal_mask.detach().cpu().numpy()
            acts_step = np.zeros((bsz,), dtype=np.int64)
            for r in range(bsz):
                if not alive[r]:
                    continue
                valid_a = np.flatnonzero(lmask_cpu[r])
                if len(valid_a) == 0:
                    alive[r] = False
                    continue
                acts_step[r] = int(valid_a[int(rng_np.integers(0, len(valid_a)))])
                act_seq[r, off] = acts_step[r]
                vtrans_seq[r, off] = 1.0
                tchg_seq[r, off] = 1
            next_step = adapter.step(acts_step, solver_to_move=((off + 1) % 2 == 0))
            next_obs = np.clip(next_step.obs.detach().cpu().numpy(), 0, 255).astype(np.uint8)
            next_term = next_step.metadata["terminated"]
            next_trunc = next_step.metadata["truncated"]
            rew_np = next_step.reward.detach().cpu().numpy()
            for r in range(bsz):
                if not alive[r]:
                    continue
                obs_seq[r, off + 1] = next_obs[r]
                if next_term[r] or next_trunc[r]:
                    alive[r] = False
                    term_step[r] = off + 1
                    if next_term[r] and abs(float(rew_np[r])) > 0.5:
                        decisive[r] = True
                        # Side at off made the mating move -> off % 2 == 0 means first player won
                        winner_first[r] = (off % 2) == 0
            cur_step = next_step

        for r in range(bsz):
            if p1_i >= n_p1_target:
                break
            sc = int(np.sum(vtrans_seq[r] > 0.5))
            if sc < 1:
                continue
            p1["p1_obs"][p1_i] = obs_seq[r]
            p1["p1_goal"][p1_i] = goal_0[r]
            p1["p1_act"][p1_i] = act_seq[r]
            p1["p1_vtrans"][p1_i] = vtrans_seq[r]
            p1["p1_tchg"][p1_i] = tchg_seq[r]
            p1["p1_stg"][p1_i] = 2 if sc > 4 else 1
            for off in range(sc + 1):
                if off > sc:
                    break
                is_first_turn = (off % 2) == 0
                w_m = 1.0 if (is_first_turn == winner_first[r]) else 0.0
                p1["p1_win"][p1_i, off] = w_m
                p1["p1_lose"][p1_i, off] = 1.0 - w_m
            for off in range(sc + 1, MAX_P1_LEN + 1):
                p1["p1_obs"][p1_i, off] = obs_seq[r, sc]
                p1["p1_win"][p1_i, off] = p1["p1_win"][p1_i, sc]
                p1["p1_lose"][p1_i, off] = p1["p1_lose"][p1_i, sc]
            for slot, m in enumerate((2, 3, 4)):
                if sc >= m:
                    p1["p1_vmacro"][p1_i, slot] = 1.0
            if decisive[r]:
                p1["p1_vterm"][p1_i] = 1.0
                p1["p1_tidx"][p1_i] = sc
            p1_i += 1

    # Add dummy empty P2 dict so schema matches shard merger cleanly (all P2 chess comes from Stockfish shards)
    p2_empty = _alloc_p2_arrays(0, b_id, is_two_player=True)
    merged = {**p1, **p2_empty}
    _save_shard_atomic(shard_path, merged)
    print(
        f"[corpus_v5] Pgx JAX-{dev_str.upper()} generated {n_p1_target} chess P1 trajectories in {time.perf_counter()-t0:.1f}s -> {shard_path.name}",
        flush=True,
    )
    return {k: torch.from_numpy(v) for k, v in merged.items()}


def build_or_load_corpus_v5_mastery(
    cache_dir: str | Path,
    quotas: dict[str, tuple[int, int]] | None = None,
    corpus_profile: str = "default",
    seed: int = V5_SEED,
    workers: int | None = None,
    sf_depth: int = 6,
    auto_install_stockfish: bool = True,
    use_pgx: bool | None = None,
    output_filename: str = "",
) -> dict[str, torch.Tensor]:
    cdir = Path(cache_dir)
    if quotas is not None:
        q_map = quotas
        prof_tag = corpus_profile
    elif corpus_profile == "30k":
        q_map = V5_30K_QUOTAS
        prof_tag = "30k"
    else:
        q_map = V5_QUOTAS
        prof_tag = "default"

    if not output_filename:
        output_filename = "corpus_v5_pgx_30k.pt" if prof_tag == "30k" else "corpus_v5_mastery.pt"
    out_path = cdir / output_filename
    exp_p1 = sum(v[0] for v in q_map.values())
    exp_p2 = sum(v[1] for v in q_map.values())

    if out_path.exists():
        data = torch.load(str(out_path), map_location="cpu", weights_only=True)
        if data["p1_obs"].shape[0] >= exp_p1 and data["p2_obs"].shape[0] >= exp_p2:
            print(
                f"[corpus_v5] Loaded cached mastery corpus ({prof_tag}): P1={data['p1_obs'].shape[0]}, P2={data['p2_obs'].shape[0]}",
                flush=True,
            )
            return data

    t0 = time.perf_counter()
    shard_dir = cdir / (f"v5_shards_{prof_tag}" if prof_tag != "default" else "v5_shards")
    shard_dir.mkdir(parents=True, exist_ok=True)
    n_workers = workers or max(1, min(os.cpu_count() or 2, 16))
    sf_path = ensure_stockfish(auto_install=auto_install_stockfish)

    from pgx_ludax_adapter import detect_backends

    backends = detect_backends()
    pgx_active = (
        bool(backends.get("pgx") and backends.get("jax"))
        if use_pgx is True
        else (bool(backends.get("pgx") and backends.get("jax_gpu")) if use_pgx is None else False)
    )
    print(
        f"[corpus_v5] Profile={prof_tag} (target P1={exp_p1}, P2={exp_p2}) | Stockfish={'found: ' + sf_path if sf_path else 'fallback'} | "
        f"Pgx={'ON (jax_gpu=' + str(backends.get('jax_gpu')) + ')' if pgx_active else 'OFF'} | workers={n_workers}",
        flush=True,
    )

    rubik_tasks: list[tuple[int, int, int, int, str, int]] = []
    chess_tasks: list[tuple[str, int, int, int, str, str | None, int]] = []
    draughts_tasks: list[tuple[int, int, int, str]] = []
    expected_shards: list[Path] = []

    splits_map = {
        "rubik_2x2": max(2, min(6, n_workers // 2)),
        "rubik_3x3": max(2, min(8, n_workers // 2)),
        "rubik_4x4": max(2, min(8, n_workers // 2)),
        "rubik_5x5": max(2, min(8, n_workers // 2)),
        "draughts100": max(2, min(6, n_workers // 2)),
        "chess": max(4, min(12, n_workers)),
        "chess960": max(4, min(12, n_workers)),
    }

    for b_idx, bname in enumerate(BUCKETS):
        p1_tot, p2_tot = q_map[bname]
        if p1_tot <= 0 and p2_tot <= 0:
            continue
        rem_p1 = p1_tot
        if bname == "chess" and pgx_active and p1_tot >= 100:
            pgx_p1_n = min(p1_tot // 3, 1200)
            pgx_sp = shard_dir / "chess_pgx_s00.pt"
            _generate_pgx_chess_gpu_p1(pgx_p1_n, seed + 88_888, pgx_sp)
            if pgx_sp.exists():
                expected_shards.append(pgx_sp)
                rem_p1 -= pgx_p1_n

        splits = min(splits_map[bname], max(1, min(max(1, rem_p1), max(1, p2_tot))))
        p1_parts = _split_counts(rem_p1, splits) if rem_p1 > 0 else [0] * splits
        p2_parts = _split_counts(p2_tot, splits) if p2_tot > 0 else [0] * splits
        for s_i in range(splits):
            p1_c = p1_parts[s_i]
            p2_c = p2_parts[s_i]
            w_seed = seed + b_idx * 100_000 + s_i * 977
            sp = shard_dir / f"{bname}_s{s_i:02d}.pt"
            expected_shards.append(sp)
            if sp.exists():
                continue
            if bname.startswith("rubik_"):
                sz = int(bname.split("_")[1][0])
                red_b = 12 if sz == 4 else (4 if sz == 5 else 0)
                rubik_tasks.append((sz, p1_c, p2_c, w_seed, str(sp), red_b))
            elif bname == "draughts100":
                draughts_tasks.append((p1_c, p2_c, w_seed, str(sp)))
            else:
                chess_tasks.append((bname, p1_c, p2_c, w_seed, str(sp), sf_path, sf_depth))

    todo_tot = len(rubik_tasks) + len(chess_tasks) + len(draughts_tasks)
    print(
        f"[corpus_v5] Shards status: {len(expected_shards) - todo_tot}/{len(expected_shards)} cached, building {todo_tot} shards...",
        flush=True,
    )

    if todo_tot > 0:
        if n_workers == 1:
            for t in chess_tasks:
                _v5_chess_worker(t)
            for t in rubik_tasks:
                _v5_rubik_worker(t)
            for t in draughts_tasks:
                _v5_draughts_worker(t)
        else:
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=n_workers) as pool:
                if chess_tasks:
                    for done_i, _ in enumerate(pool.imap_unordered(_v5_chess_worker, chess_tasks), 1):
                        if done_i % 4 == 0 or done_i == len(chess_tasks):
                            print(f"[corpus_v5] chess/960 shards {done_i}/{len(chess_tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)
                if rubik_tasks:
                    for done_i, _ in enumerate(pool.imap_unordered(_v5_rubik_worker, rubik_tasks), 1):
                        if done_i % 4 == 0 or done_i == len(rubik_tasks):
                            print(f"[corpus_v5] rubik shards {done_i}/{len(rubik_tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)
                if draughts_tasks:
                    for done_i, _ in enumerate(pool.imap_unordered(_v5_draughts_worker, draughts_tasks), 1):
                        if done_i % 2 == 0 or done_i == len(draughts_tasks):
                            print(f"[corpus_v5] draughts shards {done_i}/{len(draughts_tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    loaded_shards = [torch.load(str(sp), map_location="cpu", weights_only=True) for sp in expected_shards]
    merged: dict[str, torch.Tensor] = {}
    keys = list(loaded_shards[0].keys())
    for k in keys:
        merged[k] = torch.cat([sd[k] for sd in loaded_shards], dim=0)

    tmp_out = out_path.with_suffix(".pt.tmp")
    torch.save(merged, str(tmp_out))
    os.replace(tmp_out, out_path)
    dt = time.perf_counter() - t0
    print(
        f"[corpus_v5] Built mastery corpus ({prof_tag}) in {dt:.1f}s -> P1={merged['p1_obs'].shape[0]}, P2={merged['p2_obs'].shape[0]}, saved {out_path}",
        flush=True,
    )
    return merged


if __name__ == "__main__":
    import corpus_v5_mastery as _self_mod

    parser = argparse.ArgumentParser(description="TS-15/17 v5 Resumable Multi-Domain Mastery Corpus Builder")
    parser.add_argument("--cache-dir", default="/content/ts17_cache")
    parser.add_argument("--corpus-profile", choices=["default", "30k"], default="default")
    parser.add_argument("--output-filename", default="")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--sf-depth", type=int, default=6)
    parser.add_argument("--no-auto-stockfish", action="store_true")
    parser.add_argument("--use-pgx", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        smoke_q = {b: (12, 36) for b in BUCKETS}
        corp = _self_mod.build_or_load_corpus_v5_mastery(
            cache_dir=args.cache_dir,
            quotas=smoke_q,
            corpus_profile="smoke",
            workers=max(1, args.workers) if args.workers > 0 else 2,
            sf_depth=max(3, min(4, args.sf_depth)),
            auto_install_stockfish=False,
            use_pgx=(True if args.use_pgx else False),
            output_filename="corpus_v5_smoke.pt",
        )
        assert corp["p1_obs"].shape[0] >= 84
        assert corp["p2_obs"].shape[0] >= 252
        assert float(corp["p2_dist"].max().item()) <= 32.0
        assert (corp["p2_legal"][:, 0] >= 0).all()
        for k, t in corp.items():
            if t.is_floating_point():
                assert not torch.isnan(t).any(), f"NaN in {k}"
                assert not torch.isinf(t).any(), f"Inf in {k}"
        print(
            "Smoke v5 OK:",
            {k: tuple(v.shape) for k, v in corp.items() if k in ("p1_obs", "p2_obs", "p2_dist", "p2_bkt")},
            flush=True,
        )
    else:
        corp = _self_mod.build_or_load_corpus_v5_mastery(
            cache_dir=args.cache_dir,
            corpus_profile=args.corpus_profile,
            workers=args.workers if args.workers > 0 else None,
            sf_depth=args.sf_depth,
            auto_install_stockfish=(not args.no_auto_stockfish),
            use_pgx=(True if args.use_pgx else None),
            output_filename=args.output_filename,
        )
        print("Full v5 corpus OK:", corp["p1_obs"].shape, corp["p2_obs"].shape, flush=True)

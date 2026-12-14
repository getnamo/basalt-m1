from __future__ import annotations

import argparse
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

from corpus_v3 import BUCKET_TO_ID
from corpus_v5_mastery import _generate_chess_endgame, ensure_stockfish
from corpus_v6_state_model import (
    TARGET_EXACT_ORACLE,
    TARGET_MULTI_PV,
    V6_ALT_WIDTH,
    V6_DOMAINS,
    V6_DOMAIN_TO_ID,
    V6_MAX_P1_STEPS,
    V6_TO_TRAINER_BUCKET,
    _alloc_v6_p1,
    _alloc_v6_p2,
    _dedup_rubik_solution_cycles,
    _domain_goal_table,
    _is_markov_exact_step,
    _save_shard_atomic,
    _scramble_cycle_deduped,
    _split_counts,
    compute_canonical_state_hash,
    decode_obs_to_env,
    extract_heldout_hashes,
    pack_v6_policy_targets,
)
from envs_unified import (
    OBS_LENGTH,
    ChessEnv,
    Draughts100Env,
    RubikEnv,
    _build_rubik_tables,
    chess_material_balance_cp,
    chess_piece_count,
    draughts100_tactical_eval,
    generate_draughts100_puzzle,
    native_chess_qsearch,
    rubik_inverse_action,
    solve_chess,
    solve_draughts100_qsearch,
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
    solve_rubik_complete,
)

V7_SCHEMA_VERSION = 7
V7_SEED = 20270707
V7_QUIET_THRESHOLD_CP = 65.0
V7_NNUE_LAMBDA = 0.80
V7_NNUE_CP_SCALE = 410.0

V7_FULL_QUOTAS: dict[str, tuple[int, int]] = {
    "rubik_2x2": (50_000, 90_000),
    "rubik_3x3": (70_000, 110_000),
    "rubik_4x4": (55_000, 85_000),
    "rubik_5x5": (55_000, 85_000),
    "chess": (25_000, 40_000),
    "chess960": (25_000, 40_000),
    "draughts100": (18_000, 30_000),
}

V7_SMOKE_QUOTAS: dict[str, tuple[int, int]] = {
    "rubik_2x2": (100, 200),
    "rubik_3x3": (100, 200),
    "rubik_4x4": (100, 200),
    "rubik_5x5": (100, 200),
    "chess": (100, 200),
    "chess960": (100, 200),
    "draughts100": (100, 200),
}

SUBGOAL_STEP_HORIZON = 0
SUBGOAL_2X2_FRONTIER = 1
SUBGOAL_RUBIK_KOCIEMBA = 2
SUBGOAL_RUBIK_REDUCTION = 3
SUBGOAL_CHESS_QUIET = 4
SUBGOAL_CHESS_ENDGAME_MLH = 5
SUBGOAL_DRAUGHTS_TACTICAL = 6


def _alloc_v7_p2(n_p2: int, domain_id: int, target_type: int) -> dict[str, np.ndarray]:
    base = _alloc_v6_p2(n_p2, domain_id, target_type)
    base["p2_cp_eval"] = np.zeros((n_p2,), dtype=np.float32)
    base["p2_qsearch_cp"] = np.zeros((n_p2,), dtype=np.float32)
    base["p2_wdl_z"] = np.full((n_p2,), 0.5, dtype=np.float32)
    base["p2_piece_count"] = np.zeros((n_p2,), dtype=np.uint8)
    base["p2_is_quiet"] = np.ones((n_p2,), dtype=bool)
    base["p2_is_endgame_mlh"] = np.zeros((n_p2,), dtype=bool)
    base["p2_subgoal_kind"] = np.zeros((n_p2,), dtype=np.uint8)
    return base


def compute_nnue_value_target(
    cp_eval: float,
    wdl_z: float,
    lam: float = V7_NNUE_LAMBDA,
    cp_scale: float = V7_NNUE_CP_SCALE,
) -> float:
    scaled = max(-12.0, min(12.0, float(cp_eval) / max(1.0, float(cp_scale))))
    p_cp = 1.0 / (1.0 + math.exp(-scaled))
    z = max(0.0, min(1.0, float(wdl_z)))
    p_mix = max(0.0, min(1.0, float(lam) * p_cp + (1.0 - float(lam)) * z))
    return float(max(-1.0, min(1.0, 2.0 * p_mix - 1.0)))


def _v7_rubik2_worker(args: tuple[int, int, int, str, str, set[int]]) -> str:
    n_p1, n_p2, seed, shard_str, cache_dir_str, heldout_hashes = args
    shard_path = Path(shard_str)
    if shard_path.exists():
        return shard_str

    rng = random.Random(seed)
    dist_table = build_or_load_2x2_bfs_table(cache_dir_str)
    p1 = _alloc_v6_p1(n_p1, V6_DOMAIN_TO_ID["rubik_2x2"])
    p2 = _alloc_v7_p2(n_p2, V6_DOMAIN_TO_ID["rubik_2x2"], TARGET_EXACT_ORACLE)

    p1_i = 0
    p1_pairs = sample_2x2_stratified_coords(
        n_p1 + max(32, n_p1 // 4),
        rng,
        cache_dir=cache_dir_str,
        hard_fraction=0.65,
        frontier_focus=True,
    )
    pair_idx = 0
    while p1_i < n_p1:
        if pair_idx < len(p1_pairs):
            coord, g = p1_pairs[pair_idx]
            pair_idx += 1
        else:
            coord, g = sample_2x2_stratified_coords(
                1, rng, cache_dir=cache_dir_str, hard_fraction=0.65, frontier_focus=True
            )[0]
        info = query_canonical_coord_with_rotation(
            coord, g, dist_table, include_other_corners=True, value_denom=16.0
        )
        env = RubikEnv(2, info["stickers"])
        d_prev = info["d_star"]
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
                d_now = query_2x2_state(env.stickers, cache_dir=cache_dir_str)["d_star"]
                p1["p1_obs_seq"][p1_i, j + 1] = np.asarray(env.encode_obs(), dtype=np.uint8)
                p1["p1_action_seq"][p1_i, j] = act
                p1["p1_inv_act_seq"][p1_i, j] = rubik_inverse_action(act)
                p1["p1_step_mask"][p1_i, j] = True
                p1["p1_is_terminal"][p1_i, j] = bool(env.is_solved)
                p1["p1_dist_delta"][p1_i, j] = int(max(-127, min(127, d_now - d_prev)))
                d_prev = d_now
        p1_i += 1

    p2_i = 0
    while p2_i < n_p2:
        batch_pairs = sample_2x2_stratified_coords(
            min(256, (n_p2 - p2_i) + 16),
            rng,
            cache_dir=cache_dir_str,
            hard_fraction=0.65,
            frontier_focus=True,
        )
        for coord, g in batch_pairs:
            if p2_i >= n_p2:
                break
            info = query_canonical_coord_with_rotation(
                coord, g, dist_table, include_other_corners=True, value_denom=16.0
            )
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
            p2["p2_hs_horizon"][p2_i] = hs_steps
            p2["p2_best_action"][p2_i] = best_act
            p2["p2_alt_actions"][p2_i] = acts_pk
            p2["p2_alt_probs"][p2_i] = probs_pk
            p2["p2_value_target"][p2_i] = float(info["value_target"])
            p2["p2_dist_to_goal"][p2_i] = d_star
            p2["p2_state_hash"][p2_i] = h_val
            p2["p2_subgoal_kind"][p2_i] = SUBGOAL_2X2_FRONTIER if d_star >= 7 else SUBGOAL_STEP_HORIZON
            p2_i += 1

    _save_shard_atomic(shard_path, {**p1, **p2})
    return shard_str


def _v7_rubik_n_worker(args: tuple[int, int, int, int, str, set[int], int]) -> str:
    size, n_p1, n_p2, seed, shard_str, heldout_hashes, complete_red_budget = args
    shard_path = Path(shard_str)
    if shard_path.exists():
        return shard_str

    rng = random.Random(seed)
    domain_id = V6_DOMAIN_TO_ID[f"rubik_{size}x{size}"]
    p1 = _alloc_v6_p1(n_p1, domain_id)
    p2 = _alloc_v7_p2(n_p2, domain_id, TARGET_EXACT_ORACLE)

    max_d_map = {3: 22, 4: 22, 5: 24}
    val_denom_map = {3: 21.0, 4: 24.0, 5: 28.0}
    max_d = max_d_map[size]
    val_denom = val_denom_map[size]

    p1_i = 0
    p2_i = 0
    red_used = 0
    while p1_i < n_p1 or p2_i < n_p2:
        is_complete_reduction = False
        if size == 3:
            if rng.random() < 0.30:
                depth = rng.randint(1, 10)
                env, inv_sol = _scramble_cycle_deduped(3, depth, rng)
                if depth >= 8:
                    k_sol = solve_rubik_3x3_complete(env.stickers, target_length=21)
                    sol = k_sol if len(k_sol) < len(inv_sol) else inv_sol
                else:
                    sol = inv_sol
            else:
                depth = rng.randint(11, max_d)
                env, inv_sol = _scramble_cycle_deduped(3, depth, rng)
                k_sol = solve_rubik_3x3_complete(env.stickers, target_length=21)
                sol = k_sol if len(k_sol) <= len(inv_sol) else inv_sol
            sol = _dedup_rubik_solution_cycles(env, _normalize_unified_moves(sol, 3) or sol)
            sub_kind = SUBGOAL_RUBIK_KOCIEMBA
        elif red_used < complete_red_budget and rng.random() < (0.14 if size == 4 else 0.08):
            red_used += 1
            depth = rng.randint(18, 40 if size == 4 else 48)
            env, _ = RubikEnv.scramble(size=size, depth=depth, rng=rng)
            raw_sol = solve_rubik_complete(size, env.stickers)
            sol = _dedup_rubik_solution_cycles(env, _normalize_unified_moves(raw_sol, size) or raw_sol)
            is_complete_reduction = True
            sub_kind = SUBGOAL_RUBIK_REDUCTION
        else:
            depth = rng.randint(1, max_d)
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
            if is_complete_reduction and sol_len > 28:
                tail_start = max(0, sol_len - 14)
                head_picks = rng.sample(range(tail_start), min(28, tail_start)) if tail_start > 0 else []
                step_indices = sorted(set(list(range(tail_start, sol_len)) + head_picks))
            elif sol_len > 14:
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
                hs_steps = min(rem, k)
                hs_idx = t + hs_steps
                exact_dist = -1 if (is_complete_reduction and rem > 20) else rem
                eff_rem = min(32.0, float(rem))
                p2["p2_obs"][p2_i] = obs_arr
                p2["p2_next_obs"][p2_i] = states_obs[t + 1]
                p2["p2_hs_obs"][p2_i] = states_obs[hs_idx]
                p2["p2_has_hs"][p2_i] = True
                p2["p2_hs_horizon"][p2_i] = hs_steps
                p2["p2_best_action"][p2_i] = best_act
                p2["p2_alt_actions"][p2_i] = acts_pk
                p2["p2_alt_probs"][p2_i] = probs_pk
                p2["p2_value_target"][p2_i] = float(max(-1.0, min(1.0, 1.0 - 2.0 * eff_rem / val_denom)))
                p2["p2_dist_to_goal"][p2_i] = exact_dist
                p2["p2_state_hash"][p2_i] = h_val
                p2["p2_subgoal_kind"][p2_i] = sub_kind
                p2_i += 1

    _save_shard_atomic(shard_path, {**p1, **p2})
    return shard_str


def _sf_pov_cp_and_wdl(score: chess.engine.PovScore, ply: int) -> tuple[float, bool, int, float]:
    if score.is_mate():
        m = int(score.mate() or 1)
        if m > 0:
            cp = max(1200.0, 10000.0 - 50.0 * float(m))
            return cp, True, m, 1.0
        cp = min(-1200.0, -10000.0 - 50.0 * float(m))
        return cp, True, m, 0.0
    cp = float(score.score(mate_score=10000) or 0)
    try:
        wdl = score.wdl(model="sf", ply=max(1, int(ply)))
        z = float(wdl.expectation())
    except Exception:
        z = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, cp / 260.0))))
    return cp, False, 0, z


def _stockfish_analyze_v7(
    engine: Any,
    env: ChessEnv,
    sf_depth: int,
    top_k: int = 6,
) -> dict[str, Any] | None:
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
            q_is_mate = False
    except Exception:
        q_cp = native_chess_qsearch(env.board, max_q_depth=4)
        q_is_mate = False

    try:
        infos = engine.analyse(
            env.board,
            chess.engine.Limit(depth=sf_depth, time=0.075),
            multipv=min(min(4, top_k), len(amap)),
        )
    except Exception:
        return None
    if isinstance(infos, dict):
        infos = [infos]
    if not infos:
        return None

    scored_pawns: list[tuple[int, float]] = []
    root_cp = 0.0
    root_is_mate = False
    root_mate_n = 0
    root_wdl_z = 0.5

    for idx, info in enumerate(infos):
        pv = info.get("pv")
        score = info.get("score")
        if not pv or score is None:
            continue
        aid = uci_map.get(pv[0].uci())
        if aid is None:
            continue
        pov = score.pov(env.board.turn)
        cp_i, is_m, m_n, z_i = _sf_pov_cp_and_wdl(pov, ply)
        if is_m:
            sc_pawns = (1000.0 - float(m_n)) if m_n > 0 else (-1000.0 - float(m_n))
        else:
            sc_pawns = cp_i / 100.0
        if idx == 0:
            root_cp = cp_i
            root_is_mate = is_m
            root_mate_n = m_n
            root_wdl_z = z_i
        scored_pawns.append((aid, sc_pawns))

    if not scored_pawns:
        return None

    return {
        "scored": scored_pawns[:top_k],
        "cp_eval": float(max(-10000.0, min(10000.0, root_cp))),
        "qsearch_cp": float(max(-10000.0, min(10000.0, q_cp))),
        "q_is_mate": q_is_mate,
        "is_mate": root_is_mate,
        "mate_n": root_mate_n,
        "wdl_z": float(root_wdl_z),
    }


def _fallback_analyze_v7(
    env: ChessEnv,
    search_depth: int = 2,
    top_k: int = 6,
) -> dict[str, Any] | None:
    amap = env.legal_action_map()
    if not amap:
        return None
    q_cp = native_chess_qsearch(env.board, max_q_depth=4)
    best_act_opt, best_sc = solve_chess(env, depth=search_depth)
    if best_act_opt is None:
        return None
    best_act = int(best_act_opt)
    others = [a for a in amap if a != best_act]
    others.sort(
        key=lambda a: (0 if env.board.gives_check(amap[a]) else (1 if env.board.is_capture(amap[a]) else 2))
    )
    scored: list[tuple[int, float]] = [(best_act, float(best_sc))]
    for act in others[: max(top_k - 1, 5)]:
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
        plies = max(1, int(round(1000.0 + search_depth - top_sc)))
        mate_n = max(1, (plies + 1) // 2)
        cp_eval = max(1200.0, 10000.0 - 50.0 * float(mate_n))
        return {
            "scored": scored[:top_k],
            "cp_eval": cp_eval,
            "qsearch_cp": float(max(-10000.0, min(10000.0, q_cp))),
            "q_is_mate": abs(q_cp) >= 5000.0,
            "is_mate": True,
            "mate_n": mate_n,
            "wdl_z": 1.0,
        }
    if top_sc <= -500.0:
        plies = max(1, int(round(1000.0 + search_depth + top_sc)))
        mate_n = -max(1, (plies + 1) // 2)
        cp_eval = min(-1200.0, -10000.0 - 50.0 * float(mate_n))
        return {
            "scored": scored[:top_k],
            "cp_eval": cp_eval,
            "qsearch_cp": float(max(-10000.0, min(10000.0, q_cp))),
            "q_is_mate": abs(q_cp) >= 5000.0,
            "is_mate": True,
            "mate_n": mate_n,
            "wdl_z": 0.0,
        }

    cp_eval = float(max(-3000.0, min(3000.0, top_sc * 100.0)))
    wdl_z = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, cp_eval / 260.0))))
    return {
        "scored": scored[:top_k],
        "cp_eval": cp_eval,
        "qsearch_cp": float(max(-10000.0, min(10000.0, q_cp))),
        "q_is_mate": False,
        "is_mate": False,
        "mate_n": 0,
        "wdl_z": float(wdl_z),
    }


def _sample_natural_chess_endgame_v7(is960: bool, scharnagl: int, rng: random.Random) -> ChessEnv | None:
    templates = [
        ([chess.PAWN], []),
        ([chess.BISHOP, chess.KNIGHT], []),
        ([chess.ROOK, chess.PAWN], [chess.ROOK]),
        ([chess.QUEEN, chess.PAWN], [chess.QUEEN]),
        ([chess.ROOK], []),
        ([chess.QUEEN], []),
        ([chess.BISHOP, chess.PAWN], [chess.KNIGHT]),
        ([chess.QUEEN, chess.ROOK], [chess.PAWN]),
    ]
    for _ in range(40):
        w_pcs, b_pcs = rng.choice(templates)
        b = chess.Board(chess960=is960)
        b.clear()
        sqs = rng.sample(range(64), 10)
        wk, bk = sqs[0], sqs[1]
        if chess.square_distance(wk, bk) <= 1:
            continue
        b.set_piece_at(wk, chess.Piece(chess.KING, chess.WHITE))
        b.set_piece_at(bk, chess.Piece(chess.KING, chess.BLACK))
        idx = 2
        for pt in w_pcs:
            sq = sqs[idx]
            idx += 1
            if pt == chess.PAWN and chess.square_rank(sq) in (0, 7):
                sq = chess.square(chess.square_file(sq), rng.randint(2, 6))
            if b.piece_at(sq) is not None:
                continue
            b.set_piece_at(sq, chess.Piece(pt, chess.WHITE))
        for pt in b_pcs:
            sq = sqs[idx]
            idx += 1
            if pt == chess.PAWN and chess.square_rank(sq) in (0, 7):
                sq = chess.square(chess.square_file(sq), rng.randint(1, 5))
            if b.piece_at(sq) is not None:
                continue
            b.set_piece_at(sq, chess.Piece(pt, chess.BLACK))
        b.turn = chess.WHITE
        if rng.random() < 0.40:
            b = b.mirror()
        if not b.is_valid():
            continue
        env = ChessEnv(board=b, chess960=is960, scharnagl=scharnagl)
        if env.outcome == "ongoing" and env.legal_actions():
            return env
    return _generate_chess_endgame(is960, rng)


def _sample_chess_root_v7(
    is960: bool,
    scharnagl: int,
    want_endgame_mlh: bool,
    rng: random.Random,
    engine: Any | None,
) -> ChessEnv:
    if want_endgame_mlh:
        eg = _sample_natural_chess_endgame_v7(is960, scharnagl, rng)
        if eg is not None:
            eg.board.halfmove_clock = 0
            return eg

    env = ChessEnv(chess960=is960, scharnagl=scharnagl)
    target_plies = rng.randint(2, 10) if rng.random() < 0.28 else rng.randint(12, 38)
    for ply in range(target_plies):
        if env.outcome != "ongoing":
            break
        leg = env.legal_actions()
        if not leg:
            break
        if engine is not None and ply >= 4 and rng.random() < 0.60:
            res = _stockfish_analyze_v7(engine, env, sf_depth=2, top_k=3)
            if res is not None and res["scored"]:
                cands = res["scored"]
                act = rng.choice(cands[: min(3, len(cands))])[0]
            else:
                act = rng.choice(leg)
        elif ply >= 6 and rng.random() < 0.45:
            quiet_cands = [a for a in leg if not env.is_tactical(a)]
            act = rng.choice(quiet_cands or leg)
        else:
            act = rng.choice(leg)
        env.step(act)
    if env.outcome == "ongoing" and env.legal_actions():
        env.board.halfmove_clock = 0
        return env
    fallback = ChessEnv(chess960=is960, scharnagl=scharnagl)
    fallback.board.halfmove_clock = 0
    return fallback


def _v7_chess_worker(args: tuple[str, int, int, int, str, str | None, int, set[int]]) -> str:
    domain_name, n_p1, n_p2, seed, shard_str, sf_path, sf_depth, heldout_hashes = args
    shard_path = Path(shard_str)
    if shard_path.exists():
        return shard_str

    rng = random.Random(seed)
    is960 = domain_name == "chess960"
    domain_id = V6_DOMAIN_TO_ID[domain_name]
    p1 = _alloc_v6_p1(n_p1, domain_id)
    p2 = _alloc_v7_p2(n_p2, domain_id, TARGET_MULTI_PV)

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

    endgame_quota = max(1, int(round(0.12 * n_p2))) if n_p2 >= 10 else 0
    quiet_quota = max(0, n_p2 - endgame_quota)
    endgame_emitted = 0
    quiet_emitted = 0
    wdl_counts = [0, 0, 0]  # win, draw, loss
    wdl_targets = (0.40, 0.20, 0.40)

    p1_i = 0
    p2_i = 0
    attempts = 0
    try:
        while p1_i < n_p1 or p2_i < n_p2:
            attempts += 1
            sch = scharnagl_pool[sch_idx % 960] if is960 else 518
            sch_idx += 1

            need_endgame = (
                p2_i < n_p2
                and endgame_emitted < endgame_quota
                and (quiet_emitted >= quiet_quota or rng.random() < 0.22)
            )
            root_env = _sample_chess_root_v7(is960, sch, want_endgame_mlh=need_endgame, rng=rng, engine=engine)
            tot_w = sum(wdl_counts)
            if tot_w >= 25:
                draw_frac = float(wdl_counts[1]) / float(tot_w)
                win_frac = float(wdl_counts[0]) / float(tot_w)
                loss_frac = float(wdl_counts[2]) / float(tot_w)
                if (not need_endgame) and draw_frac > 0.24 and rng.random() < 0.70:
                    eg_asym = _sample_natural_chess_endgame_v7(is960, sch, rng)
                    if eg_asym is not None and abs(chess_material_balance_cp(eg_asym.board)) >= 100.0:
                        root_env = eg_asym
                if (win_frac > wdl_targets[0] + 0.04 and chess_material_balance_cp(root_env.board) > 50.0) or (
                    loss_frac > wdl_targets[2] + 0.04 and chess_material_balance_cp(root_env.board) < -50.0
                ):
                    mir = root_env.board.mirror()
                    if mir.is_valid():
                        root_env = ChessEnv(board=mir, chess960=is960, scharnagl=sch)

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

            max_plies = 7 if p2_i < n_p2 else V6_MAX_P1_STEPS
            settle_steps = 0
            for ply in range(max_plies):
                if cur_env.outcome != "ongoing":
                    break
                sf_eff_depth = sf_depth + (2 if need_endgame else 0)
                res = (
                    _stockfish_analyze_v7(engine, cur_env, sf_depth=sf_eff_depth, top_k=6)
                    if engine is not None
                    else _fallback_analyze_v7(cur_env, search_depth=2, top_k=6)
                )
                if res is None or not res["scored"]:
                    break

                cp_eval = float(res["cp_eval"])
                q_cp = float(res["qsearch_cp"])
                is_mate = bool(res["is_mate"])
                mate_n = int(res["mate_n"])
                wdl_z = float(res["wdl_z"])
                mat_cp = chess_material_balance_cp(cur_env.board)

                # Reject material-inverted composed mates (#6..#50) unconditionally
                if is_mate and abs(mate_n) >= 6 and ((mate_n > 0 and mat_cp < -100.0) or (mate_n < 0 and mat_cp > 100.0)):
                    break

                is_quiet = (
                    (not cur_env.board.is_check())
                    and (not is_mate)
                    and (abs(cp_eval) < 5000.0)
                    and (abs(cp_eval - q_cp) <= V7_QUIET_THRESHOLD_CP)
                )
                if (not need_endgame) and (not is_quiet) and p2_i < n_p2:
                    best_act = int(res["scored"][0][0])
                    if len(acts) == 0 and settle_steps < 2:
                        settle_steps += 1
                        cur_env.step(best_act)
                        cur_env.board.halfmove_clock = 0
                        obs_seq = [np.asarray(cur_env.encode_obs(), dtype=np.uint8)]
                        continue
                    break

                if need_endgame:
                    if is_mate and mate_n != 0:
                        mlh_dist = max(1, min(32, abs(mate_n)))
                    else:
                        mlh_dist = max(4, min(28, int(round(26.0 - min(18.0, abs(cp_eval) / 50.0)))))
                else:
                    mlh_dist = max(1, min(32, abs(mate_n))) if (is_mate and abs(mate_n) <= 5) else -1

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
                quiet_seq.append(is_quiet)
                mlh_seq.append(need_endgame)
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
                for t in range(step_cnt):
                    if p2_i >= n_p2:
                        break
                    if mlh_seq[t] and endgame_emitted >= endgame_quota:
                        continue
                    if (not mlh_seq[t]) and (not quiet_seq[t] or quiet_emitted >= quiet_quota):
                        continue

                    cands_k = [k for k in (1, 2, 4) if t + k <= step_cnt]
                    if not cands_k and rng.random() > 0.03:
                        continue

                    cp_val = cp_seq[t]
                    cat = 0 if cp_val >= 75.0 else (2 if cp_val <= -75.0 else 1)
                    tot_w = sum(wdl_counts)
                    if tot_w >= 25 and attempts < max(200, n_p2 * 12):
                        cur_frac = float(wdl_counts[cat]) / float(tot_w)
                        if cur_frac > wdl_targets[cat] + 0.06:
                            continue

                    obs_arr = obs_seq[t]
                    h_val = compute_canonical_state_hash(obs_arr)
                    if h_val in heldout_hashes:
                        continue
                    if cands_k:
                        k = rng.choice(cands_k)
                        hs_arr = obs_seq[t + k]
                        has_hs = True
                        hs_h = k
                    else:
                        hs_arr = np.zeros((OBS_LENGTH,), dtype=np.uint8)
                        has_hs = False
                        hs_h = 0

                    acts_pk, probs_pk = pack_v6_policy_targets(scored_seq[t], already_probs=False, tau=0.55)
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
                    p2["p2_cp_eval"][p2_i] = cp_seq[t]
                    p2["p2_qsearch_cp"][p2_i] = qcp_seq[t]
                    p2["p2_wdl_z"][p2_i] = wdl_z_seq[t]
                    p2["p2_piece_count"][p2_i] = pc_seq[t]
                    p2["p2_is_quiet"][p2_i] = quiet_seq[t]
                    p2["p2_is_endgame_mlh"][p2_i] = mlh_seq[t]
                    p2["p2_subgoal_kind"][p2_i] = SUBGOAL_CHESS_ENDGAME_MLH if mlh_seq[t] else SUBGOAL_CHESS_QUIET
                    wdl_counts[cat] += 1
                    if mlh_seq[t]:
                        endgame_emitted += 1
                    else:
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


def _rank_draughts_top_k_v7(
    env: Draughts100Env,
    search_depth: int = 4,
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
        sc = draughts100_tactical_eval(env)
        ev = max(-1.0, min(1.0, math.tanh(sc / 4.0)))
        return [(only, sc)], ev, -1

    n_pieces = sum(1 for p in env.board if p != 0)
    eff_depth = max(search_depth, 5 if (len(actions) <= 8 or n_pieces <= 8) else search_depth)
    best_act, best_sc = solve_draughts100_qsearch(env, depth=eff_depth, max_q_depth=6, max_nodes=2400)
    if best_act is None:
        best_act = actions[0]
        best_sc = draughts100_tactical_eval(env)

    others = [a for a in actions if a != best_act]
    others.sort(key=lambda a: (0 if env.is_tactical(a) else 1))
    scored: list[tuple[int, float]] = [(int(best_act), float(best_sc))]
    alt_depth = max(1, min(2, eff_depth - 2))
    for act in others[: min(4, max(0, top_k - 1))]:
        nxt = env.clone()
        out, chg = nxt.step(act)
        if out == "side_to_move_lost":
            sc = 1000.0 + float(eff_depth) if chg else -1000.0
        elif out == "draw":
            sc = 0.0
        else:
            _, child_sc = solve_draughts100_qsearch(nxt, depth=alt_depth, max_q_depth=3, max_nodes=500)
            sc = -float(child_sc) if chg else float(child_sc)
        scored.append((int(act), float(sc)))

    scored.sort(key=lambda kv: (1 if kv[0] == best_act and kv[1] >= best_sc - 1e-6 else 0, kv[1]), reverse=True)
    top_sc = scored[0][1]
    if top_sc >= 500.0:
        val_t = 1.0
        mate_d = max(1, int(round(1000.0 + eff_depth - top_sc)) + 1)
    elif top_sc <= -500.0:
        val_t = -1.0
        mate_d = max(1, int(round(1000.0 + eff_depth + top_sc)) + 1)
    else:
        val_t = float(max(-1.0, min(1.0, math.tanh(top_sc / 4.0))))
        mate_d = max(2, min(26, int(round(20.0 - min(15.0, abs(top_sc) * 1.4)))))
    return scored[:top_k], val_t, mate_d


def _sample_draughts_position_v7(rng: random.Random, search_depth: int = 4) -> Draughts100Env:
    r = rng.random()
    if r < 0.35:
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
    elif r < 0.65:
        for _ in range(30):
            n_own = rng.randint(2, 5)
            n_opp = rng.randint(1, 4)
            sqs = rng.sample(range(50), n_own + n_opp)
            b = [0] * 50
            for sq in sqs[:n_own]:
                b[sq] = 2 if rng.random() < 0.72 else 1
            for sq in sqs[n_own:]:
                b[sq] = 4 if rng.random() < 0.50 else 3
            env = Draughts100Env(board=b)
            if env.outcome == "ongoing" and env.legal_actions():
                return env

    p_lo, p_hi = rng.choice([(4, 9), (10, 16), (16, 24)])
    env, first_act, _, _ = generate_draughts100_puzzle(p_lo, p_hi, rng, search_depth=2)
    if rng.random() < 0.45 and env.outcome == "ongoing":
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


def _v7_draughts_worker(args: tuple[int, int, int, str, set[int], int]) -> str:
    n_p1, n_p2, seed, shard_str, heldout_hashes, search_depth = args
    shard_path = Path(shard_str)
    if shard_path.exists():
        return shard_str

    rng = random.Random(seed)
    domain_id = V6_DOMAIN_TO_ID["draughts100"]
    p1 = _alloc_v6_p1(n_p1, domain_id)
    p2 = _alloc_v7_p2(n_p2, domain_id, TARGET_MULTI_PV)

    p1_i = 0
    p2_i = 0
    while p1_i < n_p1 or p2_i < n_p2:
        cur_env = _sample_draughts_position_v7(rng, search_depth=search_depth)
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

        max_plies = 12 if p2_i < n_p2 else V6_MAX_P1_STEPS
        for _ in range(max_plies):
            if cur_env.outcome != "ongoing":
                break
            was_turn_start = cur_env.active_jump_square < 0
            scored, val_t, mate_d = _rank_draughts_top_k_v7(
                cur_env, search_depth=search_depth, top_k=V6_ALT_WIDTH
            )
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

        decisive = cur_env.outcome == "side_to_move_lost"
        if decisive:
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

        if p2_i < n_p2:
            valid_ts = [t for t in range(step_cnt) if turn_start_flags[t]]
            for t in valid_ts:
                if p2_i >= n_p2:
                    break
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

                acts_pk, probs_pk = pack_v6_policy_targets(scored_seq[t], already_probs=False, tau=1.0)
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
                p2["p2_subgoal_kind"][p2_i] = SUBGOAL_DRAUGHTS_TACTICAL
                p2_i += 1

    _save_shard_atomic(shard_path, {**p1, **p2})
    return shard_str


def _dispatch_task(task: tuple[str, Any]) -> str:
    kind, payload = task
    if kind == "r2":
        return _v7_rubik2_worker(payload)
    if kind == "rn":
        return _v7_rubik_n_worker(payload)
    if kind == "ch":
        return _v7_chess_worker(payload)
    if kind == "dr":
        return _v7_draughts_worker(payload)
    raise ValueError(f"Unknown task kind: {kind}")


def build_or_load_corpus_v7(
    cache_dir: str | Path,
    profile: str = "full",
    quotas: dict[str, tuple[int, int]] | None = None,
    seed: int = V7_SEED,
    workers: int | None = None,
    sf_depth: int = 10,
    draughts_depth: int = 4,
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
        q_map = V7_SMOKE_QUOTAS
        prof_tag = "smoke"
        sf_depth = min(sf_depth, 4)
        draughts_depth = min(draughts_depth, 3)
    else:
        q_map = V7_FULL_QUOTAS
        prof_tag = "full"

    if not output_filename:
        output_filename = "corpus_v7_smoke.pt" if prof_tag == "smoke" else "corpus_v7.pt"
    out_path = cdir / output_filename
    exp_p1 = sum(v[0] for v in q_map.values())
    exp_p2 = sum(v[1] for v in q_map.values())

    if out_path.exists():
        loaded = torch.load(str(out_path), map_location="cpu", weights_only=True)
        p1_n = loaded["p1_transitions"]["obs_seq"].shape[0]
        p2_n = loaded["p2_policy_value"]["obs"].shape[0]
        if p1_n >= exp_p1 and p2_n >= exp_p2 and int(loaded.get("meta", {}).get("schema_version", 0)) == V7_SCHEMA_VERSION:
            print(f"[corpus_v7] Loaded cached {out_path.name}: P1={p1_n:,}, P2={p2_n:,}", flush=True)
            return loaded, out_path

    t0 = time.perf_counter()
    build_or_load_2x2_bfs_table(cdir)
    h_path = Path(heldout_cache_path) if heldout_cache_path is not None else (cdir / "heldout_280.pkl")
    heldout_hashes = extract_heldout_hashes(h_path if h_path.exists() else None)

    n_workers = workers if workers is not None and workers > 0 else max(1, min(os.cpu_count() or 2, 16))
    if prof_tag == "smoke" and workers is None:
        n_workers = min(4, n_workers)

    sf_path = ensure_stockfish(auto_install=auto_install_stockfish)
    shard_dir = cdir / f"v7_shards_{prof_tag}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[corpus_v7] Building profile={prof_tag} (P1={exp_p1:,}, P2={exp_p2:,}) | "
        f"Stockfish={'found: ' + sf_path if sf_path else 'fallback'} (depth={sf_depth}) | "
        f"draughts_depth={draughts_depth} | workers={n_workers}",
        flush=True,
    )

    splits_map = {
        "rubik_2x2": 1 if prof_tag == "smoke" else max(2, min(6, n_workers)),
        "rubik_3x3": 1 if prof_tag == "smoke" else max(2, min(10, n_workers)),
        "rubik_4x4": 1 if prof_tag == "smoke" else max(2, min(8, n_workers)),
        "rubik_5x5": 1 if prof_tag == "smoke" else max(2, min(8, n_workers)),
        "chess": 1 if prof_tag == "smoke" else max(2, min(10, n_workers)),
        "chess960": 1 if prof_tag == "smoke" else max(2, min(10, n_workers)),
        "draughts100": 1 if prof_tag == "smoke" else max(2, min(6, n_workers)),
    }
    red_budget_map = {
        4: 2 if prof_tag == "smoke" else 40,
        5: 1 if prof_tag == "smoke" else 12,
    }

    # Schedule longest-running domain shards first in a single global worker pool
    ordered_domains = ("chess", "chess960", "rubik_5x5", "rubik_4x4", "rubik_3x3", "draughts100", "rubik_2x2")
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
            sp = shard_dir / f"{d_name}_s{s_i:02d}.pt"
            expected_shards.append(sp)
            if sp.exists():
                continue
            if d_name == "rubik_2x2":
                all_tasks.append(("r2", (p1_parts[s_i], p2_parts[s_i], w_seed, str(sp), str(cdir), heldout_hashes)))
            elif d_name.startswith("rubik_"):
                sz = int(d_name.split("_")[1][0])
                rb = red_budget_map.get(sz, 0)
                all_tasks.append(("rn", (sz, p1_parts[s_i], p2_parts[s_i], w_seed, str(sp), heldout_hashes, rb)))
            elif d_name in ("chess", "chess960"):
                all_tasks.append(("ch", (d_name, p1_parts[s_i], p2_parts[s_i], w_seed, str(sp), sf_path, sf_depth, heldout_hashes)))
            else:
                all_tasks.append(("dr", (p1_parts[s_i], p2_parts[s_i], w_seed, str(sp), heldout_hashes, draughts_depth)))

    if all_tasks:
        if n_workers <= 1:
            for t in all_tasks:
                _dispatch_task(t)
        else:
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=n_workers) as pool:
                for done_i, done_path in enumerate(pool.imap_unordered(_dispatch_task, all_tasks), 1):
                    if done_i % 4 == 0 or done_i == len(all_tasks):
                        print(
                            f"[corpus_v7] shards {done_i}/{len(all_tasks)} ({time.perf_counter()-t0:.1f}s) last={Path(done_path).name}",
                            flush=True,
                        )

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
        "cp_eval",
        "qsearch_cp",
        "wdl_z",
        "piece_count",
        "is_quiet",
        "is_endgame_mlh",
        "subgoal_kind",
    ]
    p1_dict = {k: torch.cat([sd[f"p1_{k}"] for sd in loaded_shards], dim=0) for k in p1_keys}
    p2_dict = {k: torch.cat([sd[f"p2_{k}"] for sd in loaded_shards], dim=0) for k in p2_keys}

    corpus_obj: dict[str, Any] = {
        "p1_transitions": p1_dict,
        "p2_policy_value": p2_dict,
        "meta": {
            "schema_version": V7_SCHEMA_VERSION,
            "domain_names": list(V6_DOMAINS),
            "profile": prof_tag,
            "n_p1": int(p1_dict["obs_seq"].shape[0]),
            "n_p2": int(p2_dict["obs"].shape[0]),
            "heldout_hash_count": len(heldout_hashes),
            "sf_depth": sf_depth,
            "draughts_depth": draughts_depth,
            "quiet_threshold_cp": V7_QUIET_THRESHOLD_CP,
            "nnue_lambda": V7_NNUE_LAMBDA,
            "nnue_cp_scale": V7_NNUE_CP_SCALE,
        },
    }
    tmp_out = out_path.with_name(f"{out_path.stem}.{os.getpid()}.pt.tmp")
    torch.save(corpus_obj, str(tmp_out))
    os.replace(tmp_out, out_path)
    dt = time.perf_counter() - t0
    print(
        f"[corpus_v7] Built {out_path.name} ({prof_tag}) in {dt:.1f}s -> "
        f"P1={p1_dict['obs_seq'].shape[0]:,}, P2={p2_dict['obs'].shape[0]:,}",
        flush=True,
    )
    return corpus_obj, out_path


def load_corpus_v7_for_trainer(path: str | Path) -> dict[str, torch.Tensor]:
    p = Path(path)
    raw = torch.load(str(p), map_location="cpu", weights_only=True)
    p1 = raw["p1_transitions"]
    p2 = raw["p2_policy_value"]

    goal_tbl = _domain_goal_table()
    bkt_map = torch.tensor(V6_TO_TRAINER_BUCKET, dtype=torch.uint8)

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
    chess_no_dist = ((d2 == 4) | (d2 == 5)) & (~p2_has_dist)
    if chess_no_dist.any():
        p2_stg[chess_no_dist] = (torch.arange(n_p2, dtype=torch.long)[chess_no_dist] % 5).to(torch.uint8)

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
        "p2_dom": p2["domain_id"].long(),
        "p2_cp_eval": p2["cp_eval"].float(),
        "p2_qsearch_cp": p2["qsearch_cp"].float(),
        "p2_wdl_z": p2["wdl_z"].float(),
        "p2_piece_count": p2["piece_count"].long(),
        "p2_is_quiet": p2["is_quiet"].bool(),
        "p2_is_endgame_mlh": p2["is_endgame_mlh"].bool(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TS-24 Corpus v7 NNUE + Bellman + Deep Draughts Builder")
    parser.add_argument("--cache-dir", default="/tmp/ts_v7_cache")
    parser.add_argument("--profile", choices=["full", "smoke"], default="smoke")
    parser.add_argument("--output-filename", default="")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--sf-depth", type=int, default=10)
    parser.add_argument("--draughts-depth", type=int, default=4)
    parser.add_argument("--no-auto-stockfish", action="store_true")
    parser.add_argument("--heldout-path", default="")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)

    corp, out_path = build_or_load_corpus_v7(
        cache_dir=args.cache_dir,
        profile=args.profile,
        workers=args.workers if args.workers > 0 else None,
        sf_depth=args.sf_depth,
        draughts_depth=args.draughts_depth,
        auto_install_stockfish=(not args.no_auto_stockfish),
        output_filename=args.output_filename,
        heldout_cache_path=args.heldout_path or None,
    )
    if args.verify:
        from verify_corpus_v7 import verify_corpus_v7

        rep = verify_corpus_v7(out_path, heldout_cache_path=args.heldout_path or None)
        print("[corpus_v7] Verification report:", rep, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

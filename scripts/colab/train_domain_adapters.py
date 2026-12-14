from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from corpus_v3 import (
    BUCKETS,
    EXTENDED_BUCKETS,
    MAX_LEGAL_PACK,
    build_fixed_eval_suite,
    build_or_load_heldout_280,
    build_or_load_rubik_6x6_7x7_heldout,
)
from corpus_v6_state_model import (
    V6_ALT_WIDTH,
    _is_markov_exact_step,
    compute_canonical_state_hash,
    pack_v6_policy_targets,
)
from corpus_v7 import (
    _fallback_analyze_v7,
    _sample_natural_chess_endgame_v7,
    compute_nnue_value_target,
)
from corpus_v8 import (
    _analyze_chess_v8,
    _sample_chess_quiet_root,
    _sample_chess_tactical_candidate,
    extract_v8_forbidden_hashes,
    load_corpus_v8_for_trainer,
    resolve_stockfish_path,
)
from corpus_v9 import (
    extract_v9_forbidden_hashes,
    load_corpus_v9_for_trainer,
)
from domain_adapters import (
    ALL_ADAPTER_TO_BUCKETS,
    BUCKET_TO_ADAPTER,
    DEFAULT_V9_TO_V10_WARM_START_MAP,
    DOMAIN_ADAPTER_NAMES,
    FINE_DOMAIN_ADAPTER_NAMES,
    DomainAdaptedSolverModel,
    adapter_names_for_layout,
    normalize_adapter_layout,
)
from envs_unified import (
    ACTION_COUNT,
    GOAL_LENGTH,
    OBS_LENGTH,
    ChessEnv,
    RubikEnv,
    _build_rubik_tables,
    chess_material_balance_cp,
    chess_piece_count,
    generate_chess_puzzle,
    generate_draughts100_puzzle,
    solve_draughts100_qsearch,
)
from eval_metrics_10 import (
    evaluate_arbitrary_scramble_benchmark,
    evaluate_draughts100_hard_shadow,
    evaluate_v3_checkpoint,
)
from rubik2x2_bfs_oracle import build_or_load_2x2_bfs_table, query_canonical_coord_with_rotation, sample_2x2_stratified_coords
from rubik_complete_solver import _normalize_unified_moves, commuting_first_moves, solve_rubik_3x3_complete
from solver_model import l2_normalize, load_checkpoint, nnue_interpolated_target_and_loss, rms_norm0
from train_solver_v3 import (
    _build_legal_mask_and_policy_targets,
    _compute_rubik_bellman_targets,
    _make_adamw,
    _masked_mean,
    build_lr_lambda,
)

DEFAULT_DOMAIN_LRS: dict[str, float] = {
    "rubik_2x2": 1.2e-4,
    "rubik_3x3_5x5": 2.0e-4,
    "rubik_6x6_7x7": 4.0e-4,
    "draughts100": 1.0e-4,
    "chess_and_960": 1.2e-4,
    "rubik_3x3": 1.5e-4,
    "rubik_4x4": 1.2e-4,
    "rubik_5x5": 1.2e-4,
    "rubik_6x6": 1.5e-4,
    "rubik_7x7": 1.5e-4,
    "chess": 8.0e-5,
    "chess960": 8.0e-5,
}

DEFAULT_V11_GENTLE_LRS: dict[str, float] = {
    "rubik_2x2": 3.0e-5,
    "rubik_3x3": 3.0e-5,
    "rubik_4x4": 3.0e-5,
    "rubik_5x5": 3.0e-5,
    "rubik_6x6": 2.5e-5,
    "rubik_7x7": 2.5e-5,
    "chess": 2.5e-5,
    "chess960": 2.5e-5,
}

_RUBIK_VAL_DENOMS: dict[str, float] = {
    "rubik_2x2": 16.0,
    "rubik_3x3": 21.0,
    "rubik_4x4": 21.0,
    "rubik_5x5": 22.0,
    "rubik_6x6": 22.0,
    "rubik_7x7": 24.0,
}


def _align_rubik_value_targets(data: dict[str, torch.Tensor], domain_name: str) -> None:
    denom = _RUBIK_VAL_DENOMS.get(domain_name)
    if denom is None or "dist" not in data:
        return
    val_t = torch.clamp(1.0 - 2.0 * torch.clamp(data["dist"], min=0.0, max=denom) / denom, min=-0.88, max=1.0)
    data["val"] = val_t
    data["nnue_win_prob"] = torch.clamp(0.5 * (val_t + 1.0), min=1e-4, max=1.0 - 1e-4)


def _pack_rubik67_legal(legal: list[int], alts: list[int]) -> np.ndarray:
    arr = np.full((MAX_LEGAL_PACK,), -1, dtype=np.int16)
    seen: set[int] = set()
    ordered: list[int] = []
    for a in alts + legal:
        ia = int(a)
        if ia >= 0 and ia not in seen:
            seen.add(ia)
            ordered.append(ia)
        if len(ordered) >= MAX_LEGAL_PACK:
            break
    if ordered:
        arr[: len(ordered)] = np.asarray(ordered, dtype=np.int16)
    return arr


@lru_cache(maxsize=4)
def _get_rubik67_gpu_tables(device_str: str) -> dict[int, dict[str, torch.Tensor]]:
    dev = torch.device(device_str)
    tables: dict[int, dict[str, torch.Tensor]] = {}
    for sz in (6, 7):
        moves, solved_stickers, valid_actions = _build_rubik_tables(sz)
        perms = torch.tensor([moves[a] for a in valid_actions], dtype=torch.long, device=dev)
        solved_t = torch.tensor(solved_stickers, dtype=torch.long, device=dev)
        tables[sz] = {
            "perms": perms,
            "solved": solved_t,
            "n_stickers": torch.tensor(len(solved_stickers), dtype=torch.long, device=dev),
        }
    return tables


@torch.no_grad()
def _compute_rubik67_bellman_targets(
    model: DomainAdaptedSolverModel,
    bank_s: Any,
    bank_o: Any,
    obs_t: torch.Tensor,
    goal_t: torch.Tensor,
    dom_ids: torch.Tensor,
    t_dwin: torch.Tensor,
    use_amp: bool,
    amp_dtype: torch.dtype,
    max_rows: int = 16,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, int]:
    device = obs_t.device
    eff_dwin = t_dwin.clone()
    rows = torch.nonzero((dom_ids == 7) | (dom_ids == 8), as_tuple=False).squeeze(-1)
    if rows.numel() == 0:
        return eff_dwin, 0
    if rows.numel() > max_rows:
        perm = torch.randperm(rows.numel(), device=device)[:max_rows]
        rows = rows[perm]

    tables = _get_rubik67_gpu_tables(str(device))
    model.eval()
    meta_cpu = torch.stack([rows, dom_ids[rows]], dim=-1).detach().cpu().tolist()
    by_sz: dict[int, list[int]] = {}
    for r_i, d_i in meta_cpu:
        sz = 6 if int(d_i) == 7 else 7
        by_sz.setdefault(sz, []).append(int(r_i))
    if not by_sz:
        return eff_dwin, 0

    sel_goals = goal_t[rows]
    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
        h_goal_b = model.phase1.goal_encoder.encode_goal_tokens(sel_goals)
        z0_goal_b = rms_norm0(torch.mean(h_goal_b, dim=1))
        zs_sel = model.project_goal_to_condition_space(z0_goal_b)

    row_to_pos = {int(r): idx for idx, r in enumerate(rows.detach().cpu().tolist())}
    obs_len = int(obs_t.shape[1])
    child_obs_chunks: list[torch.Tensor] = []
    child_zs_chunks: list[torch.Tensor] = []
    group_meta: list[tuple[torch.Tensor, int, torch.Tensor, int]] = []
    tot_rows = 0

    for sz, row_list in by_sz.items():
        tbl = tables[sz]
        perms = tbl["perms"]
        solved_t = tbl["solved"]
        n_stk = int(solved_t.shape[0])
        n_pairs = n_stk // 2
        k_acts = int(perms.shape[0])
        m = len(row_list)
        tot_rows += m

        idx_t = torch.tensor(row_list, dtype=torch.long, device=device)
        pos_t = torch.tensor([row_to_pos[r] for r in row_list], dtype=torch.long, device=device)

        packed = obs_t[idx_t, 2 : 2 + n_pairs].long() - 8
        s0 = (packed // 6) + 1
        s1 = (packed % 6) + 1
        st_unpacked = torch.stack([s0, s1], dim=-1).reshape(m, n_stk)
        next_stk = st_unpacked.unsqueeze(1).expand(m, k_acts, n_stk).gather(
            2, perms.unsqueeze(0).expand(m, k_acts, n_stk)
        )
        child_solved = (next_stk == solved_t.view(1, 1, n_stk)).all(dim=-1)

        next_pairs = next_stk.reshape(m, k_acts, n_pairs, 2)
        next_toks = 8 + (next_pairs[:, :, :, 0] - 1) * 6 + (next_pairs[:, :, :, 1] - 1)

        child_obs = torch.zeros((m * k_acts, obs_len), dtype=torch.long, device=device)
        child_obs[:, 0] = obs_t[idx_t, 0].repeat_interleave(k_acts)
        child_obs[:, 1] = obs_t[idx_t, 1].repeat_interleave(k_acts)
        child_obs[:, 2 : 2 + n_pairs] = next_toks.reshape(m * k_acts, n_pairs)

        child_obs_chunks.append(child_obs)
        child_zs_chunks.append(zs_sel[pos_t].repeat_interleave(k_acts, dim=0))
        group_meta.append((idx_t, k_acts, child_solved, m))

    all_c_obs = torch.cat(child_obs_chunks, dim=0)
    all_c_zs = torch.cat(child_zs_chunks, dim=0)
    total_c = int(all_c_obs.shape[0])
    all_d = torch.empty((total_c,), dtype=torch.float32, device=device)
    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
        for off in range(0, total_c, max(64, int(chunk_size))):
            c_o = all_c_obs[off : off + chunk_size]
            c_z = all_c_zs[off : off + chunk_size]
            z_ch = model.phase1.ema_cond_encoder(c_o)
            z_t_c, z_t_s, delta_c = model.phase1.cross_synth(z_ch, c_z.unsqueeze(1))
            _, d_c, _ = model.verifier(z_t_c, z_t_s, delta_c)
            all_d[off : off + chunk_size] = d_c.float()

    cursor = 0
    for idx_t, k_acts, child_solved, m in group_meta:
        span = m * k_acts
        d_mat = torch.where(child_solved, torch.zeros_like(all_d[cursor : cursor + span].reshape(m, k_acts)), all_d[cursor : cursor + span].reshape(m, k_acts))
        cursor += span
        best_next = torch.clamp(1.0 + d_mat.min(dim=-1).values, min=1.0, max=32.0)
        cur_val = eff_dwin[idx_t]
        eff_dwin[idx_t] = 0.55 * cur_val + 0.45 * torch.minimum(best_next, cur_val + 1.0)
    return eff_dwin, tot_rows


def _build_rubik67_dataset(
    n_samples: int,
    forbidden_hashes: set[int],
    seed: int = 20261206,
    max_depth: int = 12,
    device: torch.device = torch.device("cpu"),
    sizes: tuple[int, ...] = (6, 7),
    min_depth: int = 1,
) -> dict[str, torch.Tensor]:
    rng = random.Random(seed)
    n = max(16, int(n_samples))
    valid_sizes = tuple(int(s) for s in sizes) if sizes else (6, 7)
    d_lo = max(1, int(min_depth))
    d_hi = max(d_lo, int(max_depth))
    obs = np.zeros((n, OBS_LENGTH), dtype=np.uint8)
    hs = np.zeros((n, OBS_LENGTH), dtype=np.uint8)
    goal = np.zeros((n, GOAL_LENGTH), dtype=np.uint8)
    legal = np.full((n, MAX_LEGAL_PACK), -1, dtype=np.int16)
    alts = np.full((n, V6_ALT_WIDTH), -1, dtype=np.int16)
    alt_p = np.zeros((n, V6_ALT_WIDTH), dtype=np.float32)
    val = np.zeros((n,), dtype=np.float32)
    dist = np.zeros((n,), dtype=np.float32)
    has_hs = np.ones((n,), dtype=bool)
    dom = np.zeros((n,), dtype=np.int64)

    i = 0
    while i < n:
        sz = valid_sizes[i % len(valid_sizes)]
        d = rng.randint(d_lo, d_hi)
        env, inv_sol = RubikEnv.scramble(sz, d, rng)
        sol = _normalize_unified_moves(inv_sol, sz) or inv_sol
        o_arr = np.asarray(env.encode_obs(), dtype=np.uint8)
        if forbidden_hashes and compute_canonical_state_hash(o_arr) in forbidden_hashes:
            continue
        comm = commuting_first_moves(sol, size=sz) or [sol[0]]
        if comm[0] != sol[0]:
            comm = [sol[0]] + [a for a in comm if a != sol[0]]
        scored = [(a, 1.0) for a in comm[:V6_ALT_WIDTH]]
        a_pk, p_pk = pack_v6_policy_targets(scored, already_probs=True)
        fut = env.clone()
        for step_a in sol[: min(8, max(1, len(sol) // 2))]:
            fut.step(step_a)
        rem = min(32.0, float(len(sol)))

        obs[i] = o_arr
        hs[i] = np.asarray(fut.encode_obs(), dtype=np.uint8)
        goal[i] = np.asarray(env.encode_goal(solver_to_move=True), dtype=np.uint8)
        legal[i] = _pack_rubik67_legal(env.legal_actions(), comm)
        alts[i] = a_pk
        p_fp32 = p_pk.astype(np.float32)
        p_sum = float(p_fp32.sum())
        if p_sum > 0.0:
            p_fp32 /= p_sum
        alt_p[i] = p_fp32
        val[i] = float(max(-1.0, 1.0 - 2.0 * rem / 24.0))
        dist[i] = rem
        has_hs[i] = not fut.is_solved
        dom[i] = 7 if sz == 6 else 8
        i += 1

    return {
        "obs": torch.from_numpy(obs).long().to(device),
        "hs": torch.from_numpy(hs).long().to(device),
        "goal": torch.from_numpy(goal).long().to(device),
        "legal": torch.from_numpy(legal).long().to(device),
        "alts": torch.from_numpy(alts).long().to(device),
        "alt_p": torch.from_numpy(alt_p).float().to(device),
        "val": torch.from_numpy(val).float().to(device),
        "dist": torch.from_numpy(dist).float().to(device),
        "is_2p": torch.zeros((n,), dtype=torch.float32, device=device),
        "is_tac": torch.zeros((n,), dtype=torch.float32, device=device),
        "has_hs": torch.from_numpy(has_hs).bool().to(device),
        "has_dist": torch.ones((n,), dtype=torch.float32, device=device),
        "dom": torch.from_numpy(dom).long().to(device),
    }


def _extract_domain_corpus_tensors(
    corpus: dict[str, torch.Tensor],
    domain_name: str,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    dom_raw = corpus["p2_dom"].long()
    if domain_name == "rubik_2x2":
        mask = dom_raw == 0
    elif domain_name == "rubik_3x3":
        mask = dom_raw == 1
    elif domain_name == "rubik_4x4":
        mask = dom_raw == 2
    elif domain_name == "rubik_5x5":
        mask = dom_raw == 3
    elif domain_name == "rubik_3x3_5x5":
        mask = (dom_raw >= 1) & (dom_raw <= 3)
    elif domain_name == "chess":
        mask = dom_raw == 4
    elif domain_name == "chess960":
        mask = dom_raw == 5
    elif domain_name == "chess_and_960":
        mask = (dom_raw == 4) | (dom_raw == 5)
    elif domain_name == "draughts100":
        mask = dom_raw == 6
    elif domain_name == "rubik_6x6":
        mask = dom_raw == 7
    elif domain_name == "rubik_7x7":
        mask = dom_raw == 8
    elif domain_name == "rubik_6x6_7x7":
        mask = (dom_raw == 7) | (dom_raw == 8)
    else:
        raise ValueError(f"Unsupported corpus extraction domain: {domain_name}")

    idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
    if idx.numel() == 0:
        raise ValueError(f"No rows found in corpus for domain '{domain_name}'")

    key_map = (
        ("p2_obs", "obs", torch.long),
        ("p2_hs", "hs", torch.long),
        ("p2_goal", "goal", torch.long),
        ("p2_legal", "legal", torch.long),
        ("p2_alts", "alts", torch.long),
        ("p2_alt_p", "alt_p", torch.float32),
        ("p2_val", "val", torch.float32),
        ("p2_dist", "dist", torch.float32),
        ("p2_2p", "is_2p", torch.float32),
        ("p2_tac", "is_tac", torch.float32),
        ("p2_has_hs", "has_hs", torch.bool),
        ("p2_has_dist", "has_dist", torch.float32),
        ("p2_dom", "dom", torch.long),
        ("p2_cp_eval", "cp_eval", torch.float32),
        ("p2_wdl_z", "wdl_z", torch.float32),
        ("p2_nnue_win_prob", "nnue_win_prob", torch.float32),
        ("p2_is_quiet", "is_quiet", torch.bool),
        ("p2_is_endgame_mlh", "is_endgame_mlh", torch.bool),
        ("p2_is_opponent_child", "is_opponent_child", torch.bool),
    )
    out: dict[str, torch.Tensor] = {}
    for src, dst, dt in key_map:
        if src in corpus:
            out[dst] = corpus[src][idx].to(device=device, dtype=dt)
    if "p2_nnue_win_prob" in corpus and "dist" in out:
        _align_rubik_value_targets(out, domain_name)
    if "nnue_win_prob" not in out and "val" in out:
        out["nnue_win_prob"] = torch.clamp(0.5 * (out["val"] + 1.0), min=1e-4, max=1.0 - 1e-4)
    return out


def _items_to_batch_tensors(items: list[dict[str, Any]], max_alts: int, device: torch.device) -> dict[str, torch.Tensor]:
    n = len(items)
    obs = np.zeros((n, OBS_LENGTH), dtype=np.int64)
    hs = np.zeros((n, OBS_LENGTH), dtype=np.int64)
    goal = np.zeros((n, GOAL_LENGTH), dtype=np.int64)
    legal = np.full((n, MAX_LEGAL_PACK), -1, dtype=np.int64)
    alts = np.full((n, max_alts), -1, dtype=np.int64)
    alt_p = np.zeros((n, max_alts), dtype=np.float32)
    val = np.zeros((n,), dtype=np.float32)
    dist = np.zeros((n,), dtype=np.float32)
    is_2p = np.zeros((n,), dtype=np.float32)
    is_tac = np.zeros((n,), dtype=np.float32)
    has_hs = np.zeros((n,), dtype=bool)
    has_dist = np.ones((n,), dtype=np.float32)
    dom = np.zeros((n,), dtype=np.int64)
    cp_eval = np.zeros((n,), dtype=np.float32)
    wdl_z = np.zeros((n,), dtype=np.float32)
    is_quiet = np.zeros((n,), dtype=bool)
    is_mlh = np.zeros((n,), dtype=bool)
    is_opp = np.zeros((n,), dtype=bool)

    for i, it in enumerate(items):
        obs[i] = it["obs"][:OBS_LENGTH]
        hs[i] = it["hs"][:OBS_LENGTH]
        goal[i] = it["goal"][:GOAL_LENGTH]
        leg = it["legal"][:MAX_LEGAL_PACK]
        if leg:
            legal[i, : len(leg)] = leg
        pa = it.get("prob_alts") or [(a, 1.0 / max(1, len(it["alts"]))) for a in it["alts"][:max_alts]]
        for j, (act_id, prob_v) in enumerate(pa[:max_alts]):
            alts[i, j] = int(act_id)
            alt_p[i, j] = float(prob_v)
        p_row_sum = float(alt_p[i].sum())
        if p_row_sum > 0.0:
            alt_p[i] /= p_row_sum
        val_i = float(it["val"])
        val[i] = val_i
        dist[i] = float(it["dist"])
        is_2p[i] = 1.0 if it["is_2p"] else 0.0
        is_tac[i] = 1.0 if it["is_tac"] else 0.0
        has_hs[i] = bool(it.get("has_hs", True))
        has_dist[i] = 1.0 if it.get("has_dist", True) else 0.0
        dom[i] = int(it["domain_id"])
        cp_eval[i] = float(it.get("cp_eval", 0.0))
        wdl_z[i] = float(it.get("wdl_z", max(0.0, min(1.0, (val_i + 1.0) * 0.5))))
        is_quiet[i] = bool(it.get("is_quiet", False))
        is_mlh[i] = bool(it.get("is_endgame_mlh", False))
        is_opp[i] = bool(it.get("is_opponent_child", False))

    return {
        "obs": torch.from_numpy(obs).to(device),
        "hs": torch.from_numpy(hs).to(device),
        "goal": torch.from_numpy(goal).to(device),
        "legal": torch.from_numpy(legal).to(device),
        "alts": torch.from_numpy(alts).to(device),
        "alt_p": torch.from_numpy(alt_p).to(device),
        "val": torch.from_numpy(val).to(device),
        "dist": torch.from_numpy(dist).to(device),
        "is_2p": torch.from_numpy(is_2p).to(device),
        "is_tac": torch.from_numpy(is_tac).to(device),
        "has_hs": torch.from_numpy(has_hs).to(device),
        "has_dist": torch.from_numpy(has_dist).to(device),
        "dom": torch.from_numpy(dom).to(device),
        "cp_eval": torch.from_numpy(cp_eval).to(device),
        "wdl_z": torch.from_numpy(wdl_z).to(device),
        "is_quiet": torch.from_numpy(is_quiet).to(device),
        "is_endgame_mlh": torch.from_numpy(is_mlh).to(device),
        "is_opponent_child": torch.from_numpy(is_opp).to(device),
    }


def _is_forbidden_obs(obs_list: list[int], forbidden_hashes: set[int]) -> bool:
    if not forbidden_hashes:
        return False
    return compute_canonical_state_hash(np.asarray(obs_list, dtype=np.uint8)) in forbidden_hashes


def _generate_rubik_medium_online_items(
    sizes: tuple[int, ...],
    depth_ranges: dict[int, tuple[int, int]],
    count: int,
    rng: random.Random,
    forbidden_hashes: set[int],
    max_alts: int,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    attempts = 0
    idx = 0
    while len(items) < count and attempts < count * 5:
        attempts += 1
        sz = sizes[idx % len(sizes)]
        idx += 1
        d_lo, d_hi = depth_ranges[sz]
        env, inv_sol = RubikEnv.scramble(sz, rng.randint(d_lo, d_hi), rng)
        obs_v = env.encode_obs()
        if _is_forbidden_obs(obs_v, forbidden_hashes):
            continue
        sol = _normalize_unified_moves(inv_sol, sz) or inv_sol
        if sz == 3 and len(sol) >= 8:
            k_sol = solve_rubik_3x3_complete(env.stickers, target_length=21)
            if k_sol and len(k_sol) < len(sol):
                sol = k_sol
        if not sol:
            continue
        alts = commuting_first_moves(sol, size=sz) or [sol[0]]
        if alts[0] != sol[0]:
            alts = [sol[0]] + [a for a in alts if a != sol[0]]
        p_uni = 1.0 / float(min(max_alts, len(alts)))
        fut = env.clone()
        for a in sol[: min(8, max(1, len(sol) // 2))]:
            fut.step(a)
        rem = min(32.0, float(len(sol)))
        items.append(
            {
                "obs": obs_v,
                "hs": fut.encode_obs() if not fut.is_solved else ([0] * OBS_LENGTH),
                "goal": env.encode_goal(),
                "legal": env.legal_actions(),
                "alts": alts[:max_alts],
                "prob_alts": [(a, p_uni) for a in alts[:max_alts]],
                "has_hs": not fut.is_solved,
                "val": max(-1.0, 1.0 - 2.0 * rem / 24.0),
                "dist": rem,
                "is_2p": False,
                "is_tac": False,
                "domain_id": (7 if sz == 6 else (8 if sz == 7 else sz - 2)),
                "has_dist": True,
            }
        )
    return items


def _build_rubik_hard_tail_replay(
    domain_name: str,
    n_samples: int,
    forbidden_hashes: set[int],
    seed: int,
    device: torch.device,
    cache_dir: Path | None = None,
) -> dict[str, torch.Tensor] | None:
    if n_samples <= 0:
        return None
    rng = random.Random(seed)
    if domain_name == "rubik_2x2":
        c_dir = cache_dir if cache_dir is not None else Path("/content/ts17_cache")
        dist_tbl = build_or_load_2x2_bfs_table(c_dir)
        items_2: list[dict[str, Any]] = []
        attempts = 0
        while len(items_2) < n_samples and attempts < 8:
            attempts += 1
            coords = sample_2x2_stratified_coords(
                max(64, n_samples // 2),
                rng,
                cache_dir=c_dir,
                frontier_focus=(attempts % 4 != 0),
            )
            for coord, g in coords:
                if len(items_2) >= n_samples:
                    break
                info = query_canonical_coord_with_rotation(coord, g, dist_tbl)
                env = RubikEnv(size=2, stickers=info["stickers"])
                obs_v = env.encode_obs()
                if _is_forbidden_obs(obs_v, forbidden_hashes):
                    continue
                path = info["path"]
                opt = info["optimal_actions"]
                if not path or not opt:
                    continue
                fut = env.clone()
                for a in path[: min(len(path), rng.choice((1, 2, 4)))]:
                    fut.step(a)
                items_2.append(
                    {
                        "obs": obs_v,
                        "hs": fut.encode_obs() if not fut.is_solved else ([0] * OBS_LENGTH),
                        "goal": env.encode_goal(),
                        "legal": env.legal_actions(),
                        "alts": list(opt[:V6_ALT_WIDTH]),
                        "prob_alts": list(info["action_probs"])[:V6_ALT_WIDTH],
                        "has_hs": not fut.is_solved,
                        "val": float(info["value_target"]),
                        "dist": float(info["d_star"]),
                        "is_2p": False,
                        "is_tac": False,
                        "domain_id": 0,
                        "has_dist": True,
                    }
                )
        if not items_2:
            return None
        out2 = _items_to_batch_tensors(items_2, max_alts=V6_ALT_WIDTH, device=device)
        _align_rubik_value_targets(out2, domain_name)
        return out2
    sz_map = {"rubik_3x3": 3, "rubik_4x4": 4, "rubik_5x5": 5, "rubik_6x6": 6, "rubik_7x7": 7}
    sz = sz_map.get(domain_name)
    if sz is None:
        return None
    n_hard = max(8, int(round(0.80 * n_samples)))
    n_easy = max(4, n_samples - n_hard)
    items_h = _generate_rubik_medium_online_items((sz,), {sz: (5, 10)}, n_hard, rng, forbidden_hashes, V6_ALT_WIDTH)
    items_e = _generate_rubik_medium_online_items((sz,), {sz: (1, 5)}, n_easy, rng, forbidden_hashes, V6_ALT_WIDTH)
    merged = items_h + items_e
    if not merged:
        return None
    out = _items_to_batch_tensors(merged, max_alts=V6_ALT_WIDTH, device=device)
    _align_rubik_value_targets(out, domain_name)
    return out


def _build_chess_endgame_replay(
    domain_name: str,
    n_samples: int,
    forbidden_hashes: set[int],
    seed: int,
    device: torch.device,
    sf_depth: int = 8,
) -> dict[str, torch.Tensor] | None:
    if n_samples <= 0 or domain_name not in ("chess", "chess960", "chess_and_960"):
        return None
    variants = (False,) if domain_name == "chess" else ((True,) if domain_name == "chess960" else (False, True))
    sf_path = resolve_stockfish_path(explicit_path=None, auto_install=False)
    engines: dict[bool, Any] = {}

    def _get_engine(is960: bool) -> Any | None:
        if is960 in engines:
            return engines[is960]
        if not sf_path:
            engines[is960] = None
            return None
        eng: Any = None
        try:
            import chess.engine

            eng = chess.engine.SimpleEngine.popen_uci(sf_path)
            eng.configure({"Threads": 1, "Hash": 32})
            engines[is960] = eng
            return eng
        except Exception:
            _close_stockfish_engine(eng)
            engines[is960] = None
            return None

    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    attempts = 0
    max_attempts = max(64, n_samples * 10)
    try:
        while len(items) < n_samples and attempts < max_attempts:
            attempts += 1
            is960 = variants[attempts % len(variants)]
            sch = rng.randint(0, 959) if is960 else 518
            dom_id = 5 if is960 else 4
            if attempts % 2 == 0:
                cand, _, _, _ = generate_chess_puzzle(is960, 3, rng, search_depth=3)
            else:
                cand = _sample_natural_chess_endgame_v7(is960, sch, rng)
            if cand is None:
                continue
            cand.board.halfmove_clock = 0
            if cand.outcome != "ongoing" or not cand.legal_actions():
                continue
            pc = chess_piece_count(cand.board)
            if pc < 3 or pc > 10:
                continue
            r_obs = cand.encode_obs()
            if _is_forbidden_obs(r_obs, forbidden_hashes):
                continue
            eng = _get_engine(is960)
            res = _analyze_chess_v8(eng, cand, sf_depth=sf_depth, top_k=min(6, V6_ALT_WIDTH), time_limit=0.05, fallback_depth=2)
            if res is None or not res["scored"]:
                continue
            r_cp = float(res["cp_eval"])
            r_mate = bool(res["is_mate"])
            r_mn = int(res["mate_n"])
            r_wdl = float(res["wdl_z"])
            r_best = int(res["scored"][0][0])
            fut = cand.clone(fast=False)
            fut_out, _ = fut.step(r_best)
            fut_obs = fut.encode_obs()
            if not _is_markov_exact_step(np.asarray(r_obs, dtype=np.uint8), r_best, np.asarray(fut_obs, dtype=np.uint8)):
                continue
            acts_pk, probs_pk = pack_v6_policy_targets(res["scored"], already_probs=False, tau=0.35)
            pa = [(int(a), float(p)) for a, p in zip(acts_pk.tolist(), probs_pk.tolist()) if int(a) >= 0][:V6_ALT_WIDTH]
            if not pa:
                continue
            val_v = 1.0 if (r_mate and r_mn > 0) else (-1.0 if (r_mate and r_mn < 0) else compute_nnue_value_target(r_cp, r_wdl))
            has_d = r_mate and (1 <= abs(r_mn) <= 12)
            items.append(
                {
                    "obs": r_obs,
                    "hs": fut_obs if fut_out == "ongoing" else ([0] * OBS_LENGTH),
                    "goal": cand.encode_goal(solver_to_move=True),
                    "legal": cand.legal_actions(),
                    "alts": [a for a, _ in pa],
                    "prob_alts": pa,
                    "has_hs": fut_out == "ongoing",
                    "val": float(max(-1.0, min(1.0, val_v))),
                    "dist": float(min(32, abs(r_mn))) if has_d else 8.0,
                    "is_2p": True,
                    "is_tac": r_mate,
                    "domain_id": dom_id,
                    "has_dist": has_d,
                    "cp_eval": float(r_cp),
                    "wdl_z": float(r_wdl),
                    "is_quiet": not r_mate,
                    "is_endgame_mlh": True,
                    "is_opponent_child": False,
                }
            )
    finally:
        for eng in engines.values():
            _close_stockfish_engine(eng)
    return _items_to_batch_tensors(items, max_alts=V6_ALT_WIDTH, device=device) if items else None


def _close_stockfish_engine(eng: Any) -> None:
    if eng is None:
        return
    try:
        eng.quit()
    except Exception:
        pass
    try:
        eng.close()
    except Exception:
        pass


def _generate_chess_online_items(
    domain_name: str,
    count: int,
    rng: random.Random,
    forbidden_hashes: set[int],
    max_alts: int,
    sf_depth: int = 6,
    allow_heuristic_fallback: bool = True,
) -> list[dict[str, Any]]:
    variants = (False,) if domain_name == "chess" else ((True,) if domain_name == "chess960" else (False, True))
    sf_path = resolve_stockfish_path(explicit_path=None, auto_install=False)
    engines: dict[bool, Any] = {}

    def _get_engine(is960: bool) -> Any | None:
        if is960 in engines:
            return engines[is960]
        if not sf_path:
            engines[is960] = None
            return None
        eng: Any = None
        try:
            import chess.engine

            eng = chess.engine.SimpleEngine.popen_uci(sf_path)
            eng.configure({"Threads": 1, "Hash": 32})
            engines[is960] = eng
            return eng
        except Exception:
            _close_stockfish_engine(eng)
            engines[is960] = None
            return None

    def _safe_analyze(env_a: ChessEnv, is960: bool, depth_a: int, top_k_a: int = 6) -> dict[str, Any] | None:
        eng = _get_engine(is960)
        res = _analyze_chess_v8(eng, env_a, sf_depth=depth_a, top_k=top_k_a, time_limit=0.05, fallback_depth=2)
        if res is not None:
            return res
        if eng is not None:
            _close_stockfish_engine(eng)
            engines[is960] = None
        if not allow_heuristic_fallback:
            return None
        return _fallback_analyze_v7(env_a, search_depth=2, top_k=top_k_a)

    items: list[dict[str, Any]] = []
    attempts = 0
    slot = 0
    max_attempts = max(48, count * 12)
    try:
        while len(items) < count and attempts < max_attempts:
            attempts += 1
            is960 = variants[slot % len(variants)]
            mode = slot % 4
            slot += 1
            sch = rng.randint(0, 959) if is960 else 518
            dom_id = 5 if is960 else 4

            if mode in (0, 1):
                root_env = _sample_chess_tactical_candidate(
                    is960=is960,
                    scharnagl=sch,
                    prefer_non_mate=(rng.random() < 0.72),
                    allow_mate1=False,
                    rng=rng,
                )
                root_env.board.halfmove_clock = 0
                if root_env.outcome != "ongoing" or not root_env.legal_actions():
                    continue
                res_root = _safe_analyze(root_env, is960=is960, depth_a=sf_depth, top_k_a=min(6, max_alts))
                if res_root is None or not res_root["scored"]:
                    continue
                r_cp = float(res_root["cp_eval"])
                r_mate = bool(res_root["is_mate"])
                r_mn = int(res_root["mate_n"])
                r_wdl = float(res_root["wdl_z"])
                if r_cp < 110.0 and not (r_mate and r_mn > 0):
                    continue
                r_val = 1.0 if (r_mate and r_mn > 0) else compute_nnue_value_target(r_cp, r_wdl)
                if r_val <= 0.12:
                    continue
                r_obs = root_env.encode_obs()
                if _is_forbidden_obs(r_obs, forbidden_hashes):
                    continue
                r_best = int(res_root["scored"][0][0])
                fut = root_env.clone(fast=False)
                fut_out, _ = fut.step(r_best)
                if fut_out == "draw":
                    continue
                fut_obs = fut.encode_obs()
                r_obs_np = np.asarray(r_obs, dtype=np.uint8)
                fut_obs_np = np.asarray(fut_obs, dtype=np.uint8)
                if not _is_markov_exact_step(r_obs_np, r_best, fut_obs_np):
                    continue

                acts_pk, probs_pk = pack_v6_policy_targets(res_root["scored"], already_probs=False, tau=0.25)
                pa = [(int(a), float(p)) for a, p in zip(acts_pk.tolist(), probs_pk.tolist()) if int(a) >= 0][:max_alts]
                if not pa:
                    continue
                has_r_dist = r_mate and (1 <= abs(r_mn) <= 5)
                r_dist = float(min(32, abs(r_mn))) if has_r_dist else 6.0

                opp_item: dict[str, Any] | None = None
                r_hs = fut_obs if fut_out == "ongoing" else ([0] * OBS_LENGTH)
                r_has_hs = fut_out == "ongoing"
                if fut_out == "ongoing" and fut.legal_actions() and (len(items) + 1 < count):
                    if not _is_forbidden_obs(fut_obs, forbidden_hashes):
                        res_opp = _safe_analyze(fut, is960=is960, depth_a=sf_depth, top_k_a=min(6, max_alts))
                        if res_opp is not None and res_opp["scored"]:
                            o_best = int(res_opp["scored"][0][0])
                            fut2 = fut.clone(fast=False)
                            fut2_out, _ = fut2.step(o_best)
                            fut2_obs = fut2.encode_obs()
                            if _is_markov_exact_step(fut_obs_np, o_best, np.asarray(fut2_obs, dtype=np.uint8)):
                                r_hs = fut2_obs if fut2_out == "ongoing" else fut_obs
                                r_has_hs = True
                                o_acts, o_probs = pack_v6_policy_targets(res_opp["scored"], already_probs=False, tau=0.25)
                                o_pa = [
                                    (int(a), float(p))
                                    for a, p in zip(o_acts.tolist(), o_probs.tolist())
                                    if int(a) >= 0
                                ][:max_alts]
                                if o_pa:
                                    has_o_dist = r_mate and (2 <= abs(r_mn) <= 5)
                                    opp_item = {
                                        "obs": fut_obs,
                                        "hs": fut2_obs if fut2_out == "ongoing" else ([0] * OBS_LENGTH),
                                        "goal": fut.encode_goal(solver_to_move=True),
                                        "legal": fut.legal_actions(),
                                        "alts": [a for a, _ in o_pa],
                                        "prob_alts": o_pa,
                                        "has_hs": fut2_out == "ongoing",
                                        "val": float(-r_val),
                                        "dist": float(max(1, abs(r_mn) - 1)) if has_o_dist else 6.0,
                                        "is_2p": True,
                                        "is_tac": True,
                                        "domain_id": dom_id,
                                        "has_dist": has_o_dist,
                                        "cp_eval": float(-r_cp),
                                        "wdl_z": float(1.0 - r_wdl),
                                        "is_quiet": False,
                                        "is_endgame_mlh": False,
                                        "is_opponent_child": True,
                                    }

                items.append(
                    {
                        "obs": r_obs,
                        "hs": r_hs,
                        "goal": root_env.encode_goal(solver_to_move=True),
                        "legal": root_env.legal_actions(),
                        "alts": [a for a, _ in pa],
                        "prob_alts": pa,
                        "has_hs": r_has_hs,
                        "val": float(r_val),
                        "dist": r_dist,
                        "is_2p": True,
                        "is_tac": True,
                        "domain_id": dom_id,
                        "has_dist": has_r_dist,
                        "cp_eval": float(r_cp),
                        "wdl_z": float(r_wdl),
                        "is_quiet": False,
                        "is_endgame_mlh": False,
                        "is_opponent_child": False,
                    }
                )
                if opp_item is not None and len(items) < count:
                    items.append(opp_item)
                continue

            if mode == 2:
                want_cat = rng.choices((0, 1, 2), weights=(0.40, 0.20, 0.40), k=1)[0]
                root_env = _sample_chess_quiet_root(is960, sch, want_cat=want_cat, rng=rng, engine=_get_engine(is960))
                is_q = True
                is_mlh = False
            else:
                eg_env = _sample_natural_chess_endgame_v7(is960, sch, rng)
                if eg_env is None or eg_env.outcome != "ongoing" or not eg_env.legal_actions():
                    continue
                root_env = eg_env
                is_q = False
                is_mlh = True

            root_env.board.halfmove_clock = 0
            if root_env.outcome != "ongoing" or not root_env.legal_actions():
                continue
            r_obs = root_env.encode_obs()
            if _is_forbidden_obs(r_obs, forbidden_hashes):
                continue
            res = _safe_analyze(root_env, is960=is960, depth_a=sf_depth, top_k_a=min(6, max_alts))
            if res is None or not res["scored"]:
                continue
            r_cp = float(res["cp_eval"])
            r_mate = bool(res["is_mate"])
            r_mn = int(res["mate_n"])
            r_wdl = float(res["wdl_z"])
            r_best = int(res["scored"][0][0])
            if is_q and (r_mate or abs(r_cp) >= 5000.0 or root_env.board.is_check() or root_env.is_tactical(r_best)):
                continue
            fut = root_env.clone(fast=False)
            fut_out, _ = fut.step(r_best)
            fut_obs = fut.encode_obs()
            if not _is_markov_exact_step(np.asarray(r_obs, dtype=np.uint8), r_best, np.asarray(fut_obs, dtype=np.uint8)):
                continue
            acts_pk, probs_pk = pack_v6_policy_targets(res["scored"], already_probs=False, tau=0.70)
            pa = [(int(a), float(p)) for a, p in zip(acts_pk.tolist(), probs_pk.tolist()) if int(a) >= 0][:max_alts]
            if not pa:
                continue
            val_v = (
                1.0 if (r_mate and r_mn > 0) else (-1.0 if (r_mate and r_mn < 0) else compute_nnue_value_target(r_cp, r_wdl))
            )
            has_d = r_mate and (1 <= abs(r_mn) <= 5)
            items.append(
                {
                    "obs": r_obs,
                    "hs": fut_obs if fut_out == "ongoing" else ([0] * OBS_LENGTH),
                    "goal": root_env.encode_goal(solver_to_move=True),
                    "legal": root_env.legal_actions(),
                    "alts": [a for a, _ in pa],
                    "prob_alts": pa,
                    "has_hs": fut_out == "ongoing",
                    "val": float(max(-1.0, min(1.0, val_v))),
                    "dist": float(min(32, abs(r_mn))) if has_d else 8.0,
                    "is_2p": True,
                    "is_tac": False,
                    "domain_id": dom_id,
                    "has_dist": has_d,
                    "cp_eval": float(r_cp),
                    "wdl_z": float(r_wdl),
                    "is_quiet": is_q,
                    "is_endgame_mlh": is_mlh,
                    "is_opponent_child": False,
                }
            )
    finally:
        for eng in engines.values():
            _close_stockfish_engine(eng)
    return items


def _generate_domain_online_batch(
    domain_name: str,
    count: int,
    rng: random.Random,
    cache_dir: Path,
    forbidden_hashes: set[int],
    max_alts: int,
    device: torch.device,
    rubik67_max_depth: int = 12,
    rubik67_min_depth: int = 1,
    allow_chess_heuristic_fallback: bool = True,
) -> dict[str, torch.Tensor] | None:
    items: list[dict[str, Any]] = []
    if domain_name == "rubik_2x2":
        dist_tbl = build_or_load_2x2_bfs_table(cache_dir)
        attempts = 0
        while len(items) < count and attempts < 4:
            attempts += 1
            for coord, g in sample_2x2_stratified_coords(count, rng, cache_dir=cache_dir, frontier_focus=True):
                if len(items) >= count:
                    break
                info = query_canonical_coord_with_rotation(coord, g, dist_tbl)
                env = RubikEnv(size=2, stickers=info["stickers"])
                obs_v = env.encode_obs()
                if _is_forbidden_obs(obs_v, forbidden_hashes):
                    continue
                path = info["path"]
                opt = info["optimal_actions"]
                if not path or not opt:
                    continue
                fut = env.clone()
                for a in path[: min(len(path), rng.choice((1, 2, 4)))]:
                    fut.step(a)
                rem = float(info["d_star"])
                items.append(
                    {
                        "obs": obs_v,
                        "hs": fut.encode_obs(),
                        "goal": env.encode_goal(),
                        "legal": env.legal_actions(),
                        "alts": list(opt[:max_alts]),
                        "prob_alts": list(info["action_probs"])[:max_alts],
                        "has_hs": True,
                        "val": float(info["value_target"]),
                        "dist": rem,
                        "is_2p": False,
                        "is_tac": False,
                        "domain_id": 0,
                        "has_dist": True,
                    }
                )
    elif domain_name == "rubik_3x3_5x5":
        items = _generate_rubik_medium_online_items(
            sizes=(3, 4, 5),
            depth_ranges={3: (4, 18), 4: (4, 15), 5: (4, 15)},
            count=count,
            rng=rng,
            forbidden_hashes=forbidden_hashes,
            max_alts=max_alts,
        )
    elif domain_name == "rubik_3x3":
        items = _generate_rubik_medium_online_items(
            sizes=(3,),
            depth_ranges={3: (4, 20)},
            count=count,
            rng=rng,
            forbidden_hashes=forbidden_hashes,
            max_alts=max_alts,
        )
    elif domain_name == "rubik_4x4":
        items = _generate_rubik_medium_online_items(
            sizes=(4,),
            depth_ranges={4: (4, 16)},
            count=count,
            rng=rng,
            forbidden_hashes=forbidden_hashes,
            max_alts=max_alts,
        )
    elif domain_name == "rubik_5x5":
        items = _generate_rubik_medium_online_items(
            sizes=(5,),
            depth_ranges={5: (4, 16)},
            count=count,
            rng=rng,
            forbidden_hashes=forbidden_hashes,
            max_alts=max_alts,
        )
    elif domain_name in ("chess", "chess960", "chess_and_960"):
        items = _generate_chess_online_items(
            domain_name=domain_name,
            count=count,
            rng=rng,
            forbidden_hashes=forbidden_hashes,
            max_alts=max_alts,
            sf_depth=6,
            allow_heuristic_fallback=allow_chess_heuristic_fallback,
        )
    elif domain_name == "draughts100":
        attempts = 0
        while len(items) < count and attempts < count * 4:
            attempts += 1
            env, act, val_v, dist_v = generate_draughts100_puzzle(8, 18, rng, search_depth=3)
            obs_v = env.encode_obs()
            if _is_forbidden_obs(obs_v, forbidden_hashes):
                continue
            act_qs, val_qs = solve_draughts100_qsearch(env, depth=4, max_q_depth=6)
            if act_qs is not None:
                act = act_qs
                val_v = 1.0 if val_qs > 500.0 else float(max(-1.0, min(1.0, val_qs / 6.0)))
            fut = env.clone()
            fut.step(act)
            items.append(
                {
                    "obs": obs_v,
                    "hs": fut.encode_obs() if fut.outcome == "ongoing" else ([0] * OBS_LENGTH),
                    "goal": env.encode_goal(solver_to_move=True),
                    "legal": env.legal_actions(),
                    "alts": [act],
                    "prob_alts": [(act, 1.0)],
                    "has_hs": fut.outcome == "ongoing",
                    "val": float(max(-1.0, min(1.0, val_v))),
                    "dist": float(min(32.0, dist_v)),
                    "is_2p": True,
                    "is_tac": env.is_tactical(act),
                    "domain_id": 6,
                    "has_dist": True,
                }
            )
    elif domain_name == "rubik_6x6_7x7":
        return _build_rubik67_dataset(
            count,
            forbidden_hashes=forbidden_hashes,
            seed=rng.randint(1, 2_000_000_000),
            max_depth=rubik67_max_depth,
            device=device,
            sizes=(6, 7),
            min_depth=rubik67_min_depth,
        )
    elif domain_name == "rubik_6x6":
        return _build_rubik67_dataset(
            count,
            forbidden_hashes=forbidden_hashes,
            seed=rng.randint(1, 2_000_000_000),
            max_depth=max(rubik67_min_depth, int(rubik67_max_depth)),
            device=device,
            sizes=(6,),
            min_depth=rubik67_min_depth,
        )
    elif domain_name == "rubik_7x7":
        return _build_rubik67_dataset(
            count,
            forbidden_hashes=forbidden_hashes,
            seed=rng.randint(1, 2_000_000_000),
            max_depth=max(rubik67_min_depth, int(rubik67_max_depth)),
            device=device,
            sizes=(7,),
            min_depth=rubik67_min_depth,
        )

    return _items_to_batch_tensors(items, max_alts=max_alts, device=device) if items else None


def _concat_batch_sources(
    primary: dict[str, torch.Tensor],
    extra: dict[str, torch.Tensor],
    extra_idx: torch.Tensor,
) -> dict[str, torch.Tensor]:
    n_ex = int(extra_idx.shape[0])
    out: dict[str, torch.Tensor] = {}
    for k in list(primary.keys()):
        if k in extra:
            out[k] = torch.cat([primary[k], extra[k][extra_idx]], dim=0)
        else:
            tail_shape = (n_ex, *primary[k].shape[1:])
            if k in ("wdl_z", "nnue_win_prob"):
                pad = torch.full(tail_shape, 0.5, dtype=primary[k].dtype, device=primary[k].device)
            else:
                pad = torch.zeros(tail_shape, dtype=primary[k].dtype, device=primary[k].device)
            out[k] = torch.cat([primary[k], pad], dim=0)
    return out


def _sample_domain_batch(
    data: dict[str, torch.Tensor],
    batch_size: int,
    rng_np: np.random.Generator,
    online_batch: dict[str, torch.Tensor] | None = None,
    online_frac: float = 0.0,
    replay_data: dict[str, torch.Tensor] | None = None,
    replay_frac: float = 0.0,
) -> dict[str, torch.Tensor]:
    n_tot = int(data["obs"].shape[0])
    n_on = 0
    if online_batch is not None and online_frac > 0.0 and int(online_batch["obs"].shape[0]) >= 8:
        n_on = min(int(online_batch["obs"].shape[0]), max(1, int(round(batch_size * online_frac))))
    n_rep = 0
    if replay_data is not None and replay_frac > 0.0 and int(replay_data["obs"].shape[0]) >= 8:
        n_rep = min(max(0, batch_size - n_on - 1), max(1, int(round(batch_size * replay_frac))))
    n_corp = max(1, batch_size - n_on - n_rep)
    idx = torch.from_numpy(rng_np.integers(0, n_tot, size=n_corp)).to(data["obs"].device)
    batch = {k: v[idx] for k, v in data.items()}
    if n_rep > 0 and replay_data is not None:
        r_idx = torch.from_numpy(rng_np.integers(0, int(replay_data["obs"].shape[0]), size=n_rep)).to(
            replay_data["obs"].device
        )
        batch = _concat_batch_sources(batch, replay_data, r_idx)
    if n_on > 0 and online_batch is not None:
        o_idx = torch.from_numpy(rng_np.integers(0, int(online_batch["obs"].shape[0]), size=n_on)).to(
            online_batch["obs"].device
        )
        batch = _concat_batch_sources(batch, online_batch, o_idx)
    return batch


def _domain_adapter_step(
    model: DomainAdaptedSolverModel,
    domain_name: str,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    amp_dtype: torch.dtype,
    use_amp: bool,
    bank_s: Any,
    bank_o: Any,
    batch: dict[str, torch.Tensor],
    kl_anchor: float = 0.15,
    bellman_now: bool = False,
    ema_decay: float = 0.99,
    anchor_state: dict[str, torch.Tensor] | None = None,
    sharpen_rubik_pow: float = 1.0,
) -> dict[str, float]:
    obs_t = batch["obs"]
    hs_t = batch["hs"]
    goal_t = batch["goal"]
    legal_pk = batch["legal"]
    alts_pk = batch["alts"]
    alt_p = batch["alt_p"]
    t_val = batch["val"]
    t_dwin = torch.clamp(batch["dist"], min=0.0, max=32.0)
    is_2p = batch["is_2p"]
    is_tac = batch["is_tac"]
    dom_ids = batch["dom"]
    b = obs_t.shape[0]
    device = obs_t.device

    model.set_active_domain(domain_name)
    if bellman_now:
        if domain_name in ("rubik_3x3_5x5", "rubik_3x3", "rubik_4x4", "rubik_5x5"):
            has_d = batch["has_dist"] if "has_dist" in batch else torch.ones((b,), dtype=torch.float32, device=device)
            t_dwin_eff, eff_has_dist, _ = _compute_rubik_bellman_targets(
                bellman_model=model,
                obs_t=obs_t,
                goal_t=goal_t,
                dom_ids=dom_ids,
                t_dwin=t_dwin,
                has_dist=has_d,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                max_rows=min(24, max(4, b // 16)),
                chunk_size=256,
            )
        elif domain_name in ("rubik_6x6_7x7", "rubik_6x6", "rubik_7x7"):
            t_dwin_eff, _ = _compute_rubik67_bellman_targets(
                model=model,
                bank_s=bank_s,
                bank_o=bank_o,
                obs_t=obs_t,
                goal_t=goal_t,
                dom_ids=dom_ids,
                t_dwin=t_dwin,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                max_rows=min(16, max(4, b // 16)),
                chunk_size=256,
            )
            eff_has_dist = batch.get("has_dist")
        else:
            t_dwin_eff = t_dwin
            eff_has_dist = batch.get("has_dist")
    else:
        t_dwin_eff = t_dwin
        eff_has_dist = batch.get("has_dist")

    t_dloss = torch.where(t_val > 0, torch.clamp(32.0 - t_dwin_eff, min=1.0), torch.clamp(t_dwin_eff, min=1.0))
    alt_p_use = alt_p.float()
    if float(sharpen_rubik_pow) != 1.0 and domain_name.startswith("rubik"):
        alt_p_use = alt_p_use.pow(float(sharpen_rubik_pow))
        alt_p_sum = alt_p_use.sum(dim=-1, keepdim=True)
        alt_p_use = torch.where(alt_p_sum > 1e-8, alt_p_use / torch.clamp(alt_p_sum, min=1e-8), alt_p.float())
    legal_mask, pi_targets = _build_legal_mask_and_policy_targets(legal_pk, alts_pk, alt_p_use)

    hs_nonzero = hs_t.abs().sum(dim=-1) > 0
    has_hs = (batch["has_hs"].bool() & hs_nonzero) if "has_hs" in batch else hs_nonzero
    hs_active = (torch.rand(b, device=device) < 0.15) & has_hs
    shift_mask = (torch.rand(b, device=device) < 0.35).float()
    sub_loss_mask = shift_mask * has_hs.float()
    focus_col = 0.25 + 0.65 * torch.rand(b, device=device)
    cur_col = 0.50 * torch.rand(b, device=device)
    mot = torch.stack([focus_col, cur_col, shift_mask], dim=-1)

    model.train()
    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
        z_cond = model.phase1.cond_encoder(obs_t)
        with torch.no_grad():
            z_future = model.phase1.ema_cond_encoder(hs_t)
        h_goal = model.phase1.goal_encoder.encode_goal_tokens(goal_t)
        z0_goal = rms_norm0(torch.mean(h_goal, dim=1))
        z_goal_cond = model.project_goal_to_condition_space(z0_goal)
        z_sub_in = torch.where(hs_active.unsqueeze(-1), z_future, z_goal_cond)
        out = model.forward_step(
            z_cond=z_cond,
            z_sub=z_sub_in,
            z0_goal=z0_goal,
            motivation=mot,
            bank_s=bank_s,
            bank_o=bank_o,
            subgoal_active=True,
        )
        masked_logits, _ = model.decode_policy(out["operator_vector"], legal_mask)

    is_chess_row = (dom_ids == 4) | (dom_ids == 5)
    is_opp_child = batch["is_opponent_child"].bool() if "is_opponent_child" in batch else torch.zeros((b,), dtype=torch.bool, device=device)
    quiet_chess = is_chess_row & batch["is_quiet"].bool() & (~is_opp_child) if "is_quiet" in batch else torch.zeros((b,), dtype=torch.bool, device=device)
    eg_chess = is_chess_row & batch["is_endgame_mlh"].bool() & (~is_opp_child) if "is_endgame_mlh" in batch else torch.zeros((b,), dtype=torch.bool, device=device)
    mate_chess_pi = is_chess_row & (is_tac > 0.5) & (~is_opp_child) & (t_dwin <= 6.5) & (t_val > 0.90)
    pi_shield = torch.ones((b,), device=device)
    if bool(is_chess_row.any().item()):
        non_mate_chess = is_chess_row & (~mate_chess_pi)
        soft_w = torch.where(
            is_opp_child,
            torch.full((b,), 0.15, device=device),
            torch.where(quiet_chess | eg_chess, torch.full((b,), 0.85, device=device), torch.full((b,), 0.35, device=device)),
        )
        pi_shield = torch.where(non_mate_chess, soft_w, pi_shield)
    is_rubik_row = (dom_ids <= 3) | (dom_ids >= 7)
    if domain_name != "rubik_2x2" and bool(is_rubik_row.any().item()):
        pi_shield = torch.where(is_rubik_row & (t_dwin_eff > 12.0), torch.full_like(pi_shield, 0.65), pi_shield)
    val_shield = torch.ones((b,), device=device)

    mse_val = (out["value"].float() - t_val) ** 2
    phase_loss = torch.zeros((), dtype=torch.float32, device=device)
    if domain_name in ("chess_and_960", "chess", "chess960") and "is_quiet" in batch and ("nnue_win_prob" in batch or ("cp_eval" in batch and "wdl_z" in batch)):
        is_nnue = is_chess_row & (batch["is_quiet"].bool() | batch.get("is_endgame_mlh", torch.zeros_like(quiet_chess)).bool()) & (~is_opp_child)
        pred_p = torch.clamp(0.5 * (out["value"].float() + 1.0), min=1e-5, max=1.0 - 1e-5)
        if "nnue_win_prob" in batch:
            target_p = torch.clamp(batch["nnue_win_prob"].float(), min=1e-4, max=1.0 - 1e-4)
            power_l = torch.pow(torch.abs(pred_p - target_p) + 1e-6, 2.5)
            bce_l = -(target_p * torch.log(pred_p) + (1.0 - target_p) * torch.log(1.0 - pred_p))
        else:
            target_p, power_l, bce_l = nnue_interpolated_target_and_loss(
                pred_win_prob=pred_p,
                cp_eval=batch["cp_eval"].float(),
                wdl_z=batch["wdl_z"].float(),
                lam=0.80,
                cp_scale=410.0,
                gamma=2.5,
            )
        val_per_sample = torch.where(is_nnue, 0.45 * (6.0 * power_l + 0.15 * bce_l) + 0.55 * mse_val, mse_val)
        if "phase_score_logit" in out and "phase_wdl_logits" in out:
            p_prob = torch.sigmoid(out["phase_score_logit"].float())
            if "cp_eval" in batch and "wdl_z" in batch:
                ph_tp, ph_pw, ph_bce = nnue_interpolated_target_and_loss(
                    pred_win_prob=p_prob,
                    cp_eval=batch["cp_eval"].float(),
                    wdl_z=batch["wdl_z"].float(),
                    lam=0.80,
                    cp_scale=410.0,
                    gamma=2.5,
                )
            else:
                ph_tp = torch.clamp(0.5 * (t_val + 1.0), min=1e-4, max=1.0 - 1e-4)
                ph_pw = torch.pow(torch.abs(p_prob - ph_tp) + 1e-6, 2.5)
                ph_bce = -(ph_tp * torch.log(torch.clamp(p_prob, min=1e-5, max=1.0 - 1e-5)) + (1.0 - ph_tp) * torch.log(torch.clamp(1.0 - p_prob, min=1e-5, max=1.0 - 1e-5)))
            wdl_in = torch.clamp(batch["wdl_z"].float(), min=0.0, max=1.0) if "wdl_z" in batch else ph_tp
            p_draw = torch.clamp(1.0 - 2.0 * torch.abs(wdl_in - 0.5), min=0.0, max=1.0)
            p_win = torch.clamp(wdl_in - 0.5 * p_draw, min=0.0, max=1.0)
            p_loss = torch.clamp(1.0 - p_win - p_draw, min=0.0, max=1.0)
            wdl_tgt = torch.stack([p_win, p_draw, p_loss], dim=-1)
            wdl_ce = -(wdl_tgt * F.log_softmax(out["phase_wdl_logits"].float(), dim=-1)).sum(dim=-1)
            ch_m = out.get("phase_is_chess", is_chess_row).float() * (~is_opp_child).float()
            phase_loss = 0.25 * _masked_mean(6.0 * ph_pw + 0.15 * ph_bce + 0.25 * wdl_ce, ch_m)
    else:
        val_per_sample = mse_val
    v_loss = (val_per_sample * val_shield).mean() + phase_loss

    w_err = F.huber_loss(out["d_win"].float(), t_dwin_eff, reduction="none", delta=1.0)
    w_w = torch.where(t_dwin_eff <= 12.0, torch.full_like(t_dwin_eff, 1.5), torch.full_like(t_dwin_eff, 0.7))
    l_err = F.huber_loss(out["d_loss"].float(), t_dloss, reduction="none", delta=1.0)
    base_hd = eff_has_dist if eff_has_dist is not None else torch.ones((b,), dtype=torch.float32, device=device)
    w_mask = torch.where(is_2p > 0.5, base_hd * (t_val > 0.10).float(), base_hd)
    l_mask = is_2p * base_hd * (t_val < -0.10).float()
    w_loss = _masked_mean(w_err * w_w, w_mask)
    l_loss = _masked_mean(l_err, l_mask)
    d_loss = w_loss + l_loss
    dist_w = 0.50 if domain_name.startswith("rubik") else 0.12

    safe_logits = torch.where(legal_mask, masked_logits.float(), torch.full_like(masked_logits, -1e9, dtype=torch.float32))
    log_probs = F.log_softmax(safe_logits, dim=-1)
    pi_per_sample = -(pi_targets * torch.where(legal_mask, log_probs, torch.zeros_like(log_probs))).sum(dim=-1)
    pi_loss = (pi_per_sample * pi_shield).mean()

    sub_cos = 1.0 - (l2_normalize(out["updated_subgoal"]) * l2_normalize(z_future)).sum(dim=-1)
    sub_loss = _masked_mean(sub_cos, sub_loss_mask)

    tac_prob = torch.clamp(out["router"]["clean_scores"][:, : model.router.tactical_count].sum(dim=-1).float(), min=1e-5, max=1.0 - 1e-5)
    route_aux = -(is_tac * torch.log(tac_prob) + (1.0 - is_tac) * torch.log(1.0 - tac_prob)).mean()

    anc_loss = torch.zeros((), dtype=torch.float32, device=device)
    if float(kl_anchor) > 0.0:
        if anchor_state is not None:
            backup_anc = model.swap_adapter_weights(domain_name, anchor_state)
            try:
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    az_c = model.phase1.cond_encoder(obs_t)
                    ah_g = model.phase1.goal_encoder.encode_goal_tokens(goal_t)
                    az0_g = rms_norm0(torch.mean(ah_g, dim=1))
                    az_sub = torch.where(
                        hs_active.unsqueeze(-1),
                        model.phase1.ema_cond_encoder(hs_t),
                        model.project_goal_to_condition_space(az0_g),
                    )
                    aout = model.forward_step(
                        z_cond=az_c, z_sub=az_sub, z0_goal=az0_g, motivation=mot, bank_s=bank_s, bank_o=bank_o, subgoal_active=True
                    )
                    a_logits, _ = model.decode_policy(aout["operator_vector"], legal_mask)
                    a_safe = torch.where(legal_mask, a_logits.float(), torch.full_like(a_logits, -1e9, dtype=torch.float32))
                    a_probs = torch.where(legal_mask, F.softmax(a_safe, dim=-1), torch.zeros_like(a_safe))
                    a_val = aout["value"].float()
            finally:
                model.swap_adapter_weights(domain_name, backup_anc)
        else:
            with model.active_domain(None), torch.no_grad():
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    az_c = model.phase1.cond_encoder(obs_t)
                    ah_g = model.phase1.goal_encoder.encode_goal_tokens(goal_t)
                    az0_g = rms_norm0(torch.mean(ah_g, dim=1))
                    az_sub = torch.where(
                        hs_active.unsqueeze(-1),
                        model.phase1.ema_cond_encoder(hs_t),
                        model.project_goal_to_condition_space(az0_g),
                    )
                    aout = model.forward_step(
                        z_cond=az_c, z_sub=az_sub, z0_goal=az0_g, motivation=mot, bank_s=bank_s, bank_o=bank_o, subgoal_active=True
                    )
                    a_logits, _ = model.decode_policy(aout["operator_vector"], legal_mask)
                    a_safe = torch.where(legal_mask, a_logits.float(), torch.full_like(a_logits, -1e9, dtype=torch.float32))
                    a_probs = torch.where(legal_mask, F.softmax(a_safe, dim=-1), torch.zeros_like(a_safe))
                    a_val = aout["value"].float()
        a_lp = torch.where(legal_mask & (a_probs > 0), torch.log(torch.clamp(a_probs, min=1e-7)), torch.zeros_like(a_probs))
        kl_anc = torch.clamp((a_probs * (a_lp - torch.where(legal_mask, log_probs, torch.zeros_like(log_probs)))).sum(dim=-1), min=0.0, max=5.0)
        v_anc = (out["value"].float() - a_val) ** 2
        anc_loss = float(kl_anchor) * (kl_anc + 0.5 * v_anc).mean()

    total = v_loss + dist_w * d_loss + 2.5 * pi_loss + 0.45 * sub_loss + 0.05 * route_aux + anc_loss

    params = model.trainable_parameters_for(domain_name)
    optimizer.zero_grad(set_to_none=True)
    if scaler is not None:
        scaler.scale(total).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        scaler.step(optimizer)
        scaler.update()
    else:
        total.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        optimizer.step()

    model.update_ema_adapter(domain_name, decay=ema_decay)
    return {
        "total": float(total.item()),
        "pi": float(pi_loss.item()),
        "val": float(v_loss.item()),
        "dist": float(d_loss.item()),
        "anc": float(anc_loss.item()),
    }


def _score_tuple(domain_name: str, eval_res: dict[str, Any]) -> tuple[float, float, float]:
    ov = eval_res["overall"]
    solve_r = round(float(ov["solve_rate"]), 6)
    mae = round(float(ov.get("verifier_distance_mae", 9.99)), 4)
    brier = round(float(ov.get("verifier_value_brier", 9.99)), 6)
    d100_h = float(eval_res.get("shadow_metrics", {}).get("draughts100_hard", {}).get("non_loss_rate", 0.0))
    if domain_name == "draughts100":
        return (solve_r, round(d100_h, 6), -mae)
    return (solve_r, -mae, -brier)


def _eval_domain_subset(
    model: DomainAdaptedSolverModel,
    bank_s: Any,
    bank_o: Any,
    depth_reg: Any,
    subset_eps: list[Any],
    domain_name: str,
    active_name: str | None,
    label: str,
    idx: int,
    rubik_nodes: int,
    board_sims: int,
) -> dict[str, Any]:
    with model.active_domain(active_name):
        eval_model: Any = model.base_model if active_name is None else model
        return evaluate_v3_checkpoint(
            model=eval_model,
            bank_s=bank_s,
            bank_o=bank_o,
            depth_reg=depth_reg,
            heldout_suite=subset_eps,
            checkpoint_label=label,
            checkpoint_index=idx,
            rubik_max_eval_nodes=rubik_nodes,
            board_max_sims=board_sims,
            verify_rubik_complete=False,
            use_gumbel_muzero=True,
            include_shadow_eval=(domain_name == "draughts100"),
            shadow_episodes=24,
        )


def _resolve_kl_anchor(domain_name: str, args: argparse.Namespace) -> float:
    raw_map = str(getattr(args, "kl_anchor_map", "") or "").strip()
    if raw_map:
        parsed = json.loads(raw_map)
        if domain_name in parsed:
            return float(parsed[domain_name])
    if domain_name in ("chess", "chess960", "chess_and_960"):
        ckl = float(getattr(args, "chess_kl_anchor", -1.0))
        if ckl >= 0.0:
            return ckl
    if domain_name.startswith("rubik"):
        rkl = float(getattr(args, "rubik_kl_anchor", -1.0))
        if rkl >= 0.0:
            return rkl
        if domain_name in ("rubik_6x6_7x7", "rubik_6x6", "rubik_7x7"):
            return 1.5 if bool(getattr(args, "corpus_v9", "")) else 0.0
        if bool(getattr(args, "corpus_v9", "")):
            return 1.5
    return float(args.kl_anchor)


def _prepare_v9_domain_data(
    domain_name: str,
    data: dict[str, torch.Tensor],
    corpus_replay: dict[str, torch.Tensor] | None,
    has_67_in_corpus: bool,
    forbidden67_hashes: set[int],
    args: argparse.Namespace,
    device: torch.device,
    cache_dir: Path | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor] | None, float]:
    replay_data: dict[str, torch.Tensor] | None = None
    replay_frac = 0.0
    v9_mix = max(0.0, min(1.0, float(getattr(args, "v9_mix_frac", 0.70))))
    if domain_name.startswith("rubik"):
        max_p = data["alt_p"].max(dim=-1).values
        m_good = (data["dist"] <= 11.5) & (max_p >= 0.16)
        if int(m_good.sum().item()) >= 512:
            data = {k: v[m_good] for k, v in data.items()}
        _align_rubik_value_targets(data, domain_name)
        ht_n = int(getattr(args, "hard_tail_samples", 0))
        if v9_mix < 1.0:
            if ht_n > 0 and domain_name in ("rubik_2x2", "rubik_3x3", "rubik_4x4", "rubik_5x5", "rubik_6x6", "rubik_7x7"):
                replay_data = _build_rubik_hard_tail_replay(
                    domain_name=domain_name,
                    n_samples=ht_n,
                    forbidden_hashes=forbidden67_hashes,
                    seed=int(args.seed) + 9100 + len(domain_name),
                    device=device,
                    cache_dir=cache_dir,
                )
                if replay_data is not None:
                    replay_frac = 1.0 - v9_mix
            elif domain_name in ("rubik_6x6", "rubik_7x7") and has_67_in_corpus:
                sz = 6 if domain_name == "rubik_6x6" else 7
                replay_data = _build_rubik67_dataset(
                    4096,
                    forbidden_hashes=forbidden67_hashes,
                    seed=int(args.seed) + 8900 + sz,
                    max_depth=8,
                    device=device,
                    sizes=(sz,),
                    min_depth=1,
                )
                _align_rubik_value_targets(replay_data, domain_name)
                replay_frac = 1.0 - v9_mix
            elif corpus_replay is not None:
                try:
                    raw_rep = _extract_domain_corpus_tensors(corpus_replay, domain_name, device=device)
                    easy_mask = raw_rep["dist"] <= 8.5
                    replay_data = {k: v[easy_mask] for k, v in raw_rep.items()} if int(easy_mask.sum().item()) >= 16 else raw_rep
                    _align_rubik_value_targets(replay_data, domain_name)
                    replay_frac = 1.0 - v9_mix
                except Exception:
                    replay_data = None
                    replay_frac = 0.0
    elif domain_name in ("chess", "chess960", "chess_and_960"):
        ce_n = int(getattr(args, "chess_endgame_samples", 0))
        if ce_n > 0:
            replay_data = _build_chess_endgame_replay(
                domain_name=domain_name,
                n_samples=ce_n,
                forbidden_hashes=forbidden67_hashes,
                seed=int(args.seed) + 9300 + len(domain_name),
                device=device,
            )
            if replay_data is not None:
                replay_frac = 0.25
    return data, replay_data, replay_frac


def train_domain_adapter(
    model: DomainAdaptedSolverModel,
    bank_s: Any,
    bank_o: Any,
    depth_reg: Any,
    corpus: dict[str, torch.Tensor] | None,
    domain_name: str,
    domain_eps: list[Any],
    cache_dir: Path,
    out_dir: Path,
    forbidden67_hashes: set[int],
    args: argparse.Namespace,
    lr: float,
    use_amp: bool,
    amp_dtype: torch.dtype,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
    corpus_replay: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    rng = random.Random(args.seed + sum(ord(c) for c in domain_name))
    rng_np = np.random.default_rng(args.seed + len(domain_name) * 97)
    t0 = time.perf_counter()
    buckets_d = ALL_ADAPTER_TO_BUCKETS[domain_name]

    model.set_identity_bypass(domain_name, False)
    old_res = _eval_domain_subset(
        model, bank_s, bank_o, depth_reg, domain_eps, domain_name, None, f"old-{domain_name}", 0, args.eval_rubik_nodes, args.eval_board_sims
    )
    old_ov = old_res["overall"]
    root_rank = _score_tuple(domain_name, old_res)
    best_rank = root_rank
    best_res = old_res
    warm_res: dict[str, Any] | None = None
    promoted = False
    anchor_state: dict[str, torch.Tensor] | None = None
    print(
        f"[domain:{domain_name}] BASELINE (<root> active=None) solve={old_ov['solve_rate']*100:.2f}% "
        + " ".join(
            f"{b}={old_res['by_bucket'][b]['solve_rate']*100:.1f}%"
            for b in buckets_d
            if b in old_res["by_bucket"]
        ),
        flush=True,
    )

    if model.has_non_identity_adapter(domain_name):
        warm_res = _eval_domain_subset(
            model,
            bank_s,
            bank_o,
            depth_reg,
            domain_eps,
            domain_name,
            domain_name,
            f"warm-{domain_name}",
            0,
            args.eval_rubik_nodes,
            args.eval_board_sims,
        )
        warm_ov = warm_res["overall"]
        warm_rank = _score_tuple(domain_name, warm_res)
        w_bstr = " ".join(
            f"{b}={warm_res['by_bucket'][b]['solve_rate']*100:.1f}%"
            for b in buckets_d
            if b in warm_res["by_bucket"]
        )
        if warm_rank > root_rank:
            best_rank = warm_rank
            best_res = warm_res
            promoted = True
            if bool(getattr(args, "anchor_to_warm_start", True)):
                anchor_state = {
                    k: v.detach().clone()
                    for k, v in model._adapter_named_params(domain_name, include_ema=True)
                }
            print(
                f"[domain:{domain_name}] WARM-START solve={warm_ov['solve_rate']*100:.2f}% (ROOT={old_ov['solve_rate']*100:.2f}%) | {w_bstr} [PROMOTED_WARM]",
                flush=True,
            )
        else:
            model.reset_adapter_to_identity(domain_name)
            print(
                f"[domain:{domain_name}] WARM-START solve={warm_ov['solve_rate']*100:.2f}% <= ROOT={old_ov['solve_rate']*100:.2f}% | {w_bstr} [reset_to_root]",
                flush=True,
            )

    baseline_rank = best_rank
    warm_ref = warm_res if (warm_res is not None and promoted) else old_res
    best_state = copy.deepcopy(model.export_adapter_state(domain_name))

    if int(args.steps_per_domain) <= 0:
        model.load_adapter_state(best_state)
        model.set_identity_bypass(domain_name, not promoted)
        model.save_domain_adapters(out_dir, names=[domain_name], filename=f"adapter_{domain_name}.safetensors")
        return {
            "domain": domain_name,
            "promoted": promoted,
            "beat_baseline": (best_rank > baseline_rank),
            "identity_bypass": (not promoted),
            "old_overall": old_ov["solve_rate"],
            "warm_overall": warm_ref["overall"]["solve_rate"],
            "new_overall": best_res["overall"]["solve_rate"],
            "old_by_bucket": {b: old_res["by_bucket"][b]["solve_rate"] for b in buckets_d if b in old_res["by_bucket"]},
            "warm_by_bucket": {b: warm_ref["by_bucket"][b]["solve_rate"] for b in buckets_d if b in warm_ref["by_bucket"]},
            "new_by_bucket": {b: best_res["by_bucket"][b]["solve_rate"] for b in buckets_d if b in best_res["by_bucket"]},
        }

    using_v9 = bool(getattr(args, "corpus_v9", ""))
    has_67_in_corpus = (
        corpus is not None
        and "p2_dom" in corpus
        and bool(((corpus["p2_dom"] == 7) | (corpus["p2_dom"] == 8)).any().item())
    )
    replay_data: dict[str, torch.Tensor] | None = None
    replay_frac = 0.0

    if domain_name in ("rubik_6x6_7x7", "rubik_6x6", "rubik_7x7"):
        if has_67_in_corpus and corpus is not None:
            data = _extract_domain_corpus_tensors(corpus, domain_name, device=device)
        else:
            sizes67 = (6,) if domain_name == "rubik_6x6" else ((7,) if domain_name == "rubik_7x7" else (6, 7))
            max_d67 = (
                max(16, int(args.rubik67_max_depth))
                if domain_name in ("rubik_6x6", "rubik_7x7")
                else int(args.rubik67_max_depth)
            )
            data = _build_rubik67_dataset(
                args.rubik67_samples,
                forbidden_hashes=forbidden67_hashes,
                seed=args.seed + 6701 + (6 if domain_name == "rubik_6x6" else (7 if domain_name == "rubik_7x7" else 0)),
                max_depth=max_d67,
                device=device,
                sizes=sizes67,
            )
        kl_anc = _resolve_kl_anchor(domain_name, args)
    else:
        assert corpus is not None
        data = _extract_domain_corpus_tensors(corpus, domain_name, device=device)
        kl_anc = _resolve_kl_anchor(domain_name, args)

    if using_v9:
        data, replay_data, replay_frac = _prepare_v9_domain_data(
            domain_name=domain_name,
            data=data,
            corpus_replay=corpus_replay,
            has_67_in_corpus=has_67_in_corpus,
            forbidden67_hashes=forbidden67_hashes,
            args=args,
            device=device,
            cache_dir=cache_dir,
        )

    groups = model.trainable_parameter_groups_for(domain_name, lr=lr, lora_plus_ratio=args.lora_plus_ratio)
    opt = _make_adamw(groups, device=device, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=build_lr_lambda("cosine", max(1, int(args.steps_per_domain))))
    shadow = model.extract_adapter_shadow(domain_name)

    no_chess_dagger = bool(getattr(args, "no_chess_heuristic_dagger", False)) or using_v9
    default_on_frac_map = {
        "rubik_2x2": (0.15 if using_v9 else (0.50 if model.layout == "fine" else 0.35)),
        "rubik_3x3": (0.15 if using_v9 else 0.45),
        "rubik_4x4": (0.10 if using_v9 else 0.40),
        "rubik_5x5": (0.10 if using_v9 else 0.40),
        "rubik_6x6": (float(getattr(args, "rubik67_replay_online_frac", 0.15)) if has_67_in_corpus else 0.40),
        "rubik_7x7": (float(getattr(args, "rubik67_replay_online_frac", 0.15)) if has_67_in_corpus else 0.40),
        "rubik_3x3_5x5": 0.30,
        "rubik_6x6_7x7": 0.30,
        "chess": (0.0 if no_chess_dagger else 0.30),
        "chess960": (0.0 if no_chess_dagger else 0.30),
        "chess_and_960": 0.0,
        "draughts100": 0.10,
    }
    override_on_frac = float(getattr(args, "online_frac", -1.0))
    on_frac = override_on_frac if override_on_frac >= 0.0 else default_on_frac_map.get(domain_name, 0.0)
    if no_chess_dagger and domain_name in ("chess", "chess960", "chess_and_960"):
        on_frac = 0.0
    if domain_name == "draughts100":
        on_count = min(24, max(8, args.batch_size // 16))
        on_refresh = 128
    elif domain_name in ("chess", "chess960", "chess_and_960"):
        on_count = min(160, max(16, int(round(args.batch_size * max(on_frac, 0.10)))))
        on_refresh = 128
    else:
        on_count = min(256, max(16, int(round(args.batch_size * max(on_frac, 0.10)))))
        on_refresh = 64
    r67_on_min = 3 if using_v9 else 1
    r67_on_max = 8 if using_v9 else (6 if (has_67_in_corpus and domain_name in ("rubik_6x6", "rubik_7x7")) else int(args.rubik67_max_depth))
    raw_sp = float(getattr(args, "rubik_sharpen_pow", -1.0))
    sharpen_pow = raw_sp if raw_sp > 0.0 else (4.0 if using_v9 else 1.0)
    online_batch = (
        _generate_domain_online_batch(
            domain_name,
            on_count,
            rng,
            cache_dir,
            forbidden67_hashes,
            int(data["alts"].shape[1]),
            device,
            rubik67_max_depth=r67_on_max,
            rubik67_min_depth=r67_on_min,
            allow_chess_heuristic_fallback=(not no_chess_dagger),
        )
        if on_frac > 0.0
        else None
    )

    eval_idx = 0
    for step in range(1, args.steps_per_domain + 1):
        if on_frac > 0.0 and step % on_refresh == 0:
            online_batch = _generate_domain_online_batch(
                domain_name,
                on_count,
                rng,
                cache_dir,
                forbidden67_hashes,
                int(data["alts"].shape[1]),
                device,
                rubik67_max_depth=r67_on_max,
                rubik67_min_depth=r67_on_min,
                allow_chess_heuristic_fallback=(not no_chess_dagger),
            )
        batch = _sample_domain_batch(
            data,
            args.batch_size,
            rng_np,
            online_batch=online_batch,
            online_frac=on_frac,
            replay_data=replay_data,
            replay_frac=replay_frac,
        )
        rep = _domain_adapter_step(
            model=model,
            domain_name=domain_name,
            optimizer=opt,
            scaler=scaler,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
            bank_s=bank_s,
            bank_o=bank_o,
            batch=batch,
            kl_anchor=kl_anc,
            bellman_now=(((not using_v9) and ((step - 1) % 4 == 0)) or (bool(getattr(args, "rubik_bellman", False)) and domain_name.startswith("rubik") and ((step - 1) % 5 == 0))),
            ema_decay=0.985,
            anchor_state=anchor_state,
            sharpen_rubik_pow=sharpen_pow,
        )
        sched.step()
        cur_p = dict(model._adapter_named_params(domain_name, include_ema=True))
        for k, sh_t in shadow.items():
            if k in cur_p:
                sh_t.mul_(0.99).add_(cur_p[k].detach().float(), alpha=0.01)

        if step % 100 == 0:
            print(
                f"[domain:{domain_name} step {step:4d}/{args.steps_per_domain}] lr={sched.get_last_lr()[0]:.2e} "
                f"tot={rep['total']:.3f} pi={rep['pi']:.3f} val={rep['val']:.3f} dist={rep['dist']:.3f} anc={rep['anc']:.3f} "
                f"elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

        if step % args.eval_interval == 0 or step == args.steps_per_domain:
            eval_idx += 1
            raw_res = _eval_domain_subset(
                model, bank_s, bank_o, depth_reg, domain_eps, domain_name, domain_name, f"{domain_name}-s{step}", eval_idx, args.eval_rubik_nodes, args.eval_board_sims
            )
            chosen_res = raw_res
            used_ema = False
            backup = model.swap_adapter_weights(domain_name, shadow)
            ema_res = _eval_domain_subset(
                model, bank_s, bank_o, depth_reg, domain_eps, domain_name, domain_name, f"{domain_name}-s{step}-ema", eval_idx, args.eval_rubik_nodes, args.eval_board_sims
            )
            if _score_tuple(domain_name, ema_res) >= _score_tuple(domain_name, raw_res):
                chosen_res = ema_res
                used_ema = True
            else:
                model.swap_adapter_weights(domain_name, backup)

            rank_now = _score_tuple(domain_name, chosen_res)
            b_str = " ".join(
                f"{b}={chosen_res['by_bucket'][b]['solve_rate']*100:.1f}%"
                for b in buckets_d
                if b in chosen_res["by_bucket"]
            )
            tag = "PROMOTED" if rank_now > best_rank else "kept_best"
            print(
                f"[domain:{domain_name} step={step:4d}{' EMA' if used_ema else ''}] "
                f"solve={chosen_res['overall']['solve_rate']*100:.2f}% (OLD={old_ov['solve_rate']*100:.2f}%) | "
                f"{b_str} | mae={chosen_res['overall']['verifier_distance_mae']:.2f} [{tag}]",
                flush=True,
            )
            if rank_now > best_rank:
                best_rank = rank_now
                best_res = chosen_res
                promoted = True
                best_state = copy.deepcopy(model.export_adapter_state(domain_name))
                model.set_identity_bypass(domain_name, False)
                model.save_domain_adapters(out_dir, names=[domain_name], filename=f"adapter_{domain_name}.safetensors")
            if used_ema:
                model.swap_adapter_weights(domain_name, backup)
            if float(chosen_res["overall"]["solve_rate"]) >= 0.9999:
                print(f"[domain:{domain_name}] Reached 100.00% at step={step}; early stopping domain.", flush=True)
                break

    model.load_adapter_state(best_state)
    model.set_identity_bypass(domain_name, not promoted)
    model.save_domain_adapters(out_dir, names=[domain_name], filename=f"adapter_{domain_name}.safetensors")
    return {
        "domain": domain_name,
        "promoted": promoted,
        "beat_baseline": (best_rank > baseline_rank),
        "identity_bypass": (not promoted),
        "old_overall": old_ov["solve_rate"],
        "warm_overall": warm_ref["overall"]["solve_rate"],
        "new_overall": best_res["overall"]["solve_rate"],
        "old_by_bucket": {b: old_res["by_bucket"][b]["solve_rate"] for b in buckets_d if b in old_res["by_bucket"]},
        "warm_by_bucket": {b: warm_ref["by_bucket"][b]["solve_rate"] for b in buckets_d if b in warm_ref["by_bucket"]},
        "new_by_bucket": {b: best_res["by_bucket"][b]["solve_rate"] for b in buckets_d if b in best_res["by_bucket"]},
    }


def _parse_lr_overrides(raw: str, lr_override: float = -1.0, using_v9: bool = False) -> dict[str, float]:
    out = dict(DEFAULT_DOMAIN_LRS)
    if using_v9:
        out.update(DEFAULT_V11_GENTLE_LRS)
    if float(lr_override) > 0.0:
        for k in ALL_ADAPTER_TO_BUCKETS:
            out[k] = float(lr_override)
    if not raw.strip():
        return out
    parsed = json.loads(raw)
    for k, v in parsed.items():
        if k in ALL_ADAPTER_TO_BUCKETS:
            out[k] = float(v)
    return out


def run_domain_adapter_training(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_amp else torch.float32)
    scaler = torch.amp.GradScaler("cuda") if (use_amp and not use_bf16) else None
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.output_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    layout = normalize_adapter_layout(getattr(args, "adapter_layout", "coarse"))
    layout_names = adapter_names_for_layout(layout)

    resume_p = Path(args.resume_from)
    base_model, bank_s, bank_o, depth_reg, _ = load_checkpoint(resume_p, device=device)
    model = DomainAdaptedSolverModel(
        base_model=base_model,
        adapter_names=layout_names,
        rank=args.rank,
        alpha=args.alpha,
        use_dora=bool(args.use_dora),
        layout=layout,
    ).to(device)

    ws_raw = str(getattr(args, "warm_start_map", "") or "").strip()
    warm_v9 = bool(getattr(args, "warm_start_v9", False))
    ws_map: dict[str, str] | None = (
        DEFAULT_V9_TO_V10_WARM_START_MAP if warm_v9 else (json.loads(ws_raw) if ws_raw else None)
    )
    respect_bypass = (ws_map is None) and (not warm_v9)
    if args.load_existing_adapters:
        for src in args.load_existing_adapters.split(","):
            src = src.strip()
            if src:
                loaded_n = model.load_domain_adapters(
                    src,
                    warm_start_map=ws_map,
                    respect_bypass=respect_bypass,
                )
                print(f"[domain] Pre-loaded {loaded_n} adapter tensors from {src} (warm_v9={warm_v9})", flush=True)

    heldout_280 = build_or_load_heldout_280(cache_dir / "heldout_280.pkl", episodes_per_bucket=args.eval_per_bucket, seed=20261203)
    heldout_67 = build_or_load_rubik_6x6_7x7_heldout(
        cache_dir / "heldout_rubik_6x6_7x7.pkl", episodes_per_bucket=args.eval_per_bucket, seed=20261206
    )
    all_9bucket = heldout_280 + heldout_67
    forb_all = {compute_canonical_state_hash(ep.env.encode_obs()) for ep in all_9bucket}
    if int(args.eval_per_bucket) >= 12:
        h_forb, d_forb = extract_v9_forbidden_hashes(
            heldout_cache_path=cache_dir / "heldout_280.pkl",
            heldout67_cache_path=cache_dir / "heldout_rubik_6x6_7x7.pkl",
            include_dev_hashes=True,
            dev_cache_path=cache_dir / "dev_suite_v9.pkl",
        )
        forb_all |= h_forb | d_forb

    raw_domains = getattr(args, "domains", None)
    if raw_domains is None:
        domains = list(layout_names)
    else:
        domains = [d.strip() for d in str(raw_domains).split(",") if d.strip()]
    for d in domains:
        if d not in layout_names:
            raise ValueError(f"Unknown domain '{d}' for layout='{layout}'; expected subset of {layout_names}")

    corpus_v9_path = str(getattr(args, "corpus_v9", "") or "").strip()
    corpus_v8_path = str(getattr(args, "corpus_v8", "") or "").strip()
    need_corpus = bool(corpus_v9_path) or any(d not in ("rubik_6x6_7x7", "rubik_6x6", "rubik_7x7") for d in domains)
    corpus: dict[str, torch.Tensor] | None = None
    corpus_replay: dict[str, torch.Tensor] | None = None
    if need_corpus:
        if corpus_v9_path and Path(corpus_v9_path).is_file():
            corpus = load_corpus_v9_for_trainer(corpus_v9_path)
            if corpus_v8_path and Path(corpus_v8_path).is_file():
                corpus_replay = load_corpus_v8_for_trainer(corpus_v8_path)
        elif corpus_v8_path and Path(corpus_v8_path).is_file():
            corpus = load_corpus_v8_for_trainer(corpus_v8_path)
        else:
            from corpus_v7 import build_or_load_corpus_v7
            from corpus_v6_state_model import V6_DOMAINS
            tiny_q = {d: (8, 24) for d in V6_DOMAINS}
            obj, _ = build_or_load_corpus_v7(
                cache_dir / "tiny_v7", profile="smoke", quotas=tiny_q, workers=1, auto_install_stockfish=False
            )
            p2 = obj["p2_policy_value"]
            corpus = {
                "p2_obs": p2["obs"],
                "p2_hs": p2["hs_obs"],
                "p2_goal": p2["obs"][:, :GOAL_LENGTH],
                "p2_legal": p2["legal_actions"],
                "p2_alts": p2["alt_actions"],
                "p2_alt_p": p2["alt_probs"],
                "p2_val": p2["value_target"],
                "p2_dist": p2["dist_to_goal"],
                "p2_2p": p2["is_two_player"],
                "p2_tac": p2["is_tactical"],
                "p2_has_hs": p2["has_hs"],
                "p2_dom": p2["domain_id"],
            }

    lr_map = _parse_lr_overrides(
        args.lr_map,
        lr_override=float(getattr(args, "lr", -1.0)),
        using_v9=bool(corpus_v9_path and Path(corpus_v9_path).is_file()),
    )
    reports: list[dict[str, Any]] = []
    for d in domains:
        buckets_d = set(ALL_ADAPTER_TO_BUCKETS[d])
        eps_d = [ep for ep in all_9bucket if ep.bucket in buckets_d]
        rep_d = train_domain_adapter(
            model=model,
            bank_s=bank_s,
            bank_o=bank_o,
            depth_reg=depth_reg,
            corpus=corpus,
            domain_name=d,
            domain_eps=eps_d,
            cache_dir=cache_dir,
            out_dir=out_dir,
            forbidden67_hashes=forb_all,
            args=args,
            lr=lr_map[d],
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            scaler=scaler,
            device=device,
            corpus_replay=corpus_replay,
        )
        reports.append(rep_d)

    for d_name in layout_names:
        per_f = out_dir / f"adapter_{d_name}.safetensors"
        if not per_f.is_file():
            model.save_domain_adapters(out_dir, names=[d_name], filename=f"adapter_{d_name}.safetensors")
    model.save_domain_adapters(out_dir, names=layout_names, metadata={"reports": reports})
    summary: dict[str, Any] = {"reports": reports, "adapter_layout": layout, "identity_bypass_adapters": sorted(model.identity_bypass_adapters)}

    if not args.skip_final_9bucket_eval:
        with model.active_domain(None):
            old9 = evaluate_v3_checkpoint(
                model=model.base_model,
                bank_s=bank_s,
                bank_o=bank_o,
                depth_reg=depth_reg,
                heldout_suite=all_9bucket,
                checkpoint_label="old-root-9b",
                checkpoint_index=0,
                rubik_max_eval_nodes=args.eval_rubik_nodes,
                board_max_sims=args.eval_board_sims,
                verify_rubik_complete=False,
                use_gumbel_muzero=True,
                include_shadow_eval=False,
            )
        new9 = evaluate_v3_checkpoint(
            model=model,
            bank_s=bank_s,
            bank_o=bank_o,
            depth_reg=depth_reg,
            heldout_suite=all_9bucket,
            checkpoint_label=f"new-{layout}-dora-9b",
            checkpoint_index=1,
            rubik_max_eval_nodes=args.eval_rubik_nodes,
            board_max_sims=args.eval_board_sims,
            verify_rubik_complete=bool(getattr(args, "eval_arbitrary_scramble", False)),
            use_gumbel_muzero=True,
            include_shadow_eval=False,
        )

        def _weighted_7b_rate(payload: dict[str, Any]) -> float:
            tot_w = 0
            tot_s = 0.0
            for b in BUCKETS:
                info = payload["by_bucket"].get(b)
                if info:
                    w = int(info.get("episodes", info.get("count", 1)))
                    tot_w += w
                    tot_s += float(info.get("solve_rate", 0.0)) * w
            return (tot_s / tot_w) if tot_w > 0 else 0.0

        v9_9b: dict[str, Any] | None = None
        v9_7b_rate: float | None = None
        cmp_v9_dir = str(getattr(args, "compare_v9_dir", "") or "").strip()
        if cmp_v9_dir:
            v9_base, _, _, _, _ = load_checkpoint(resume_p, device=device)
            v9_model = DomainAdaptedSolverModel(
                base_model=v9_base,
                layout="coarse",
                rank=args.rank,
                alpha=args.alpha,
                use_dora=bool(args.use_dora),
            ).to(device)
            for src_v9 in cmp_v9_dir.split(","):
                src_v9 = src_v9.strip()
                if src_v9:
                    v9_model.load_domain_adapters(src_v9)
            v9_9b = evaluate_v3_checkpoint(
                model=v9_model,
                bank_s=bank_s,
                bank_o=bank_o,
                depth_reg=depth_reg,
                heldout_suite=all_9bucket,
                checkpoint_label="v9-coarse-dora-9b",
                checkpoint_index=2,
                rubik_max_eval_nodes=args.eval_rubik_nodes,
                board_max_sims=args.eval_board_sims,
                verify_rubik_complete=False,
                use_gumbel_muzero=True,
                include_shadow_eval=False,
            )
            v9_7b_rate = _weighted_7b_rate(v9_9b)
            del v9_model, v9_base

        v10_9b: dict[str, Any] | None = None
        v10_7b_rate: float | None = None
        cmp_v10_dir = str(getattr(args, "compare_v10_dir", "") or "").strip()
        if cmp_v10_dir:
            cmp_rank = args.rank
            cmp_alpha = args.alpha
            for src_v10 in cmp_v10_dir.split(","):
                cfg_p = Path(src_v10.strip()) / "domain_adapters_config.json"
                if cfg_p.is_file():
                    try:
                        cfg_d = json.loads(cfg_p.read_text(encoding="utf-8"))
                        cmp_rank = int(cfg_d.get("rank", cmp_rank))
                        cmp_alpha = float(cfg_d.get("alpha", cmp_alpha))
                        break
                    except Exception:
                        pass
            v10_base, _, _, _, _ = load_checkpoint(resume_p, device=device)
            v10_model = DomainAdaptedSolverModel(
                base_model=v10_base,
                layout="fine",
                rank=cmp_rank,
                alpha=cmp_alpha,
                use_dora=bool(args.use_dora),
            ).to(device)
            for src_v10 in cmp_v10_dir.split(","):
                src_v10 = src_v10.strip()
                if src_v10:
                    v10_model.load_domain_adapters(src_v10, respect_bypass=True)
            v10_9b = evaluate_v3_checkpoint(
                model=v10_model,
                bank_s=bank_s,
                bank_o=bank_o,
                depth_reg=depth_reg,
                heldout_suite=all_9bucket,
                checkpoint_label="v10-fine-dora-9b",
                checkpoint_index=3,
                rubik_max_eval_nodes=args.eval_rubik_nodes,
                board_max_sims=args.eval_board_sims,
                verify_rubik_complete=False,
                use_gumbel_muzero=True,
                include_shadow_eval=False,
            )
            v10_7b_rate = _weighted_7b_rate(v10_9b)
            del v10_model, v10_base

        old_7b_rate = _weighted_7b_rate(old9)
        new_7b_rate = _weighted_7b_rate(new9)
        if v10_9b is not None and v10_7b_rate is not None:
            print(f"\n=== OLD (<root>) vs v10 vs NEW ({layout} Domain DoRA Adapters) 9-BUCKET TABLE ===", flush=True)
            for bname in EXTENDED_BUCKETS:
                ro = old9["by_bucket"].get(bname, {}).get("solve_rate", 0.0) * 100.0
                r10 = v10_9b["by_bucket"].get(bname, {}).get("solve_rate", 0.0) * 100.0
                rn = new9["by_bucket"].get(bname, {}).get("solve_rate", 0.0) * 100.0
                print(
                    f"  {bname:12s}: OLD={ro:6.2f}%  v10={r10:6.2f}%  NEW={rn:6.2f}%  dRoot={rn - ro:+6.2f}%  dv10={rn - r10:+6.2f}%",
                    flush=True,
                )
            print(
                f"  OVERALL 7B  : OLD={old_7b_rate*100:.2f}%  v10={v10_7b_rate*100:.2f}%  NEW={new_7b_rate*100:.2f}%  dRoot={(new_7b_rate-old_7b_rate)*100:+6.2f}%  dv10={(new_7b_rate-v10_7b_rate)*100:+6.2f}%",
                flush=True,
            )
            print(
                f"  OVERALL 9B  : OLD={old9['overall']['solve_rate']*100:.2f}%  v10={v10_9b['overall']['solve_rate']*100:.2f}%  NEW={new9['overall']['solve_rate']*100:.2f}%  dRoot={(new9['overall']['solve_rate']-old9['overall']['solve_rate'])*100:+6.2f}%  dv10={(new9['overall']['solve_rate']-v10_9b['overall']['solve_rate'])*100:+6.2f}%",
                flush=True,
            )
            summary["v10_7b"] = {"overall": {"solve_rate": v10_7b_rate}}
            summary["v10_9b"] = v10_9b
        elif v9_9b is not None and v9_7b_rate is not None:
            print(f"\n=== OLD (<root>) vs v9 vs NEW ({layout} Domain DoRA Adapters) 9-BUCKET TABLE ===", flush=True)
            for bname in EXTENDED_BUCKETS:
                ro = old9["by_bucket"].get(bname, {}).get("solve_rate", 0.0) * 100.0
                r9 = v9_9b["by_bucket"].get(bname, {}).get("solve_rate", 0.0) * 100.0
                rn = new9["by_bucket"].get(bname, {}).get("solve_rate", 0.0) * 100.0
                print(
                    f"  {bname:12s}: OLD={ro:6.2f}%  v9={r9:6.2f}%  NEW={rn:6.2f}%  dRoot={rn - ro:+6.2f}%  dv9={rn - r9:+6.2f}%",
                    flush=True,
                )
            print(
                f"  OVERALL 7B  : OLD={old_7b_rate*100:.2f}%  v9={v9_7b_rate*100:.2f}%  NEW={new_7b_rate*100:.2f}%  dRoot={(new_7b_rate-old_7b_rate)*100:+6.2f}%  dv9={(new_7b_rate-v9_7b_rate)*100:+6.2f}%",
                flush=True,
            )
            print(
                f"  OVERALL 9B  : OLD={old9['overall']['solve_rate']*100:.2f}%  v9={v9_9b['overall']['solve_rate']*100:.2f}%  NEW={new9['overall']['solve_rate']*100:.2f}%  dRoot={(new9['overall']['solve_rate']-old9['overall']['solve_rate'])*100:+6.2f}%  dv9={(new9['overall']['solve_rate']-v9_9b['overall']['solve_rate'])*100:+6.2f}%",
                flush=True,
            )
            summary["v9_7b"] = {"overall": {"solve_rate": v9_7b_rate}}
            summary["v9_9b"] = v9_9b
        else:
            print("\n=== OLD (<root>) vs NEW (Domain DoRA Adapters) 9-BUCKET TABLE ===", flush=True)
            for bname in EXTENDED_BUCKETS:
                ro = old9["by_bucket"].get(bname, {}).get("solve_rate", 0.0) * 100.0
                rn = new9["by_bucket"].get(bname, {}).get("solve_rate", 0.0) * 100.0
                print(f"  {bname:12s}: OLD={ro:6.2f}%  NEW={rn:6.2f}%  delta={rn - ro:+6.2f}%", flush=True)
            print(
                f"  OVERALL 7B  : OLD={old_7b_rate*100:.2f}%  NEW={new_7b_rate*100:.2f}%  delta={(new_7b_rate-old_7b_rate)*100:+6.2f}%",
                flush=True,
            )
            print(
                f"  OVERALL 9B  : OLD={old9['overall']['solve_rate']*100:.2f}%  NEW={new9['overall']['solve_rate']*100:.2f}%  delta={(new9['overall']['solve_rate']-old9['overall']['solve_rate'])*100:+6.2f}%",
                flush=True,
            )
        summary["old_7b"] = {"overall": {"solve_rate": old_7b_rate}}
        summary["new_7b"] = {"overall": {"solve_rate": new_7b_rate}}
        summary["old_9b"] = old9
        summary["new_9b"] = new9

    (out_dir / "eval_metrics_9bucket.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    arb_file_name = ""
    if bool(getattr(args, "eval_arbitrary_scramble", False)):
        arb_res = evaluate_arbitrary_scramble_benchmark(
            model=model,
            bank_s=bank_s,
            bank_o=bank_o,
            depth_reg=depth_reg,
            episodes_per_size=max(1, int(getattr(args, "arbitrary_episodes", 20))),
            min_scramble_depth=30,
            max_scramble_depth=60,
            max_eval_nodes=int(args.eval_rubik_nodes),
            seed=int(args.seed) + 1313,
            include_stress_100=False,
        )
        arb_file_name = "arbitrary_scramble_benchmark.json"
        (out_dir / arb_file_name).write_text(json.dumps(arb_res, indent=2), encoding="utf-8")
        summary["arbitrary_scramble"] = arb_res
        print(
            f"\n[arbitrary_scramble] neural_only={arb_res['neural_only_solve_rate']*100:.2f}% "
            f"({arb_res['neural_only_solved']}/{arb_res['total_cubes']}) | "
            f"rubik_complete={arb_res['rubik_complete_solve_rate']*100:.2f}% "
            f"({arb_res['rubik_complete_solved']}/{arb_res['total_cubes']}) | "
            f"median_steps={arb_res['median_steps']:.1f} p95_steps={arb_res['p95_steps']:.1f}",
            flush=True,
        )

    if args.push_hf:
        from huggingface_hub import HfApi
        import os

        api = HfApi(token=os.environ.get("HF_TOKEN") or None)
        pref = args.hf_prefix.strip("/")
        if not args.skip_final_9bucket_eval:
            up_files = ["domain_adapters.safetensors", "domain_adapters_config.json", "eval_metrics_9bucket.json"]
            if arb_file_name:
                up_files.append(arb_file_name)
            for fname in up_files:
                fp = out_dir / fname
                if fp.is_file():
                    api.upload_file(
                        path_or_fileobj=str(fp),
                        path_in_repo=f"{pref}/{fname}",
                        repo_id=args.hf_repo,
                        repo_type="model",
                        commit_message=f"Update {pref}/{fname}",
                    )
        push_names = list(domains) if args.skip_final_9bucket_eval else list(layout_names)
        for d in push_names:
            af = out_dir / f"adapter_{d}.safetensors"
            if af.is_file():
                api.upload_file(
                    path_or_fileobj=str(af),
                    path_in_repo=f"{pref}/adapter_{d}.safetensors",
                    repo_id=args.hf_repo,
                    repo_type="model",
                    commit_message=f"Update {pref}/adapter_{d}.safetensors",
                )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Hard-Routed Domain DoRA/LoRA Trainer over Frozen <root>")
    parser.add_argument("--resume-from", required=True)
    parser.add_argument("--corpus-v8", default="")
    parser.add_argument("--corpus-v9", default="")
    parser.add_argument("--v9-mix-frac", type=float, default=0.85)
    parser.add_argument("--cache-dir", default="/content/ts17_cache")
    parser.add_argument("--output-dir", default="/content/ts17_domain_dora")
    parser.add_argument("--adapter-layout", choices=("coarse", "fine"), default="coarse")
    parser.add_argument("--domains", default=None)
    parser.add_argument("--rank", type=int, default=24)
    parser.add_argument("--alpha", type=float, default=24.0)
    parser.add_argument("--use-dora", action="store_true", default=True)
    parser.add_argument("--no-dora", dest="use_dora", action="store_false")
    parser.add_argument("--lora-plus-ratio", type=float, default=4.0)
    parser.add_argument("--steps-per-domain", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--eval-per-bucket", type=int, default=40)
    parser.add_argument("--eval-rubik-nodes", type=int, default=512)
    parser.add_argument("--eval-board-sims", type=int, default=32)
    parser.add_argument("--kl-anchor", type=float, default=0.15)
    parser.add_argument("--chess-kl-anchor", type=float, default=0.25)
    parser.add_argument("--rubik-kl-anchor", type=float, default=-1.0)
    parser.add_argument("--rubik-sharpen-pow", type=float, default=-1.0)
    parser.add_argument("--rubik-bellman", action="store_true", default=False)
    parser.add_argument("--kl-anchor-map", default="")
    parser.add_argument("--no-chess-heuristic-dagger", action="store_true", default=False)
    parser.add_argument("--lr", type=float, default=-1.0)
    parser.add_argument("--lr-map", default="")
    parser.add_argument("--online-frac", type=float, default=-1.0)
    parser.add_argument("--rubik67-samples", type=int, default=24_000)
    parser.add_argument("--rubik67-max-depth", type=int, default=12)
    parser.add_argument("--rubik67-replay-online-frac", type=float, default=0.15)
    parser.add_argument("--hard-tail-samples", type=int, default=0)
    parser.add_argument("--chess-endgame-samples", type=int, default=0)
    parser.add_argument("--eval-arbitrary-scramble", action="store_true")
    parser.add_argument("--arbitrary-episodes", type=int, default=20)
    parser.add_argument("--load-existing-adapters", default="")
    parser.add_argument("--warm-start-v9", action="store_true")
    parser.add_argument("--warm-start-map", default="")
    parser.add_argument("--anchor-to-warm-start", action="store_true", default=True)
    parser.add_argument("--no-anchor-to-warm-start", dest="anchor_to_warm_start", action="store_false")
    parser.add_argument("--compare-v9-dir", default="")
    parser.add_argument("--compare-v10-dir", default="")
    parser.add_argument("--skip-final-9bucket-eval", action="store_true")
    parser.add_argument("--push-hf", action="store_true")
    parser.add_argument("--hf-repo", default="goodmai/basalt-ts-v3-solver")
    parser.add_argument("--hf-prefix", default="runs/v9_domain_dora")
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()
    run_domain_adapter_training(args)


if __name__ == "__main__":
    main()

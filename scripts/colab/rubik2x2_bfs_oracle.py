from __future__ import annotations

import math
import os
import random
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from envs_unified import OBS_LENGTH, RubikEnv, _build_rubik_tables, rubik_inverse_action

NUM_2X2_CANONICAL_STATES = 3_674_160
NUM_PERM7 = 5040
NUM_ORI6 = 729
NUM_CUBE_ROTATIONS = 24
NINE_CANONICAL_MOVES: tuple[int, ...] = (0, 1, 2, 6, 7, 8, 12, 13, 14)

OEIS_A080601_COUNTS: dict[int, int] = {
    0: 1,
    1: 9,
    2: 54,
    3: 321,
    4: 1847,
    5: 9992,
    6: 50136,
    7: 227536,
    8: 870072,
    9: 1887748,
    10: 623800,
    11: 2644,
}


def _encode_perm7(perm: list[int] | tuple[int, ...]) -> int:
    idx = 0
    for i in range(7):
        smaller = 0
        pi = perm[i]
        for j in range(i + 1, 7):
            if perm[j] < pi:
                smaller += 1
        idx = idx * (7 - i) + smaller
    return idx


def _decode_perm7(idx: int) -> list[int]:
    rem = int(idx)
    digits = [0] * 7
    for i in range(6, -1, -1):
        base = 7 - i
        digits[i] = rem % base
        rem //= base
    avail = list(range(7))
    out = [0] * 7
    for i in range(7):
        out[i] = avail.pop(digits[i])
    return out


def _encode_ori6(ori: list[int] | tuple[int, ...]) -> int:
    idx = 0
    for i in range(6):
        idx = idx * 3 + int(ori[i])
    return idx


def _decode_ori6(idx: int) -> list[int]:
    rem = int(idx)
    ori = [0] * 7
    total = 0
    for i in range(5, -1, -1):
        v = rem % 3
        ori[i] = v
        total += v
        rem //= 3
    ori[6] = (3 - (total % 3)) % 3
    return ori


@lru_cache(maxsize=1)
def _get_2x2_geometry() -> dict[str, Any]:
    moves, face_ids, _ = _build_rubik_tables(2)
    solved = tuple(face_ids)

    stickers: list[tuple[tuple[int, int, int], tuple[int, int, int]]] = []
    for face in range(6):
        axis = face // 2
        sign = 1 if face % 2 == 0 else -1
        for a in (-1, 1):
            for b in (-1, 1):
                pos = [0, 0, 0]
                pos[axis] = sign
                pos[(axis + 1) % 3] = a
                pos[(axis + 2) % 3] = b
                norm = [0, 0, 0]
                norm[axis] = sign
                stickers.append((tuple(pos), tuple(norm)))
    st_idx = {st: i for i, st in enumerate(stickers)}

    dlb_indices = (
        st_idx[((-1, -1, -1), (0, -1, 0))],
        st_idx[((-1, -1, -1), (-1, 0, 0))],
        st_idx[((-1, -1, -1), (0, 0, -1))],
    )
    dlb_target = (solved[dlb_indices[0]], solved[dlb_indices[1]], solved[dlb_indices[2]])

    corners: list[tuple[int, int, int]] = []
    for sx in (1, -1):
        for sy in (1, -1):
            for sz in (1, -1):
                if sx == -1 and sy == -1 and sz == -1:
                    continue
                sy_i = st_idx[((sx, sy, sz), (0, sy, 0))]
                sx_i = st_idx[((sx, sy, sz), (sx, 0, 0))]
                sz_i = st_idx[((sx, sy, sz), (0, 0, sz))]
                corners.append((sy_i, sz_i, sx_i) if (sx * sy * sz == 1) else (sy_i, sx_i, sz_i))

    corner_colors = [(solved[i0], solved[i1], solved[i2]) for i0, i1, i2 in corners]
    sig_to_id = {cols: cid for cid, cols in enumerate(corner_colors)}

    # Factorized move transition tables for the 9 canonical DLB-preserving moves
    move_cp: list[list[int]] = []
    move_co: list[list[int]] = []
    for act in NINE_CANONICAL_MOVES:
        nst = tuple(solved[i] for i in moves[act])
        cp = [0] * 7
        co = [0] * 7
        for pos, (i0, i1, i2) in enumerate(corners):
            c0, c1, c2 = nst[i0], nst[i1], nst[i2]
            if c0 in (3, 4):
                o, sig = 0, (c0, c1, c2)
            elif c1 in (3, 4):
                o, sig = 1, (c1, c2, c0)
            else:
                o, sig = 2, (c2, c0, c1)
            cp[pos] = sig_to_id[sig]
            co[pos] = o
        move_cp.append(cp)
        move_co.append(co)

    next_perm = np.zeros((NUM_PERM7, 9), dtype=np.int32)
    for pi in range(NUM_PERM7):
        p = _decode_perm7(pi)
        for m in range(9):
            mp = move_cp[m]
            next_perm[pi, m] = _encode_perm7([p[mp[j]] for j in range(7)])

    next_ori = np.zeros((NUM_ORI6, 9), dtype=np.int32)
    for oi in range(NUM_ORI6):
        o = _decode_ori6(oi)
        for m in range(9):
            mp = move_cp[m]
            mo = move_co[m]
            next_ori[oi, m] = _encode_ori6([(o[mp[j]] + mo[j]) % 3 for j in range(7)])

    # 24 proper cube rotations SO(3) \cap {-1,0,1}^{3x3}
    norm_to_col: dict[tuple[int, int, int], int] = {}
    for face in range(6):
        n = [0, 0, 0]
        n[face // 2] = 1 if face % 2 == 0 else -1
        norm_to_col[tuple(n)] = face + 1

    rots: list[list[list[int]]] = []
    for p0 in range(3):
        for p1 in range(3):
            if p1 == p0:
                continue
            p2 = 3 - p0 - p1
            for s0 in (-1, 1):
                for s1 in (-1, 1):
                    for s2 in (-1, 1):
                        mat = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
                        mat[0][p0] = s0
                        mat[1][p1] = s1
                        mat[2][p2] = s2
                        det = (
                            mat[0][0] * (mat[1][1] * mat[2][2] - mat[1][2] * mat[2][1])
                            - mat[0][1] * (mat[1][0] * mat[2][2] - mat[1][2] * mat[2][0])
                            + mat[0][2] * (mat[1][0] * mat[2][1] - mat[1][1] * mat[2][0])
                        )
                        if det == 1:
                            rots.append(mat)
    assert len(rots) == NUM_CUBE_ROTATIONS

    def _mul(mat: list[list[int]], v: tuple[int, int, int]) -> tuple[int, int, int]:
        return (
            mat[0][0] * v[0] + mat[0][1] * v[1] + mat[0][2] * v[2],
            mat[1][0] * v[0] + mat[1][1] * v[1] + mat[1][2] * v[2],
            mat[2][0] * v[0] + mat[2][1] * v[1] + mat[2][2] * v[2],
        )

    rot_inv_pi: list[tuple[int, ...]] = []
    rot_col_map: list[tuple[int, ...]] = []
    rot_action_map: list[tuple[int, ...]] = []
    rot_mats_tuple: list[tuple[tuple[int, ...], ...]] = []
    for mat in rots:
        pi_g = [st_idx[(_mul(mat, pos), _mul(mat, norm))] for pos, norm in stickers]
        inv_pi = [0] * 24
        for old_i, new_i in enumerate(pi_g):
            inv_pi[new_i] = old_i
        col_g = [0] * 7
        for n_vec, col in norm_to_col.items():
            col_g[col] = norm_to_col[_mul(mat, n_vec)]
        amap = []
        for a in range(18):
            target_p = [pi_g[moves[a][inv_pi[j]]] for j in range(24)]
            b = next(cand for cand in range(18) if moves[cand] == target_p)
            amap.append(b)
        rot_inv_pi.append(tuple(inv_pi))
        rot_col_map.append(tuple(col_g))
        rot_action_map.append(tuple(amap))
        rot_mats_tuple.append(tuple(tuple(row) for row in mat))

    # Inverse rotation index for each g in 0..23
    rot_inv_g: list[int] = [0] * NUM_CUBE_ROTATIONS
    for g in range(NUM_CUBE_ROTATIONS):
        mg = rot_mats_tuple[g]
        mg_t = tuple(tuple(mg[r][c] for r in range(3)) for c in range(3))
        rot_inv_g[g] = rot_mats_tuple.index(mg_t)

    # One canonical rotation per solved corner target (8 corner positions)
    corner_slot_groups: list[tuple[tuple[int, int, int], tuple[int, int, int], int]] = []
    seen_targets: set[tuple[int, int, int]] = set()
    for g in range(NUM_CUBE_ROTATIONS):
        inv_pi = rot_inv_pi[g]
        # Under Phi_{g^{-1}}, DLB receives the stickers from g(DLB)
        # Check which indices of stickers map to dlb_indices under inv_pi[dlb_indices]
        src_idxs = (inv_pi[dlb_indices[0]], inv_pi[dlb_indices[1]], inv_pi[dlb_indices[2]])
        # Wait: Phi_{g^{-1}}(s)[j] = col_{g^{-1}}[s[inv_pi_{g^{-1}}[j]]]
        g_inv = rot_inv_g[g]
        inv_pi_inv = rot_inv_pi[g_inv]
        probe_idxs = (inv_pi_inv[dlb_indices[0]], inv_pi_inv[dlb_indices[1]], inv_pi_inv[dlb_indices[2]])
        if probe_idxs not in seen_targets:
            seen_targets.add(probe_idxs)
            expected_cols = (solved[probe_idxs[0]], solved[probe_idxs[1]], solved[probe_idxs[2]])
            corner_slot_groups.append((probe_idxs, expected_cols, g))

    return {
        "solved": solved,
        "moves": moves,
        "stickers": stickers,
        "st_idx": st_idx,
        "dlb_indices": dlb_indices,
        "dlb_target": dlb_target,
        "corners": corners,
        "corner_colors": corner_colors,
        "sig_to_id": sig_to_id,
        "next_perm": next_perm,
        "next_ori": next_ori,
        "rot_inv_pi": rot_inv_pi,
        "rot_col_map": rot_col_map,
        "rot_action_map": rot_action_map,
        "rot_inv_g": rot_inv_g,
        "corner_slot_groups": corner_slot_groups,
    }


def _verify_oeis_a080601(dist: np.ndarray) -> None:
    if dist.shape != (NUM_2X2_CANONICAL_STATES,) or dist.dtype != np.uint8:
        raise ValueError(f"Invalid 2x2 BFS table shape/dtype: {dist.shape}, {dist.dtype}")
    if int(dist.max()) != 11:
        raise AssertionError(f"Expected max 2x2 canonical depth 11, got {int(dist.max())}")
    counts = np.bincount(dist, minlength=12)
    actual = {int(d): int(counts[d]) for d in range(len(counts))}
    if actual != OEIS_A080601_COUNTS:
        raise AssertionError(f"OEIS A080601 mismatch: got {actual}, expected {OEIS_A080601_COUNTS}")
    if int(counts.sum()) != NUM_2X2_CANONICAL_STATES:
        raise AssertionError(f"2x2 BFS total state mismatch: {int(counts.sum())}")


@lru_cache(maxsize=4)
def _load_or_build_cached(cache_path_str: str) -> np.ndarray:
    cache_path = Path(cache_path_str)
    if cache_path.exists():
        arr = np.load(str(cache_path), mmap_mode=None)
        _verify_oeis_a080601(arr)
        return arr

    geom = _get_2x2_geometry()
    next_perm: np.ndarray = geom["next_perm"]
    next_ori: np.ndarray = geom["next_ori"]

    dist = np.full(NUM_2X2_CANONICAL_STATES, 255, dtype=np.uint8)
    dist[0] = 0
    frontier = np.array([0], dtype=np.int32)
    depth = 0
    while frontier.size > 0:
        p = frontier // NUM_ORI6
        o = frontier % NUM_ORI6
        nxt_chunks: list[np.ndarray] = []
        for m in range(9):
            nc = next_perm[p, m] * NUM_ORI6 + next_ori[o, m]
            unseen = dist[nc] == 255
            if np.any(unseen):
                hits = nc[unseen]
                dist[hits] = depth + 1
                nxt_chunks.append(hits)
        frontier = np.concatenate(nxt_chunks) if nxt_chunks else np.empty(0, dtype=np.int32)
        depth += 1

    _verify_oeis_a080601(dist)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(f"{cache_path.stem}.{os.getpid()}.tmp.npy")
    np.save(str(tmp_path), dist)
    os.replace(tmp_path, cache_path)
    return dist


def build_or_load_2x2_bfs_table(cache_dir: str | Path | None = None) -> np.ndarray:
    cdir = Path(cache_dir) if cache_dir is not None else Path(os.environ.get("TS_CACHE_DIR", "/tmp/ts17_cube_cache"))
    cache_path = (cdir / "rubik2x2_bfs_dist.npy").resolve()
    return _load_or_build_cached(str(cache_path))


def coord_to_stickers(coord: int) -> list[int]:
    if not (0 <= coord < NUM_2X2_CANONICAL_STATES):
        raise ValueError(f"2x2 canonical coord out of range: {coord}")
    geom = _get_2x2_geometry()
    p_idx = int(coord) // NUM_ORI6
    o_idx = int(coord) % NUM_ORI6
    perm = _decode_perm7(p_idx)
    ori = _decode_ori6(o_idx)

    st = [0] * 24
    dlb_idx = geom["dlb_indices"]
    dlb_tgt = geom["dlb_target"]
    st[dlb_idx[0]] = dlb_tgt[0]
    st[dlb_idx[1]] = dlb_tgt[1]
    st[dlb_idx[2]] = dlb_tgt[2]

    corners = geom["corners"]
    corner_colors = geom["corner_colors"]
    for pos, (i0, i1, i2) in enumerate(corners):
        c0, c1, c2 = corner_colors[perm[pos]]
        o = ori[pos]
        if o == 0:
            st[i0], st[i1], st[i2] = c0, c1, c2
        elif o == 1:
            st[i0], st[i1], st[i2] = c2, c0, c1
        else:
            st[i0], st[i1], st[i2] = c1, c2, c0
    return st


def _try_stickers_to_coord(stickers: list[int] | tuple[int, ...]) -> int | None:
    if len(stickers) != 24:
        return None
    geom = _get_2x2_geometry()
    dlb_idx = geom["dlb_indices"]
    if (stickers[dlb_idx[0]], stickers[dlb_idx[1]], stickers[dlb_idx[2]]) != geom["dlb_target"]:
        return None
    sig_to_id = geom["sig_to_id"]
    perm = [0] * 7
    ori = [0] * 7
    for pos, (i0, i1, i2) in enumerate(geom["corners"]):
        c0, c1, c2 = int(stickers[i0]), int(stickers[i1]), int(stickers[i2])
        if c0 in (3, 4):
            o, sig = 0, (c0, c1, c2)
        elif c1 in (3, 4):
            o, sig = 1, (c1, c2, c0)
        elif c2 in (3, 4):
            o, sig = 2, (c2, c0, c1)
        else:
            return None
        cid = sig_to_id.get(sig)
        if cid is None:
            return None
        perm[pos] = cid
        ori[pos] = o
    return _encode_perm7(perm) * NUM_ORI6 + _encode_ori6(ori)


def stickers_to_coord(stickers: list[int] | tuple[int, ...]) -> int:
    coord = _try_stickers_to_coord(stickers)
    if coord is None:
        raise ValueError("Stickers do not represent a valid canonical (DLB-fixed) 2x2 cube state")
    return coord


def phi_g_stickers(stickers: list[int] | tuple[int, ...], g: int) -> list[int]:
    if len(stickers) != 24:
        raise ValueError(f"Expected 24 stickers, got {len(stickers)}")
    geom = _get_2x2_geometry()
    inv_pi = geom["rot_inv_pi"][g % NUM_CUBE_ROTATIONS]
    col_g = geom["rot_col_map"][g % NUM_CUBE_ROTATIONS]
    return [col_g[int(stickers[inv_pi[j]])] for j in range(24)]


def phi_g_action(g: int, action: int) -> int:
    geom = _get_2x2_geometry()
    return geom["rot_action_map"][g % NUM_CUBE_ROTATIONS][int(action)]


def phi_g_inverse(g: int) -> int:
    geom = _get_2x2_geometry()
    return geom["rot_inv_g"][g % NUM_CUBE_ROTATIONS]


def _value_from_depth(d_star: int, value_denom: float = 11.0) -> float:
    if d_star <= 0:
        return 1.0
    denom = max(1.0, float(value_denom))
    return float(max(-1.0, min(1.0, 1.0 - 2.0 * float(d_star) / denom)))


def _canonical_optimal_path(coord: int, dist_table: np.ndarray) -> tuple[int, list[int], list[int]]:
    d_star = int(dist_table[coord])
    if d_star == 0:
        return 0, [], []
    geom = _get_2x2_geometry()
    next_perm: np.ndarray = geom["next_perm"]
    next_ori: np.ndarray = geom["next_ori"]

    p0 = coord // NUM_ORI6
    o0 = coord % NUM_ORI6
    opt_actions: list[int] = []
    first_next_coord = -1
    for m, act in enumerate(NINE_CANONICAL_MOVES):
        nc = int(next_perm[p0, m]) * NUM_ORI6 + int(next_ori[o0, m])
        if int(dist_table[nc]) == d_star - 1:
            opt_actions.append(act)
            if first_next_coord < 0:
                first_next_coord = nc

    path: list[int] = [opt_actions[0]]
    cur_c = first_next_coord
    cur_d = d_star - 1
    while cur_d > 0:
        cp = cur_c // NUM_ORI6
        co = cur_c % NUM_ORI6
        found = False
        for m, act in enumerate(NINE_CANONICAL_MOVES):
            nc = int(next_perm[cp, m]) * NUM_ORI6 + int(next_ori[co, m])
            if int(dist_table[nc]) == cur_d - 1:
                path.append(act)
                cur_c = nc
                cur_d -= 1
                found = True
                break
        if not found:
            raise RuntimeError(f"BFS descent failed from coord={coord}, cur_c={cur_c}, cur_d={cur_d}")
    return d_star, opt_actions, path


def _pure_rotation_align_h(stickers: tuple[int, ...], dist_table: np.ndarray) -> int:
    geom = _get_2x2_geometry()
    dlb_idx = geom["dlb_indices"]
    dlb_tgt = geom["dlb_target"]
    for inv_pi in geom["rot_inv_pi"]:
        if (stickers[inv_pi[dlb_idx[0]]], stickers[inv_pi[dlb_idx[1]]], stickers[inv_pi[dlb_idx[2]]]) == dlb_tgt:
            aligned = tuple(stickers[inv_pi[j]] for j in range(24))
            c = _try_stickers_to_coord(aligned)
            if c is not None:
                return int(dist_table[c])
    return 0


def _solve_arbitrary_18_move(stickers: tuple[int, ...], dist_table: np.ndarray) -> tuple[int, list[int], list[int]]:
    geom = _get_2x2_geometry()
    moves = geom["moves"]
    solved = geom["solved"]
    if stickers == solved:
        return 0, [], []

    # Check if any corner is already solved in place -> exact O(1) lookup via Phi_{g^{-1}}
    matched_frames: list[tuple[int, int]] = []
    for probe_idxs, expected_cols, g in geom["corner_slot_groups"]:
        if (stickers[probe_idxs[0]], stickers[probe_idxs[1]], stickers[probe_idxs[2]]) == expected_cols:
            g_inv = geom["rot_inv_g"][g]
            canon_st = phi_g_stickers(stickers, g_inv)
            c = _try_stickers_to_coord(canon_st)
            if c is not None:
                matched_frames.append((g, c))

    if matched_frames:
        g0, c0 = matched_frames[0]
        d_star, canon_opt, canon_path = _canonical_optimal_path(c0, dist_table)
        opt_set: set[int] = {phi_g_action(g0, a) for a in canon_opt}
        for g_other, c_other in matched_frames[1:]:
            d_other, o_other, _ = _canonical_optimal_path(c_other, dist_table)
            if d_other == d_star:
                for a in o_other:
                    opt_set.add(phi_g_action(g_other, a))
        path = [phi_g_action(g0, a) for a in canon_path]
        ordered_opt = [path[0]] + sorted(opt_set - {path[0]}) if path else sorted(opt_set)
        return d_star, ordered_opt, path

    # Arbitrary state with 0 solved corners: IDA* over all 18 moves using exact pure-rotation lower bound
    h0 = _pure_rotation_align_h(stickers, dist_table)
    opt_first: set[int] = set()
    best_path: list[int] | None = None

    def dfs(st: tuple[int, ...], g_cost: int, bound: int, last_face: int, path: list[int]) -> int | None:
        nonlocal best_path
        if g_cost == 0:
            pass
        # Fast termination when any corner aligns -> exact remaining distance!
        for probe_idxs, expected_cols, g_f in geom["corner_slot_groups"]:
            if (st[probe_idxs[0]], st[probe_idxs[1]], st[probe_idxs[2]]) == expected_cols:
                g_inv = geom["rot_inv_g"][g_f]
                c = _try_stickers_to_coord(phi_g_stickers(st, g_inv))
                if c is not None:
                    d_rem = int(dist_table[c])
                    if g_cost + d_rem <= bound:
                        _, _, c_path = _canonical_optimal_path(c, dist_table)
                        sol_p = path + [phi_g_action(g_f, a) for a in c_path]
                        if best_path is None:
                            best_path = sol_p
                        opt_first.add(sol_p[0])
                        return g_cost + d_rem
                    return None
        h = _pure_rotation_align_h(st, dist_table)
        if g_cost + h > bound:
            return None
        min_hit: int | None = None
        for a in range(18):
            f = a // 3
            if f == last_face:
                continue
            nst = tuple(st[i] for i in moves[a])
            path.append(a)
            hit = dfs(nst, g_cost + 1, bound, f, path)
            path.pop()
            if hit is not None:
                if min_hit is None or hit < min_hit:
                    min_hit = hit
        return min_hit

    for bound in range(max(1, h0), 15):
        opt_first.clear()
        best_path = None
        hit = dfs(stickers, 0, bound, -1, [])
        if hit is not None and best_path is not None:
            ordered_opt = [best_path[0]] + sorted(opt_first - {best_path[0]}) if best_path else sorted(opt_first)
            return len(best_path), ordered_opt, best_path

    raise RuntimeError("2x2 IDA* oracle failed to solve valid 2x2 cube")


def _build_action_probs(
    optimal_actions: list[int],
    eps: float = 0.0,
) -> list[tuple[int, float]]:
    if not optimal_actions:
        return []
    eps_clamped = max(0.0, min(0.01, float(eps)))
    opt = list(optimal_actions[:8])
    k_opt = len(opt)
    if eps_clamped <= 0.0 or k_opt >= 8:
        p = 1.0 / float(k_opt)
        return [(a, p) for a in opt]
    non_opt = [a for a in range(18) if a not in set(opt)]
    n_fill = min(8 - k_opt, len(non_opt))
    p_opt = (1.0 - eps_clamped) / float(k_opt)
    p_other = eps_clamped / float(n_fill)
    out = [(a, p_opt) for a in opt]
    for a in non_opt[:n_fill]:
        out.append((a, p_other))
    return out


def query_2x2_state(
    stickers: list[int] | tuple[int, ...],
    cache_dir: str | Path | None = None,
    eps: float = 0.0,
) -> dict[str, Any]:
    dist_table = build_or_load_2x2_bfs_table(cache_dir=cache_dir)
    st = tuple(int(x) for x in stickers)
    d_star, optimal_actions, path = _solve_arbitrary_18_move(st, dist_table)
    return {
        "d_star": d_star,
        "optimal_actions": optimal_actions,
        "action_probs": _build_action_probs(optimal_actions, eps=eps),
        "value_target": _value_from_depth(d_star),
        "path": path,
    }


def query_canonical_coord_with_rotation(
    coord: int,
    g: int,
    dist_table: np.ndarray,
    eps: float = 0.0,
    include_other_corners: bool = False,
    value_denom: float = 11.0,
) -> dict[str, Any]:
    d_star, canon_opt, canon_path = _canonical_optimal_path(coord, dist_table)
    base_stickers = coord_to_stickers(coord)
    rot_stickers = phi_g_stickers(base_stickers, g)
    opt_set = {phi_g_action(g, a) for a in canon_opt}
    if include_other_corners and d_star > 0:
        geom = _get_2x2_geometry()
        st_t = tuple(rot_stickers)
        for probe_idxs, expected_cols, g_other in geom["corner_slot_groups"]:
            if (st_t[probe_idxs[0]], st_t[probe_idxs[1]], st_t[probe_idxs[2]]) == expected_cols:
                c_other = _try_stickers_to_coord(phi_g_stickers(st_t, geom["rot_inv_g"][g_other]))
                if c_other is not None and int(dist_table[c_other]) == d_star:
                    _, o_other, _ = _canonical_optimal_path(c_other, dist_table)
                    for a in o_other:
                        opt_set.add(phi_g_action(g_other, a))
    path = [phi_g_action(g, a) for a in canon_path]
    optimal_actions = [path[0]] + sorted(opt_set - {path[0]}) if path else sorted(opt_set)
    return {
        "stickers": rot_stickers,
        "d_star": d_star,
        "optimal_actions": optimal_actions,
        "action_probs": _build_action_probs(optimal_actions, eps=eps),
        "value_target": _value_from_depth(d_star, value_denom=value_denom),
        "path": path,
    }


@lru_cache(maxsize=4)
def _depth_index_buckets(cache_path_str: str) -> tuple[np.ndarray, ...]:
    dist = _load_or_build_cached(cache_path_str)
    return tuple(np.flatnonzero(dist == d).astype(np.int32) for d in range(12))


def sample_2x2_stratified_coords(
    count: int,
    rng: np.random.Generator | random.Random,
    cache_dir: str | Path | None = None,
    hard_fraction: float = 0.60,
    frontier_focus: bool = False,
) -> list[tuple[int, int]]:
    cdir = Path(cache_dir) if cache_dir is not None else Path(os.environ.get("TS_CACHE_DIR", "/tmp/ts17_cube_cache"))
    cache_path = (cdir / "rubik2x2_bfs_dist.npy").resolve()
    build_or_load_2x2_bfs_table(cdir)
    buckets = _depth_index_buckets(str(cache_path))

    is_np = isinstance(rng, np.random.Generator)
    hard_depths = (7, 8, 9, 10, 11)
    hard_probs = (0.24, 0.28, 0.22, 0.16, 0.10)
    out: list[tuple[int, int]] = []
    for _ in range(count):
        r = float(rng.random())
        if r < hard_fraction:
            if frontier_focus:
                if is_np:
                    d = int(rng.choice(hard_depths, p=hard_probs))
                else:
                    d = rng.choices(hard_depths, weights=hard_probs, k=1)[0]
            else:
                d = int(rng.integers(7, 12)) if is_np else rng.randint(7, 11)
        else:
            d = int(rng.integers(1, 7)) if is_np else rng.randint(1, 6)
        pool = buckets[d]
        idx_pos = int(rng.integers(0, pool.size)) if is_np else rng.randrange(pool.size)
        g = int(rng.integers(0, NUM_CUBE_ROTATIONS)) if is_np else rng.randrange(NUM_CUBE_ROTATIONS)
        out.append((int(pool[idx_pos]), g))
    return out


def compute_shannon_entropy(probs: list[tuple[int, float]] | list[float] | np.ndarray) -> float:
    if isinstance(probs, list) and probs and isinstance(probs[0], tuple):
        vals = [float(p) for _, p in probs if p > 0.0]
    else:
        vals = [float(p) for p in probs if float(p) > 0.0]
    return float(-sum(p * math.log(p) for p in vals))


def verify_2x2_oracle_sanity(cache_dir: str | Path | None = None) -> dict[str, Any]:
    dist = build_or_load_2x2_bfs_table(cache_dir=cache_dir)
    geom = _get_2x2_geometry()
    moves = geom["moves"]
    solved = list(geom["solved"])
    # Verify Phi_g(solved) == solved & T(Phi_g(s), g(a)) == Phi_g(T(s, a))
    probe = list(solved)
    for a in (0, 7, 14):
        probe = [probe[i] for i in moves[a]]
    for g in range(NUM_CUBE_ROTATIONS):
        if phi_g_stickers(solved, g) != solved:
            raise AssertionError(f"Phi_{g}(solved) != solved")
        p_rot = phi_g_stickers(probe, g)
        for a in range(18):
            ga = phi_g_action(g, a)
            lhs = [p_rot[i] for i in moves[ga]]
            rhs = phi_g_stickers([probe[i] for i in moves[a]], g)
            if lhs != rhs:
                raise AssertionError(f"Equivariance failed for g={g}, a={a}")
            inv_a = rubik_inverse_action(a)
            inv_ga = rubik_inverse_action(ga)
            if phi_g_action(g, inv_a) != inv_ga:
                raise AssertionError(f"Inverse equivariance failed for g={g}, a={a}")

    # Verify RubikEnv(2) path replay on sample states across all depths 1..11
    rng = random.Random(2026)
    for d in range(1, 12):
        buckets = _depth_index_buckets(
            str(((Path(cache_dir) if cache_dir is not None else Path(os.environ.get("TS_CACHE_DIR", "/tmp/ts17_cube_cache"))) / "rubik2x2_bfs_dist.npy").resolve())
        )
        coord = int(buckets[d][rng.randrange(buckets[d].size)])
        g = rng.randrange(NUM_CUBE_ROTATIONS)
        info = query_canonical_coord_with_rotation(coord, g, dist)
        env = RubikEnv(2, info["stickers"])
        for act in info["path"]:
            env.step(act)
        if not env.is_solved or len(info["path"]) != d:
            raise AssertionError(f"Path replay failed at depth {d}")
    return {"total_states": int(dist.shape[0]), "max_depth": int(dist.max()), "oeis_verified": True}

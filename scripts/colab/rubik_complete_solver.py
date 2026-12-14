from __future__ import annotations

import os
import pickle
import random
import time
from collections import deque
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np


def _rubik_rotated(vec: tuple[int, int, int], axis: int) -> tuple[int, int, int]:
    res = list(vec)
    first = (axis + 1) % 3
    second = (axis + 2) % 3
    res[first] = -vec[second]
    res[second] = vec[first]
    return (res[0], res[1], res[2])


@lru_cache(maxsize=8)
def build_unified_rubik_spec(
    size: int,
) -> tuple[
    list[tuple[tuple[int, int, int], tuple[int, int, int]]],
    dict[tuple[tuple[int, int, int], tuple[int, int, int]], int],
    dict[int, list[int]],
    list[int],
    list[int],
]:
    coords_range = [-(size - 1) + 2 * i for i in range(size)]
    stickers: list[tuple[tuple[int, int, int], tuple[int, int, int]]] = []
    face_ids: list[int] = []
    for face in range(6):
        axis = face // 2
        sign = 1 if face % 2 == 0 else -1
        for a in coords_range:
            for b in coords_range:
                pos = [0, 0, 0]
                pos[axis] = sign * (size - 1)
                pos[(axis + 1) % 3] = a
                pos[(axis + 2) % 3] = b
                normal = [0, 0, 0]
                normal[axis] = sign
                stickers.append((tuple(pos), tuple(normal)))
                face_ids.append(face + 1)

    st_idx = {st: i for i, st in enumerate(stickers)}
    n = len(stickers)
    moves: dict[int, list[int]] = {}
    valid_actions: list[int] = []

    slice_depths = [0] if size <= 3 else list(range((size + 1) // 2))

    for depth in slice_depths:
        is_mid = (size % 2 == 1) and (size >= 5) and (depth == size // 2)
        for face in range(6):
            if is_mid and face % 2 == 1:
                continue
            axis = face // 2
            sign = 1 if face % 2 == 0 else -1
            target_coord = 0 if is_mid else sign * (size - 1 - 2 * depth)
            q = list(range(n))
            for idx, (pos, norm) in enumerate(stickers):
                if pos[axis] == target_coord:
                    moved = (_rubik_rotated(pos, axis), _rubik_rotated(norm, axis))
                    dest = st_idx[moved]
                    q[dest] = idx
            h = [q[q[i]] for i in range(n)]
            t3 = [q[h[i]] for i in range(n)]
            base = depth * 18 + face * 3
            moves[base + 0] = q
            moves[base + 1] = h
            moves[base + 2] = t3
            valid_actions.extend([base + 0, base + 1, base + 2])
    return stickers, st_idx, moves, face_ids, valid_actions


def unified_inverse_action(action: int) -> int:
    slice_base = (action // 18) * 18
    rem = action % 18
    face = rem // 3
    turn = rem % 3
    return slice_base + face * 3 + (2 - turn)


def _apply_seq_tuple(state: tuple[int, ...], seq: list[int] | tuple[int, ...], moves: dict[int, list[int]]) -> tuple[int, ...]:
    cur = state
    for a in seq:
        p = moves[a]
        cur = tuple(cur[i] for i in p)
    return cur


def _compose_perm(seq: list[int] | tuple[int, ...], moves: dict[int, list[int]], n: int) -> tuple[int, ...]:
    p = tuple(range(n))
    for a in seq:
        ma = moves[a]
        p = tuple(p[i] for i in ma)
    return p


def _normalize_unified_moves(seq: list[int], size: int) -> list[int]:
    if not seq:
        return []
    cur = list(seq)
    changed = True
    while changed:
        changed = False
        out: list[int] = []
        i = 0
        while i < len(cur):
            axis = (cur[i] % 18) // 6
            # Group contiguous commuting same-axis moves
            j = i
            # key: (depth, face) -> net turns mod 4
            turns: dict[tuple[int, int], int] = {}
            while j < len(cur) and ((cur[j] % 18) // 6) == axis:
                a = cur[j]
                depth = a // 18
                face = (a % 18) // 3
                is_mid = (size % 2 == 1) and (size >= 5) and (depth == size // 2)
                if is_mid and face % 2 == 1:
                    face -= 1
                    t = (3 - (a % 3)) % 4
                else:
                    t = (a % 3) + 1
                key = (depth, face)
                turns[key] = (turns.get(key, 0) + t) % 4
                j += 1
            emitted: list[int] = []
            for key in sorted(turns.keys()):
                t = turns[key]
                if t != 0:
                    depth, face = key
                    emitted.append(depth * 18 + face * 3 + (t - 1))
            if len(emitted) != (j - i) or emitted != cur[i:j]:
                changed = True
            out.extend(emitted)
            i = j
        cur = out
    return cur


@lru_cache(maxsize=4)
def _singmaster_map(size: int) -> dict[str, list[int]]:
    # Map Singmaster notation (R, L, U, D, F, B, Rw, Lw, Uw, Dw, Fw, Bw, M, E, S)
    # to exact unified action sequences by checking physical CW rotation around each face normal!
    stickers, st_idx, moves, _, _ = build_unified_rubik_spec(size)
    face_map = {"R": 0, "L": 1, "U": 2, "D": 3, "F": 4, "B": 5}
    # Standard right-handed CW vectors: looking at +face, CW sends v1 -> v2
    cw_check = {
        0: ((0, 1, 0), (0, 0, -1)),   # R (+X): +Y -> -Z
        1: ((0, 1, 0), (0, 0, 1)),    # L (-X): +Y -> +Z
        2: ((0, 0, 1), (-1, 0, 0)),   # U (+Y): +Z -> -X
        3: ((0, 0, 1), (1, 0, 0)),    # D (-Y): +Z -> +X
        4: ((0, 1, 0), (1, 0, 0)),    # F (+Z): +Y -> +X
        5: ((0, 1, 0), (-1, 0, 0)),   # B (-Z): +Y -> -X
    }
    out: dict[str, list[int]] = {}
    coord = size - 1
    for name, f in face_map.items():
        axis = f // 2
        sign = 1 if f % 2 == 0 else -1
        v1, v2 = cw_check[f]
        idx_src = next(
            i for i, (pos, norm) in enumerate(stickers)
            if pos[axis] == sign * coord and norm == v1
        )
        cw_turn = None
        for t in (0, 2):
            act = f * 3 + t
            dst = moves[act].index(idx_src)
            if stickers[dst][1] == v2:
                cw_turn = t
                break
        assert cw_turn is not None, f"Failed CW turn check for {name}"
        ccw_turn = 2 - cw_turn
        out[name] = [f * 3 + cw_turn]
        out[name + "2"] = [f * 3 + 1]
        out[name + "'"] = [f * 3 + ccw_turn]
        if size >= 4:
            # Wide Rw = outer R + inner slice R
            base_in = 18 + f * 3
            out[name + "w"] = [f * 3 + cw_turn, base_in + cw_turn]
            out[name + "w2"] = [f * 3 + 1, base_in + 1]
            out[name + "w'"] = [f * 3 + ccw_turn, base_in + ccw_turn]
            # Inner slice only: 2R / r
            out["2" + name] = [base_in + cw_turn]
            out["2" + name + "2"] = [base_in + 1]
            out["2" + name + "'"] = [base_in + ccw_turn]
    return out


def _parse_obtm(text: str, size: int) -> list[int]:
    m = _singmaster_map(size)
    seq: list[int] = []
    for tok in text.split():
        seq.extend(m[tok])
    return seq


# ==============================================================================
# 1. COMPLETE 2x2 OPTIMAL SOLVER (<= 14 moves: <=3 DLB align + <=11 optimal 9-move)
# ==============================================================================

@lru_cache(maxsize=1)
def _build_2x2_tables() -> dict[str, Any]:
    stickers, st_idx, moves, face_ids, _ = build_unified_rubik_spec(2)
    solved = tuple(face_ids)
    # Fixed corner is (-1, -1, -1) with faces (1, 3, 5) -> colors (2, 4, 6)
    dlb_indices = (
        st_idx[((-1, -1, -1), (0, -1, 0))],  # Y = -1 -> color 4
        st_idx[((-1, -1, -1), (-1, 0, 0))],  # X = -1 -> color 2
        st_idx[((-1, -1, -1), (0, 0, -1))],  # Z = -1 -> color 6
    )
    dlb_target = (4, 2, 6)

    # Other 7 corners in fixed order
    corners: list[tuple[int, int, int]] = []
    for sx in (1, -1):
        for sy in (1, -1):
            for sz in (1, -1):
                if sx == -1 and sy == -1 and sz == -1:
                    continue
                sY = st_idx[((sx, sy, sz), (0, sy, 0))]
                sX = st_idx[((sx, sy, sz), (sx, 0, 0))]
                sZ = st_idx[((sx, sy, sz), (0, 0, sz))]
                corners.append((sY, sZ, sX) if (sx * sy * sz == 1) else (sY, sX, sZ))

    # Map normalized corner colors -> corner id 0..6
    sig_to_id: dict[tuple[int, int, int], int] = {}
    for cid, (i0, i1, i2) in enumerate(corners):
        sig_to_id[(solved[i0], solved[i1], solved[i2])] = cid

    def state_coord22(st: tuple[int, ...]) -> int | None:
        if (st[dlb_indices[0]], st[dlb_indices[1]], st[dlb_indices[2]]) != dlb_target:
            return None
        perm = [0] * 7
        ori = [0] * 7
        for pos, (i0, i1, i2) in enumerate(corners):
            c0, c1, c2 = st[i0], st[i1], st[i2]
            if c0 in (3, 4):
                o = 0
                sig = (c0, c1, c2)
            elif c1 in (3, 4):
                o = 1
                sig = (c1, c2, c0)
            elif c2 in (3, 4):
                o = 2
                sig = (c2, c0, c1)
            else:
                return None
            cid = sig_to_id.get(sig)
            if cid is None:
                return None
            perm[pos] = cid
            ori[pos] = o
        p_idx = 0
        for i in range(7):
            smaller = 0
            pi = perm[i]
            for j in range(i + 1, 7):
                if perm[j] < pi:
                    smaller += 1
            p_idx = p_idx * (7 - i) + smaller
        o_idx = 0
        for i in range(6):
            o_idx = o_idx * 3 + ori[i]
        return p_idx * 729 + o_idx

    # 9 canonical moves preserving DLB: faces 0 (+X), 2 (+Y), 4 (+Z) -> actions 0,1,2, 6,7,8, 12,13,14
    nine_moves = [0, 1, 2, 6, 7, 8, 12, 13, 14]
    # Build 6-ply backward table over 9 moves
    # Wait: 1 + 9 + 54 + 324 + 1944 + 11664 + 69984 = ~83k entries, builds in < 0.4s
    root_coord = state_coord22(solved)
    assert root_coord is not None
    back_table: dict[int, tuple[int, int]] = {root_coord: (0, -1)}
    frontier: list[tuple[tuple[int, ...], int]] = [(solved, -1)]
    for depth in range(6):
        nxt: list[tuple[tuple[int, ...], int]] = []
        for st, last_face in frontier:
            for a in nine_moves:
                f = a // 3
                if f == last_face:
                    continue
                p = moves[a]
                nst = tuple(st[i] for i in p)
                c = state_coord22(nst)
                if c is not None and c not in back_table:
                    back_table[c] = (depth + 1, unified_inverse_action(a))
                    if depth < 5:
                        nxt.append((nst, f))
        frontier = nxt

    # Build small BFS over all 18 moves for putting DLB corner into place (24 corner states -> depth <= 3)
    # Represent DLB corner state by where (4,2,6) is located: just track which 3 indices in `stickers` hold (4, 2, 6)!
    # Actually just BFS on all 24 permutations of DLB sticker indices is tiny: at most 24 distinct (idx_4, idx_2, idx_6)!
    def dlb_sig(st: tuple[int, ...]) -> tuple[int, int, int]:
        # Wait: find the corner where the unique (4,2,6) corner sits!
        # Or simpler: find all indices with color 4, 2, 6? No, there are 4 stickers of each color!
        # Wait: in a valid cube, exact corner piece (4, 2, 6) appears at ONE corner!
        for sx in (1, -1):
            for sy in (1, -1):
                for sz in (1, -1):
                    iy = st_idx[((sx, sy, sz), (0, sy, 0))]
                    ix = st_idx[((sx, sy, sz), (sx, 0, 0))]
                    iz = st_idx[((sx, sy, sz), (0, 0, sz))]
                    cols = (st[iy], st[ix], st[iz])
                    if set(cols) == {4, 2, 6}:
                        return (iy, ix, iz) if cols == (4, 2, 6) else (
                            (iy, ix, iz) if False else (
                                (iy if st[iy] == 4 else (ix if st[ix] == 4 else iz)),
                                (iy if st[iy] == 2 else (ix if st[ix] == 2 else iz)),
                                (iy if st[iy] == 6 else (ix if st[ix] == 6 else iz)),
                            )
                        )
        raise ValueError("Invalid 2x2 cube colors")

    dlb_bfs_paths: dict[tuple[int, int, int], list[int]] = {dlb_indices: []}
    dq = deque([(solved, [])])
    while dq:
        st_cur, path_cur = dq.popleft()
        if len(path_cur) >= 4:
            continue
        for a in range(18):
            if path_cur and (a // 3) == (path_cur[-1] // 3):
                continue
            p = moves[a]
            nst = tuple(st_cur[i] for i in p)
            sig = dlb_sig(nst)
            if sig not in dlb_bfs_paths:
                dlb_bfs_paths[sig] = [unified_inverse_action(x) for x in reversed(path_cur + [a])]
                dq.append((nst, path_cur + [a]))
                if len(dlb_bfs_paths) == 24:
                    break
        if len(dlb_bfs_paths) == 24:
            break

    return {
        "solved": solved,
        "moves": moves,
        "nine_moves": nine_moves,
        "state_coord22": state_coord22,
        "back_table": back_table,
        "dlb_sig": dlb_sig,
        "dlb_bfs_paths": dlb_bfs_paths,
    }


def solve_rubik_2x2_complete(stickers: list[int] | tuple[int, ...]) -> list[int]:
    tbl = _build_2x2_tables()
    moves = tbl["moves"]
    st = tuple(stickers)
    if st == tbl["solved"]:
        return []

    sig = tbl["dlb_sig"](st)
    prefix = list(tbl["dlb_bfs_paths"][sig])
    st_aligned = _apply_seq_tuple(st, prefix, moves)

    state_coord22 = tbl["state_coord22"]
    back_table = tbl["back_table"]
    nine_moves = tbl["nine_moves"]

    def follow_back(cur_st: tuple[int, ...]) -> list[int]:
        out: list[int] = []
        s = cur_st
        while s != tbl["solved"]:
            c = state_coord22(s)
            assert c is not None and c in back_table
            _, ba = back_table[c]
            assert ba >= 0
            out.append(ba)
            p = moves[ba]
            s = tuple(s[i] for i in p)
        return out

    c0 = state_coord22(st_aligned)
    assert c0 is not None
    if c0 in back_table:
        return _normalize_unified_moves(prefix + follow_back(st_aligned), 2)

    # Forward IDDFS up to depth 5 into 6-ply backward table (covers ALL <=11 states!)
    def dfs(cur_st: tuple[int, ...], rem: int, last_face: int, path: list[int]) -> list[int] | None:
        if rem == 0:
            c = state_coord22(cur_st)
            if c is not None and c in back_table:
                return path + follow_back(cur_st)
            return None
        for a in nine_moves:
            f = a // 3
            if f == last_face:
                continue
            p = moves[a]
            nst = tuple(cur_st[i] for i in p)
            res = dfs(nst, rem - 1, f, path + [a])
            if res is not None:
                return res
        return None

    for d in range(1, 6):
        hit = dfs(st_aligned, d, -1, [])
        if hit is not None:
            return _normalize_unified_moves(prefix + hit, 2)
    raise RuntimeError("2x2 solver failed to find solution within God's number 11")


# ==============================================================================
# 2. COMPLETE 3x3 TWO-PHASE KOCIEMBA SOLVER (G0 -> G1 -> solved, <= 22 moves)
# ==============================================================================

_CORNER_POS = (
    (1, 1, 1),    # URF
    (-1, 1, 1),   # UFL
    (-1, 1, -1),  # ULB
    (1, 1, -1),   # UBR
    (1, -1, 1),   # DFR
    (-1, -1, 1),  # DLF
    (-1, -1, -1), # DBL
    (1, -1, -1),  # DRB
)

_EDGE_POS_PRIMARY = (
    ((1, 1, 0), (0, 1, 0), (1, 0, 0)),    # UR
    ((0, 1, 1), (0, 1, 0), (0, 0, 1)),    # UF
    ((-1, 1, 0), (0, 1, 0), (-1, 0, 0)),  # UL
    ((0, 1, -1), (0, 1, 0), (0, 0, -1)),  # UB
    ((1, -1, 0), (0, -1, 0), (1, 0, 0)),  # DR
    ((0, -1, 1), (0, -1, 0), (0, 0, 1)),  # DF
    ((-1, -1, 0), (0, -1, 0), (-1, 0, 0)),# DL
    ((0, -1, -1), (0, -1, 0), (0, 0, -1)),# DB
    ((1, 0, 1), (0, 0, 1), (1, 0, 0)),    # FR
    ((-1, 0, 1), (0, 0, 1), (-1, 0, 0)),  # FL
    ((-1, 0, -1), (0, 0, -1), (-1, 0, 0)),# BL
    ((1, 0, -1), (0, 0, -1), (1, 0, 0)),  # BR
)


def _comb(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    num = 1
    den = 1
    for i in range(1, k + 1):
        num *= n - i + 1
        den *= i
    return num // den


def _encode_slice(ep: list[int] | tuple[int, ...]) -> int:
    # Bijection 0..494 where solved (8,9,10,11 at positions 8..11) -> 0
    idx = 0
    k = 0
    for pos in range(11, -1, -1):
        if ep[pos] >= 8:
            k += 1
        elif k < 4:
            idx += _comb(pos, 3 - k)
    return idx


def _decode_slice(idx: int) -> list[int]:
    val = idx
    ep = [-1] * 12
    k = 0
    other = 0
    for pos in range(11, -1, -1):
        c = _comb(pos, 3 - k) if k < 4 else 0
        if k < 4 and val >= c:
            val -= c
            ep[pos] = -2
        elif k < 4:
            ep[pos] = 11 - k
            k += 1
        else:
            ep[pos] = -2
    for pos in range(12):
        if ep[pos] == -2:
            ep[pos] = other
            other += 1
    return ep


def _encode_perm_k(arr: list[int] | tuple[int, ...], n: int) -> int:
    idx = 0
    for i in range(n):
        smaller = 0
        ai = arr[i]
        for j in range(i + 1, n):
            if arr[j] < ai:
                smaller += 1
        idx = idx * (n - i) + smaller
    return idx


def _decode_perm_k(idx: int, n: int) -> list[int]:
    rem = idx
    digits = [0] * n
    for i in range(n - 1, -1, -1):
        base = n - i
        digits[i] = rem % base
        rem //= base
    avail = list(range(n))
    out = [0] * n
    for i in range(n):
        out[i] = avail.pop(digits[i])
    return out


def _compose_cubie(
    a: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]],
    b: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]],
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    acp, aco, aep, aeo = a
    bcp, bco, bep, beo = b
    cp = tuple(acp[bcp[i]] for i in range(8))
    co = tuple((aco[bcp[i]] + bco[i]) % 3 for i in range(8))
    ep = tuple(aep[bep[i]] for i in range(12))
    eo = tuple((aeo[bep[i]] ^ beo[i]) for i in range(12))
    return cp, co, ep, eo


@lru_cache(maxsize=1)
def _build_3x3_kociemba_tables() -> dict[str, Any]:
    t0 = time.perf_counter()
    stickers, st_idx, moves, face_ids, _ = build_unified_rubik_spec(3)
    solved = tuple(face_ids)

    corner_slots: list[tuple[int, int, int]] = []
    for sx, sy, sz in _CORNER_POS:
        px, py, pz = sx * 2, sy * 2, sz * 2
        sY = st_idx[((px, py, pz), (0, sy, 0))]
        sX = st_idx[((px, py, pz), (sx, 0, 0))]
        sZ = st_idx[((px, py, pz), (0, 0, sz))]
        corner_slots.append((sY, sZ, sX) if (sx * sy * sz == 1) else (sY, sX, sZ))

    edge_slots: list[tuple[int, int]] = []
    for pos_u, n0, n1 in _EDGE_POS_PRIMARY:
        p = (pos_u[0] * 2, pos_u[1] * 2, pos_u[2] * 2)
        edge_slots.append((st_idx[(p, n0)], st_idx[(p, n1)]))

    corner_sig = {(solved[a], solved[b], solved[c]): i for i, (a, b, c) in enumerate(corner_slots)}
    edge_sig = {(solved[a], solved[b]): i for i, (a, b) in enumerate(edge_slots)}

    def extract_cubie(st: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        cp = [0] * 8
        co = [0] * 8
        for pos, (i0, i1, i2) in enumerate(corner_slots):
            c0, c1, c2 = st[i0], st[i1], st[i2]
            if c0 in (3, 4):
                o, sig = 0, (c0, c1, c2)
            elif c1 in (3, 4):
                o, sig = 1, (c1, c2, c0)
            elif c2 in (3, 4):
                o, sig = 2, (c2, c0, c1)
            else:
                raise ValueError("Invalid corner orientation")
            cp[pos] = corner_sig[sig]
            co[pos] = o
        ep = [0] * 12
        eo = [0] * 12
        for pos, (i0, i1) in enumerate(edge_slots):
            c0, c1 = st[i0], st[i1]
            if (c0, c1) in edge_sig:
                ep[pos] = edge_sig[(c0, c1)]
                eo[pos] = 0
            elif (c1, c0) in edge_sig:
                ep[pos] = edge_sig[(c1, c0)]
                eo[pos] = 1
            else:
                raise ValueError(f"Invalid edge {(c0, c1)} at pos {pos}")
        return tuple(cp), tuple(co), tuple(ep), tuple(eo)

    move_cubies = [extract_cubie(tuple(solved[i] for i in moves[m])) for m in range(18)]

    cache_dir = Path(os.environ.get("TS_CACHE_DIR", "/tmp/ts17_cube_cache"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "kociemba_3x3_v1.npz"

    g1_moves = [6, 7, 8, 9, 10, 11, 1, 4, 13, 16]

    if cache_path.exists():
        data = np.load(str(cache_path))
        tbl = {k: data[k] for k in data.files}
        tbl["extract_cubie"] = extract_cubie
        tbl["solved"] = solved
        tbl["moves"] = moves
        tbl["g1_moves"] = g1_moves
        tbl["move_cubies"] = move_cubies
        return tbl

    # Move tables: twistMove (2187, 18), flipMove (2048, 18), sliceMove (495, 18)
    twist_move = np.zeros((2187, 18), dtype=np.int16)
    for tw in range(2187):
        co = [0] * 8
        rem = tw
        s = 0
        for i in range(6, -1, -1):
            co[i] = rem % 3
            s += co[i]
            rem //= 3
        co[7] = (3 - (s % 3)) % 3
        c0 = (tuple(range(8)), tuple(co), tuple(range(12)), (0,) * 12)
        for m in range(18):
            _, nco, _, _ = _compose_cubie(c0, move_cubies[m])
            v = 0
            for i in range(7):
                v = v * 3 + nco[i]
            twist_move[tw, m] = v

    flip_move = np.zeros((2048, 18), dtype=np.int16)
    for fl in range(2048):
        eo = [0] * 12
        rem = fl
        s = 0
        for i in range(10, -1, -1):
            eo[i] = rem & 1
            s ^= eo[i]
            rem >>= 1
        eo[11] = s
        c0 = (tuple(range(8)), (0,) * 8, tuple(range(12)), tuple(eo))
        for m in range(18):
            _, _, _, neo = _compose_cubie(c0, move_cubies[m])
            v = 0
            for i in range(11):
                v = (v << 1) | neo[i]
            flip_move[fl, m] = v

    slice_move = np.zeros((495, 18), dtype=np.int16)
    for sl in range(495):
        ep = _decode_slice(sl)
        c0 = (tuple(range(8)), (0,) * 8, tuple(ep), (0,) * 12)
        for m in range(18):
            _, _, nep, _ = _compose_cubie(c0, move_cubies[m])
            slice_move[sl, m] = _encode_slice(nep)

    # Phase 2 move tables: cpMove (40320, 10), udEdgesMove (40320, 10), spMove (24, 10)
    cp_move = np.zeros((40320, 10), dtype=np.int32)
    for cp_i in range(40320):
        cp = _decode_perm_k(cp_i, 8)
        c0 = (tuple(cp), (0,) * 8, tuple(range(12)), (0,) * 12)
        for j, m in enumerate(g1_moves):
            ncp, _, _, _ = _compose_cubie(c0, move_cubies[m])
            cp_move[cp_i, j] = _encode_perm_k(ncp, 8)

    ud_edges_move = np.zeros((40320, 10), dtype=np.int32)
    for ud_i in range(40320):
        ud = _decode_perm_k(ud_i, 8)
        ep = tuple(ud + [8, 9, 10, 11])
        c0 = (tuple(range(8)), (0,) * 8, ep, (0,) * 12)
        for j, m in enumerate(g1_moves):
            _, _, nep, _ = _compose_cubie(c0, move_cubies[m])
            ud_edges_move[ud_i, j] = _encode_perm_k(nep[:8], 8)

    sp_move = np.zeros((24, 10), dtype=np.int8)
    for sp_i in range(24):
        sp = [x + 8 for x in _decode_perm_k(sp_i, 4)]
        ep = tuple(list(range(8)) + sp)
        c0 = (tuple(range(8)), (0,) * 8, ep, (0,) * 12)
        for j, m in enumerate(g1_moves):
            _, _, nep, _ = _compose_cubie(c0, move_cubies[m])
            sp_move[sp_i, j] = _encode_perm_k([x - 8 for x in nep[8:12]], 4)

    # Fast vectorized NumPy BFS for pruning tables!
    def bfs_prune_pair(move_a: np.ndarray, move_b: np.ndarray, n_a: int, n_b: int, n_moves: int) -> np.ndarray:
        dist = np.full(n_a * n_b, 255, dtype=np.uint8)
        dist[0] = 0
        frontier = np.array([0], dtype=np.int32)
        depth = 0
        while frontier.size > 0:
            a_idx = frontier // n_b
            b_idx = frontier % n_b
            nxt_list = []
            for m in range(n_moves):
                na = move_a[a_idx, m].astype(np.int32)
                nb = move_b[b_idx, m].astype(np.int32)
                nc = na * n_b + nb
                unseen = dist[nc] == 255
                if np.any(unseen):
                    hits = np.unique(nc[unseen])
                    dist[hits] = depth + 1
                    nxt_list.append(hits)
            frontier = np.unique(np.concatenate(nxt_list)) if nxt_list else np.empty(0, dtype=np.int32)
            depth += 1
        return dist

    twist_slice_prune = bfs_prune_pair(twist_move, slice_move, 2187, 495, 18)
    flip_slice_prune = bfs_prune_pair(flip_move, slice_move, 2048, 495, 18)
    cp_sp_prune = bfs_prune_pair(cp_move, sp_move, 40320, 24, 10)
    ud_sp_prune = bfs_prune_pair(ud_edges_move, sp_move, 40320, 24, 10)

    np.savez(
        str(cache_path),
        twist_move=twist_move,
        flip_move=flip_move,
        slice_move=slice_move,
        cp_move=cp_move,
        ud_edges_move=ud_edges_move,
        sp_move=sp_move,
        twist_slice_prune=twist_slice_prune,
        flip_slice_prune=flip_slice_prune,
        cp_sp_prune=cp_sp_prune,
        ud_sp_prune=ud_sp_prune,
    )
    print(f"[rubik_3x3] Built & cached Kociemba tables in {time.perf_counter()-t0:.2f}s", flush=True)
    return {
        "twist_move": twist_move,
        "flip_move": flip_move,
        "slice_move": slice_move,
        "cp_move": cp_move,
        "ud_edges_move": ud_edges_move,
        "sp_move": sp_move,
        "twist_slice_prune": twist_slice_prune,
        "flip_slice_prune": flip_slice_prune,
        "cp_sp_prune": cp_sp_prune,
        "ud_sp_prune": ud_sp_prune,
        "extract_cubie": extract_cubie,
        "solved": solved,
        "moves": moves,
        "g1_moves": g1_moves,
        "move_cubies": move_cubies,
    }


def _is_canonical_3x3(action: int, prev: int) -> bool:
    if prev < 0:
        return True
    f = action // 3
    pf = prev // 3
    if f == pf:
        return False
    # Same axis opposite face canonical ordering: allow only even before odd -> skip f < pf on same axis
    if (f // 2) == (pf // 2) and f < pf:
        return False
    return True


def solve_rubik_3x3_complete(
    stickers: list[int] | tuple[int, ...],
    target_length: int = 21,
    max_nodes: int = 400_000,
) -> list[int]:
    tbl = _build_3x3_kociemba_tables()
    st = tuple(stickers)
    if st == tbl["solved"]:
        return []
    cubie0 = tbl["extract_cubie"](st)
    cp0, co0, ep0, eo0 = cubie0

    tw0 = 0
    for i in range(7):
        tw0 = tw0 * 3 + co0[i]
    fl0 = 0
    for i in range(11):
        fl0 = (fl0 << 1) | eo0[i]
    sl0 = _encode_slice(ep0)

    tw_m = tbl["twist_move"].tolist()
    fl_m = tbl["flip_move"].tolist()
    sl_m = tbl["slice_move"].tolist()
    tw_sl_p = tbl["twist_slice_prune"].tolist()
    fl_sl_p = tbl["flip_slice_prune"].tolist()

    cp_m = tbl["cp_move"].tolist()
    ud_m = tbl["ud_edges_move"].tolist()
    sp_m = tbl["sp_move"].tolist()
    cp_sp_p = tbl["cp_sp_prune"].tolist()
    ud_sp_p = tbl["ud_sp_prune"].tolist()
    g1_moves = tbl["g1_moves"]
    move_cubies = tbl["move_cubies"]

    h1 = max(tw_sl_p[tw0 * 495 + sl0], fl_sl_p[fl0 * 495 + sl0])
    best_moves: list[int] | None = None
    path1: list[int] = []
    path2: list[int] = []
    nodes = 0

    def phase2(cp: int, ud: int, sp: int, rem: int, prev: int) -> bool:
        nonlocal nodes
        nodes += 1
        h2 = max(cp_sp_p[cp * 24 + sp], ud_sp_p[ud * 24 + sp])
        if h2 > rem:
            return False
        if h2 == 0:
            return True
        cp_row = cp_m[cp]
        ud_row = ud_m[ud]
        sp_row = sp_m[sp]
        for j, m in enumerate(g1_moves):
            if not _is_canonical_3x3(m, prev):
                continue
            path2.append(m)
            if phase2(cp_row[j], ud_row[j], sp_row[j], rem - 1, m):
                return True
            path2.pop()
        return False

    def try_phase2() -> bool:
        nonlocal best_moves
        c = cubie0
        for m in path1:
            c = _compose_cubie(c, move_cubies[m])
        c_cp = _encode_perm_k(c[0], 8)
        c_ud = _encode_perm_k(c[2][:8], 8)
        c_sp = _encode_perm_k([x - 8 for x in c[2][8:12]], 4)
        h2 = max(cp_sp_p[c_cp * 24 + c_sp], ud_sp_p[c_ud * 24 + c_sp])
        max_tot = min(22, (len(best_moves) - 1) if best_moves is not None else 22)
        lim2 = max_tot - len(path1)
        if h2 > lim2:
            return False
        prev = path1[-1] if path1 else -1
        for d2 in range(h2, lim2 + 1):
            path2.clear()
            if phase2(c_cp, c_ud, c_sp, d2, prev):
                best_moves = list(path1) + list(path2)
                return True
        return False

    def phase1(tw: int, fl: int, sl: int, rem: int, prev: int) -> bool:
        nonlocal nodes
        nodes += 1
        if best_moves is not None and nodes > max_nodes:
            return True
        h = max(tw_sl_p[tw * 495 + sl], fl_sl_p[fl * 495 + sl])
        if h > rem:
            return False
        if rem == 0:
            if tw == 0 and fl == 0 and sl == 0:
                if try_phase2() and best_moves is not None and len(best_moves) <= target_length:
                    return True
            return False
        tw_row = tw_m[tw]
        fl_row = fl_m[fl]
        sl_row = sl_m[sl]
        for m in range(18):
            if not _is_canonical_3x3(m, prev):
                continue
            path1.append(m)
            hit = phase1(tw_row[m], fl_row[m], sl_row[m], rem - 1, m)
            path1.pop()
            if hit:
                return True
        return False

    for d1 in range(h1, 13):
        if best_moves is not None and d1 >= len(best_moves):
            break
        path1.clear()
        if phase1(tw0, fl0, sl0, d1, -1):
            break
    if best_moves is None:
        raise RuntimeError("3x3 Kociemba solver failed")
    return _normalize_unified_moves(best_moves, 3)


# ==============================================================================
# 3. COMPLETE 4x4 REDUCTION + PARITY + 3x3 SOLVER
# ==============================================================================

@lru_cache(maxsize=1)
def _build_4x4_tables() -> dict[str, Any]:
    t0 = time.perf_counter()
    stickers, st_idx, moves, face_ids, _ = build_unified_rubik_spec(4)
    solved = tuple(face_ids)
    n_st = len(stickers)  # 96

    # Center indices (4 per face)
    center_indices: list[list[int]] = [[] for _ in range(6)]
    for i, (pos, norm) in enumerate(stickers):
        for f in range(6):
            axis = f // 2
            sign = 1 if f % 2 == 0 else -1
            if norm[axis] == sign and pos[axis] == sign * 3:
                other = [abs(pos[a]) for a in range(3) if a != axis]
                if other == [1, 1]:
                    center_indices[f].append(i)

    # 12 edges, each with two wing pairs ((idx_a0, idx_a1), (idx_b0, idx_b1))
    edges: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for free_ax in range(3):
        a1 = (free_ax + 1) % 3
        a2 = (free_ax + 2) % 3
        for s1 in (1, -1):
            for s2 in (1, -1):
                wings = []
                for t in (-1, 1):
                    p1 = [0, 0, 0]
                    p1[a1] = s1 * 3
                    p1[a2] = s2 * 3
                    p1[free_ax] = t
                    n1 = [0, 0, 0]
                    n1[a1] = s1
                    n2 = [0, 0, 0]
                    n2[a2] = s2
                    wings.append((st_idx[(tuple(p1), tuple(n1))], st_idx[(tuple(p1), tuple(n2))]))
                edges.append((wings[0], wings[1]))

    # Lift 4x4 -> 3x3 sticker map (each 3x3 sticker mapped to corresponding corner/edge on 4x4)
    stickers3, _, _, _, _ = build_unified_rubik_spec(3)
    map3to4: list[int] = []
    for pos3, norm3 in stickers3:
        ax = next(k for k in range(3) if norm3[k] != 0)
        p4 = [0, 0, 0]
        for a in range(3):
            if a == ax:
                p4[a] = (pos3[a] // 2) * 3
            elif pos3[a] == 0:
                p4[a] = 1
            else:
                p4[a] = (pos3[a] // 2) * 3
        map3to4.append(st_idx[(tuple(p4), norm3)])

    outer_moves = list(range(18))
    wide_moves = list(range(18, 36))
    orders = [
        [(2, []), (3, [2]), (4, [2, 3]), (0, [2, 3, 4]), (5, [2, 3, 4, 0])],
        [(0, []), (1, [0]), (2, [0, 1]), (4, [0, 1, 2]), (3, [0, 1, 2, 4])],
    ]

    def count_c(st: tuple[int, ...], f: int) -> int:
        col = f + 1
        return sum(1 for idx in center_indices[f] if st[idx] == col)

    all_c = [i for sub in center_indices for i in sub]
    center_macros_by_order: list[list[list[tuple[list[int], tuple[int, ...]]]]] = []
    for ord_list in orders:
        ord_macros = []
        for target_f, preserved in ord_list:
            seen_c: dict[tuple[int, ...], list[int]] = {}

            def add_c(seq: list[int]) -> None:
                res = _apply_seq_tuple(solved, seq, moves)
                for pf in preserved:
                    if count_c(res, pf) != 4:
                        return
                if count_c(res, target_f) >= 4:
                    return
                k = tuple(res[idx] for idx in all_c)
                old = seen_c.get(k)
                if old is None or len(seq) < len(old):
                    seen_c[k] = seq

            for m in range(36):
                add_c([m])
            if len(preserved) <= 1:
                for w in wide_moves:
                    for m2 in range(36):
                        if m2 // 3 != w // 3:
                            add_c([w, m2])
            for w in wide_moves:
                wi = unified_inverse_action(w)
                for o in outer_moves:
                    if o // 3 == target_f:
                        add_c([w, o, wi])
            t_outers = [target_f * 3 + t for t in range(3)]
            for w in wide_moves:
                wi = unified_inverse_action(w)
                for o1 in outer_moves:
                    if o1 // 3 != target_f:
                        o1i = unified_inverse_action(o1)
                        for o2 in t_outers:
                            o2i = unified_inverse_action(o2)
                            add_c([w, o1, wi, o2, w, o1i, wi, o2i])
            ord_macros.append([(seq, _compose_perm(seq, moves, n_st)) for seq in seen_c.values()])
        center_macros_by_order.append(ord_macros)

    # Edge macros preserving all 6 centers
    flip_seq = _parse_obtm("R U R' F R' F' R", 4)
    seen_e: set[tuple[int, ...]] = set()
    edge_macros: list[tuple[list[int], tuple[int, ...]]] = []
    for ax in range(3):
        ax_inners = [18 + (ax * 2) * 3 + t for t in range(3)] + [18 + (ax * 2 + 1) * 3 + t for t in range(3)]
        others = [f for f in range(6) if f // 2 != ax]
        qs: list[list[int]] = []
        for af in others:
            for at in (0, 2):
                a = af * 3 + at
                ai = unified_inverse_action(a)
                for bf in (ax * 2, ax * 2 + 1):
                    for bt in range(3):
                        qs.append([a, bf * 3 + bt, ai])
        if ax == 1:
            qs.append(flip_seq)
        for w in ax_inners:
            wi = unified_inverse_action(w)
            for q in qs:
                seq = [w] + q + [wi]
                res = _apply_seq_tuple(solved, seq, moves)
                if all(count_c(res, f) == 4 for f in range(6)):
                    if res not in seen_e:
                        seen_e.add(res)
                        edge_macros.append((seq, _compose_perm(seq, moves, n_st)))

    y_inserts: list[tuple[list[int], tuple[int, ...]]] = []
    for af in (0, 1, 4, 5):
        for at in (0, 2):
            a = af * 3 + at
            ai = unified_inverse_action(a)
            for bf in (2, 3):
                for bt in range(3):
                    seq = [a, bf * 3 + bt, ai]
                    y_inserts.append((seq, _compose_perm(seq, moves, n_st)))

    sm = _singmaster_map(4)
    # y_wides: inner U/D slices (2U, 2U2, 2U') -> action indices!
    uw_cw = sm["2U"][0]
    uw_h = sm["2U2"][0]
    uw_ccw = sm["2U'"][0]
    y_wides = [(uw_cw, 1), (uw_h, 2), (uw_ccw, 3)]

    edge_perm_outer: dict[int, list[int]] = {}
    for o in outer_moves:
        arr = [255] * n_st
        for ei, (a, b) in enumerate(edges):
            arr[a[0]] = ei
            arr[a[1]] = ei
            arr[b[0]] = ei
            arr[b[1]] = ei
        nxt = _apply_seq_tuple(tuple(arr), [o], moves)
        dst_of = [0] * 12
        for dst, (a, _) in enumerate(edges):
            dst_of[nxt[a[0]]] = dst
        edge_perm_outer[o] = dst_of

    def inv_seq(s: list[int]) -> list[int]:
        return [unified_inverse_action(x) for x in reversed(s)]

    m1 = _parse_obtm("Uw2 R U R' F R' F' R Uw2", 4)
    m2 = _parse_obtm("Dw2 R U R' F R' F' R Dw2", 4)
    m3 = _parse_obtm("L2 Uw' R U R' F R' F' R Uw L2", 4)
    m4 = _parse_obtm("L2 Dw R U R' F R' F' R Dw' L2", 4)
    ff = _parse_obtm("R U R' F R' F' R", 4)
    ops = [m1, m2, m3, m4, ff]
    fin_raw: list[list[int]] = []
    for a in ops:
        fin_raw.append(inv_seq(a))
    for a in ops:
        for b in ops:
            fin_raw.append(inv_seq(a + b))
    for a in ops[:4]:
        for b in ops[:4]:
            for c in ops[:4]:
                fin_raw.append(inv_seq(a + b + c))
    fin_raw.sort(key=len)
    last2_finishers = [(s, _compose_perm(s, moves, n_st)) for s in fin_raw]

    oll_macro = _parse_obtm("Rw2 B2 U2 Lw U2 Rw' U2 Rw U2 F2 Rw F2 Lw' B2 Rw2", 4)
    pll_macro = _parse_obtm("Rw2 R2 U2 Rw2 R2 Uw2 Rw2 R2 Uw2 U2", 4)

    fr_edge = next(i for i, (a, _) in enumerate(edges) if stickers[a[0]][0][0] > 0 and stickers[a[0]][0][2] > 0 and abs(stickers[a[0]][0][1]) == 1)
    bl_edge = next(i for i, (a, _) in enumerate(edges) if stickers[a[0]][0][0] < 0 and stickers[a[0]][0][2] < 0 and abs(stickers[a[0]][0][1]) == 1)
    uf_edge = next(i for i, (a, _) in enumerate(edges) if stickers[a[0]][0][1] > 0 and stickers[a[0]][0][2] > 0 and abs(stickers[a[0]][0][0]) == 1)

    setups1 = [[]] + [[o] for o in outer_moves]
    setups2 = list(setups1)
    for o1 in outer_moves:
        for o2 in outer_moves:
            if o1 // 3 < o2 // 3:
                setups2.append([o1, o2])

    return {
        "solved": solved,
        "moves": moves,
        "center_indices": center_indices,
        "edges": edges,
        "map3to4": map3to4,
        "orders": orders,
        "outer_moves": outer_moves,
        "center_macros": center_macros_by_order,
        "edge_macros": edge_macros,
        "y_wides": y_wides,
        "y_inserts": y_inserts,
        "edge_perm_outer": edge_perm_outer,
        "last2_finishers": last2_finishers,
        "oll_macro": oll_macro,
        "pll_macro": pll_macro,
        "fr_edge": fr_edge,
        "bl_edge": bl_edge,
        "uf_edge": uf_edge,
        "setups1": [(s, _compose_perm(s, moves, n_st)) for s in setups1],
        "setups2": [(s, _compose_perm(s, moves, n_st)) for s in setups2],
    }


def solve_rubik_4x4_complete(stickers: list[int] | tuple[int, ...]) -> list[int]:
    t4 = _build_4x4_tables()
    moves = t4["moves"]
    st0 = tuple(stickers)
    if st0 == t4["solved"]:
        return []
    c_idx = t4["center_indices"]
    edges = t4["edges"]
    k3_tbl = _build_3x3_kociemba_tables()
    extract3 = k3_tbl["extract_cubie"]

    def c_count(st: tuple[int, ...], f: int) -> int:
        col = f + 1
        return sum(1 for i in c_idx[f] if st[i] == col)

    def paired_edges(st: tuple[int, ...]) -> int:
        cnt = 0
        for a, b in edges:
            if st[a[0]] == st[b[0]] and st[a[1]] == st[b[1]]:
                cnt += 1
        return cnt

    def move_unpaired(unp: list[int], target: set[int]) -> list[int]:
        start = tuple(sorted(unp))
        if set(start) == target:
            return []
        dq = deque([(start, [])])
        seen = {start}
        e_perm = t4["edge_perm_outer"]
        while dq:
            pair, seq = dq.popleft()
            last_f = seq[-1] // 3 if seq else -1
            for o in t4["outer_moves"]:
                if o // 3 == last_f:
                    continue
                pm = e_perm[o]
                np_t = tuple(sorted(pm[x] for x in pair))
                if set(np_t) == target:
                    return seq + [o]
                if np_t not in seen:
                    seen.add(np_t)
                    dq.append((np_t, seq + [o]))
        return []

    def has_valid_3x3_parity(cp: tuple[int, ...], ep: tuple[int, ...]) -> bool:
        # Both permutations must have equal parity (sum of inversions mod 2)
        c_inv = 0
        for i in range(8):
            for j in range(i + 1, 8):
                if cp[i] > cp[j]:
                    c_inv ^= 1
        e_inv = 0
        for i in range(12):
            for j in range(i + 1, 12):
                if ep[i] > ep[j]:
                    e_inv ^= 1
        return c_inv == e_inv

    def run_order(order_idx: int) -> list[int] | None:
        st = st0
        path: list[int] = []
        # 1. Solve centers directly to face + 1 (exact solved orientation!)
        for st_idx_s, (face, _) in enumerate(t4["orders"][order_idx]):
            col = face + 1
            macros = t4["center_macros"][order_idx][st_idx_s]
            c_face = c_idx[face]
            while True:
                cur = sum(1 for idx in c_face if st[idx] == col)
                if cur == 4:
                    break
                chosen = None
                for setups in (t4["setups1"], t4["setups2"]):
                    best_sc = -1.0
                    for s_seq, s_perm in setups:
                        sp = st if not s_seq else tuple(st[i] for i in s_perm)
                        slen = len(s_seq)
                        for m_seq, m_perm in macros:
                            if len(m_seq) == 1 and slen > 0:
                                continue
                            after = sum(1 for idx in c_face if sp[m_perm[idx]] == col)
                            gain = after - cur
                            if gain > 0:
                                sc = float(gain) / float(slen + len(m_seq))
                                if sc > best_sc:
                                    best_sc = sc
                                    chosen = s_seq + m_seq
                    if chosen is not None:
                        break
                if chosen is None:
                    return None
                st = _apply_seq_tuple(st, chosen, moves)
                path.extend(chosen)

        # 2. Freeslice first 8 edges
        u_off = 0
        ud_setups = [([], ())] + [([o], t4["setups1"][i + 1][1]) for i, o in enumerate(t4["outer_moves"]) if o // 6 == 1]
        while paired_edges(st) < 8:
            cur = paired_edges(st)
            best_f = None
            best_sc = -1.0
            best_du = 0
            for w, du in t4["y_wides"]:
                sw = _apply_seq_tuple(st, [w], moves)
                g = paired_edges(sw) - cur
                if g > 0 and float(g) > best_sc:
                    best_sc = float(g)
                    best_f = [w]
                    best_du = du
            if best_f is None:
                pres = t4["setups1"] if u_off == 0 else ud_setups
                for s_seq, s_perm in pres:
                    sp = st if not s_seq else tuple(st[i] for i in s_perm)
                    for w, du in t4["y_wides"]:
                        sw = _apply_seq_tuple(sp, [w], moves)
                        gw = paired_edges(sw) - cur
                        if gw > 0:
                            sc = float(gw) / float(len(s_seq) + 1)
                            if sc > best_sc:
                                best_sc = sc
                                best_f = s_seq + [w]
                                best_du = du
                        for i_seq, i_perm in t4["y_inserts"]:
                            si = tuple(sw[k] for k in i_perm)
                            gi = paired_edges(si) - cur
                            if gi > 0:
                                sc = float(gi) / float(len(s_seq) + 1 + len(i_seq))
                                if sc > best_sc:
                                    best_sc = sc
                                    best_f = s_seq + [w] + i_seq
                                    best_du = du
            if best_f is None:
                break
            st = _apply_seq_tuple(st, best_f, moves)
            path.extend(best_f)
            u_off = (u_off + best_du) % 4

        if u_off != 0:
            fix_act = t4["y_wides"][3 - u_off][0]  # 1 -> 3 (Uw'), 2 -> 2 (Uw2), 3 -> 1 (Uw)
            st = _apply_seq_tuple(st, [fix_act], moves)
            path.append(fix_act)

        # 3. Remaining edges
        for _ in range(30):
            cur = paired_edges(st)
            if cur == 12:
                break
            if cur == 10:
                unp = [i for i, (a, b) in enumerate(edges) if not (st[a[0]] == st[b[0]] and st[a[1]] == st[b[1]])]
                prep = move_unpaired(unp, {t4["fr_edge"], t4["bl_edge"]})
                sp = _apply_seq_tuple(st, prep, moves)
                hit = prep
                for f_seq, f_perm in t4["last2_finishers"]:
                    sf = tuple(sp[k] for k in f_perm)
                    if paired_edges(sf) == 12:
                        hit = prep + f_seq
                        break
                st = _apply_seq_tuple(st, hit, moves)
                path.extend(hit)
                continue
            if cur == 11:
                unp = [i for i, (a, b) in enumerate(edges) if not (st[a[0]] == st[b[0]] and st[a[1]] == st[b[1]])]
                prep = move_unpaired(unp, {t4["uf_edge"]})
                hit = prep + t4["oll_macro"]
                st = _apply_seq_tuple(st, hit, moves)
                path.extend(hit)
                continue
            step = None
            for setups in (t4["setups1"], t4["setups2"]):
                best_sc = -1.0
                for s_seq, s_perm in setups:
                    sp = st if not s_seq else tuple(st[i] for i in s_perm)
                    for m_seq, m_perm in t4["edge_macros"]:
                        sm = tuple(sp[k] for k in m_perm)
                        gain = paired_edges(sm) - cur
                        if gain > 0:
                            sc = float(gain) / float(len(s_seq) + len(m_seq))
                            if sc > best_sc:
                                best_sc = sc
                                step = s_seq + m_seq
                if step is not None:
                    break
            if step is None:
                return None
            st = _apply_seq_tuple(st, step, moves)
            path.extend(step)

        if paired_edges(st) != 12:
            return None

        # 4. Lift to 3x3 + fix OLL/PLL parity + solve 3x3 Two-Phase
        m3to4 = t4["map3to4"]
        lifted = [st[i] for i in m3to4]
        try:
            cp, _, ep, eo = extract3(tuple(lifted))
        except ValueError:
            # OLL flip parity flips edge orientation sum -> try OLL macro
            st = _apply_seq_tuple(st, t4["oll_macro"], moves)
            path.extend(t4["oll_macro"])
            lifted = [st[i] for i in m3to4]
            cp, _, ep, eo = extract3(tuple(lifted))

        if sum(eo) % 2 != 0:
            st = _apply_seq_tuple(st, t4["oll_macro"], moves)
            path.extend(t4["oll_macro"])
            lifted = [st[i] for i in m3to4]
            cp, _, ep, eo = extract3(tuple(lifted))

        if not has_valid_3x3_parity(cp, ep):
            st = _apply_seq_tuple(st, t4["pll_macro"], moves)
            path.extend(t4["pll_macro"])
            lifted = [st[i] for i in m3to4]

        k_moves = solve_rubik_3x3_complete(lifted, target_length=21)
        path.extend(k_moves)
        return _normalize_unified_moves(path, 4)

    best: list[int] | None = None
    for oi in range(len(t4["orders"])):
        cand = run_order(oi)
        if cand is not None:
            if best is None or len(cand) < len(best):
                best = cand
            if len(cand) <= 85:
                return cand
    if best is not None:
        return best
    raise RuntimeError("4x4 reduction failed")


# ==============================================================================
# 4. COMPLETE 5x5 REDUCTION + MIDDLE-CENTER ALIGN + WING PARITY + 3x3 SOLVER
# ==============================================================================

@lru_cache(maxsize=1)
def _build_5x5_tables() -> dict[str, Any]:
    t0 = time.perf_counter()
    stickers, st_idx, moves, face_ids, _ = build_unified_rubik_spec(5)
    solved = tuple(face_ids)
    n_st = len(stickers)  # 150

    # Middle centers (6 single stickers at (0,0) of each face)
    mid_centers = []
    t_indices: list[list[int]] = [[] for _ in range(6)]
    x_indices: list[list[int]] = [[] for _ in range(6)]
    c_indices: list[list[int]] = [[] for _ in range(6)]
    for i, (pos, norm) in enumerate(stickers):
        for f in range(6):
            axis = f // 2
            sign = 1 if f % 2 == 0 else -1
            if norm[axis] == sign and pos[axis] == sign * 4:
                other = sorted(abs(pos[a]) for a in range(3) if a != axis)
                if other == [0, 0]:
                    mid_centers.append(i)
                elif other == [0, 2]:
                    t_indices[f].append(i)
                    c_indices[f].append(i)
                elif other == [2, 2]:
                    x_indices[f].append(i)
                    c_indices[f].append(i)

    # BFS over depth=2 middle-slice moves (9 moves: 36,37,38, 42,43,44, 48,49,50) to align 6 middle centers!
    mid_slice_moves = [36, 37, 38, 42, 43, 44, 48, 49, 50]
    root_mids = tuple(solved[i] for i in mid_centers)
    mid_align_paths: dict[tuple[int, ...], list[int]] = {root_mids: []}
    dq = deque([(solved, [])])
    while dq:
        st_cur, path_cur = dq.popleft()
        if len(path_cur) >= 4:
            continue
        for a in mid_slice_moves:
            p = moves[a]
            nst = tuple(st_cur[i] for i in p)
            sig = tuple(nst[i] for i in mid_centers)
            if sig not in mid_align_paths:
                mid_align_paths[sig] = [unified_inverse_action(x) for x in reversed(path_cur + [a])]
                dq.append((nst, path_cur + [a]))
                if len(mid_align_paths) == 24:
                    break
        if len(mid_align_paths) == 24:
            break

    # 12 edges, each has mid (t=0), wn (t=-2), wp (t=+2)
    edges: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int]]] = []
    for free_ax in range(3):
        a1 = (free_ax + 1) % 3
        a2 = (free_ax + 2) % 3
        for s1 in (1, -1):
            for s2 in (1, -1):
                triple = []
                for t in (-2, 0, 2):
                    p = [0, 0, 0]
                    p[a1] = s1 * 4
                    p[a2] = s2 * 4
                    p[free_ax] = t
                    n1 = [0, 0, 0]
                    n1[a1] = s1
                    n2 = [0, 0, 0]
                    n2[a2] = s2
                    triple.append((st_idx[(tuple(p), tuple(n1))], st_idx[(tuple(p), tuple(n2))]))
                edges.append((triple[0], triple[1], triple[2]))  # (wn, mid, wp)

    stickers3, _, _, _, _ = build_unified_rubik_spec(3)
    map3to5: list[int] = []
    for pos3, norm3 in stickers3:
        ax = next(k for k in range(3) if norm3[k] != 0)
        p5 = [0, 0, 0]
        for a in range(3):
            p5[a] = pos3[a] * 2
        map3to5.append(st_idx[(tuple(p5), norm3)])

    sm = _singmaster_map(5)
    face_names = ["R", "L", "U", "D", "F", "B"]
    turn_sfx = ["", "2", "'"]
    outer_moves = list(range(18))
    outer_seqs: list[list[int]] = [[f * 3 + t] for f in range(6) for t in range(3)]
    # Wide moves Rw (2-layer = outer + inner) and inner-only slices 2R (1-layer inner):
    wide_seqs: list[tuple[int, int, list[int], list[int]]] = []  # (face, turn, seq, inv)
    slice_seqs: list[tuple[int, int, list[int], list[int]]] = []
    for f, name in enumerate(face_names):
        for t, sfx in enumerate(turn_sfx):
            w_s = sm[f"{name}w{sfx}"]
            w_i = [unified_inverse_action(x) for x in reversed(w_s)]
            wide_seqs.append((f, t, w_s, w_i))
            s_s = sm[f"2{name}{sfx}"]
            s_i = [unified_inverse_action(x) for x in reversed(s_s)]
            slice_seqs.append((f, t, s_s, s_i))

    def inv_m(m: int) -> int:
        return unified_inverse_action(m)

    orders = [
        [(2, []), (3, [2]), (4, [2, 3]), (0, [2, 3, 4]), (5, [2, 3, 4, 0])],
        [(3, []), (2, [3]), (4, [3, 2]), (0, [3, 2, 4]), (5, [3, 2, 4, 0])],
        [(0, []), (1, [0]), (2, [0, 1]), (4, [0, 1, 2]), (3, [0, 1, 2, 4])],
    ]

    def count_solved(st: tuple[int, ...], f: int, table: list[list[int]]) -> int:
        col = f + 1
        return sum(1 for idx in table[f] if st[idx] == col)

    all_c = [i for sub in c_indices for i in sub]
    all_t = [i for sub in t_indices for i in sub]
    all_x = [i for sub in x_indices for i in sub]
    fast_c_macros: list[list[list[tuple[list[int], tuple[int, ...]]]]] = []
    t_fb_macros: list[list[list[tuple[list[int], tuple[int, ...]]]]] = []
    x_fb_macros: list[list[list[tuple[list[int], tuple[int, ...]]]]] = []
    short_c_macros: list[list[list[tuple[list[int], tuple[int, ...]]]]] = []

    for ord_list in orders:
        oc_fast, oc_t, oc_x, oc_short = [], [], [], []
        for target_f, preserved in ord_list:
            seen_c: dict[tuple[int, ...], list[int]] = {}

            def add_c(seq: list[int]) -> None:
                norm_s = _normalize_unified_moves(seq, 5)
                if not norm_s:
                    return
                res = _apply_seq_tuple(solved, norm_s, moves)
                for pf in preserved:
                    if count_solved(res, pf, c_indices) != 8:
                        return
                if count_solved(res, target_f, c_indices) >= 8:
                    return
                k = tuple(res[idx] for idx in all_c)
                old = seen_c.get(k)
                if old is None or len(norm_s) < len(old):
                    seen_c[k] = norm_s

            for m in range(36):
                add_c([m])
            if len(preserved) <= 1:
                for wf1, _, w1, _ in wide_seqs:
                    for wf2, _, w2, _ in wide_seqs:
                        if wf1 != wf2:
                            add_c(w1 + w2)
                for sf1, _, s1, _ in slice_seqs:
                    for sf2, _, s2, _ in slice_seqs:
                        if sf1 != sf2:
                            add_c(s1 + s2)
            for _, _, w, wi in wide_seqs:
                for o in outer_moves:
                    if o // 3 == target_f:
                        add_c(w + [o] + wi)
            t_outers = [target_f * 3 + t for t in range(3)]
            for sf, _, s, si in slice_seqs:
                if sf // 2 != target_f // 2:
                    for o in t_outers:
                        add_c(s + [o] + si)
            for _, _, w, wi in wide_seqs:
                for o1 in outer_moves:
                    if o1 // 3 != target_f:
                        o1i = inv_m(o1)
                        for o2 in t_outers:
                            add_c(w + [o1] + wi + [o2] + w + [o1i] + wi + [inv_m(o2)])

            # t-center fallback
            seen_t: dict[tuple[int, ...], list[int]] = {}
            def add_t(seq: list[int]) -> None:
                norm_s = _normalize_unified_moves(seq, 5)
                if not norm_s:
                    return
                res = _apply_seq_tuple(solved, norm_s, moves)
                for pf in preserved:
                    if count_solved(res, pf, c_indices) != 8:
                        return
                if count_solved(res, target_f, t_indices) >= 4:
                    return
                k = tuple(res[idx] for idx in all_t)
                old = seen_t.get(k)
                if old is None or len(norm_s) < len(old):
                    seen_t[k] = norm_s

            for _, _, w, wi in wide_seqs:
                for o in outer_moves:
                    if o // 3 == target_f:
                        add_t(w + [o] + wi)
            for wf1, wt1, w1, w1i in wide_seqs:
                if wf1 // 2 == target_f // 2:
                    continue
                for wf2, _, w2, w2i in wide_seqs:
                    if wf2 // 2 == target_f // 2:
                        continue
                    if wf2 == (wf1 ^ 1) or wt1 == 1:
                        for o in t_outers:
                            oi = inv_m(o)
                            add_t(w1 + [o] + w2 + [oi] + w1i + [o] + w2i + [oi])
            for sf, _, s, si in slice_seqs:
                if sf // 2 != target_f // 2:
                    for o1 in outer_moves:
                        if o1 // 3 != target_f:
                            for o2 in t_outers:
                                add_t(s + [o1] + si + [o2] + s + [inv_m(o1)] + si + [inv_m(o2)])

            # x-center fallback (preserves all t_centers AND preserved faces' x_centers)
            seen_x: dict[tuple[int, ...], list[int]] = {}
            def add_x(seq: list[int]) -> None:
                norm_s = _normalize_unified_moves(seq, 5)
                if not norm_s:
                    return
                res = _apply_seq_tuple(solved, norm_s, moves)
                for f in range(6):
                    if count_solved(res, f, t_indices) != 4:
                        return
                for pf in preserved:
                    if count_solved(res, pf, x_indices) != 4:
                        return
                if count_solved(res, target_f, x_indices) >= 4:
                    return
                k = tuple(res[idx] for idx in all_x)
                old = seen_x.get(k)
                if old is None or len(norm_s) < len(old):
                    seen_x[k] = norm_s

            for wf1, wt1, w1, w1i in wide_seqs:
                if wf1 // 2 == target_f // 2:
                    continue
                for wf2, _, w2, w2i in wide_seqs:
                    if wf2 // 2 == target_f // 2:
                        continue
                    if wf2 == (wf1 ^ 1) or wt1 == 1:
                        for o in t_outers:
                            oi = inv_m(o)
                            add_x(w1 + [o] + w2 + [oi] + w1i + [o] + w2i + [oi])
            for sf1, st1, s1, s1i in slice_seqs:
                if sf1 // 2 == target_f // 2:
                    continue
                for sf2, _, s2, s2i in slice_seqs:
                    if sf2 // 2 == target_f // 2:
                        continue
                    if sf2 == (sf1 ^ 1) or st1 == 1:
                        for o in t_outers:
                            oi = inv_m(o)
                            add_x(s1 + [o] + s2 + [oi] + s1i + [o] + s2i + [oi])

            c_list = sorted(seen_c.values(), key=len)
            t_list = sorted(seen_t.values(), key=len)
            x_list = sorted(seen_x.values(), key=len)
            oc_fast.append([(s, _compose_perm(s, moves, n_st)) for s in c_list])
            oc_t.append([(s, _compose_perm(s, moves, n_st)) for s in t_list])
            oc_x.append([(s, _compose_perm(s, moves, n_st)) for s in x_list])
            oc_short.append([(s, _compose_perm(s, moves, n_st)) for s in c_list if len(s) <= 5])
        fast_c_macros.append(oc_fast)
        t_fb_macros.append(oc_t)
        x_fb_macros.append(oc_x)
        short_c_macros.append(oc_short)

    # Edge macros preserving all 6 centers
    flip_seq = _parse_obtm("R U R' F R' F' R", 5)
    seen_e: set[tuple[int, ...]] = set()
    edge_macros: list[tuple[list[int], tuple[int, ...]]] = []
    short_edge_macros: list[tuple[list[int], tuple[int, ...]]] = []
    for ax in range(3):
        ax_wides = [(w, wi) for wf, _, w, wi in wide_seqs if wf // 2 == ax] + [(s, si) for sf, _, s, si in slice_seqs if sf // 2 == ax]
        others = [f for f in range(6) if f // 2 != ax]
        qs: list[list[int]] = []
        for af in others:
            for at in (0, 2):
                a = af * 3 + at
                ai = inv_m(a)
                for bf in (ax * 2, ax * 2 + 1):
                    for bt in range(3):
                        qs.append([a, bf * 3 + bt, ai])
        if ax == 1:
            qs.append(flip_seq)
        for w, wi in ax_wides:
            for q in qs:
                seq = _normalize_unified_moves(w + q + wi, 5)
                res = _apply_seq_tuple(solved, seq, moves)
                if all(count_solved(res, f, c_indices) == 8 for f in range(6)):
                    if res not in seen_e:
                        seen_e.add(res)
                        pair = (seq, _compose_perm(seq, moves, n_st))
                        edge_macros.append(pair)
                        if len(seq) <= 5:
                            short_edge_macros.append(pair)

    axis_wides = []
    axis_inserts = []
    axis_ud_edges = []
    for ax in range(3):
        fa, fb = ax * 2, ax * 2 + 1
        na, nb = face_names[fa], face_names[fb]
        w_list = [
            (0, sm[f"2{na}"][0], 1),
            (0, sm[f"2{na}2"][0], 2),
            (0, sm[f"2{na}'"][0], 3),
            (1, sm[f"2{nb}"][0], 1),
            (1, sm[f"2{nb}2"][0], 2),
            (1, sm[f"2{nb}'"][0], 3),
        ]
        axis_wides.append(w_list)
        ins_list = []
        for af in [f for f in range(6) if f // 2 != ax]:
            for at in (0, 2):
                a = af * 3 + at
                ai = inv_m(a)
                for bf in (fa, fb):
                    for bt in range(3):
                        seq = [a, bf * 3 + bt, ai]
                        ins_list.append((seq, _compose_perm(seq, moves, n_st)))
        axis_inserts.append(ins_list)
        ud_e2 = [i for i, (_, mid, _) in enumerate(edges) if abs(stickers[mid[0]][0][ax]) == 4 or abs(stickers[mid[1]][0][ax]) == 4]
        axis_ud_edges.append(ud_e2)

    edge_perm_outer: dict[int, list[int]] = {}
    for o in outer_moves:
        arr = [255] * n_st
        for ei, (wn, mid, wp) in enumerate(edges):
            for x in (wn[0], wn[1], mid[0], mid[1], wp[0], wp[1]):
                arr[x] = ei
        nxt = _apply_seq_tuple(tuple(arr), [o], moves)
        dst_of = [0] * 12
        for dst, (_, mid, _) in enumerate(edges):
            dst_of[nxt[mid[0]]] = dst
        edge_perm_outer[o] = dst_of

    def inv_seq(s: list[int]) -> list[int]:
        return [unified_inverse_action(x) for x in reversed(s)]

    m1 = _parse_obtm("Uw2 R U R' F R' F' R Uw2", 5)
    m2 = _parse_obtm("Dw2 R U R' F R' F' R Dw2", 5)
    m3 = _parse_obtm("L2 Uw' R U R' F R' F' R Uw L2", 5)
    m4 = _parse_obtm("L2 Dw R U R' F R' F' R Dw' L2", 5)
    ff = _parse_obtm("R U R' F R' F' R", 5)
    ops = [m1, m2, m3, m4, ff]
    fin_raw = (
        [inv_seq(a) for a in ops]
        + [inv_seq(a + b) for a in ops for b in ops]
        + [inv_seq(a + b + c) for a in ops[:4] for b in ops[:4] for c in ops[:4]]
    )
    fin_raw.sort(key=len)
    last2_finishers = [(s, _compose_perm(s, moves, n_st)) for s in fin_raw]
    wing_flip_macro = _parse_obtm("Rw2 B2 U2 Lw U2 Rw' U2 Rw U2 F2 Rw F2 Lw' B2 Rw2", 5)

    fr_edge = next(i for i, (_, mid, _) in enumerate(edges) if stickers[mid[0]][0][0] > 0 and stickers[mid[0]][0][2] > 0)
    bl_edge = next(i for i, (_, mid, _) in enumerate(edges) if stickers[mid[0]][0][0] < 0 and stickers[mid[0]][0][2] < 0)
    uf_edge = next(i for i, (_, mid, _) in enumerate(edges) if stickers[mid[0]][0][1] > 0 and stickers[mid[0]][0][2] > 0)

    setups1 = [[]] + [[o] for o in outer_moves]
    setups2 = list(setups1)
    for o1 in outer_moves:
        for o2 in outer_moves:
            if o1 // 3 < o2 // 3:
                setups2.append([o1, o2])

    return {
        "solved": solved,
        "moves": moves,
        "mid_centers": mid_centers,
        "mid_align_paths": mid_align_paths,
        "t_indices": t_indices,
        "x_indices": x_indices,
        "c_indices": c_indices,
        "edges": edges,
        "map3to5": map3to5,
        "orders": orders,
        "outer_moves": outer_moves,
        "fast_c_macros": fast_c_macros,
        "t_fb_macros": t_fb_macros,
        "x_fb_macros": x_fb_macros,
        "short_c_macros": short_c_macros,
        "edge_macros": edge_macros,
        "short_edge_macros": short_edge_macros,
        "axis_wides": axis_wides,
        "axis_inserts": axis_inserts,
        "axis_ud_edges": axis_ud_edges,
        "edge_perm_outer": edge_perm_outer,
        "last2_finishers": last2_finishers,
        "wing_flip_macro": wing_flip_macro,
        "fr_edge": fr_edge,
        "bl_edge": bl_edge,
        "uf_edge": uf_edge,
        "setups1": [(s, _compose_perm(s, moves, n_st)) for s in setups1],
        "setups2": [(s, _compose_perm(s, moves, n_st)) for s in setups2],
    }


def solve_rubik_5x5_complete(stickers: list[int] | tuple[int, ...]) -> list[int]:
    t5 = _build_5x5_tables()
    moves = t5["moves"]
    st_orig = tuple(stickers)
    if st_orig == t5["solved"]:
        return []

    # Stage 0: Align 6 middle centers via depth=2 middle-slice BFS (<= 3 moves)
    mid_sig = tuple(st_orig[i] for i in t5["mid_centers"])
    mid_prefix = list(t5["mid_align_paths"][mid_sig])
    st_aligned = _apply_seq_tuple(st_orig, mid_prefix, moves)

    c_indices = t5["c_indices"]
    t_indices = t5["t_indices"]
    x_indices = t5["x_indices"]
    edges = t5["edges"]

    def count_solved(st: tuple[int, ...], f: int, tbl: list[list[int]]) -> int:
        col = f + 1
        return sum(1 for i in tbl[f] if st[i] == col)

    def paired_wings(st: tuple[int, ...]) -> int:
        cnt = 0
        for wn, mid, wp in edges:
            m0, m1 = st[mid[0]], st[mid[1]]
            if st[wn[0]] == m0 and st[wn[1]] == m1:
                cnt += 1
            if st[wp[0]] == m0 and st[wp[1]] == m1:
                cnt += 1
        return cnt

    def unpaired_edges(st: tuple[int, ...]) -> list[int]:
        out = []
        for i, (wn, mid, wp) in enumerate(edges):
            m0, m1 = st[mid[0]], st[mid[1]]
            if not (st[wn[0]] == m0 and st[wn[1]] == m1 and st[wp[0]] == m0 and st[wp[1]] == m1):
                out.append(i)
        return out

    def move_unpaired(unp: list[int], target: set[int]) -> list[int]:
        start = tuple(sorted(unp))
        if set(start) == target:
            return []
        dq = deque([(start, [])])
        seen = {start}
        e_perm = t5["edge_perm_outer"]
        while dq:
            pair, seq = dq.popleft()
            last_f = seq[-1] // 3 if seq else -1
            for o in t5["outer_moves"]:
                if o // 3 == last_f:
                    continue
                pm = e_perm[o]
                np_t = tuple(sorted(pm[x] for x in pair))
                if set(np_t) == target:
                    return seq + [o]
                if np_t not in seen:
                    seen.add(np_t)
                    dq.append((np_t, seq + [o]))
        return []

    def stage_zero_h(st: tuple[int, ...], f: int) -> int:
        slv = count_solved(st, f, c_indices)
        ready = 0
        col = f + 1
        for of in range(6):
            if of == f:
                continue
            cnt = sum(1 for i in c_indices[of] if st[i] == col)
            w = 4 if (of // 2 != f // 2) else 1
            ready += cnt * w + (6 if (cnt >= 2 and of // 2 != f // 2) else 0)
        return slv * 96 + ready

    def beam_stage_zero(st: tuple[int, ...], f: int) -> tuple[list[int], tuple[int, ...]]:
        s0 = count_solved(st, f, c_indices)
        if s0 == 8:
            return [], st
        beam = [(st, [], s0, stage_zero_h(st, f))]
        best = beam[0]
        for _ in range(14):
            nxt = []
            for nst, seq, _, _ in beam:
                last = seq[-1] if seq else -1
                for m in range(36):
                    if last >= 0 and (m // 3) == (last // 3):
                        continue
                    ns = _apply_seq_tuple(nst, [m], moves)
                    slv = count_solved(ns, f, c_indices)
                    nseq = seq + [m]
                    cand = (ns, nseq, slv, stage_zero_h(ns, f))
                    if slv > best[2] or (slv == best[2] and len(nseq) < len(best[1])):
                        best = cand
                    if slv == 8:
                        return nseq, ns
                    nxt.append(cand)
            nxt.sort(key=lambda x: x[3], reverse=True)
            seen_s: set[tuple[int, ...]] = set()
            beam = []
            for item in nxt:
                if item[0] not in seen_s:
                    seen_s.add(item[0])
                    beam.append(item)
                    if len(beam) >= 64:
                        break
            if not beam:
                break
        return best[1], best[0]

    def beam_short_stage(st: tuple[int, ...], f: int, macros: list[tuple[list[int], tuple[int, ...]]]) -> tuple[list[int], tuple[int, ...]]:
        s0 = count_solved(st, f, c_indices)
        if s0 == 8:
            return [], st
        beam = [(st, [], s0)]
        best = beam[0]
        seen = {st}
        s1 = t5["setups1"]
        for _ in range(8):
            nxt = []
            for nst, seq, nsc in beam:
                for s_seq, s_perm in s1:
                    sp = nst if not s_seq else tuple(nst[i] for i in s_perm)
                    for m_seq, m_perm in macros:
                        if len(m_seq) == 1 and s_seq and m_seq[0] < 18:
                            continue
                        ns = tuple(sp[i] for i in m_perm)
                        sc = count_solved(ns, f, c_indices)
                        if sc < nsc or ns in seen:
                            continue
                        seen.add(ns)
                        cand = (ns, seq + s_seq + m_seq, sc)
                        if sc == 8:
                            return cand[1], cand[0]
                        nxt.append(cand)
            if not nxt:
                break
            nxt.sort(key=lambda x: (x[2], -len(x[1])), reverse=True)
            beam = nxt[:24]
            for item in nxt:
                if item[2] > best[2] or (item[2] == best[2] and len(item[1]) < len(best[1])):
                    best = item
        return best[1], best[0]

    def best_gain_step(st: tuple[int, ...], f: int, tbl: list[list[int]], macros: list[tuple[list[int], tuple[int, ...]]]) -> list[int] | None:
        cur = count_solved(st, f, tbl)
        col = f + 1
        idxs = tbl[f]
        for setups in (t5["setups1"], t5["setups2"]):
            best_seq = None
            best_sc = -1.0
            for s_seq, s_perm in setups:
                sp = st if not s_seq else tuple(st[i] for i in s_perm)
                slen = len(s_seq)
                for m_seq, m_perm in macros:
                    if len(m_seq) == 1 and slen > 0 and m_seq[0] < 18:
                        continue
                    after = sum(1 for i in idxs if sp[m_perm[i]] == col)
                    gain = after - cur
                    if gain > 0:
                        sc = float(gain) / float(slen + len(m_seq))
                        if sc > best_sc:
                            best_sc = sc
                            best_seq = s_seq + m_seq
            if best_seq is not None:
                return best_seq
        return None

    def solve_centers(ord_idx: int) -> tuple[list[int], tuple[int, ...]] | None:
        st = st_aligned
        path: list[int] = []
        for s_idx, (f, _) in enumerate(t5["orders"][ord_idx]):
            if s_idx == 0:
                seq, st = beam_stage_zero(st, f)
                path.extend(seq)
            elif s_idx <= 2:
                seq, st = beam_short_stage(st, f, t5["short_c_macros"][ord_idx][s_idx])
                path.extend(seq)
            for _ in range(16):
                if count_solved(st, f, c_indices) == 8:
                    break
                step = best_gain_step(st, f, c_indices, t5["fast_c_macros"][ord_idx][s_idx])
                if step is None:
                    break
                st = _apply_seq_tuple(st, step, moves)
                path.extend(step)
            for _ in range(16):
                if count_solved(st, f, t_indices) == 4:
                    break
                step = best_gain_step(st, f, t_indices, t5["t_fb_macros"][ord_idx][s_idx])
                if step is None:
                    return None
                st = _apply_seq_tuple(st, step, moves)
                path.extend(step)
            for _ in range(16):
                if count_solved(st, f, x_indices) == 4:
                    break
                step = best_gain_step(st, f, x_indices, t5["x_fb_macros"][ord_idx][s_idx])
                if step is None:
                    return None
                st = _apply_seq_tuple(st, step, moves)
                path.extend(step)
            if count_solved(st, f, c_indices) != 8:
                return None
        return path, st

    def freeslice_edges(st_in: tuple[int, ...], ax: int) -> tuple[list[int], tuple[int, ...]]:
        ax_w = t5["axis_wides"][ax]
        ax_i = t5["axis_inserts"][ax]
        ax_ud = t5["axis_ud_edges"][ax]

        def f_score(st: tuple[int, ...], length: int, oa: int, ob: int) -> int:
            pw = paired_wings(st)
            bn = pw
            for _, w, _ in ax_w:
                nw = paired_wings(_apply_seq_tuple(st, [w], moves))
                if nw > bn:
                    bn = nw
            saved = 0
            for idx in ax_ud:
                wn, mid, wp = edges[idx]
                m0, m1 = st[mid[0]], st[mid[1]]
                if st[wn[0]] == m0 and st[wn[1]] == m1:
                    saved += 1
                if st[wp[0]] == m0 and st[wp[1]] == m1:
                    saved += 1
            fix = (1 if oa else 0) + (1 if ob else 0)
            return pw * 120 + (bn - pw) * 70 + saved * 45 - (length + fix) * 14

        pw0 = paired_wings(st_in)
        beam = [(st_in, [], 0, 0, pw0, f_score(st_in, 0, 0, 0))]
        best = beam[0]
        seen = {st_in}
        for _ in range(26):
            nxt = []
            for nst, seq, oa, ob, npw, _ in beam:
                if npw >= 22:
                    continue
                for f_slot, w, du in ax_w:
                    ns = _apply_seq_tuple(nst, [w], moves)
                    na = (oa + du) % 4 if f_slot == 0 else oa
                    nb = (ob + du) % 4 if f_slot == 1 else ob
                    pw = paired_wings(ns)
                    if pw < npw or ns in seen:
                        continue
                    seen.add(ns)
                    nseq = seq + [w]
                    nxt.append((ns, nseq, na, nb, pw, f_score(ns, len(nseq), na, nb)))
                for i_seq, i_perm in ax_i:
                    ns = tuple(nst[k] for k in i_perm)
                    pw = paired_wings(ns)
                    if pw < npw or ns in seen:
                        continue
                    seen.add(ns)
                    nseq = seq + i_seq
                    nxt.append((ns, nseq, oa, ob, pw, f_score(ns, len(nseq), oa, ob)))
            if not nxt:
                break
            nxt.sort(key=lambda x: x[5], reverse=True)
            beam = nxt[:10]
            for c in nxt:
                c_cost = len(c[1]) + (1 if c[2] else 0) + (1 if c[3] else 0)
                b_cost = len(best[1]) + (1 if best[2] else 0) + (1 if best[3] else 0)
                if c[4] > best[4] or (c[4] == best[4] and c_cost < b_cost):
                    best = c
            if best[4] >= 22:
                break

        out_seq = list(best[1])
        # ax_w slots: slot 0 -> indices 0,1,2 (du=1,2,3); slot 1 -> indices 3,4,5 (du=1,2,3)
        if best[2] != 0:
            out_seq.append(ax_w[3 - best[2]][1])
        if best[3] != 0:
            out_seq.append(ax_w[3 + (3 - best[3])][1])
        return out_seq, _apply_seq_tuple(st_in, out_seq, moves)

    def best_edge_step_5x5(st: tuple[int, ...], cur: int) -> list[int] | None:
        for m_list in (t5["short_edge_macros"], t5["edge_macros"]):
            for setups in (t5["setups1"], t5["setups2"]):
                best_seq = None
                best_sc = -1.0
                for s_seq, s_perm in setups:
                    sp = st if not s_seq else tuple(st[i] for i in s_perm)
                    slen = len(s_seq)
                    for m_seq, m_perm in m_list:
                        after = 0
                        for wn, mid, wp in edges:
                            m0, m1 = sp[m_perm[mid[0]]], sp[m_perm[mid[1]]]
                            if sp[m_perm[wn[0]]] == m0 and sp[m_perm[wn[1]]] == m1:
                                after += 1
                            if sp[m_perm[wp[0]]] == m0 and sp[m_perm[wp[1]]] == m1:
                                after += 1
                        gain = after - cur
                        if gain > 0:
                            sc = float(gain) / float(slen + len(m_seq))
                            if sc > best_sc:
                                best_sc = sc
                                best_seq = s_seq + m_seq
                if best_seq is not None:
                    return best_seq
        return None

    def solve_edges_5x5(st_in: tuple[int, ...]) -> tuple[list[int], tuple[int, ...]]:
        best_seq: list[int] | None = None
        best_st = st_in
        for ax in range(3):
            seq, st = freeslice_edges(st_in, ax)
            for _ in range(48):
                cur = paired_wings(st)
                if cur == 24:
                    break
                unp = unpaired_edges(st)
                if len(unp) == 1:
                    prep = move_unpaired(unp, {t5["uf_edge"]})
                    hit = prep + t5["wing_flip_macro"]
                    nxt = _apply_seq_tuple(st, hit, moves)
                    if paired_wings(nxt) <= cur:
                        break
                    st = nxt
                    seq.extend(hit)
                    continue
                if len(unp) == 2:
                    prep = move_unpaired(unp, {t5["fr_edge"], t5["bl_edge"]})
                    sp = _apply_seq_tuple(st, prep, moves)
                    cur_sp = paired_wings(sp)
                    picked_fin = None
                    for f_seq, f_perm in t5["last2_finishers"]:
                        nf = tuple(sp[k] for k in f_perm)
                        if paired_wings(nf) == 24 or len(unpaired_edges(nf)) == 1:
                            picked_fin = prep + f_seq
                            break
                    if picked_fin is None:
                        for f_seq, f_perm in t5["last2_finishers"]:
                            nf = tuple(sp[k] for k in f_perm)
                            if paired_wings(nf) > cur_sp:
                                picked_fin = prep + f_seq
                                break
                    if picked_fin is not None:
                        nxt = _apply_seq_tuple(st, picked_fin, moves)
                        if paired_wings(nxt) > cur:
                            st = nxt
                            seq.extend(picked_fin)
                            continue
                step = best_edge_step_5x5(st, cur)
                if step is not None:
                    st = _apply_seq_tuple(st, step, moves)
                    seq.extend(step)
                    continue
                if len(unp) == 2:
                    pf = move_unpaired([unp[0]], {t5["uf_edge"]}) + t5["wing_flip_macro"]
                    st = _apply_seq_tuple(st, pf, moves)
                    seq.extend(pf)
                    continue
                break
            if paired_wings(st) == 24:
                if best_seq is None or len(seq) < len(best_seq):
                    best_seq = seq
                    best_st = st
        return (best_seq or []), best_st

    best_total: list[int] | None = None
    c_cands = []
    for oi in range(len(t5["orders"])):
        res_c = solve_centers(oi)
        if res_c is not None:
            c_cands.append(res_c)
    c_cands.sort(key=lambda x: len(x[0]))
    for c_seq, c_st in c_cands:
        e_seq, e_st = solve_edges_5x5(c_st)
        if paired_wings(e_st) != 24:
            continue
        lifted = [e_st[i] for i in t5["map3to5"]]
        k_moves = solve_rubik_3x3_complete(lifted, target_length=21)
        cand = _normalize_unified_moves(mid_prefix + c_seq + e_seq + k_moves, 5)
        if best_total is None or len(cand) < len(best_total):
            best_total = cand
        if len(cand) <= 145:
            return cand
    if best_total is not None:
        return best_total
    raise RuntimeError("5x5 reduction failed")


def solve_rubik_complete(size: int, stickers: list[int] | tuple[int, ...]) -> list[int]:
    if size == 2:
        return solve_rubik_2x2_complete(stickers)
    if size == 3:
        return solve_rubik_3x3_complete(stickers)
    if size == 4:
        return solve_rubik_4x4_complete(stickers)
    if size == 5:
        return solve_rubik_5x5_complete(stickers)
    raise ValueError(f"Unsupported Rubik size: {size}")


def commuting_first_moves(sol: list[int], size: int = 3) -> list[int]:
    # Normalize first so same-slice moves merge, then all initial same-axis moves act on disjoint slices and commute!
    norm = _normalize_unified_moves(sol, size)
    if not norm:
        return []
    a0 = norm[0]
    ax0 = (a0 % 18) // 6
    out = [a0]
    seen = {a0}
    for a in norm[1:]:
        ax = (a % 18) // 6
        if ax != ax0:
            break
        if a not in seen:
            seen.add(a)
            out.append(a)
    return out


def verify_100_cube_stress(seed: int = 20261203) -> dict[str, Any]:
    rng = random.Random(seed)
    configs = [(2, 30, 25), (3, 50, 25), (4, 80, 25), (5, 100, 25)]
    report: dict[str, Any] = {}
    total_solved = 0
    total_cubes = 0
    t_all = time.perf_counter()
    for sz, depth, count in configs:
        _, _, moves, face_ids, valid_acts = build_unified_rubik_spec(sz)
        solved_ref = tuple(face_ids)
        t0 = time.perf_counter()
        solved_cnt = 0
        lengths = []
        for _ in range(count):
            st = solved_ref
            last_key = None
            for _ in range(depth):
                cands = [a for a in valid_acts if (a // 18, (a % 18) // 3) != last_key]
                a = rng.choice(cands)
                p = moves[a]
                st = tuple(st[i] for i in p)
                last_key = (a // 18, (a % 18) // 3)
            sol = solve_rubik_complete(sz, st)
            replayed = _apply_seq_tuple(st, sol, moves)
            assert replayed == solved_ref, f"Replay verification failed on {sz}x{sz}"
            solved_cnt += 1
            lengths.append(len(sol))
        dt = time.perf_counter() - t0
        total_solved += solved_cnt
        total_cubes += count
        report[f"rubik_{sz}x{sz}"] = {
            "scramble_depth": depth,
            "count": count,
            "solved": solved_cnt,
            "solve_rate": solved_cnt / float(count),
            "avg_solution_len": float(np.mean(lengths)),
            "max_solution_len": int(max(lengths)),
            "avg_ms": (dt * 1000.0) / float(count),
        }
    report["overall"] = {
        "total_cubes": total_cubes,
        "total_solved": total_solved,
        "rubik_complete_solve_rate": total_solved / float(total_cubes),
        "total_seconds": time.perf_counter() - t_all,
    }
    return report


if __name__ == "__main__":
    import json

    rep = verify_100_cube_stress()
    print(json.dumps(rep, indent=2))

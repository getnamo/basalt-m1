from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

try:
    import chess
except ImportError:
    chess = None
import numpy as np

OBS_LENGTH = 160
GOAL_LENGTH = 154
ACTION_COUNT = 4672

ENV_RUBIK = 112
ENV_DRAUGHTS100 = 113
ENV_CHESS = 114

VAR_RUBIK_2 = 120
VAR_RUBIK_3 = 121
VAR_RUBIK_4 = 122
VAR_RUBIK_5 = 123
VAR_DRAUGHTS100 = 124
VAR_CHESS_STD = 125
VAR_CHESS_960 = 126
VAR_RUBIK_6 = 127
VAR_RUBIK_7 = 119

RUBIK_SIZE_TO_VAR: dict[int, int] = {
    2: VAR_RUBIK_2,
    3: VAR_RUBIK_3,
    4: VAR_RUBIK_4,
    5: VAR_RUBIK_5,
    6: VAR_RUBIK_6,
    7: VAR_RUBIK_7,
}

DRAUGHTS_DIRS = [(1, -1), (1, 1), (-1, -1), (-1, 1)]

CHESS_DIRS = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
]
CHESS_KNIGHTS = [
    (2, 1),
    (1, 2),
    (-1, 2),
    (-2, 1),
    (-2, -1),
    (-1, -2),
    (1, -2),
    (2, -1),
]


def _rubik_rotated(vec: tuple[int, int, int], axis: int) -> tuple[int, int, int]:
    res = list(vec)
    first = (axis + 1) % 3
    second = (axis + 2) % 3
    res[first] = -vec[second]
    res[second] = vec[first]
    return (res[0], res[1], res[2])


@lru_cache(maxsize=8)
def _build_rubik_tables(size: int) -> tuple[list[list[int]], list[int], list[int]]:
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

    sticker_index = {st: i for i, st in enumerate(stickers)}
    num_stickers = len(stickers)
    moves: list[list[int]] = []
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
            q = list(range(num_stickers))
            for idx, (pos, norm) in enumerate(stickers):
                if pos[axis] == target_coord:
                    moved = (_rubik_rotated(pos, axis), _rubik_rotated(norm, axis))
                    dest = sticker_index[moved]
                    q[dest] = idx
            h = [q[q[i]] for i in range(num_stickers)]
            t3 = [q[h[i]] for i in range(num_stickers)]
            base_action = depth * 18 + face * 3
            while len(moves) < base_action + 3:
                moves.append([])
            moves[base_action + 0] = q
            moves[base_action + 1] = h
            moves[base_action + 2] = t3
            valid_actions.extend([base_action, base_action + 1, base_action + 2])

    return moves, face_ids, valid_actions


def rubik_inverse_action(action: int) -> int:
    slice_base = (action // 18) * 18
    rem = action % 18
    face = rem // 3
    turn = rem % 3
    return slice_base + face * 3 + (2 - turn)


def encode_rubik_packed_stickers(stickers: list[int]) -> list[int]:
    if len(stickers) % 2 != 0:
        raise ValueError(f"Expected even sticker count for 2-sticker packing, got {len(stickers)}")
    out: list[int] = []
    for i in range(0, len(stickers), 2):
        s0 = int(stickers[i]) - 1
        s1 = int(stickers[i + 1]) - 1
        if not (0 <= s0 < 6 and 0 <= s1 < 6):
            raise ValueError(f"Invalid Rubik sticker pair ({stickers[i]}, {stickers[i + 1]})")
        out.append(8 + s0 * 6 + s1)
    return out


def decode_rubik_packed_stickers(tokens: list[int], size: int) -> list[int]:
    n_pairs = (6 * size * size) // 2
    out: list[int] = []
    for tok in tokens[:n_pairs]:
        v = int(tok) - 8
        if not (0 <= v < 36):
            raise ValueError(f"Invalid packed Rubik token {tok}")
        out.append((v // 6) + 1)
        out.append((v % 6) + 1)
    return out


class RubikEnv:
    env_name = "rubik"
    is_two_player = False

    def __init__(self, size: int = 3, stickers: list[int] | None = None) -> None:
        if size not in (2, 3, 4, 5, 6, 7):
            raise ValueError(f"Unsupported Rubik size: {size}")
        self.size = size
        self.moves_table, solved_stickers, self.valid_actions = _build_rubik_tables(size)
        self._solved_stickers = solved_stickers
        self.stickers = list(stickers) if stickers is not None else list(solved_stickers)
        self.steps_taken = 0

    def clone(self) -> "RubikEnv":
        env = RubikEnv(self.size, self.stickers)
        env.steps_taken = self.steps_taken
        return env

    @property
    def is_solved(self) -> bool:
        return self.stickers == self._solved_stickers

    @property
    def outcome(self) -> str:
        return "solved" if self.is_solved else "ongoing"

    def legal_actions(self) -> list[int]:
        return [] if self.is_solved else list(self.valid_actions)

    def step(self, action: int) -> tuple[str, bool]:
        perm = self.moves_table[action]
        prev = self.stickers
        self.stickers = [prev[idx] for idx in perm]
        self.steps_taken += 1
        return self.outcome, False

    def is_tactical(self, action: int) -> bool:
        return False

    def encode_obs(self) -> list[int]:
        obs = [0] * OBS_LENGTH
        obs[0] = ENV_RUBIK
        obs[1] = RUBIK_SIZE_TO_VAR[self.size]
        if self.size <= 5:
            n = len(self.stickers)
            obs[2 : 2 + n] = self.stickers
        else:
            packed = encode_rubik_packed_stickers(self.stickers)
            obs[2 : 2 + len(packed)] = packed
        return obs

    def encode_goal(self, solver_to_move: bool = True) -> list[int]:
        goal = [0] * GOAL_LENGTH
        goal[0] = ENV_RUBIK
        goal[1] = RUBIK_SIZE_TO_VAR[self.size]
        if self.size <= 5:
            n = len(self._solved_stickers)
            goal[2 : 2 + n] = self._solved_stickers
        else:
            packed = encode_rubik_packed_stickers(self._solved_stickers)
            goal[2 : 2 + len(packed)] = packed
        return goal

    @classmethod
    def scramble(cls, size: int, depth: int, rng: random.Random) -> tuple["RubikEnv", list[int]]:
        env = cls(size=size)
        applied: list[int] = []
        last_key: tuple[int, int] | None = None
        for _ in range(depth):
            cands = [
                a
                for a in env.valid_actions
                if (a // 18, (a % 18) // 3) != last_key
            ]
            a = rng.choice(cands)
            env.step(a)
            applied.append(a)
            last_key = (a // 18, (a % 18) // 3)
        env.steps_taken = 0
        solution = [rubik_inverse_action(a) for a in reversed(applied)]
        return env, solution


@lru_cache(maxsize=1)
def _draughts_coords() -> tuple[list[tuple[int, int]], dict[tuple[int, int], int]]:
    sq_to_rc: list[tuple[int, int]] = []
    rc_to_sq: dict[tuple[int, int], int] = {}
    for sq in range(50):
        r = sq // 5
        c = 2 * (sq % 5) + (1 if r % 2 == 0 else 0)
        sq_to_rc.append((r, c))
        rc_to_sq[(r, c)] = sq
    return sq_to_rc, rc_to_sq


class Draughts100Env:
    env_name = "draughts100"
    is_two_player = True
    # Piece codes on internal board: 0 empty, 1 own man, 2 own king, 3 opp man, 4 opp king
    # Unified vocab tokens: 8 empty, 9 own man, 10 own king, 11 opp man, 12 opp king

    def __init__(
        self,
        board: list[int] | None = None,
        first_player_to_move: bool = True,
        active_jump_square: int = -1,
        captured_mask: int = 0,
        quiet_plies: int = 0,
    ) -> None:
        if board is None:
            b = [0] * 50
            for sq in range(20):
                b[sq] = 1
            for sq in range(30, 50):
                b[sq] = 3
            self.board = b
        else:
            self.board = list(board)
        self.first_player_to_move = first_player_to_move
        self.active_jump_square = active_jump_square
        self.captured_mask = captured_mask
        self.quiet_plies = quiet_plies
        self.history: dict[tuple[tuple[int, ...], bool], int] = {}
        self._cached_moves_key: tuple[tuple[int, ...], int, int] | None = None
        self._cached_moves_val: dict[int, tuple[int, int, int, int, bool]] | None = None
        self._record_pos()
        self.outcome = self._evaluate_initial_outcome()

    def clone(self) -> "Draughts100Env":
        env = Draughts100Env.__new__(Draughts100Env)
        env.board = list(self.board)
        env.first_player_to_move = self.first_player_to_move
        env.active_jump_square = self.active_jump_square
        env.captured_mask = self.captured_mask
        env.quiet_plies = self.quiet_plies
        env.history = dict(self.history)
        env.outcome = self.outcome
        env._cached_moves_key = self._cached_moves_key
        env._cached_moves_val = self._cached_moves_val
        return env

    def _record_pos(self) -> int:
        key = (tuple(self.board), self.first_player_to_move)
        cnt = self.history.get(key, 0) + 1
        self.history[key] = cnt
        return cnt

    def _evaluate_initial_outcome(self) -> str:
        if self.quiet_plies >= 80:
            return "draw"
        if not self._legal_moves_internal():
            return "side_to_move_lost"
        return "ongoing"

    @staticmethod
    def encode_action(from_sq: int, dir_idx: int, dist: int) -> int:
        return from_sq * 36 + dir_idx * 9 + (dist - 1)

    def _capture_chains_from(
        self, board: list[int], sq: int, piece: int, captured_mask: int
    ) -> list[list[tuple[int, int, int, int, int]]]:
        sq_to_rc, rc_to_sq = _draughts_coords()
        r, c = sq_to_rc[sq]
        chains: list[list[tuple[int, int, int, int, int]]] = []
        for d_idx, (dr, dc) in enumerate(DRAUGHTS_DIRS):
            if piece == 1:
                mr, mc = r + dr, c + dc
                lr, lc = r + 2 * dr, c + 2 * dc
                mid_sq = rc_to_sq.get((mr, mc))
                land_sq = rc_to_sq.get((lr, lc))
                if (
                    mid_sq is not None
                    and land_sq is not None
                    and board[mid_sq] in (3, 4)
                    and ((captured_mask >> mid_sq) & 1) == 0
                    and board[land_sq] == 0
                ):
                    new_board = list(board)
                    new_board[sq] = 0
                    new_board[land_sq] = piece
                    new_mask = captured_mask | (1 << mid_sq)
                    step_info = (sq, d_idx, 2, land_sq, mid_sq)
                    sub = self._capture_chains_from(new_board, land_sq, piece, new_mask)
                    if sub:
                        for tail in sub:
                            chains.append([step_info] + tail)
                    else:
                        chains.append([step_info])
            elif piece == 2:
                dist = 1
                enemy_sq: int | None = None
                while dist <= 9:
                    nr, nc = r + dr * dist, c + dc * dist
                    nsq = rc_to_sq.get((nr, nc))
                    if nsq is None:
                        break
                    val = board[nsq]
                    if ((captured_mask >> nsq) & 1) == 1:
                        break
                    if val in (1, 2):
                        break
                    if val in (3, 4):
                        if enemy_sq is not None:
                            break
                        enemy_sq = nsq
                        dist += 1
                        continue
                    if enemy_sq is not None:
                        new_board = list(board)
                        new_board[sq] = 0
                        new_board[nsq] = piece
                        new_mask = captured_mask | (1 << enemy_sq)
                        step_info = (sq, d_idx, dist, nsq, enemy_sq)
                        sub = self._capture_chains_from(new_board, nsq, piece, new_mask)
                        if sub:
                            for tail in sub:
                                chains.append([step_info] + tail)
                        else:
                            chains.append([step_info])
                    dist += 1
        return chains

    def _legal_moves_internal(self) -> dict[int, tuple[int, int, int, int, bool]]:
        # Returns action_id -> (from_sq, land_sq, captured_sq_or_-1, is_quiet_man, is_turn_end)
        c_key = (tuple(self.board), self.active_jump_square, self.captured_mask)
        if getattr(self, "_cached_moves_key", None) == c_key and self._cached_moves_val is not None:
            return self._cached_moves_val
        if self.active_jump_square >= 0:
            sq = self.active_jump_square
            piece = self.board[sq]
            chains = self._capture_chains_from(self.board, sq, piece, self.captured_mask)
            if not chains:
                self._cached_moves_key = c_key
                self._cached_moves_val = {}
                return {}
            max_len = max(len(ch) for ch in chains)
            out: dict[int, tuple[int, int, int, int, bool]] = {}
            for ch in chains:
                if len(ch) == max_len:
                    fsq, d_idx, dist, lsq, csq = ch[0]
                    act = self.encode_action(fsq, d_idx, dist)
                    out[act] = (fsq, lsq, csq, 0, len(ch) == 1)
            self._cached_moves_key = c_key
            self._cached_moves_val = out
            return out

        all_chains: list[list[tuple[int, int, int, int, int]]] = []
        for sq, piece in enumerate(self.board):
            if piece in (1, 2):
                all_chains.extend(self._capture_chains_from(self.board, sq, piece, 0))
        if all_chains:
            max_len = max(len(ch) for ch in all_chains)
            out = {}
            for ch in all_chains:
                if len(ch) == max_len:
                    fsq, d_idx, dist, lsq, csq = ch[0]
                    act = self.encode_action(fsq, d_idx, dist)
                    out[act] = (fsq, lsq, csq, 0, len(ch) == 1)
            self._cached_moves_key = c_key
            self._cached_moves_val = out
            return out

        sq_to_rc, rc_to_sq = _draughts_coords()
        quiet: dict[int, tuple[int, int, int, int, bool]] = {}
        for sq, piece in enumerate(self.board):
            if piece == 0 or piece in (3, 4):
                continue
            r, c = sq_to_rc[sq]
            if piece == 1:
                for d_idx in (0, 1):
                    dr, dc = DRAUGHTS_DIRS[d_idx]
                    lsq = rc_to_sq.get((r + dr, c + dc))
                    if lsq is not None and self.board[lsq] == 0:
                        act = self.encode_action(sq, d_idx, 1)
                        quiet[act] = (sq, lsq, -1, 1, True)
            else:
                for d_idx, (dr, dc) in enumerate(DRAUGHTS_DIRS):
                    for dist in range(1, 10):
                        lsq = rc_to_sq.get((r + dr * dist, c + dc * dist))
                        if lsq is None or self.board[lsq] != 0:
                            break
                        act = self.encode_action(sq, d_idx, dist)
                        quiet[act] = (sq, lsq, -1, 0, True)
        self._cached_moves_key = c_key
        self._cached_moves_val = quiet
        return quiet

    def legal_actions(self) -> list[int]:
        if self.outcome != "ongoing":
            return []
        return sorted(self._legal_moves_internal().keys())

    def is_tactical(self, action: int) -> bool:
        moves = self._legal_moves_internal()
        info = moves.get(action)
        if info is None:
            return False
        _, lsq, csq, is_quiet_man, _ = info
        return csq >= 0 or (is_quiet_man == 1 and lsq >= 45)

    def _flip(self) -> None:
        new_b = [0] * 50
        for sq, p in enumerate(self.board):
            if p == 0:
                continue
            flipped_p = p + 2 if p <= 2 else p - 2
            new_b[49 - sq] = flipped_p
        self.board = new_b
        self.first_player_to_move = not self.first_player_to_move

    def step(self, action: int) -> tuple[str, bool]:
        if self.outcome != "ongoing":
            return self.outcome, False
        moves = self._legal_moves_internal()
        info = moves.get(action)
        if info is None:
            raise ValueError(f"Illegal Draughts100 action: {action}")
        fsq, lsq, csq, is_quiet_man, turn_end = info
        piece = self.board[fsq]
        self.board[fsq] = 0
        self.board[lsq] = piece
        if csq >= 0:
            self.captured_mask |= 1 << csq
            self.quiet_plies = 0
        elif is_quiet_man == 1:
            self.quiet_plies = 0
        else:
            self.quiet_plies += 1

        if not turn_end:
            self.active_jump_square = lsq
            return "ongoing", False

        if self.captured_mask:
            for msq in range(50):
                if (self.captured_mask >> msq) & 1:
                    self.board[msq] = 0
            self.captured_mask = 0
        self.active_jump_square = -1
        if self.board[lsq] == 1 and lsq >= 45:
            self.board[lsq] = 2

        self._flip()
        reps = self._record_pos()
        if self.quiet_plies >= 80 or reps >= 3:
            self.outcome = "draw"
        elif not self._legal_moves_internal():
            self.outcome = "side_to_move_lost"
        else:
            self.outcome = "ongoing"
        return self.outcome, True

    def encode_obs(self) -> list[int]:
        obs = [0] * OBS_LENGTH
        obs[0] = ENV_DRAUGHTS100
        obs[1] = VAR_DRAUGHTS100
        for sq in range(50):
            obs[2 + sq] = 8 + self.board[sq]
        obs[52] = 13 if self.active_jump_square < 0 else (14 + self.active_jump_square)
        obs[53] = 64 + min(self.quiet_plies // 10, 8)
        obs[54] = 73 if self.first_player_to_move else 74
        return obs

    def encode_goal(self, solver_to_move: bool = True) -> list[int]:
        goal = [0] * GOAL_LENGTH
        goal[0] = ENV_DRAUGHTS100
        goal[1] = VAR_DRAUGHTS100
        goal[2] = 73 if solver_to_move else 74
        goal[3] = 10
        return goal

    def heuristic_eval(self) -> float:
        if self.outcome == "side_to_move_lost":
            return -1000.0
        if self.outcome == "draw":
            return 0.0
        score = 0.0
        for sq, p in enumerate(self.board):
            if p == 1:
                score += 1.0 + 0.04 * (sq // 5)
            elif p == 2:
                score += 3.3
            elif p == 3:
                score -= 1.0 + 0.04 * (9 - sq // 5)
            elif p == 4:
                score -= 3.3
        return score


def draughts100_tactical_eval(env: Draughts100Env) -> float:
    if env.outcome == "side_to_move_lost":
        return -1000.0
    if env.outcome == "draw":
        return 0.0
    score = 0.0
    own_pieces = 0
    opp_pieces = 0
    own_kings = 0
    opp_kings = 0
    sq_to_rc, _ = _draughts_coords()
    for sq, p in enumerate(env.board):
        if p == 0:
            continue
        r, c = sq_to_rc[sq]
        center_bonus = 0.03 * (4.5 - abs(c - 4.5))
        if p == 1:
            own_pieces += 1
            promo_bonus = 0.35 if r == 8 else (0.12 if r == 7 else 0.0)
            score += 1.0 + 0.04 * r + center_bonus + promo_bonus
        elif p == 2:
            own_pieces += 1
            own_kings += 1
            main_diag = 0.12 if (abs(r - c) <= 1 or abs((r + c) - 9) <= 1) else 0.0
            score += 3.35 + center_bonus + main_diag
        elif p == 3:
            opp_pieces += 1
            promo_bonus = 0.35 if r == 1 else (0.12 if r == 2 else 0.0)
            score -= 1.0 + 0.04 * (9 - r) + center_bonus + promo_bonus
        elif p == 4:
            opp_pieces += 1
            opp_kings += 1
            main_diag = 0.12 if (abs(r - c) <= 1 or abs((r + c) - 9) <= 1) else 0.0
            score -= 3.35 + center_bonus + main_diag
    if own_pieces + opp_pieces <= 8 and own_kings != opp_kings:
        score += 0.35 * float(own_kings - opp_kings)
    return score


def solve_draughts100_qsearch(
    env: Draughts100Env,
    depth: int = 4,
    max_q_depth: int = 6,
    max_nodes: int = 4500,
) -> tuple[int | None, float]:
    actions = env.legal_actions()
    if not actions:
        return None, -1000.0 if env.outcome == "side_to_move_lost" else 0.0
    if depth <= 0:
        return actions[0], draughts100_tactical_eval(env)

    tt: dict[tuple[tuple[int, ...], bool, int, int], tuple[int, int, float, int | None]] = {}
    tt_exact, tt_lower, tt_upper = 0, 1, 2
    max_tt_entries = 40_000
    nodes_used = 0
    abort_search = False

    def _ordered_moves(node: Draughts100Env, tt_move: int | None = None) -> list[int]:
        raw = node._legal_moves_internal()
        if not raw:
            return []
        acts = sorted(raw.keys())
        acts.sort(
            key=lambda a: (
                0 if a == tt_move else 1,
                0 if raw[a][2] >= 0 else (1 if (raw[a][3] == 1 and raw[a][1] >= 45) else 2),
                -raw[a][1] if raw[a][3] == 1 else 0,
            )
        )
        return acts

    def _qsearch(node: Draughts100Env, q_rem: int, alpha: float, beta: float) -> float:
        nonlocal nodes_used, abort_search
        nodes_used += 1
        if nodes_used >= max_nodes:
            abort_search = True
            return draughts100_tactical_eval(node)
        if node.outcome == "side_to_move_lost":
            return -1000.0 - float(q_rem)
        if node.outcome == "draw":
            return 0.0
        raw = node._legal_moves_internal()
        if not raw:
            return -1000.0 - float(q_rem)
        has_mandatory_capture = node.active_jump_square >= 0 or any(info[2] >= 0 for info in raw.values())
        if not has_mandatory_capture:
            stand = draughts100_tactical_eval(node)
            if stand >= beta:
                return beta
            if stand > alpha:
                alpha = stand
            if q_rem <= 0:
                return alpha
            tactical_acts = [a for a, info in raw.items() if info[3] == 1 and info[1] >= 45]
            if not tactical_acts:
                return alpha
            best = alpha
            for a in sorted(tactical_acts)[:4]:
                nxt = node.clone()
                _, changed = nxt.step(a)
                val = -_qsearch(nxt, q_rem - 1, -beta, -alpha) if changed else _qsearch(nxt, q_rem, alpha, beta)
                if abort_search:
                    return best
                if val > best:
                    best = val
                if val > alpha:
                    alpha = val
                if alpha >= beta:
                    break
            return best

        if q_rem <= -3:
            return draughts100_tactical_eval(node)
        cap_acts = sorted(raw.keys())[:8]
        best = -1e9
        for a in cap_acts:
            nxt = node.clone()
            _, changed = nxt.step(a)
            next_q = q_rem - 1 if changed else q_rem
            val = -_qsearch(nxt, next_q, -beta, -alpha) if changed else _qsearch(nxt, next_q, alpha, beta)
            if abort_search:
                return best if best > -1e8 else draughts100_tactical_eval(node)
            if val > best:
                best = val
            if val > alpha:
                alpha = val
            if alpha >= beta:
                break
        return best

    def ab(node: Draughts100Env, d: int, alpha: float, beta: float) -> float:
        nonlocal nodes_used, abort_search
        nodes_used += 1
        if nodes_used >= max_nodes:
            abort_search = True
            return draughts100_tactical_eval(node)
        if node.outcome == "side_to_move_lost":
            return -1000.0 - float(d)
        if node.outcome == "draw":
            return 0.0
        if d <= 0:
            return _qsearch(node, max_q_depth, alpha, beta)

        orig_alpha = alpha
        key = (tuple(node.board), node.first_player_to_move, node.active_jump_square, node.captured_mask)
        reps = node.history.get((tuple(node.board), node.first_player_to_move), 0)
        tt_move: int | None = None
        if reps < 2 and key in tt:
            td, tflag, tval, tmv = tt[key]
            tt_move = tmv
            if td >= d:
                if tflag == tt_exact:
                    return tval
                if tflag == tt_lower and tval > alpha:
                    alpha = tval
                elif tflag == tt_upper and tval < beta:
                    beta = tval
                if alpha >= beta:
                    return tval

        acts = _ordered_moves(node, tt_move=tt_move)
        if not acts:
            return -1000.0 - float(d)

        best = -1e9
        best_m: int | None = acts[0]
        for a in acts[:16]:
            nxt = node.clone()
            _, changed = nxt.step(a)
            if changed:
                val = -ab(nxt, d - 1, -beta, -alpha)
            else:
                val = ab(nxt, d, alpha, beta)
            if abort_search:
                return best if best > -1e8 else draughts100_tactical_eval(node)
            if val > best:
                best = val
                best_m = a
            if val > alpha:
                alpha = val
            if alpha >= beta:
                break

        if not abort_search and reps < 2 and len(tt) < max_tt_entries:
            flag = tt_upper if best <= orig_alpha else (tt_lower if best >= beta else tt_exact)
            tt[key] = (d, flag, best, best_m)
        return best

    best_act = actions[0]
    best_val = draughts100_tactical_eval(env)
    start_d = 1 if depth >= 2 else depth
    for cur_d in range(start_d, depth + 1):
        abort_search = False
        cur_best_act = best_act
        cur_best_val = -1e9
        alpha = -1e9
        beta = 1e9
        ordered = _ordered_moves(env, tt_move=best_act)
        completed_root = True
        for a in ordered[:18]:
            nxt = env.clone()
            _, changed = nxt.step(a)
            val = -ab(nxt, cur_d - 1, -beta, -alpha) if changed else ab(nxt, cur_d, alpha, beta)
            if abort_search:
                completed_root = False
                break
            if val > cur_best_val:
                cur_best_val = val
                cur_best_act = a
            if val > alpha:
                alpha = val
        if completed_root and cur_best_val > -1e8:
            best_act = cur_best_act
            best_val = cur_best_val
        elif nodes_used >= max_nodes:
            break
    return best_act, best_val


def solve_draughts100(env: Draughts100Env, depth: int = 3, quiescence: bool = False) -> tuple[int | None, float]:
    if quiescence:
        return solve_draughts100_qsearch(env, depth=depth)
    actions = env.legal_actions()
    if not actions:
        return None, -1000.0 if env.outcome == "side_to_move_lost" else 0.0
    if depth <= 0:
        return actions[0], env.heuristic_eval()

    def ab(node: Draughts100Env, d: int, alpha: float, beta: float) -> float:
        if node.outcome == "side_to_move_lost":
            return -1000.0 - d
        if node.outcome == "draw":
            return 0.0
        if d == 0:
            return node.heuristic_eval()
        acts = node.legal_actions()
        best = -1e9
        for a in acts[:24]:
            nxt = node.clone()
            _, changed = nxt.step(a)
            if changed:
                val = -ab(nxt, d - 1, -beta, -alpha)
            else:
                val = ab(nxt, d, alpha, beta)
            if val > best:
                best = val
            if val > alpha:
                alpha = val
            if alpha >= beta:
                break
        return best

    best_act = actions[0]
    best_val = -1e9
    alpha = -1e9
    beta = 1e9
    ordered = sorted(actions, key=lambda a: 0 if env.is_tactical(a) else 1)
    for a in ordered[:24]:
        nxt = env.clone()
        _, changed = nxt.step(a)
        val = -ab(nxt, depth - 1, -beta, -alpha) if changed else ab(nxt, depth, alpha, beta)
        if val > best_val:
            best_val = val
            best_act = a
        if val > alpha:
            alpha = val
    return best_act, best_val


def generate_draughts100_puzzle(
    min_pieces: int,
    max_pieces: int,
    rng: random.Random,
    search_depth: int = 3,
) -> tuple[Draughts100Env, int, float, float]:
    # Returns (env, best_action, oracle_value_in_[-1,1], oracle_distance)
    for _ in range(50):
        total = rng.randint(min_pieces, max_pieces)
        n_opp = min(4, max(1, total // 4))
        n_own = max(1, total - n_opp)
        squares = rng.sample(range(50), min(50, n_own + n_opp))
        b = [0] * 50
        for sq in squares[:n_own]:
            r = sq // 5
            is_king = (r == 9) or (rng.random() < 0.45)
            b[sq] = 2 if is_king else 1
        for sq in squares[n_own:]:
            r = sq // 5
            is_king = (r == 0) or (rng.random() < 0.15)
            b[sq] = 4 if is_king else 3
        env = Draughts100Env(board=b)
        if env.outcome != "ongoing":
            continue
        act, val = solve_draughts100(env, depth=search_depth)
        if act is not None and val > 1.5:
            if val > 500.0:
                est_dist = max(1.0, float(1000.0 + search_depth - val) + 1.0)
                v_norm = 1.0
            else:
                est_dist = float(max(2, min(28, int(18.0 - min(14.0, val * 1.2)))))
                v_norm = float(max(-1.0, min(1.0, val / 6.0)))
            return env, act, v_norm, est_dist
    env = Draughts100Env()
    act, val = solve_draughts100(env, depth=2)
    return env, (act or env.legal_actions()[0]), 0.25, 16.0


def _chess_canonical_action(board: chess.Board, move: chess.Move) -> int:
    flip = not board.turn
    f_sq = move.from_square ^ 56 if flip else move.from_square
    if board.is_castling(move):
        if board.is_kingside_castling(move):
            king_dest = (6 if not flip else 62)
        else:
            king_dest = (2 if not flip else 58)
        dest_c = king_dest ^ 56 if flip else king_dest
        if dest_c != f_sq:
            t_sq = dest_c
        else:
            t_sq = move.to_square ^ 56 if flip else move.to_square
    else:
        t_sq = move.to_square ^ 56 if flip else move.to_square

    df = (t_sq % 8) - (f_sq % 8)
    dr = (t_sq // 8) - (f_sq // 8)
    if move.promotion is not None and move.promotion in (chess.KNIGHT, chess.BISHOP, chess.ROOK):
        promo_idx = {chess.KNIGHT: 0, chess.BISHOP: 1, chess.ROOK: 2}[move.promotion]
        return f_sq * 73 + 64 + promo_idx * 3 + df + 1
    if (dr, df) in CHESS_KNIGHTS:
        return f_sq * 73 + 56 + CHESS_KNIGHTS.index((dr, df))
    sgn_r = (1 if dr > 0 else (-1 if dr < 0 else 0))
    sgn_f = (1 if df > 0 else (-1 if df < 0 else 0))
    dir_idx = CHESS_DIRS.index((sgn_r, sgn_f))
    dist = max(abs(dr), abs(df))
    return f_sq * 73 + dir_idx * 7 + (dist - 1)


class ChessEnv:
    def __init__(self, board: chess.Board | None = None, chess960: bool = False, scharnagl: int = 518) -> None:
        if chess is None:
            raise ModuleNotFoundError("No module named 'chess'")
        self.chess960 = chess960
        self.scharnagl = scharnagl
        if board is not None:
            self.board = board.copy(stack=True)
            self.chess960 = bool(self.board.chess960)
        elif chess960:
            self.board = chess.Board.from_chess960_pos(scharnagl)
        else:
            self.board = chess.Board()
        self._amap_cache: dict[int, chess.Move] | None = None

    @property
    def env_name(self) -> str:
        return "chess960" if self.chess960 else "chess"

    is_two_player = True

    def clone(self, fast: bool = False) -> "ChessEnv":
        env = object.__new__(ChessEnv)
        env.chess960 = self.chess960
        env.scharnagl = self.scharnagl
        env.board = self.board.copy(stack=(not fast))
        env._amap_cache = None
        return env

    @property
    def outcome(self) -> str:
        if self.board.is_checkmate():
            return "side_to_move_lost"
        if (
            self.board.is_stalemate()
            or self.board.is_insufficient_material()
            or self.board.is_fifty_moves()
            or self.board.is_repetition(3)
        ):
            return "draw"
        return "ongoing"

    def legal_action_map(self) -> dict[int, chess.Move]:
        if self._amap_cache is not None:
            return self._amap_cache
        if self.outcome != "ongoing":
            self._amap_cache = {}
            return self._amap_cache
        self._amap_cache = {_chess_canonical_action(self.board, mv): mv for mv in self.board.legal_moves}
        return self._amap_cache

    def legal_actions(self) -> list[int]:
        return sorted(self.legal_action_map().keys())

    def is_tactical(self, action: int) -> bool:
        mv = self.legal_action_map().get(action)
        if mv is None:
            return False
        return self.board.is_capture(mv) or self.board.gives_check(mv) or mv.promotion is not None

    def step(self, action: int) -> tuple[str, bool]:
        mv = self.legal_action_map().get(action)
        if mv is None:
            raise ValueError(f"Illegal Chess action: {action}")
        self.board.push(mv)
        self._amap_cache = None
        return self.outcome, True

    def encode_obs(self) -> list[int]:
        obs = [0] * OBS_LENGTH
        obs[0] = ENV_CHESS
        obs[1] = VAR_CHESS_960 if self.chess960 else VAR_CHESS_STD
        flip = not self.board.turn
        for sq in range(64):
            c_sq = sq ^ 56 if flip else sq
            piece = self.board.piece_at(sq)
            if piece is None:
                tok = 0
            elif piece.color == self.board.turn:
                tok = piece.piece_type  # 1..6
            else:
                tok = 6 + piece.piece_type  # 7..12
            obs[2 + c_sq] = 75 + tok
        own_ks = self.board.has_kingside_castling_rights(self.board.turn)
        own_qs = self.board.has_queenside_castling_rights(self.board.turn)
        opp_ks = self.board.has_kingside_castling_rights(not self.board.turn)
        opp_qs = self.board.has_queenside_castling_rights(not self.board.turn)
        bits = [own_ks, own_qs, opp_ks, opp_qs]
        for i, b in enumerate(bits):
            obs[66 + i] = 75 + 13 + (1 if b else 0)
        ep = self.board.ep_square
        obs[70] = 75 + (15 if ep is None else (16 + chess.square_file(ep)))
        obs[71] = 75 + 24 + min(self.board.halfmove_clock // 10, 9)
        reps = 3 if self.board.is_repetition(3) else (2 if self.board.is_repetition(2) else 1)
        obs[72] = 75 + 34 + (reps - 1)
        return obs

    def encode_goal(self, solver_to_move: bool = True) -> list[int]:
        goal = [0] * GOAL_LENGTH
        goal[0] = ENV_CHESS
        goal[1] = VAR_CHESS_960 if self.chess960 else VAR_CHESS_STD
        goal[2] = 76 if solver_to_move else 82
        goal[3] = 81
        return goal

    def heuristic_eval(self) -> float:
        if self.board.is_checkmate():
            return -1000.0
        if self.outcome == "draw":
            return 0.0
        vals = {
            chess.PAWN: 1.0,
            chess.KNIGHT: 3.2,
            chess.BISHOP: 3.3,
            chess.ROOK: 5.0,
            chess.QUEEN: 9.0,
            chess.KING: 0.0,
        }
        score = 0.0
        for _, p in self.board.piece_map().items():
            v = vals[p.piece_type]
            score += v if p.color == self.board.turn else -v
        return score


def solve_chess(env: ChessEnv, depth: int = 3) -> tuple[int | None, float]:
    if chess is None:
        raise ModuleNotFoundError("No module named 'chess'")
    amap = env.legal_action_map()
    if not amap:
        return None, -1000.0 if env.board.is_checkmate() else 0.0

    def ab(b: chess.Board, d: int, alpha: float, beta: float) -> float:
        if b.is_checkmate():
            return -1000.0 - d
        if b.is_stalemate() or b.is_insufficient_material() or b.is_fifty_moves() or b.is_repetition(3):
            return 0.0
        if d == 0:
            vals = {chess.PAWN: 1.0, chess.KNIGHT: 3.2, chess.BISHOP: 3.3, chess.ROOK: 5.0, chess.QUEEN: 9.0, chess.KING: 0.0}
            s = 0.0
            for _, p in b.piece_map().items():
                v = vals[p.piece_type]
                s += v if p.color == b.turn else -v
            if abs(s) >= 2.5:
                strong_color = b.turn if s > 0 else (not b.turn)
                wk = b.king(not strong_color)
                sk = b.king(strong_color)
                if wk is not None and sk is not None:
                    wf, wr = chess.square_file(wk), chess.square_rank(wk)
                    edge_dist = min(wf, 7 - wf) + min(wr, 7 - wr)
                    k_dist = chess.square_distance(sk, wk)
                    bonus = 0.04 * (6 - edge_dist) + 0.02 * (7 - k_dist)
                    s += bonus if s > 0 else -bonus
            return s
        moves = sorted(
            b.legal_moves,
            key=lambda m: (0 if b.gives_check(m) else (1 if b.is_capture(m) else 2)),
        )
        best = -1e9
        for m in moves[:28]:
            b.push(m)
            val = -ab(b, d - 1, -beta, -alpha)
            b.pop()
            if val > best:
                best = val
            if val > alpha:
                alpha = val
            if alpha >= beta:
                break
        return best

    items = sorted(
        amap.items(),
        key=lambda kv: (0 if env.board.gives_check(kv[1]) else (1 if env.board.is_capture(kv[1]) else 2)),
    )
    best_act = items[0][0]
    best_val = -1e9
    alpha = -1e9
    b_copy = env.board.copy(stack=False)
    for act, mv in items[:28]:
        b_copy.push(mv)
        val = -ab(b_copy, depth - 1, -1e9, -alpha)
        b_copy.pop()
        if val > best_val:
            best_val = val
            best_act = act
        if val > alpha:
            alpha = val
    return best_act, best_val


def chess_piece_count(board_or_obs: Any) -> int:
    if chess is not None and isinstance(board_or_obs, chess.Board):
        return int(len(board_or_obs.piece_map()))
    if isinstance(board_or_obs, ChessEnv):
        return int(len(board_or_obs.board.piece_map()))
    arr = list(board_or_obs)
    if len(arr) >= 66 and int(arr[0]) == ENV_CHESS:
        return sum(1 for tok in arr[2:66] if 76 <= int(tok) <= 87)
    return 0


def chess_phase_bucket(piece_count_or_board: Any) -> int:
    pc = int(piece_count_or_board) if isinstance(piece_count_or_board, (int, np.integer)) else chess_piece_count(piece_count_or_board)
    if pc <= 0:
        return 0
    return max(0, min(7, (pc - 1) // 4))


def chess_material_balance_cp(board: chess.Board) -> float:
    if chess is None:
        return 0.0
    vals = {
        chess.PAWN: 100.0,
        chess.KNIGHT: 320.0,
        chess.BISHOP: 330.0,
        chess.ROOK: 500.0,
        chess.QUEEN: 900.0,
        chess.KING: 0.0,
    }
    score = 0.0
    for _, p in board.piece_map().items():
        v = vals[p.piece_type]
        score += v if p.color == board.turn else -v
    return score


def native_chess_qsearch(board: chess.Board, max_q_depth: int = 4) -> float:
    if chess is None:
        return 0.0
    vals = {
        chess.PAWN: 100.0,
        chess.KNIGHT: 320.0,
        chess.BISHOP: 330.0,
        chess.ROOK: 500.0,
        chess.QUEEN: 900.0,
        chess.KING: 0.0,
    }

    def _static_cp(b: chess.Board) -> float:
        s = 0.0
        for _, p in b.piece_map().items():
            v = vals[p.piece_type]
            s += v if p.color == b.turn else -v
        return s

    def _qs(b: chess.Board, d_rem: int, alpha: float, beta: float) -> float:
        if b.is_checkmate():
            return -10000.0 - float(d_rem)
        if b.is_stalemate() or b.is_insufficient_material() or b.is_fifty_moves():
            return 0.0
        in_check = b.is_check()
        if not in_check:
            stand = _static_cp(b)
            if stand >= beta:
                return beta
            if stand > alpha:
                alpha = stand
            if d_rem <= 0:
                return alpha
            cands = [
                m
                for m in b.legal_moves
                if b.is_capture(m) or m.promotion is not None
            ]
        else:
            if d_rem <= -2:
                return _static_cp(b)
            cands = list(b.legal_moves)

        cands.sort(
            key=lambda m: (
                vals.get(b.piece_at(m.to_square).piece_type, 0.0)
                if b.piece_at(m.to_square) is not None
                else (100.0 if b.is_en_passant(m) else 0.0)
            )
            + (800.0 if m.promotion == chess.QUEEN else 0.0),
            reverse=True,
        )
        best = -1e9 if in_check else alpha
        for m in cands[:16]:
            b.push(m)
            val = -_qs(b, d_rem - 1, -beta, -alpha)
            b.pop()
            if val > best:
                best = val
            if val > alpha:
                alpha = val
            if alpha >= beta:
                break
        return best

    b_copy = board.copy(stack=False)
    return float(_qs(b_copy, max_q_depth, -1e9, 1e9))


def generate_chess_puzzle(
    chess960: bool,
    difficulty: int,
    rng: random.Random,
    search_depth: int | None = None,
) -> tuple[ChessEnv, int, float, float]:
    if chess is None:
        raise ModuleNotFoundError("No module named 'chess'")
    # difficulty: 1=mate-in-1, 2=forced mate-in-2 (excluding mate-in-1), 3=rapid tactical with Black defenders
    scharnagl = rng.randint(0, 959) if chess960 else 518
    edge_squares = [0, 1, 2, 3, 4, 5, 6, 7, 56, 57, 58, 59, 60, 61, 62, 63, 8, 15, 16, 23, 24, 31, 32, 39, 40, 47, 48, 55]
    max_tries = 50 if difficulty >= 2 else 30
    for _ in range(max_tries):
        b = chess.Board(chess960=chess960)
        b.clear()
        bk = rng.choice(edge_squares) if difficulty <= 2 else rng.randint(0, 63)
        wk_cands = [s for s in range(64) if s != bk and chess.square_distance(s, bk) >= 2 and (difficulty > 1 or chess.square_distance(s, bk) <= 4)]
        if not wk_cands:
            continue
        wk = rng.choice(wk_cands)
        b.set_piece_at(wk, chess.Piece(chess.KING, chess.WHITE))
        b.set_piece_at(bk, chess.Piece(chess.KING, chess.BLACK))
        heavy = rng.choice([chess.QUEEN, chess.ROOK])
        if difficulty == 1:
            extra_types = [heavy, rng.choice([chess.QUEEN, chess.ROOK])]
        elif difficulty == 2:
            extra_types = [heavy] + [rng.choice([chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]) for _ in range(rng.randint(1, 2))]
        else:
            extra_types = [heavy] + [rng.choice([chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN]) for _ in range(rng.randint(2, 3))]
        occ = {wk, bk}
        for pt in extra_types:
            sq = rng.randint(8, 55)
            if sq in occ:
                continue
            occ.add(sq)
            b.set_piece_at(sq, chess.Piece(pt, chess.WHITE))
        if difficulty >= 3 and rng.random() < 0.6:
            sq = rng.randint(8, 55)
            if sq not in occ:
                occ.add(sq)
                b.set_piece_at(sq, chess.Piece(rng.choice([chess.PAWN, chess.KNIGHT]), chess.BLACK))
        b.turn = chess.WHITE
        if not b.is_valid():
            continue
        env = ChessEnv(board=b, chess960=chess960, scharnagl=scharnagl)
        if env.outcome != "ongoing":
            continue
        if difficulty == 1:
            act, val = solve_chess(env, depth=1)
            if act is not None and val > 500.0:
                return env, act, 1.0, 1.0
        elif difficulty == 2:
            _, v1 = solve_chess(env, depth=1)
            if v1 > 500.0:
                continue
            search_d = 3 if search_depth is None else max(3, search_depth)
            act, val = solve_chess(env, depth=search_d)
            if act is not None and val > 500.0:
                plies_to_mate = max(2, int(round(1000.0 + search_d - val)))
                est_dist = float((plies_to_mate + 1) // 2)
                return env, act, 1.0, est_dist
        else:
            _, v1 = solve_chess(env, depth=1)
            if v1 > 500.0:
                continue
            search_d = 2 if search_depth is None else search_depth
            act, val = solve_chess(env, depth=search_d)
            if act is not None and val > 5.0:
                if val > 500.0:
                    plies_to_mate = max(2, int(round(1000.0 + search_d - val)))
                    est_dist = float((plies_to_mate + 1) // 2)
                    v_norm = 1.0
                else:
                    est_dist = float(max(2, min(14, int(14.0 - min(10.0, val)))))
                    v_norm = float(max(-1.0, min(1.0, val / 10.0)))
                return env, act, v_norm, est_dist

    # Fallback: clean K+Q+R vs K endgame
    b = chess.Board(chess960=chess960)
    b.clear()
    b.set_piece_at(chess.H8, chess.Piece(chess.KING, chess.BLACK))
    b.set_piece_at(chess.F6, chess.Piece(chess.KING, chess.WHITE))
    b.set_piece_at(chess.G5, chess.Piece(chess.QUEEN, chess.WHITE))
    b.set_piece_at(chess.A1, chess.Piece(chess.ROOK, chess.WHITE))
    b.turn = chess.WHITE
    env = ChessEnv(board=b, chess960=chess960, scharnagl=scharnagl)
    act, val = solve_chess(env, depth=1)
    return env, (act or env.legal_actions()[0]), 1.0, 2.0


@dataclass
class CurriculumTierSpec:
    tier: int
    name: str
    rubik_sizes: list[int]
    rubik_depths: tuple[int, int]
    draughts_pieces: tuple[int, int]
    chess_difficulty: int
    include_chess960: bool
    difficulty_label: str


CURRICULUM_TIERS: list[CurriculumTierSpec] = [
    CurriculumTierSpec(1, "ckpt-01", [2], (1, 2), (2, 3), 1, False, "easy"),
    CurriculumTierSpec(2, "ckpt-02", [2], (2, 4), (3, 4), 1, False, "easy"),
    CurriculumTierSpec(3, "ckpt-03", [2, 3], (1, 3), (4, 5), 2, True, "easy"),
    CurriculumTierSpec(4, "ckpt-04", [3], (2, 5), (5, 6), 2, True, "easy"),
    CurriculumTierSpec(5, "ckpt-05", [3], (4, 7), (6, 8), 2, True, "medium"),
    CurriculumTierSpec(6, "ckpt-06", [3, 4], (2, 5), (8, 12), 2, True, "medium"),
    CurriculumTierSpec(7, "ckpt-07", [4], (2, 5), (10, 14), 3, True, "medium"),
    CurriculumTierSpec(8, "ckpt-08", [4], (4, 7), (12, 18), 3, True, "medium"),
    CurriculumTierSpec(9, "ckpt-09", [4, 5], (2, 5), (14, 20), 3, True, "hard"),
    CurriculumTierSpec(10, "ckpt-10", [5], (3, 6), (16, 22), 3, True, "hard"),
    CurriculumTierSpec(11, "ckpt-11", [5], (5, 8), (18, 24), 3, True, "hard"),
    CurriculumTierSpec(12, "ckpt-12", [2, 3, 4, 5], (4, 10), (4, 24), 3, True, "hard"),
]


@dataclass
class TrajectorySample:
    obs_seq: list[list[int]]
    actions: list[int]
    turn_changed: list[bool]
    goal_tokens: list[int]
    is_two_player: bool
    is_decisive: bool
    winner_to_move: list[bool]
    loser_to_move: list[bool]
    env_name: str
    oracle_distances: list[float]
    oracle_values: list[float]
    is_tactical: list[bool]


def _pick_tier_with_replay(max_tier: int, rng: random.Random) -> CurriculumTierSpec:
    if max_tier <= 1 or rng.random() < 0.70:
        return CURRICULUM_TIERS[max_tier - 1]
    replay_idx = rng.randint(0, max_tier - 2)
    return CURRICULUM_TIERS[replay_idx]


def generate_trajectory(
    tier_spec: CurriculumTierSpec,
    env_kind: str,
    rng: random.Random,
    horizon: int = 8,
) -> TrajectorySample:
    if env_kind == "rubik":
        size = rng.choice(tier_spec.rubik_sizes)
        d_lo, d_hi = tier_spec.rubik_depths
        depth = rng.randint(d_lo, max(d_lo, min(d_hi, horizon)))
        env, sol = RubikEnv.scramble(size=size, depth=depth, rng=rng)
        goal = env.encode_goal(solver_to_move=True)
        obs_seq = [env.encode_obs()]
        acts: list[int] = []
        t_chg: list[bool] = []
        d_rem = [float(len(sol))]
        vals = [max(-1.0, 1.0 - 2.0 * float(len(sol)) / 20.0)]
        tac = []
        for idx, a in enumerate(sol[:horizon]):
            acts.append(a)
            tac.append(False)
            out, chg = env.step(a)
            t_chg.append(chg)
            obs_seq.append(env.encode_obs())
            rem = max(0, len(sol) - (idx + 1))
            d_rem.append(float(rem))
            vals.append(1.0 if out == "solved" else max(-1.0, 1.0 - 2.0 * float(rem) / 20.0))
        return TrajectorySample(
            obs_seq=obs_seq,
            actions=acts,
            turn_changed=t_chg,
            goal_tokens=goal,
            is_two_player=False,
            is_decisive=(env.outcome == "solved"),
            winner_to_move=[True] * len(obs_seq),
            loser_to_move=[False] * len(obs_seq),
            env_name="rubik",
            oracle_distances=d_rem,
            oracle_values=vals,
            is_tactical=tac,
        )

    if env_kind == "draughts100":
        p_lo, p_hi = tier_spec.draughts_pieces
        env, first_act, v0, d0 = generate_draughts100_puzzle(p_lo, p_hi, rng, search_depth=2)
        goal = env.encode_goal(solver_to_move=True)
        obs_seq = [env.encode_obs()]
        acts = []
        t_chg = []
        d_rem = [d0]
        vals = [v0]
        tac = []
        first_player = True
        to_move_first = [True]
        cur_act: int | None = first_act
        for step_i in range(min(horizon, 6)):
            if env.outcome != "ongoing":
                break
            if cur_act is None:
                cur_act, v_est = solve_draughts100(env, depth=2)
            if cur_act is None:
                break
            tac.append(env.is_tactical(cur_act))
            acts.append(cur_act)
            out, chg = env.step(cur_act)
            t_chg.append(chg)
            if chg:
                first_player = not first_player
            to_move_first.append(first_player)
            obs_seq.append(env.encode_obs())
            d_rem.append(max(0.0, d_rem[-1] - 1.0))
            vals.append(1.0 if out == "side_to_move_lost" and not first_player else (-1.0 if out == "side_to_move_lost" else env.heuristic_eval() / 6.0))
            cur_act = None
        decisive = env.outcome == "side_to_move_lost"
        winner_is_first = (not first_player) if decisive else True
        w_to_move = [f == winner_is_first for f in to_move_first]
        l_to_move = [not w for w in w_to_move]
        return TrajectorySample(
            obs_seq=obs_seq,
            actions=acts,
            turn_changed=t_chg,
            goal_tokens=goal,
            is_two_player=True,
            is_decisive=decisive,
            winner_to_move=w_to_move,
            loser_to_move=l_to_move,
            env_name="draughts100",
            oracle_distances=d_rem,
            oracle_values=[max(-1.0, min(1.0, v)) for v in vals],
            is_tactical=tac,
        )

    is_960 = (env_kind == "chess960") or (tier_spec.include_chess960 and rng.random() < 0.5)
    env, first_act, v0, d0 = generate_chess_puzzle(is_960, tier_spec.chess_difficulty, rng)
    goal = env.encode_goal(solver_to_move=True)
    obs_seq = [env.encode_obs()]
    acts = []
    t_chg = []
    d_rem = [d0]
    vals = [v0]
    tac = []
    first_player = True
    to_move_first = [True]
    cur_act: int | None = first_act
    for _ in range(min(horizon, 6)):
        if env.outcome != "ongoing":
            break
        if cur_act is None:
            cur_act, _ = solve_chess(env, depth=2)
        if cur_act is None:
            break
        tac.append(env.is_tactical(cur_act))
        acts.append(cur_act)
        out, chg = env.step(cur_act)
        t_chg.append(chg)
        if chg:
            first_player = not first_player
        to_move_first.append(first_player)
        obs_seq.append(env.encode_obs())
        d_rem.append(max(0.0, d_rem[-1] - 0.5))
        if out == "side_to_move_lost":
            vals.append(-1.0)
        elif out == "draw":
            vals.append(0.0)
        else:
            vals.append(max(-1.0, min(1.0, env.heuristic_eval() / 10.0)))
        cur_act = None
    decisive = env.outcome == "side_to_move_lost"
    winner_is_first = (not first_player) if decisive else True
    w_to_move = [f == winner_is_first for f in to_move_first]
    l_to_move = [not w for w in w_to_move]
    return TrajectorySample(
        obs_seq=obs_seq,
        actions=acts,
        turn_changed=t_chg,
        goal_tokens=goal,
        is_two_player=True,
        is_decisive=decisive,
        winner_to_move=w_to_move,
        loser_to_move=l_to_move,
        env_name="chess960" if is_960 else "chess",
        oracle_distances=d_rem,
        oracle_values=vals,
        is_tactical=tac,
    )


def build_tier_trajectories(
    tier: int,
    count: int,
    rng: random.Random,
    horizon: int = 8,
) -> list[TrajectorySample]:
    spec = CURRICULUM_TIERS[tier - 1]
    pool: list[TrajectorySample] = []
    envs = ["rubik", "draughts100", "chess", "chess960"]
    for idx in range(count):
        kind = envs[idx % len(envs)]
        if kind == "chess960" and not spec.include_chess960:
            kind = "chess"
        traj = generate_trajectory(spec, kind, rng, horizon=horizon)
        if len(traj.actions) >= 1:
            pool.append(traj)
    return pool


def build_replay_pool(
    max_tier: int,
    total_trajectories: int,
    rng: random.Random,
    horizon: int = 8,
) -> list[TrajectorySample]:
    pool: list[TrajectorySample] = []
    envs = ["rubik", "draughts100", "chess", "chess960"]
    for idx in range(total_trajectories):
        spec = _pick_tier_with_replay(max_tier, rng)
        kind = envs[idx % len(envs)]
        if kind == "chess960" and not spec.include_chess960:
            kind = "chess"
        traj = generate_trajectory(spec, kind, rng, horizon=horizon)
        if len(traj.actions) >= 1:
            pool.append(traj)
    return pool


@dataclass
class EvalEpisodeSpec:
    env_name: str
    difficulty: str
    tier: int
    env: Any
    oracle_action: int
    oracle_distance: float
    oracle_value: float
    is_tactical: bool
    max_steps: int


def generate_eval_suite(
    tier: int,
    episodes_per_env: int,
    rng: random.Random,
) -> list[EvalEpisodeSpec]:
    spec = CURRICULUM_TIERS[tier - 1]
    suite: list[EvalEpisodeSpec] = []

    for _ in range(episodes_per_env):
        sz = rng.choice(spec.rubik_sizes)
        d = rng.randint(spec.rubik_depths[0], spec.rubik_depths[1])
        env, sol = RubikEnv.scramble(size=sz, depth=d, rng=rng)
        suite.append(
            EvalEpisodeSpec(
                env_name="rubik",
                difficulty=spec.difficulty_label,
                tier=tier,
                env=env,
                oracle_action=sol[0],
                oracle_distance=float(len(sol)),
                oracle_value=max(-1.0, 1.0 - 2.0 * float(len(sol)) / 20.0),
                is_tactical=False,
                max_steps=max(8, len(sol) * 2 + 4),
            )
        )

    for _ in range(episodes_per_env):
        env, act, val, dist = generate_draughts100_puzzle(
            spec.draughts_pieces[0], spec.draughts_pieces[1], rng, search_depth=2
        )
        suite.append(
            EvalEpisodeSpec(
                env_name="draughts100",
                difficulty=spec.difficulty_label,
                tier=tier,
                env=env,
                oracle_action=act,
                oracle_distance=dist,
                oracle_value=val,
                is_tactical=env.is_tactical(act),
                max_steps=24,
            )
        )

    for _ in range(episodes_per_env):
        env, act, val, dist = generate_chess_puzzle(False, spec.chess_difficulty, rng)
        suite.append(
            EvalEpisodeSpec(
                env_name="chess",
                difficulty=spec.difficulty_label,
                tier=tier,
                env=env,
                oracle_action=act,
                oracle_distance=dist,
                oracle_value=val,
                is_tactical=env.is_tactical(act),
                max_steps=16,
            )
        )

    for _ in range(episodes_per_env):
        env, act, val, dist = generate_chess_puzzle(True, spec.chess_difficulty, rng)
        suite.append(
            EvalEpisodeSpec(
                env_name="chess960",
                difficulty=spec.difficulty_label,
                tier=tier,
                env=env,
                oracle_action=act,
                oracle_distance=dist,
                oracle_value=val,
                is_tactical=env.is_tactical(act),
                max_steps=16,
            )
        )

    return suite

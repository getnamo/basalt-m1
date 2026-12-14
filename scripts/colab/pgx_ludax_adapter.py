from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

_COLAB_DIR = str(Path(__file__).resolve().parent)
if _COLAB_DIR not in sys.path:
    sys.path.insert(0, _COLAB_DIR)

from envs_unified import (
    ACTION_COUNT,
    ENV_CHESS,
    ENV_DRAUGHTS100,
    ENV_RUBIK,
    GOAL_LENGTH,
    OBS_LENGTH,
    VAR_CHESS_960,
    VAR_CHESS_STD,
    VAR_RUBIK_2,
    CHESS_DIRS,
    CHESS_KNIGHTS,
    _build_rubik_tables,
)

ENV_PGX = 115
ENV_LUDAX = 116


def _optional_import(name: str) -> Any | None:
    try:
        return importlib.import_module(name)
    except Exception:
        return None


def detect_backends() -> dict[str, bool]:
    jax_mod = _optional_import("jax")
    jax_gpu = False
    if jax_mod is not None:
        try:
            jax_gpu = any(d.platform in ("gpu", "cuda", "rocm") for d in jax_mod.devices())
        except Exception:
            jax_gpu = False
    return {
        "numpy": True,
        "torch": _optional_import("torch") is not None,
        "jax": jax_mod is not None,
        "jax_gpu": jax_gpu,
        "pgx": _optional_import("pgx") is not None,
        "ludax": _optional_import("ludax") is not None,
        "mctx": _optional_import("mctx") is not None,
        "mlx": _optional_import("mlx.core") is not None,
        "chess": _optional_import("chess") is not None,
    }


def jax_to_torch_dlpack(arr: Any) -> Any:
    torch = importlib.import_module("torch")
    from torch.utils import dlpack as torch_dlpack

    if hasattr(arr, "__dlpack__"):
        return torch_dlpack.from_dlpack(arr)
    jax_dlpack = importlib.import_module("jax.dlpack")
    return torch_dlpack.from_dlpack(jax_dlpack.to_dlpack(arr))


def torch_to_jax_dlpack(tensor: Any) -> Any:
    jax_dlpack = importlib.import_module("jax.dlpack")
    from torch.utils import dlpack as torch_dlpack

    detached = tensor.detach() if hasattr(tensor, "detach") else tensor
    if hasattr(detached, "__dlpack__"):
        return jax_dlpack.from_dlpack(detached)
    return jax_dlpack.from_dlpack(torch_dlpack.to_dlpack(detached))


def jax_to_mlx_dlpack(arr: Any) -> Any:
    mx = importlib.import_module("mlx.core")
    return mx.from_dlpack(arr)


@dataclass
class UnifiedBatchStep:
    obs: Any
    goal: Any
    legal_mask: Any
    reward: Any
    terminated: Any
    truncated: Any
    metadata: dict[str, Any] = field(default_factory=dict)


def _build_pgx_chess_action_tables() -> tuple[np.ndarray, np.ndarray]:
    pgx_to_basalt = np.full((ACTION_COUNT,), -1, dtype=np.int32)
    basalt_to_pgx = np.full((ACTION_COUNT,), -1, dtype=np.int32)

    zeros, seq, rseq = [0] * 7, list(range(1, 8)), list(range(-7, 0))
    pgx_dr = rseq[:] + seq[:] + zeros[:] + zeros[:] + rseq[:] + seq[:] + seq[::-1] + rseq[::-1]
    pgx_dc = zeros[:] + zeros[:] + rseq[:] + seq[:] + rseq[:] + seq[:] + rseq[:] + seq[:]
    pgx_dr += [-1, +1, -2, +2, -1, +1, -2, +2]
    pgx_dc += [-2, -2, -1, -1, +2, +2, +1, +1]
    under_deltas = [(1, 0), (1, 1), (1, -1)]

    for pgx_from in range(64):
        r0 = pgx_from % 8
        c0 = pgx_from // 8
        basalt_from = r0 * 8 + c0
        for pgx_plane in range(73):
            pgx_act = pgx_from * 73 + pgx_plane
            if pgx_plane < 9:
                if r0 != 6:
                    continue
                dr, dc = under_deltas[pgx_plane % 3]
                if not (0 <= c0 + dc < 8):
                    continue
                basalt_promo = 2 - (pgx_plane // 3)
                basalt_plane = 64 + basalt_promo * 3 + (dc + 1)
            else:
                dr = pgx_dr[pgx_plane - 9]
                dc = pgx_dc[pgx_plane - 9]
                r1 = r0 + dr
                c1 = c0 + dc
                if not (0 <= r1 < 8 and 0 <= c1 < 8):
                    continue
                if (dr, dc) in CHESS_KNIGHTS:
                    basalt_plane = 56 + CHESS_KNIGHTS.index((dr, dc))
                else:
                    sgn_r = 1 if dr > 0 else (-1 if dr < 0 else 0)
                    sgn_c = 1 if dc > 0 else (-1 if dc < 0 else 0)
                    dir_idx = CHESS_DIRS.index((sgn_r, sgn_c))
                    dist = max(abs(dr), abs(dc))
                    basalt_plane = dir_idx * 7 + (dist - 1)
            basalt_act = basalt_from * 73 + basalt_plane
            pgx_to_basalt[pgx_act] = basalt_act
            basalt_to_pgx[basalt_act] = pgx_act
    return pgx_to_basalt, basalt_to_pgx


PGX_TO_BASALT_CHESS_ACTION, BASALT_TO_PGX_CHESS_ACTION = _build_pgx_chess_action_tables()
_VALID_PGX_CHESS_ACTIONS = np.flatnonzero(PGX_TO_BASALT_CHESS_ACTION >= 0)
_VALID_BASALT_FROM_PGX = PGX_TO_BASALT_CHESS_ACTION[_VALID_PGX_CHESS_ACTIONS]


def pgx_chess_action_to_basalt(action: int | np.ndarray) -> int | np.ndarray:
    if isinstance(action, (int, np.integer)):
        return int(PGX_TO_BASALT_CHESS_ACTION[int(action)])
    idx = np.asarray(action, dtype=np.int64)
    return PGX_TO_BASALT_CHESS_ACTION[idx]


def basalt_chess_action_to_pgx(action: int | np.ndarray) -> int | np.ndarray:
    if isinstance(action, (int, np.integer)):
        return int(BASALT_TO_PGX_CHESS_ACTION[int(action)])
    idx = np.asarray(action, dtype=np.int64)
    return BASALT_TO_PGX_CHESS_ACTION[idx]


def pgx_chess_legal_mask_to_basalt(pgx_mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(pgx_mask, dtype=bool)
    out = np.zeros_like(mask, dtype=bool)
    out[..., _VALID_BASALT_FROM_PGX] = mask[..., _VALID_PGX_CHESS_ACTIONS]
    return out


def encode_pgx_chess_obs_batch(
    pgx_obs: Any,
    ep_squares: Any | None = None,
    is_chess960: bool = False,
) -> np.ndarray:
    arr = np.asarray(pgx_obs)
    if arr.ndim == 3:
        arr = arr[None, ...]
    batch = arr.shape[0]
    out = np.zeros((batch, OBS_LENGTH), dtype=np.int64)
    out[:, 0] = ENV_CHESS
    out[:, 1] = VAR_CHESS_960 if is_chess960 else VAR_CHESS_STD

    board_planes = arr[:, ::-1, :, :12]
    piece_weights = np.arange(1, 13, dtype=np.int64)
    pieces = np.sum((board_planes > 0.5).astype(np.int64) * piece_weights, axis=-1)
    out[:, 2:66] = 75 + pieces.reshape(batch, 64)

    out[:, 66] = 75 + 13 + (arr[:, 0, 0, 115] > 0.5).astype(np.int64)
    out[:, 67] = 75 + 13 + (arr[:, 0, 0, 114] > 0.5).astype(np.int64)
    out[:, 68] = 75 + 13 + (arr[:, 0, 0, 117] > 0.5).astype(np.int64)
    out[:, 69] = 75 + 13 + (arr[:, 0, 0, 116] > 0.5).astype(np.int64)

    if ep_squares is None:
        out[:, 70] = 75 + 15
    else:
        ep = np.asarray(ep_squares, dtype=np.int64).reshape(batch)
        out[:, 70] = np.where(ep >= 0, 75 + 16 + (ep // 8), 75 + 15)

    halfmove = np.rint(arr[:, 0, 0, 118] * 100.0).astype(np.int64)
    out[:, 71] = 75 + 24 + np.minimum(np.maximum(halfmove, 0) // 10, 9)
    rep1 = (arr[:, 0, 0, 13] > 0.5).astype(np.int64)
    out[:, 72] = 75 + 34 + rep1
    return out


def encode_external_obs_batch(
    raw_obs: Any,
    env_token: int = ENV_PGX,
    variant_token: int = 0,
) -> np.ndarray:
    arr = np.asarray(raw_obs)
    if arr.ndim == 1:
        arr = arr[None, :]
    batch = arr.shape[0]
    out = np.zeros((batch, OBS_LENGTH), dtype=np.int64)
    out[:, 0] = int(env_token)
    out[:, 1] = int(variant_token) & 0x7F
    payload_cap = OBS_LENGTH - 2
    if arr.ndim == 4 and arr.shape[1] * arr.shape[2] <= payload_cap:
        spatial = arr.shape[1] * arr.shape[2]
        active = np.any(arr > 0.5, axis=-1)
        idx = np.argmax(arr, axis=-1) + 1
        tokens = np.where(active, np.minimum(111, idx), 0).reshape(batch, spatial)
        out[:, 2 : 2 + spatial] = tokens
    else:
        flat = arr.reshape(batch, -1)
        width = min(flat.shape[1], payload_cap)
        if width > 0:
            vals = np.rint(flat[:, :width]).astype(np.int64)
            out[:, 2 : 2 + width] = np.clip(vals, 0, 111)
    return out


def encode_external_goal_batch(
    batch_size: int,
    env_token: int,
    variant_token: int = 0,
    solver_to_move: bool = True,
) -> np.ndarray:
    goal = np.zeros((batch_size, GOAL_LENGTH), dtype=np.int64)
    goal[:, 0] = int(env_token)
    goal[:, 1] = int(variant_token) & 0x7F
    if env_token == ENV_CHESS:
        goal[:, 2] = 76 if solver_to_move else 82
        goal[:, 3] = 81
    else:
        goal[:, 2] = 1 if solver_to_move else 2
        goal[:, 3] = 3
    return goal


def _pad_action_mask(mask: np.ndarray) -> np.ndarray:
    b, a = mask.shape
    if a == ACTION_COUNT:
        return mask.astype(bool, copy=False)
    out = np.zeros((b, ACTION_COUNT), dtype=bool)
    width = min(a, ACTION_COUNT)
    out[:, :width] = mask[:, :width].astype(bool)
    return out


def _convert_output(arr: np.ndarray, output_backend: str, torch_device: str = "cpu") -> Any:
    if output_backend == "numpy":
        return arr
    if output_backend == "torch":
        torch = importlib.import_module("torch")
        return torch.from_numpy(np.ascontiguousarray(arr)).to(torch_device)
    if output_backend == "mlx":
        mx = importlib.import_module("mlx.core")
        return mx.array(arr)
    if output_backend == "jax":
        jnp = importlib.import_module("jax.numpy")
        return jnp.asarray(arr)
    raise ValueError(f"Unsupported output backend: {output_backend}")


def _auto_reset_tree(
    jax: Any,
    jnp: Any,
    batch_size: int,
    done: Any,
    fresh_state: Any,
    next_state: Any,
) -> Any:
    def _select_done(fresh_leaf: Any, next_leaf: Any) -> Any:
        mask = done.reshape((batch_size,) + (1,) * (fresh_leaf.ndim - 1))
        return jnp.where(mask, fresh_leaf, next_leaf)

    return jax.tree_util.tree_map(_select_done, fresh_state, next_state)


def _bridge_jax_array(jax_arr: Any, output_backend: str) -> Any:
    if output_backend == "torch":
        return jax_to_torch_dlpack(jax_arr)
    if output_backend == "mlx":
        return jax_to_mlx_dlpack(jax_arr)
    if output_backend == "jax":
        return jax_arr
    return np.asarray(jax_arr)


class PgxBatchAdapter:
    def __init__(
        self,
        game_id: str,
        batch_size: int = 256,
        seed: int = 0,
        variant_token: int = 0,
        output_backend: str = "numpy",
        device: str = "cpu",
    ) -> None:
        jax = importlib.import_module("jax")
        jnp = importlib.import_module("jax.numpy")
        pgx = importlib.import_module("pgx")

        self.jax = jax
        self.jnp = jnp
        self.game_id = game_id
        self.batch_size = batch_size
        self.output_backend = output_backend
        self.device = device
        self.is_chess = game_id == "chess"
        self.env_token = ENV_CHESS if self.is_chess else ENV_PGX
        self.variant_token = VAR_CHESS_STD if self.is_chess else variant_token

        self.env = pgx.make(game_id)
        self._jit_init = jax.jit(jax.vmap(self.env.init))
        self._jit_step = jax.jit(jax.vmap(self.env.step))
        self._key = jax.random.PRNGKey(seed)
        self.state = self.reset()

    def reset(self) -> Any:
        self._key, sub = self.jax.random.split(self._key)
        keys = self.jax.random.split(sub, self.batch_size)
        self.state = self._jit_init(keys)
        return self.state

    def step(self, actions: Any, solver_to_move: bool = True) -> UnifiedBatchStep:
        act_np = np.asarray(actions, dtype=np.int32).reshape(self.batch_size)
        if self.is_chess:
            mapped = BASALT_TO_PGX_CHESS_ACTION[np.clip(act_np, 0, ACTION_COUNT - 1)]
            act_pgx = self.jnp.asarray(np.where(mapped >= 0, mapped, 0), dtype=self.jnp.int32)
        else:
            act_pgx = self.jnp.asarray(act_np, dtype=self.jnp.int32)

        self._key, sub_step, sub_reset = self.jax.random.split(self._key, 3)
        step_keys = self.jax.random.split(sub_step, self.batch_size)
        next_state = self._jit_step(self.state, act_pgx, step_keys)

        done = next_state.terminated | next_state.truncated
        fresh_state = self._jit_init(self.jax.random.split(sub_reset, self.batch_size))
        self.state = _auto_reset_tree(self.jax, self.jnp, self.batch_size, done, fresh_state, next_state)
        return self._format_step(next_state, solver_to_move=solver_to_move)

    def _format_step(self, state: Any, solver_to_move: bool = True) -> UnifiedBatchStep:
        raw_obs = np.asarray(state.observation)
        if self.is_chess:
            ep = getattr(getattr(state, "_x", None), "en_passant", None)
            obs_np = encode_pgx_chess_obs_batch(raw_obs, ep_squares=ep)
            mask_np = pgx_chess_legal_mask_to_basalt(np.asarray(state.legal_action_mask))
        else:
            obs_np = encode_external_obs_batch(raw_obs, env_token=self.env_token, variant_token=self.variant_token)
            mask_np = _pad_action_mask(np.asarray(state.legal_action_mask))

        goal_np = encode_external_goal_batch(
            self.batch_size, env_token=self.env_token, variant_token=self.variant_token, solver_to_move=solver_to_move
        )
        rewards_all = np.asarray(state.rewards, dtype=np.float32)
        players = np.asarray(state.current_player, dtype=np.int64)
        reward_np = rewards_all[np.arange(self.batch_size), players] if rewards_all.ndim == 2 else rewards_all
        term_np = np.asarray(state.terminated, dtype=bool)
        trunc_np = np.asarray(state.truncated, dtype=bool)

        return UnifiedBatchStep(
            obs=_convert_output(obs_np, self.output_backend, self.device),
            goal=_convert_output(goal_np, self.output_backend, self.device),
            legal_mask=_convert_output(mask_np, self.output_backend, self.device),
            reward=_bridge_jax_array(self.jnp.asarray(reward_np), self.output_backend),
            terminated=_bridge_jax_array(state.terminated, self.output_backend),
            truncated=_bridge_jax_array(state.truncated, self.output_backend),
            metadata={"backend": "pgx", "game_id": self.game_id, "terminated": term_np, "truncated": trunc_np},
        )


class LudaxBatchAdapter:
    def __init__(
        self,
        game: Any,
        batch_size: int = 256,
        seed: int = 0,
        variant_token: int = 0,
        output_backend: str = "numpy",
        device: str = "cpu",
    ) -> None:
        jax = importlib.import_module("jax")
        jnp = importlib.import_module("jax.numpy")
        ludax = importlib.import_module("ludax")

        self.jax = jax
        self.jnp = jnp
        self.batch_size = batch_size
        self.variant_token = variant_token
        self.output_backend = output_backend
        self.device = device

        if isinstance(game, (str, Path)):
            path = Path(game)
            game_str = path.read_text() if path.exists() else str(game)
            self.env = ludax.LudaxEnvironment(game_str=game_str)
            self.game_id = path.stem if path.exists() else "custom_ludax"
        else:
            self.env = game
            self.game_id = getattr(game, "game_name", "ludax")

        self._jit_init = jax.jit(jax.vmap(self.env.init))
        self._jit_step = jax.jit(jax.vmap(self.env.step))
        self._key = jax.random.PRNGKey(seed)
        self.state = self.reset()

    def reset(self) -> Any:
        self._key, sub = self.jax.random.split(self._key)
        keys = self.jax.random.split(sub, self.batch_size)
        self.state = self._jit_init(keys)
        return self.state

    def step(self, actions: Any, solver_to_move: bool = True) -> UnifiedBatchStep:
        act = self.jnp.asarray(actions, dtype=self.jnp.int32).reshape(self.batch_size)
        next_state = self._jit_step(self.state, act)
        trunc_raw = getattr(next_state, "truncated", self.jnp.zeros_like(next_state.terminated))
        done = next_state.terminated | trunc_raw
        self._key, sub = self.jax.random.split(self._key)
        fresh = self._jit_init(self.jax.random.split(sub, self.batch_size))
        self.state = _auto_reset_tree(self.jax, self.jnp, self.batch_size, done, fresh, next_state)
        obs_np = encode_external_obs_batch(
            np.asarray(next_state.observation), env_token=ENV_LUDAX, variant_token=self.variant_token
        )
        goal_np = encode_external_goal_batch(
            self.batch_size, env_token=ENV_LUDAX, variant_token=self.variant_token, solver_to_move=solver_to_move
        )
        mask_np = _pad_action_mask(np.asarray(next_state.legal_action_mask))
        rewards = np.asarray(next_state.rewards, dtype=np.float32)
        if rewards.ndim == 2:
            players = np.asarray(getattr(next_state, "current_player", np.zeros((self.batch_size,), dtype=np.int64)), dtype=np.int64)
            rewards = rewards[np.arange(self.batch_size), players]
        return UnifiedBatchStep(
            obs=_convert_output(obs_np, self.output_backend, self.device),
            goal=_convert_output(goal_np, self.output_backend, self.device),
            legal_mask=_convert_output(mask_np, self.output_backend, self.device),
            reward=_bridge_jax_array(self.jnp.asarray(rewards), self.output_backend),
            terminated=_bridge_jax_array(next_state.terminated, self.output_backend),
            truncated=_bridge_jax_array(trunc_raw, self.output_backend),
            metadata={"backend": "ludax", "game_id": self.game_id},
        )


class VectorizedRubikBatchAdapter:
    def __init__(
        self,
        size: int = 3,
        batch_size: int = 256,
        device: str = "cpu",
        auto_reset: bool = False,
    ) -> None:
        if size not in (2, 3, 4, 5):
            raise ValueError(f"Unsupported Rubik size: {size}")
        self.size = size
        self.batch_size = batch_size
        self.device = device
        self.auto_reset = auto_reset
        self.moves_table, solved_stickers, self.valid_actions = _build_rubik_tables(size)
        self.num_stickers = len(solved_stickers)
        self.variant_token = VAR_RUBIK_2 + (size - 2)

        action_slot_map = np.full((ACTION_COUNT,), -1, dtype=np.int64)
        perms = np.zeros((len(self.valid_actions), self.num_stickers), dtype=np.int64)
        for slot, act in enumerate(self.valid_actions):
            action_slot_map[act] = slot
            perms[slot] = self.moves_table[act]
        self._action_slot_np = action_slot_map
        self._perms_np = perms
        self._solved_np = np.asarray(solved_stickers, dtype=np.int64)
        self._valid_mask_row_np = np.zeros((ACTION_COUNT,), dtype=bool)
        self._valid_mask_row_np[self.valid_actions] = True
        self._goal_row_np = np.zeros((GOAL_LENGTH,), dtype=np.int64)
        self._goal_row_np[0] = ENV_RUBIK
        self._goal_row_np[1] = self.variant_token
        self._goal_row_np[2 : 2 + self.num_stickers] = self._solved_np

        self.torch = None if device == "numpy" else _optional_import("torch")
        if self.torch is not None:
            dev = self.torch.device(device)
            self._t_perms = self.torch.as_tensor(perms, dtype=self.torch.int64, device=dev)
            self._t_action_slot = self.torch.as_tensor(action_slot_map, dtype=self.torch.int64, device=dev)
            self._t_solved = self.torch.as_tensor(self._solved_np, dtype=self.torch.int64, device=dev)
            self._t_valid_row = self.torch.as_tensor(self._valid_mask_row_np, dtype=self.torch.bool, device=dev)
            self._t_goal = self.torch.as_tensor(self._goal_row_np, dtype=self.torch.int64, device=dev).unsqueeze(0).expand(batch_size, -1)
            self.stickers = self._t_solved.unsqueeze(0).repeat(batch_size, 1)
        else:
            self.stickers = np.broadcast_to(self._solved_np, (batch_size, self.num_stickers)).copy()

    def set_states(self, stickers: Any) -> None:
        arr = np.asarray(stickers, dtype=np.int64)
        if arr.shape != (self.batch_size, self.num_stickers):
            raise ValueError(f"Expected stickers shape {(self.batch_size, self.num_stickers)}, got {arr.shape}")
        if self.torch is not None:
            self.stickers = self.torch.as_tensor(arr, dtype=self.torch.int64, device=self.stickers.device).clone()
        else:
            self.stickers = arr.copy()

    def reset(self) -> UnifiedBatchStep:
        if self.torch is not None:
            self.stickers.copy_(self._t_solved.unsqueeze(0).expand(self.batch_size, -1))
        else:
            self.stickers[:] = self._solved_np
        return self.observe()

    def scramble(self, depth: int = 4, seed: int = 0) -> UnifiedBatchStep:
        self.reset()
        rng = np.random.default_rng(seed)
        valid = np.asarray(self.valid_actions, dtype=np.int64)
        for _ in range(max(0, depth)):
            picks = rng.choice(valid, size=self.batch_size)
            self._apply_actions_raw(picks)
        return self.observe()

    def _apply_actions_raw(self, actions: Any) -> None:
        if self.torch is not None:
            act_t = self.torch.as_tensor(actions, dtype=self.torch.int64, device=self.stickers.device).reshape(self.batch_size)
            slots = self._t_action_slot[act_t]
            if bool((slots < 0).any()):
                raise ValueError("Illegal Rubik action in batch")
            gathered = self.torch.gather(self.stickers, 1, self._t_perms[slots])
            self.stickers.copy_(gathered)
        else:
            act_np = np.asarray(actions, dtype=np.int64).reshape(self.batch_size)
            slots = self._action_slot_np[act_np]
            if np.any(slots < 0):
                raise ValueError("Illegal Rubik action in batch")
            rows = np.arange(self.batch_size)[:, None]
            self.stickers = self.stickers[rows, self._perms_np[slots]]

    def observe(self) -> UnifiedBatchStep:
        if self.torch is not None:
            dev = self.stickers.device
            solved = (self.stickers == self._t_solved).all(dim=1)
            obs = self.torch.zeros((self.batch_size, OBS_LENGTH), dtype=self.torch.int64, device=dev)
            obs[:, 0] = ENV_RUBIK
            obs[:, 1] = self.variant_token
            obs[:, 2 : 2 + self.num_stickers] = self.stickers
            legal = self._t_valid_row.unsqueeze(0).expand(self.batch_size, -1) & (~solved).unsqueeze(1)
            reward = solved.to(self.torch.float32)
            trunc = self.torch.zeros((self.batch_size,), dtype=self.torch.bool, device=dev)
            return UnifiedBatchStep(obs=obs, goal=self._t_goal.clone(), legal_mask=legal, reward=reward, terminated=solved, truncated=trunc)

        solved = np.all(self.stickers == self._solved_np, axis=1)
        obs = np.zeros((self.batch_size, OBS_LENGTH), dtype=np.int64)
        obs[:, 0] = ENV_RUBIK
        obs[:, 1] = self.variant_token
        obs[:, 2 : 2 + self.num_stickers] = self.stickers
        goal = np.broadcast_to(self._goal_row_np, (self.batch_size, GOAL_LENGTH)).copy()
        legal = np.where(solved[:, None], False, self._valid_mask_row_np[None, :])
        reward = solved.astype(np.float32)
        trunc = np.zeros((self.batch_size,), dtype=bool)
        return UnifiedBatchStep(obs=obs, goal=goal, legal_mask=legal, reward=reward, terminated=solved, truncated=trunc)

    def step(self, actions: Any) -> UnifiedBatchStep:
        if self.torch is not None:
            act_t = self.torch.as_tensor(actions, dtype=self.torch.int64, device=self.stickers.device).reshape(self.batch_size)
            was_solved = (self.stickers == self._t_solved).all(dim=1)
            slots = self._t_action_slot[act_t]
            if bool(((~was_solved) & (slots < 0)).any()):
                raise ValueError("Illegal Rubik action in batch")
            safe_slots = self.torch.where(slots >= 0, slots, 0)
            next_stickers = self.torch.gather(self.stickers, 1, self._t_perms[safe_slots])
            self.stickers = self.torch.where(was_solved.unsqueeze(1), self.stickers, next_stickers)
            if self.auto_reset:
                now_solved = (self.stickers == self._t_solved).all(dim=1)
                step_out = self.observe()
                self.stickers = self.torch.where(now_solved.unsqueeze(1), self._t_solved.unsqueeze(0), self.stickers)
                return step_out
            return self.observe()

        act_np = np.asarray(actions, dtype=np.int64).reshape(self.batch_size)
        was_solved = np.all(self.stickers == self._solved_np, axis=1)
        slots = self._action_slot_np[act_np]
        if np.any((~was_solved) & (slots < 0)):
            raise ValueError("Illegal Rubik action in batch")
        safe_slots = np.where(slots >= 0, slots, 0)
        rows = np.arange(self.batch_size)[:, None]
        next_stickers = self.stickers[rows, self._perms_np[safe_slots]]
        self.stickers = np.where(was_solved[:, None], self.stickers, next_stickers)
        step_out = self.observe()
        if self.auto_reset:
            self.stickers = np.where(step_out.terminated[:, None], self._solved_np[None, :], self.stickers)
        return step_out


def make_batch_adapter(
    backend: str,
    game_id: str = "rubik_3x3",
    batch_size: int = 256,
    device: str = "cpu",
    **kwargs: Any,
) -> Any:
    if backend in ("native", "native_batch", "rubik"):
        size = int(game_id.split("_")[-1][0]) if game_id.startswith("rubik_") else int(kwargs.pop("size", 3))
        return VectorizedRubikBatchAdapter(size=size, batch_size=batch_size, device=device, **kwargs)
    if backend == "pgx":
        return PgxBatchAdapter(game_id=game_id, batch_size=batch_size, device=device, **kwargs)
    if backend == "ludax":
        return LudaxBatchAdapter(game=game_id, batch_size=batch_size, device=device, **kwargs)
    raise ValueError(f"Unknown backend: {backend}")


def _run_smoke() -> dict[str, Any]:
    backends = detect_backends()
    valid_pgx = PGX_TO_BASALT_CHESS_ACTION[_VALID_PGX_CHESS_ACTIONS]
    roundtrip = BASALT_TO_PGX_CHESS_ACTION[valid_pgx]
    chess_bijection_ok = bool(np.array_equal(roundtrip, _VALID_PGX_CHESS_ACTIONS))

    adapter = VectorizedRubikBatchAdapter(size=3, batch_size=8, device="cpu")
    adapter.scramble(depth=3, seed=42)
    step = adapter.step(np.full((8,), adapter.valid_actions[0], dtype=np.int64))
    obs_arr = np.asarray(step.obs.cpu() if hasattr(step.obs, "cpu") else step.obs)
    return {
        "backends": backends,
        "chess_bijection_valid_moves": int(len(_VALID_PGX_CHESS_ACTIONS)),
        "chess_bijection_ok": chess_bijection_ok,
        "rubik_obs_shape": list(obs_arr.shape),
        "rubik_env_token": int(obs_arr[0, 0]),
    }


def _run_bench(batch_size: int, steps: int, size: int = 3) -> dict[str, Any]:
    torch = _optional_import("torch")
    device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
    adapter = VectorizedRubikBatchAdapter(size=size, batch_size=batch_size, device=device, auto_reset=True)
    adapter.scramble(depth=4, seed=7)
    rng = np.random.default_rng(7)
    actions_pool = np.asarray(adapter.valid_actions, dtype=np.int64)
    action_seq = [rng.choice(actions_pool, size=batch_size) for _ in range(steps)]
    t0 = time.perf_counter()
    for i in range(steps):
        adapter.step(action_seq[i])
    elapsed = max(1e-9, time.perf_counter() - t0)
    transitions = batch_size * steps
    return {
        "backend": "torch" if adapter.torch is not None else "numpy",
        "device": device,
        "rubik_size": size,
        "batch_size": batch_size,
        "steps": steps,
        "transitions": transitions,
        "elapsed_seconds": round(elapsed, 6),
        "transitions_per_second": round(transitions / elapsed, 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args(argv)
    if not args.smoke and not args.bench:
        args.smoke = True
    payload: dict[str, Any] = {}
    if args.smoke:
        payload["smoke"] = _run_smoke()
    if args.bench:
        payload["bench"] = _run_bench(batch_size=args.batch_size, steps=args.steps)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

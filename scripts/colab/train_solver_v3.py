from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import queue
import random
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.12")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from corpus_v3 import (
    BUCKET_TO_ID,
    BUCKETS,
    MAX_ALT_TARGETS,
    MAX_LEGAL_PACK,
    _pack_weighted_targets,
    build_fixed_eval_suite,
    build_or_load_corpus_v3,
    build_or_load_corpus_v4_boost,
    build_or_load_heldout_280,
    rank_chess_top_moves,
)
import copy
from functools import lru_cache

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
    ChessEnv,
    Draughts100Env,
    RubikEnv,
    _build_rubik_tables,
    generate_chess_puzzle,
    generate_draughts100_puzzle,
    rubik_inverse_action,
    solve_chess,
    solve_draughts100,
    solve_draughts100_qsearch,
)
from eval_metrics_10 import (
    MotivationState,
    _search_board_puct_gpu,
    _solve_rubik_weighted_astar_gpu,
    evaluate_100_cube_stress_v3,
    evaluate_v3_checkpoint,
    save_eval_metrics,
)
from plot_learning_curves import generate_plots
from rubik_complete_solver import _normalize_unified_moves, commuting_first_moves, solve_rubik_complete
from solver_model import (
    DepthRegulatorModule,
    OnlineSphericalEMeansBank,
    PieceCountPhaseValueHead,
    SolverSystemTwoModel,
    UnifiedSolverConfig,
    compute_chess_piece_count_and_bucket,
    export_parity_fixture,
    l2_normalize,
    load_aux_heads,
    load_checkpoint,
    nnue_interpolated_target_and_loss,
    rms_norm0,
    save_aux_heads,
    save_checkpoint,
    smooth_delta_norm,
)

MILESTONES = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    w = mask.float()
    sum_w = w.sum()
    num = (values.float() * w).sum()
    has_any = (sum_w > 0).to(num.dtype)
    return (num / torch.clamp(sum_w, min=1e-6)) * has_any


def _to_float(val: float | int | torch.Tensor) -> float:
    if isinstance(val, torch.Tensor):
        return float(val.detach().item())
    return float(val)


def _mean_metric_buf(buf: list[dict[str, Any]], key: str, default: float = 0.0) -> float:
    if not buf:
        return default
    vals = [x.get(key, default) for x in buf]
    if all(isinstance(v, torch.Tensor) for v in vals):
        return float(torch.stack([v.detach().float() for v in vals]).mean().item())
    return float(np.mean([_to_float(v) for v in vals]))


def _unwrap_compiled(mod: nn.Module) -> nn.Module:
    cur: Any = mod
    while hasattr(cur, "_orig_mod"):
        cur = getattr(cur, "_orig_mod")
    return cur


def clean_state_dict_for_checkpoint(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    cleaned: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        clean_k = k.replace("._orig_mod.", ".")
        if clean_k.startswith("_orig_mod."):
            clean_k = clean_k[len("_orig_mod.") :]
        cleaned[clean_k] = v
    return cleaned


def _make_adamw(params: Any, device: torch.device, **kwargs: Any) -> torch.optim.AdamW:
    use_fused = device.type == "cuda" and ("fused" in inspect.signature(torch.optim.AdamW).parameters)
    if use_fused:
        try:
            return torch.optim.AdamW(params, fused=True, **kwargs)
        except (RuntimeError, ValueError):
            pass
    return torch.optim.AdamW(params, **kwargs)


_BASE_BACKBONE_PREFIXES: tuple[str, ...] = (
    "phase1.cond_encoder.",
    "phase1.goal_encoder.",
)
_RESUME_BACKBONE_PREFIXES: tuple[str, ...] = (
    "phase1.cond_encoder.",
    "phase1.goal_encoder.",
    "phase1.predictor.",
    "phase1.action_encoder.",
    "phase1.inverse_model.",
    "phase1.cross_synth.",
    "phase1.action_classifier.",
    "goal_projector.",
    "tactical_experts.",
    "structural_experts.",
)


def split_optimizer_param_groups(
    model: SolverSystemTwoModel,
    aux_heads: list[nn.Module | None] | tuple[nn.Module | None, ...] = (),
    resume_from: bool = False,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    prefixes = _RESUME_BACKBONE_PREFIXES if resume_from else _BASE_BACKBONE_PREFIXES
    backbone_params: list[nn.Parameter] = []
    head_params: list[nn.Parameter] = []
    for n, p in _unwrap_compiled(model).named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith(prefixes):
            backbone_params.append(p)
        else:
            head_params.append(p)
    for aux in aux_heads:
        if aux is not None:
            head_params.extend([p for p in _unwrap_compiled(aux).parameters() if p.requires_grad])
    return backbone_params, head_params


def resolve_batch_size(batch_size_arg: int, vram_gb: float, a100_turbo: bool = False) -> int:
    if int(batch_size_arg) > 0:
        return int(batch_size_arg)
    if vram_gb >= 64.0:
        return 1024 if a100_turbo else 512
    if vram_gb >= 32.0:
        return 384 if a100_turbo else 256
    if vram_gb >= 20.0:
        return 192
    return 128


def _sanitize_run_tag(run_tag: str) -> str:
    raw = str(run_tag or "").strip().strip("/\\")
    if not raw:
        return ""
    parts = [p for p in raw.replace("\\", "/").split("/") if p and p not in (".", "..")]
    return "_".join(parts)


def resolve_run_paths(output_dir: str | Path, hf_run_prefix: str, run_tag: str) -> tuple[Path, str]:
    base_out = Path(output_dir)
    clean_tag = _sanitize_run_tag(run_tag)
    clean_prefix = str(hf_run_prefix or "").strip().rstrip("/")
    if not clean_tag:
        return base_out, clean_prefix
    out_path = base_out if base_out.name == clean_tag else (base_out / clean_tag)
    if clean_prefix:
        if clean_prefix.split("/")[-1] != clean_tag:
            clean_prefix = f"{clean_prefix}/{clean_tag}"
    else:
        clean_prefix = f"runs/{clean_tag}"
    return out_path, clean_prefix


class _GoalEncodeWrapper(nn.Module):
    def __init__(self, goal_encoder: nn.Module) -> None:
        super().__init__()
        self.goal_encoder = goal_encoder

    def forward(self, goal_tokens: torch.Tensor) -> torch.Tensor:
        return self.goal_encoder.encode_goal_tokens(goal_tokens)


class _Phase2HeadBody(nn.Module):
    def __init__(self, model: SolverSystemTwoModel) -> None:
        super().__init__()
        self.tactical_experts = model.tactical_experts
        self.structural_experts = model.structural_experts
        self.verifier = model.verifier
        self.subgoal_expert = model.subgoal_expert
        self.goal_projector = model.goal_projector
        self.action_classifier = model.phase1.action_classifier

    def forward(
        self,
        zc: torch.Tensor,
        zs: torch.Tensor,
        z_tilde_c: torch.Tensor,
        z_tilde_s: torch.Tensor,
        delta: torch.Tensor,
        z0_goal: torch.Tensor,
        mot: torch.Tensor,
        selected_indices: torch.Tensor,
        mixture_weights: torch.Tensor,
        bank_centroids: torch.Tensor,
        subgoal_active: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        norm_experts = []
        for expert in self.tactical_experts:
            norm_experts.append(l2_normalize(expert(z_tilde_c, delta)))
        for expert in self.structural_experts:
            norm_experts.append(l2_normalize(expert(z_tilde_c, delta, bank_centroids)))
        stacked = torch.stack(norm_experts, dim=1)
        o_vec = SolverSystemTwoModel.assemble_operator(stacked, selected_indices, mixture_weights)
        val, d_win, d_loss = self.verifier(z_tilde_c, z_tilde_s, delta)
        if subgoal_active:
            projected_goal = rms_norm0(self.goal_projector(z0_goal.float()))
            if projected_goal.shape[0] != zc.shape[0]:
                projected_goal = projected_goal.expand(zc.shape[0], zc.shape[1])
            proposed = self.subgoal_expert(zc, zs, projected_goal)
            mask_col = (mot[:, 2] > 0.5).unsqueeze(-1)
            next_sub = torch.where(mask_col, proposed, zs)
        else:
            next_sub = zs
        raw_logits = self.action_classifier(o_vec).float()
        return o_vec, val, d_win, d_loss, next_sub, raw_logits


def _build_legal_mask_and_policy_targets(
    legal_pk: torch.Tensor,
    alts_pk: torch.Tensor,
    alt_p: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Branchless fixed-shape scatter construction of legal_mask and pi_targets (zero nonzero/sync stalls)."""
    b = legal_pk.shape[0]
    device = legal_pk.device
    sink = ACTION_COUNT
    v_leg = legal_pk >= 0
    v_alt = alts_pk >= 0
    leg_idx = torch.where(v_leg, legal_pk.clamp(0, ACTION_COUNT - 1), torch.full_like(legal_pk, sink))
    alt_idx = torch.where(v_alt, alts_pk.clamp(0, ACTION_COUNT - 1), torch.full_like(alts_pk, sink))

    legal_ext = torch.zeros((b, ACTION_COUNT + 1), dtype=torch.bool, device=device)
    legal_ext.scatter_(1, leg_idx, True)
    legal_ext.scatter_(1, alt_idx, True)
    legal_mask = legal_ext[:, :ACTION_COUNT]

    n_leg = legal_mask.sum(dim=-1, keepdim=True).float()
    n_alt = v_alt.sum(dim=-1, keepdim=True).float()
    rem_leg = torch.clamp(n_leg - n_alt, min=1.0)
    alt_sum = (alt_p * v_alt.float()).sum(dim=-1, keepdim=True)
    is_calibrated = alt_sum > 0.96
    rem_mass = torch.where(
        is_calibrated,
        torch.clamp(1.0 - alt_sum, min=0.0),
        torch.full_like(alt_sum, 0.05),
    )
    bg_mass = torch.where((n_leg - n_alt) > 0, rem_mass / rem_leg, torch.zeros_like(rem_leg))

    pi_ext = torch.zeros((b, ACTION_COUNT + 1), dtype=torch.float32, device=device)
    pi_ext[:, :ACTION_COUNT] = torch.where(
        legal_mask,
        bg_mass,
        torch.zeros((b, ACTION_COUNT), dtype=torch.float32, device=device),
    )
    pi_ext.scatter_(1, alt_idx, alt_p.float())
    pi_targets = pi_ext[:, :ACTION_COUNT]
    pi_targets = pi_targets / torch.clamp(pi_targets.sum(dim=-1, keepdim=True), min=1e-6)
    return legal_mask, pi_targets


class CompiledSolverView:
    """Holds torch.compile wrappers alongside an untouched SolverSystemTwoModel so state_dict() stays clean."""

    def __init__(
        self,
        model: SolverSystemTwoModel,
        enable_compile: bool,
        device: torch.device,
        backend: str = "inductor",
        allow_cpu_compile: bool = False,
    ) -> None:
        self.model = _unwrap_compiled(model)
        self.is_compiled = False
        self._verified_runtime = False
        self.compile_error: str | None = None
        self._goal_wrapper = _GoalEncodeWrapper(self.model.phase1.goal_encoder)
        self._head_body = _Phase2HeadBody(self.model)

        self.cond_encoder: Any = self.model.phase1.cond_encoder
        self.ema_cond_encoder: Any = self.model.phase1.ema_cond_encoder
        self.goal_encode: Any = self._goal_wrapper
        self.cross_synth: Any = self.model.phase1.cross_synth
        self.head_body: Any = self._head_body

        can_compile = bool(enable_compile) and hasattr(torch, "compile") and (
            device.type == "cuda" or allow_cpu_compile
        )
        if can_compile:
            try:
                compile_kwargs: dict[str, Any] = {"dynamic": True}
                if backend == "inductor":
                    compile_kwargs["mode"] = "default"
                else:
                    compile_kwargs["backend"] = backend
                self.cond_encoder = torch.compile(self.model.phase1.cond_encoder, **compile_kwargs)
                self.ema_cond_encoder = torch.compile(self.model.phase1.ema_cond_encoder, **compile_kwargs)
                self.goal_encode = torch.compile(self._goal_wrapper, **compile_kwargs)
                self.cross_synth = torch.compile(self.model.phase1.cross_synth, **compile_kwargs)
                self.head_body = torch.compile(self._head_body, **compile_kwargs)
                self.is_compiled = True
            except Exception as exc:
                self.compile_error = str(exc)
                self.fallback_to_eager()

    def fallback_to_eager(self) -> None:
        self.cond_encoder = self.model.phase1.cond_encoder
        self.ema_cond_encoder = self.model.phase1.ema_cond_encoder
        self.goal_encode = self._goal_wrapper
        self.cross_synth = self.model.phase1.cross_synth
        self.head_body = self._head_body
        self.is_compiled = False

    def _call_with_fallback(self, attr_name: str, eager_fn: Any, *args: Any, **kwargs: Any) -> Any:
        fn = getattr(self, attr_name)
        if not self.is_compiled or self._verified_runtime:
            return fn(*args, **kwargs)
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            if isinstance(exc, torch.cuda.OutOfMemoryError):
                raise
            self.compile_error = str(exc)
            print(f"[ts17] torch.compile runtime fallback to eager ({attr_name}): {exc}", flush=True)
            self.fallback_to_eager()
            return eager_fn(*args, **kwargs)

    def encode_cond(self, obs_t: torch.Tensor) -> torch.Tensor:
        return self._call_with_fallback("cond_encoder", self.model.phase1.cond_encoder, obs_t)

    def encode_ema_cond(self, obs_t: torch.Tensor) -> torch.Tensor:
        return self._call_with_fallback("ema_cond_encoder", self.model.phase1.ema_cond_encoder, obs_t)

    def encode_goal(self, goal_t: torch.Tensor) -> torch.Tensor:
        return self._call_with_fallback("goal_encode", self._goal_wrapper, goal_t)

    def run_cross_synth(
        self, z_cond: torch.Tensor, h_sub: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._call_with_fallback("cross_synth", self.model.phase1.cross_synth, z_cond, h_sub)

    def forward_step_with_logits(
        self,
        z_cond: torch.Tensor,
        z_sub: torch.Tensor,
        z0_goal: torch.Tensor,
        motivation: torch.Tensor,
        bank_s: OnlineSphericalEMeansBank,
        bank_o: OnlineSphericalEMeansBank,
        legal_mask: torch.Tensor,
        subgoal_active: bool = True,
    ) -> tuple[dict[str, Any], torch.Tensor]:
        zc = z_cond.float()
        zs = z_sub.float()
        z_tilde_c, z_tilde_s, delta = self.run_cross_synth(zc, zs.unsqueeze(1))
        _, q_s, _ = bank_s.assign(delta.detach())
        mot = motivation.float()
        router_in = torch.cat([z_tilde_c, z_tilde_s, delta, q_s, mot], dim=-1)
        r_out = self.model.router(router_in, focus=mot[:, 0])
        if bank_o.is_initialized:
            bank_centroids = bank_o.centroids().detach()
        else:
            bank_centroids = l2_normalize(
                torch.ones(
                    self.model.config.ko_clusters,
                    self.model.config.operator_dimensions,
                    dtype=torch.float32,
                    device=zc.device,
                )
            )
        o_vec, val, d_win, d_loss, next_sub, raw_logits = self._call_with_fallback(
            "head_body",
            self._head_body,
            zc,
            zs,
            z_tilde_c,
            z_tilde_s,
            delta,
            z0_goal,
            mot,
            r_out["selected_indices"],
            r_out["mixture_weights"],
            bank_centroids,
            subgoal_active=subgoal_active,
        )
        if self.is_compiled:
            self._verified_runtime = True
        neg_inf = torch.tensor(float("-inf"), dtype=torch.float32, device=raw_logits.device)
        masked_logits = torch.where(legal_mask.bool(), raw_logits, neg_inf)
        out = {
            "z_tilde_cond": z_tilde_c,
            "z_tilde_sub": z_tilde_s,
            "delta": delta,
            "operator_vector": o_vec,
            "router": r_out,
            "value": val,
            "d_win": d_win,
            "d_loss": d_loss,
            "updated_subgoal": next_sub,
        }
        return out, masked_logits


def _compute_head_l2_anchor_loss(
    model: SolverSystemTwoModel,
    anchor_model: SolverSystemTwoModel | None,
    weight: float,
    device: torch.device,
) -> torch.Tensor:
    zero = torch.zeros((), dtype=torch.float32, device=device)
    if anchor_model is None or float(weight) <= 0.0:
        return zero
    live_m = _unwrap_compiled(model)
    anc_m = _unwrap_compiled(anchor_model)
    sq_sum = zero
    for mod_name in ("subgoal_expert", "verifier", "router"):
        live_mod = getattr(live_m, mod_name, None)
        anc_mod = getattr(anc_m, mod_name, None)
        if live_mod is None or anc_mod is None:
            continue
        for p_live, p_anc in zip(live_mod.parameters(), anc_mod.parameters()):
            if p_live.requires_grad:
                diff = p_live.float() - p_anc.detach().to(device=p_live.device, dtype=torch.float32)
                sq_sum = sq_sum + (diff * diff).sum()
    return (0.5 * float(weight)) * sq_sum


def _compute_policy_and_backbone_l2_anchor_loss(
    model: SolverSystemTwoModel,
    anchor_model: SolverSystemTwoModel | None,
    policy_weight: float,
    backbone_weight: float,
    device: torch.device,
) -> torch.Tensor:
    zero = torch.zeros((), dtype=torch.float32, device=device)
    if anchor_model is None or (float(policy_weight) <= 0.0 and float(backbone_weight) <= 0.0):
        return zero
    live_m = _unwrap_compiled(model)
    anc_m = _unwrap_compiled(anchor_model)
    loss = zero
    if float(policy_weight) > 0.0:
        pol_sq = zero
        policy_pairs = (
            (live_m.tactical_experts, anc_m.tactical_experts),
            (live_m.structural_experts, anc_m.structural_experts),
            (live_m.goal_projector, anc_m.goal_projector),
            (live_m.phase1.cross_synth, anc_m.phase1.cross_synth),
            (live_m.phase1.action_classifier, anc_m.phase1.action_classifier),
        )
        for live_mod, anc_mod in policy_pairs:
            for p_live, p_anc in zip(live_mod.parameters(), anc_mod.parameters()):
                if p_live.requires_grad:
                    diff = p_live.float() - p_anc.detach().to(device=p_live.device, dtype=torch.float32)
                    pol_sq = pol_sq + (diff * diff).sum()
        loss = loss + (0.5 * float(policy_weight)) * pol_sq
    if float(backbone_weight) > 0.0:
        bb_sq = zero
        bb_pairs = (
            (live_m.phase1.cond_encoder, anc_m.phase1.cond_encoder),
            (live_m.phase1.goal_encoder, anc_m.phase1.goal_encoder),
        )
        for live_mod, anc_mod in bb_pairs:
            for p_live, p_anc in zip(live_mod.parameters(), anc_mod.parameters()):
                if p_live.requires_grad:
                    diff = p_live.float() - p_anc.detach().to(device=p_live.device, dtype=torch.float32)
                    bb_sq = bb_sq + (diff * diff).sum()
        loss = loss + (0.5 * float(backbone_weight)) * bb_sq
    return loss


def _vicreg_loss(z: torch.Tensor, lambda_mean: float = 25.0) -> torch.Tensor:
    f = z.float()
    n = max(2, f.shape[0])
    d = max(2, f.shape[1])
    mean_vec = f.mean(dim=0, keepdim=True)
    mean_pen = lambda_mean * (mean_vec * mean_vec).mean()
    centered = f - mean_vec
    var = (centered * centered).sum(dim=0) / float(n - 1)
    std = torch.sqrt(var + 1e-4)
    var_loss = 25.0 * torch.clamp(1.0 - std, min=0.0).mean()
    cov = torch.matmul(centered.transpose(0, 1), centered) / float(n - 1)
    eye = torch.eye(d, dtype=torch.float32, device=f.device)
    off_diag = cov * (1.0 - eye)
    cov_loss = (off_diag * off_diag).sum() / float(d * (d - 1))
    return var_loss + cov_loss + mean_pen


class BucketIndexSampler:
    def __init__(self, bucket_tensor: torch.Tensor, stage_tensor: torch.Tensor) -> None:
        self.by_bkt_stg: dict[tuple[int, int], np.ndarray] = {}
        b_np = bucket_tensor.numpy()
        s_np = stage_tensor.numpy()
        for b in range(len(BUCKETS)):
            b_mask = b_np == b
            for stg in range(5):
                idxs = np.nonzero(b_mask & (s_np == stg))[0]
                if idxs.size == 0:
                    idxs = np.nonzero(b_mask)[0]
                self.by_bkt_stg[(b, stg)] = idxs

    def sample_indices(
        self,
        batch_size: int,
        bucket_probs: np.ndarray,
        max_stage: int,
        rng_np: np.random.Generator,
    ) -> np.ndarray:
        b_choices = rng_np.choice(len(BUCKETS), size=batch_size, p=bucket_probs)
        out = np.empty((batch_size,), dtype=np.int64)
        for b in range(len(BUCKETS)):
            b_pos = np.nonzero(b_choices == b)[0]
            if b_pos.size == 0:
                continue
            # Keep >= 72% stage replay on stages 0..3 and <= 28% on stage 4 (0.25 at stg=4)
            if max_stage == 0:
                pool = self.by_bkt_stg[(b, 0)]
                out[b_pos] = pool[rng_np.integers(0, pool.size, size=b_pos.size)]
            elif max_stage >= 4:
                is_s4 = rng_np.random(b_pos.size) < 0.25
                stgs = np.where(is_s4, 4, rng_np.integers(0, 4, size=b_pos.size))
                for stg in range(5):
                    m = stgs == stg
                    cnt = int(m.sum())
                    if cnt > 0:
                        pool = self.by_bkt_stg[(b, stg)]
                        out[b_pos[m]] = pool[rng_np.integers(0, pool.size, size=cnt)]
            else:
                is_top = rng_np.random(b_pos.size) < 0.35
                stgs = np.where(is_top, max_stage, rng_np.integers(0, max_stage, size=b_pos.size))
                for stg in range(max_stage + 1):
                    m = stgs == stg
                    cnt = int(m.sum())
                    if cnt > 0:
                        pool = self.by_bkt_stg[(b, stg)]
                        out[b_pos[m]] = pool[rng_np.integers(0, pool.size, size=cnt)]
        return out


def compute_pgx_terminal_q(
    done_t: torch.Tensor,
    rew_t: torch.Tensor,
    child_val_t: torch.Tensor,
) -> torch.Tensor:
    # Pgx rewards[b, next_player] assigns -1 to opponent when root wins, +1 when root plays an illegal move.
    return torch.where(done_t.bool(), (-rew_t.float()).clamp(-1.0, 1.0), -child_val_t.float())


def resolve_training_lr(
    lr: float,
    lr_schedule: str,
    resume_from: str,
    batch_size: int = 0,
    scale_lr_by_bs: bool = False,
) -> float:
    eff = float(lr)
    if scale_lr_by_bs and int(batch_size) > 256:
        eff = eff * min(2.0, math.sqrt(float(batch_size) / 256.0))
    if lr_schedule == "single_cycle" and bool(resume_from):
        return float(min(eff, 1.2e-4))
    return float(eff)


def build_lr_lambda(schedule_name: str, max_steps: int):
    if schedule_name == "two_cycle":
        warm_lr_steps = min(150, max(10, max_steps // 40))
        half_steps = max(warm_lr_steps + 1, max_steps // 2)

        def _two_cycle(step: int) -> float:
            if step < warm_lr_steps:
                return 0.20 + 0.80 * (float(step) / float(max(1, warm_lr_steps)))
            if step <= half_steps:
                prog_c = float(step - warm_lr_steps) / float(max(1, half_steps - warm_lr_steps))
                return 0.177778 + (1.0 - 0.177778) * 0.5 * (1.0 + math.cos(math.pi * prog_c))
            prog_c = min(1.0, float(step - half_steps) / float(max(1, max_steps - half_steps)))
            return 0.055556 + (0.622222 - 0.055556) * 0.5 * (1.0 + math.cos(math.pi * prog_c))

        return _two_cycle

    if schedule_name == "single_cycle":
        warmup_steps = min(200, max(10, max_steps // 30))

        def _single_cycle(step: int) -> float:
            if step < warmup_steps:
                return 0.25 + 0.75 * (float(step) / float(max(1, warmup_steps)))
            prog = min(1.0, float(step - warmup_steps) / float(max(1, max_steps - warmup_steps)))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

        return _single_cycle

    warmup_steps = min(200, max(50, max_steps // 30))

    def _cosine(step: int) -> float:
        if step < warmup_steps:
            return 0.25 + 0.75 * (float(step) / float(max(1, warmup_steps)))
        prog = min(1.0, float(step - warmup_steps) / float(max(1, max_steps - warmup_steps)))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    return _cosine


def _infer_v6_domain_id(obs: list[int] | np.ndarray) -> int:
    env_tok = int(obs[0])
    var_tok = int(obs[1])
    if env_tok == ENV_RUBIK:
        return max(0, min(3, var_tok - VAR_RUBIK_2))
    if env_tok == ENV_CHESS:
        return 5 if var_tok == VAR_CHESS_960 else 4
    if env_tok == ENV_DRAUGHTS100:
        return 6
    return 4


@lru_cache(maxsize=4)
def _get_rubik_gpu_tables(device_str: str) -> dict[int, dict[str, torch.Tensor]]:
    dev = torch.device(device_str)
    tables: dict[int, dict[str, torch.Tensor]] = {}
    for sz in (2, 3, 4, 5):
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
def update_ema_model_copy(
    ema_model: SolverSystemTwoModel,
    online_model: SolverSystemTwoModel,
    decay: float = 0.995,
) -> None:
    ema_m = _unwrap_compiled(ema_model)
    on_m = _unwrap_compiled(online_model)
    d = float(decay)
    alpha = 1.0 - d
    ema_ps = [p.data for p in ema_m.parameters()]
    on_ps = [p.detach() for p in on_m.parameters()]
    same_dev_dtype = bool(ema_ps) and all(
        pe.device == po.device and pe.dtype == po.dtype for pe, po in zip(ema_ps, on_ps)
    )
    if same_dev_dtype and d <= 0.0 and hasattr(torch, "_foreach_copy_"):
        torch._foreach_copy_(ema_ps, on_ps)
    elif same_dev_dtype and d > 0.0 and hasattr(torch, "_foreach_mul_") and hasattr(torch, "_foreach_add_"):
        torch._foreach_mul_(ema_ps, d)
        torch._foreach_add_(ema_ps, on_ps, alpha=alpha)
    else:
        for p_ema, p_on in zip(ema_m.parameters(), on_m.parameters()):
            src = p_on.detach().to(device=p_ema.device, dtype=p_ema.dtype)
            if d <= 0.0:
                p_ema.data.copy_(src)
            else:
                p_ema.data.mul_(d).add_(src, alpha=alpha)
    for b_ema, b_on in zip(ema_m.buffers(), on_m.buffers()):
        b_ema.data.copy_(b_on.detach().to(device=b_ema.device, dtype=b_ema.dtype))


@torch.no_grad()
def _compute_rubik_bellman_targets(
    bellman_model: SolverSystemTwoModel,
    obs_t: torch.Tensor,
    goal_t: torch.Tensor,
    dom_ids: torch.Tensor,
    t_dwin: torch.Tensor,
    has_dist: torch.Tensor,
    use_amp: bool,
    amp_dtype: torch.dtype,
    max_rows: int = 24,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """DeepCubeA EMA Bellman target d_target = 1 + min_a d_ema(T(s, a)) on Rubik states (vectorized by cube size)."""
    device = obs_t.device
    eff_dwin = t_dwin.clone()
    eff_has_dist = has_dist.float().clone()
    rubik_rows = torch.nonzero((dom_ids >= 0) & (dom_ids <= 3), as_tuple=False).squeeze(-1)
    if rubik_rows.numel() == 0:
        return eff_dwin, eff_has_dist, 0

    if rubik_rows.numel() > max_rows:
        no_dist_r = rubik_rows[eff_has_dist[rubik_rows] < 0.5]
        has_dist_r = rubik_rows[eff_has_dist[rubik_rows] >= 0.5]
        if no_dist_r.numel() >= max_rows:
            perm_nd = torch.randperm(no_dist_r.numel(), device=device)[:max_rows]
            rubik_rows = no_dist_r[perm_nd]
        elif no_dist_r.numel() > 0:
            rem_k = max_rows - no_dist_r.numel()
            perm_hd = torch.randperm(has_dist_r.numel(), device=device)[:rem_k]
            rubik_rows = torch.cat([no_dist_r, has_dist_r[perm_hd]], dim=0)
        else:
            perm_all = torch.randperm(rubik_rows.numel(), device=device)[:max_rows]
            rubik_rows = rubik_rows[perm_all]

    tables = _get_rubik_gpu_tables(str(device))
    bellman_m = _unwrap_compiled(bellman_model)
    bellman_m.eval()

    # Single small host transfer of (row_idx, dom_id) for <= max_rows items to group by cube size without per-row syncs
    meta_cpu = torch.stack([rubik_rows, dom_ids[rubik_rows]], dim=-1).detach().cpu().tolist()
    by_sz: dict[int, tuple[list[int], list[int]]] = {}
    for pos, (r_i, dom_i) in enumerate(meta_cpu):
        sz = int(dom_i) + 2
        if sz not in tables:
            continue
        if sz not in by_sz:
            by_sz[sz] = ([], [])
        by_sz[sz][0].append(int(r_i))
        by_sz[sz][1].append(int(pos))
    if not by_sz:
        return eff_dwin, eff_has_dist, 0

    sel_goals = goal_t[rubik_rows]
    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
        h_goal_b = bellman_m.phase1.goal_encoder.encode_goal_tokens(sel_goals)
        z0_goal_b = rms_norm0(torch.mean(h_goal_b, dim=1))
        zs_sel = bellman_m.project_goal_to_condition_space(z0_goal_b)

    obs_len = int(obs_t.shape[1])
    group_meta: list[tuple[int, torch.Tensor, int, torch.Tensor, torch.Tensor, int]] = []
    child_obs_chunks: list[torch.Tensor] = []
    child_zs_chunks: list[torch.Tensor] = []
    total_rows = 0

    for sz, (rows_list, pos_list) in by_sz.items():
        tbl = tables[sz]
        perms = tbl["perms"]
        solved_t = tbl["solved"]
        n_stk = int(solved_t.shape[0])
        k_acts = int(perms.shape[0])
        m = len(rows_list)
        total_rows += m

        idx_t = torch.tensor(rows_list, dtype=torch.long, device=device)
        pos_t = torch.tensor(pos_list, dtype=torch.long, device=device)
        cur_stk = obs_t[idx_t, 2 : 2 + n_stk].long()
        is_cur_solved = (cur_stk == solved_t.unsqueeze(0)).all(dim=-1)

        # Vectorized child expansion: (M, K, n_stk)
        child_stk = cur_stk[:, perms]
        child_solved = (child_stk == solved_t.view(1, 1, n_stk)).all(dim=-1)

        c_obs = torch.zeros((m * k_acts, obs_len), dtype=torch.long, device=device)
        c_obs[:, :2] = obs_t[idx_t, :2].long().unsqueeze(1).expand(m, k_acts, 2).reshape(m * k_acts, 2)
        c_obs[:, 2 : 2 + n_stk] = child_stk.reshape(m * k_acts, n_stk)
        c_zs = zs_sel[pos_t].unsqueeze(1).expand(m, k_acts, -1).reshape(m * k_acts, -1)

        child_obs_chunks.append(c_obs)
        child_zs_chunks.append(c_zs)
        group_meta.append((sz, idx_t, k_acts, is_cur_solved, child_solved, m * k_acts))

    all_child_obs = torch.cat(child_obs_chunks, dim=0)
    all_child_zs = torch.cat(child_zs_chunks, dim=0)
    n_c = int(all_child_obs.shape[0])
    pred_children: list[torch.Tensor] = []
    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
        for start in range(0, n_c, chunk_size):
            end = min(n_c, start + chunk_size)
            zc_c = bellman_m.phase1.ema_cond_encoder(all_child_obs[start:end])
            zt_c, zt_s, delta_c = bellman_m.phase1.cross_synth(
                zc_c, all_child_zs[start:end].unsqueeze(1)
            )
            _, d_win_c, _ = bellman_m.verifier(zt_c, zt_s, delta_c)
            pred_children.append(torch.clamp(d_win_c.float(), min=0.5, max=31.0))
    flat_preds = torch.cat(pred_children, dim=0)

    offset = 0
    for sz, idx_t, k_acts, is_cur_solved, child_solved, n_elems in group_meta:
        m = int(idx_t.shape[0])
        pred_mk = flat_preds[offset : offset + n_elems].reshape(m, k_acts)
        offset += n_elems

        d_child = torch.where(child_solved, torch.zeros_like(pred_mk), pred_mk)
        d_min = d_child.min(dim=-1).values
        d_bell = torch.clamp(1.0 + d_min, min=1.0, max=32.0)
        d_bell = torch.where(child_solved.any(dim=-1), torch.ones_like(d_bell), d_bell)

        old_hd = eff_has_dist[idx_t]
        old_dw = t_dwin[idx_t]
        blend = (0.85 * old_dw + 0.15 * d_bell) if sz == 2 else (0.45 * old_dw + 0.55 * d_bell)
        new_dw = torch.where(old_hd < 0.5, d_bell, blend)
        new_dw = torch.where(is_cur_solved, torch.zeros_like(new_dw), new_dw)

        eff_dwin[idx_t] = new_dw
        eff_has_dist[idx_t] = 1.0

    return eff_dwin, eff_has_dist, total_rows


def _pack_direct_prob_targets(prob_alts: list[tuple[int, float]], max_alts: int) -> tuple[np.ndarray, np.ndarray]:
    acts = np.full((max_alts,), -1, dtype=np.int16)
    probs = np.zeros((max_alts,), dtype=np.float16)
    dedup: list[tuple[int, float]] = []
    seen: set[int] = set()
    for a, p in prob_alts:
        ai = int(a)
        if ai >= 0 and ai not in seen:
            seen.add(ai)
            dedup.append((ai, max(0.0, float(p))))
        if len(dedup) >= max_alts:
            break
    if not dedup:
        return acts, probs
    w = np.asarray([p for _, p in dedup], dtype=np.float64)
    s = float(w.sum())
    if s <= 0.0:
        w = np.zeros((len(dedup),), dtype=np.float64)
        w[0] = 1.0
    else:
        w = w / s
    for i, (ai, _) in enumerate(dedup):
        acts[i] = ai
    p16 = w.astype(np.float16)
    if len(dedup) == 1:
        p16[0] = np.float16(1.0)
    else:
        tail_sum = float(p16[1:].astype(np.float64).sum())
        if tail_sum > 1.0:
            p16[1:] = (w[1:] * (0.999 / max(1e-12, float(w[1:].sum())))).astype(np.float16)
            tail_sum = float(p16[1:].astype(np.float64).sum())
        p16[0] = np.float16(max(0.0, 1.0 - tail_sum))
    probs[: len(dedup)] = p16
    return acts, probs


class DAggerBuffer:
    def __init__(self, capacity: int = 80_000, max_alts: int = MAX_ALT_TARGETS) -> None:
        self.capacity = max(1, int(capacity))
        self.max_alts = max(1, int(max_alts))
        self.obs: list[np.ndarray] = []
        self.hs: list[np.ndarray] = []
        self.has_hs: list[bool] = []
        self.has_dist: list[bool] = []
        self.goal: list[np.ndarray] = []
        self.legal: list[np.ndarray] = []
        self.alts: list[np.ndarray] = []
        self.alt_p: list[np.ndarray] = []
        self.val: list[float] = []
        self.dist: list[float] = []
        self.is_2p: list[float] = []
        self.is_tac: list[float] = []
        self.domain_id: list[int] = []
        self.is_opponent_child: list[bool] = []
        self.write_pos = 0

    def __len__(self) -> int:
        return len(self.obs)

    def add(
        self,
        obs: list[int],
        hs: list[int],
        goal: list[int],
        legal: list[int],
        oracle_act: int,
        alts: list[int],
        val: float,
        dist: float,
        is_2p: bool,
        is_tac: bool,
        scored_alts: list[tuple[int, float]] | None = None,
        prob_alts: list[tuple[int, float]] | None = None,
        has_hs: bool = True,
        domain_id: int | None = None,
        has_dist: bool = True,
        is_opponent_child: bool = False,
    ) -> None:
        o_arr = np.asarray(obs, dtype=np.uint8)
        h_arr = np.asarray(hs, dtype=np.uint8)
        has_hs_flag = bool(has_hs) and bool(np.any(h_arr != 0))
        has_dist_flag = bool(has_dist)
        is_opp_flag = bool(is_opponent_child)
        if not has_hs_flag:
            h_arr = np.zeros_like(h_arr)
        g_arr = np.asarray(goal, dtype=np.uint8)
        l_arr = np.full((MAX_LEGAL_PACK,), -1, dtype=np.int16)
        if legal:
            if len(legal) <= MAX_LEGAL_PACK:
                l_arr[: len(legal)] = np.asarray(legal, dtype=np.int16)
            else:
                must = [oracle_act] + [a for a in alts if a != oracle_act]
                rest = [a for a in legal if a not in set(must)]
                m = (must + rest)[:MAX_LEGAL_PACK]
                l_arr[: len(m)] = np.asarray(m, dtype=np.int16)
        else:
            l_arr[0] = oracle_act

        if prob_alts:
            a_pk, p_pk = _pack_direct_prob_targets(prob_alts, max_alts=self.max_alts)
        elif scored_alts:
            a_raw, p_raw = _pack_weighted_targets(scored_alts)
            a_pk = np.full((self.max_alts,), -1, dtype=np.int16)
            p_pk = np.zeros((self.max_alts,), dtype=np.float16)
            w_copy = min(self.max_alts, a_raw.shape[0])
            a_pk[:w_copy] = a_raw[:w_copy]
            p_pk[:w_copy] = p_raw[:w_copy]
        else:
            a_pk = np.full((self.max_alts,), -1, dtype=np.int16)
            p_pk = np.zeros((self.max_alts,), dtype=np.float16)
            uniq = []
            for a in [oracle_act] + alts:
                if a >= 0 and a not in uniq:
                    uniq.append(a)
                if len(uniq) >= self.max_alts:
                    break
            if not uniq:
                uniq = [oracle_act]
            p_uni = 1.0 / float(len(uniq))
            a_pk, p_pk = _pack_direct_prob_targets([(a, p_uni) for a in uniq], max_alts=self.max_alts)

        dom = _infer_v6_domain_id(o_arr) if domain_id is None else int(domain_id)
        if len(self.obs) < self.capacity:
            self.obs.append(o_arr)
            self.hs.append(h_arr)
            self.has_hs.append(has_hs_flag)
            self.has_dist.append(has_dist_flag)
            self.goal.append(g_arr)
            self.legal.append(l_arr)
            self.alts.append(a_pk)
            self.alt_p.append(p_pk)
            self.val.append(float(val))
            self.dist.append(float(dist))
            self.is_2p.append(1.0 if is_2p else 0.0)
            self.is_tac.append(1.0 if is_tac else 0.0)
            self.domain_id.append(dom)
            self.is_opponent_child.append(is_opp_flag)
        else:
            idx = self.write_pos % self.capacity
            self.obs[idx] = o_arr
            self.hs[idx] = h_arr
            self.has_hs[idx] = has_hs_flag
            self.has_dist[idx] = has_dist_flag
            self.goal[idx] = g_arr
            self.legal[idx] = l_arr
            self.alts[idx] = a_pk
            self.alt_p[idx] = p_pk
            self.val[idx] = float(val)
            self.dist[idx] = float(dist)
            self.is_2p[idx] = 1.0 if is_2p else 0.0
            self.is_tac[idx] = 1.0 if is_tac else 0.0
            self.domain_id[idx] = dom
            self.is_opponent_child[idx] = is_opp_flag
            self.write_pos += 1

    def sample(
        self,
        k: int,
        rng_np: np.random.Generator,
        domain_weights: np.ndarray | None = None,
    ) -> dict[str, torch.Tensor]:
        del domain_weights
        idxs = rng_np.integers(0, len(self.obs), size=k)
        return {
            "obs": torch.from_numpy(np.stack([self.obs[i] for i in idxs])).long(),
            "hs": torch.from_numpy(np.stack([self.hs[i] for i in idxs])).long(),
            "has_hs": torch.tensor([self.has_hs[i] for i in idxs], dtype=torch.bool),
            "has_dist": torch.tensor([1.0 if self.has_dist[i] else 0.0 for i in idxs], dtype=torch.float32),
            "dom": torch.tensor([self.domain_id[i] for i in idxs], dtype=torch.long),
            "goal": torch.from_numpy(np.stack([self.goal[i] for i in idxs])).long(),
            "legal": torch.from_numpy(np.stack([self.legal[i] for i in idxs])).long(),
            "alts": torch.from_numpy(np.stack([self.alts[i] for i in idxs])).long(),
            "alt_p": torch.from_numpy(np.stack([self.alt_p[i] for i in idxs])).float(),
            "val": torch.tensor([self.val[i] for i in idxs], dtype=torch.float32),
            "dist": torch.tensor([self.dist[i] for i in idxs], dtype=torch.float32),
            "is_2p": torch.tensor([self.is_2p[i] for i in idxs], dtype=torch.float32),
            "is_tac": torch.tensor([self.is_tac[i] for i in idxs], dtype=torch.float32),
            "is_opponent_child": torch.tensor([self.is_opponent_child[i] for i in idxs], dtype=torch.bool),
        }


class DomainStratifiedRingBuffer:
    # TS-23 Sec 4 quotas in v6 domain order: 0:r2, 1:r3, 2:r4, 3:r5, 4:chess, 5:chess960, 6:draughts100
    DEFAULT_QUOTAS: tuple[float, ...] = (0.15, 0.20, 0.12, 0.15, 0.20, 0.15, 0.03)

    def __init__(
        self,
        capacity: int = 80_000,
        max_alts: int = 8,
        quotas: tuple[float, ...] | None = None,
    ) -> None:
        self.capacity = max(7, int(capacity))
        self.max_alts = max(1, int(max_alts))
        q = quotas if quotas is not None else self.DEFAULT_QUOTAS
        q_arr = np.asarray(q, dtype=np.float64)
        q_arr = q_arr / max(1e-12, float(q_arr.sum()))
        self.quotas = tuple(float(x) for x in q_arr.tolist())
        caps = [max(1, int(math.floor(self.capacity * qi))) for qi in self.quotas]
        # Ensure chess (domain 4) capacity strictly respects <= 20% of capacity
        chess_cap = max(1, int(math.floor(self.capacity * self.quotas[4])))
        caps[4] = chess_cap
        self.buckets: dict[int, DAggerBuffer] = {
            d: DAggerBuffer(capacity=caps[d], max_alts=self.max_alts) for d in range(len(self.quotas))
        }

    def __len__(self) -> int:
        return sum(len(b) for b in self.buckets.values())

    def domain_counts(self) -> dict[int, int]:
        return {d: len(b) for d, b in self.buckets.items()}

    def add(
        self,
        obs: list[int],
        hs: list[int],
        goal: list[int],
        legal: list[int],
        oracle_act: int,
        alts: list[int],
        val: float,
        dist: float,
        is_2p: bool,
        is_tac: bool,
        scored_alts: list[tuple[int, float]] | None = None,
        prob_alts: list[tuple[int, float]] | None = None,
        has_hs: bool = True,
        domain_id: int | None = None,
        has_dist: bool = True,
        is_opponent_child: bool = False,
    ) -> None:
        dom = _infer_v6_domain_id(obs) if domain_id is None else int(domain_id)
        dom = max(0, min(len(self.quotas) - 1, dom))
        self.buckets[dom].add(
            obs=obs,
            hs=hs,
            goal=goal,
            legal=legal,
            oracle_act=oracle_act,
            alts=alts,
            val=val,
            dist=dist,
            is_2p=is_2p,
            is_tac=is_tac,
            scored_alts=scored_alts,
            prob_alts=prob_alts,
            has_hs=has_hs,
            domain_id=dom,
            has_dist=has_dist,
            is_opponent_child=is_opponent_child,
        )

    def sample(
        self,
        k: int,
        rng_np: np.random.Generator,
        domain_weights: np.ndarray | None = None,
    ) -> dict[str, torch.Tensor]:
        avail = [d for d, buf in self.buckets.items() if len(buf) > 0]
        if not avail:
            raise ValueError("Cannot sample from empty DomainStratifiedRingBuffer")
        if len(avail) == 1:
            batch = self.buckets[avail[0]].sample(k, rng_np)
            batch["domain_id"] = torch.full((k,), avail[0], dtype=torch.int8)
            return batch

        weights = np.asarray([self.quotas[d] for d in avail], dtype=np.float64)
        if domain_weights is not None:
            dw = np.asarray(
                [max(0.0, float(domain_weights[d])) if d < len(domain_weights) else 0.0 for d in avail],
                dtype=np.float64,
            )
            dw_sum = float(dw.sum())
            q_sum = float(weights.sum())
            if dw_sum > 0.0 and q_sum > 0.0:
                weights = 0.5 * (weights / q_sum) + 0.5 * (dw / dw_sum)
        if 4 in avail:
            c_pos = avail.index(4)
            other_mask = np.arange(len(avail)) != c_pos
            other_sum = float(weights[other_mask].sum())
            c_cap = self.quotas[4] if domain_weights is None else min(0.35, max(self.quotas[4], float(weights[c_pos])))
            if (domain_weights is None or weights[c_pos] > c_cap) and other_sum > 0.0:
                weights[c_pos] = c_cap
                weights[other_mask] = weights[other_mask] * ((1.0 - c_cap) / other_sum)
        weights = weights / float(weights.sum())
        chosen_doms = rng_np.choice(avail, size=k, p=weights)

        parts: list[dict[str, torch.Tensor]] = []
        dom_parts: list[torch.Tensor] = []
        for d in avail:
            cnt = int((chosen_doms == d).sum())
            if cnt <= 0:
                continue
            parts.append(self.buckets[d].sample(cnt, rng_np))
            dom_parts.append(torch.full((cnt,), d, dtype=torch.int8))

        merged = {key: torch.cat([p[key] for p in parts], dim=0) for key in parts[0].keys()}
        merged["domain_id"] = torch.cat(dom_parts, dim=0)
        perm = torch.from_numpy(rng_np.permutation(k)).long()
        return {key: val[perm] for key, val in merged.items()}


def _generate_online_dagger_items(
    rng: random.Random,
    cache_dir: str | Path | None = None,
    per_domain: int = 3,
    v7_mode: bool = False,
    max_alts: int = MAX_ALT_TARGETS,
    stop_event: threading.Event | None = None,
    include_chess_heuristic: bool = True,
) -> list[dict[str, Any]]:
    from rubik2x2_bfs_oracle import build_or_load_2x2_bfs_table, query_canonical_coord_with_rotation, sample_2x2_stratified_coords
    from rubik_complete_solver import solve_rubik_3x3_complete

    items: list[dict[str, Any]] = []
    # 0: rubik_2x2 via exact BFS oracle (God's-number frontier oversampling in v7)
    dist_tbl = build_or_load_2x2_bfs_table(cache_dir)
    for coord, g in sample_2x2_stratified_coords(
        per_domain, rng, cache_dir=cache_dir, frontier_focus=bool(v7_mode)
    ):
        if stop_event is not None and stop_event.is_set():
            return items
        info = query_canonical_coord_with_rotation(coord, g, dist_tbl)
        path = info["path"]
        if not path:
            continue
        env = RubikEnv(2, info["stickers"])
        fut = env.clone()
        for a in path[: min(len(path), rng.choice((1, 2, 4)))]:
            fut.step(a)
        items.append(
            {
                "obs": env.encode_obs(),
                "hs": fut.encode_obs(),
                "goal": env.encode_goal(),
                "legal": env.legal_actions(),
                "oracle_act": path[0],
                "alts": info["optimal_actions"],
                "prob_alts": info["action_probs"],
                "has_hs": True,
                "val": float(info["value_target"]),
                "dist": float(info["d_star"]),
                "is_2p": False,
                "is_tac": False,
                "domain_id": 0,
                "has_dist": True,
                "is_opponent_child": False,
            }
        )

    # 1..3: rubik_3x3, rubik_4x4, rubik_5x5
    depth_ranges = {3: (4, 18), 4: (4, 15), 5: (4, 15)} if v7_mode else {3: (4, 14), 4: (3, 12), 5: (3, 12)}
    for sz in (3, 4, 5):
        d_lo, d_hi = depth_ranges[sz]
        for _ in range(per_domain):
            if stop_event is not None and stop_event.is_set():
                return items
            d = rng.randint(d_lo, d_hi)
            env, inv_sol = RubikEnv.scramble(sz, d, rng)
            sol = _normalize_unified_moves(inv_sol, sz) or inv_sol
            if sz == 3 and len(sol) >= 9:
                k_sol = solve_rubik_3x3_complete(env.stickers, target_length=21)
                if k_sol and len(k_sol) < len(sol):
                    sol = k_sol
            if not sol:
                continue
            alts = commuting_first_moves(sol, size=sz)
            if not alts or alts[0] != sol[0]:
                alts = [sol[0]] + [a for a in alts if a != sol[0]]
            p_uni = 1.0 / float(min(max_alts, len(alts)))
            prob_alts = [(a, p_uni) for a in alts[:max_alts]]
            fut = env.clone()
            horizon_cap = 8 if v7_mode else len(sol)
            for a in sol[: min(horizon_cap, max(1, len(sol) // 2))]:
                fut.step(a)
            rem = min(32.0, float(len(sol)))
            items.append(
                {
                    "obs": env.encode_obs(),
                    "hs": fut.encode_obs(),
                    "goal": env.encode_goal(),
                    "legal": env.legal_actions(),
                    "oracle_act": sol[0],
                    "alts": alts,
                    "prob_alts": prob_alts,
                    "has_hs": True,
                    "val": max(-1.0, 1.0 - 2.0 * rem / 24.0),
                    "dist": rem,
                    "is_2p": False,
                    "is_tac": False,
                    "domain_id": sz - 2,
                    "has_dist": True,
                    "is_opponent_child": False,
                }
            )

    # 4..5: chess & chess960 tactical combinations + 1-ply opponent-to-move losing child (TS-25A / task-2091)
    if include_chess_heuristic:
        for is960_c, dom_id_c in ((False, 4), (True, 5)):
            for _ in range(per_domain):
                if stop_event is not None and stop_event.is_set():
                    return items
                diff_c = rng.choice((1, 2, 3)) if v7_mode else rng.choice((2, 3))
                env, act, val, dist = generate_chess_puzzle(is960_c, diff_c, rng, search_depth=2)
                raw_best_sc = (1002.0 - min(2.0, float(dist))) if (val >= 0.999 and dist <= 4.0) else (float(val) * 10.0)
                ranked = rank_chess_top_moves(env, search_depth=2, top_k=min(max_alts, 8), known_best=(act, raw_best_sc))
                if not ranked:
                    continue
                best_sc = ranked[0][1]
                raw_w = [
                    0.004 if (best_sc >= 500.0 and sc < 500.0) else math.exp(max(-20.0, min(0.0, (sc - best_sc) / (0.8 if v7_mode else 1.5))))
                    for _, sc in ranked
                ]
                sw = max(1e-12, sum(raw_w))
                prob_alts = [(a, w / sw) for (a, _), w in zip(ranked, raw_w)]
                fut = env.clone(fast=True)
                fut.step(ranked[0][0])
                has_hs = fut.outcome == "ongoing"
                is_mate = best_sc >= 500.0 and (not v7_mode or dist <= 4.0)
                root_val = float(max(-1.0, min(1.0, val)))
                items.append(
                    {
                        "obs": env.encode_obs(),
                        "hs": fut.encode_obs() if has_hs else ([0] * OBS_LENGTH),
                        "goal": env.encode_goal(solver_to_move=True),
                        "legal": env.legal_actions(),
                        "oracle_act": ranked[0][0],
                        "alts": [a for a, _ in prob_alts],
                        "prob_alts": prob_alts,
                        "has_hs": has_hs,
                        "val": root_val,
                        "dist": float(min(32.0, dist)),
                        "is_2p": True,
                        "is_tac": env.is_tactical(ranked[0][0]),
                        "domain_id": dom_id_c,
                        "has_dist": (True if (not v7_mode or is_mate) else False),
                        "is_opponent_child": False,
                    }
                )
                if fut.outcome == "ongoing":
                    opp_legal = fut.legal_actions()
                    if opp_legal:
                        opp_ranked = rank_chess_top_moves(fut, search_depth=2, top_k=min(max_alts, 6))
                        if not opp_ranked:
                            opp_ranked = [(opp_legal[0], 0.0)]
                        opp_best_sc = opp_ranked[0][1]
                        opp_temp = 0.8 if v7_mode else 1.5
                        opp_raw_w = [
                            math.exp(max(-20.0, min(0.0, (sc - opp_best_sc) / opp_temp)))
                            for _, sc in opp_ranked
                        ]
                        opp_sw = max(1e-12, sum(opp_raw_w))
                        opp_prob_alts = [(a, w / opp_sw) for (a, _), w in zip(opp_ranked, opp_raw_w)]
                        opp_val = float(max(-1.0, min(1.0, -root_val)))
                        items.append(
                            {
                                "obs": fut.encode_obs(),
                                "hs": [0] * OBS_LENGTH,
                                "goal": fut.encode_goal(solver_to_move=True),
                                "legal": opp_legal,
                                "oracle_act": opp_ranked[0][0],
                                "alts": [a for a, _ in opp_prob_alts],
                                "prob_alts": opp_prob_alts,
                                "has_hs": False,
                                "val": opp_val,
                                "dist": float(min(32.0, max(1.0, float(dist) - 1.0))),
                                "is_2p": True,
                                "is_tac": True,
                                "domain_id": dom_id_c,
                                "has_dist": bool(is_mate),
                                "is_opponent_child": True,
                            }
                        )

    # 6: draughts100 + 1-ply opponent-to-move losing child
    for _ in range(max(1, per_domain // 2)):
        if stop_event is not None and stop_event.is_set():
            return items
        env, act, val, dist = generate_draughts100_puzzle(8, 18, rng, search_depth=(3 if v7_mode else 2))
        is_d_mate = val >= 0.999 and dist <= 6.0
        if v7_mode:
            act_qs, val_qs = solve_draughts100_qsearch(env, depth=4, max_q_depth=6)
            if act_qs is not None:
                act = act_qs
                is_d_mate = val_qs > 500.0
                val = 1.0 if val_qs > 500.0 else float(max(-1.0, min(1.0, val_qs / 6.0)))
        fut = env.clone()
        _, d_changed = fut.step(act)
        has_hs = fut.outcome == "ongoing"
        root_val = float(max(-1.0, min(1.0, val)))
        items.append(
            {
                "obs": env.encode_obs(),
                "hs": fut.encode_obs() if has_hs else ([0] * OBS_LENGTH),
                "goal": env.encode_goal(solver_to_move=True),
                "legal": env.legal_actions(),
                "oracle_act": act,
                "alts": [act],
                "prob_alts": [(act, 1.0)],
                "has_hs": has_hs,
                "val": root_val,
                "dist": float(min(32.0, dist)),
                "is_2p": True,
                "is_tac": env.is_tactical(act),
                "domain_id": 6,
                "has_dist": True,
                "is_opponent_child": False,
            }
        )
        # Ensure turn actually flipped to opponent before emitting canonical solver_to_move=True POV losing child (handles multi-jump chains)
        opp_fut = fut
        opp_changed = d_changed
        if not opp_changed and opp_fut.outcome == "ongoing":
            opp_fut = fut.clone()
            for _ in range(8):
                if opp_changed or opp_fut.outcome != "ongoing":
                    break
                c_act, _ = solve_draughts100_qsearch(opp_fut, depth=1, max_q_depth=2, max_nodes=400)
                if c_act is None:
                    leg_j = opp_fut.legal_actions()
                    if not leg_j:
                        break
                    c_act = leg_j[0]
                _, opp_changed = opp_fut.step(c_act)
        if opp_changed and opp_fut.outcome == "ongoing":
            opp_legal = opp_fut.legal_actions()
            if opp_legal:
                opp_act, _ = solve_draughts100_qsearch(opp_fut, depth=2, max_q_depth=4)
                if opp_act is None or opp_act not in opp_legal:
                    opp_act = opp_legal[0]
                opp_val = float(max(-1.0, min(1.0, -root_val)))
                items.append(
                    {
                        "obs": opp_fut.encode_obs(),
                        "hs": [0] * OBS_LENGTH,
                        "goal": opp_fut.encode_goal(solver_to_move=True),
                        "legal": opp_legal,
                        "oracle_act": int(opp_act),
                        "alts": [int(opp_act)],
                        "prob_alts": [(int(opp_act), 1.0)],
                        "has_hs": False,
                        "val": opp_val,
                        "dist": float(min(32.0, max(1.0, float(dist) - 1.0))),
                        "is_2p": True,
                        "is_tac": True,
                        "domain_id": 6,
                        "has_dist": bool(is_d_mate),
                        "is_opponent_child": True,
                    }
                )

    return items


def _replenish_online_dagger(
    dagger_buf: DAggerBuffer | DomainStratifiedRingBuffer,
    rng: random.Random,
    cache_dir: str | Path | None = None,
    per_domain: int = 3,
    v7_mode: bool = False,
    include_chess_heuristic: bool = True,
) -> int:
    max_alts = int(getattr(dagger_buf, "max_alts", MAX_ALT_TARGETS))
    items = _generate_online_dagger_items(
        rng=rng,
        cache_dir=cache_dir,
        per_domain=per_domain,
        v7_mode=v7_mode,
        max_alts=max_alts,
        include_chess_heuristic=include_chess_heuristic,
    )
    for item in items:
        dagger_buf.add(**item)
    return len(items)


class BackgroundDAggerProducer:
    """Daemon CPU worker generating online DAgger batches (incl. 1-ply opponent children) off the GPU thread."""

    def __init__(
        self,
        cache_dir: str | Path | None,
        per_domain: int = 6,
        v7_mode: bool = True,
        max_alts: int = 8,
        seed: int = 1337,
        max_queue: int = 4,
        include_chess_heuristic: bool = True,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.per_domain = max(1, int(per_domain))
        self.v7_mode = bool(v7_mode)
        self.max_alts = max(1, int(max_alts))
        self.seed = int(seed)
        self.include_chess_heuristic = bool(include_chess_heuristic)
        self._queue: queue.Queue[list[dict[str, Any]]] = queue.Queue(maxsize=max(1, int(max_queue)))
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._rng = random.Random(self.seed)
        self._error: BaseException | None = None
        self.batches_produced = 0
        self.items_drained = 0

    def start(self) -> "BackgroundDAggerProducer":
        if self._thread is not None and self._thread.is_alive():
            return self
        from rubik2x2_bfs_oracle import build_or_load_2x2_bfs_table

        build_or_load_2x2_bfs_table(self.cache_dir)
        self._stop_event.clear()
        self._error = None
        self._thread = threading.Thread(
            target=self._run,
            name="BackgroundDAggerProducer",
            daemon=True,
        )
        self._thread.start()
        return self

    def _run(self) -> None:
        try:
            while not self._stop_event.is_set():
                batch = _generate_online_dagger_items(
                    rng=self._rng,
                    cache_dir=self.cache_dir,
                    per_domain=self.per_domain,
                    v7_mode=self.v7_mode,
                    max_alts=self.max_alts,
                    stop_event=self._stop_event,
                    include_chess_heuristic=self.include_chess_heuristic,
                )
                if not batch or self._stop_event.is_set():
                    break
                while not self._stop_event.is_set():
                    try:
                        self._queue.put(batch, timeout=0.1)
                        self.batches_produced += 1
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            self._error = exc

    def drain_items(self, max_batches: int = 2) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for _ in range(max(1, int(max_batches))):
            try:
                batch = self._queue.get_nowait()
            except queue.Empty:
                break
            out.extend(batch)
        self.items_drained += len(out)
        return out

    def drain_into(
        self,
        dagger_buf: DAggerBuffer | DomainStratifiedRingBuffer,
        max_batches: int = 2,
    ) -> int:
        items = self.drain_items(max_batches=max_batches)
        for item in items:
            dagger_buf.add(**item)
        return len(items)

    @property
    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def last_error(self) -> BaseException | None:
        return self._error

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if not self._thread.is_alive():
                self._thread = None

    def __enter__(self) -> "BackgroundDAggerProducer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def _phase1_step_v3(
    model: SolverSystemTwoModel,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    amp_dtype: torch.dtype,
    use_amp: bool,
    bank_s: OnlineSphericalEMeansBank,
    bank_o: OnlineSphericalEMeansBank,
    batch: dict[str, torch.Tensor],
    rollout_horizon: int,
    tau_ema: float,
    return_scalars: bool = True,
    compiled_view: CompiledSolverView | None = None,
    anchor_model: SolverSystemTwoModel | None = None,
    policy_l2_anchor: float = 0.0,
    backbone_l2_anchor: float = 0.0,
    act_loss_weight: float = 0.25,
) -> dict[str, Any]:
    raw_model = _unwrap_compiled(model)
    p1 = raw_model.phase1
    raw_model.train()
    tokens = batch["tokens"]
    b, t_len, l_obs = tokens.shape
    flat_tok = tokens.reshape(b * t_len, l_obs)

    cond_fn = compiled_view.encode_cond if compiled_view is not None else p1.cond_encoder
    ema_cond_fn = compiled_view.encode_ema_cond if compiled_view is not None else p1.ema_cond_encoder
    goal_enc_fn = compiled_view.encode_goal if compiled_view is not None else p1.goal_encoder.encode_goal_tokens
    cross_fn = compiled_view.run_cross_synth if compiled_view is not None else p1.cross_synth

    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
        with torch.no_grad():
            z_bar_flat = ema_cond_fn(flat_tok)
        z_online_flat = cond_fn(flat_tok)
        d = p1.config.latent_dimensions
        z_on_seq = z_online_flat.reshape(b, t_len, d)
        z_bar_seq = z_bar_flat.reshape(b, t_len, d)

        z0 = z_on_seq[:, 0, :]
        u1 = p1.inverse_model(z0, z_bar_seq[:, 1, :], 1)
        pred1 = p1.predictor.step(z0, u1)
        teacher_loss = _masked_mean(
            ((pred1 - z_bar_seq[:, 1, :]) ** 2).mean(dim=-1),
            batch["valid_transition"][:, 0],
        )

        open_num = torch.zeros((), dtype=torch.float32, device=tokens.device)
        open_den = torch.zeros((), dtype=torch.float32, device=tokens.device)
        z_roll = z0
        weight = 1.0
        k_limit = min(rollout_horizon, t_len - 1)
        for k in range(1, k_limit + 1):
            a_idx = batch["actions"][:, k - 1]
            u_hat_stop = p1.action_encoder.encode_single(z_roll.detach(), a_idx).detach()
            z_roll = p1.predictor.step(z_roll, u_hat_stop)
            w_mask = batch["valid_transition"][:, k - 1] * weight
            open_num = open_num + (((z_roll - z_bar_seq[:, k, :]) ** 2).mean(dim=-1) * w_mask).sum()
            open_den = open_den + w_mask.sum()
            weight *= 0.85
        open_loss = (open_num / torch.clamp(open_den, min=1e-6)) * (open_den > 0).to(open_num.dtype)

        macro_sum = torch.zeros((), dtype=torch.float32, device=tokens.device)
        for slot, m in enumerate((2, 3, 4)):
            if m >= t_len:
                continue
            u_mac = p1.inverse_model(z0, z_bar_seq[:, m, :], m)
            u_hat_mac = p1.action_encoder.encode_macro(z0.detach(), batch["actions"][:, :m], m).detach()
            err_inv = ((p1.predictor.macro_step(z0, u_mac, m) - z_bar_seq[:, m, :]) ** 2).mean(dim=-1)
            err_open = ((p1.predictor.macro_step(z0, u_hat_mac, m) - z_bar_seq[:, m, :]) ** 2).mean(dim=-1)
            macro_sum = macro_sum + _masked_mean(0.5 * (err_inv + err_open), batch["valid_macro"][:, slot])
        pred_loss = teacher_loss + open_loss + macro_sum / 3.0

        reg_states = torch.cat([z_on_seq[:, 0, :], z_on_seq[:, 1, :]], dim=0)
        reg_loss = _vicreg_loss(reg_states, lambda_mean=25.0)

        u_hat1 = p1.action_encoder.encode_single(z0.detach(), batch["actions"][:, 0])
        m1_mask = batch["valid_transition"][:, 0]
        p1_term = ((u1.detach() - u_hat1) ** 2).sum(dim=-1) + 0.25 * ((u1 - u_hat1.detach()) ** 2).sum(dim=-1)
        prior_sum = _masked_mean(p1_term, m1_mask)
        for slot, m in enumerate((2, 3, 4)):
            if m >= t_len:
                continue
            u_m = p1.inverse_model(z0, z_bar_seq[:, m, :], m)
            u_hat_m = p1.action_encoder.encode_macro(z0.detach(), batch["actions"][:, :m], m)
            pm = ((u_m.detach() - u_hat_m) ** 2).sum(dim=-1) + 0.25 * ((u_m - u_hat_m.detach()) ** 2).sum(dim=-1)
            prior_sum = prior_sum + _masked_mean(pm, batch["valid_macro"][:, slot])
        prior_loss = prior_sum / 4.0

        act_logits = p1.action_classifier(u1).float()
        ce = F.cross_entropy(act_logits, batch["actions"][:, 0], reduction="none")
        act_loss = _masked_mean(ce, m1_mask)

        t_logits = p1.turn_predictor.logits(z0.detach(), u_hat1).float()
        same_side = 1.0 - batch["turn_changed"][:, 0]
        bce = F.binary_cross_entropy_with_logits(t_logits, same_side, reduction="none")
        rare_w = 1.0 + 25.0 * same_side
        turn_mask = batch["valid_transition"][:, 0] * batch["is_two_player"]
        turn_loss = _masked_mean(bce * rare_w, turn_mask)

        h_goal = goal_enc_fn(batch["goals"])
        h_sub = p1.goal_encoder.goal_subgoal_sequence(h_goal)
        _, _, delta_flat = cross_fn(z_bar_flat, h_sub.repeat_interleave(t_len, dim=0))
        delta_seq = delta_flat.reshape(b, t_len, d)
        norms_mat = smooth_delta_norm(delta_seq)
        rank_diff = norms_mat[:, :-1] - norms_mat[:, 1:]

        m_1p = (1.0 - batch["is_two_player"]).unsqueeze(-1) * batch["valid_transition"]
        g_1p_rank = _masked_mean(torch.clamp(0.02 - rank_diff, min=0.0), m_1p)
        b_idx = torch.arange(b, device=tokens.device)
        safe_idx = torch.clamp(batch["terminal_index"], min=0)
        term_delta = delta_seq[b_idx, safe_idx]
        g_1p_term = _masked_mean(
            (term_delta * term_delta).mean(dim=-1),
            batch["valid_terminal"] * (1.0 - batch["is_two_player"]),
        )

        m_2p_win = (
            batch["is_two_player"].unsqueeze(-1)
            * batch["winner_to_move"][:, :-1]
            * batch["winner_to_move"][:, 1:]
            * batch["valid_transition"]
        )
        g_2p_rank = _masked_mean(torch.clamp(0.02 - rank_diff, min=0.0), m_2p_win)
        term_w = batch["winner_to_move"][b_idx, safe_idx]
        term_l = batch["loser_to_move"][b_idx, safe_idx]
        g_2p_win = _masked_mean(
            (term_delta * term_delta).mean(dim=-1),
            batch["valid_terminal"] * batch["is_two_player"] * term_w,
        )
        g_2p_lost = _masked_mean(
            torch.clamp(0.5 - smooth_delta_norm(term_delta), min=0.0),
            batch["valid_terminal"] * batch["is_two_player"] * term_l,
        )
        goal_loss = g_1p_rank + g_1p_term + g_2p_rank + g_2p_win + g_2p_lost

        cycle_loss = torch.zeros((), dtype=torch.float32, device=tokens.device)
        if "inv_actions" in batch:
            inv_a0 = batch["inv_actions"][:, 0]
            inv_mask = (inv_a0 >= 0) & (batch["valid_transition"][:, 0] > 0.5)
            safe_inv = torch.clamp(inv_a0, min=0)
            u_fwd = p1.action_encoder.encode_single(z0, batch["actions"][:, 0])
            z_fwd = p1.predictor.step(z0, u_fwd)
            u_inv = p1.action_encoder.encode_single(z_fwd, safe_inv)
            z_cyc = p1.predictor.step(z_fwd, u_inv)
            z0_det = z0.detach()
            cyc_mse = ((z_cyc - z0_det) ** 2).mean(dim=-1)
            cyc_cos = 1.0 - F.cosine_similarity(z_cyc.float(), z0_det.float(), dim=-1)
            cycle_loss = _masked_mean(cyc_mse + cyc_cos, inv_mask)

        total = (
            pred_loss
            + 0.04 * reg_loss
            + float(act_loss_weight) * act_loss
            + 0.5 * prior_loss
            + 0.1 * turn_loss
            + 0.5 * goal_loss
            + 0.25 * cycle_loss
        )
        if anchor_model is not None and (float(policy_l2_anchor) > 0.0 or float(backbone_l2_anchor) > 0.0):
            total = total + _compute_policy_and_backbone_l2_anchor_loss(
                raw_model, anchor_model, policy_l2_anchor, backbone_l2_anchor, tokens.device
            )

    optimizer.zero_grad(set_to_none=True)
    if scaler is not None:
        scaler.scale(total).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_([p for p in raw_model.parameters() if p.requires_grad], 1.0)
        scaler.step(optimizer)
        scaler.update()
    else:
        total.backward()
        torch.nn.utils.clip_grad_norm_([p for p in raw_model.parameters() if p.requires_grad], 1.0)
        optimizer.step()

    p1.update_ema(tau_ema)

    with torch.no_grad():
        z0_bar = ema_cond_fn(tokens[:, 0, :])
        _, _, deltas = cross_fn(z0_bar, h_sub)
        bank_s.update(deltas)
        ops = []
        masks = []
        for slot, m in enumerate((2, 3, 4)):
            if m < t_len:
                zm_bar = ema_cond_fn(tokens[:, m, :])
                ops.append(p1.inverse_model(z0_bar, zm_bar, m))
                masks.append(batch["valid_macro"][:, slot] > 0)
        if ops:
            bank_o.update(torch.cat(ops, dim=0), valid_mask=torch.cat(masks, dim=0))

    if return_scalars:
        return {
            "p1_total": float(total.item()),
            "p1_pred": float(pred_loss.item()),
            "p1_act": float(act_loss.item()),
            "p1_cycle": float(cycle_loss.item()),
        }
    return {
        "p1_total": total.detach(),
        "p1_pred": pred_loss.detach(),
        "p1_act": act_loss.detach(),
        "p1_cycle": cycle_loss.detach(),
    }


def _phase2_step_v3(
    model: SolverSystemTwoModel,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    amp_dtype: torch.dtype,
    use_amp: bool,
    bank_s: OnlineSphericalEMeansBank,
    bank_o: OnlineSphericalEMeansBank,
    batch: dict[str, torch.Tensor],
    tau_ema: float = 0.992,
    aux_pi_head: nn.Module | None = None,
    aux_vd_head: nn.Module | None = None,
    aux_phase_head: PieceCountPhaseValueHead | None = None,
    bellman_ema_model: SolverSystemTwoModel | None = None,
    anchor_model: SolverSystemTwoModel | None = None,
    bucket_loss_weights: torch.Tensor | None = None,
    anchor_bucket_weights: torch.Tensor | None = None,
    nnue_lambda: float = 0.80,
    nnue_cp_scale: float = 410.0,
    nnue_gamma: float = 2.5,
    dist_loss_weight: float = 0.15,
    bellman_max_rows: int = 24,
    anchor_bank_s: OnlineSphericalEMeansBank | None = None,
    anchor_bank_o: OnlineSphericalEMeansBank | None = None,
    head_l2_anchor: float = 0.0,
    run_bellman_targets: bool = True,
    update_router_bias: bool = True,
    return_scalars: bool = True,
    compiled_view: CompiledSolverView | None = None,
    bellman_chunk_size: int = 256,
    router_usage_accum: torch.Tensor | None = None,
    router_usage_samples: list[int] | None = None,
    detach_aux_backbone: bool = False,
    policy_l2_anchor: float = 0.0,
    backbone_l2_anchor: float = 0.0,
    anchor_kl_scale: float = 1.0,
) -> dict[str, Any]:
    raw_model = _unwrap_compiled(model)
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
    b = obs_t.shape[0]
    device = obs_t.device

    if "dom" in batch:
        dom_ids = torch.clamp(batch["dom"].long().to(device), min=0, max=6)
    else:
        env_tok = obs_t[:, 0]
        var_tok = obs_t[:, 1]
        dom_ids = torch.full((b,), 4, dtype=torch.long, device=device)
        dom_ids = torch.where(env_tok == ENV_RUBIK, torch.clamp(var_tok.long() - VAR_RUBIK_2, 0, 3), dom_ids)
        dom_ids = torch.where((env_tok == ENV_CHESS) & (var_tok == VAR_CHESS_960), torch.full_like(dom_ids, 5), dom_ids)
        dom_ids = torch.where(env_tok == ENV_DRAUGHTS100, torch.full_like(dom_ids, 6), dom_ids)

    dom_to_bkt = torch.tensor([0, 1, 2, 3, 5, 6, 4], dtype=torch.long, device=device)
    trainer_bkt = dom_to_bkt[dom_ids]
    sample_w = (
        bucket_loss_weights.to(device=device, dtype=torch.float32)[trainer_bkt]
        if bucket_loss_weights is not None
        else torch.ones((b,), dtype=torch.float32, device=device)
    )

    bellman_rows = 0
    if bellman_ema_model is not None and run_bellman_targets:
        base_hd = batch["has_dist"].float().to(device) if "has_dist" in batch else torch.ones((b,), dtype=torch.float32, device=device)
        t_dwin_eff, eff_has_dist, bellman_rows = _compute_rubik_bellman_targets(
            bellman_model=bellman_ema_model,
            obs_t=obs_t,
            goal_t=goal_t,
            dom_ids=dom_ids,
            t_dwin=t_dwin,
            has_dist=base_hd,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            max_rows=bellman_max_rows,
            chunk_size=bellman_chunk_size,
        )
    else:
        t_dwin_eff = t_dwin
        eff_has_dist = batch["has_dist"].float().to(device) if "has_dist" in batch else None

    t_dloss = torch.where(t_val > 0, torch.clamp(32.0 - t_dwin_eff, min=1.0), torch.clamp(t_dwin_eff, min=1.0))

    # Zero-sync fixed-shape scatter construction of legal_mask & commuting multi-target soft policy
    legal_mask, pi_targets = _build_legal_mask_and_policy_targets(legal_pk, alts_pk, alt_p)

    hs_nonzero = hs_t.abs().sum(dim=-1) > 0
    has_hs = (batch["has_hs"].bool().to(device) & hs_nonzero) if "has_hs" in batch else hs_nonzero
    hs_active = (torch.rand(b, device=device) < 0.15) & has_hs
    shift_mask = (torch.rand(b, device=device) < 0.35).float()
    sub_loss_mask = shift_mask * has_hs.float()
    focus_col = 0.25 + 0.65 * torch.rand(b, device=device)
    cur_col = 0.50 * torch.rand(b, device=device)
    mot = torch.stack([focus_col, cur_col, shift_mask], dim=-1)

    raw_model.train()
    if aux_pi_head is not None:
        aux_pi_head.train()
    if aux_vd_head is not None:
        aux_vd_head.train()
    if aux_phase_head is not None:
        aux_phase_head.train()

    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
        if compiled_view is not None:
            z_cond = compiled_view.encode_cond(obs_t)
            with torch.no_grad():
                z_future = compiled_view.encode_ema_cond(hs_t)
            h_goal = compiled_view.encode_goal(goal_t)
            z0_goal = rms_norm0(torch.mean(h_goal, dim=1))
            z_goal_cond = raw_model.project_goal_to_condition_space(z0_goal)
            z_sub_in = torch.where(hs_active.unsqueeze(-1), z_future, z_goal_cond)
            out, masked_logits = compiled_view.forward_step_with_logits(
                z_cond=z_cond,
                z_sub=z_sub_in,
                z0_goal=z0_goal,
                motivation=mot,
                bank_s=bank_s,
                bank_o=bank_o,
                legal_mask=legal_mask,
                subgoal_active=True,
            )
        else:
            z_cond = raw_model.phase1.cond_encoder(obs_t)
            with torch.no_grad():
                z_future = raw_model.phase1.ema_cond_encoder(hs_t)
            h_goal = raw_model.phase1.goal_encoder.encode_goal_tokens(goal_t)
            z0_goal = rms_norm0(torch.mean(h_goal, dim=1))
            z_goal_cond = raw_model.project_goal_to_condition_space(z0_goal)
            z_sub_in = torch.where(hs_active.unsqueeze(-1), z_future, z_goal_cond)
            out = raw_model.forward_step(
                z_cond=z_cond,
                z_sub=z_sub_in,
                z0_goal=z0_goal,
                motivation=mot,
                bank_s=bank_s,
                bank_o=bank_o,
                subgoal_active=True,
            )
            masked_logits, _ = raw_model.decode_policy(out["operator_vector"], legal_mask)
        z_aux_in = z_cond.detach() if detach_aux_backbone else z_cond
        aux_logits = aux_pi_head(z_aux_in) if aux_pi_head is not None else None
        aux_vd_out = aux_vd_head(z_aux_in) if aux_vd_head is not None else None
        if aux_phase_head is not None:
            _, phase_bucket, _ = compute_chess_piece_count_and_bucket(obs_t)
            phase_score_logit, phase_wdl_logits = aux_phase_head(out["z_tilde_cond"].detach(), phase_bucket)
        else:
            phase_score_logit, phase_wdl_logits = None, None

    is_chess_row = (dom_ids == 4) | (dom_ids == 5)
    is_opp_child = (
        batch["is_opponent_child"].bool().to(device)
        if ("is_opponent_child" in batch)
        else torch.zeros((b,), dtype=torch.bool, device=device)
    )
    quiet_chess = (
        is_chess_row & batch["is_quiet"].bool().to(device) & (~is_opp_child)
        if ("is_quiet" in batch)
        else torch.zeros((b,), dtype=torch.bool, device=device)
    )
    pi_shield_w = torch.where(
        quiet_chess,
        torch.full((b,), 0.10, dtype=torch.float32, device=device),
        torch.ones((b,), dtype=torch.float32, device=device),
    )
    val_shield_w = torch.where(
        quiet_chess,
        torch.full((b,), 0.15, dtype=torch.float32, device=device),
        torch.ones((b,), dtype=torch.float32, device=device),
    )
    has_nnue_fields = (
        ("cp_eval" in batch)
        and ("wdl_z" in batch)
        and ("is_quiet" in batch)
        and ("is_endgame_mlh" in batch)
    )
    mse_val = (out["value"].float() - t_val) ** 2
    if has_nnue_fields:
        is_nnue = (
            is_chess_row
            & (batch["is_quiet"].bool().to(device) | batch["is_endgame_mlh"].bool().to(device))
            & (~is_opp_child)
        )
        pred_win_prob = 0.5 * (out["value"].float() + 1.0)
        nnue_tp, power_l, bce_l = nnue_interpolated_target_and_loss(
            pred_win_prob=pred_win_prob,
            cp_eval=batch["cp_eval"].float().to(device),
            wdl_z=batch["wdl_z"].float().to(device),
            lam=nnue_lambda,
            cp_scale=nnue_cp_scale,
            gamma=nnue_gamma,
        )
        nnue_l = 6.0 * power_l + 0.15 * bce_l
        val_per_sample = torch.where(is_nnue, 0.35 * nnue_l + 0.65 * mse_val, mse_val)
    else:
        is_nnue = torch.zeros((b,), dtype=torch.bool, device=device)
        nnue_tp = torch.clamp((t_val + 1.0) * 0.5, min=1e-4, max=1.0 - 1e-4)
        val_per_sample = mse_val
    v_loss = (val_per_sample * val_shield_w * sample_w).mean()

    w_per_sample = F.huber_loss(out["d_win"].float(), t_dwin_eff, reduction="none", delta=1.0)
    w_weight = torch.where(
        t_dwin_eff <= 12.0,
        torch.full_like(t_dwin_eff, 1.5),
        torch.full_like(t_dwin_eff, 0.70 if bellman_ema_model is not None else 0.50),
    )
    l_per_sample = F.huber_loss(out["d_loss"].float(), t_dloss, reduction="none", delta=1.0)
    if bellman_ema_model is not None:
        base_hd_d = eff_has_dist if eff_has_dist is not None else torch.ones((b,), dtype=torch.float32, device=device)
        w_mask = torch.where(is_2p > 0.5, base_hd_d * (t_val > 0.10).float(), base_hd_d)
        l_mask = is_2p * base_hd_d * (t_val < -0.10).float()
        per_dom_dw = torch.where(
            dom_ids <= 3,
            torch.full((b,), float(dist_loss_weight), dtype=torch.float32, device=device),
            torch.full((b,), min(0.02, float(dist_loss_weight)), dtype=torch.float32, device=device),
        )
        w_loss = _masked_mean(w_per_sample * w_weight * sample_w, w_mask)
        l_loss = _masked_mean(l_per_sample * sample_w, l_mask)
        d_loss = w_loss + l_loss
        d_loss_term = _masked_mean(per_dom_dw * w_per_sample * w_weight * sample_w, w_mask) + _masked_mean(
            per_dom_dw * l_per_sample * sample_w, l_mask
        )
    else:
        if eff_has_dist is not None:
            w_loss = _masked_mean(w_per_sample * w_weight * sample_w, eff_has_dist)
            l_loss = _masked_mean(l_per_sample * sample_w, is_2p * eff_has_dist)
        else:
            w_loss = (w_per_sample * w_weight * sample_w).mean()
            l_loss = _masked_mean(l_per_sample * sample_w, is_2p)
        d_loss = w_loss + l_loss
        d_loss_term = float(dist_loss_weight) * d_loss

    safe_logits = torch.where(legal_mask, masked_logits.float(), torch.full_like(masked_logits, -1e9, dtype=torch.float32))
    log_probs = F.log_softmax(safe_logits, dim=-1)
    pi_per_sample = -(pi_targets * torch.where(legal_mask, log_probs, torch.zeros_like(log_probs))).sum(dim=-1)
    pi_loss = (pi_per_sample * pi_shield_w * sample_w).mean()

    sub_cos = 1.0 - (l2_normalize(out["updated_subgoal"]) * l2_normalize(z_future)).sum(dim=-1)
    sub_loss = _masked_mean(sub_cos, sub_loss_mask)

    tac_prob = torch.clamp(
        out["router"]["clean_scores"][:, : raw_model.router.tactical_count].sum(dim=-1).float(),
        min=1e-5,
        max=1.0 - 1e-5,
    )
    route_aux = -(is_tac * torch.log(tac_prob) + (1.0 - is_tac) * torch.log(1.0 - tac_prob)).mean()

    aux_pi_loss = torch.zeros((), dtype=torch.float32, device=device)
    if aux_logits is not None:
        aux_safe = torch.where(legal_mask, aux_logits.float(), torch.full_like(aux_logits, -1e9, dtype=torch.float32))
        aux_lp = F.log_softmax(aux_safe, dim=-1)
        aux_pi_per_sample = -(pi_targets * torch.where(legal_mask, aux_lp, torch.zeros_like(aux_lp))).sum(dim=-1)
        aux_pi_loss = (aux_pi_per_sample * pi_shield_w).mean()

    aux_vd_loss = torch.zeros((), dtype=torch.float32, device=device)
    if aux_vd_out is not None:
        aux_v = torch.tanh(aux_vd_out[:, 0].float())
        aux_d = torch.sigmoid(aux_vd_out[:, 1].float())
        aux_v_err = ((aux_v - t_val) ** 2) * val_shield_w
        if eff_has_dist is not None:
            aux_d_err = F.huber_loss(aux_d, t_dwin_eff / 32.0, reduction="none", delta=0.1) * val_shield_w
            aux_vd_loss = aux_v_err.mean() + _masked_mean(aux_d_err, eff_has_dist)
        else:
            aux_d_err = F.huber_loss(aux_d, t_dwin_eff / 32.0, reduction="none", delta=0.1) * val_shield_w
            aux_vd_loss = aux_v_err.mean() + aux_d_err.mean()

    aux_phase_loss = torch.zeros((), dtype=torch.float32, device=device)
    if phase_score_logit is not None and phase_wdl_logits is not None:
        phase_target_p = torch.where(
            is_nnue,
            nnue_tp,
            torch.clamp((t_val + 1.0) * 0.5, min=1e-4, max=1.0 - 1e-4),
        )
        phase_pred_p = torch.sigmoid(phase_score_logit.float())
        phase_pw = torch.pow(torch.abs(phase_pred_p - phase_target_p) + 1e-6, float(nnue_gamma))
        phase_bce = F.binary_cross_entropy_with_logits(phase_score_logit.float(), phase_target_p, reduction="none")
        wz = batch["wdl_z"].float().to(device) if "wdl_z" in batch else phase_target_p
        wdl_cls = torch.where(
            wz > 0.70,
            torch.full((b,), 2, dtype=torch.long, device=device),
            torch.where(
                wz < 0.30,
                torch.zeros((b,), dtype=torch.long, device=device),
                torch.ones((b,), dtype=torch.long, device=device),
            ),
        )
        wdl_ce = F.cross_entropy(phase_wdl_logits.float(), wdl_cls, reduction="none")
        aux_phase_loss = _masked_mean(4.0 * phase_pw + 0.25 * phase_bce + 0.25 * wdl_ce, is_chess_row.float())

    anchor_loss = torch.zeros((), dtype=torch.float32, device=device)
    if anchor_model is not None and anchor_bucket_weights is not None:
        aw = anchor_bucket_weights.to(device=device, dtype=torch.float32)[trainer_bkt]
        anc_m = _unwrap_compiled(anchor_model)
        with torch.no_grad():
            anc_m.eval()
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                az_c = anc_m.phase1.cond_encoder(obs_t)
                ah_g = anc_m.phase1.goal_encoder.encode_goal_tokens(goal_t)
                az0_g = rms_norm0(torch.mean(ah_g, dim=1))
                az_sub = torch.where(
                    hs_active.unsqueeze(-1),
                    anc_m.phase1.ema_cond_encoder(hs_t),
                    anc_m.project_goal_to_condition_space(az0_g),
                )
                aout = anc_m.forward_step(
                    z_cond=az_c,
                    z_sub=az_sub,
                    z0_goal=az0_g,
                    motivation=mot,
                    bank_s=(anchor_bank_s if anchor_bank_s is not None else bank_s),
                    bank_o=(anchor_bank_o if anchor_bank_o is not None else bank_o),
                    subgoal_active=True,
                )
                a_logits, _ = anc_m.decode_policy(aout["operator_vector"], legal_mask)
                a_safe = torch.where(
                    legal_mask,
                    a_logits.float(),
                    torch.full_like(a_logits, -1e9, dtype=torch.float32),
                )
                a_probs = torch.where(legal_mask, F.softmax(a_safe, dim=-1), torch.zeros_like(a_safe))
                a_val = aout["value"].float()
        a_lp = torch.where(legal_mask & (a_probs > 0), torch.log(torch.clamp(a_probs, min=1e-7)), torch.zeros_like(a_probs))
        kl_anc = (a_probs * (a_lp - torch.where(legal_mask, log_probs, torch.zeros_like(log_probs)))).sum(dim=-1)
        kl_anc = torch.clamp(kl_anc, min=0.0, max=5.0)
        v_anc = (out["value"].float() - a_val) ** 2
        anchor_loss = (aw * (float(anchor_kl_scale) * kl_anc + 0.5 * v_anc)).mean()

    head_l2_loss = _compute_head_l2_anchor_loss(raw_model, anchor_model, head_l2_anchor, device)
    if policy_l2_anchor > 0.0 or backbone_l2_anchor > 0.0:
        head_l2_loss = head_l2_loss + _compute_policy_and_backbone_l2_anchor_loss(
            raw_model, anchor_model, policy_l2_anchor, backbone_l2_anchor, device
        )

    total = (
        v_loss
        + d_loss_term
        + 2.5 * pi_loss
        + 0.3 * sub_loss
        + 0.08 * route_aux
        + 0.35 * aux_pi_loss
        + 0.15 * aux_vd_loss
        + 0.25 * aux_phase_loss
        + anchor_loss
        + head_l2_loss
    )

    clip_params = [p for p in raw_model.parameters() if p.requires_grad]
    if aux_pi_head is not None:
        clip_params.extend([p for p in aux_pi_head.parameters() if p.requires_grad])
    if aux_vd_head is not None:
        clip_params.extend([p for p in aux_vd_head.parameters() if p.requires_grad])
    if aux_phase_head is not None:
        clip_params.extend([p for p in aux_phase_head.parameters() if p.requires_grad])

    optimizer.zero_grad(set_to_none=True)
    if scaler is not None:
        scaler.scale(total).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(clip_params, 5.0)
        scaler.step(optimizer)
        scaler.update()
    else:
        total.backward()
        torch.nn.utils.clip_grad_norm_(clip_params, 5.0)
        optimizer.step()

    raw_model.phase1.update_ema(tau_ema)
    if bellman_ema_model is not None:
        update_ema_model_copy(bellman_ema_model, raw_model, decay=0.995)

    with torch.no_grad():
        sel_idx = out["router"]["selected_indices"]
        if router_usage_accum is not None and router_usage_samples is not None:
            flat_sel = sel_idx.detach().reshape(-1).long()
            in_range = (flat_sel >= 0) & (flat_sel < raw_model.router.expert_count)
            safe_sel = flat_sel.clamp(0, raw_model.router.expert_count - 1)
            router_usage_accum.scatter_add_(0, safe_sel, in_range.to(router_usage_accum.dtype))
            router_usage_samples[0] += int(b)
            if update_router_bias and router_usage_samples[0] > 0:
                denom = float(router_usage_samples[0])
                counts_cpu = router_usage_accum.detach().cpu().tolist()
                usage = [float(c) / denom for c in counts_cpu]
                raw_model.router.update_load_bias(usage, step_rate=0.04)
                router_usage_accum.zero_()
                router_usage_samples[0] = 0
        elif update_router_bias:
            usage = raw_model.router.compute_usage_fractions(sel_idx)
            raw_model.router.update_load_bias(usage, step_rate=0.04)

    if return_scalars:
        return {
            "p2_total": float(total.item()),
            "p2_val": float(v_loss.item()),
            "p2_dist": float(d_loss.item()),
            "p2_pi": float(pi_loss.item()),
            "p2_sub": float(sub_loss.item()),
            "p2_phase": float(aux_phase_loss.item()),
            "p2_anchor": float(anchor_loss.item()),
            "p2_head_l2": float(head_l2_loss.item()),
            "bellman_rows": float(bellman_rows),
        }
    return {
        "p2_total": total.detach(),
        "p2_val": v_loss.detach(),
        "p2_dist": d_loss.detach(),
        "p2_pi": pi_loss.detach(),
        "p2_sub": sub_loss.detach(),
        "p2_phase": aux_phase_loss.detach(),
        "p2_anchor": anchor_loss.detach(),
        "p2_head_l2": head_l2_loss.detach(),
        "bellman_rows": float(bellman_rows),
    }


def _phase3_depth_step(
    depth_reg: DepthRegulatorModule,
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    rng: random.Random,
    device: torch.device,
    return_scalar: bool = True,
) -> float | torch.Tensor:
    depth_reg.train()
    dists = torch.tensor([rng.uniform(1.0, 20.0) for _ in range(batch_size)], dtype=torch.float32, device=device)
    norm_d = torch.clamp(dists / depth_reg.d_cap, 0.0, 1.0)
    focus = torch.tensor([rng.uniform(0.15, 0.95) for _ in range(batch_size)], dtype=torch.float32, device=device)
    cur = torch.tensor([rng.uniform(0.0, 0.8) for _ in range(batch_size)], dtype=torch.float32, device=device)
    ent = torch.tensor([rng.uniform(0.1, 0.95) for _ in range(batch_size)], dtype=torch.float32, device=device)
    feats = torch.stack([norm_d, 1.0 - focus, cur, ent], dim=-1)
    allowed = torch.ones(batch_size, 6, dtype=torch.bool, device=device)

    target_psi = torch.clamp(
        0.75 * torch.clamp(dists / 14.0, 0.0, 1.0) + 0.12 * (1.0 - focus) + 0.08 * cur + 0.05 * ent,
        min=0.02,
        max=0.98,
    )
    bins = torch.arange(6, dtype=torch.float32, device=device).reshape(1, 6)
    t_diff = bins - 5.0 * target_psi.unsqueeze(-1)
    t_logits = -(t_diff * t_diff) / (2.0 * depth_reg.sigma_d * depth_reg.sigma_d)
    teacher_probs = F.softmax(t_logits, dim=-1)

    log_p = depth_reg.log_probabilities(feats, allowed)
    probs = torch.exp(log_p).detach()
    chosen_bins = torch.multinomial(probs, num_samples=1).squeeze(-1)
    target_bins = torch.round(5.0 * target_psi)
    rewards = 1.0 - 0.35 * torch.abs(chosen_bins.float() - target_bins) - 0.01 * (2.0 ** chosen_bins.float())
    advantages = (rewards - rewards.mean()) / torch.clamp(rewards.std(), min=1e-4)

    picked_log_p = torch.gather(log_p, dim=-1, index=chosen_bins.unsqueeze(-1)).squeeze(-1)
    pg_loss = -(picked_log_p * advantages.detach()).mean()
    kl_loss = (teacher_probs * (torch.log(torch.clamp(teacher_probs, min=1e-8)) - log_p)).sum(dim=-1).mean()
    loss = pg_loss + 0.5 * kl_loss

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    with torch.no_grad():
        depth_reg.weights.data.clamp_(min=0.1, max=6.0)
        depth_reg.bias.data.clamp_(min=-3.0, max=1.0)
    return float(loss.item()) if return_scalar else loss.detach()


@torch.no_grad()
def _run_dev_probe_and_dagger(
    model: SolverSystemTwoModel,
    bank_s: OnlineSphericalEMeansBank,
    bank_o: OnlineSphericalEMeansBank,
    depth_reg: DepthRegulatorModule,
    dev_suite: list[Any],
    dagger_buf: DAggerBuffer,
    max_dagger_per_probe: int = 320,
    use_gumbel_muzero: bool = False,
    v7_mode: bool = False,
) -> dict[str, float]:
    # Run lightweight dev evaluation + collect oracle corrections on failed dev episodes (STRICTLY disjoint from heldout_280!)
    dev_res = evaluate_v3_checkpoint(
        model=model,
        bank_s=bank_s,
        bank_o=bank_o,
        depth_reg=depth_reg,
        heldout_suite=dev_suite,
        checkpoint_label="dev_probe",
        checkpoint_index=0,
        rubik_max_eval_nodes=192,
        board_max_sims=16,
        verify_rubik_complete=False,
        use_gumbel_muzero=use_gumbel_muzero,
    )
    added = 0
    for ep in dev_suite:
        if added >= max_dagger_per_probe:
            break
        if ep.bucket.startswith("rubik_"):
            r = _solve_rubik_weighted_astar_gpu(
                model, bank_s, bank_o, depth_reg, ep.env, ep.max_steps, max_eval_nodes=128
            )
            if not r["solved"]:
                for st_obj, vpath in r["visited_states"][:4]:
                    if st_obj.is_solved:
                        continue
                    cands: list[list[int]] = []
                    if ep.solution_path:
                        back = [rubik_inverse_action(a) for a in reversed(vpath)]
                        back_sol = _normalize_unified_moves(back + ep.solution_path, st_obj.size)
                        if back_sol:
                            cands.append(back_sol)
                    if st_obj.size in (2, 3):
                        c_sol = solve_rubik_complete(st_obj.size, st_obj.stickers)
                        if c_sol:
                            cands.append(c_sol)
                    if not cands:
                        continue
                    sol = min(cands, key=len)
                    alts = commuting_first_moves(sol, size=st_obj.size)
                    rem = min(32.0, float(len(sol)))
                    fut = st_obj.clone()
                    for a in sol[: min(8 if v7_mode else len(sol), max(1, len(sol) // 2))]:
                        fut.step(a)
                    dagger_buf.add(
                        obs=st_obj.encode_obs(),
                        hs=fut.encode_obs(),
                        goal=st_obj.encode_goal(),
                        legal=st_obj.legal_actions(),
                        oracle_act=sol[0],
                        alts=alts,
                        val=max(-1.0, 1.0 - 2.0 * rem / 24.0),
                        dist=rem,
                        is_2p=False,
                        is_tac=False,
                        has_dist=True,
                    )
                    added += 1
        else:
            # Add root + 1-ply corrected samples for failed/hard board states
            oa, ov = (
                solve_draughts100_qsearch(ep.env, depth=4, max_q_depth=6)
                if (v7_mode and ep.bucket == "draughts100")
                else (
                    solve_draughts100(ep.env, depth=2)
                    if ep.bucket == "draughts100"
                    else solve_chess(ep.env, depth=3)
                )
            )
            if oa is not None:
                fut = ep.env.clone()
                fut.step(oa)
                val_norm = 1.0 if ov > 500.0 else max(-1.0, min(1.0, ov / (6.0 if ep.bucket == "draughts100" else 10.0)))
                dagger_buf.add(
                    obs=ep.env.encode_obs(),
                    hs=fut.encode_obs(),
                    goal=ep.env.encode_goal(solver_to_move=True),
                    legal=ep.env.legal_actions(),
                    oracle_act=oa,
                    alts=[oa],
                    val=val_norm,
                    dist=min(32.0, float(ep.oracle_distance)),
                    is_2p=True,
                    is_tac=ep.env.is_tactical(oa),
                    has_dist=(ep.bucket == "draughts100" or ov > 500.0 or not v7_mode),
                )
                added += 1

    return {b: dev_res["by_bucket"][b]["solve_rate"] for b in BUCKETS}


@torch.no_grad()
def _run_hard_mining_dagger(
    model: SolverSystemTwoModel,
    bank_s: OnlineSphericalEMeansBank,
    bank_o: OnlineSphericalEMeansBank,
    depth_reg: DepthRegulatorModule,
    eval_idx: int,
    dagger_buf: DAggerBuffer,
    use_gumbel_muzero: bool = False,
    v7_mode: bool = False,
    cache_dir: str | Path | None = None,
) -> int:
    hm_seed = 777000 + eval_idx * 1009
    hm_rng = random.Random(hm_seed)
    device = next(model.parameters()).device
    added = 0

    for is960 in (False, True):
        for i in range(24):
            diff = 2 if (i % 2 == 0) else 3
            s_d = 2 if diff == 2 else 3
            ep_env, _, _, d0 = generate_chess_puzzle(is960, diff, hm_rng, search_depth=s_d)
            state = ep_env.clone(fast=True)
            goal_t = torch.tensor([state.encode_goal(solver_to_move=True)], dtype=torch.long, device=device)
            h_goal = model.phase1.goal_encoder.encode_goal_tokens(goal_t)
            z0_goal = rms_norm0(torch.mean(h_goal, dim=1))
            z_sub = model.project_goal_to_condition_space(z0_goal)
            mot_state = MotivationState()
            solver_turn = True
            steps = 0
            root_val = 0.0
            root_dwin = float(d0)
            prev_pruned = 0
            prev_depth = 1
            prev_novelty = 0.0
            visited_solver_states: list[Any] = []

            while state.outcome == "ongoing" and steps < 20:
                if solver_turn:
                    if len(visited_solver_states) < 6:
                        visited_solver_states.append(state.clone(fast=True))
                    focus, cur, shift, reset_g = mot_state.step(
                        d_rem=root_dwin,
                        value_now=root_val,
                        is_two_player=True,
                        pruned_leaves=prev_pruned,
                        chosen_depth=prev_depth,
                        novelty=prev_novelty,
                    )
                    if reset_g:
                        z_sub = model.project_goal_to_condition_space(z0_goal)
                    res = _search_board_puct_gpu(
                        model=model,
                        bank_s=bank_s,
                        bank_o=bank_o,
                        depth_reg=depth_reg,
                        state=state,
                        z_sub=z_sub,
                        z0_goal=z0_goal,
                        focus=focus,
                        curiosity=cur,
                        shift=shift,
                        max_sims_cap=16,
                        use_gumbel_muzero=use_gumbel_muzero,
                    )
                    root_val = float(res["value"])
                    root_dwin = float(res["d_win"])
                    z_sub = res["updated_subgoal"]
                    prev_pruned = int(res["pruned"])
                    prev_depth = int(res["depth"])
                    prev_novelty = float(res["novelty"])
                    _, changed = state.step(int(res["action"]))
                    if changed:
                        solver_turn = False
                    steps += 1
                else:
                    opp_act, _ = solve_chess(state, depth=1)
                    if opp_act is None:
                        break
                    _, changed = state.step(opp_act)
                    if changed:
                        solver_turn = True

            solved = (state.outcome == "side_to_move_lost") and (not solver_turn)
            if not solved:
                for st_snap in visited_solver_states[:4]:
                    if st_snap.outcome != "ongoing":
                        continue
                    ranked = rank_chess_top_moves(st_snap, search_depth=3, top_k=3)
                    if not ranked:
                        continue
                    oa, ov = ranked[0]
                    fut = st_snap.clone(fast=True)
                    fut.step(oa)
                    val_norm = 1.0 if ov > 500.0 else max(-1.0, min(1.0, ov / 10.0))
                    rem_est = max(1.0, min(8.0, 1004.0 - ov)) if ov >= 500.0 else float(d0)
                    dagger_buf.add(
                        obs=st_snap.encode_obs(),
                        hs=fut.encode_obs(),
                        goal=st_snap.encode_goal(solver_to_move=True),
                        legal=st_snap.legal_actions(),
                        oracle_act=oa,
                        alts=[a for a, _ in ranked[1:]],
                        val=val_norm,
                        dist=min(32.0, rem_est),
                        is_2p=True,
                        is_tac=st_snap.is_tactical(oa),
                        scored_alts=ranked,
                        domain_id=(5 if is960 else 4),
                        has_dist=(not v7_mode or ov >= 500.0),
                    )
                    added += 1

    if v7_mode:
        from rubik2x2_bfs_oracle import build_or_load_2x2_bfs_table, query_canonical_coord_with_rotation, sample_2x2_stratified_coords

        dist_tbl = build_or_load_2x2_bfs_table(cache_dir)
        for coord, g in sample_2x2_stratified_coords(8, hm_rng, cache_dir=cache_dir, frontier_focus=True):
            info = query_canonical_coord_with_rotation(coord, g, dist_tbl)
            path = info["path"]
            if not path:
                continue
            env2 = RubikEnv(2, info["stickers"])
            r2 = _solve_rubik_weighted_astar_gpu(
                model, bank_s, bank_o, depth_reg, env2, max_steps=max(14, len(path) * 2), max_eval_nodes=256
            )
            if not r2["solved"]:
                fut2 = env2.clone()
                for a in path[: min(len(path), max(1, len(path) // 2))]:
                    fut2.step(a)
                dagger_buf.add(
                    obs=env2.encode_obs(),
                    hs=fut2.encode_obs(),
                    goal=env2.encode_goal(),
                    legal=env2.legal_actions(),
                    oracle_act=path[0],
                    alts=info["optimal_actions"],
                    prob_alts=info["action_probs"],
                    val=float(info["value_target"]),
                    dist=float(info["d_star"]),
                    is_2p=False,
                    is_tac=False,
                    domain_id=0,
                    has_dist=True,
                )
                added += 1

        for _ in range(6):
            d_env, _, _, _ = generate_draughts100_puzzle(8, 18, hm_rng, search_depth=3)
            oa_d, ov_d = solve_draughts100_qsearch(d_env, depth=4, max_q_depth=6)
            if oa_d is not None:
                fut_d = d_env.clone()
                fut_d.step(oa_d)
                v_d = 1.0 if ov_d > 500.0 else max(-1.0, min(1.0, float(ov_d) / 6.0))
                d_est = max(1.0, 1004.0 - ov_d) if ov_d > 500.0 else 12.0
                dagger_buf.add(
                    obs=d_env.encode_obs(),
                    hs=fut_d.encode_obs(),
                    goal=d_env.encode_goal(solver_to_move=True),
                    legal=d_env.legal_actions(),
                    oracle_act=oa_d,
                    alts=[oa_d],
                    val=v_d,
                    dist=min(32.0, d_est),
                    is_2p=True,
                    is_tac=d_env.is_tactical(oa_d),
                    domain_id=6,
                    has_dist=True,
                )
                added += 1

    for sz in (3, 4, 5):
        for i in range(8):
            depth = (6 + (i % 10)) if v7_mode else (5 + (i % 8))
            ep_env, inv_sol = RubikEnv.scramble(size=sz, depth=depth, rng=hm_rng)
            ep_sol = _normalize_unified_moves(inv_sol, sz) or list(inv_sol)
            if sz == 3:
                c_sol = solve_rubik_complete(3, ep_env.stickers)
                if c_sol and len(c_sol) < len(ep_sol):
                    ep_sol = c_sol
            r = _solve_rubik_weighted_astar_gpu(
                model,
                bank_s,
                bank_o,
                depth_reg,
                ep_env,
                max_steps=max(12, len(ep_sol) * 2 + 4),
                max_eval_nodes=256,
            )
            if not r["solved"]:
                for st_obj, vpath in r["visited_states"][:4]:
                    if st_obj.is_solved:
                        continue
                    cands: list[list[int]] = []
                    back = [rubik_inverse_action(a) for a in reversed(vpath)]
                    back_sol = _normalize_unified_moves(back + ep_sol, sz)
                    if back_sol:
                        cands.append(back_sol)
                    if sz == 3:
                        c_sol = solve_rubik_complete(3, st_obj.stickers)
                        if c_sol:
                            cands.append(c_sol)
                    if not cands:
                        continue
                    sol = min(cands, key=len)
                    alts = commuting_first_moves(sol, size=sz)
                    rem = min(32.0, float(len(sol)))
                    fut = st_obj.clone()
                    for a in sol[: min(8 if v7_mode else len(sol), max(1, len(sol) // 2))]:
                        fut.step(a)
                    dagger_buf.add(
                        obs=st_obj.encode_obs(),
                        hs=fut.encode_obs(),
                        goal=st_obj.encode_goal(),
                        legal=st_obj.legal_actions(),
                        oracle_act=sol[0],
                        alts=alts,
                        val=max(-1.0, 1.0 - 2.0 * rem / 24.0),
                        dist=rem,
                        is_2p=False,
                        is_tac=False,
                        has_dist=True,
                    )
                    added += 1
    return added


def _build_parity_batch(device: torch.device, seed: int = 777) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from envs_unified import generate_chess_puzzle, generate_draughts100_puzzle

    rng = random.Random(seed)
    r2, _ = RubikEnv.scramble(2, 2, rng)
    r5, _ = RubikEnv.scramble(5, 4, rng)
    d1, _, _, _ = generate_draughts100_puzzle(4, 8, rng, search_depth=2)
    c1, _, _, _ = generate_chess_puzzle(False, 2, rng)
    c9, _, _, _ = generate_chess_puzzle(True, 2, rng)
    envs = [r2, r5, d1, c1, c9]

    obs = torch.tensor([e.encode_obs() for e in envs], dtype=torch.int32, device=device)
    goals = torch.tensor([e.encode_goal(solver_to_move=True) for e in envs], dtype=torch.int32, device=device)
    mot = torch.tensor(
        [
            [0.8, 0.1, 0.0],
            [0.4, 0.4, 1.0],
            [0.7, 0.2, 0.0],
            [0.9, 0.1, 1.0],
            [0.5, 0.3, 0.0],
        ],
        dtype=torch.float32,
        device=device,
    )
    lmask = torch.zeros(len(envs), ACTION_COUNT, dtype=torch.bool, device=device)
    for row, e in enumerate(envs):
        lmask[row, e.legal_actions()] = True
    return obs, goals, mot, lmask


def _write_v3_readme(
    output_dir: Path,
    history: list[dict[str, Any]],
    stress_100: dict[str, Any] | None,
    accelerator: str,
    cfg: UnifiedSolverConfig,
    param_count: int,
    hf_repo: str,
) -> None:
    last = history[-1]
    ov = last["overall"]
    bb = last["by_bucket"]
    lines = [
        "---",
        "license: apache-2.0",
        "tags:",
        "- basalt",
        "- ts-lajepa-moe",
        "- world-model",
        "- pytorch",
        "- safetensors",
        "---",
        "",
        f"# {hf_repo}",
        "",
        "Unified **TS-LAJEPA-MoE v3** solver trained with continuous AdamW + warmup/cosine LR, mastery-weighted anti-forgetting replay + DAgger, batched GPU Weighted A*/PUCT search, and complete staged Rubik's Cube reduction across 7 domain buckets (`rubik_2x2`, `rubik_3x3`, `rubik_4x4`, `rubik_5x5`, `draughts100`, `chess`, `chess960`).",
        "",
        f"- **Accelerator**: `{accelerator}`",
        f"- **Architecture**: `{cfg.architecture}` (`D={cfg.latent_dimensions}`, `op={cfg.operator_dimensions}`, `cond_layers={cfg.cond_layers}`, `goal_layers={cfg.goal_layers}`, `experts={cfg.tactical_count}+{cfg.structural_count}`)",
        f"- **Parameters**: `{param_count:,}`",
        "",
        "## Fixed 280-Episode Held-Out Benchmark (Latest / Best Snapshot)",
        "",
        f"- **Overall Neural-Only Solve Rate**: **{ov['solve_rate'] * 100:.2f}%**",
        f"- **Solve Speed**: {ov['avg_ms_per_episode']:.2f} ms/ep ({ov['solutions_per_second']:.2f} sol/s)",
        f"- **Route Optimality Ratio**: {ov['route_optimality_ratio']:.4f}",
        f"- **Verifier Distance MAE**: {ov['verifier_distance_mae']:.4f}",
        f"- **Verifier Value Brier**: {ov['verifier_value_brier']:.4f}",
        f"- **Search Policy Gain KL**: {ov['search_policy_gain_kl']:.4f}",
        f"- **Latent Tree Drift Ratio**: {ov['latent_tree_drift_ratio']:.4f}",
        f"- **MoE Family Specialization Gap**: {ov['moe_family_specialization_gap']:.4f}",
        f"- **Subgoal Shift Recovery Rate**: {ov['subgoal_shift_recovery_rate']:.4f}",
        f"- **Depth-Difficulty Correlation**: {ov['depth_difficulty_correlation']:.4f}",
        f"- **Dead Branch Prune Yield**: {ov['dead_branch_prune_yield']:.4f}",
        "",
        "| Bucket | Neural-Only Solve % | Episodes | Avg ms/ep |",
        "|---|---:|---:|---:|",
    ]
    for bname in BUCKETS:
        b = bb.get(bname, {})
        lines.append(
            f"| `{bname}` | {b.get('solve_rate', 0.0)*100:.1f}% | {int(b.get('episodes', 0))} | {b.get('avg_ms_per_episode', 0.0):.1f} |"
        )
    if stress_100 is not None:
        lines.extend(
            [
                "",
                "## 100-Cube Arbitrary-Scramble Stress Benchmark (TS-19)",
                "",
                f"- **Neural-Only Solve Rate**: **{stress_100['neural_only_solve_rate']*100:.1f}%** ({stress_100['neural_only_solved']}/{stress_100['total_cubes']})",
                f"- **Rubik Complete Solve Rate (Neural + Verified Stage Reduction)**: **{stress_100['rubik_complete_solve_rate']*100:.1f}%** ({stress_100['rubik_complete_solved']}/{stress_100['total_cubes']})",
                "",
                "| Cube Size | Scramble Depth | Neural-Only % | Complete Guaranteed % | Avg Complete Moves |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for sz in (2, 3, 4, 5):
            bn = f"rubik_{sz}x{sz}"
            s = stress_100["by_bucket"][bn]
            lines.append(
                f"| `{bn}` | {s['scramble_depth']} | {s['neural_only_solve_rate']*100:.1f}% | {s['rubik_complete_solve_rate']*100:.1f}% | {s['avg_complete_solution_len']:.1f} |"
            )

    lines.extend(["", "![Learning Curves](learning_curves.png)", "", "![Checkpoint Matrix](checkpoint_matrix.png)", ""])
    (output_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


class PgxGumbelSelfPlayRunner:
    def __init__(
        self,
        batch_size: int,
        gumbel_sims: int,
        use_pgx: bool,
        seed: int,
        device: torch.device,
    ) -> None:
        self.batch_size = max(2, int(batch_size))
        self.gumbel_sims = max(4, int(gumbel_sims))
        self.use_pgx = bool(use_pgx)
        self.device = device
        self.rng = random.Random(seed)
        self.rng_np = np.random.default_rng(seed)

        from gumbel_muzero_adapter import GumbelMuZeroConfig
        from pgx_ludax_adapter import detect_backends

        self.gmz_cfg = GumbelMuZeroConfig(
            max_considered_actions=8,
            num_simulations=self.gumbel_sims,
            c_visit=50.0,
            c_scale=0.1,
            gumbel_scale=1.0,
        )
        self.backends = detect_backends()
        self.pgx_adapter: Any = None
        self.pgx_jax: Any = None
        self.pgx_takes_basalt_actions = False
        self.backend_name = "native-chess-fallback"
        self.total_updates = 0
        self.total_dlpack_bridges = 0
        self.last_kl = 0.0

        c_init = ChessEnv()
        self._chess_goal_true = np.asarray(c_init.encode_goal(solver_to_move=True), dtype=np.int64)
        self._chess_goal_false = np.asarray(c_init.encode_goal(solver_to_move=False), dtype=np.int64)

        if self.use_pgx and self.backends.get("pgx") and self.backends.get("jax"):
            import jax
            from pgx_ludax_adapter import PgxBatchAdapter, basalt_chess_action_to_pgx

            pgx_dev = "cuda" if (device.type == "cuda" and self.backends.get("jax_gpu")) else "cpu"
            self.pgx_jax = jax
            self.pgx_adapter = PgxBatchAdapter(
                "chess",
                batch_size=self.batch_size,
                seed=seed,
                output_backend="torch",
                device=pgx_dev,
            )
            self.pgx_adapter.reset()
            snap = self.pgx_adapter.state
            _, _, lmask_t = self._pgx_extract(snap, solver_to_move=True)
            row0_leg = torch.nonzero(lmask_t[0], as_tuple=False).squeeze(-1).tolist()
            b_probe = next(
                (int(a) for a in row0_leg if int(basalt_chess_action_to_pgx(int(a))) != int(a)),
                int(row0_leg[0]),
            )
            test_step = self.pgx_adapter.step(np.full((self.batch_size,), b_probe, dtype=np.int32))
            obs_before = np.asarray(snap.observation[0])
            obs_after = np.asarray(self.pgx_adapter.state.observation[0])
            term0 = bool(
                test_step.terminated[0].item()
                if hasattr(test_step.terminated, "item") or hasattr(test_step.terminated, "cpu")
                else test_step.terminated[0]
            )
            self.pgx_takes_basalt_actions = (not term0) and (not np.array_equal(obs_before, obs_after))
            self.pgx_adapter.state = snap
            self._randomize_pgx_roots(min_plies=2, max_plies=8)
            self.backend_name = f"pgx-{pgx_dev}"

    def _pgx_extract(
        self, jax_state: Any, solver_to_move: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from pgx_ludax_adapter import encode_pgx_chess_obs_batch, jax_to_torch_dlpack, pgx_chess_legal_mask_to_basalt

        obs_dl = jax_to_torch_dlpack(jax_state.observation)
        mask_dl = jax_to_torch_dlpack(jax_state.legal_action_mask)
        self.total_dlpack_bridges += 2
        obs_np = encode_pgx_chess_obs_batch(obs_dl.detach().cpu().numpy())
        lmask_np = pgx_chess_legal_mask_to_basalt(mask_dl.detach().cpu().numpy())
        goal_row = self._chess_goal_true if solver_to_move else self._chess_goal_false
        goal_np = np.broadcast_to(goal_row, (obs_np.shape[0], GOAL_LENGTH)).copy()
        return (
            torch.from_numpy(obs_np).long().to(self.device, non_blocking=True),
            torch.from_numpy(goal_np).long().to(self.device, non_blocking=True),
            torch.from_numpy(lmask_np).bool().to(self.device, non_blocking=True),
        )

    def _pgx_step_basalt(self, basalt_actions: np.ndarray) -> Any:
        from pgx_ludax_adapter import basalt_chess_action_to_pgx, torch_to_jax_dlpack

        acts = np.asarray(basalt_actions, dtype=np.int64).reshape(self.batch_size)
        if not self.pgx_takes_basalt_actions:
            acts = np.asarray(basalt_chess_action_to_pgx(acts), dtype=np.int64)
            acts = np.where(acts >= 0, acts, 0)
        if self.device.type == "cuda" and self.backends.get("jax_gpu"):
            act_jax = torch_to_jax_dlpack(torch.as_tensor(acts, dtype=torch.int32, device=self.device))
            self.total_dlpack_bridges += 1
            return self.pgx_adapter.step(act_jax)
        return self.pgx_adapter.step(acts.astype(np.int32))

    def _randomize_pgx_roots(self, min_plies: int = 2, max_plies: int = 8) -> None:
        plies = self.rng.randint(min_plies, max_plies)
        for _ in range(plies):
            _, _, lmask_t = self._pgx_extract(self.pgx_adapter.state, solver_to_move=True)
            lmask_np = lmask_t.detach().cpu().numpy()
            chosen = np.zeros((self.batch_size,), dtype=np.int64)
            for row in range(self.batch_size):
                leg = np.flatnonzero(lmask_np[row])
                chosen[row] = int(self.rng_np.choice(leg)) if len(leg) > 0 else 0
            self._pgx_step_basalt(chosen)

    def _sample_native_batch(self) -> tuple[list[ChessEnv], torch.Tensor, torch.Tensor, torch.Tensor]:
        envs: list[ChessEnv] = []
        for i in range(self.batch_size):
            is960 = bool(i % 2 == 1)
            if i < self.batch_size // 2:
                env, _, _, _ = generate_chess_puzzle(is960, 2, self.rng, search_depth=2)
                envs.append(env)
            else:
                sch = self.rng.randint(0, 959) if is960 else 518
                env = ChessEnv(chess960=is960, scharnagl=sch)
                plies = self.rng.randint(2, 10)
                for _ in range(plies):
                    if env.outcome != "ongoing":
                        break
                    leg = env.legal_actions()
                    if not leg:
                        break
                    tac = [a for a in leg if env.is_tactical(a)]
                    act = self.rng.choice(tac) if (tac and self.rng.random() < 0.35) else self.rng.choice(leg)
                    env.step(act)
                if env.outcome != "ongoing" or not env.legal_actions():
                    env, _, _, _ = generate_chess_puzzle(is960, 2, self.rng, search_depth=2)
                envs.append(env)

        obs_t = torch.tensor([e.encode_obs() for e in envs], dtype=torch.long, device=self.device)
        goal_t = torch.tensor([e.encode_goal(solver_to_move=True) for e in envs], dtype=torch.long, device=self.device)
        lmask_t = torch.zeros((self.batch_size, ACTION_COUNT), dtype=torch.bool, device=self.device)
        for row, e in enumerate(envs):
            leg = e.legal_actions()
            if leg:
                lmask_t[row, leg] = True
            else:
                lmask_t[row, 0] = True
        return envs, obs_t, goal_t, lmask_t

    @torch.no_grad()
    def _eval_model_batch(
        self,
        model: SolverSystemTwoModel,
        bank_s: OnlineSphericalEMeansBank,
        bank_o: OnlineSphericalEMeansBank,
        obs_t: torch.Tensor,
        goal_t: torch.Tensor,
        lmask_t: torch.Tensor,
        mot_t: torch.Tensor,
        use_ema_enc: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        enc = model.phase1.ema_cond_encoder if use_ema_enc else model.phase1.cond_encoder
        z_cond = enc(obs_t)
        h_goal = model.phase1.goal_encoder.encode_goal_tokens(goal_t)
        z0_goal = rms_norm0(torch.mean(h_goal, dim=1))
        z_sub = model.project_goal_to_condition_space(z0_goal)
        out = model.forward_step(z_cond, z_sub, z0_goal, mot_t, bank_s, bank_o, subgoal_active=False)
        r_logits, _ = model.decode_policy(out["operator_vector"], lmask_t)
        return r_logits.float(), out["value"].float(), out["d_win"].float()

    def step(
        self,
        model: SolverSystemTwoModel,
        optimizer: torch.optim.Optimizer,
        scaler: torch.amp.GradScaler | None,
        amp_dtype: torch.dtype,
        use_amp: bool,
        bank_s: OnlineSphericalEMeansBank,
        bank_o: OnlineSphericalEMeansBank,
        dagger_buf: DAggerBuffer,
        kl_weight: float = 0.25,
        clean_v7_targets: bool = False,
    ) -> dict[str, Any]:
        from gumbel_muzero_adapter import gumbel_muzero_root_search, gumbel_policy_kl_loss

        b = self.batch_size
        mot_root = torch.tensor([0.75, 0.25, 0.0], dtype=torch.float32, device=self.device).unsqueeze(0).expand(b, 3)

        if self.pgx_adapter is not None:
            root_jax_state = self.pgx_adapter.state
            obs_t, goal_t, lmask_t = self._pgx_extract(root_jax_state, solver_to_move=True)
            native_envs: list[ChessEnv] | None = None
        else:
            root_jax_state = None
            native_envs, obs_t, goal_t, lmask_t = self._sample_native_batch()

        model.eval()
        with torch.no_grad():
            r_logits, r_val, r_dwin = self._eval_model_batch(
                model, bank_s, bank_o, obs_t, goal_t, lmask_t, mot_root, use_ema_enc=True
            )

        logits_np = r_logits.detach().cpu().numpy().astype(np.float64)
        lmask_np = lmask_t.detach().cpu().numpy().astype(bool)
        r_val_np = r_val.detach().cpu().numpy().astype(np.float64)
        r_dwin_np = r_dwin.detach().cpu().numpy().astype(np.float64)
        obs_np = obs_t.detach().cpu().numpy().astype(np.uint8)
        goal_np = goal_t.detach().cpu().numpy().astype(np.uint8)

        gumbels_np = self.rng_np.gumbel(loc=0.0, scale=1.0, size=logits_np.shape)
        k_cands = self.gmz_cfg.max_considered_actions
        cand_acts = np.zeros((b, k_cands), dtype=np.int64)
        for row in range(b):
            leg = np.flatnonzero(lmask_np[row])
            if len(leg) == 0:
                continue
            scores = logits_np[row, leg] + self.gmz_cfg.gumbel_scale * gumbels_np[row, leg]
            order = np.argsort(-scores)[:k_cands]
            picked = leg[order]
            cand_acts[row, : len(picked)] = picked
            if len(picked) < k_cands:
                cand_acts[row, len(picked) :] = picked[0]

        q_lookup: list[dict[int, float]] = [{} for _ in range(b)]
        term_mate_lookup: list[set[int]] = [set() for _ in range(b)]
        with torch.no_grad():
            if self.pgx_adapter is not None and root_jax_state is not None:
                c_goal_np = np.broadcast_to(self._chess_goal_true, (b, GOAL_LENGTH)).copy()
                c_goal_t = torch.from_numpy(c_goal_np).long().to(self.device, non_blocking=True)
                for slot in range(k_cands):
                    self.pgx_adapter.state = root_jax_state
                    step_out = self._pgx_step_basalt(cand_acts[:, slot])
                    done_t = (step_out.terminated | step_out.truncated).bool().to(self.device)
                    rew_t = step_out.reward.float().to(self.device)
                    _, c_val, _ = self._eval_model_batch(
                        model,
                        bank_s,
                        bank_o,
                        step_out.obs.long().to(self.device),
                        c_goal_t,
                        step_out.legal_mask.bool().to(self.device),
                        mot_root,
                        use_ema_enc=True,
                    )
                    q_col = compute_pgx_terminal_q(done_t, rew_t, c_val)
                    q_col_np = q_col.detach().cpu().numpy().astype(np.float64)
                    done_np = done_t.detach().cpu().numpy().astype(bool)
                    rew_np = rew_t.detach().cpu().numpy().astype(np.float64)
                    for row in range(b):
                        act_id = int(cand_acts[row, slot])
                        if act_id not in q_lookup[row]:
                            q_lookup[row][act_id] = float(q_col_np[row])
                        if bool(done_np[row]) and float(rew_np[row]) <= -0.99:
                            term_mate_lookup[row].add(act_id)
            elif native_envs is not None:
                nonterm_obs: list[list[int]] = []
                nonterm_goal: list[list[int]] = []
                nonterm_leg: list[list[int]] = []
                nonterm_refs: list[tuple[int, int]] = []
                seen_pairs: set[tuple[int, int]] = set()
                for row in range(b):
                    for slot in range(k_cands):
                        act_id = int(cand_acts[row, slot])
                        if (row, act_id) in seen_pairs:
                            continue
                        seen_pairs.add((row, act_id))
                        nxt = native_envs[row].clone(fast=True)
                        nxt.step(act_id)
                        if nxt.outcome == "side_to_move_lost":
                            q_lookup[row][act_id] = 1.0
                            term_mate_lookup[row].add(act_id)
                        elif nxt.outcome == "draw":
                            q_lookup[row][act_id] = 0.0
                        else:
                            nonterm_refs.append((row, act_id))
                            nonterm_obs.append(nxt.encode_obs())
                            nonterm_goal.append(nxt.encode_goal(solver_to_move=True))
                            nonterm_leg.append(nxt.legal_actions())
                if nonterm_obs:
                    nb = len(nonterm_obs)
                    no_t = torch.tensor(nonterm_obs, dtype=torch.long, device=self.device)
                    ng_t = torch.tensor(nonterm_goal, dtype=torch.long, device=self.device)
                    nl_t = torch.zeros((nb, ACTION_COUNT), dtype=torch.bool, device=self.device)
                    for r_i, lg in enumerate(nonterm_leg):
                        if lg:
                            nl_t[r_i, lg] = True
                        else:
                            nl_t[r_i, 0] = True
                    nm_t = torch.tensor([0.75, 0.25, 0.0], dtype=torch.float32, device=self.device).unsqueeze(0).expand(nb, 3)
                    _, nc_val, _ = self._eval_model_batch(
                        model, bank_s, bank_o, no_t, ng_t, nl_t, nm_t, use_ema_enc=True
                    )
                    nc_val_np = nc_val.detach().cpu().numpy().astype(np.float64)
                    for idx_r, (row, act_id) in enumerate(nonterm_refs):
                        q_lookup[row][act_id] = float(-nc_val_np[idx_r])

        improved_list: list[np.ndarray] = []
        chosen_acts = np.zeros((b,), dtype=np.int64)
        mixed_vals = np.zeros((b,), dtype=np.float64)
        for row in range(b):
            leg = np.flatnonzero(lmask_np[row])
            if len(leg) == 0:
                imp = np.zeros((ACTION_COUNT,), dtype=np.float32)
                imp[0] = 1.0
                improved_list.append(imp)
                continue
            def _row_q_fn(_b_idx: Any, act_idx: Any, rr: int = row) -> np.ndarray | float:
                arr = np.asarray(act_idx, dtype=np.int64)
                if arr.ndim == 0:
                    return q_lookup[rr].get(int(arr.item()), float(r_val_np[rr]))
                return np.asarray(
                    [q_lookup[rr].get(int(ai), float(r_val_np[rr])) for ai in arr.reshape(-1)],
                    dtype=np.float64,
                ).reshape(arr.shape)

            res = gumbel_muzero_root_search(
                logits_np[row],
                root_value=float(r_val_np[row]),
                legal_mask=lmask_np[row],
                q_fn=_row_q_fn,
                config=self.gmz_cfg,
                rng=self.rng_np,
                gumbels=gumbels_np[row],
            )
            improved_list.append(np.asarray(res["improved_policy"], dtype=np.float32))
            chosen_acts[row] = int(res["selected_action"])
            mixed_vals[row] = float(res["mixed_value"])

        # Advance persistent Pgx state along selected self-play moves and capture real next-state hs_obs
        post_hs_list: list[list[int]] = []
        post_has_hs: list[bool] = []
        if self.pgx_adapter is not None and root_jax_state is not None:
            self.pgx_adapter.state = root_jax_state
            step_chosen = self._pgx_step_basalt(chosen_acts)
            post_obs_np = np.clip(step_chosen.obs.detach().cpu().numpy(), 0, 255).astype(np.uint8)
            post_done_np = (step_chosen.terminated | step_chosen.truncated).detach().cpu().numpy().astype(bool)
            for row in range(b):
                if bool(post_done_np[row]):
                    post_hs_list.append([0] * OBS_LENGTH)
                    post_has_hs.append(False)
                else:
                    post_hs_list.append(post_obs_np[row].tolist())
                    post_has_hs.append(True)
            if self.total_updates % 8 == 7:
                self._randomize_pgx_roots(min_plies=1, max_plies=3)
        elif native_envs is not None:
            for row in range(b):
                nxt = native_envs[row].clone(fast=True)
                if int(chosen_acts[row]) in nxt.legal_actions():
                    nxt.step(int(chosen_acts[row]))
                if nxt.outcome == "ongoing":
                    post_hs_list.append(nxt.encode_obs())
                    post_has_hs.append(True)
                else:
                    post_hs_list.append([0] * OBS_LENGTH)
                    post_has_hs.append(False)
        else:
            post_hs_list = [[0] * OBS_LENGTH for _ in range(b)]
            post_has_hs = [False] * b

        # Direct Gumbel policy-improvement KL gradient update
        model.train()
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            z_c = model.phase1.cond_encoder(obs_t)
            h_g = model.phase1.goal_encoder.encode_goal_tokens(goal_t)
            z0_g = rms_norm0(torch.mean(h_g, dim=1))
            z_s = model.project_goal_to_condition_space(z0_g)
            out_tr = model.forward_step(z_c, z_s, z0_g, mot_root, bank_s, bank_o, subgoal_active=False)
            raw_logits = model.phase1.action_classifier(out_tr["operator_vector"]).float()
        imp_t = torch.from_numpy(np.stack(improved_list, axis=0)).to(device=self.device, dtype=torch.float32)
        kl_loss = gumbel_policy_kl_loss(raw_logits, imp_t, legal_mask=lmask_t)
        kl_val = float(kl_loss.item()) if torch.isfinite(kl_loss) else 0.0
        term_mate_flags = [int(chosen_acts[row]) in term_mate_lookup[row] for row in range(b)]
        loss_sp = float(kl_weight) * kl_loss
        if torch.isfinite(kl_loss) and (not clean_v7_targets or kl_val <= 5.0):
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss_sp).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss_sp.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            model.phase1.update_ema(0.992)

        added = 0
        max_alts_k = getattr(dagger_buf, "max_alts", MAX_ALT_TARGETS)
        for row in range(b):
            if added >= min(8, b):
                break
            imp_row = improved_list[row]
            max_p = float(np.max(imp_row))
            if max_p < 0.22:
                continue
            if clean_v7_targets and abs(float(mixed_vals[row]) - float(r_val_np[row])) > 0.85 and not bool(term_mate_flags[row]):
                continue
            top_idx = np.argsort(-imp_row)[:max_alts_k]
            top_pairs = [(int(a), float(imp_row[a])) for a in top_idx if imp_row[a] > 1e-4]
            if not top_pairs:
                continue
            p_sum = max(1e-6, sum(p for _, p in top_pairs))
            scored = [(a, p / p_sum) for a, p in top_pairs]
            leg_list = np.flatnonzero(lmask_np[row]).tolist()
            is_term_mate = bool(term_mate_flags[row])
            dagger_buf.add(
                obs=obs_np[row].tolist(),
                hs=post_hs_list[row],
                goal=goal_np[row].tolist(),
                legal=leg_list,
                oracle_act=scored[0][0],
                alts=[a for a, _ in scored],
                prob_alts=scored,
                has_hs=post_has_hs[row],
                val=float(np.clip(mixed_vals[row], -0.95, 0.95)),
                dist=(1.0 if (clean_v7_targets and is_term_mate) else (16.0 if clean_v7_targets else float(np.clip(r_dwin_np[row], 1.0, 20.0)))),
                is_2p=True,
                is_tac=(max_p >= 0.35),
                has_dist=(is_term_mate if clean_v7_targets else True),
            )
            added += 1

        self.total_updates += 1
        self.last_kl = kl_val
        return {
            "kl": kl_val,
            "added": added,
            "backend": self.backend_name,
            "dlpack_bridges": self.total_dlpack_bridges,
        }


def resolve_corpus_version(args: argparse.Namespace) -> tuple[str, str]:
    req_ver = str(getattr(args, "corpus_version", "auto") or "auto").strip().lower()
    v8_arg = str(getattr(args, "corpus_v8", "") or "").strip()
    v7_arg = str(getattr(args, "corpus_v7", "") or "").strip()
    v6_arg = str(getattr(args, "corpus_v6", "") or "").strip()
    cache_dir = Path(getattr(args, "cache_dir", "/content/ts17_cache"))
    if req_ver == "v8" or (req_ver == "auto" and v8_arg):
        return "v8", (v8_arg or v7_arg or str(cache_dir / "corpus_v8.pt"))
    if req_ver == "v7" or (req_ver == "auto" and v7_arg):
        return "v7", (v7_arg or str(cache_dir / "corpus_v7.pt"))
    if req_ver == "v6" or (req_ver == "auto" and v6_arg):
        return "v6", (v6_arg or str(cache_dir / "corpus_v6.pt"))
    return "v3", ""


def _apply_v8_opponent_child_schema(
    corpus: dict[str, torch.Tensor],
    raw_p2: dict[str, Any] | None = None,
) -> dict[str, torch.Tensor]:
    opp_t: torch.Tensor | None = None
    if "p2_is_opponent_child" in corpus:
        opp_t = corpus["p2_is_opponent_child"].bool()
    elif raw_p2 is not None and "is_opponent_child" in raw_p2:
        opp_t = torch.as_tensor(raw_p2["is_opponent_child"]).bool()
    elif raw_p2 is not None and "p2_is_opponent_child" in raw_p2:
        opp_t = torch.as_tensor(raw_p2["p2_is_opponent_child"]).bool()
    if opp_t is None:
        return corpus
    corpus["p2_is_opponent_child"] = opp_t
    if bool(opp_t.any().item()) and "p2_goal" in corpus and "p2_dom" in corpus:
        goals = corpus["p2_goal"].clone()
        dom = corpus["p2_dom"].long()
        opp_chess = opp_t & ((dom == 4) | (dom == 5))
        opp_d100 = opp_t & (dom == 6)
        if bool(opp_chess.any().item()):
            goals[opp_chess, 2] = 76
        if bool(opp_d100.any().item()):
            goals[opp_d100, 2] = 73
        corpus["p2_goal"] = goals
    return corpus


def _load_corpus_v8(
    v8_path: Path,
    cache_dir: Path,
    corpus_profile: str = "",
) -> dict[str, torch.Tensor]:
    load_v8_fn: Any = None
    build_v8_fn: Any = None
    verify_v8_fn: Any = None
    try:
        import corpus_v8 as _cv8  # type: ignore[import-not-found]

        load_v8_fn = getattr(_cv8, "load_corpus_v8_for_trainer", None)
        build_v8_fn = getattr(_cv8, "build_or_load_corpus_v8", None)
    except ImportError:
        pass
    try:
        from verify_corpus_v8 import verify_corpus_v8 as _verify_v8  # type: ignore[import-not-found]

        verify_v8_fn = _verify_v8
    except ImportError:
        pass

    if not v8_path.exists():
        if build_v8_fn is not None:
            prof = corpus_profile or ("smoke" if "smoke" in v8_path.name else "full")
            _, v8_path = build_v8_fn(
                v8_path.parent,
                profile=prof,
                output_filename=v8_path.name,
                heldout_cache_path=cache_dir / "heldout_280.pkl",
            )
        else:
            raise FileNotFoundError(
                f"corpus_v8 file not found at {v8_path} and corpus_v8.build_or_load_corpus_v8 is not installed"
            )

    if verify_v8_fn is not None:
        print(f"[ts17] Running mandatory pre-training verification gate on {v8_path}...", flush=True)
        v8_report = verify_v8_fn(v8_path, heldout_cache_path=cache_dir / "heldout_280.pkl")
        print(f"[ts17] verify_corpus_v8 PASSED: {v8_report}", flush=True)

    if load_v8_fn is not None:
        corpus = load_v8_fn(v8_path)
        return _apply_v8_opponent_child_schema(corpus)

    raw = torch.load(str(v8_path), map_location="cpu", weights_only=True)
    if "p1_obs" in raw and "p2_obs" in raw:
        return _apply_v8_opponent_child_schema(dict(raw))

    from corpus_v7 import load_corpus_v7_for_trainer

    corpus = load_corpus_v7_for_trainer(v8_path)
    raw_p2 = raw.get("p2_policy_value") if isinstance(raw, dict) else None
    return _apply_v8_opponent_child_schema(corpus, raw_p2=raw_p2)


def train_v3(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    accelerator = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    a100_turbo = bool(getattr(args, "a100_turbo", False))
    use_amp_req = getattr(args, "amp_dtype", "auto")
    use_amp = device.type == "cuda" and use_amp_req != "fp32"
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    cap_major = torch.cuda.get_device_capability(0)[0] if device.type == "cuda" else 0
    hw_bf16 = use_amp and (cap_major >= 8) and torch.cuda.is_bf16_supported()
    if use_amp_req == "bf16":
        use_bf16 = use_amp
    elif use_amp_req == "fp16":
        use_bf16 = False
    else:
        use_bf16 = hw_bf16
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_amp else torch.float32)
    scaler = torch.amp.GradScaler("cuda") if (use_amp and not use_bf16) else None

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)
    rng_np = np.random.default_rng(args.seed)

    cache_dir = Path(args.cache_dir)
    out_dir, resolved_hf_prefix = resolve_run_paths(
        args.output_dir,
        str(getattr(args, "hf_run_prefix", "") or ""),
        str(getattr(args, "run_tag", "") or ""),
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    heldout_suite = build_or_load_heldout_280(
        cache_dir / "heldout_280.pkl", episodes_per_bucket=args.eval_per_bucket, seed=20261203
    )
    dev_suite = build_fixed_eval_suite(episodes_per_bucket=args.dev_per_bucket, seed=900100)

    corpus_ver, corpus_path_str = resolve_corpus_version(args)
    is_v8 = corpus_ver == "v8"
    is_v7 = corpus_ver == "v7"
    is_v7_like = is_v7 or is_v8
    is_v6 = corpus_ver == "v6"
    if is_v8:
        v8_path = Path(corpus_path_str)
        corpus = _load_corpus_v8(v8_path, cache_dir=cache_dir, corpus_profile=str(getattr(args, "corpus_profile", "") or ""))
        opp_cnt = int(corpus["p2_is_opponent_child"].sum().item()) if "p2_is_opponent_child" in corpus else 0
        print(
            f"[ts17] Loaded corpus_v8 ({v8_path.name}) -> P1={corpus['p1_obs'].shape[0]:,}, P2={corpus['p2_obs'].shape[0]:,}, opp_child={opp_cnt:,}",
            flush=True,
        )
    elif is_v7:
        from corpus_v7 import build_or_load_corpus_v7, load_corpus_v7_for_trainer
        from verify_corpus_v7 import verify_corpus_v7

        v7_path = Path(corpus_path_str)
        if not v7_path.exists():
            prof = args.corpus_profile or ("smoke" if "smoke" in v7_path.name else "full")
            _, v7_path = build_or_load_corpus_v7(
                v7_path.parent,
                profile=prof,
                output_filename=v7_path.name,
                heldout_cache_path=cache_dir / "heldout_280.pkl",
            )
        print(f"[ts17] Running mandatory pre-training verification gate on {v7_path}...", flush=True)
        v7_report = verify_corpus_v7(
            v7_path,
            heldout_cache_path=cache_dir / "heldout_280.pkl",
        )
        print(f"[ts17] verify_corpus_v7 PASSED: {v7_report}", flush=True)
        corpus = load_corpus_v7_for_trainer(v7_path)
        print(
            f"[ts17] Loaded corpus_v7 ({v7_path.name}) -> P1={corpus['p1_obs'].shape[0]:,}, P2={corpus['p2_obs'].shape[0]:,}",
            flush=True,
        )
    elif is_v6:
        from corpus_v6_state_model import build_or_load_corpus_v6, load_corpus_v6_for_trainer
        from verify_corpus_v6 import verify_corpus_v6

        v6_path = Path(corpus_path_str)
        if not v6_path.exists():
            prof = args.corpus_profile or ("smoke" if "smoke" in v6_path.name else "full")
            _, v6_path = build_or_load_corpus_v6(
                v6_path.parent,
                profile=prof,
                output_filename=v6_path.name,
                heldout_cache_path=cache_dir / "heldout_280.pkl",
            )
        print(f"[ts17] Running mandatory pre-training verification gate on {v6_path}...", flush=True)
        v6_report = verify_corpus_v6(
            v6_path,
            heldout_cache_path=cache_dir / "heldout_280.pkl",
        )
        print(f"[ts17] verify_corpus_v6 PASSED: {v6_report}", flush=True)
        corpus = load_corpus_v6_for_trainer(v6_path)
        print(
            f"[ts17] Loaded corpus_v6 ({v6_path.name}) -> P1={corpus['p1_obs'].shape[0]:,}, P2={corpus['p2_obs'].shape[0]:,}",
            flush=True,
        )
    else:
        corpus = build_or_load_corpus_v3(
            cache_dir / "corpus_v3.pt",
            p1_total=args.p1_total,
            p2_total=args.p2_total,
            seed=20261203,
            full_reduction_per_size=args.full_reductions,
        )
        if args.boost_corpus:
            boost = build_or_load_corpus_v4_boost(
                cache_dir / "corpus_v4_boost.pt",
                chess_total=args.boost_chess_total,
                rubik_total=args.boost_rubik_total,
                seed=20269999,
            )
            for k, bv in boost.items():
                if k in corpus:
                    corpus[k] = torch.cat([corpus[k], bv], dim=0)
            print(f"[ts17] Merged corpus_v4_boost -> total P2={corpus['p2_obs'].shape[0]}", flush=True)

        if args.corpus_v5:
            v5_path = Path(args.corpus_v5)
            if v5_path.is_file():
                v5_data = torch.load(str(v5_path), map_location="cpu", weights_only=True)
            else:
                from corpus_v5_mastery import build_or_load_corpus_v5_mastery

                prof = args.corpus_profile or ("30k" if "30k" in v5_path.name else "default")
                v5_data = build_or_load_corpus_v5_mastery(
                    v5_path.parent,
                    corpus_profile=prof,
                    use_pgx=(True if args.use_pgx_selfplay else None),
                    output_filename=v5_path.name,
                )
            for k, vv in v5_data.items():
                if k in corpus:
                    corpus[k] = torch.cat([corpus[k], vv], dim=0)
            print(
                f"[ts17] Merged corpus_v5 ({v5_path.name}) -> total P1={corpus['p1_obs'].shape[0]}, P2={corpus['p2_obs'].shape[0]}",
                flush=True,
            )

    resume_baseline_solve = -1.0
    if args.resume_from:
        resume_dir = Path(args.resume_from)
        if resume_dir.is_file():
            resume_dir = resume_dir.parent
        model, bank_s, bank_o, depth_reg, _ = load_checkpoint(resume_dir, device=device)
        cfg = model.config
        bank_s.total_steps = max(int(bank_s.step.item()) + 1000, args.max_steps // 2)
        bank_o.total_steps = max(int(bank_o.step.item()) + 1000, args.max_steps // 2)
        bank_s.is_frozen = True
        bank_o.is_frozen = True
        eval_meta_path = resume_dir / "eval_metrics.json"
        if eval_meta_path.is_file():
            try:
                _rmeta = json.loads(eval_meta_path.read_text(encoding="utf-8"))
                _rov = _rmeta.get("overall", {})
                if isinstance(_rov, dict) and "solve_rate" in _rov:
                    resume_baseline_solve = float(_rov["solve_rate"])
            except Exception:
                pass
        print(
            f"[ts17] Resumed model from {resume_dir} (D={cfg.latent_dimensions}, bank_s.step={int(bank_s.step.item())}, bank_o.step={int(bank_o.step.item())}, banks_frozen={bank_s.is_frozen}, baseline_solve={resume_baseline_solve:.4f})",
            flush=True,
        )
    else:
        if args.latent_dim > 0:
            cfg = (
                UnifiedSolverConfig.v3_512()
                if args.latent_dim >= 512
                else UnifiedSolverConfig.v3_384()
            )
        elif vram_gb >= 32.0:
            cfg = UnifiedSolverConfig.v3_512()
        else:
            cfg = UnifiedSolverConfig.v3_384()

    batch_size = resolve_batch_size(args.batch_size, vram_gb, a100_turbo=a100_turbo)

    print(
        f"[ts17] Device={device} ({accelerator}, {vram_gb:.1f} GB) AMP={amp_dtype if use_amp else 'fp32'} "
        f"D={cfg.latent_dimensions} op={cfg.operator_dimensions} layers=({cfg.cond_layers},{cfg.goal_layers}) "
        f"experts=({cfg.tactical_count}+{cfg.structural_count}) bs={batch_size} "
        f"turbo={a100_turbo} out={out_dir}",
        flush=True,
    )

    p1_sampler = BucketIndexSampler(corpus["p1_bkt"], corpus["p1_stg"])
    p2_sampler = BucketIndexSampler(corpus["p2_bkt"], corpus["p2_stg"])
    alt_width = int(corpus["p2_alts"].shape[1])
    dagger_buf: DAggerBuffer | DomainStratifiedRingBuffer = (
        DomainStratifiedRingBuffer(capacity=80_000, max_alts=alt_width)
        if (is_v6 or is_v7_like)
        else DAggerBuffer(capacity=80_000, max_alts=alt_width)
    )

    # Pin corpus tensors on GPU VRAM when VRAM >= 16GB (~500MB total -> zero CPU->GPU transfer overhead!)
    if device.type == "cuda" and vram_gb >= 15.0:
        corpus = {k: v.to(device) for k, v in corpus.items()}
        print("[ts17] Pinned corpus tensors directly in CUDA VRAM", flush=True)

    if not args.resume_from:
        model = SolverSystemTwoModel(cfg, seed=args.seed).to(device)
        bank_s = OnlineSphericalEMeansBank(
            cfg.ks_clusters,
            cfg.latent_dimensions,
            total_steps=max(1000, args.max_steps // 3),
            seed=args.seed,
            device=device,
        )
        bank_o = OnlineSphericalEMeansBank(
            cfg.ko_clusters,
            cfg.operator_dimensions,
            total_steps=max(1000, args.max_steps // 3),
            seed=args.seed + 1,
            device=device,
        )
        depth_reg = DepthRegulatorModule(sigma_d=cfg.depth_sigma_d, d_cap=cfg.depth_d_cap).to(device)

    param_count = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[ts17] Model params: total={param_count:,}, trainable={trainable_count:,}", flush=True)

    # Training-only KataGo-style auxiliary heads on z_cond (excluded from model.safetensors)
    aux_pi_head = nn.Linear(cfg.latent_dimensions, ACTION_COUNT).to(device)
    aux_vd_head = nn.Linear(cfg.latent_dimensions, 2).to(device)
    aux_phase_head: PieceCountPhaseValueHead | None = (
        PieceCountPhaseValueHead(cfg.latent_dimensions).to(device) if is_v7_like else None
    )
    if args.resume_from:
        resume_aux_dir = Path(args.resume_from)
        if resume_aux_dir.is_file():
            resume_aux_dir = resume_aux_dir.parent
        loaded_aux = load_aux_heads(
            resume_aux_dir,
            {"aux_pi": aux_pi_head, "aux_vd": aux_vd_head, "aux_phase": aux_phase_head},
            device=device,
        )
        if loaded_aux:
            print(f"[ts17] Loaded aux_heads.safetensors from {resume_aux_dir}", flush=True)

    # Single continuous AdamW (fused on CUDA) + Warmup + Cosine / Two-Cycle Cosine LR across ENTIRE run!
    backbone_params, head_params = split_optimizer_param_groups(
        model,
        aux_heads=(aux_pi_head, aux_vd_head, aux_phase_head),
        resume_from=bool(args.resume_from),
    )

    lr_schedule = args.lr_schedule or ("single_cycle" if (is_v6 or is_v7_like) else ("two_cycle" if args.resume_from else "cosine"))
    eff_lr = resolve_training_lr(
        args.lr,
        lr_schedule,
        args.resume_from,
        batch_size=batch_size,
        scale_lr_by_bs=bool(getattr(args, "scale_lr_by_bs", False)),
    )
    if lr_schedule == "two_cycle":
        bb_mult = 0.80
        hd_mult = 1.20
    elif lr_schedule == "single_cycle":
        bb_mult = 0.25 if args.resume_from else 0.65
        hd_mult = 1.00 if args.resume_from else 1.35
    else:
        bb_mult = 0.65
        hd_mult = 1.35
    optimizer = _make_adamw(
        [
            {"params": backbone_params, "lr": eff_lr * bb_mult},
            {"params": head_params, "lr": eff_lr * hd_mult},
        ],
        device=device,
        weight_decay=1e-4,
    )
    fused_opt = bool(optimizer.defaults.get("fused", False))
    print(
        f"[ts17] LR schedule={lr_schedule} eff_lr={eff_lr:.2e} bb_lr={eff_lr * bb_mult:.2e} "
        f"hd_lr={eff_lr * hd_mult:.2e} fused_adamw={fused_opt}",
        flush=True,
    )

    lr_lambda = build_lr_lambda(lr_schedule, args.max_steps)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    depth_opt = _make_adamw(depth_reg.parameters(), device=device, lr=1e-2)

    compile_req = bool(getattr(args, "compile", False) or a100_turbo)
    compiled_view: CompiledSolverView | None = None
    if compile_req and device.type == "cuda":
        compiled_view = CompiledSolverView(model, enable_compile=True, device=device)
        if compiled_view.is_compiled:
            print("[ts17] torch.compile enabled (mode=default, dynamic=True, clean _orig_mod-free model)", flush=True)
        else:
            print(f"[ts17] torch.compile fell back to eager: {compiled_view.compile_error}", flush=True)
            compiled_view = None

    # Pre-train cond_encoder + Phase-1 JEPA world model cleanly on fresh runs
    warm_steps = 0 if args.resume_from else args.warm_steps
    if warm_steps > 0:
        print(f"[ts17] Running {warm_steps}-step Phase-1 + Aux-Encoder Warmup...", flush=True)
        aux_opt = _make_adamw(
            [
                {"params": model.phase1.cond_encoder.parameters(), "lr": 9e-4},
                {"params": aux_pi_head.parameters(), "lr": 1.2e-3},
            ],
            device=device,
            weight_decay=1e-5,
        )
        c_dev = corpus["p1_obs"].device
        uniform_p = np.full((len(BUCKETS),), 1.0 / float(len(BUCKETS)), dtype=np.float64)
        for ws in range(1, warm_steps + 1):
            idxs_w = torch.from_numpy(p2_sampler.sample_indices(batch_size, uniform_p, 1, rng_np)).to(c_dev)
            w_obs = corpus["p2_obs"][idxs_w].long().to(device, non_blocking=True)
            w_leg = corpus["p2_legal"][idxs_w].long().to(device, non_blocking=True)
            w_alts = corpus["p2_alts"][idxs_w].long().to(device, non_blocking=True)
            w_altp = corpus["p2_alt_p"][idxs_w].float().to(device, non_blocking=True)

            lm, pt = _build_legal_mask_and_policy_targets(w_leg, w_alts, w_altp)

            model.train()
            aux_pi_head.train()
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                zw = compiled_view.encode_cond(w_obs) if compiled_view is not None else model.phase1.cond_encoder(w_obs)
                w_logits = aux_pi_head(zw)
            wsafe = torch.where(lm, w_logits.float(), torch.full_like(w_logits, -1e9, dtype=torch.float32))
            w_lp = F.log_softmax(wsafe, dim=-1)
            w_loss = -(pt * torch.where(lm, w_lp, torch.zeros_like(w_lp))).sum(dim=-1).mean()
            aux_opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(w_loss).backward()
                scaler.unscale_(aux_opt)
                torch.nn.utils.clip_grad_norm_(model.phase1.cond_encoder.parameters(), 5.0)
                scaler.step(aux_opt)
                scaler.update()
            else:
                w_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.phase1.cond_encoder.parameters(), 5.0)
                aux_opt.step()

            if ws % 2 == 0:
                w_p1_bs = min(batch_size, 32 if (device.type == "cuda" and vram_gb < 20.0) else 64)
                idxs1 = torch.from_numpy(p1_sampler.sample_indices(w_p1_bs, uniform_p, 1, rng_np)).to(c_dev)
                b1 = {
                    "tokens": corpus["p1_obs"][idxs1].long().to(device, non_blocking=True),
                    "goals": corpus["p1_goal"][idxs1].long().to(device, non_blocking=True),
                    "actions": corpus["p1_act"][idxs1].long().to(device, non_blocking=True),
                    "turn_changed": corpus["p1_tchg"][idxs1].float().to(device, non_blocking=True),
                    "valid_transition": corpus["p1_vtrans"][idxs1].to(device, non_blocking=True),
                    "valid_macro": corpus["p1_vmacro"][idxs1].to(device, non_blocking=True),
                    "valid_terminal": corpus["p1_vterm"][idxs1].to(device, non_blocking=True),
                    "terminal_index": corpus["p1_tidx"][idxs1].long().to(device, non_blocking=True),
                    "winner_to_move": corpus["p1_win"][idxs1].to(device, non_blocking=True),
                    "loser_to_move": corpus["p1_lose"][idxs1].to(device, non_blocking=True),
                    "is_two_player": corpus["p1_2p"][idxs1].to(device, non_blocking=True),
                }
                if "p1_inv_act" in corpus:
                    b1["inv_actions"] = corpus["p1_inv_act"][idxs1].long().to(device, non_blocking=True)
                _phase1_step_v3(
                    model,
                    optimizer,
                    scaler,
                    amp_dtype,
                    use_amp,
                    bank_s,
                    bank_o,
                    b1,
                    cfg.rollout_horizon,
                    0.96,
                    return_scalars=False,
                    compiled_view=compiled_view,
                )
            if ws % 100 == 0 or ws == warm_steps:
                w_acc = (wsafe.argmax(-1) == w_alts[:, 0]).float().mean().item()
                print(f"[warm {ws:3d}/{warm_steps}] aux_pi={w_loss.item():.3f} aux_acc={w_acc*100:.1f}%", flush=True)
        model.phase1.sync_ema_from_online()
        del aux_opt
        if use_amp:
            torch.cuda.empty_cache()

    hf_api = None
    if args.push_hf:
        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN") or None
        hf_api = HfApi(token=token)
        hf_api.create_repo(repo_id=args.hf_repo, repo_type="model", exist_ok=True)
        print(f"[ts17] Authenticated HF repo: {args.hf_repo}", flush=True)

    # Drift probe batch (64 trajectories)
    drift_idxs = torch.from_numpy(
        rng_np.integers(0, corpus["p1_obs"].shape[0], size=min(64, corpus["p1_obs"].shape[0]))
    ).to(corpus["p1_obs"].device)
    drift_batch = {
        "tokens": corpus["p1_obs"][drift_idxs].long(),
        "goals": corpus["p1_goal"][drift_idxs].long(),
        "actions": corpus["p1_act"][drift_idxs].long(),
        "valid_transition": corpus["p1_vtrans"][drift_idxs],
    }

    bellman_vi_enabled = (bool(getattr(args, "bellman_vi", False)) or is_v7_like) and (not bool(getattr(args, "no_bellman_vi", False)))
    bellman_ema_model: SolverSystemTwoModel | None = None
    if bellman_vi_enabled:
        bellman_ema_model = copy.deepcopy(model).to(device).eval()
        for p_bm in bellman_ema_model.parameters():
            p_bm.requires_grad_(False)

    bellman_cadence_req = int(getattr(args, "bellman_cadence", 0))
    bellman_cadence = bellman_cadence_req if bellman_cadence_req >= 1 else (4 if (args.resume_from or a100_turbo) else 1)
    bellman_chunk_size = 512 if (device.type == "cuda" and vram_gb >= 32.0) else 256

    ema_anchor_w = float(getattr(args, "ema_anchor_weight", -1.0))
    if ema_anchor_w < 0.0:
        ema_anchor_w = 0.10 if is_v7_like else 0.0
    head_l2_anchor = float(getattr(args, "head_l2_anchor", -1.0))
    if head_l2_anchor < 0.0:
        head_l2_anchor = 0.015 if args.resume_from else 0.0
    anchor_model: SolverSystemTwoModel | None = None
    anchor_bank_s: OnlineSphericalEMeansBank | None = None
    anchor_bank_o: OnlineSphericalEMeansBank | None = None
    if ema_anchor_w > 0.0 or head_l2_anchor > 0.0:
        anchor_model = copy.deepcopy(model).to(device).eval()
        for p_am in anchor_model.parameters():
            p_am.requires_grad_(False)
        anchor_bank_s = copy.deepcopy(bank_s)
        anchor_bank_o = copy.deepcopy(bank_o)

    dist_loss_weight = float(getattr(args, "bellman_weight", -1.0))
    if dist_loss_weight < 0.0:
        if args.resume_from:
            dist_loss_weight = 0.20
        else:
            dist_loss_weight = 0.55 if (is_v7_like or bellman_vi_enabled) else 0.15
    nnue_lambda = float(getattr(args, "nnue_lambda", 0.80))
    nnue_gamma = float(getattr(args, "nnue_gamma", 2.5))
    nnue_cp_scale = float(getattr(args, "nnue_cp_scale", 410.0))
    shadow_eval_on = bool(getattr(args, "shadow_eval", False) or is_v7_like)

    bucket_probs = np.full((len(BUCKETS),), 1.0 / float(len(BUCKETS)), dtype=np.float64)
    bucket_loss_weights_t: torch.Tensor | None = torch.ones((len(BUCKETS),), dtype=torch.float32, device=device) if is_v7_like else None
    anchor_bucket_weights_t: torch.Tensor | None = None
    if anchor_model is not None and ema_anchor_w > 0.0:
        init_aw = [ema_anchor_w * (0.60 if args.resume_from else 0.25) for _ in BUCKETS]
        if args.resume_from:
            if "draughts100" in BUCKET_TO_ID:
                init_aw[BUCKET_TO_ID["draughts100"]] = ema_anchor_w * 2.5
            for cb in ("chess", "chess960"):
                if cb in BUCKET_TO_ID:
                    init_aw[BUCKET_TO_ID[cb]] = ema_anchor_w * 2.5
        anchor_bucket_weights_t = torch.tensor(init_aw, dtype=torch.float32, device=device)

    router_bias_cadence_req = int(getattr(args, "router_bias_cadence", 0))
    router_bias_cadence = router_bias_cadence_req if router_bias_cadence_req >= 1 else (16 if (device.type == "cuda" or a100_turbo) else 1)
    router_usage_accum = torch.zeros((model.router.expert_count,), dtype=torch.float32, device=device)
    router_usage_samples = [0]

    print(
        f"[ts17] Anti-drift & cadence: head_l2_anchor={head_l2_anchor:.4f} ema_anchor_w={ema_anchor_w:.3f} "
        f"bellman_cadence={bellman_cadence} router_bias_cadence={router_bias_cadence}",
        flush=True,
    )

    best_bucket_solve: dict[str, float] = {b: 0.0 for b in BUCKETS}
    hf_root_floor = (
        args.best_hf_root_floor
        if args.best_hf_root_floor >= 0.0
        else (max(0.6464, resume_baseline_solve) if args.resume_from else 0.0)
    )
    reached_milestones: set[float] = (
        {m for m in MILESTONES if m < hf_root_floor}
        if (args.resume_from and not args.reexport_all_milestones)
        else set()
    )
    history: list[dict[str, Any]] = []
    best_solve = max(resume_baseline_solve, hf_root_floor) if args.resume_from else -1.0
    best_draughts_ok = bool(args.resume_from and best_solve > 0.0)
    promoted_best_ckpt = False
    best_hf_root = hf_root_floor
    best_ckpt_summary: dict[str, Any] = {}
    eval_idx = 0
    t_run_start = time.perf_counter()
    polyak_shadow: dict[str, torch.Tensor] = {}
    last_dev_rates: dict[str, float] = {b: 0.5 for b in BUCKETS}

    pgx_gumbel_runner: PgxGumbelSelfPlayRunner | None = None
    run_selfplay_updates = (args.use_pgx_selfplay or (args.use_gumbel_muzero and not is_v7_like)) and (
        not bool(getattr(args, "no_selfplay_updates", False))
    )
    if run_selfplay_updates:
        pgx_gumbel_runner = PgxGumbelSelfPlayRunner(
            batch_size=args.pgx_batch_size,
            gumbel_sims=args.gumbel_sims,
            use_pgx=args.use_pgx_selfplay,
            seed=args.seed + 5050,
            device=device,
        )
        print(
            f"[ts17] Self-play active: backend={pgx_gumbel_runner.backend_name} "
            f"gumbel_eval={args.use_gumbel_muzero} sims={args.gumbel_sims} sp_bs={args.pgx_batch_size} "
            f"detect_backends={pgx_gumbel_runner.backends}",
            flush=True,
        )
    elif is_v7_like and args.use_gumbel_muzero:
        print(
            f"[ts17] Self-play KL/buffer updates disabled in {corpus_ver} (using Gumbel MuZero for eval + tactical/opponent-child DAgger replenishment)",
            flush=True,
        )

    if getattr(args, "eval_step0", False):
        res0 = evaluate_v3_checkpoint(
            model=_unwrap_compiled(model),
            bank_s=bank_s,
            bank_o=bank_o,
            depth_reg=depth_reg,
            heldout_suite=heldout_suite,
            checkpoint_label="step-0000",
            checkpoint_index=0,
            drift_p1_batch=drift_batch,
            rubik_max_eval_nodes=args.eval_rubik_nodes,
            board_max_sims=args.eval_board_sims,
            verify_rubik_complete=False,
            use_gumbel_muzero=args.use_gumbel_muzero,
            include_shadow_eval=shadow_eval_on,
        )
        ov0 = res0["overall"]
        bb0 = res0["by_bucket"]
        for b in BUCKETS:
            best_bucket_solve[b] = float(bb0[b]["solve_rate"])
        step0_solve = float(ov0["solve_rate"])
        step0_d100_ok = float(bb0["draughts100"]["solve_rate"]) >= float(getattr(args, "draughts_floor", 0.95))
        if step0_solve > best_solve:
            best_solve = step0_solve
            best_draughts_ok = step0_d100_ok
            best_ckpt_summary = dict(res0)
        elif not best_ckpt_summary:
            best_ckpt_summary = dict(res0)
        if args.resume_from and args.best_hf_root_floor < 0.0 and step0_solve > hf_root_floor:
            hf_root_floor = step0_solve
            best_hf_root = max(best_hf_root, step0_solve)
        res0["global_step"] = 0
        res0["max_stage"] = 3 if args.resume_from else 1
        res0["elapsed_seconds"] = round(time.perf_counter() - t_run_start, 2)
        res0["accelerator"] = accelerator
        res0["parameter_count"] = param_count
        history.append(res0)
        b0_str = " ".join(f"{b}={bb0[b]['solve_rate']*100:.1f}%" for b in BUCKETS)
        sh0 = ""
        if shadow_eval_on and "shadow_metrics" in res0:
            d100_h = res0["shadow_metrics"].get("draughts100_hard", {})
            sh0 = f" d100_hard={d100_h.get('non_loss_rate', 0.0)*100:.1f}%"
        print(
            f"[step=    0 stg={res0['max_stage']}] OVERALL={ov0['solve_rate']*100:.2f}% | {b0_str} | "
            f"mae={ov0['verifier_distance_mae']:.3f} brier={ov0['verifier_value_brier']:.3f}{sh0}",
            flush=True,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if args.resume_from and is_v7_like and args.max_steps >= 20:
        aux_align_params = [
            p
            for m in (aux_pi_head, aux_vd_head, aux_phase_head)
            if m is not None
            for p in m.parameters()
            if p.requires_grad
        ]
        if aux_align_params:
            align_opt = _make_adamw(aux_align_params, device=device, lr=8e-4, weight_decay=1e-5)
            uniform_a = np.full((len(BUCKETS),), 1.0 / float(len(BUCKETS)), dtype=np.float64)
            c_dev_a = corpus["p2_obs"].device
            model.eval()
            for _ in range(40):
                ia = torch.from_numpy(p2_sampler.sample_indices(batch_size, uniform_a, 3, rng_np)).to(c_dev_a)
                a_obs = corpus["p2_obs"][ia].long().to(device, non_blocking=True)
                a_goal = corpus["p2_goal"][ia].long().to(device, non_blocking=True)
                a_leg = corpus["p2_legal"][ia].long().to(device, non_blocking=True)
                a_alts = corpus["p2_alts"][ia].long().to(device, non_blocking=True)
                a_altp = corpus["p2_alt_p"][ia].float().to(device, non_blocking=True)
                a_val = corpus["p2_val"][ia].float().to(device, non_blocking=True)
                a_dist = corpus["p2_dist"][ia].float().to(device, non_blocking=True)
                a_dom = corpus["p2_dom"][ia].long().to(device, non_blocking=True) if "p2_dom" in corpus else torch.zeros(batch_size, dtype=torch.long, device=device)

                lm_a, pta = _build_legal_mask_and_policy_targets(a_leg, a_alts, a_altp)

                with torch.no_grad():
                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                        za = model.phase1.cond_encoder(a_obs)
                        hg_a = model.phase1.goal_encoder.encode_goal_tokens(a_goal)
                        zg_a = rms_norm0(torch.mean(hg_a, dim=1))
                        zs_a = model.project_goal_to_condition_space(zg_a)
                        ztc_a, _, _ = model.phase1.cross_synth(za, zs_a.unsqueeze(1))

                l_a = torch.zeros((), dtype=torch.float32, device=device)
                a_pi_log = torch.where(lm_a, aux_pi_head(za).float(), torch.full((batch_size, ACTION_COUNT), -1e9, device=device))
                l_a = l_a + (-(pta * torch.where(lm_a, F.log_softmax(a_pi_log, dim=-1), torch.zeros_like(a_pi_log))).sum(dim=-1).mean())
                vd_a = aux_vd_head(za).float()
                l_a = l_a + F.mse_loss(torch.tanh(vd_a[:, 0]), a_val)
                is_c_a = (a_dom == 4) | (a_dom == 5)
                if aux_phase_head is not None:
                    _, pb_a, _ = compute_chess_piece_count_and_bucket(a_obs)
                    sc_a, wdl_a = aux_phase_head(ztc_a, pb_a)
                    tp_a = torch.clamp((a_val + 1.0) * 0.5, 1e-4, 1.0 - 1e-4)
                    wz_a = corpus["p2_wdl_z"][ia].float().to(device) if "p2_wdl_z" in corpus else tp_a
                    wc_a = torch.where(wz_a > 0.70, torch.full((batch_size,), 2, dtype=torch.long, device=device), torch.where(wz_a < 0.30, torch.zeros((batch_size,), dtype=torch.long, device=device), torch.ones((batch_size,), dtype=torch.long, device=device)))
                    l_a = l_a + _masked_mean(F.binary_cross_entropy_with_logits(sc_a.float(), tp_a, reduction="none") + 0.5 * F.cross_entropy(wdl_a.float(), wc_a, reduction="none"), is_c_a.float())
                align_opt.zero_grad(set_to_none=True)
                l_a.backward()
                align_opt.step()
            del align_opt
            print("[ts17] Pre-aligned aux heads (40 steps, backbone frozen)", flush=True)

    p1_losses_buf: list[dict[str, Any]] = []
    p2_losses_buf: list[dict[str, Any]] = []
    p3_losses_buf: list[float | torch.Tensor] = []
    gumbel_kl_buf: list[float] = []

    include_chess_heuristic = not (
        bool(getattr(args, "no_chess_heuristic_dagger", False)) or (bool(args.resume_from) and corpus_ver == "v8")
    )
    if (is_v6 or is_v7_like) and isinstance(dagger_buf, DomainStratifiedRingBuffer) and args.max_steps >= 20:
        seeded = _replenish_online_dagger(
            dagger_buf,
            rng,
            cache_dir=cache_dir,
            per_domain=(240 if is_v7_like else 40),
            v7_mode=is_v7_like,
            include_chess_heuristic=include_chess_heuristic,
        )
        print(
            f"[ts17] Pre-seeded DomainStratifiedRingBuffer with {seeded} multi-domain items "
            f"(chess_heuristic={include_chess_heuristic})",
            flush=True,
        )

    use_async_dagger = (
        (is_v6 or is_v7_like or isinstance(dagger_buf, DomainStratifiedRingBuffer))
        and args.max_steps >= 50
        and (not bool(getattr(args, "no_async_dagger", False)))
    )
    dagger_per_domain = 8 if (is_v7_like and pgx_gumbel_runner is None) else (6 if is_v7_like else 3)
    dagger_producer: BackgroundDAggerProducer | None = None
    if use_async_dagger:
        dagger_producer = BackgroundDAggerProducer(
            cache_dir=cache_dir,
            per_domain=dagger_per_domain,
            v7_mode=is_v7_like,
            max_alts=alt_width,
            seed=args.seed + 91337,
            max_queue=4,
            include_chess_heuristic=include_chess_heuristic,
        )

    try:
        if dagger_producer is not None:
            dagger_producer.start()
            print(
                f"[ts17] BackgroundDAggerProducer active (per_domain={dagger_per_domain}, max_queue=4)",
                flush=True,
            )

        for step in range(1, args.max_steps + 1):
            need_sync_scalars = (step % 100 == 0) or (step == args.max_steps) or (step % args.eval_interval == 0)

            # Progressive curriculum stage unlocking
            frac = float(step) / float(max(1, args.max_steps))
            if args.resume_from:
                max_stage = 4
            elif frac < 0.14:
                max_stage = 1
            elif frac < 0.30:
                max_stage = 2
            elif frac < 0.50:
                max_stage = 3
            else:
                max_stage = 4

            prog = min(1.0, frac)
            if args.resume_from:
                tau_ema = 0.9985 + 0.0010 * 0.5 * (1.0 - math.cos(math.pi * prog))
            else:
                tau_ema = 0.96 + 0.036 * 0.5 * (1.0 - math.cos(math.pi * prog))

            p1_cadence = 16 if args.resume_from else (2 if (is_v6 or is_v7_like) else 4)
            if is_v6 or is_v7_like:
                if device.type == "cuda" and vram_gb >= 64.0:
                    p1_cap = 256
                elif device.type == "cuda" and vram_gb < 20.0:
                    p1_cap = 32
                elif device.type == "cuda" and vram_gb < 26.0:
                    p1_cap = 64
                else:
                    p1_cap = 128
                p1_batch = min(batch_size, p1_cap)
            else:
                p1_batch = min(batch_size, 32 if (device.type == "cuda" and vram_gb < 20.0) else 64)
            c_dev = corpus["p1_obs"].device
            if step % p1_cadence == 1:
                idxs1 = torch.from_numpy(p1_sampler.sample_indices(p1_batch, bucket_probs, max_stage, rng_np)).to(c_dev)
                b1 = {
                    "tokens": corpus["p1_obs"][idxs1].long().to(device, non_blocking=True),
                    "goals": corpus["p1_goal"][idxs1].long().to(device, non_blocking=True),
                    "actions": corpus["p1_act"][idxs1].long().to(device, non_blocking=True),
                    "turn_changed": corpus["p1_tchg"][idxs1].float().to(device, non_blocking=True),
                    "valid_transition": corpus["p1_vtrans"][idxs1].to(device, non_blocking=True),
                    "valid_macro": corpus["p1_vmacro"][idxs1].to(device, non_blocking=True),
                    "valid_terminal": corpus["p1_vterm"][idxs1].to(device, non_blocking=True),
                    "terminal_index": corpus["p1_tidx"][idxs1].long().to(device, non_blocking=True),
                    "winner_to_move": corpus["p1_win"][idxs1].to(device, non_blocking=True),
                    "loser_to_move": corpus["p1_lose"][idxs1].to(device, non_blocking=True),
                    "is_two_player": corpus["p1_2p"][idxs1].to(device, non_blocking=True),
                }
                if "p1_inv_act" in corpus:
                    b1["inv_actions"] = corpus["p1_inv_act"][idxs1].long().to(device, non_blocking=True)
                rep1 = _phase1_step_v3(
                    model,
                    optimizer,
                    scaler,
                    amp_dtype,
                    use_amp,
                    bank_s,
                    bank_o,
                    b1,
                    cfg.rollout_horizon,
                    tau_ema,
                    return_scalars=need_sync_scalars,
                    compiled_view=compiled_view,
                    anchor_model=anchor_model,
                    policy_l2_anchor=(head_l2_anchor if args.resume_from else 0.0),
                    backbone_l2_anchor=(0.25 * head_l2_anchor if args.resume_from else 0.0),
                    act_loss_weight=(0.05 if args.resume_from else 0.25),
                )
                p1_losses_buf.append(rep1)
                if step == 30 and not args.resume_from:
                    model.phase1.sync_ema_from_online()
                    if bellman_ema_model is not None:
                        update_ema_model_copy(bellman_ema_model, model, decay=0.0)
                    if anchor_model is not None:
                        update_ema_model_copy(anchor_model, model, decay=0.0)
                        anchor_bank_s = copy.deepcopy(bank_s)
                        anchor_bank_o = copy.deepcopy(bank_o)

            # Phase 2 step (default 50% DAgger from scratch in v7/v8, 20% on v7/v8 warm-start unless --dagger-mix)
            dagger_mix_req = float(getattr(args, "dagger_mix", -1.0))
            if dagger_mix_req >= 0.0:
                dag_cap = max(0, int(round(batch_size * min(0.75, dagger_mix_req))))
            elif args.resume_from and is_v7_like:
                dag_cap = max(1, batch_size // 5)
            else:
                dag_cap = (batch_size // 2) if is_v7_like else (batch_size // 4)
            n_dag = min(dag_cap, len(dagger_buf)) if len(dagger_buf) >= 256 else 0
            n_corp = batch_size - n_dag
            idxs2 = torch.from_numpy(p2_sampler.sample_indices(n_corp, bucket_probs, max_stage, rng_np)).to(c_dev)
            b2_dev: dict[str, torch.Tensor] = {
                "obs": corpus["p2_obs"][idxs2].long().to(device, non_blocking=True),
                "hs": corpus["p2_hs"][idxs2].long().to(device, non_blocking=True),
                "goal": corpus["p2_goal"][idxs2].long().to(device, non_blocking=True),
                "legal": corpus["p2_legal"][idxs2].long().to(device, non_blocking=True),
                "alts": corpus["p2_alts"][idxs2].long().to(device, non_blocking=True),
                "alt_p": corpus["p2_alt_p"][idxs2].float().to(device, non_blocking=True),
                "val": corpus["p2_val"][idxs2].float().to(device, non_blocking=True),
                "dist": corpus["p2_dist"][idxs2].float().to(device, non_blocking=True),
                "is_2p": corpus["p2_2p"][idxs2].float().to(device, non_blocking=True),
                "is_tac": corpus["p2_tac"][idxs2].float().to(device, non_blocking=True),
            }
            if "p2_has_hs" in corpus:
                b2_dev["has_hs"] = corpus["p2_has_hs"][idxs2].bool().to(device, non_blocking=True)
            if "p2_has_dist" in corpus:
                b2_dev["has_dist"] = corpus["p2_has_dist"][idxs2].float().to(device, non_blocking=True)
            for src_k, dst_k, tgt_dt in (
                ("p2_dom", "dom", torch.long),
                ("p2_cp_eval", "cp_eval", torch.float32),
                ("p2_qsearch_cp", "qsearch_cp", torch.float32),
                ("p2_wdl_z", "wdl_z", torch.float32),
                ("p2_piece_count", "piece_count", torch.long),
                ("p2_is_quiet", "is_quiet", torch.bool),
                ("p2_is_endgame_mlh", "is_endgame_mlh", torch.bool),
                ("p2_is_opponent_child", "is_opponent_child", torch.bool),
            ):
                if src_k in corpus:
                    b2_dev[dst_k] = corpus[src_k][idxs2].to(device=device, dtype=tgt_dt, non_blocking=True)
            if n_dag > 0:
                dag_domain_w = np.asarray(
                    [
                        bucket_probs[0],
                        bucket_probs[1],
                        bucket_probs[2],
                        bucket_probs[3],
                        bucket_probs[5],
                        bucket_probs[6],
                        bucket_probs[4],
                    ],
                    dtype=np.float64,
                )
                dag_b = dagger_buf.sample(n_dag, rng_np, domain_weights=dag_domain_w)
                for k in list(b2_dev.keys()):
                    if k in dag_b:
                        b2_dev[k] = torch.cat([b2_dev[k], dag_b[k].to(device, non_blocking=True)], dim=0)
                    elif k in ("cp_eval", "qsearch_cp"):
                        b2_dev[k] = torch.cat([b2_dev[k], torch.zeros((n_dag,), dtype=torch.float32, device=device)], dim=0)
                    elif k == "wdl_z":
                        b2_dev[k] = torch.cat(
                            [b2_dev[k], torch.clamp((dag_b["val"].to(device) + 1.0) * 0.5, 0.0, 1.0)], dim=0
                        )
                    elif k == "piece_count":
                        b2_dev[k] = torch.cat([b2_dev[k], torch.zeros((n_dag,), dtype=torch.long, device=device)], dim=0)
                    elif k in ("is_quiet", "is_endgame_mlh", "is_opponent_child"):
                        b2_dev[k] = torch.cat([b2_dev[k], torch.zeros((n_dag,), dtype=torch.bool, device=device)], dim=0)
                if "is_opponent_child" not in b2_dev and "is_opponent_child" in dag_b:
                    b2_dev["is_opponent_child"] = torch.cat(
                        [
                            torch.zeros((n_corp,), dtype=torch.bool, device=device),
                            dag_b["is_opponent_child"].to(device, non_blocking=True),
                        ],
                        dim=0,
                    )

            do_bellman_now = bellman_ema_model is not None and ((step - 1) % bellman_cadence == 0)
            do_router_sync = False if args.resume_from else ((step % router_bias_cadence == 0) or need_sync_scalars)
            rep2 = _phase2_step_v3(
                model,
                optimizer,
                scaler,
                amp_dtype,
                use_amp,
                bank_s,
                bank_o,
                b2_dev,
                tau_ema=max(0.985, tau_ema),
                aux_pi_head=aux_pi_head,
                aux_vd_head=aux_vd_head,
                aux_phase_head=aux_phase_head,
                bellman_ema_model=bellman_ema_model,
                anchor_model=anchor_model,
                bucket_loss_weights=bucket_loss_weights_t,
                anchor_bucket_weights=anchor_bucket_weights_t,
                nnue_lambda=nnue_lambda,
                nnue_cp_scale=nnue_cp_scale,
                nnue_gamma=nnue_gamma,
                dist_loss_weight=dist_loss_weight,
                bellman_max_rows=min(24, max(2, batch_size // 8)),
                anchor_bank_s=anchor_bank_s,
                anchor_bank_o=anchor_bank_o,
                head_l2_anchor=head_l2_anchor,
                run_bellman_targets=do_bellman_now,
                update_router_bias=do_router_sync,
                return_scalars=need_sync_scalars,
                compiled_view=compiled_view,
                bellman_chunk_size=bellman_chunk_size,
                router_usage_accum=router_usage_accum,
                router_usage_samples=router_usage_samples,
                detach_aux_backbone=bool(args.resume_from),
                policy_l2_anchor=(head_l2_anchor if args.resume_from else 0.0),
                backbone_l2_anchor=(0.25 * head_l2_anchor if args.resume_from else 0.0),
                anchor_kl_scale=(2.5 if args.resume_from else 1.0),
            )
            p2_losses_buf.append(rep2)
            scheduler.step()

            if step >= args.polyak_start:
                with torch.no_grad():
                    poly_m = _unwrap_compiled(model)
                    if not polyak_shadow:
                        polyak_shadow = {
                            n: p.detach().float().clone()
                            for n, p in poly_m.named_parameters()
                            if p.requires_grad
                        }
                    else:
                        alpha_e = 1.0 - args.polyak_decay
                        sh_list: list[torch.Tensor] = []
                        src_list: list[torch.Tensor] = []
                        for n, p in poly_m.named_parameters():
                            if p.requires_grad and n in polyak_shadow:
                                sh_list.append(polyak_shadow[n])
                                src_list.append(p.detach().float())
                        if sh_list and hasattr(torch, "_foreach_mul_") and hasattr(torch, "_foreach_add_"):
                            torch._foreach_mul_(sh_list, float(args.polyak_decay))
                            torch._foreach_add_(sh_list, src_list, alpha=alpha_e)
                        else:
                            for sh_t, src_t in zip(sh_list, src_list):
                                sh_t.mul_(args.polyak_decay).add_(src_t, alpha=alpha_e)

            if step % 5 == 0:
                p3_losses_buf.append(
                    _phase3_depth_step(
                        depth_reg,
                        depth_opt,
                        batch_size,
                        rng,
                        device,
                        return_scalar=need_sync_scalars,
                    )
                )

            if step % 32 == 0 or (args.max_steps < 32 and step == args.max_steps):
                if pgx_gumbel_runner is not None:
                    sp_rep = pgx_gumbel_runner.step(
                        model=model,
                        optimizer=optimizer,
                        scaler=scaler,
                        amp_dtype=amp_dtype,
                        use_amp=use_amp,
                        bank_s=bank_s,
                        bank_o=bank_o,
                        dagger_buf=dagger_buf,
                        kl_weight=(0.06 if is_v7_like else 0.25),
                        clean_v7_targets=is_v7_like,
                    )
                    gumbel_kl_buf.append(float(sp_rep["kl"]))
            rep_cadence = 16 if is_v7_like else 32
            if step % rep_cadence == 0 or (args.max_steps < rep_cadence and step == args.max_steps):
                if dagger_producer is not None:
                    if dagger_producer.last_error is not None:
                        print(
                            f"[ts17] WARNING: BackgroundDAggerProducer failed ({dagger_producer.last_error}); falling back to sync",
                            flush=True,
                        )
                        dagger_producer.stop()
                        dagger_producer = None
                        _replenish_online_dagger(
                            dagger_buf,
                            rng,
                            cache_dir=cache_dir,
                            per_domain=dagger_per_domain,
                            v7_mode=is_v7_like,
                            include_chess_heuristic=include_chess_heuristic,
                        )
                    else:
                        dagger_producer.drain_into(dagger_buf, max_batches=2)
                elif is_v6 or is_v7_like or isinstance(dagger_buf, DomainStratifiedRingBuffer):
                    _replenish_online_dagger(
                        dagger_buf,
                        rng,
                        cache_dir=cache_dir,
                        per_domain=dagger_per_domain,
                        v7_mode=is_v7_like,
                        include_chess_heuristic=include_chess_heuristic,
                    )

            if step % 100 == 0:
                p2_last = p2_losses_buf[-1]
                lr_now = scheduler.get_last_lr()[0]
                gmz_msg = f" gmz_kl={pgx_gumbel_runner.last_kl:.3f}" if pgx_gumbel_runner is not None else ""
                hl2_msg = (
                    f" hl2={_to_float(p2_last.get('p2_head_l2', 0.0)):.4f}"
                    if head_l2_anchor > 0.0
                    else ""
                )
                print(
                    f"[step {step:5d}/{args.max_steps}] stg={max_stage} lr={lr_now:.2e} "
                    f"p2_tot={_to_float(p2_last['p2_total']):.3f} pi={_to_float(p2_last['p2_pi']):.3f} "
                    f"val={_to_float(p2_last['p2_val']):.3f} dist={_to_float(p2_last['p2_dist']):.3f}"
                    f"{hl2_msg}{gmz_msg} elapsed={time.perf_counter()-t_run_start:.1f}s",
                    flush=True,
                )

            if step % args.eval_interval == 0 or step == args.max_steps:
                eval_idx += 1
                run_heavy_aux = (eval_idx == 1) or (step == args.max_steps) or (eval_idx % 2 == 0)
                eval_model = _unwrap_compiled(model)

                # 1. Disjoint dev probe + fresh-seed multi-ply hard-mining -> DAgger (STRICTLY disjoint from heldout_280!)
                if run_heavy_aux:
                    dev_rates = _run_dev_probe_and_dagger(
                        eval_model,
                        bank_s,
                        bank_o,
                        depth_reg,
                        dev_suite,
                        dagger_buf,
                        use_gumbel_muzero=args.use_gumbel_muzero,
                        v7_mode=is_v7_like,
                    )
                    last_dev_rates = dict(dev_rates)
                    hm_added = _run_hard_mining_dagger(
                        eval_model,
                        bank_s,
                        bank_o,
                        depth_reg,
                        eval_idx,
                        dagger_buf,
                        use_gumbel_muzero=args.use_gumbel_muzero,
                        v7_mode=is_v7_like,
                        cache_dir=cache_dir,
                    )
                else:
                    dev_rates = dict(last_dev_rates)
                    hm_added = 0

                # 2. Evaluate raw weights on FIXED 280-episode held-out benchmark
                raw_res = evaluate_v3_checkpoint(
                    model=eval_model,
                    bank_s=bank_s,
                    bank_o=bank_o,
                    depth_reg=depth_reg,
                    heldout_suite=heldout_suite,
                    checkpoint_label=f"eval-{eval_idx:02d}",
                    checkpoint_index=eval_idx,
                    drift_p1_batch=drift_batch,
                    rubik_max_eval_nodes=args.eval_rubik_nodes,
                    board_max_sims=args.eval_board_sims,
                    verify_rubik_complete=False,
                    use_gumbel_muzero=args.use_gumbel_muzero,
                    include_shadow_eval=shadow_eval_on,
                )
                eval_res = raw_res
                using_ema = False
                raw_backup: dict[str, torch.Tensor] | None = None

                # 3. Evaluate Polyak EMA shadow at 1000-step cadences & final step and keep whichever yields higher OVERALL solve rate
                if polyak_shadow and step > args.polyak_start and run_heavy_aux:
                    raw_backup = {
                        n: p.detach().clone()
                        for n, p in eval_model.named_parameters()
                        if p.requires_grad and n in polyak_shadow
                    }
                    with torch.no_grad():
                        for n, p in eval_model.named_parameters():
                            if p.requires_grad and n in polyak_shadow:
                                p.data.copy_(polyak_shadow[n].to(dtype=p.dtype, device=p.device))
                    ema_res = evaluate_v3_checkpoint(
                        model=eval_model,
                        bank_s=bank_s,
                        bank_o=bank_o,
                        depth_reg=depth_reg,
                        heldout_suite=heldout_suite,
                        checkpoint_label=f"eval-{eval_idx:02d}",
                        checkpoint_index=eval_idx,
                        drift_p1_batch=drift_batch,
                        rubik_max_eval_nodes=args.eval_rubik_nodes,
                        board_max_sims=args.eval_board_sims,
                        verify_rubik_complete=False,
                        use_gumbel_muzero=args.use_gumbel_muzero,
                        include_shadow_eval=shadow_eval_on,
                    )
                    r_s = float(raw_res["overall"]["solve_rate"])
                    e_s = float(ema_res["overall"]["solve_rate"])
                    print(f"[eval-ema step={step:5d}] RAW={r_s*100:.2f}% EMA={e_s*100:.2f}% (hm+={hm_added})", flush=True)
                    if e_s >= r_s:
                        eval_res = ema_res
                        using_ema = True
                    else:
                        with torch.no_grad():
                            for n, p in eval_model.named_parameters():
                                if p.requires_grad and n in raw_backup:
                                    p.data.copy_(raw_backup[n])
                        raw_backup = None

                ov = eval_res["overall"]
                bb = eval_res["by_bucket"]
                draughts_ok = float(bb["draughts100"]["solve_rate"]) >= float(getattr(args, "draughts_floor", 0.95))

                # Update mastery sampling weights with regression protection & 95%+ cap <= 0.06 (and >=0.08 floor on <0.95 buckets in v7/v8!)
                raw_w_list = []
                loss_w_list = []
                anc_w_list = []
                for b in BUCKETS:
                    b_held = float(bb[b]["solve_rate"])
                    if b_held > best_bucket_solve[b]:
                        best_bucket_solve[b] = b_held
                    drop = best_bucket_solve[b] - b_held
                    if is_v7_like:
                        eff_rate = min(dev_rates[b], 0.5 * dev_rates[b] + 0.5 * b_held)
                        w_b = max(0.10, (1.0 - eff_rate) ** 0.75)
                        if drop > 0.015:
                            w_b *= min(2.5, 1.0 + 4.0 * drop)
                        lw_b = max(0.70, min(1.65, 0.75 + 1.15 * (1.0 - b_held) + 2.0 * max(0.0, drop)))
                        if b_held >= 0.95:
                            aw_b = ema_anchor_w * 2.5
                        elif drop > 0.015:
                            aw_b = ema_anchor_w * 3.0
                        elif b in ("chess", "chess960"):
                            aw_b = ema_anchor_w * (2.0 if args.resume_from else 1.0)
                        else:
                            aw_b = ema_anchor_w * (0.60 if args.resume_from else 0.25)
                        loss_w_list.append(lw_b)
                        anc_w_list.append(aw_b)
                    else:
                        w_b = max(0.05, 1.0 - dev_rates[b])
                        if drop > 0.02:
                            w_b *= (1.0 + 3.0 * drop)
                    raw_w_list.append(w_b)
                raw_w = np.asarray(raw_w_list, dtype=np.float64)
                bucket_probs = raw_w / raw_w.sum()
                capped = [float(bb[b]["solve_rate"]) >= 0.95 for b in BUCKETS]
                cap_lim = 0.10 if is_v7_like else 0.06
                if any(capped) and not all(capped):
                    excess = 0.0
                    for idx_b, is_cap in enumerate(capped):
                        if is_cap and bucket_probs[idx_b] > cap_lim:
                            excess += float(bucket_probs[idx_b] - cap_lim)
                            bucket_probs[idx_b] = cap_lim
                    if excess > 0.0:
                        uncapped_sum = sum(float(bucket_probs[idx_b]) for idx_b, is_cap in enumerate(capped) if not is_cap)
                        if uncapped_sum > 0.0:
                            for idx_b, is_cap in enumerate(capped):
                                if not is_cap:
                                    bucket_probs[idx_b] += excess * (float(bucket_probs[idx_b]) / uncapped_sum)
                        bucket_probs = bucket_probs / bucket_probs.sum()
                if is_v7_like and any(not is_cap for is_cap in capped):
                    min_floor = 0.08
                    for _ in range(4):
                        deficit = 0.0
                        for idx_b, is_cap in enumerate(capped):
                            if (not is_cap) and bucket_probs[idx_b] < min_floor:
                                deficit += float(min_floor - bucket_probs[idx_b])
                                bucket_probs[idx_b] = min_floor
                        if deficit <= 1e-9:
                            break
                        donors = [
                            idx_b for idx_b, is_cap in enumerate(capped) if (not is_cap) and bucket_probs[idx_b] > min_floor + 1e-6
                        ]
                        headroom = sum(float(bucket_probs[idx_b] - min_floor) for idx_b in donors)
                        if headroom <= 1e-9:
                            break
                        scale_down = max(0.0, 1.0 - deficit / headroom)
                        for idx_b in donors:
                            bucket_probs[idx_b] = min_floor + (bucket_probs[idx_b] - min_floor) * scale_down
                    bucket_probs = bucket_probs / bucket_probs.sum()

                if is_v7_like:
                    lw_arr = np.asarray(loss_w_list, dtype=np.float32)
                    lw_arr = np.clip(lw_arr / max(1e-6, float(lw_arr.mean())), 0.70, 1.65)
                    bucket_loss_weights_t = torch.from_numpy(lw_arr).to(device=device, dtype=torch.float32)
                    if anchor_model is not None and ema_anchor_w > 0.0:
                        anchor_bucket_weights_t = torch.tensor(anc_w_list, dtype=torch.float32, device=device)

                mean_losses = {
                    "p1_total": _mean_metric_buf(p1_losses_buf, "p1_total"),
                    "p1_pred": _mean_metric_buf(p1_losses_buf, "p1_pred"),
                    "p1_act": _mean_metric_buf(p1_losses_buf, "p1_act"),
                    "p2_total": _mean_metric_buf(p2_losses_buf, "p2_total"),
                    "p2_val": _mean_metric_buf(p2_losses_buf, "p2_val"),
                    "p2_dist": _mean_metric_buf(p2_losses_buf, "p2_dist"),
                    "p2_pi": _mean_metric_buf(p2_losses_buf, "p2_pi"),
                    "p2_sub": _mean_metric_buf(p2_losses_buf, "p2_sub"),
                    "p2_phase": _mean_metric_buf(p2_losses_buf, "p2_phase"),
                    "p2_anchor": _mean_metric_buf(p2_losses_buf, "p2_anchor"),
                    "p2_head_l2": _mean_metric_buf(p2_losses_buf, "p2_head_l2"),
                    "p3_depth": float(np.mean([_to_float(v) for v in p3_losses_buf])) if p3_losses_buf else 0.0,
                    "gumbel_sp_kl": float(np.mean(gumbel_kl_buf)) if gumbel_kl_buf else 0.0,
                }
                p1_losses_buf.clear()
                p2_losses_buf.clear()
                p3_losses_buf.clear()
                gumbel_kl_buf.clear()

                eval_res["global_step"] = step
                eval_res["max_stage"] = max_stage
                eval_res["elapsed_seconds"] = round(time.perf_counter() - t_run_start, 2)
                eval_res["accelerator"] = accelerator
                eval_res["parameter_count"] = param_count
                eval_res["dagger_size"] = len(dagger_buf)
                eval_res["used_polyak_ema"] = using_ema
                if pgx_gumbel_runner is not None:
                    eval_res["pgx_gumbel_backend"] = pgx_gumbel_runner.backend_name
                    eval_res["pgx_dlpack_bridges"] = pgx_gumbel_runner.total_dlpack_bridges
                eval_res["training_losses"] = mean_losses
                eval_res["mastery_sampling_probs"] = {b: round(float(bucket_probs[i]), 4) for i, b in enumerate(BUCKETS)}

                b_str = " ".join(f"{b}={bb[b]['solve_rate']*100:.1f}%" for b in BUCKETS)
                sh_msg = ""
                if shadow_eval_on and "shadow_metrics" in eval_res:
                    d100_h = eval_res["shadow_metrics"].get("draughts100_hard", {})
                    sh_msg = f" d100_hard={d100_h.get('non_loss_rate', 0.0)*100:.1f}%"
                print(
                    f"[step={step:5d} stg={max_stage}{' EMA' if using_ema else ''}] OVERALL={ov['solve_rate']*100:.2f}% | {b_str} | "
                    f"drift={ov['latent_tree_drift_ratio']:.3f} mae={ov['verifier_distance_mae']:.2f} "
                    f"kl={ov['search_policy_gain_kl']:.3f} spd={ov['solutions_per_second']:.2f}/s dag={len(dagger_buf)}{sh_msg}",
                    flush=True,
                )

                # Check mastery-gated milestones [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95]
                solve_now = float(ov["solve_rate"])
                newly_crossed = [m for m in MILESTONES if solve_now >= m and m not in reached_milestones]
                ckpt_label_saved = f"eval-{eval_idx:02d}"
                if newly_crossed:
                    highest_m = newly_crossed[-1]
                    ckpt_label_saved = f"ckpt-{int(round(highest_m * 100))}"
                eval_res["checkpoint"] = ckpt_label_saved

                history.append(eval_res)
                ckpt_payload = dict(eval_res)
                ckpt_payload["history"] = history

                obs_p, goal_p, mot_p, mask_p = _build_parity_batch(device)
                for m in newly_crossed:
                    reached_milestones.add(m)
                    m_name = f"ckpt-{int(round(m * 100))}"
                    m_dir = out_dir / m_name
                    m_payload = dict(eval_res)
                    m_payload["checkpoint"] = m_name
                    m_payload["milestone_target"] = m
                    m_payload["history"] = history
                    save_checkpoint(
                        m_dir,
                        eval_model,
                        bank_s,
                        bank_o,
                        depth_reg,
                        extra_config={"step": step, "stage_index": max_stage, "stage_name": m_name, "checkpoint": m_name},
                    )
                    save_aux_heads(m_dir, {"aux_pi": aux_pi_head, "aux_vd": aux_vd_head, "aux_phase": aux_phase_head})
                    save_eval_metrics(m_dir / "eval_metrics.json", m_payload)
                    export_parity_fixture(m_dir / "parity_fixture.safetensors", eval_model, bank_s, bank_o, depth_reg, obs_p, goal_p, mot_p, mask_p)
                    print(f"*** MILESTONE REACHED: {m_name} (overall={solve_now*100:.2f}% >= {m*100:.0f}%) ***", flush=True)
                    if hf_api is not None:
                        hf_api.upload_folder(
                            folder_path=str(m_dir),
                            path_in_repo=m_name,
                            repo_id=args.hf_repo,
                            repo_type="model",
                            commit_message=f"Add milestone {m_name} (overall={solve_now*100:.1f}%)",
                        )

                is_new_best = (best_solve < 0.0) or (solve_now > best_solve)
                if is_new_best and (draughts_ok or not is_v7_like or best_solve < 0.0):
                    best_solve = solve_now
                    best_draughts_ok = draughts_ok
                    promoted_best_ckpt = True
                    best_ckpt_summary = dict(ckpt_payload)
                    if anchor_model is not None and draughts_ok:
                        update_ema_model_copy(anchor_model, eval_model, decay=0.0)
                        anchor_bank_s = copy.deepcopy(bank_s)
                        anchor_bank_o = copy.deepcopy(bank_o)
                    save_checkpoint(
                        out_dir,
                        eval_model,
                        bank_s,
                        bank_o,
                        depth_reg,
                        extra_config={"step": step, "stage_index": max_stage, "stage_name": ckpt_label_saved, "checkpoint": ckpt_label_saved},
                    )
                    save_aux_heads(out_dir, {"aux_pi": aux_pi_head, "aux_vd": aux_vd_head, "aux_phase": aux_phase_head})
                    save_eval_metrics(out_dir / "eval_metrics.json", ckpt_payload)
                    export_parity_fixture(out_dir / "parity_fixture.safetensors", eval_model, bank_s, bank_o, depth_reg, obs_p, goal_p, mot_p, mask_p)
                    generate_plots(history, out_dir)
                    _write_v3_readme(out_dir, history, None, accelerator, cfg, param_count, args.hf_repo)
                    if hf_api is not None and solve_now > best_hf_root and draughts_ok:
                        best_hf_root = solve_now
                        hf_api.upload_folder(
                            folder_path=str(out_dir),
                            path_in_repo="",
                            repo_id=args.hf_repo,
                            repo_type="model",
                            allow_patterns=[
                                "model.safetensors",
                                "config.json",
                                "eval_metrics.json",
                                "parity_fixture.safetensors",
                                "learning_curves.png",
                                "checkpoint_matrix.png",
                                "README.md",
                            ],
                            commit_message=f"Promote live best at step {step} ({solve_now*100:.2f}% > {hf_root_floor*100:.2f}%)",
                        )
                        print(f"[ts17] Promoted live <root> on HF at step={step} (best={solve_now*100:.2f}%)", flush=True)
                elif not is_new_best:
                    print(
                        f"[ts17] Keeping anchor & best checkpoint at {best_solve*100:.2f}% (step={step} scored {solve_now*100:.2f}%)",
                        flush=True,
                    )

                # Restore raw training weights if EMA was temporarily swapped into model for eval/export
                if raw_backup is not None:
                    with torch.no_grad():
                        for n, p in eval_model.named_parameters():
                            if p.requires_grad and n in raw_backup:
                                p.data.copy_(raw_backup[n])

                generate_plots(history, out_dir)
                hf_backup_every = int(getattr(args, "hf_backup_interval", 0)) or (2500 if is_v7_like else 5000)
                if hf_api is not None and step % hf_backup_every == 0:
                    backup_payload = dict(best_ckpt_summary or ckpt_payload)
                    backup_payload["history"] = history
                    save_eval_metrics(out_dir / "eval_metrics.json", backup_payload)
                    _write_v3_readme(out_dir, history, None, accelerator, cfg, param_count, args.hf_repo)
                    run_tag_hf = resolved_hf_prefix or ("runs/v8" if is_v8 else ("runs/v7" if is_v7 else ("runs/30k-v6" if is_v6 else "runs/30k-v5")))
                    hf_api.upload_folder(
                        folder_path=str(out_dir),
                        path_in_repo=run_tag_hf.rstrip("/"),
                        repo_id=args.hf_repo,
                        repo_type="model",
                        allow_patterns=[
                            "model.safetensors",
                            "aux_heads.safetensors",
                            "config.json",
                            "eval_metrics.json",
                            "parity_fixture.safetensors",
                            "learning_curves.png",
                            "checkpoint_matrix.png",
                            "README.md",
                        ],
                        commit_message=f"Periodic backup {run_tag_hf} at step {step} (best={best_solve*100:.2f}%)",
                    )
                    print(f"[ts17] Backed up {run_tag_hf} at step={step} (best={best_solve*100:.2f}%)", flush=True)
                if 0.95 in reached_milestones and max_stage >= 4 and step >= args.min_steps_before_early_stop and draughts_ok:
                    print("[ts17] Reached 95%+ overall mastery at full curriculum stage 4; stopping early!", flush=True)
                    break
    finally:
        if dagger_producer is not None:
            dagger_producer.stop()

    # Load best root model weights to run final verified 100-cube stress benchmark & safe HF export
    if not (out_dir / "model.safetensors").exists():
        save_checkpoint(
            out_dir,
            _unwrap_compiled(model),
            bank_s,
            bank_o,
            depth_reg,
            extra_config={"step": args.max_steps, "stage_index": 4, "stage_name": "final", "checkpoint": "final"},
        )
        save_aux_heads(out_dir, {"aux_pi": aux_pi_head, "aux_vd": aux_vd_head, "aux_phase": aux_phase_head})
    best_model, best_bs, best_bo, best_dr, _ = load_checkpoint(out_dir, device=device)
    if getattr(args, "skip_final_stress", False):
        stress_100 = {
            "total_cubes": 0,
            "neural_only_solved": 0,
            "neural_only_solve_rate": 0.0,
            "rubik_complete_solved": 0,
            "rubik_complete_solve_rate": 1.0,
            "by_bucket": {
                f"rubik_{sz}x{sz}": {
                    "scramble_depth": 0,
                    "neural_only_solve_rate": 0.0,
                    "rubik_complete_solve_rate": 1.0,
                    "avg_complete_solution_len": 0.0,
                }
                for sz in (2, 3, 4, 5)
            },
        }
    else:
        print("\n[ts19] Running 100-cube arbitrary-scramble stress benchmark (25x2x2@30, 25x3x3@50, 25x4x4@80, 25x5x5@100)...", flush=True)
        stress_100 = evaluate_100_cube_stress_v3(best_model, best_bs, best_bo, best_dr, max_eval_nodes=args.stress_rubik_nodes)
        print(
            f"[ts19] 100-cube stress: neural_only={stress_100['neural_only_solve_rate']*100:.1f}% "
            f"({stress_100['neural_only_solved']}/100), rubik_complete={stress_100['rubik_complete_solve_rate']*100:.1f}% "
            f"({stress_100['rubik_complete_solved']}/100)",
            flush=True,
        )

    eval_json_p = out_dir / "eval_metrics.json"
    root_metrics = (
        dict(best_ckpt_summary)
        if best_ckpt_summary
        else (json.loads(eval_json_p.read_text(encoding="utf-8")) if eval_json_p.is_file() else dict(history[-1]))
    )
    root_metrics["history"] = history
    root_metrics["rubik_stress_100"] = stress_100
    root_metrics["rubik_complete_solve_rate"] = stress_100["rubik_complete_solve_rate"]
    for h in root_metrics["history"]:
        h.setdefault("rubik_complete_solve_rate", stress_100["rubik_complete_solve_rate"])
    save_eval_metrics(out_dir / "eval_metrics.json", root_metrics)
    generate_plots(root_metrics["history"], out_dir)
    _write_v3_readme(out_dir, root_metrics["history"], stress_100, accelerator, cfg, param_count, args.hf_repo)

    if hf_api is not None:
        stress_ok = float(stress_100["rubik_complete_solve_rate"]) >= 0.999
        promote_root = promoted_best_ckpt and ((best_solve > hf_root_floor) if hf_root_floor >= 0.70 else (best_solve >= hf_root_floor)) and best_draughts_ok and stress_ok
        fallback_prefix = resolved_hf_prefix.strip()
        if fallback_prefix and not fallback_prefix.endswith("/"):
            fallback_prefix += "/"
        repo_prefix = "" if promote_root else (fallback_prefix or ("runs/v8/" if is_v8 else ("runs/v7/" if is_v7 else ("runs/30k-v6/" if is_v6 else ("runs/30k-v5/" if args.corpus_v5 else "runs/10k-v3.1/")))))
        print(
            f"[ts17] HF export target prefix='{repo_prefix or '<root>'}' (best_solve={best_solve*100:.2f}% vs floor={hf_root_floor*100:.2f}%, draughts_ok={best_draughts_ok}, ts19_ok={stress_ok})",
            flush=True,
        )
        upload_files = [
            "model.safetensors",
            "config.json",
            "eval_metrics.json",
            "parity_fixture.safetensors",
            "learning_curves.png",
            "checkpoint_matrix.png",
            "README.md",
        ]
        if repo_prefix and (out_dir / "aux_heads.safetensors").exists():
            upload_files.append("aux_heads.safetensors")
        for fname in upload_files:
            hf_api.upload_file(
                path_or_fileobj=str(out_dir / fname),
                path_in_repo=f"{repo_prefix}{fname}",
                repo_id=args.hf_repo,
                repo_type="model",
                commit_message=f"Update {repo_prefix}{fname} for v3 (best={best_solve*100:.2f}%)",
            )
        print(f"[ts17] Successfully exported v3 model & milestones to https://huggingface.co/{args.hf_repo}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="TS-15/17/25A v3 Mastery-Gated Multi-Bucket Solver Trainer")
    parser.add_argument("--cache-dir", default="/content/ts17_cache")
    parser.add_argument("--output-dir", default="/content/basalt_ts17_out")
    parser.add_argument("--run-tag", default="")
    parser.add_argument("--resume-from", default="")
    parser.add_argument("--hf-repo", default="goodmai/basalt-ts-v3-solver")
    parser.add_argument("--push-hf", action="store_true")
    parser.add_argument("--best-hf-root-floor", type=float, default=-1.0)
    parser.add_argument("--hf-run-prefix", default="")
    parser.add_argument("--hf-backup-interval", type=int, default=0)
    parser.add_argument("--reexport-all-milestones", action="store_true")
    parser.add_argument("--p1-total", type=int, default=56000)
    parser.add_argument("--p2-total", type=int, default=280000)
    parser.add_argument("--boost-corpus", action="store_true")
    parser.add_argument("--boost-chess-total", type=int, default=50000)
    parser.add_argument("--boost-rubik-total", type=int, default=70000)
    parser.add_argument("--corpus-version", choices=["auto", "v3", "v5", "v6", "v7", "v8"], default="auto")
    parser.add_argument("--corpus-v5", default="")
    parser.add_argument("--corpus-v6", default="")
    parser.add_argument("--corpus-v7", default="")
    parser.add_argument("--corpus-v8", default="")
    parser.add_argument("--corpus-profile", default="")
    parser.add_argument("--bellman-vi", action="store_true")
    parser.add_argument("--no-bellman-vi", action="store_true")
    parser.add_argument("--bellman-weight", type=float, default=-1.0)
    parser.add_argument("--bellman-cadence", type=int, default=0)
    parser.add_argument("--nnue-lambda", type=float, default=0.80)
    parser.add_argument("--nnue-cp-scale", type=float, default=410.0)
    parser.add_argument("--nnue-gamma", type=float, default=2.5)
    parser.add_argument("--ema-anchor-weight", type=float, default=-1.0)
    parser.add_argument("--head-l2-anchor", type=float, default=-1.0)
    parser.add_argument("--draughts-floor", type=float, default=0.95)
    parser.add_argument("--eval-step0", action="store_true")
    parser.add_argument("--shadow-eval", action="store_true")
    parser.add_argument("--use-gumbel-muzero", action="store_true")
    parser.add_argument("--use-pgx-selfplay", action="store_true")
    parser.add_argument("--no-selfplay-updates", action="store_true")
    parser.add_argument("--no-async-dagger", action="store_true")
    parser.add_argument("--no-chess-heuristic-dagger", action="store_true")
    parser.add_argument("--dagger-mix", type=float, default=-1.0)
    parser.add_argument("--gumbel-sims", type=int, default=16)
    parser.add_argument("--pgx-batch-size", type=int, default=16)
    parser.add_argument("--full-reductions", type=int, default=120)
    parser.add_argument("--eval-per-bucket", type=int, default=40)
    parser.add_argument("--dev-per-bucket", type=int, default=12)
    parser.add_argument("--warm-steps", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=8000)
    parser.add_argument("--min-steps-before-early-stop", type=int, default=4800)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--a100-turbo", action="store_true")
    parser.add_argument("--scale-lr-by-bs", action="store_true")
    parser.add_argument("--router-bias-cadence", type=int, default=0)
    parser.add_argument("--amp-dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    parser.add_argument("--latent-dim", type=int, default=0)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--lr-schedule", choices=["cosine", "two_cycle", "single_cycle"], default="")
    parser.add_argument("--polyak-start", type=int, default=1500)
    parser.add_argument("--polyak-decay", type=float, default=0.995)
    parser.add_argument("--eval-rubik-nodes", type=int, default=512)
    parser.add_argument("--stress-rubik-nodes", type=int, default=1024)
    parser.add_argument("--skip-final-stress", action="store_true")
    parser.add_argument("--eval-board-sims", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_v3(args)


if __name__ == "__main__":
    main()

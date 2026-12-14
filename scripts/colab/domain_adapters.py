from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from envs_unified import (
    ENV_CHESS,
    ENV_DRAUGHTS100,
    ENV_RUBIK,
    VAR_CHESS_960,
    VAR_CHESS_STD,
    VAR_RUBIK_2,
    VAR_RUBIK_3,
    VAR_RUBIK_4,
    VAR_RUBIK_5,
    VAR_RUBIK_6,
    VAR_RUBIK_7,
)
from solver_model import (
    PieceCountPhaseValueHead,
    SolverActionClassifier,
    SolverConditionEncoder,
    SolverGoalEncoder,
    SolverSystemTwoModel,
    compute_chess_piece_count_and_bucket,
    l2_normalize,
    rms_norm0,
)

DOMAIN_ADAPTER_NAMES: tuple[str, ...] = (
    "rubik_2x2",
    "rubik_3x3_5x5",
    "rubik_6x6_7x7",
    "draughts100",
    "chess_and_960",
)
COARSE_DOMAIN_ADAPTER_NAMES: tuple[str, ...] = DOMAIN_ADAPTER_NAMES
FINE_DOMAIN_ADAPTER_NAMES: tuple[str, ...] = (
    "rubik_2x2",
    "rubik_3x3",
    "rubik_4x4",
    "rubik_5x5",
    "rubik_6x6",
    "rubik_7x7",
    "draughts100",
    "chess",
    "chess960",
)

DOMAIN_ADAPTER_TO_ID: dict[str, int] = {
    name: idx for idx, name in enumerate(DOMAIN_ADAPTER_NAMES)
}
FINE_DOMAIN_ADAPTER_TO_ID: dict[str, int] = {
    name: idx for idx, name in enumerate(FINE_DOMAIN_ADAPTER_NAMES)
}

BUCKET_TO_ADAPTER: dict[str, str] = {
    "rubik_2x2": "rubik_2x2",
    "rubik_3x3": "rubik_3x3_5x5",
    "rubik_4x4": "rubik_3x3_5x5",
    "rubik_5x5": "rubik_3x3_5x5",
    "rubik_6x6": "rubik_6x6_7x7",
    "rubik_7x7": "rubik_6x6_7x7",
    "draughts100": "draughts100",
    "chess": "chess_and_960",
    "chess960": "chess_and_960",
}
FINE_BUCKET_TO_ADAPTER: dict[str, str] = {
    name: name for name in FINE_DOMAIN_ADAPTER_NAMES
}

ADAPTER_TO_BUCKETS: dict[str, tuple[str, ...]] = {
    "rubik_2x2": ("rubik_2x2",),
    "rubik_3x3_5x5": ("rubik_3x3", "rubik_4x4", "rubik_5x5"),
    "rubik_6x6_7x7": ("rubik_6x6", "rubik_7x7"),
    "draughts100": ("draughts100",),
    "chess_and_960": ("chess", "chess960"),
}
FINE_ADAPTER_TO_BUCKETS: dict[str, tuple[str, ...]] = {
    name: (name,) for name in FINE_DOMAIN_ADAPTER_NAMES
}

ALL_ADAPTER_TO_BUCKETS: dict[str, tuple[str, ...]] = {
    **ADAPTER_TO_BUCKETS,
    **FINE_ADAPTER_TO_BUCKETS,
}

DEFAULT_EMBEDDING_ADAPTERS: tuple[str, ...] = ("rubik_6x6_7x7",)
FINE_EMBEDDING_ADAPTERS: tuple[str, ...] = ("rubik_6x6", "rubik_7x7")

DEFAULT_V9_TO_V10_WARM_START_MAP: dict[str, str] = {
    "rubik_2x2": "rubik_2x2",
    "rubik_3x3": "rubik_3x3_5x5",
    "rubik_4x4": "rubik_3x3_5x5",
    "rubik_5x5": "rubik_3x3_5x5",
    "rubik_6x6": "rubik_6x6_7x7",
    "rubik_7x7": "rubik_6x6_7x7",
    "draughts100": "draughts100",
    "chess": "chess_and_960",
    "chess960": "chess_and_960",
}


def normalize_adapter_layout(layout: str = "coarse") -> str:
    val = str(layout).strip().lower()
    if val not in ("coarse", "fine"):
        raise ValueError(f"Unsupported adapter layout '{layout}'; expected 'coarse' or 'fine'")
    return val


def adapter_names_for_layout(layout: str = "coarse") -> tuple[str, ...]:
    return FINE_DOMAIN_ADAPTER_NAMES if normalize_adapter_layout(layout) == "fine" else COARSE_DOMAIN_ADAPTER_NAMES


def embedding_adapters_for_layout(layout: str = "coarse") -> tuple[str, ...]:
    return FINE_EMBEDDING_ADAPTERS if normalize_adapter_layout(layout) == "fine" else DEFAULT_EMBEDDING_ADAPTERS


def bucket_to_adapter_for_layout(layout: str = "coarse") -> dict[str, str]:
    return dict(FINE_BUCKET_TO_ADAPTER if normalize_adapter_layout(layout) == "fine" else BUCKET_TO_ADAPTER)


def adapter_to_buckets_for_layout(layout: str = "coarse") -> dict[str, tuple[str, ...]]:
    return dict(FINE_ADAPTER_TO_BUCKETS if normalize_adapter_layout(layout) == "fine" else ADAPTER_TO_BUCKETS)


def route_domain_adapter_name(env_tok: int, var_tok: int, layout: str = "coarse") -> str:
    mode = normalize_adapter_layout(layout)
    if mode == "fine":
        if env_tok == ENV_RUBIK:
            rubik_map = {
                VAR_RUBIK_2: "rubik_2x2",
                VAR_RUBIK_3: "rubik_3x3",
                VAR_RUBIK_4: "rubik_4x4",
                VAR_RUBIK_5: "rubik_5x5",
                VAR_RUBIK_6: "rubik_6x6",
                VAR_RUBIK_7: "rubik_7x7",
            }
            if var_tok in rubik_map:
                return rubik_map[var_tok]
            raise ValueError(f"Unknown Rubik variant token: {var_tok}")
        if env_tok == ENV_DRAUGHTS100:
            return "draughts100"
        if env_tok == ENV_CHESS:
            return "chess960" if var_tok == VAR_CHESS_960 else "chess"
        raise ValueError(f"Unknown domain tokens: env={env_tok}, var={var_tok}")

    if env_tok == ENV_RUBIK:
        if var_tok == VAR_RUBIK_2:
            return "rubik_2x2"
        if var_tok in (VAR_RUBIK_6, VAR_RUBIK_7):
            return "rubik_6x6_7x7"
        return "rubik_3x3_5x5"
    if env_tok == ENV_DRAUGHTS100:
        return "draughts100"
    if env_tok == ENV_CHESS:
        return "chess_and_960"
    raise ValueError(f"Unknown domain tokens: env={env_tok}, var={var_tok}")


def route_domain_adapter_ids(obs: torch.Tensor, layout: str = "coarse") -> torch.Tensor:
    mode = normalize_adapter_layout(layout)
    env_tok = obs[:, 0].long()
    var_tok = obs[:, 1].long()
    if mode == "fine":
        out = torch.full(
            (obs.shape[0],),
            FINE_DOMAIN_ADAPTER_TO_ID["chess"],
            dtype=torch.long,
            device=obs.device,
        )
        is_chess = env_tok == ENV_CHESS
        out = torch.where(
            is_chess & (var_tok == VAR_CHESS_960),
            torch.full_like(out, FINE_DOMAIN_ADAPTER_TO_ID["chess960"]),
            out,
        )
        out = torch.where(
            env_tok == ENV_DRAUGHTS100,
            torch.full_like(out, FINE_DOMAIN_ADAPTER_TO_ID["draughts100"]),
            out,
        )
        is_rubik = env_tok == ENV_RUBIK
        for vtok, aname in (
            (VAR_RUBIK_2, "rubik_2x2"),
            (VAR_RUBIK_3, "rubik_3x3"),
            (VAR_RUBIK_4, "rubik_4x4"),
            (VAR_RUBIK_5, "rubik_5x5"),
            (VAR_RUBIK_6, "rubik_6x6"),
            (VAR_RUBIK_7, "rubik_7x7"),
        ):
            out = torch.where(
                is_rubik & (var_tok == vtok),
                torch.full_like(out, FINE_DOMAIN_ADAPTER_TO_ID[aname]),
                out,
            )
        return out

    out = torch.full(
        (obs.shape[0],),
        DOMAIN_ADAPTER_TO_ID["chess_and_960"],
        dtype=torch.long,
        device=obs.device,
    )
    is_rubik = env_tok == ENV_RUBIK
    out = torch.where(is_rubik, torch.full_like(out, DOMAIN_ADAPTER_TO_ID["rubik_3x3_5x5"]), out)
    out = torch.where(
        is_rubik & (var_tok == VAR_RUBIK_2),
        torch.full_like(out, DOMAIN_ADAPTER_TO_ID["rubik_2x2"]),
        out,
    )
    out = torch.where(
        is_rubik & ((var_tok == VAR_RUBIK_6) | (var_tok == VAR_RUBIK_7)),
        torch.full_like(out, DOMAIN_ADAPTER_TO_ID["rubik_6x6_7x7"]),
        out,
    )
    out = torch.where(
        env_tok == ENV_DRAUGHTS100,
        torch.full_like(out, DOMAIN_ADAPTER_TO_ID["draughts100"]),
        out,
    )
    return out


class _LoRADoRAWeights(nn.Module):
    def __init__(
        self,
        out_features: int,
        in_features: int,
        rank: int,
        row_norms: torch.Tensor | None,
        use_dora: bool,
    ) -> None:
        super().__init__()
        self.lora_a = nn.Parameter(torch.empty(rank, in_features, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.lora_b = nn.Parameter(torch.zeros(out_features, rank, dtype=torch.float32))
        if use_dora and row_norms is not None:
            self.dora_m: nn.Parameter | None = nn.Parameter(row_norms.detach().float().clone())
        else:
            self.dora_m = None


class DomainDoRALinear(nn.Module):
    def __init__(
        self,
        base: nn.Linear,
        adapter_names: Sequence[str],
        rank: int = 24,
        alpha: float = 24.0,
        use_dora: bool = True,
    ) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = max(1, int(rank))
        self.alpha = float(alpha)
        self.scale = float(alpha) / math.sqrt(float(self.rank))
        self.use_dora = bool(use_dora)
        self.active_adapter: str | None = None

        row_norms = (
            torch.linalg.vector_norm(base.weight.detach().float(), dim=1).clamp(min=1e-8)
            if self.use_dora
            else None
        )
        self.adapters = nn.ModuleDict()
        for name in adapter_names:
            self.adapters[name] = _LoRADoRAWeights(
                out_features=self.out_features,
                in_features=self.in_features,
                rank=self.rank,
                row_norms=row_norms,
                use_dora=self.use_dora,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        name = self.active_adapter
        if name is None or name not in self.adapters:
            return self.base(x)
        ad: _LoRADoRAWeights = self.adapters[name]  # type: ignore[assignment]
        w_eff = self.base.weight.float() + self.scale * torch.matmul(ad.lora_b.float(), ad.lora_a.float())
        if self.use_dora and ad.dora_m is not None:
            row_norm = torch.linalg.vector_norm(w_eff, dim=1, keepdim=True).clamp(min=1e-8)
            w_eff = (ad.dora_m.float().unsqueeze(1) / row_norm) * w_eff
        bias = self.base.bias.float() if self.base.bias is not None else None
        out = F.linear(x.float(), w_eff, bias)
        return out.to(x.dtype) if x.dtype != out.dtype else out


class _ActionClassifierLoRAWeights(nn.Module):
    def __init__(self, action_count: int, op_dim: int, rank: int) -> None:
        super().__init__()
        self.lora_a = nn.Parameter(torch.empty(rank, op_dim, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.lora_b = nn.Parameter(torch.zeros(action_count, rank, dtype=torch.float32))
        self.scale_delta = nn.Parameter(torch.zeros(1, dtype=torch.float32))


class DomainActionClassifier(nn.Module):
    def __init__(
        self,
        base: SolverActionClassifier,
        adapter_names: Sequence[str],
        rank: int = 24,
        alpha: float = 24.0,
    ) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        action_count, op_dim = base.weights.shape
        self.rank = max(1, int(rank))
        self.alpha = float(alpha)
        self.scale = float(alpha) / math.sqrt(float(self.rank))
        self.active_adapter: str | None = None
        self.adapters = nn.ModuleDict()
        for name in adapter_names:
            self.adapters[name] = _ActionClassifierLoRAWeights(action_count, op_dim, self.rank)

    @property
    def weights(self) -> nn.Parameter:
        return self.base.weights

    @property
    def max_scale(self) -> float:
        return self.base.max_scale

    @property
    def current_scale(self) -> torch.Tensor:
        name = self.active_adapter
        if name is None or name not in self.adapters:
            return self.base.current_scale
        ad: _ActionClassifierLoRAWeights = self.adapters[name]  # type: ignore[assignment]
        return torch.clamp(torch.exp(self.base.log_scale + ad.scale_delta), max=self.base.max_scale)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        name = self.active_adapter
        if name is None or name not in self.adapters:
            return self.base(u)
        ad: _ActionClassifierLoRAWeights = self.adapters[name]  # type: ignore[assignment]
        eff_w = self.base.weights.float() + self.scale * torch.matmul(ad.lora_b.float(), ad.lora_a.float())
        w = l2_normalize(eff_w)
        cos_sim = torch.matmul(l2_normalize(u), w.transpose(-1, -2))
        eff_scale = torch.clamp(torch.exp(self.base.log_scale + ad.scale_delta), max=self.base.max_scale)
        return eff_scale * cos_sim


class DomainEmbeddingDelta(nn.Module):
    def __init__(self, base: nn.Embedding, opt_in_adapters: Sequence[str]) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.active_adapter: str | None = None
        self.deltas = nn.ParameterDict()
        num_emb, emb_dim = base.weight.shape
        for name in opt_in_adapters:
            self.deltas[name] = nn.Parameter(torch.zeros(num_emb, emb_dim, dtype=torch.float32))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        out = self.base(tokens.long()).float()
        name = self.active_adapter
        if name is not None and name in self.deltas:
            out = out + F.embedding(tokens.long(), self.deltas[name].float())
        return out


class DomainPhaseValueHead(nn.Module):
    def __init__(self, latent_dimensions: int) -> None:
        super().__init__()
        self.phase_head = PieceCountPhaseValueHead(latent_dimensions)
        self.res_gate = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def forward(
        self,
        z_tilde_cond: torch.Tensor,
        phase_bucket: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        score_logit, wdl_logits = self.phase_head(z_tilde_cond, phase_bucket)
        val_delta = torch.tanh(self.res_gate.float()) * torch.tanh(score_logit)
        return val_delta, score_logit, wdl_logits


_ENC_CALL_COUNTER: list[int] = [0]


class DomainAdaptedConditionEncoder(nn.Module):
    def __init__(
        self,
        base_encoder: SolverConditionEncoder,
        embedding_adapters: Sequence[str] = DEFAULT_EMBEDDING_ADAPTERS,
    ) -> None:
        super().__init__()
        self.token_embed = DomainEmbeddingDelta(base_encoder.token_embed, embedding_adapters)
        self.pos_embed = base_encoder.pos_embed
        self.pos_embed.requires_grad_(False)
        self.blocks = base_encoder.blocks
        self.active_adapter: str | None = None
        self.pos_deltas = nn.ParameterDict()
        self._last_phase_bucket: torch.Tensor | None = None
        self._last_is_chess: torch.Tensor | None = None
        self._last_call_seq: int = -1
        for name in embedding_adapters:
            self.pos_deltas[name] = nn.Parameter(torch.zeros_like(base_encoder.pos_embed, dtype=torch.float32))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        _, pb, is_ch = compute_chess_piece_count_and_bucket(tokens)
        _ENC_CALL_COUNTER[0] += 1
        self._last_phase_bucket = pb
        self._last_is_chess = is_ch
        self._last_call_seq = _ENC_CALL_COUNTER[0]
        h = self.token_embed(tokens).float() + self.pos_embed.float()
        name = self.active_adapter
        if name is not None and name in self.pos_deltas:
            h = h + self.pos_deltas[name].float()
        for block in self.blocks:
            h = block(h)
        return rms_norm0(torch.mean(rms_norm0(h), dim=1))


class DomainAdaptedGoalEncoder(nn.Module):
    def __init__(
        self,
        base_encoder: SolverGoalEncoder,
        embedding_adapters: Sequence[str] = DEFAULT_EMBEDDING_ADAPTERS,
    ) -> None:
        super().__init__()
        self.goal_embed = DomainEmbeddingDelta(base_encoder.goal_embed, embedding_adapters)
        self.goal_pos = base_encoder.goal_pos
        self.goal_pos.requires_grad_(False)
        self.blocks = base_encoder.blocks
        self.active_adapter: str | None = None
        self.pos_deltas = nn.ParameterDict()
        for name in embedding_adapters:
            self.pos_deltas[name] = nn.Parameter(torch.zeros_like(base_encoder.goal_pos, dtype=torch.float32))

    def encode_goal_tokens(self, goal_tokens: torch.Tensor) -> torch.Tensor:
        h = self.goal_embed(goal_tokens).float() + self.goal_pos.float()
        name = self.active_adapter
        if name is not None and name in self.pos_deltas:
            h = h + self.pos_deltas[name].float()
        for block in self.blocks:
            h = block(h)
        return h

    def goal_subgoal_sequence(self, h_goal: torch.Tensor) -> torch.Tensor:
        z0 = rms_norm0(torch.mean(h_goal, dim=1, keepdim=True))
        h_norm = rms_norm0(h_goal)
        return torch.cat([h_norm, z0], dim=1)


def _replace_linears_with_dora(
    root: nn.Module,
    adapter_names: Sequence[str],
    rank: int,
    alpha: float,
    use_dora: bool,
) -> None:
    for child_name, child in list(root.named_children()):
        if isinstance(child, DomainDoRALinear):
            continue
        if isinstance(child, nn.Linear):
            setattr(
                root,
                child_name,
                DomainDoRALinear(child, adapter_names=adapter_names, rank=rank, alpha=alpha, use_dora=use_dora),
            )
        else:
            _replace_linears_with_dora(child, adapter_names, rank, alpha, use_dora)


class DomainAdaptedSolverModel(nn.Module):
    def __init__(
        self,
        base_model: SolverSystemTwoModel,
        adapter_names: Sequence[str] | None = None,
        embedding_adapters: Sequence[str] | None = None,
        rank: int = 24,
        alpha: float = 24.0,
        use_dora: bool = True,
        layout: str | None = None,
        bucket_to_adapter: dict[str, str] | None = None,
        identity_bypass_adapters: Iterable[str] = (),
    ) -> None:
        super().__init__()
        self.base_model = base_model
        for p in self.base_model.parameters():
            p.requires_grad_(False)

        if layout is not None:
            resolved_layout = normalize_adapter_layout(layout)
        elif adapter_names is not None and tuple(adapter_names) == FINE_DOMAIN_ADAPTER_NAMES:
            resolved_layout = "fine"
        else:
            resolved_layout = "coarse"

        self.layout: str = resolved_layout
        self.adapter_names: tuple[str, ...] = (
            tuple(adapter_names) if adapter_names is not None else adapter_names_for_layout(resolved_layout)
        )
        self.embedding_adapters: tuple[str, ...] = (
            tuple(embedding_adapters)
            if embedding_adapters is not None
            else embedding_adapters_for_layout(resolved_layout)
        )
        self.bucket_to_adapter: dict[str, str] = (
            dict(bucket_to_adapter)
            if bucket_to_adapter is not None
            else bucket_to_adapter_for_layout(resolved_layout)
        )
        self.identity_bypass_adapters: set[str] = {
            n for n in identity_bypass_adapters if n in self.adapter_names
        }
        self.rank = max(1, int(rank))
        self.alpha = float(alpha)
        self.use_dora = bool(use_dora)
        self.active_domain_name: str | None = None

        self.base_model.phase1.cond_encoder = DomainAdaptedConditionEncoder(
            self.base_model.phase1.cond_encoder, embedding_adapters=self.embedding_adapters
        )
        self.base_model.phase1.ema_cond_encoder = DomainAdaptedConditionEncoder(
            self.base_model.phase1.ema_cond_encoder, embedding_adapters=self.embedding_adapters
        )
        self.base_model.phase1.goal_encoder = DomainAdaptedGoalEncoder(
            self.base_model.phase1.goal_encoder, embedding_adapters=self.embedding_adapters
        )
        self.base_model.phase1.action_classifier = DomainActionClassifier(
            self.base_model.phase1.action_classifier,
            adapter_names=self.adapter_names,
            rank=self.rank,
            alpha=self.alpha,
        )

        adapted_roots: tuple[nn.Module, ...] = (
            self.base_model.phase1.cond_encoder,
            self.base_model.phase1.ema_cond_encoder,
            self.base_model.phase1.goal_encoder,
            self.base_model.phase1.cross_synth,
            self.base_model.tactical_experts,
            self.base_model.structural_experts,
            self.base_model.subgoal_expert,
            self.base_model.verifier,
            self.base_model.goal_projector,
            self.base_model.router,
        )
        for mod in adapted_roots:
            _replace_linears_with_dora(mod, self.adapter_names, self.rank, self.alpha, self.use_dora)

        chess_names = [n for n in self.adapter_names if n in ("chess", "chess960", "chess_and_960")]
        self.phase_value_heads = nn.ModuleDict(
            {n: DomainPhaseValueHead(self.base_model.config.latent_dimensions) for n in chess_names}
        )

        self._domain_modules: tuple[nn.Module, ...] = tuple(
            mod
            for mod in self.modules()
            if isinstance(
                mod,
                (
                    DomainDoRALinear,
                    DomainActionClassifier,
                    DomainEmbeddingDelta,
                    DomainAdaptedConditionEncoder,
                    DomainAdaptedGoalEncoder,
                ),
            )
        )
        self._cond_pair_cache: list[tuple[DomainDoRALinear, DomainDoRALinear]] = []
        self._build_cond_pair_cache()

    def _build_cond_pair_cache(self) -> None:
        on_mods = {n: m for n, m in self.base_model.phase1.cond_encoder.named_modules() if isinstance(m, DomainDoRALinear)}
        ema_mods = {n: m for n, m in self.base_model.phase1.ema_cond_encoder.named_modules() if isinstance(m, DomainDoRALinear)}
        self._cond_pair_cache = [(on_mods[k], ema_mods[k]) for k in on_mods if k in ema_mods]

    @property
    def config(self):
        return self.base_model.config

    @property
    def phase1(self):
        return self.base_model.phase1

    @property
    def router(self):
        return self.base_model.router

    @property
    def verifier(self):
        return self.base_model.verifier

    @property
    def tactical_experts(self):
        return self.base_model.tactical_experts

    @property
    def structural_experts(self):
        return self.base_model.structural_experts

    @property
    def subgoal_expert(self):
        return self.base_model.subgoal_expert

    @property
    def goal_projector(self):
        return self.base_model.goal_projector

    def project_goal_to_condition_space(self, z_goal: torch.Tensor) -> torch.Tensor:
        return self.base_model.project_goal_to_condition_space(z_goal)

    def forward_step(
        self,
        z_cond: torch.Tensor,
        z_sub: torch.Tensor,
        z0_goal: torch.Tensor,
        motivation: torch.Tensor,
        bank_s: Any,
        bank_o: Any,
        subgoal_active: bool | None = None,
    ) -> dict[str, Any]:
        out = self.base_model.forward_step(
            z_cond=z_cond,
            z_sub=z_sub,
            z0_goal=z0_goal,
            motivation=motivation,
            bank_s=bank_s,
            bank_o=bank_o,
            subgoal_active=subgoal_active,
        )
        eff_dom = (
            None
            if (self.active_domain_name is not None and self.active_domain_name in self.identity_bypass_adapters)
            else self.active_domain_name
        )
        if eff_dom is not None and eff_dom in self.phase_value_heads:
            enc_on = self.base_model.phase1.cond_encoder
            enc_ema = self.base_model.phase1.ema_cond_encoder
            cands = []
            for enc in (enc_on, enc_ema):
                epb = getattr(enc, "_last_phase_bucket", None)
                eic = getattr(enc, "_last_is_chess", None)
                eseq = getattr(enc, "_last_call_seq", -1)
                if epb is not None and eic is not None and epb.shape[0] == z_cond.shape[0]:
                    cands.append((eseq, epb, eic))
            if cands:
                _, pb, is_ch = max(cands, key=lambda item: item[0])
                head = self.phase_value_heads[eff_dom]
                val_delta, score_logit, wdl_logits = head(out["z_tilde_cond"], pb.to(z_cond.device))
                ch_f = is_ch.to(device=z_cond.device, dtype=torch.float32)
                gated_delta = val_delta * ch_f
                if float(head.res_gate.detach().abs().item()) > 0.0 or gated_delta.requires_grad:
                    out["value"] = torch.clamp(out["value"].float() + gated_delta, min=-1.0, max=1.0)
                out["phase_score_logit"] = score_logit
                out["phase_wdl_logits"] = wdl_logits
                out["phase_is_chess"] = is_ch.to(device=z_cond.device)
        return out

    def decode_policy(self, operator_vector: torch.Tensor, legal_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.base_model.decode_policy(operator_vector, legal_mask)

    def set_active_domain(self, name: str | None) -> None:
        if name is not None and name not in self.adapter_names:
            raise ValueError(f"Unknown domain adapter '{name}'; expected one of {self.adapter_names}")
        self.active_domain_name = name
        effective = None if (name is not None and name in self.identity_bypass_adapters) else name
        for mod in self._domain_modules:
            mod.active_adapter = effective  # type: ignore[attr-defined]

    def set_active_domain_for_bucket(self, bucket: str) -> str:
        name = self.bucket_to_adapter[bucket]
        self.set_active_domain(name)
        return name

    def set_identity_bypass(self, name: str, enabled: bool = True) -> None:
        if name not in self.adapter_names:
            raise ValueError(f"Unknown domain adapter '{name}'; expected one of {self.adapter_names}")
        if enabled:
            self.identity_bypass_adapters.add(name)
        else:
            self.identity_bypass_adapters.discard(name)
        if self.active_domain_name == name:
            self.set_active_domain(name)

    @contextlib.contextmanager
    def active_domain(self, name: str | None) -> Iterator[None]:
        prev = self.active_domain_name
        self.set_active_domain(name)
        try:
            yield
        finally:
            self.set_active_domain(prev)

    def _adapter_named_params(self, name: str, include_ema: bool = False) -> list[tuple[str, nn.Parameter]]:
        out: list[tuple[str, nn.Parameter]] = []
        tokens = (f".adapters.{name}.", f".deltas.{name}", f".pos_deltas.{name}", f"phase_value_heads.{name}.")
        for full_name, param in self.named_parameters():
            if not include_ema and ".ema_cond_encoder." in full_name:
                continue
            if any(tok in full_name for tok in tokens):
                out.append((full_name, param))
        return out

    @torch.no_grad()
    def reset_adapter_to_identity(self, name: str) -> None:
        if name not in self.adapter_names:
            raise ValueError(f"Unknown domain adapter '{name}'; expected one of {self.adapter_names}")
        if name in self.phase_value_heads:
            self.phase_value_heads[name].res_gate.data.zero_()
        for mod in self._domain_modules:
            if isinstance(mod, DomainDoRALinear) and name in mod.adapters:
                ad: _LoRADoRAWeights = mod.adapters[name]  # type: ignore[assignment]
                ad.lora_b.data.zero_()
                if ad.dora_m is not None:
                    row_norms = torch.linalg.vector_norm(mod.base.weight.detach().float(), dim=1).clamp(min=1e-8)
                    ad.dora_m.data.copy_(row_norms.to(device=ad.dora_m.device, dtype=ad.dora_m.dtype))
            elif isinstance(mod, DomainActionClassifier) and name in mod.adapters:
                ac_ad: _ActionClassifierLoRAWeights = mod.adapters[name]  # type: ignore[assignment]
                ac_ad.lora_b.data.zero_()
                ac_ad.scale_delta.data.zero_()
            elif isinstance(mod, DomainEmbeddingDelta) and name in mod.deltas:
                mod.deltas[name].data.zero_()
            elif isinstance(mod, (DomainAdaptedConditionEncoder, DomainAdaptedGoalEncoder)) and name in mod.pos_deltas:
                mod.pos_deltas[name].data.zero_()

    @torch.no_grad()
    def has_non_identity_adapter(self, name: str, tol: float = 1e-6) -> bool:
        if name not in self.adapter_names:
            raise ValueError(f"Unknown domain adapter '{name}'; expected one of {self.adapter_names}")
        for mod in self._domain_modules:
            if isinstance(mod, DomainDoRALinear) and name in mod.adapters:
                ad: _LoRADoRAWeights = mod.adapters[name]  # type: ignore[assignment]
                if float(ad.lora_b.detach().abs().max().item()) > tol:
                    return True
                if ad.dora_m is not None:
                    row_norms = torch.linalg.vector_norm(mod.base.weight.detach().float(), dim=1).clamp(min=1e-8)
                    if float((ad.dora_m.detach().float() - row_norms.to(ad.dora_m.device)).abs().max().item()) > tol:
                        return True
            elif isinstance(mod, DomainActionClassifier) and name in mod.adapters:
                ac_ad: _ActionClassifierLoRAWeights = mod.adapters[name]  # type: ignore[assignment]
                if float(ac_ad.lora_b.detach().abs().max().item()) > tol:
                    return True
                if float(ac_ad.scale_delta.detach().abs().max().item()) > tol:
                    return True
            elif isinstance(mod, DomainEmbeddingDelta) and name in mod.deltas:
                if float(mod.deltas[name].detach().abs().max().item()) > tol:
                    return True
            elif isinstance(mod, (DomainAdaptedConditionEncoder, DomainAdaptedGoalEncoder)) and name in mod.pos_deltas:
                if float(mod.pos_deltas[name].detach().abs().max().item()) > tol:
                    return True
        if name in self.phase_value_heads:
            if float(self.phase_value_heads[name].res_gate.detach().abs().item()) > tol:
                return True
        return False

    def configure_trainable_domain(self, name: str | None) -> list[nn.Parameter]:
        for param in self.parameters():
            param.requires_grad_(False)
        if name is None:
            return []
        self.identity_bypass_adapters.discard(name)
        trainable: list[nn.Parameter] = []
        for _, param in self._adapter_named_params(name, include_ema=False):
            param.requires_grad_(True)
            trainable.append(param)
        return trainable

    def trainable_parameters_for(self, name: str) -> list[nn.Parameter]:
        return [p for _, p in self._adapter_named_params(name, include_ema=False)]

    def trainable_parameter_groups_for(
        self,
        name: str,
        lr: float,
        lora_plus_ratio: float = 4.0,
    ) -> list[dict[str, Any]]:
        self.identity_bypass_adapters.discard(name)
        slow: list[nn.Parameter] = []
        fast: list[nn.Parameter] = []
        for pname, param in self._adapter_named_params(name, include_ema=False):
            param.requires_grad_(True)
            if pname.endswith(".lora_b") or pname.endswith(".scale_delta"):
                fast.append(param)
            else:
                slow.append(param)
        groups: list[dict[str, Any]] = []
        if slow:
            groups.append({"params": slow, "lr": float(lr)})
        if fast:
            groups.append({"params": fast, "lr": float(lr) * float(lora_plus_ratio)})
        return groups

    @torch.no_grad()
    def update_ema_adapter(self, name: str, decay: float = 0.99) -> None:
        keep = float(decay)
        blend = 1.0 - keep
        for on_lin, ema_lin in self._cond_pair_cache:
            if name not in on_lin.adapters or name not in ema_lin.adapters:
                continue
            on_ad = on_lin.adapters[name]
            ema_ad = ema_lin.adapters[name]
            ema_ad.lora_a.data.mul_(keep).add_(on_ad.lora_a.data, alpha=blend)
            ema_ad.lora_b.data.mul_(keep).add_(on_ad.lora_b.data, alpha=blend)
            if on_ad.dora_m is not None and ema_ad.dora_m is not None:
                ema_ad.dora_m.data.mul_(keep).add_(on_ad.dora_m.data, alpha=blend)
        on_enc = self.base_model.phase1.cond_encoder
        ema_enc = self.base_model.phase1.ema_cond_encoder
        if isinstance(on_enc, DomainAdaptedConditionEncoder) and isinstance(ema_enc, DomainAdaptedConditionEncoder):
            if name in on_enc.token_embed.deltas and name in ema_enc.token_embed.deltas:
                ema_enc.token_embed.deltas[name].data.mul_(keep).add_(
                    on_enc.token_embed.deltas[name].data, alpha=blend
                )
            if name in on_enc.pos_deltas and name in ema_enc.pos_deltas:
                ema_enc.pos_deltas[name].data.mul_(keep).add_(
                    on_enc.pos_deltas[name].data, alpha=blend
                )

    @torch.no_grad()
    def extract_adapter_shadow(self, name: str) -> dict[str, torch.Tensor]:
        return {k: v.detach().float().clone() for k, v in self._adapter_named_params(name, include_ema=True)}

    @torch.no_grad()
    def swap_adapter_weights(self, name: str, state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        backup: dict[str, torch.Tensor] = {}
        param_map = dict(self._adapter_named_params(name, include_ema=True))
        for k, p in param_map.items():
            backup[k] = p.detach().clone()
            if k in state:
                src = state[k]
                if src.device != p.device or src.dtype != p.dtype:
                    src = src.to(device=p.device, dtype=p.dtype)
                p.data.copy_(src)
        return backup

    def export_adapter_state(self, name: str) -> dict[str, torch.Tensor]:
        return {
            k: v.detach().cpu().contiguous()
            for k, v in self._adapter_named_params(name, include_ema=True)
        }

    @torch.no_grad()
    def load_adapter_state(
        self,
        state: dict[str, torch.Tensor],
        source_alpha: float | None = None,
        source_rank: int | None = None,
    ) -> int:
        own = dict(self.named_parameters())
        loaded = 0
        for k, ten in state.items():
            if k not in own:
                continue
            dst_p = own[k]
            src_t = ten.to(device=dst_p.device, dtype=dst_p.dtype)
            if src_t.shape == dst_p.shape:
                dst_p.data.copy_(src_t)
                loaded += 1
            elif src_t.ndim == 2 and dst_p.ndim == 2:
                if k.endswith(".lora_a") and src_t.shape[1] == dst_p.shape[1] and src_t.shape[0] < dst_p.shape[0]:
                    r_old = src_t.shape[0]
                    dst_p.data[:r_old, :].copy_(src_t)
                    loaded += 1
                elif k.endswith(".lora_b") and src_t.shape[0] == dst_p.shape[0] and src_t.shape[1] < dst_p.shape[1]:
                    r_old = src_t.shape[1]
                    src_r = float(source_rank) if source_rank is not None else float(r_old)
                    src_a = float(source_alpha) if source_alpha is not None else src_r
                    dst_scale = self.alpha / math.sqrt(float(self.rank))
                    src_scale = src_a / math.sqrt(max(1.0, src_r))
                    scale_ratio = src_scale / max(1e-8, dst_scale)
                    dst_p.data[:, r_old:].zero_()
                    dst_p.data[:, :r_old].copy_(src_t * scale_ratio)
                    loaded += 1
        return loaded

    def save_domain_adapters(
        self,
        out_dir: str | Path,
        names: Sequence[str] | None = None,
        metadata: dict[str, Any] | None = None,
        filename: str = "domain_adapters.safetensors",
    ) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        sel = tuple(names) if names is not None else self.adapter_names
        tensors: dict[str, torch.Tensor] = {}
        for name in sel:
            tensors.update(self.export_adapter_state(name))
        byp_sel = sorted(n for n in sel if n in self.identity_bypass_adapters)
        st_meta = {
            "schema_version": "1",
            "adapter_layout": self.layout,
            "saved_domains": json.dumps(list(sel)),
            "identity_bypass_adapters": json.dumps(byp_sel),
            "rank": str(self.rank),
            "alpha": str(self.alpha),
        }
        weights_path = out / filename
        save_safetensors(tensors, str(weights_path), metadata=st_meta)
        cfg_payload: dict[str, Any] = {
            "schema_version": 1,
            "adapter_layout": self.layout,
            "adapter_names": list(sel),
            "embedding_adapters": [n for n in sel if n in self.embedding_adapters],
            "identity_bypass_adapters": byp_sel,
            "rank": self.rank,
            "alpha": self.alpha,
            "use_dora": self.use_dora,
            "bucket_to_adapter": dict(self.bucket_to_adapter),
            "tensor_count": len(tensors),
        }
        if metadata:
            cfg_payload["metadata"] = metadata
        (out / "domain_adapters_config.json").write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")
        return weights_path

    def _load_single_safetensors(
        self,
        file_path: Path,
        warm_start_map: dict[str, str] | None = None,
        respect_bypass: bool = True,
    ) -> int:
        raw_state = load_safetensors(str(file_path), device="cpu")
        st_meta = _read_safetensors_meta(file_path)
        src_rank: int | None = int(st_meta["rank"]) if "rank" in st_meta else None
        src_alpha: float | None = float(st_meta["alpha"]) if "alpha" in st_meta else None
        cfg_path = file_path.parent / "domain_adapters_config.json"
        if (src_rank is None or src_alpha is None) and cfg_path.is_file():
            try:
                cfg_meta = json.loads(cfg_path.read_text(encoding="utf-8"))
                if src_rank is None and "rank" in cfg_meta:
                    src_rank = int(cfg_meta["rank"])
                if src_alpha is None and "alpha" in cfg_meta:
                    src_alpha = float(cfg_meta["alpha"])
            except Exception:
                pass
        total = self.load_adapter_state(raw_state, source_alpha=src_alpha, source_rank=src_rank)
        if warm_start_map:
            for dst_name, src_name in warm_start_map.items():
                if dst_name not in self.adapter_names or src_name == dst_name:
                    continue
                has_exact = any(
                    (f".adapters.{dst_name}." in k) or k.endswith(f".deltas.{dst_name}") or k.endswith(f".pos_deltas.{dst_name}")
                    for k in raw_state
                )
                if has_exact:
                    continue
                remapped = remap_adapter_state_dict(raw_state, src_name, dst_name)
                filtered = {
                    k: v
                    for k, v in remapped.items()
                    if (f".adapters.{dst_name}." in k)
                    or k.endswith(f".deltas.{dst_name}")
                    or k.endswith(f".pos_deltas.{dst_name}")
                    or (f"phase_value_heads.{dst_name}." in k)
                }
                if filtered:
                    total += self.load_adapter_state(filtered, source_alpha=src_alpha, source_rank=src_rank)

        if respect_bypass:
            saved_domains: list[str] = []
            byp_set: set[str] | None = None
            if "identity_bypass_adapters" in st_meta and "saved_domains" in st_meta:
                try:
                    saved_domains = [str(x) for x in json.loads(st_meta["saved_domains"])]
                    byp_set = {str(x) for x in json.loads(st_meta["identity_bypass_adapters"])}
                except Exception:
                    saved_domains = []
                    byp_set = None
            elif file_path.name == "domain_adapters.safetensors" and cfg_path.is_file():
                try:
                    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                    if "identity_bypass_adapters" in cfg:
                        saved_domains = [str(x) for x in cfg.get("adapter_names", [])]
                        byp_set = {str(x) for x in cfg["identity_bypass_adapters"]}
                except Exception:
                    saved_domains = []
                    byp_set = None
            if byp_set is not None:
                for d in saved_domains:
                    if d in self.adapter_names:
                        if d in byp_set:
                            self.identity_bypass_adapters.add(d)
                        else:
                            self.identity_bypass_adapters.discard(d)
        return total

    def load_domain_adapters(
        self,
        source_path: str | Path,
        warm_start_map: dict[str, str] | None = None,
        respect_bypass: bool = True,
    ) -> int:
        p = Path(source_path)
        if p.is_dir():
            cand = p / "domain_adapters.safetensors"
            total = 0
            loaded_files: set[Path] = set()
            if cand.is_file():
                total += self._load_single_safetensors(cand, warm_start_map=warm_start_map, respect_bypass=respect_bypass)
                loaded_files.add(cand.resolve())
            if warm_start_map:
                for src_name in dict.fromkeys(warm_start_map.values()):
                    per_src = p / f"adapter_{src_name}.safetensors"
                    if per_src.is_file() and per_src.resolve() not in loaded_files:
                        total += self._load_single_safetensors(
                            per_src, warm_start_map=warm_start_map, respect_bypass=respect_bypass
                        )
                        loaded_files.add(per_src.resolve())
            for name in self.adapter_names:
                per = p / f"adapter_{name}.safetensors"
                if per.is_file() and per.resolve() not in loaded_files:
                    total += self._load_single_safetensors(
                        per, warm_start_map=warm_start_map, respect_bypass=respect_bypass
                    )
                    loaded_files.add(per.resolve())
            return total
        return self._load_single_safetensors(p, warm_start_map=warm_start_map, respect_bypass=respect_bypass)


def _read_safetensors_meta(path: Path) -> dict[str, str]:
    try:
        with safe_open(str(path), framework="pt", device="cpu") as f:
            return dict(f.metadata() or {})
    except Exception:
        return {}


def remap_adapter_state_dict(
    state: dict[str, torch.Tensor],
    src_name: str,
    dst_name: str,
) -> dict[str, torch.Tensor]:
    if src_name == dst_name:
        return dict(state)
    remapped: dict[str, torch.Tensor] = {}
    src_ad = f".adapters.{src_name}."
    dst_ad = f".adapters.{dst_name}."
    src_d = f".deltas.{src_name}"
    dst_d = f".deltas.{dst_name}"
    src_pd = f".pos_deltas.{src_name}"
    dst_pd = f".pos_deltas.{dst_name}"
    src_ph = f"phase_value_heads.{src_name}."
    dst_ph = f"phase_value_heads.{dst_name}."
    for k, v in state.items():
        nk = k
        if src_ad in nk:
            nk = nk.replace(src_ad, dst_ad)
        elif src_ph in nk:
            nk = nk.replace(src_ph, dst_ph)
        elif nk.endswith(src_d):
            nk = nk[: -len(src_d)] + dst_d
        elif nk.endswith(src_pd):
            nk = nk[: -len(src_pd)] + dst_pd
        remapped[nk] = v
    return remapped

from __future__ import annotations

import contextlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors


@dataclass
class UnifiedSolverConfig:
    vocab_size: int = 128
    goal_vocab_size: int = 128
    observation_length: int = 160
    goal_length: int = 154
    action_count: int = 4672
    latent_dimensions: int = 256
    operator_dimensions: int = 64
    attention_heads: int = 8
    cond_layers: int = 4
    goal_layers: int = 2
    rollout_horizon: int = 8
    ks_clusters: int = 64
    ko_clusters: int = 32
    tactical_count: int = 4
    structural_count: int = 2
    top_k: int = 2
    reflection_count: int = 3
    bias_inside_softmax: bool = False
    depth_sigma_d: float = 0.68
    depth_d_cap: float = 32.0
    model_type: str = "basalt-ts-v2-solver"
    architecture: str = "TS-LAJEPA-MoE-v2"
    schema_version: int = 2

    @classmethod
    def v3_384(cls) -> "UnifiedSolverConfig":
        return cls(
            latent_dimensions=384,
            operator_dimensions=96,
            attention_heads=8,
            cond_layers=6,
            goal_layers=3,
            rollout_horizon=8,
            ks_clusters=96,
            ko_clusters=48,
            tactical_count=6,
            structural_count=4,
            top_k=2,
            reflection_count=3,
            model_type="basalt-ts-v3-solver",
            architecture="TS-LAJEPA-MoE-v3",
            schema_version=3,
        )

    @classmethod
    def v3_512(cls) -> "UnifiedSolverConfig":
        return cls(
            latent_dimensions=512,
            operator_dimensions=128,
            attention_heads=8,
            cond_layers=6,
            goal_layers=3,
            rollout_horizon=8,
            ks_clusters=96,
            ko_clusters=48,
            tactical_count=6,
            structural_count=4,
            top_k=2,
            reflection_count=3,
            model_type="basalt-ts-v3-solver",
            architecture="TS-LAJEPA-MoE-v3",
            schema_version=3,
        )

    def to_config_dict(self, router_load_bias: list[float] | None = None) -> dict[str, Any]:
        d = asdict(self)
        total_experts = self.tactical_count + self.structural_count
        d["router_load_bias"] = (
            [float(x) for x in router_load_bias]
            if router_load_bias is not None
            else [0.0] * total_experts
        )
        d["depth_regulator_sigma_d"] = float(self.depth_sigma_d)
        d["depth_regulator_d_cap"] = float(self.depth_d_cap)
        d["horizons"] = [1, 2, 3, 4]
        d["macro_horizons"] = [2, 3, 4]
        d["token_ranges"] = {
            "pad": [0, 0],
            "rubik": [1, 7],
            "draughts100": [8, 74],
            "chess_chess960": [75, 111],
            "env_id": [112, 119],
            "variant_id": [120, 127],
        }
        return d


def rms_norm0(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    f = x.float()
    return f * torch.rsqrt(torch.mean(f * f, dim=-1, keepdim=True) + eps)


def l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    f = x.float()
    norm = torch.clamp(torch.sqrt(torch.sum(f * f, dim=-1, keepdim=True)), min=eps)
    return f / norm


def smooth_delta_norm(delta: torch.Tensor) -> torch.Tensor:
    f = delta.float()
    return torch.sqrt(torch.mean(f * f, dim=-1) + 1e-8)


class RMSNorm(nn.Module):
    def __init__(self, dimensions: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dimensions, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = x.float()
        normed = f * torch.rsqrt(torch.mean(f * f, dim=-1, keepdim=True) + self.eps)
        return normed * self.weight


class SolverAttention(nn.Module):
    def __init__(self, dimensions: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dimensions // heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q_proj = nn.Linear(dimensions, dimensions, bias=False)
        self.k_proj = nn.Linear(dimensions, dimensions, bias=False)
        self.v_proj = nn.Linear(dimensions, dimensions, bias=False)
        self.o_proj = nn.Linear(dimensions, dimensions, bias=False)

    def forward(self, queries: torch.Tensor, keys_values: torch.Tensor) -> torch.Tensor:
        b, lq, _ = queries.shape
        lk = keys_values.shape[1]
        q = self.q_proj(queries).reshape(b, lq, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(keys_values).reshape(b, lk, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(keys_values).reshape(b, lk, self.heads, self.head_dim).transpose(1, 2)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, scale=self.scale)
        merged = attended.transpose(1, 2).reshape(b, lq, self.heads * self.head_dim)
        return self.o_proj(merged)


class SolverTransformerBlock(nn.Module):
    def __init__(self, dimensions: int, heads: int, mlp_multiplier: int = 2) -> None:
        super().__init__()
        hidden = dimensions * mlp_multiplier
        self.norm1 = RMSNorm(dimensions)
        self.attn = SolverAttention(dimensions, heads)
        self.norm2 = RMSNorm(dimensions)
        self.fc1 = nn.Linear(dimensions, hidden)
        self.fc2 = nn.Linear(hidden, dimensions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n1 = self.norm1(x)
        h = x + self.attn(n1, n1)
        return h + self.fc2(F.silu(self.fc1(self.norm2(h))))


class SolverConditionEncoder(nn.Module):
    def __init__(self, config: UnifiedSolverConfig, layers: int = 4, seed: int = 1) -> None:
        super().__init__()
        d = config.latent_dimensions
        self.token_embed = nn.Embedding(config.vocab_size, d)
        gen = torch.Generator().manual_seed(seed)
        self.pos_embed = nn.Parameter(0.5 * torch.randn(1, config.observation_length, d, generator=gen))
        self.blocks = nn.ModuleList(
            [SolverTransformerBlock(d, config.attention_heads) for _ in range(layers)]
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.token_embed(tokens.long()).float() + self.pos_embed
        for block in self.blocks:
            h = block(h)
        return rms_norm0(torch.mean(rms_norm0(h), dim=1))


class SolverGoalEncoder(nn.Module):
    def __init__(self, config: UnifiedSolverConfig, layers: int = 2, seed: int = 2) -> None:
        super().__init__()
        d = config.latent_dimensions
        self.goal_embed = nn.Embedding(config.goal_vocab_size, d)
        gen = torch.Generator().manual_seed(seed)
        self.goal_pos = nn.Parameter(0.5 * torch.randn(1, config.goal_length, d, generator=gen))
        self.blocks = nn.ModuleList(
            [SolverTransformerBlock(d, config.attention_heads) for _ in range(layers)]
        )

    def encode_goal_tokens(self, goal_tokens: torch.Tensor) -> torch.Tensor:
        h = self.goal_embed(goal_tokens.long()).float() + self.goal_pos
        for block in self.blocks:
            h = block(h)
        return h

    def goal_subgoal_sequence(self, h_goal: torch.Tensor) -> torch.Tensor:
        z0 = rms_norm0(torch.mean(h_goal, dim=1, keepdim=True))
        h_norm = rms_norm0(h_goal)
        return torch.cat([h_norm, z0], dim=1)


class SolverCrossSynthesis(nn.Module):
    VIRTUAL_COND_SLOTS = 4

    def __init__(self, config: UnifiedSolverConfig) -> None:
        super().__init__()
        d = config.latent_dimensions
        self.dimensions = d
        self.cond_expand = nn.Linear(d, self.VIRTUAL_COND_SLOTS * d)
        self.cond_norm = RMSNorm(d)
        self.goal_norm = RMSNorm(d)
        self.cond_cross = SolverAttention(d, config.attention_heads)
        self.goal_cross = SolverAttention(d, config.attention_heads)
        self.cond_mlp_norm = RMSNorm(d)
        self.cond_fc1 = nn.Linear(d, d * 2)
        self.cond_fc2 = nn.Linear(d * 2, d)
        self.goal_mlp_norm = RMSNorm(d)
        self.goal_fc1 = nn.Linear(d, d * 2)
        self.goal_fc2 = nn.Linear(d * 2, d)

    def forward(
        self, z_cond: torch.Tensor, h_sub_template: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b = z_cond.shape[0]
        d = self.dimensions
        expanded = rms_norm0(self.cond_expand(z_cond).reshape(b, self.VIRTUAL_COND_SLOTS, d))
        if h_sub_template.shape[0] == 1 and b > 1:
            h_sub = h_sub_template.expand(b, h_sub_template.shape[1], d)
        else:
            h_sub = h_sub_template
        c_att = expanded + self.cond_cross(self.cond_norm(expanded), self.goal_norm(h_sub))
        g_att = h_sub + self.goal_cross(self.goal_norm(h_sub), self.cond_norm(expanded))
        h_tilde_cond = c_att + self.cond_fc2(F.silu(self.cond_fc1(self.cond_mlp_norm(c_att))))
        h_tilde_sub = g_att + self.goal_fc2(F.silu(self.goal_fc1(self.goal_mlp_norm(g_att))))
        z_tilde_cond = rms_norm0(torch.mean(h_tilde_cond, dim=1))
        z_tilde_sub = rms_norm0(h_tilde_sub[:, -1, :])
        return z_tilde_cond, z_tilde_sub, z_tilde_sub - z_tilde_cond


class SolverInverseModel(nn.Module):
    def __init__(self, config: UnifiedSolverConfig) -> None:
        super().__init__()
        d = config.latent_dimensions
        op = config.operator_dimensions
        h_dim = max(16, op)
        self.horizon_embed = nn.Embedding(4, h_dim)
        self.fc1 = nn.Linear(2 * d + h_dim, d)
        self.fc2 = nn.Linear(d, d)
        self.fc3 = nn.Linear(d, op)

    def forward(self, z_start: torch.Tensor, z_end: torch.Tensor, horizon: int) -> torch.Tensor:
        b = z_start.shape[0]
        idx = torch.tensor([max(0, min(horizon - 1, 3))], dtype=torch.long, device=z_start.device)
        h_vec = self.horizon_embed(idx).expand(b, -1)
        joined = torch.cat([z_start, z_end, h_vec], dim=-1)
        h = F.silu(self.fc1(joined))
        return l2_normalize(self.fc3(h + F.silu(self.fc2(h))))


class SolverActionEncoder(nn.Module):
    def __init__(self, config: UnifiedSolverConfig) -> None:
        super().__init__()
        d = config.latent_dimensions
        op = config.operator_dimensions
        h_dim = max(16, op)
        self.op_dimensions = op
        self.action_embed = nn.Embedding(config.action_count, op)
        self.horizon_embed = nn.Embedding(4, h_dim)
        self.single_fc1 = nn.Linear(d + op, d)
        self.single_fc2 = nn.Linear(d, op)
        self.macro_fc1 = nn.Linear(d + op + h_dim, d)
        self.macro_fc2 = nn.Linear(d, op)

    def encode_single(self, z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        emb = self.action_embed(actions.long())
        h = F.silu(self.single_fc1(torch.cat([z, emb], dim=-1)))
        return l2_normalize(self.single_fc2(h))

    def encode_macro(self, z: torch.Tensor, action_sequence: torch.Tensor, horizon: int) -> torch.Tensor:
        b = z.shape[0]
        seq_emb = self.action_embed(action_sequence.long())
        pooled = torch.mean(seq_emb, dim=1)
        idx = torch.tensor([max(0, min(horizon - 1, 3))], dtype=torch.long, device=z.device)
        h_vec = self.horizon_embed(idx).expand(b, -1)
        h = F.silu(self.macro_fc1(torch.cat([z, pooled, h_vec], dim=-1)))
        return l2_normalize(self.macro_fc2(h))


class SolverActionClassifier(nn.Module):
    def __init__(
        self,
        config: UnifiedSolverConfig,
        initial_scale: float = 16.0,
        max_scale: float = 64.0,
        seed: int = 3,
    ) -> None:
        super().__init__()
        self.max_scale = max_scale
        gen = torch.Generator().manual_seed(seed)
        self.weights = nn.Parameter(
            0.05 * torch.randn(config.action_count, config.operator_dimensions, generator=gen)
        )
        self.log_scale = nn.Parameter(
            torch.tensor([math.log(initial_scale)], dtype=torch.float32)
        )

    @property
    def current_scale(self) -> torch.Tensor:
        return torch.clamp(torch.exp(self.log_scale), max=self.max_scale)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        w = l2_normalize(self.weights)
        cos_sim = torch.matmul(l2_normalize(u), w.transpose(-1, -2))
        return self.current_scale * cos_sim


class SolverTurnPredictor(nn.Module):
    def __init__(self, config: UnifiedSolverConfig) -> None:
        super().__init__()
        hidden = max(32, config.operator_dimensions * 2)
        self.fc1 = nn.Linear(config.latent_dimensions + config.operator_dimensions, hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def logits(self, z: torch.Tensor, u_hat: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(torch.cat([z, u_hat], dim=-1)))).squeeze(-1)

    def probabilities(self, z: torch.Tensor, u_hat: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logits(z, u_hat))


class SolverPredictor(nn.Module):
    def __init__(self, config: UnifiedSolverConfig) -> None:
        super().__init__()
        d = config.latent_dimensions
        op = config.operator_dimensions
        h_dim = max(16, op)
        self.step_fc1 = nn.Linear(d + op, d)
        self.step_fc2 = nn.Linear(d, d)
        self.macro_horizon_embed = nn.Embedding(4, h_dim)
        self.macro_fc1 = nn.Linear(d + op + h_dim, d)
        self.macro_fc2 = nn.Linear(d, d)

    def step(self, z: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        residual = self.step_fc2(F.silu(self.step_fc1(torch.cat([z, u], dim=-1))))
        return rms_norm0(z + residual)

    def macro_step(self, z: torch.Tensor, u: torch.Tensor, horizon: int) -> torch.Tensor:
        b = z.shape[0]
        idx = torch.tensor([max(0, min(horizon - 1, 3))], dtype=torch.long, device=z.device)
        h_vec = self.macro_horizon_embed(idx).expand(b, -1)
        residual = self.macro_fc2(F.silu(self.macro_fc1(torch.cat([z, u, h_vec], dim=-1))))
        return rms_norm0(z + residual)


class SolverDualLatentModel(nn.Module):
    def __init__(self, config: UnifiedSolverConfig, seed: int = 1) -> None:
        super().__init__()
        self.config = config
        self.cond_encoder = SolverConditionEncoder(config, layers=config.cond_layers, seed=seed)
        self.ema_cond_encoder = SolverConditionEncoder(config, layers=config.cond_layers, seed=seed)
        self.goal_encoder = SolverGoalEncoder(config, layers=config.goal_layers, seed=seed + 1)
        self.cross_synth = SolverCrossSynthesis(config)
        self.inverse_model = SolverInverseModel(config)
        self.action_encoder = SolverActionEncoder(config)
        self.action_classifier = SolverActionClassifier(config, seed=seed + 2)
        self.turn_predictor = SolverTurnPredictor(config)
        self.predictor = SolverPredictor(config)
        self.sync_ema_from_online()
        for p in self.ema_cond_encoder.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def sync_ema_from_online(self) -> None:
        for p_ema, p_on in zip(self.ema_cond_encoder.parameters(), self.cond_encoder.parameters()):
            p_ema.data.copy_(p_on.data)

    @torch.no_grad()
    def update_ema(self, momentum: float) -> None:
        for p_ema, p_on in zip(self.ema_cond_encoder.parameters(), self.cond_encoder.parameters()):
            p_ema.data.mul_(momentum).add_(p_on.data, alpha=1.0 - momentum)


class OnlineSphericalEMeansBank:
    def __init__(
        self,
        clusters: int,
        dimensions: int,
        total_steps: int = 1000,
        eta_max: float = 0.15,
        eta_min: float = 0.005,
        tau_soft: float = 0.1,
        dead_threshold_factor: float = 0.1,
        revival_check_interval: int = 10,
        seed: int = 1,
        device: torch.device | str = "cpu",
    ) -> None:
        self.clusters = clusters
        self.dimensions = dimensions
        self.total_steps = max(1, total_steps)
        self.eta_max = eta_max
        self.eta_min = eta_min
        self.tau_soft = tau_soft
        self.dead_threshold_factor = dead_threshold_factor
        self.revival_check_interval = revival_check_interval
        self.min_valid_norm = 1e-3 * math.sqrt(dimensions)
        self.dead_weight_cutoff = dead_threshold_factor / float(clusters)
        self.device = torch.device(device)
        self.sums = torch.zeros(clusters, dimensions, dtype=torch.float32, device=self.device)
        self.weights = torch.zeros(clusters, dtype=torch.float32, device=self.device)
        self.step = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.last_valid_centroids = torch.zeros(clusters, dimensions, dtype=torch.float32, device=self.device)
        self.is_initialized = False
        self.is_frozen = False
        self._init_buffer: list[torch.Tensor] = []
        self._revival_ticks = 0
        self._rng = torch.Generator(device="cpu").manual_seed(seed)

    def to(self, device: torch.device | str) -> "OnlineSphericalEMeansBank":
        self.device = torch.device(device)
        self.sums = self.sums.to(self.device)
        self.weights = self.weights.to(self.device)
        self.step = self.step.to(self.device)
        self.last_valid_centroids = self.last_valid_centroids.to(self.device)
        return self

    def current_eta(self) -> float:
        s = min(float(self.step.item()), float(self.total_steps))
        progress = s / float(max(1, self.total_steps))
        half_cos = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.eta_min + (self.eta_max - self.eta_min) * half_cos

    def centroids(self) -> torch.Tensor:
        norms = torch.sqrt(torch.sum(self.sums * self.sums, dim=-1, keepdim=True))
        threshold = torch.clamp(1e-6 * self.weights.unsqueeze(-1), min=1e-12)
        valid = norms > threshold
        normalized = self.sums / torch.clamp(norms, min=1e-12)
        return torch.where(valid, normalized, self.last_valid_centroids)

    @torch.no_grad()
    def assign(
        self, inputs: torch.Tensor, valid_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f = inputs.float().to(self.device)
        b = f.shape[0]
        k = self.clusters
        raw_norms = torch.sqrt(torch.sum(f * f, dim=-1, keepdim=True))
        valid = raw_norms.squeeze(-1) >= self.min_valid_norm
        if valid_mask is not None:
            valid = valid & valid_mask.bool().to(self.device)
        if not self.is_initialized or b == 0:
            uniform = torch.full((b, k), 1.0 / float(k), dtype=torch.float32, device=self.device)
            return (
                torch.zeros(b, dtype=torch.int32, device=self.device),
                uniform,
                torch.zeros(b, dtype=torch.float32, device=self.device),
            )
        unit = f / torch.clamp(raw_norms, min=1e-12)
        c = self.centroids()
        sims = torch.matmul(unit, c.transpose(-1, -2))
        hard = torch.argmax(sims, dim=-1).to(torch.int32)
        soft_valid = F.softmax(sims / self.tau_soft, dim=-1)
        uniform = torch.full((b, k), 1.0 / float(k), dtype=torch.float32, device=self.device)
        soft = torch.where(valid.unsqueeze(-1), soft_valid, uniform)
        raw_novelty = torch.clamp(1.0 - torch.max(sims, dim=-1).values, min=0.0)
        novelty = torch.where(valid, raw_novelty, torch.zeros_like(raw_novelty))
        return hard, soft, novelty

    @torch.no_grad()
    def _initialize_from_valid(self, unit: torch.Tensor, valid_mask: torch.Tensor) -> None:
        selected = unit[valid_mask]
        if selected.shape[0] == 0:
            return
        self._init_buffer.append(selected.detach())
        pooled = torch.cat(self._init_buffer, dim=0)
        if pooled.shape[0] < self.clusters:
            return
        self._init_buffer.clear()
        noise = torch.randn(pooled.shape, generator=self._rng, dtype=torch.float32).to(self.device)
        jittered = pooled + noise * (0.01 / math.sqrt(self.dimensions))
        jittered = jittered / torch.clamp(torch.sqrt((jittered * jittered).sum(dim=-1, keepdim=True)), min=1e-12)
        n = jittered.shape[0]
        first_idx = int(torch.randint(0, n, (1,), generator=self._rng).item())
        chosen = [first_idx]
        max_sim = torch.matmul(jittered, jittered[first_idx])
        for _ in range(1, self.clusters):
            next_idx = int(torch.argmin(max_sim).item())
            chosen.append(next_idx)
            sim_new = torch.matmul(jittered, jittered[next_idx])
            max_sim = torch.maximum(max_sim, sim_new)
        picked = jittered[torch.tensor(chosen, dtype=torch.long, device=self.device)]
        w0 = torch.full((self.clusters,), 1.0 / float(self.clusters), dtype=torch.float32, device=self.device)
        self.weights = w0
        self.sums = picked * w0.unsqueeze(-1)
        self.last_valid_centroids = picked
        self.is_initialized = True

    @torch.no_grad()
    def _revive_dead_clusters(self, unit: torch.Tensor, valid_mask: torch.Tensor) -> None:
        dead = torch.nonzero(self.weights < self.dead_weight_cutoff, as_tuple=False).squeeze(-1).tolist()
        if not dead:
            return
        if len(dead) == self.clusters:
            self.is_initialized = False
            self._initialize_from_valid(unit, valid_mask)
            return
        alive_sorted = sorted(
            [i for i in range(self.clusters) if self.weights[i].item() >= self.dead_weight_cutoff],
            key=lambda idx: self.weights[idx].item(),
            reverse=True,
        )
        if not alive_sorted:
            return
        c = self.centroids().clone()
        w = self.weights.clone()
        sigma = 0.01 / math.sqrt(max(1, self.dimensions))
        for slot, dead_idx in enumerate(dead):
            donor_idx = alive_sorted[slot % len(alive_sorted)]
            c_donor = c[donor_idx]
            noise = (
                (torch.rand(self.dimensions, generator=self._rng, dtype=torch.float32) * 2.0 - 1.0)
                * (sigma * math.sqrt(3.0))
            ).to(self.device)
            ortho = noise - torch.dot(noise, c_donor) * c_donor
            plus = l2_normalize((c_donor + ortho).unsqueeze(0)).squeeze(0)
            minus = l2_normalize((c_donor - ortho).unsqueeze(0)).squeeze(0)
            c[dead_idx] = plus
            c[donor_idx] = minus
            half_w = 0.5 * (w[donor_idx] + w[dead_idx])
            w[dead_idx] = half_w
            w[donor_idx] = half_w
        self.weights = w
        self.sums = c * w.unsqueeze(-1)
        self.last_valid_centroids = c

    @torch.no_grad()
    def update(self, inputs: torch.Tensor, valid_mask: torch.Tensor | None = None) -> None:
        if self.is_frozen:
            return
        f = inputs.float().to(self.device)
        if f.ndim != 2 or f.shape[0] == 0:
            return
        norms = torch.sqrt(torch.sum(f * f, dim=-1, keepdim=True))
        valid = norms.squeeze(-1) >= self.min_valid_norm
        if valid_mask is not None:
            valid = valid & valid_mask.bool().to(self.device)
        unit = f / torch.clamp(norms, min=1e-12)
        if not self.is_initialized:
            self._initialize_from_valid(unit, valid)
            if not self.is_initialized:
                return
        valid_float = valid.float()
        b_valid = valid_float.sum()
        if b_valid.item() <= 0:
            return
        current_c = self.centroids()
        sims = torch.matmul(unit, current_c.transpose(-1, -2))
        hard = torch.argmax(sims, dim=-1)
        one_hot = F.one_hot(hard, num_classes=self.clusters).float()
        masked_assign = one_hot * valid_float.unsqueeze(-1)
        counts = masked_assign.sum(dim=0)
        eta = self.current_eta()
        keep = 1.0 - eta
        inv_valid = 1.0 / max(1.0, float(b_valid.item()))
        next_w = keep * self.weights + eta * (counts * inv_valid)
        raw_s = keep * self.sums + eta * (torch.matmul(masked_assign.transpose(0, 1), unit) * inv_valid)
        s_norm = torch.sqrt(torch.sum(raw_s * raw_s, dim=-1, keepdim=True))
        safe_thresh = torch.clamp(1e-6 * next_w.unsqueeze(-1), min=1e-12)
        valid_c = s_norm > safe_thresh
        next_c = torch.where(valid_c, raw_s / torch.clamp(s_norm, min=1e-12), current_c)
        fallback_s = torch.clamp(next_w.unsqueeze(-1), min=1e-12) * current_c
        self.sums = torch.where(valid_c, raw_s, fallback_s)
        self.weights = next_w
        self.last_valid_centroids = next_c
        self.step += 1
        self._revival_ticks += 1
        if self.revival_check_interval > 0 and self._revival_ticks % self.revival_check_interval == 0:
            self._revive_dead_clusters(unit, valid)

    def utilization(self) -> float:
        if not self.is_initialized:
            return 0.0
        alive = int((self.weights >= self.dead_weight_cutoff).sum().item())
        return float(alive) / float(max(1, self.clusters))

    def export_tensors(self, prefix: str) -> dict[str, torch.Tensor]:
        return {
            f"{prefix}.sums": self.sums.detach().cpu().contiguous(),
            f"{prefix}.weights": self.weights.detach().cpu().contiguous(),
            f"{prefix}.step": self.step.detach().cpu().contiguous(),
        }

    def load_tensors(self, tensors: dict[str, torch.Tensor], prefix: str) -> None:
        self.sums = tensors[f"{prefix}.sums"].float().to(self.device)
        self.weights = tensors[f"{prefix}.weights"].float().to(self.device)
        self.step = tensors[f"{prefix}.step"].to(torch.int64).to(self.device)
        self.is_initialized = True
        self.last_valid_centroids = self.centroids()


class TacticalExpert(nn.Module):
    def __init__(self, config: UnifiedSolverConfig) -> None:
        super().__init__()
        d = config.latent_dimensions
        hidden = max(64, d)
        self.fc1 = nn.Linear(2 * d, hidden)
        self.fc2 = nn.Linear(hidden, config.operator_dimensions)

    def forward(self, z_tilde_cond: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(torch.cat([z_tilde_cond, delta], dim=-1))))


class StructuralExpert(nn.Module):
    def __init__(self, config: UnifiedSolverConfig, tau_selector: float = 0.1) -> None:
        super().__init__()
        d = config.latent_dimensions
        op = config.operator_dimensions
        self.reflection_count = config.reflection_count
        self.latent_dimensions = d
        self.op_dimensions = op
        self.tau_selector = tau_selector
        self.selector_proj = nn.Linear(2 * d, op)
        self.reflectors = nn.ModuleList([nn.Linear(op, d) for _ in range(config.reflection_count)])
        self.out_proj = nn.Linear(d, op)

    def select_prototype(
        self, z_tilde_cond: torch.Tensor, delta: torch.Tensor, centroids: torch.Tensor
    ) -> torch.Tensor:
        q = l2_normalize(self.selector_proj(torch.cat([z_tilde_cond, delta], dim=-1)))
        c = centroids.float()
        sims = torch.matmul(q, c.transpose(-1, -2)) / self.tau_selector
        alpha = F.softmax(sims, dim=-1)
        c_soft = torch.matmul(alpha, c)
        k_star = torch.argmax(alpha, dim=-1).detach()
        c_hard = c[k_star].detach()
        return c_hard + (c_soft - c_soft.detach())

    @staticmethod
    def apply_householder_reflections(vectors: list[torch.Tensor], state: torch.Tensor) -> torch.Tensor:
        z = state.float()
        for raw_v in vectors:
            v = raw_v.float()
            v_hat = v * torch.rsqrt(torch.sum(v * v, dim=-1, keepdim=True) + 1e-6)
            dot = torch.sum(z * v_hat, dim=-1, keepdim=True)
            z = z - 2.0 * dot * v_hat
        return z

    def forward(
        self, z_tilde_cond: torch.Tensor, delta: torch.Tensor, bank_centroids: torch.Tensor
    ) -> torch.Tensor:
        c_st = self.select_prototype(z_tilde_cond, delta, bank_centroids)
        refs = [refl(c_st).float() for refl in self.reflectors]
        z_rot = self.apply_householder_reflections(refs, z_tilde_cond)
        return c_st + self.out_proj(z_rot) / math.sqrt(self.op_dimensions)


class SubgoalExpertModule(nn.Module):
    def __init__(self, config: UnifiedSolverConfig) -> None:
        super().__init__()
        d = config.latent_dimensions
        in_dim = 3 * d
        self.expert_count = 2
        self.gate = nn.Linear(in_dim, 2)
        self.alpha_heads = nn.ModuleList([nn.Linear(in_dim, 1) for _ in range(2)])
        self.delta_heads = nn.ModuleList([nn.Linear(in_dim, d) for _ in range(2)])

    def forward(self, z_cond: torch.Tensor, z_sub: torch.Tensor, z_goal_cond: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([z_cond.float(), z_sub.float(), z_goal_cond.float()], dim=-1)
        weights = F.softmax(self.gate(inp), dim=-1)
        blended_alpha = torch.zeros(z_cond.shape[0], 1, dtype=torch.float32, device=z_cond.device)
        blended_delta = torch.zeros_like(z_cond.float())
        for m in range(self.expert_count):
            wm = weights[:, m : m + 1]
            am = torch.sigmoid(self.alpha_heads[m](inp).float())
            dm = self.delta_heads[m](inp).float()
            blended_alpha = blended_alpha + wm * am
            blended_delta = blended_delta + wm * dm
        mixed = (1.0 - blended_alpha) * z_cond.float() + blended_alpha * z_goal_cond.float() + blended_delta
        return rms_norm0(mixed)


class VerifierModule(nn.Module):
    def __init__(self, config: UnifiedSolverConfig) -> None:
        super().__init__()
        d = config.latent_dimensions
        hidden = max(64, d)
        self.fc1 = nn.Linear(3 * d, hidden)
        self.val_head = nn.Linear(hidden, 1)
        self.win_head = nn.Linear(hidden, 1)
        self.loss_head = nn.Linear(hidden, 1)

    def forward(
        self, z_tilde_cond: torch.Tensor, z_tilde_sub: torch.Tensor, delta: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = F.silu(self.fc1(torch.cat([z_tilde_cond, z_tilde_sub, delta], dim=-1).float()))
        val = torch.tanh(self.val_head(h).squeeze(-1))
        d_win = F.softplus(self.win_head(h).squeeze(-1))
        d_loss = F.softplus(self.loss_head(h).squeeze(-1))
        return val, d_win, d_loss


def compute_chess_piece_count_and_bucket(
    obs_tokens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    is_chess = obs_tokens[:, 0] == 114
    board_toks = obs_tokens[:, 2:66]
    piece_count = ((board_toks >= 76) & (board_toks <= 87)).sum(dim=-1).long()
    piece_count = torch.where(is_chess, piece_count, torch.zeros_like(piece_count))
    raw_bucket = torch.clamp((piece_count - 1) // 4, min=0, max=7)
    phase_bucket = torch.where(is_chess & (piece_count > 0), raw_bucket, torch.zeros_like(raw_bucket))
    return piece_count, phase_bucket, is_chess


class PieceCountPhaseValueHead(nn.Module):
    NUM_BUCKETS = 8

    def __init__(self, in_dimensions: int, hidden_dimensions: int | None = None) -> None:
        super().__init__()
        hidden = hidden_dimensions if hidden_dimensions is not None else max(64, in_dimensions)
        self.fc1 = nn.Linear(in_dimensions, hidden)
        self.bucket_heads = nn.Linear(hidden, self.NUM_BUCKETS * 4)

    def forward(
        self,
        features: torch.Tensor,
        phase_bucket: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.silu(self.fc1(features.float()))
        all_out = self.bucket_heads(h).reshape(-1, self.NUM_BUCKETS, 4)
        idx = torch.clamp(phase_bucket.long(), min=0, max=self.NUM_BUCKETS - 1).view(-1, 1, 1).expand(-1, 1, 4)
        picked = torch.gather(all_out, dim=1, index=idx).squeeze(1)
        return picked[:, 0], picked[:, 1:4]


def nnue_interpolated_target_and_loss(
    pred_win_prob: torch.Tensor,
    cp_eval: torch.Tensor,
    wdl_z: torch.Tensor,
    lam: float = 0.80,
    cp_scale: float = 410.0,
    gamma: float = 2.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    p_cp = torch.sigmoid(torch.clamp(cp_eval.float() / max(1.0, float(cp_scale)), min=-12.0, max=12.0))
    z = torch.clamp(wdl_z.float(), min=0.0, max=1.0)
    target_p = torch.clamp(float(lam) * p_cp + (1.0 - float(lam)) * z, min=1e-4, max=1.0 - 1e-4)
    pred_p = torch.clamp(pred_win_prob.float(), min=1e-5, max=1.0 - 1e-5)
    power_loss = torch.pow(torch.abs(pred_p - target_p) + 1e-6, float(gamma))
    bce_loss = -(target_p * torch.log(pred_p) + (1.0 - target_p) * torch.log(1.0 - pred_p))
    return target_p, power_loss, bce_loss


class CognitiveRouter(nn.Module):
    MAX_LOAD_BIAS = 0.25
    FAMILY_FLOOR = 0.05

    def __init__(self, config: UnifiedSolverConfig) -> None:
        super().__init__()
        in_dim = 3 * config.latent_dimensions + config.ks_clusters + 3
        total_ops = config.tactical_count + config.structural_count
        hidden = max(64, config.latent_dimensions)
        self.input_dimensions = in_dim
        self.tactical_count = config.tactical_count
        self.structural_count = config.structural_count
        self.expert_count = total_ops
        self.top_k = min(config.top_k, total_ops)
        self.tau_min = 0.25
        self.tau_max = 1.5
        self.bias_inside_softmax = config.bias_inside_softmax
        self.load_bias: list[float] = [0.0] * total_ops
        self.proj1 = nn.Linear(in_dim, hidden)
        self.proj2 = nn.Linear(hidden, total_ops)

    def forward(self, router_input: torch.Tensor, focus: torch.Tensor) -> dict[str, torch.Tensor]:
        x = router_input.float()
        f = torch.clamp(focus.float().reshape(-1, 1), min=0.0, max=1.0)
        tau = torch.clamp(self.tau_min + (self.tau_max - self.tau_min) * (1.0 - f), min=0.05)
        raw_logits = self.proj2(F.silu(self.proj1(x))).float()
        bias_vec = torch.tensor(self.load_bias, dtype=torch.float32, device=x.device).reshape(1, self.expert_count)
        clean_scaled = raw_logits / tau
        clean_scores = F.softmax(clean_scaled, dim=-1)
        entropy = -(clean_scores * torch.log(torch.clamp(clean_scores, min=1e-12))).sum(dim=-1)
        if self.bias_inside_softmax:
            effective_logits = clean_scaled + bias_vec
            selection_scores = F.softmax(effective_logits, dim=-1)
        else:
            effective_logits = clean_scaled
            selection_scores = clean_scores + bias_vec
        selected_indices = torch.argsort(-selection_scores, dim=-1, stable=True)[:, : self.top_k].detach()
        top_logits = torch.gather(effective_logits, dim=-1, index=selected_indices)
        mixture_weights = F.softmax(top_logits, dim=-1)
        return {
            "logits": raw_logits,
            "clean_scores": clean_scores,
            "selected_indices": selected_indices.to(torch.int32),
            "mixture_weights": mixture_weights,
            "entropy": entropy,
            "temperature": tau,
        }

    def compute_usage_fractions(self, selected_indices: torch.Tensor) -> list[float]:
        b = max(1, selected_indices.shape[0])
        counts = [0] * self.expert_count
        for idx in selected_indices.detach().cpu().reshape(-1).tolist():
            if 0 <= idx < self.expert_count:
                counts[idx] += 1
        return [c / float(b) for c in counts]

    def update_load_bias(self, usage_fractions: list[float], step_rate: float = 0.05) -> None:
        if len(usage_fractions) != self.expert_count:
            return
        self._update_family_bias(range(0, self.tactical_count), usage_fractions, step_rate)
        self._update_family_bias(range(self.tactical_count, self.expert_count), usage_fractions, step_rate)

    def _update_family_bias(self, idxs: range, usage: list[float], step_rate: float) -> None:
        idx_list = list(idxs)
        if not idx_list:
            return
        fam_mean = sum(usage[i] for i in idx_list) / float(len(idx_list))
        for i in idx_list:
            delta = (
                max(step_rate, step_rate * (fam_mean - usage[i]))
                if usage[i] < self.FAMILY_FLOOR
                else step_rate * (fam_mean - usage[i])
            )
            self.load_bias[i] += delta
        cap = self.MAX_LOAD_BIAS
        vals = [self.load_bias[i] for i in idx_list]
        lo = min(vals) - cap
        hi = max(vals) + cap
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            s = sum(max(-cap, min(cap, v - mid)) for v in vals)
            if s > 0:
                lo = mid
            else:
                hi = mid
        shift = 0.5 * (lo + hi)
        for i in idx_list:
            self.load_bias[i] = max(-cap, min(cap, self.load_bias[i] - shift))


class SolverSystemTwoModel(nn.Module):
    def __init__(self, config: UnifiedSolverConfig, seed: int = 1) -> None:
        super().__init__()
        self.config = config
        d = config.latent_dimensions
        self.phase1 = SolverDualLatentModel(config, seed=seed)
        self.router = CognitiveRouter(config)
        self.tactical_experts = nn.ModuleList(
            [TacticalExpert(config) for _ in range(config.tactical_count)]
        )
        self.structural_experts = nn.ModuleList(
            [StructuralExpert(config) for _ in range(config.structural_count)]
        )
        self.subgoal_expert = SubgoalExpertModule(config)
        self.verifier = VerifierModule(config)
        self.goal_projector = nn.Linear(d, d)

    def project_goal_to_condition_space(self, z_goal: torch.Tensor) -> torch.Tensor:
        return rms_norm0(self.goal_projector(z_goal.float()))

    @staticmethod
    def assemble_operator(
        normalized_experts: torch.Tensor,
        selected_indices: torch.Tensor,
        mixture_weights: torch.Tensor,
    ) -> torch.Tensor:
        idx_exp = selected_indices.long().detach().unsqueeze(-1).expand(-1, -1, normalized_experts.shape[-1])
        picked = torch.gather(normalized_experts, dim=1, index=idx_exp)
        raw = torch.sum(picked * mixture_weights.unsqueeze(-1), dim=1)
        raw_norm = torch.sqrt(torch.sum(raw * raw, dim=-1, keepdim=True))
        best_pos = torch.argmax(mixture_weights, dim=-1).detach().view(-1, 1, 1).expand(-1, 1, picked.shape[-1])
        best_vec = torch.gather(picked, dim=1, index=best_pos).squeeze(1)
        safe_normed = raw / torch.clamp(raw_norm, min=1e-12)
        return torch.where(raw_norm >= 1e-6, safe_normed, best_vec)

    def forward_step(
        self,
        z_cond: torch.Tensor,
        z_sub: torch.Tensor,
        z0_goal: torch.Tensor,
        motivation: torch.Tensor,
        bank_s: OnlineSphericalEMeansBank,
        bank_o: OnlineSphericalEMeansBank,
        subgoal_active: bool | None = None,
    ) -> dict[str, Any]:
        zc = z_cond.float()
        zs = z_sub.float()
        z_tilde_c, z_tilde_s, delta = self.phase1.cross_synth(zc, zs.unsqueeze(1))
        _, q_s, _ = bank_s.assign(delta.detach())
        mot = motivation.float()
        router_in = torch.cat([z_tilde_c, z_tilde_s, delta, q_s, mot], dim=-1)
        r_out = self.router(router_in, focus=mot[:, 0])
        if bank_o.is_initialized:
            bank_centroids = bank_o.centroids().detach()
        else:
            bank_centroids = l2_normalize(
                torch.ones(self.config.ko_clusters, self.config.operator_dimensions, dtype=torch.float32, device=zc.device)
            )
        norm_experts = []
        for expert in self.tactical_experts:
            norm_experts.append(l2_normalize(expert(z_tilde_c, delta)))
        for expert in self.structural_experts:
            norm_experts.append(l2_normalize(expert(z_tilde_c, delta, bank_centroids)))
        stacked = torch.stack(norm_experts, dim=1)
        o_vec = self.assemble_operator(stacked, r_out["selected_indices"], r_out["mixture_weights"])
        val, d_win, d_loss = self.verifier(z_tilde_c, z_tilde_s, delta)

        if subgoal_active is None:
            subgoal_active = bool((mot[:, 2] > 0.5).any().item())
        if subgoal_active:
            projected_goal = self.project_goal_to_condition_space(z0_goal)
            if projected_goal.shape[0] != zc.shape[0]:
                projected_goal = projected_goal.expand(zc.shape[0], zc.shape[1])
            proposed = self.subgoal_expert(zc, zs, projected_goal)
            mask_col = (mot[:, 2] > 0.5).unsqueeze(-1)
            next_sub = torch.where(mask_col, proposed, zs)
        else:
            next_sub = zs

        return {
            "z_tilde_cond": z_tilde_c,
            "z_tilde_sub": z_tilde_s,
            "delta": delta,
            "operator_vector": o_vec,
            "expert_outputs_normalized": stacked,
            "router": r_out,
            "value": val,
            "d_win": d_win,
            "d_loss": d_loss,
            "updated_subgoal": next_sub,
        }

    def decode_policy(
        self, operator_vector: torch.Tensor, legal_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw_logits = self.phase1.action_classifier(operator_vector).float()
        neg_inf = torch.tensor(float("-inf"), dtype=torch.float32, device=raw_logits.device)
        masked = torch.where(legal_mask.bool(), raw_logits, neg_inf)
        probs = F.softmax(masked, dim=-1)
        return masked, probs


class DepthRegulatorModule(nn.Module):
    DEPTH_VALUES = [1, 2, 4, 8, 16, 32]

    def __init__(
        self,
        distance_w: float = 1.2,
        focus_w: float = 0.8,
        curiosity_w: float = 0.6,
        entropy_w: float = 0.5,
        bias: float = -0.7,
        sigma_d: float = 0.68,
        d_cap: float = 32.0,
    ) -> None:
        super().__init__()
        self.sigma_d = max(0.6, min(0.75, sigma_d))
        self.d_cap = d_cap
        self.weights = nn.Parameter(
            torch.tensor([distance_w, focus_w, curiosity_w, entropy_w], dtype=torch.float32)
        )
        self.bias = nn.Parameter(torch.tensor([bias], dtype=torch.float32))

    def psi(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(torch.matmul(features.float(), self.weights.reshape(4, 1)).squeeze(-1) + self.bias)

    def log_probabilities(self, features: torch.Tensor, allowed_mask: torch.Tensor) -> torch.Tensor:
        p = self.psi(features).unsqueeze(-1)
        bins = torch.arange(6, dtype=torch.float32, device=features.device).reshape(1, 6)
        diff = bins - 5.0 * p
        logits = -(diff * diff) / (2.0 * self.sigma_d * self.sigma_d)
        neg_inf = torch.tensor(float("-inf"), dtype=torch.float32, device=features.device)
        masked = torch.where(allowed_mask.bool(), logits, neg_inf)
        safe_masked = torch.where(allowed_mask.bool(), masked, torch.full_like(masked, -1e9))
        max_l = torch.max(safe_masked, dim=-1, keepdim=True).values.detach()
        sum_exp = torch.sum(
            torch.where(allowed_mask.bool(), torch.exp(masked - max_l), torch.zeros_like(masked)),
            dim=-1,
            keepdim=True,
        )
        log_z = max_l + torch.log(torch.clamp(sum_exp, min=1e-12))
        return masked - log_z

    @torch.no_grad()
    def evaluate_single(
        self,
        d_win: float,
        d_loss: float,
        is_two_player: bool,
        focus: float,
        curiosity: float,
        normalized_entropy: float,
        allowed_bins: list[bool] | None = None,
    ) -> dict[str, Any]:
        d_eff = min(d_win, d_loss) if is_two_player else d_win
        norm_dist = min(1.0, max(0.0, d_eff / max(1.0, self.d_cap)))
        feats = torch.tensor(
            [[norm_dist, 1.0 - focus, curiosity, normalized_entropy]],
            dtype=torch.float32,
            device=self.weights.device,
        )
        if allowed_bins is None:
            allowed_bins = [True] * 6
        mask = torch.tensor([allowed_bins], dtype=torch.bool, device=self.weights.device)
        psi_val = float(self.psi(feats)[0].item())
        log_probs = self.log_probabilities(feats, mask)[0]
        probs = torch.exp(log_probs).cpu().tolist()
        chosen = max(range(6), key=lambda k: probs[k])
        return {
            "psi": psi_val,
            "probabilities": probs,
            "log_probabilities": log_probs.cpu().tolist(),
            "selected_bin": chosen,
            "selected_depth": self.DEPTH_VALUES[chosen],
        }


def collect_checkpoint_tensors(
    model: SolverSystemTwoModel,
    bank_s: OnlineSphericalEMeansBank,
    bank_o: OnlineSphericalEMeansBank,
    depth_regulator: DepthRegulatorModule,
    mu_error: float = 0.0,
    sigma_error_sq: float = 1.0,
) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        tensors[name] = param.detach().cpu().float().contiguous()
    tensors.update(bank_s.export_tensors("ema_s"))
    tensors.update(bank_o.export_tensors("ema_o"))
    tensors["depth_regulator.weights"] = depth_regulator.weights.detach().cpu().float().contiguous()
    tensors["depth_regulator.bias"] = depth_regulator.bias.detach().cpu().float().contiguous()
    tensors["stats.mu_e"] = torch.tensor([float(mu_error)], dtype=torch.float32)
    tensors["stats.sigma_e2"] = torch.tensor([float(sigma_error_sq)], dtype=torch.float32)
    return tensors


def save_checkpoint(
    output_dir: str | Path,
    model: SolverSystemTwoModel,
    bank_s: OnlineSphericalEMeansBank,
    bank_o: OnlineSphericalEMeansBank,
    depth_regulator: DepthRegulatorModule,
    mu_error: float = 0.0,
    sigma_error_sq: float = 1.0,
    extra_config: dict[str, Any] | None = None,
) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors = collect_checkpoint_tensors(
        model, bank_s, bank_o, depth_regulator, mu_error=mu_error, sigma_error_sq=sigma_error_sq
    )
    save_safetensors(tensors, str(out / "model.safetensors"))
    cfg = model.config.to_config_dict(router_load_bias=model.router.load_bias)
    if extra_config:
        cfg.update(extra_config)
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return out


def load_checkpoint(
    checkpoint_dir: str | Path, device: torch.device | str = "cpu"
) -> tuple[SolverSystemTwoModel, OnlineSphericalEMeansBank, OnlineSphericalEMeansBank, DepthRegulatorModule, dict[str, Any]]:
    ckpt = Path(checkpoint_dir)
    cfg_data = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    cfg = UnifiedSolverConfig(
        vocab_size=cfg_data["vocab_size"],
        goal_vocab_size=cfg_data["goal_vocab_size"],
        observation_length=cfg_data["observation_length"],
        goal_length=cfg_data["goal_length"],
        action_count=cfg_data["action_count"],
        latent_dimensions=cfg_data["latent_dimensions"],
        operator_dimensions=cfg_data["operator_dimensions"],
        attention_heads=cfg_data["attention_heads"],
        cond_layers=cfg_data["cond_layers"],
        goal_layers=cfg_data["goal_layers"],
        rollout_horizon=cfg_data.get("rollout_horizon", 8),
        ks_clusters=cfg_data["ks_clusters"],
        ko_clusters=cfg_data["ko_clusters"],
        tactical_count=cfg_data["tactical_count"],
        structural_count=cfg_data["structural_count"],
        top_k=cfg_data["top_k"],
        reflection_count=cfg_data.get("reflection_count", 3),
        bias_inside_softmax=cfg_data.get("bias_inside_softmax", False),
        depth_sigma_d=cfg_data.get("depth_regulator_sigma_d", 0.68),
        depth_d_cap=cfg_data.get("depth_regulator_d_cap", 32.0),
    )
    model = SolverSystemTwoModel(cfg).to(device)
    tensors = load_safetensors(str(ckpt / "model.safetensors"))
    model_sd = {k: v for k, v in tensors.items() if k in dict(model.named_parameters())}
    model.load_state_dict(model_sd, strict=True)
    if "router_load_bias" in cfg_data:
        model.router.load_bias = [float(x) for x in cfg_data["router_load_bias"]]

    bank_s = OnlineSphericalEMeansBank(cfg.ks_clusters, cfg.latent_dimensions, device=device)
    bank_s.load_tensors(tensors, "ema_s")
    bank_o = OnlineSphericalEMeansBank(cfg.ko_clusters, cfg.operator_dimensions, device=device)
    bank_o.load_tensors(tensors, "ema_o")

    depth_reg = DepthRegulatorModule(sigma_d=cfg.depth_sigma_d, d_cap=cfg.depth_d_cap).to(device)
    depth_reg.weights.data.copy_(tensors["depth_regulator.weights"].float().to(device))
    depth_reg.bias.data.copy_(tensors["depth_regulator.bias"].float().to(device))
    return model, bank_s, bank_o, depth_reg, cfg_data


def save_aux_heads(output_dir: str | Path, aux_heads: dict[str, nn.Module]) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for prefix, mod in aux_heads.items():
        if mod is None:
            continue
        for name, param in mod.named_parameters():
            tensors[f"{prefix}.{name}"] = param.detach().cpu().float().contiguous()
    path = out / "aux_heads.safetensors"
    save_safetensors(tensors, str(path))
    return path


def load_aux_heads(
    checkpoint_dir: str | Path,
    aux_heads: dict[str, nn.Module],
    device: torch.device | str = "cpu",
) -> bool:
    path = Path(checkpoint_dir) / "aux_heads.safetensors"
    if not path.exists():
        return False
    tensors = load_safetensors(str(path))
    for prefix, mod in aux_heads.items():
        if mod is None:
            continue
        p_prefix = f"{prefix}."
        sub = {
            k[len(p_prefix) :]: v.to(device=device, dtype=torch.float32)
            for k, v in tensors.items()
            if k.startswith(p_prefix)
        }
        if sub:
            mod.load_state_dict(sub, strict=False)
    return True


@torch.no_grad()
def export_parity_fixture(
    output_path: str | Path,
    model: SolverSystemTwoModel,
    bank_s: OnlineSphericalEMeansBank,
    bank_o: OnlineSphericalEMeansBank,
    depth_regulator: DepthRegulatorModule,
    obs_tokens: torch.Tensor,
    goal_tokens: torch.Tensor,
    motivation: torch.Tensor,
    legal_mask: torch.Tensor,
) -> Path:
    model.eval()
    device = next(model.parameters()).device
    obs = obs_tokens.to(device=device, dtype=torch.int32)
    goal = goal_tokens.to(device=device, dtype=torch.int32)
    mot = motivation.to(device=device, dtype=torch.float32)
    lmask = legal_mask.to(device=device, dtype=torch.bool)

    prev_precision = (
        torch.get_float32_matmul_precision()
        if hasattr(torch, "get_float32_matmul_precision")
        else None
    )
    prev_cuda_tf32 = bool(getattr(getattr(torch.backends, "cuda", None), "matmul", None) and getattr(torch.backends.cuda.matmul, "allow_tf32", False))
    prev_cudnn_tf32 = bool(getattr(getattr(torch.backends, "cudnn", None), "allow_tf32", False))
    autocast_ctx = torch.amp.autocast("cuda", enabled=False) if device.type == "cuda" else contextlib.nullcontext()
    try:
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("highest")
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends, "cudnn") and hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = False

        with torch.no_grad(), autocast_ctx:
            z_cond = model.phase1.ema_cond_encoder(obs.long())
            h_goal = model.phase1.goal_encoder.encode_goal_tokens(goal.long())
            z0_goal = rms_norm0(torch.mean(h_goal, dim=1))
            z_sub_init = model.project_goal_to_condition_space(z0_goal)
            sub_active = bool((mot[:, 2] > 0.5).any().item())
            out = model.forward_step(
                z_cond=z_cond,
                z_sub=z_sub_init,
                z0_goal=z0_goal,
                motivation=mot,
                bank_s=bank_s,
                bank_o=bank_o,
                subgoal_active=sub_active,
            )
            raw_logits = model.phase1.action_classifier(out["operator_vector"]).float()
            masked_logits, probs = model.decode_policy(out["operator_vector"], lmask)

            d_eff = out["d_win"]
            norm_dist = torch.clamp(d_eff / max(1.0, depth_regulator.d_cap), min=0.0, max=1.0)
            norm_ent = out["router"]["entropy"] / max(1e-6, math.log(max(2, model.router.expert_count)))
            depth_feats = torch.stack([norm_dist, 1.0 - mot[:, 0], mot[:, 1], norm_ent], dim=-1)
            depth_psi = depth_regulator.psi(depth_feats)
            depth_log_probs = depth_regulator.log_probabilities(
                depth_feats, torch.ones(obs.shape[0], 6, dtype=torch.bool, device=device)
            )
    finally:
        if prev_precision is not None and hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision(prev_precision)
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = prev_cuda_tf32
        if hasattr(torch.backends, "cudnn") and hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

    fixture = {
        "obs_tokens": obs.cpu().to(torch.int32).contiguous(),
        "goal_tokens": goal.cpu().to(torch.int32).contiguous(),
        "motivation": mot.cpu().to(torch.float32).contiguous(),
        "legal_mask": lmask.cpu().to(torch.bool).contiguous(),
        "expected_z_cond": z_cond.cpu().to(torch.float32).contiguous(),
        "expected_z0_goal": z0_goal.cpu().to(torch.float32).contiguous(),
        "expected_z_sub_init": z_sub_init.cpu().to(torch.float32).contiguous(),
        "expected_z_tilde_cond": out["z_tilde_cond"].cpu().to(torch.float32).contiguous(),
        "expected_z_tilde_sub": out["z_tilde_sub"].cpu().to(torch.float32).contiguous(),
        "expected_delta": out["delta"].cpu().to(torch.float32).contiguous(),
        "expected_operator_vector": out["operator_vector"].cpu().to(torch.float32).contiguous(),
        "expected_router_selected_indices": out["router"]["selected_indices"].cpu().to(torch.int32).contiguous(),
        "expected_router_mixture_weights": out["router"]["mixture_weights"].cpu().to(torch.float32).contiguous(),
        "expected_raw_logits": raw_logits.cpu().to(torch.float32).contiguous(),
        "expected_masked_logits": masked_logits.cpu().to(torch.float32).contiguous(),
        "expected_probs": probs.cpu().to(torch.float32).contiguous(),
        "expected_value": out["value"].cpu().to(torch.float32).contiguous(),
        "expected_d_win": out["d_win"].cpu().to(torch.float32).contiguous(),
        "expected_d_loss": out["d_loss"].cpu().to(torch.float32).contiguous(),
        "expected_updated_subgoal": out["updated_subgoal"].cpu().to(torch.float32).contiguous(),
        "expected_depth_psi": depth_psi.cpu().to(torch.float32).contiguous(),
        "expected_depth_log_probs": depth_log_probs.cpu().to(torch.float32).contiguous(),
    }
    fixture = {k: v.detach().clone() for k, v in fixture.items()}
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    save_safetensors(fixture, str(out_p))
    return out_p


if __name__ == "__main__":
    cfg = UnifiedSolverConfig()
    m = SolverSystemTwoModel(cfg)
    bs = OnlineSphericalEMeansBank(cfg.ks_clusters, cfg.latent_dimensions)
    bo = OnlineSphericalEMeansBank(cfg.ko_clusters, cfg.operator_dimensions)
    bs.update(torch.randn(128, cfg.latent_dimensions))
    bo.update(torch.randn(64, cfg.operator_dimensions))
    dr = DepthRegulatorModule()
    tensors = collect_checkpoint_tensors(m, bs, bo, dr)
    required = [
        "phase1.action_classifier.weights",
        "phase1.action_classifier.log_scale",
        "phase1.cond_encoder.token_embed.weight",
        "phase1.ema_cond_encoder.token_embed.weight",
        "structural_experts.0.reflectors.0.weight",
        "structural_experts.1.reflectors.2.weight",
        "ema_s.sums",
        "ema_s.weights",
        "ema_s.step",
        "ema_o.sums",
        "ema_o.weights",
        "ema_o.step",
        "depth_regulator.weights",
        "depth_regulator.bias",
    ]
    for k in required:
        assert k in tensors, f"Missing key: {k}"
    print(f"Verified {len(tensors)} tensors; action_classifier.weights={tuple(tensors['phase1.action_classifier.weights'].shape)}")

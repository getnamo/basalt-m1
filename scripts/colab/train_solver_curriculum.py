from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from envs_unified import (
    ACTION_COUNT,
    CURRICULUM_TIERS,
    GOAL_LENGTH,
    OBS_LENGTH,
    ChessEnv,
    Draughts100Env,
    RubikEnv,
    TrajectorySample,
    build_tier_trajectories,
    generate_chess_puzzle,
    generate_draughts100_puzzle,
)
from eval_metrics_10 import evaluate_checkpoint, save_eval_metrics
from plot_learning_curves import generate_plots
from solver_model import (
    DepthRegulatorModule,
    OnlineSphericalEMeansBank,
    SolverSystemTwoModel,
    UnifiedSolverConfig,
    export_parity_fixture,
    l2_normalize,
    rms_norm0,
    save_checkpoint,
    smooth_delta_norm,
)


@dataclass
class PhaseTwoSample:
    obs_tokens: list[int]
    hindsight_tokens: list[int]
    goal_tokens: list[int]
    legal_actions: list[int]
    oracle_action: int
    oracle_value: float
    oracle_distance: float
    is_two_player: bool
    is_tactical: bool


def _sample_phase1_batch(
    tier_traj_pools: dict[int, list[TrajectorySample]],
    max_tier: int,
    batch_size: int,
    horizon: int,
    rng: random.Random,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    tokens = np.zeros((batch_size, horizon + 1, OBS_LENGTH), dtype=np.int64)
    goals = np.zeros((batch_size, GOAL_LENGTH), dtype=np.int64)
    actions = np.zeros((batch_size, horizon), dtype=np.int64)
    turn_changed = np.zeros((batch_size, horizon), dtype=np.float32)
    valid_transition = np.zeros((batch_size, horizon), dtype=np.float32)
    valid_macro = np.zeros((batch_size, 3), dtype=np.float32)
    valid_terminal = np.zeros((batch_size,), dtype=np.float32)
    terminal_index = np.full((batch_size,), -1, dtype=np.int64)
    winner_to_move = np.zeros((batch_size, horizon + 1), dtype=np.float32)
    loser_to_move = np.zeros((batch_size, horizon + 1), dtype=np.float32)
    is_two_player = np.zeros((batch_size,), dtype=np.float32)

    for row in range(batch_size):
        t_idx = max_tier if (max_tier <= 1 or rng.random() < 0.70) else rng.randint(1, max_tier - 1)
        pool = tier_traj_pools[t_idx]
        decisive_idxs = [i for i, t in enumerate(pool) if t.is_decisive]
        if decisive_idxs and rng.random() < 0.25:
            traj = pool[rng.choice(decisive_idxs)]
            step_cnt = len(traj.actions)
            earliest = max(0, step_cnt - horizon)
            start = rng.randint(earliest, max(earliest, step_cnt - 1))
        else:
            traj = rng.choice(pool)
            step_cnt = len(traj.actions)
            start = rng.randint(0, max(0, step_cnt - 1))

        goals[row] = traj.goal_tokens
        is_two_player[row] = 1.0 if traj.is_two_player else 0.0
        for off in range(horizon + 1):
            idx = min(start + off, step_cnt)
            tokens[row, off] = traj.obs_seq[idx]
            if start + off <= step_cnt:
                winner_to_move[row, off] = 1.0 if traj.winner_to_move[idx] else 0.0
                loser_to_move[row, off] = 1.0 if traj.loser_to_move[idx] else 0.0
        for off in range(horizon):
            if start + off < step_cnt:
                actions[row, off] = traj.actions[start + off]
                turn_changed[row, off] = 1.0 if traj.turn_changed[start + off] else 0.0
                valid_transition[row, off] = 1.0
        for slot, m in enumerate((2, 3, 4)):
            if m <= horizon and start + m <= step_cnt:
                valid_macro[row, slot] = 1.0
        if traj.is_decisive and (step_cnt - start) <= horizon:
            valid_terminal[row] = 1.0
            terminal_index[row] = step_cnt - start

    return {
        "tokens": torch.from_numpy(tokens).to(device),
        "goals": torch.from_numpy(goals).to(device),
        "actions": torch.from_numpy(actions).to(device),
        "turn_changed": torch.from_numpy(turn_changed).to(device),
        "valid_transition": torch.from_numpy(valid_transition).to(device),
        "valid_macro": torch.from_numpy(valid_macro).to(device),
        "valid_terminal": torch.from_numpy(valid_terminal).to(device),
        "terminal_index": torch.from_numpy(terminal_index).to(device),
        "winner_to_move": torch.from_numpy(winner_to_move).to(device),
        "loser_to_move": torch.from_numpy(loser_to_move).to(device),
        "is_two_player": torch.from_numpy(is_two_player).to(device),
    }


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    w = mask.float()
    sum_w = w.sum()
    if sum_w.item() <= 0:
        return torch.zeros((), dtype=torch.float32, device=values.device)
    return (values.float() * w).sum() / torch.clamp(sum_w, min=1.0)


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


def _phase1_step(
    model: SolverSystemTwoModel,
    optimizer: torch.optim.Optimizer,
    bank_s: OnlineSphericalEMeansBank,
    bank_o: OnlineSphericalEMeansBank,
    batch: dict[str, torch.Tensor],
    rollout_horizon: int,
    tau_ema: float,
) -> dict[str, float]:
    p1 = model.phase1
    p1.train()
    tokens = batch["tokens"]
    b, t_len, l_obs = tokens.shape
    flat_tok = tokens.reshape(b * t_len, l_obs)

    use_amp = tokens.device.type == "cuda"
    with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
        with torch.no_grad():
            z_bar_flat = p1.ema_cond_encoder(flat_tok)
        z_online_flat = p1.cond_encoder(flat_tok)
        d = p1.config.latent_dimensions
        z_on_seq = z_online_flat.reshape(b, t_len, d)
        z_bar_seq = z_bar_flat.reshape(b, t_len, d)

        # Prediction loss
        z0 = z_on_seq[:, 0, :]
        u1 = p1.inverse_model(z0, z_bar_seq[:, 1, :], 1)
        pred1 = p1.predictor.step(z0, u1)
        teacher_loss = _masked_mean(((pred1 - z_bar_seq[:, 1, :]) ** 2).mean(dim=-1), batch["valid_transition"][:, 0])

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
        open_loss = open_num / torch.clamp(open_den, min=1e-6) if open_den.item() > 0 else torch.zeros_like(open_num)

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

        # VICReg
        reg_states = torch.cat([z_on_seq[:, 0, :], z_on_seq[:, 1, :]], dim=0)
        reg_loss = _vicreg_loss(reg_states, lambda_mean=25.0)

        # Prior & Action loss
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

        act_logits = p1.action_classifier(u1)
        ce = F.cross_entropy(act_logits, batch["actions"][:, 0], reduction="none")
        act_loss = _masked_mean(ce, m1_mask)

        # Turn loss (2P only)
        t_logits = p1.turn_predictor.logits(z0.detach(), u_hat1)
        same_side = 1.0 - batch["turn_changed"][:, 0]
        bce = F.binary_cross_entropy_with_logits(t_logits, same_side, reduction="none")
        rare_w = 1.0 + 25.0 * same_side
        turn_mask = batch["valid_transition"][:, 0] * batch["is_two_player"]
        turn_loss = _masked_mean(bce * rare_w, turn_mask)

        # Unified per-sample Goal loss
        h_goal = p1.goal_encoder.encode_goal_tokens(batch["goals"])
        h_sub = p1.goal_encoder.goal_subgoal_sequence(h_goal)
        _, _, delta_flat = p1.cross_synth(z_bar_flat, h_sub.repeat_interleave(t_len, dim=0))
        delta_seq = delta_flat.reshape(b, t_len, d)
        norms_mat = smooth_delta_norm(delta_seq)
        rank_diff = norms_mat[:, :-1] - norms_mat[:, 1:]

        # 1P goal loss
        m_1p = (1.0 - batch["is_two_player"]).unsqueeze(-1) * batch["valid_transition"]
        g_1p_rank = _masked_mean(torch.clamp(0.02 - rank_diff, min=0.0), m_1p)
        b_idx = torch.arange(b, device=tokens.device)
        safe_idx = torch.clamp(batch["terminal_index"], min=0)
        term_delta = delta_seq[b_idx, safe_idx]
        g_1p_term = _masked_mean((term_delta * term_delta).mean(dim=-1), batch["valid_terminal"] * (1.0 - batch["is_two_player"]))

        # 2P goal loss
        m_2p_win = (
            batch["is_two_player"].unsqueeze(-1)
            * batch["winner_to_move"][:, :-1]
            * batch["winner_to_move"][:, 1:]
            * batch["valid_transition"]
        )
        g_2p_rank = _masked_mean(torch.clamp(0.02 - rank_diff, min=0.0), m_2p_win)
        term_w = batch["winner_to_move"][b_idx, safe_idx]
        term_l = batch["loser_to_move"][b_idx, safe_idx]
        g_2p_win = _masked_mean((term_delta * term_delta).mean(dim=-1), batch["valid_terminal"] * batch["is_two_player"] * term_w)
        g_2p_lost = _masked_mean(torch.clamp(0.5 - smooth_delta_norm(term_delta), min=0.0), batch["valid_terminal"] * batch["is_two_player"] * term_l)
        goal_loss = g_1p_rank + g_1p_term + g_2p_rank + g_2p_win + g_2p_lost

        total = (
            pred_loss
            + 0.04 * reg_loss
            + 0.25 * act_loss
            + 0.5 * prior_loss
            + 0.1 * turn_loss
            + 0.5 * goal_loss
        )
    optimizer.zero_grad(set_to_none=True)
    total.backward()
    torch.nn.utils.clip_grad_norm_(p1.parameters(), 1.0)
    optimizer.step()
    p1.update_ema(tau_ema)

    with torch.no_grad():
        z0_bar = p1.ema_cond_encoder(tokens[:, 0, :])
        _, _, deltas = p1.cross_synth(z0_bar, h_sub)
        bank_s.update(deltas)
        ops = []
        masks = []
        for slot, m in enumerate((2, 3, 4)):
            if m < t_len:
                zm_bar = p1.ema_cond_encoder(tokens[:, m, :])
                ops.append(p1.inverse_model(z0_bar, zm_bar, m))
                masks.append(batch["valid_macro"][:, slot] > 0)
        if ops:
            bank_o.update(torch.cat(ops, dim=0), valid_mask=torch.cat(masks, dim=0))

    return {
        "p1_total": float(total.item()),
        "p1_pred": float(pred_loss.item()),
        "p1_act": float(act_loss.item()),
    }


def _build_tier_p2_pool(
    tier: int,
    count: int,
    rng: random.Random,
) -> list[PhaseTwoSample]:
    spec = CURRICULUM_TIERS[tier - 1]
    samples: list[PhaseTwoSample] = []
    envs = ["rubik", "draughts100", "chess", "chess960"]
    idx = 0
    while len(samples) < count:
        kind = envs[idx % len(envs)]
        idx += 1
        if kind == "chess960" and not spec.include_chess960:
            kind = "chess"
        if kind == "rubik":
            sz = rng.choice(spec.rubik_sizes)
            d = rng.randint(spec.rubik_depths[0], spec.rubik_depths[1])
            env, sol = RubikEnv.scramble(sz, d, rng)
            goal = env.encode_goal()
            # Add every step along the solution path so model learns dense 1..D distances
            cur_env = env.clone()
            for step_i, act in enumerate(sol):
                rem = len(sol) - step_i
                fut = cur_env.clone()
                fut_steps = max(1, rem // 2)
                for a in sol[step_i : step_i + fut_steps]:
                    fut.step(a)
                samples.append(
                    PhaseTwoSample(
                        obs_tokens=cur_env.encode_obs(),
                        hindsight_tokens=fut.encode_obs(),
                        goal_tokens=goal,
                        legal_actions=cur_env.legal_actions(),
                        oracle_action=act,
                        oracle_value=max(-1.0, 1.0 - 2.0 * float(rem) / 20.0),
                        oracle_distance=float(rem),
                        is_two_player=False,
                        is_tactical=False,
                    )
                )
                cur_env.step(act)
                if len(samples) >= count:
                    break
        elif kind == "draughts100":
            env, act, val, dist = generate_draughts100_puzzle(spec.draughts_pieces[0], spec.draughts_pieces[1], rng, search_depth=2)
            fut = env.clone()
            fut.step(act)
            samples.append(
                PhaseTwoSample(
                    obs_tokens=env.encode_obs(),
                    hindsight_tokens=fut.encode_obs(),
                    goal_tokens=env.encode_goal(solver_to_move=True),
                    legal_actions=env.legal_actions(),
                    oracle_action=act,
                    oracle_value=val,
                    oracle_distance=dist,
                    is_two_player=True,
                    is_tactical=env.is_tactical(act),
                )
            )
        else:
            is960 = kind == "chess960"
            env, act, val, dist = generate_chess_puzzle(is960, spec.chess_difficulty, rng)
            fut = env.clone()
            fut.step(act)
            samples.append(
                PhaseTwoSample(
                    obs_tokens=env.encode_obs(),
                    hindsight_tokens=fut.encode_obs(),
                    goal_tokens=env.encode_goal(solver_to_move=True),
                    legal_actions=env.legal_actions(),
                    oracle_action=act,
                    oracle_value=val,
                    oracle_distance=dist,
                    is_two_player=True,
                    is_tactical=env.is_tactical(act),
                )
            )
    return samples


def _phase2_step(
    model: SolverSystemTwoModel,
    optimizer: torch.optim.Optimizer,
    bank_s: OnlineSphericalEMeansBank,
    bank_o: OnlineSphericalEMeansBank,
    tier_p2_pools: dict[int, list[PhaseTwoSample]],
    max_tier: int,
    batch_size: int,
    rng: random.Random,
    device: torch.device,
) -> dict[str, float]:
    chosen: list[PhaseTwoSample] = []
    for _ in range(batch_size):
        t_idx = max_tier if (max_tier <= 1 or rng.random() < 0.70) else rng.randint(1, max_tier - 1)
        chosen.append(rng.choice(tier_p2_pools[t_idx]))
    obs_t = torch.tensor([s.obs_tokens for s in chosen], dtype=torch.long, device=device)
    hs_t = torch.tensor([s.hindsight_tokens for s in chosen], dtype=torch.long, device=device)
    goal_t = torch.tensor([s.goal_tokens for s in chosen], dtype=torch.long, device=device)
    t_val = torch.tensor([s.oracle_value for s in chosen], dtype=torch.float32, device=device)
    t_dwin = torch.tensor([s.oracle_distance for s in chosen], dtype=torch.float32, device=device)
    t_dloss = torch.tensor(
        [max(1.0, 32.0 - s.oracle_distance) if s.oracle_value > 0 else max(1.0, s.oracle_distance) for s in chosen],
        dtype=torch.float32,
        device=device,
    )
    is_2p = torch.tensor([1.0 if s.is_two_player else 0.0 for s in chosen], dtype=torch.float32, device=device)
    is_tac = torch.tensor([1.0 if s.is_tactical else 0.0 for s in chosen], dtype=torch.float32, device=device)

    legal_mask = torch.zeros(batch_size, ACTION_COUNT, dtype=torch.bool, device=device)
    pi_targets = torch.zeros(batch_size, ACTION_COUNT, dtype=torch.float32, device=device)
    for row, s in enumerate(chosen):
        if s.legal_actions:
            legal_mask[row, s.legal_actions] = True
            legal_mask[row, s.oracle_action] = True
            n_leg = len(s.legal_actions)
            if n_leg > 1:
                pi_targets[row, s.legal_actions] = 0.05 / float(n_leg - 1)
            pi_targets[row, s.oracle_action] = 0.95
        else:
            legal_mask[row] = True
            pi_targets[row, s.oracle_action] = 1.0

    hs_active = torch.tensor([rng.random() < 0.5 for _ in range(batch_size)], dtype=torch.bool, device=device)
    shift_mask = torch.tensor([1.0 if rng.random() < 0.4 else 0.0 for _ in range(batch_size)], dtype=torch.float32, device=device)
    focus_col = torch.tensor([rng.uniform(0.25, 0.9) for _ in range(batch_size)], dtype=torch.float32, device=device)
    cur_col = torch.tensor([rng.uniform(0.0, 0.5) for _ in range(batch_size)], dtype=torch.float32, device=device)
    mot = torch.stack([focus_col, cur_col, shift_mask], dim=-1)

    model.train()
    use_amp = device.type == "cuda"
    with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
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

    v_loss = ((out["value"].float() - t_val) ** 2).mean()
    w_loss = F.huber_loss(out["d_win"].float(), t_dwin, delta=1.0)
    l_loss = _masked_mean(F.huber_loss(out["d_loss"].float(), t_dloss, reduction="none", delta=1.0), is_2p)
    d_loss = w_loss + l_loss

    safe_logits = torch.where(legal_mask, masked_logits.float(), torch.full_like(masked_logits, -1e9, dtype=torch.float32))
    log_probs = F.log_softmax(safe_logits, dim=-1)
    pi_loss = -(pi_targets * torch.where(legal_mask, log_probs, torch.zeros_like(log_probs))).sum(dim=-1).mean()

    sub_cos = 1.0 - (l2_normalize(out["updated_subgoal"]) * l2_normalize(z_future)).sum(dim=-1)
    sub_loss = (sub_cos * shift_mask).sum() / torch.clamp(shift_mask.sum(), min=1.0)

    tac_prob = torch.clamp(out["router"]["clean_scores"][:, : model.router.tactical_count].sum(dim=-1).float(), min=1e-5, max=1.0 - 1e-5)
    route_aux = -(is_tac * torch.log(tac_prob) + (1.0 - is_tac) * torch.log(1.0 - tac_prob)).mean()

    total = v_loss + 0.5 * d_loss + 1.5 * pi_loss + 0.5 * sub_loss + 0.1 * route_aux

    optimizer.zero_grad(set_to_none=True)
    total.backward()
    torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad],
        1.0,
    )
    optimizer.step()
    model.phase1.update_ema(0.95)

    with torch.no_grad():
        usage = model.router.compute_usage_fractions(out["router"]["selected_indices"])
        model.router.update_load_bias(usage, step_rate=0.05)

    return {
        "p2_total": float(total.item()),
        "p2_val": float(v_loss.item()),
        "p2_dist": float(d_loss.item()),
        "p2_pi": float(pi_loss.item()),
        "p2_sub": float(sub_loss.item()),
    }


def _phase3_depth_step(
    depth_reg: DepthRegulatorModule,
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    rng: random.Random,
    device: torch.device,
) -> float:
    depth_reg.train()
    dists = torch.tensor([rng.uniform(1.0, 16.0) for _ in range(batch_size)], dtype=torch.float32, device=device)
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
    return float(loss.item())


def _set_phase_requires_grad(model: SolverSystemTwoModel, phase: int) -> None:
    if phase == 1:
        for name, p in model.named_parameters():
            if name.startswith("phase1.") and not name.startswith("phase1.ema_cond_encoder."):
                p.requires_grad_(True)
            else:
                p.requires_grad_(False)
    else:
        for name, p in model.named_parameters():
            if name.startswith("phase1.ema_cond_encoder."):
                p.requires_grad_(False)
            elif name.startswith("phase1."):
                p.requires_grad_(
                    name.startswith("phase1.cross_synth.")
                    or name.startswith("phase1.action_classifier.")
                    or name.startswith("phase1.cond_encoder.")
                )
            else:
                p.requires_grad_(True)


def _write_readme(output_dir: Path, history: list[dict[str, Any]], accelerator: str) -> None:
    last = history[-1]
    ov = last["overall"]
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
        "# goodmai/basalt-ts-v2-solver",
        "",
        "Unified TS-LAJEPA-MoE v2 solver trained across a 12-checkpoint curriculum (`ckpt-01`..`ckpt-12`) with 70/30 anti-forgetting replay on:",
        "- **Rubik 2x2..5x5**",
        "- **Draughts100 (10x10 FMJD)**",
        "- **Fast Chess (8x8 Rapid) & Chess960 (Scharnagl 0..959)**",
        "",
        f"Trained on Google Colab (`{accelerator}`).",
        "",
        "## Final Checkpoint (`ckpt-12`) Summary",
        "",
        f"- **Solve Rate**: {ov['solve_rate'] * 100:.1f}%",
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
        "![Learning Curves](learning_curves.png)",
        "",
        "![Checkpoint Matrix](checkpoint_matrix.png)",
        "",
    ]
    (output_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def _build_parity_batch(device: torch.device, seed: int = 777) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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


def train_curriculum(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    accelerator = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[ts12] Device={device} Accelerator={accelerator}", flush=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)

    cfg = UnifiedSolverConfig()
    model = SolverSystemTwoModel(cfg, seed=args.seed).to(device)
    total_p1_steps = 12 * args.p1_steps
    bank_s = OnlineSphericalEMeansBank(
        cfg.ks_clusters, cfg.latent_dimensions, total_steps=total_p1_steps, seed=args.seed, device=device
    )
    bank_o = OnlineSphericalEMeansBank(
        cfg.ko_clusters, cfg.operator_dimensions, total_steps=total_p1_steps, seed=args.seed + 1, device=device
    )
    depth_reg = DepthRegulatorModule(sigma_d=cfg.depth_sigma_d, d_cap=cfg.depth_d_cap).to(device)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    hf_api = None
    if args.push_hf:
        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN") or None
        hf_api = HfApi(token=token)
        hf_api.create_repo(repo_id=args.hf_repo, repo_type="model", exist_ok=True)
        print(f"[ts12] Authenticated HF repo: {args.hf_repo}", flush=True)

    history: list[dict[str, Any]] = []
    tier_traj_pools: dict[int, list[TrajectorySample]] = {}
    tier_p2_pools: dict[int, list[PhaseTwoSample]] = {}
    global_step = 0
    t_run_start = time.perf_counter()

    for ckpt_idx in range(1, 13):
        t_ckpt0 = time.perf_counter()
        tier_spec = CURRICULUM_TIERS[ckpt_idx - 1]
        print(f"\n=== Checkpoint {tier_spec.name} (tier={ckpt_idx}/12, diff={tier_spec.difficulty_label}) ===", flush=True)

        tier_traj_pools[ckpt_idx] = build_tier_trajectories(
            tier=ckpt_idx, count=args.pool_trajs, rng=rng, horizon=cfg.rollout_horizon
        )
        tier_p2_pools[ckpt_idx] = _build_tier_p2_pool(
            tier=ckpt_idx, count=args.p2_pool_size, rng=rng
        )

        # Phase 1: Dual-Latent JEPA + Action Head + E-Means Banks
        _set_phase_requires_grad(model, phase=1)
        lr1 = args.lr * (0.88 ** ((ckpt_idx - 1) // 3))
        opt1 = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr1, weight_decay=1e-4)
        p1_losses: list[dict[str, float]] = []
        for s in range(args.p1_steps):
            global_step += 1
            prog = min(1.0, float(global_step) / float(max(1, total_p1_steps)))
            tau_ema = 0.90 + 0.095 * 0.5 * (1.0 - math.cos(math.pi * prog))
            b_data = _sample_phase1_batch(tier_traj_pools, ckpt_idx, args.batch_size, cfg.rollout_horizon, rng, device)
            rep = _phase1_step(model, opt1, bank_s, bank_o, b_data, cfg.rollout_horizon, tau_ema)
            if ckpt_idx == 1 and s == 20:
                model.phase1.sync_ema_from_online()
            p1_losses.append(rep)

        # Phase 2: MoE Router + Experts + CrossSynth + Verifier + Subgoal + Action Head + Cond Encoder
        _set_phase_requires_grad(model, phase=2)
        lr2 = args.lr * (0.90 ** ((ckpt_idx - 1) // 3))
        enc_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("phase1.cond_encoder.")]
        other_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("phase1.cond_encoder.")]
        opt2 = torch.optim.AdamW(
            [{"params": other_params, "lr": lr2}, {"params": enc_params, "lr": lr2 * 0.25}],
            weight_decay=1e-4,
        )
        p2_losses: list[dict[str, float]] = []
        for _ in range(args.p2_steps):
            global_step += 1
            rep2 = _phase2_step(model, opt2, bank_s, bank_o, tier_p2_pools, ckpt_idx, args.batch_size, rng, device)
            p2_losses.append(rep2)

        # Phase 3: DepthRegulator calibration
        opt3 = torch.optim.AdamW(depth_reg.parameters(), lr=1e-2)
        p3_losses: list[float] = []
        for _ in range(args.p3_steps):
            p3_losses.append(_phase3_depth_step(depth_reg, opt3, args.batch_size, rng, device))

        mean_losses = {
            "p1_total": float(np.mean([x["p1_total"] for x in p1_losses])),
            "p1_pred": float(np.mean([x["p1_pred"] for x in p1_losses])),
            "p1_act": float(np.mean([x["p1_act"] for x in p1_losses])),
            "p2_total": float(np.mean([x["p2_total"] for x in p2_losses])),
            "p2_val": float(np.mean([x["p2_val"] for x in p2_losses])),
            "p2_dist": float(np.mean([x["p2_dist"] for x in p2_losses])),
            "p2_pi": float(np.mean([x["p2_pi"] for x in p2_losses])),
            "p2_sub": float(np.mean([x["p2_sub"] for x in p2_losses])),
            "p3_depth": float(np.mean(p3_losses)),
        }

        eval_res = evaluate_checkpoint(
            model=model,
            bank_s=bank_s,
            bank_o=bank_o,
            depth_reg=depth_reg,
            checkpoint_index=ckpt_idx,
            eval_episodes_per_env=args.eval_episodes,
            seed=args.seed + 5000,
            trajectories_for_drift=tier_traj_pools[ckpt_idx],
        )
        eval_res["global_step"] = global_step
        eval_res["elapsed_seconds"] = round(time.perf_counter() - t_run_start, 2)
        eval_res["ckpt_seconds"] = round(time.perf_counter() - t_ckpt0, 2)
        eval_res["accelerator"] = accelerator
        eval_res["training_losses"] = mean_losses

        history.append(eval_res)
        ckpt_payload = dict(eval_res)
        ckpt_payload["history"] = history

        ckpt_dir = out_dir / tier_spec.name
        save_checkpoint(
            ckpt_dir,
            model,
            bank_s,
            bank_o,
            depth_reg,
            extra_config={"checkpoint": tier_spec.name, "checkpoint_index": ckpt_idx},
        )
        save_eval_metrics(ckpt_dir / "eval_metrics.json", ckpt_payload)

        # Root artifacts updated continuously
        save_checkpoint(
            out_dir,
            model,
            bank_s,
            bank_o,
            depth_reg,
            extra_config={"checkpoint": tier_spec.name, "checkpoint_index": ckpt_idx},
        )
        save_eval_metrics(out_dir / "eval_metrics.json", ckpt_payload)
        lc_path, cm_path = generate_plots(history, out_dir)
        _write_readme(out_dir, history, accelerator)

        ov = eval_res["overall"]
        print(
            f"[{tier_spec.name}] solve={ov['solve_rate']*100:.1f}% "
            f"(rubik={eval_res['by_env']['rubik']['solve_rate']*100:.1f}%, "
            f"draughts={eval_res['by_env']['draughts100']['solve_rate']*100:.1f}%, "
            f"chess={eval_res['by_env']['chess']['solve_rate']*100:.1f}%, "
            f"c960={eval_res['by_env']['chess960']['solve_rate']*100:.1f}%) | "
            f"speed={ov['avg_ms_per_episode']:.1f}ms/ep ({ov['solutions_per_second']:.2f} sol/s) | "
            f"mae={ov['verifier_distance_mae']:.2f} brier={ov['verifier_value_brier']:.3f} "
            f"kl={ov['search_policy_gain_kl']:.3f} drift={ov['latent_tree_drift_ratio']:.3f} "
            f"moe_gap={ov['moe_family_specialization_gap']:.3f} d_corr={ov['depth_difficulty_correlation']:.3f}",
            flush=True,
        )

        if hf_api is not None:
            hf_api.upload_folder(
                folder_path=str(ckpt_dir),
                path_in_repo=tier_spec.name,
                repo_id=args.hf_repo,
                repo_type="model",
                commit_message=f"Add {tier_spec.name} weights and eval_metrics.json",
            )

    # Export deterministic parity fixture from final ckpt-12 model
    obs_p, goal_p, mot_p, mask_p = _build_parity_batch(device)
    parity_path = export_parity_fixture(
        out_dir / "parity_fixture.safetensors",
        model,
        bank_s,
        bank_o,
        depth_reg,
        obs_p,
        goal_p,
        mot_p,
        mask_p,
    )
    print(f"[ts12] Exported parity fixture: {parity_path}", flush=True)

    if hf_api is not None:
        for fname in [
            "model.safetensors",
            "config.json",
            "eval_metrics.json",
            "parity_fixture.safetensors",
            "learning_curves.png",
            "checkpoint_matrix.png",
            "README.md",
        ]:
            hf_api.upload_file(
                path_or_fileobj=str(out_dir / fname),
                path_in_repo=fname,
                repo_id=args.hf_repo,
                repo_type="model",
                commit_message=f"Update root {fname} from final ckpt-12",
            )
        print(f"[ts12] Uploaded all 12 checkpoints and root artifacts to https://huggingface.co/{args.hf_repo}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="TS-12 12-Checkpoint Curriculum Trainer")
    parser.add_argument("--output-dir", default="/content/basalt_ts12_out")
    parser.add_argument("--hf-repo", default="goodmai/basalt-ts-v2-solver")
    parser.add_argument("--push-hf", action="store_true")
    parser.add_argument("--p1-steps", type=int, default=120)
    parser.add_argument("--p2-steps", type=int, default=120)
    parser.add_argument("--p3-steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--pool-trajs", type=int, default=320)
    parser.add_argument("--p2-pool-size", type=int, default=640)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_curriculum(args)


if __name__ == "__main__":
    main()

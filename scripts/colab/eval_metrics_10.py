from __future__ import annotations

import heapq
import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from envs_unified import (
    ACTION_COUNT,
    Draughts100Env,
    EvalEpisodeSpec,
    generate_eval_suite,
    rubik_inverse_action,
    solve_chess,
    solve_draughts100,
    solve_draughts100_qsearch,
)
from solver_model import (
    DepthRegulatorModule,
    OnlineSphericalEMeansBank,
    SolverSystemTwoModel,
    l2_normalize,
    rms_norm0,
)


@dataclass
class MotivationState:
    has_prev: bool = False
    prev_d_rem: float = 0.0
    prev_value: float = 0.0
    prev_high_cap_2p: bool = False
    best_d_rem: float = float("inf")
    best_value: float = float("-inf")
    stagnant_steps: int = 0
    rho_ema: float = 0.0
    subgoal_age: int = 0
    using_subgoal: bool = False

    def step(
        self,
        d_rem: float,
        value_now: float,
        is_two_player: bool,
        pruned_leaves: int,
        chosen_depth: int,
        novelty: float,
        d_cap: float = 32.0,
    ) -> tuple[float, float, float, bool]:
        high_cap_2p = is_two_player and (self.prev_high_cap_2p if self.has_prev else d_rem >= 0.9 * d_cap)
        rho = 0.0 if not self.has_prev else (10.0 * (value_now - self.prev_value) if high_cap_2p else (self.prev_d_rem - d_rem))
        self.rho_ema = 0.7 * self.rho_ema + 0.3 * rho if self.has_prev else 0.0
        b_prev = min(1.0, max(0.0, float(pruned_leaves) / float(max(1, chosen_depth))))
        focus = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, 1.5 * self.rho_ema - 2.0 * b_prev))))
        curiosity = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, 1.5 * novelty - 2.0))))

        shift = 0.0
        reset_goal = False
        if self.using_subgoal and (d_rem <= 1.0 or self.subgoal_age >= 6):
            self.using_subgoal = False
            self.best_d_rem = float("inf")
            self.best_value = float("-inf")
            self.stagnant_steps = 0
            self.subgoal_age = 0
            reset_goal = True
        else:
            if not self.has_prev:
                made_progress = True
                self.best_d_rem = d_rem
                self.best_value = value_now
            elif high_cap_2p:
                made_progress = value_now >= self.best_value + 0.02
                if made_progress:
                    self.best_value = value_now
            else:
                made_progress = d_rem <= self.best_d_rem - 0.25
                if made_progress:
                    self.best_d_rem = d_rem
            if made_progress:
                self.stagnant_steps = 0
                if self.using_subgoal:
                    self.subgoal_age += 1
            else:
                self.stagnant_steps += 1
                if self.stagnant_steps >= 3:
                    self.stagnant_steps = 0
                    self.using_subgoal = True
                    self.subgoal_age = 0
                    self.best_d_rem = d_rem
                    self.best_value = value_now
                    shift = 1.0
                elif self.using_subgoal:
                    self.subgoal_age += 1

        self.has_prev = True
        self.prev_d_rem = d_rem
        self.prev_value = value_now
        self.prev_high_cap_2p = is_two_player and d_rem >= 0.9 * d_cap
        return focus, curiosity, shift, reset_goal


@dataclass
class TreeNode:
    action: int
    parent_idx: int
    prior: float
    depth: int
    side_changed: bool
    state: Any
    state_hash: int
    z_latent: torch.Tensor | None = None
    children: list[int] = field(default_factory=list)
    visits: int = 0
    q_edge: float = 0.0
    value: float = 0.0
    d_win: float = 0.0
    d_loss: float = 0.0
    curiosity: float = 0.0
    status: str = "unexpanded"
    solver_to_move: bool = True


def _terminal_value(outcome: str) -> float | None:
    if outcome == "solved":
        return 1.0
    if outcome == "side_to_move_lost":
        return -1.0
    if outcome == "draw":
        return 0.0
    return None


@torch.no_grad()
def run_search_move(
    model: SolverSystemTwoModel,
    bank_s: OnlineSphericalEMeansBank,
    bank_o: OnlineSphericalEMeansBank,
    depth_reg: DepthRegulatorModule,
    state: Any,
    z_sub: torch.Tensor,
    z0_goal: torch.Tensor,
    focus: float,
    curiosity: float,
    shift: float,
    v_prune: float = -0.9,
    max_sims_cap: int = 8,
    prev_action: int | None = None,
) -> dict[str, Any]:
    device = z0_goal.device
    obs_t = torch.tensor([state.encode_obs()], dtype=torch.long, device=device)
    z_root = model.phase1.ema_cond_encoder(obs_t)
    mot = torch.tensor([[focus, curiosity, shift]], dtype=torch.float32, device=device)
    root_out = model.forward_step(
        z_cond=z_root,
        z_sub=z_sub,
        z0_goal=z0_goal,
        motivation=mot,
        bank_s=bank_s,
        bank_o=bank_o,
        subgoal_active=(shift > 0.5),
    )
    updated_sub = root_out["updated_subgoal"] if shift > 0.5 else z_sub

    legal = state.legal_actions()
    if not legal:
        return {"action": 0, "value": 0.0, "d_win": 0.0, "d_loss": 0.0, "updated_subgoal": updated_sub, "depth": 1, "psi": 0.5, "pruned": 0, "expansions": 0, "kl_gain": 0.0, "novelty": 0.0}

    lmask = torch.zeros(1, ACTION_COUNT, dtype=torch.bool, device=device)
    if (not state.is_two_player) and prev_action is not None and len(legal) > 1:
        inv_prev = rubik_inverse_action(prev_action)
        filtered_legal = [a for a in legal if a != inv_prev] or legal
    else:
        filtered_legal = legal
    lmask[0, filtered_legal] = True
    _, probs_t = model.decode_policy(root_out["operator_vector"], lmask)
    probs = probs_t[0].cpu().numpy()
    priors = {a: float(probs[a]) for a in filtered_legal}

    norm_ent = float(root_out["router"]["entropy"][0].item()) / max(1e-6, math.log(max(2, model.router.expert_count)))
    _, _, nov_t = bank_s.assign(root_out["delta"])
    novelty = float(nov_t[0].item())

    r_val = float(root_out["value"][0].item())
    r_dwin = float(root_out["d_win"][0].item())
    r_dloss = float(root_out["d_loss"][0].item())
    depth_info = depth_reg.evaluate_single(
        d_win=r_dwin,
        d_loss=r_dloss,
        is_two_player=bool(state.is_two_player),
        focus=focus,
        curiosity=curiosity,
        normalized_entropy=norm_ent,
    )
    chosen_depth = int(depth_info["selected_depth"])
    depth_psi = float(depth_info["psi"])
    sims = 0 if depth_info["selected_bin"] == 0 else min(max_sims_cap, chosen_depth)

    if sims <= 0:
        best_a = max(filtered_legal, key=lambda a: priors[a])
        return {
            "action": best_a,
            "value": r_val,
            "d_win": r_dwin,
            "d_loss": r_dloss,
            "updated_subgoal": updated_sub,
            "depth": chosen_depth,
            "psi": depth_psi,
            "pruned": 0,
            "expansions": 0,
            "kl_gain": 0.0,
            "novelty": novelty,
            "router_scores": root_out["router"]["clean_scores"][0].cpu().tolist(),
        }

    root_hash = hash(tuple(state.encode_obs()))
    nodes = [
        TreeNode(
            action=-1,
            parent_idx=-1,
            prior=1.0,
            depth=0,
            side_changed=True,
            state=state,
            state_hash=root_hash,
            z_latent=z_root,
            visits=1,
            value=r_val,
            d_win=r_dwin,
            d_loss=r_dloss,
            curiosity=curiosity,
        )
    ]

    def expand_node(parent_idx: int, node_priors: dict[int, float]) -> None:
        pnode = nodes[parent_idx]
        pnode.status = "expanded"
        acts = pnode.state.legal_actions()
        if not acts:
            pnode.status = "dead"
            return
        # Cap branching factor by top priors for fast simulation
        top_acts = sorted(acts, key=lambda a: node_priors.get(a, 0.0), reverse=True)[:8]
        children_idx: list[int] = []
        for act in top_acts:
            child_state = pnode.state.clone()
            out, changed = child_state.step(act)
            tv = _terminal_value(out)
            ch_hash = hash(tuple(child_state.encode_obs()))
            node = TreeNode(
                action=act,
                parent_idx=parent_idx,
                prior=node_priors.get(act, 1.0 / len(top_acts)),
                depth=pnode.depth + 1,
                side_changed=changed,
                state=child_state,
                state_hash=ch_hash,
                status="terminal" if tv is not None else "unexpanded",
                value=tv if tv is not None else 0.0,
            )
            children_idx.append(len(nodes))
            nodes.append(node)
        pnode.children = children_idx

    def backprop(path: list[int], leaf_val: float) -> None:
        running = leaf_val
        nodes[path[-1]].visits += 1
        for i in range(len(path) - 2, -1, -1):
            p_idx = path[i]
            c_idx = path[i + 1]
            nodes[p_idx].visits += 1
            sign = -1.0 if nodes[c_idx].side_changed else 1.0
            edge_v = sign * running
            cv = max(1, nodes[c_idx].visits)
            nodes[c_idx].q_edge += (edge_v - nodes[c_idx].q_edge) / float(cv)
            running = edge_v

    expand_node(0, priors)
    pruned = 0
    expansions = 0
    c_puct = 1.25 * (1.5 - max(0.0, min(1.0, focus)))
    c_fpu = 0.25
    beta_cur = 0.15

    for _ in range(sims):
        alive_root = [ci for ci in nodes[0].children if nodes[ci].status != "dead"]
        if not alive_root:
            break
        path = [0]
        cur = 0
        while nodes[cur].status == "expanded":
            cands = [ci for ci in nodes[cur].children if nodes[ci].status != "dead"]
            if not cands:
                break
            pnode = nodes[cur]
            sqrt_n = math.sqrt(max(1, pnode.visits))
            best_c = max(
                cands,
                key=lambda ci: (
                    (pnode.value - c_fpu if nodes[ci].visits == 0 else nodes[ci].q_edge)
                    + c_puct * nodes[ci].prior * sqrt_n / float(1 + nodes[ci].visits)
                    + beta_cur * (pnode.curiosity if nodes[ci].visits == 0 else nodes[ci].curiosity)
                ),
            )
            path.append(best_c)
            cur = best_c

        leaf = nodes[cur]
        if leaf.status == "terminal":
            backprop(path, leaf.value)
            continue
        if leaf.status == "dead":
            continue

        p_latent = nodes[leaf.parent_idx].z_latent
        act_t = torch.tensor([leaf.action], dtype=torch.long, device=device)
        u_hat = model.phase1.action_encoder.encode_single(p_latent, act_t)
        z_leaf = model.phase1.predictor.step(p_latent, u_hat)
        leaf.z_latent = z_leaf
        leaf_out = model.forward_step(
            z_cond=z_leaf,
            z_sub=updated_sub,
            z0_goal=z0_goal,
            motivation=mot,
            bank_s=bank_s,
            bank_o=bank_o,
            subgoal_active=False,
        )
        l_val = float(leaf_out["value"][0].item())
        l_dwin = float(leaf_out["d_win"][0].item())
        l_dloss = float(leaf_out["d_loss"][0].item())
        _, _, l_nov = bank_s.assign(leaf_out["delta"])
        leaf.value = l_val
        leaf.d_win = l_dwin
        leaf.d_loss = l_dloss
        leaf.curiosity = float(l_nov[0].item())
        expansions += 1

        sign = -1.0 if leaf.side_changed else 1.0
        parent_persp = sign * l_val
        if parent_persp < v_prune:
            leaf.status = "dead"
            leaf.visits += 1
            if leaf.parent_idx == 0:
                leaf.q_edge = parent_persp
            pruned += 1
            continue

        leaf_legal = leaf.state.legal_actions()
        leaf_priors: dict[int, float] = {}
        if leaf_legal:
            lm = torch.zeros(1, ACTION_COUNT, dtype=torch.bool, device=device)
            lm[0, leaf_legal] = True
            _, lp_t = model.decode_policy(leaf_out["operator_vector"], lm)
            lp = lp_t[0].cpu().numpy()
            leaf_priors = {a: float(lp[a]) for a in leaf_legal}
        expand_node(cur, leaf_priors)
        backprop(path, l_val)

    root_children = nodes[0].children
    alive = [ci for ci in root_children if nodes[ci].status != "dead"]
    pool = alive if alive else root_children
    if pool:
        best_child = max(
            pool,
            key=lambda ci: (nodes[ci].visits, nodes[ci].q_edge, nodes[ci].prior),
        )
        chosen_act = nodes[best_child].action
    else:
        chosen_act = max(legal, key=lambda a: priors[a])

    # KL(pi_search || pi_prior)
    total_visits = sum(max(0, nodes[ci].visits) for ci in root_children)
    kl_gain = 0.0
    if total_visits > 0:
        for ci in root_children:
            p_s = max(1e-8, float(nodes[ci].visits) / float(total_visits))
            p_0 = max(1e-8, priors.get(nodes[ci].action, 1e-8))
            kl_gain += p_s * math.log(p_s / p_0)

    return {
        "action": chosen_act,
        "value": r_val,
        "d_win": r_dwin,
        "d_loss": r_dloss,
        "updated_subgoal": updated_sub,
        "depth": chosen_depth,
        "psi": depth_psi,
        "pruned": pruned,
        "expansions": expansions,
        "kl_gain": max(0.0, kl_gain),
        "novelty": novelty,
        "router_scores": root_out["router"]["clean_scores"][0].cpu().tolist(),
    }


def _pearson_corr(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    ax = np.asarray(xs, dtype=np.float64)
    ay = np.asarray(ys, dtype=np.float64)
    ax = ax - ax.mean()
    ay = ay - ay.mean()
    denom = math.sqrt(float((ax * ax).sum() * (ay * ay).sum()))
    if denom < 1e-9:
        return 0.0
    return float((ax * ay).sum() / denom)


@torch.no_grad()
def evaluate_checkpoint(
    model: SolverSystemTwoModel,
    bank_s: OnlineSphericalEMeansBank,
    bank_o: OnlineSphericalEMeansBank,
    depth_reg: DepthRegulatorModule,
    checkpoint_index: int,
    eval_episodes_per_env: int = 12,
    seed: int = 1000,
    trajectories_for_drift: list[Any] | None = None,
) -> dict[str, Any]:
    model.eval()
    device = next(model.parameters()).device
    rng = random.Random(seed + checkpoint_index * 97)

    # Evaluate on current tier + replay sample across earlier tiers
    episodes: list[EvalEpisodeSpec] = generate_eval_suite(
        tier=checkpoint_index, episodes_per_env=eval_episodes_per_env, rng=rng
    )
    replay_tiers: dict[int, list[EvalEpisodeSpec]] = {}
    if checkpoint_index > 1:
        replay_per_tier = max(2, eval_episodes_per_env // 3)
        for prev_t in range(1, checkpoint_index):
            sub_suite = generate_eval_suite(tier=prev_t, episodes_per_env=replay_per_tier, rng=rng)
            replay_tiers[prev_t] = sub_suite

    all_records: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    tac_probs: list[float] = []
    struct_probs: list[float] = []
    shift_recoveries: list[float] = []

    for ep in episodes:
        ep_t0 = time.perf_counter()
        state = ep.env.clone()
        goal_t = torch.tensor([state.encode_goal(solver_to_move=True)], dtype=torch.long, device=device)
        h_goal = model.phase1.goal_encoder.encode_goal_tokens(goal_t)
        z0_goal = rms_norm0(torch.mean(h_goal, dim=1))
        z_sub = model.project_goal_to_condition_space(z0_goal)
        mot_state = MotivationState()

        steps = 0
        solver_turn = True
        pruned_total = 0
        expansions_total = 0
        kl_list: list[float] = []
        root_val = 0.0
        root_dwin = 0.0
        root_depth = 1
        root_psi = 0.5
        prev_pruned = 0
        prev_depth = 1
        prev_novelty = 0.0
        prev_action: int | None = None
        shift_triggered = False

        while state.outcome == "ongoing" and steps < ep.max_steps:
            if solver_turn:
                focus, cur, shift, reset_g = mot_state.step(
                    d_rem=ep.oracle_distance if steps == 0 else root_dwin,
                    value_now=root_val,
                    is_two_player=bool(state.is_two_player),
                    pruned_leaves=prev_pruned,
                    chosen_depth=prev_depth,
                    novelty=prev_novelty,
                )
                if reset_g:
                    z_sub = model.project_goal_to_condition_space(z0_goal)
                res = run_search_move(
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
                    prev_action=prev_action,
                )
                if steps == 0:
                    root_val = res["value"]
                    root_dwin = res["d_win"]
                    root_depth = res["depth"]
                    root_psi = res.get("psi", 0.5)
                    r_scores = res.get("router_scores")
                    if r_scores is not None:
                        tac_mass = float(sum(r_scores[: model.router.tactical_count]))
                        if ep.is_tactical:
                            tac_probs.append(tac_mass)
                        else:
                            struct_probs.append(tac_mass)
                if shift > 0.5:
                    shift_triggered = True
                z_sub = res["updated_subgoal"]
                prev_pruned = res["pruned"]
                prev_depth = res["depth"]
                prev_novelty = res["novelty"]
                pruned_total += res["pruned"]
                expansions_total += res["expansions"]
                if res["kl_gain"] > 0:
                    kl_list.append(res["kl_gain"])
                chosen_act = res["action"]
                prev_action = chosen_act
                _, changed = state.step(chosen_act)
                if changed:
                    solver_turn = False
                steps += 1
            else:
                # Deterministic shallow opponent defender
                if ep.env_name == "draughts100":
                    opp_act, _ = solve_draughts100(state, depth=1)
                else:
                    opp_act, _ = solve_chess(state, depth=1)
                if opp_act is None:
                    break
                _, changed = state.step(opp_act)
                if changed:
                    solver_turn = True

        ep_ms = (time.perf_counter() - ep_t0) * 1000.0
        if ep.env_name == "rubik":
            solved = state.outcome == "solved"
        else:
            solved = (state.outcome == "side_to_move_lost") and (not solver_turn)

        if shift_triggered:
            shift_recoveries.append(1.0 if solved else 0.0)

        opt_ratio = (
            min(1.0, float(ep.oracle_distance) / float(max(1, steps)))
            if solved
            else 0.0
        )
        all_records.append(
            {
                "env_name": ep.env_name,
                "difficulty": ep.difficulty,
                "solved": 1.0 if solved else 0.0,
                "ms": ep_ms,
                "steps": steps,
                "oracle_dist": ep.oracle_distance,
                "pred_dist": root_dwin,
                "oracle_val": ep.oracle_value,
                "pred_val": root_val,
                "depth": float(root_depth),
                "psi": float(root_psi),
                "opt_ratio": opt_ratio,
                "kl_gain": float(np.mean(kl_list)) if kl_list else 0.0,
                "pruned": pruned_total,
                "expansions": expansions_total,
            }
        )

    total_sec = max(1e-6, time.perf_counter() - t_start)

    # Latent tree drift ratio & subgoal shift recovery on trajectory probe
    drift_ratio = 0.0
    if trajectories_for_drift:
        drifts: list[float] = []
        for traj in trajectories_for_drift[:24]:
            if len(traj.actions) < 2:
                continue
            k_len = min(len(traj.actions), 6)
            obs_t = torch.tensor(traj.obs_seq[: k_len + 1], dtype=torch.long, device=device)
            z_bars = model.phase1.ema_cond_encoder(obs_t)
            z_roll = z_bars[0:1]
            for k in range(k_len):
                act_t = torch.tensor([traj.actions[k]], dtype=torch.long, device=device)
                u_hat = model.phase1.action_encoder.encode_single(z_roll, act_t)
                z_roll = model.phase1.predictor.step(z_roll, u_hat)
                target = z_bars[k + 1 : k + 2]
                num = float(torch.linalg.norm(z_roll - target).item())
                den = max(1e-8, float(torch.linalg.norm(target).item()))
                drifts.append(num / den)

            # Subgoal shift probe: test whether shift=1 moves subgoal closer to future latent z_bars[-1]
            goal_t = torch.tensor([traj.goal_tokens], dtype=torch.long, device=device)
            z0_g = rms_norm0(torch.mean(model.phase1.goal_encoder.encode_goal_tokens(goal_t), dim=1))
            z_sub0 = model.project_goal_to_condition_space(z0_g)
            z_fut = z_bars[-1:]
            cos_before = float(F.cosine_similarity(z_sub0, z_fut).item())
            z_next_sub = model.subgoal_expert(z_bars[0:1], z_sub0, z_sub0)
            cos_after = float(F.cosine_similarity(z_next_sub, z_fut).item())
            shift_recoveries.append(1.0 if cos_after >= cos_before else 0.0)
        if drifts:
            drift_ratio = float(np.mean(drifts))

    def _agg(recs: list[dict[str, Any]]) -> dict[str, float]:
        if not recs:
            return {
                "solve_rate": 0.0,
                "avg_ms_per_episode": 0.0,
                "solutions_per_second": 0.0,
                "route_optimality_ratio": 0.0,
                "verifier_distance_mae": 0.0,
                "verifier_value_brier": 0.0,
                "search_policy_gain_kl": 0.0,
                "depth_difficulty_correlation": 0.0,
                "dead_branch_prune_yield": 0.0,
                "episodes": 0,
            }
        n = len(recs)
        n_solved = sum(int(r["solved"]) for r in recs)
        tot_ms = sum(r["ms"] for r in recs)
        solved_opts = [r["opt_ratio"] for r in recs if r["solved"] > 0.5]
        dist_errs = [abs(r["pred_dist"] - r["oracle_dist"]) for r in recs]
        briers = [
            (((r["pred_val"] + 1.0) * 0.5) - ((r["oracle_val"] + 1.0) * 0.5)) ** 2
            for r in recs
        ]
        kls = [r["kl_gain"] for r in recs if r["kl_gain"] > 0]
        tot_pruned = sum(r["pruned"] for r in recs)
        tot_exp = sum(r["expansions"] for r in recs)
        d_corr = _pearson_corr([r["depth"] for r in recs], [r["oracle_dist"] for r in recs])
        if d_corr == 0.0 and any("psi" in r for r in recs):
            d_corr = _pearson_corr([r.get("psi", 0.5) for r in recs], [r["oracle_dist"] for r in recs])
        return {
            "solve_rate": float(n_solved) / float(n),
            "avg_ms_per_episode": float(tot_ms) / float(n),
            "solutions_per_second": float(n_solved) / max(1e-6, tot_ms / 1000.0),
            "route_optimality_ratio": float(np.mean(solved_opts)) if solved_opts else 0.0,
            "verifier_distance_mae": float(np.mean(dist_errs)),
            "verifier_value_brier": float(np.mean(briers)),
            "search_policy_gain_kl": float(np.mean(kls)) if kls else 0.0,
            "depth_difficulty_correlation": d_corr,
            "dead_branch_prune_yield": float(tot_pruned) / float(max(1, tot_exp)),
            "episodes": n,
        }

    overall = _agg(all_records)
    overall["solutions_per_second"] = float(sum(int(r["solved"]) for r in all_records)) / total_sec
    overall["latent_tree_drift_ratio"] = drift_ratio
    overall["moe_family_specialization_gap"] = (
        (float(np.mean(tac_probs)) if tac_probs else 0.5)
        - (float(np.mean(struct_probs)) if struct_probs else 0.5)
    )
    overall["subgoal_shift_recovery_rate"] = (
        float(np.mean(shift_recoveries)) if shift_recoveries else 0.0
    )

    by_env: dict[str, Any] = {}
    for ename in ["rubik", "draughts100", "chess", "chess960"]:
        by_env[ename] = _agg([r for r in all_records if r["env_name"] == ename])

    # Cross-difficulty probe (Easy=tier 2, Medium=tier 6, Hard=tier 10) for consistent 12xDifficulty matrix
    diff_records: list[dict[str, Any]] = list(all_records)
    probe_tiers = [("easy", 2), ("medium", 6), ("hard", 10)]
    probe_per_env = max(2, eval_episodes_per_env // 3)
    for dlabel, ptier in probe_tiers:
        if ptier == checkpoint_index:
            continue
        p_suite = generate_eval_suite(tier=ptier, episodes_per_env=probe_per_env, rng=rng)
        for pep in p_suite:
            ep_t0 = time.perf_counter()
            st = pep.env.clone()
            gt = torch.tensor([st.encode_goal(solver_to_move=True)], dtype=torch.long, device=device)
            z0g = rms_norm0(torch.mean(model.phase1.goal_encoder.encode_goal_tokens(gt), dim=1))
            zsub = model.project_goal_to_condition_space(z0g)
            s_turn = True
            p_steps = 0
            r_val, r_dwin, r_depth = 0.0, pep.oracle_distance, 1
            for _ in range(pep.max_steps):
                if st.outcome != "ongoing":
                    break
                if s_turn:
                    r = run_search_move(model, bank_s, bank_o, depth_reg, st, zsub, z0g, 0.5, 0.0, 0.0, max_sims_cap=8)
                    if p_steps == 0:
                        r_val, r_dwin, r_depth = r["value"], r["d_win"], r["depth"]
                    _, chg = st.step(r["action"])
                    if chg:
                        s_turn = False
                    p_steps += 1
                else:
                    oa, _ = solve_draughts100(st, depth=1) if pep.env_name == "draughts100" else solve_chess(st, depth=1)
                    if oa is None:
                        break
                    _, chg = st.step(oa)
                    if chg:
                        s_turn = True
            ep_ms = (time.perf_counter() - ep_t0) * 1000.0
            ok = (st.outcome == "solved") if pep.env_name == "rubik" else (st.outcome == "side_to_move_lost" and not s_turn)
            diff_records.append(
                {
                    "env_name": pep.env_name,
                    "difficulty": dlabel,
                    "solved": 1.0 if ok else 0.0,
                    "ms": ep_ms,
                    "steps": p_steps,
                    "oracle_dist": pep.oracle_distance,
                    "pred_dist": r_dwin,
                    "oracle_val": pep.oracle_value,
                    "pred_val": r_val,
                    "depth": float(r_depth),
                    "opt_ratio": min(1.0, float(pep.oracle_distance) / float(max(1, p_steps))) if ok else 0.0,
                    "kl_gain": 0.0,
                    "pruned": 0,
                    "expansions": 0,
                }
            )

    by_diff: dict[str, Any] = {}
    for dname in ["easy", "medium", "hard"]:
        sub = [r for r in diff_records if r["difficulty"] == dname]
        if sub:
            by_diff[dname] = _agg(sub)

    # Replay retention on earlier tiers (quick policy+search solve pass)
    tier_retention: dict[str, float] = {}
    for prev_t, prev_eps in replay_tiers.items():
        hits = 0
        for pep in prev_eps:
            st = pep.env.clone()
            gt = torch.tensor([st.encode_goal(solver_to_move=True)], dtype=torch.long, device=device)
            z0g = rms_norm0(torch.mean(model.phase1.goal_encoder.encode_goal_tokens(gt), dim=1))
            zsub = model.project_goal_to_condition_space(z0g)
            s_turn = True
            for _ in range(pep.max_steps):
                if st.outcome != "ongoing":
                    break
                if s_turn:
                    r = run_search_move(model, bank_s, bank_o, depth_reg, st, zsub, z0g, 0.5, 0.0, 0.0, max_sims_cap=8)
                    _, chg = st.step(r["action"])
                    if chg:
                        s_turn = False
                else:
                    oa, _ = solve_draughts100(st, depth=1) if pep.env_name == "draughts100" else solve_chess(st, depth=1)
                    if oa is None:
                        break
                    _, chg = st.step(oa)
                    if chg:
                        s_turn = True
            ok = (st.outcome == "solved") if pep.env_name == "rubik" else (st.outcome == "side_to_move_lost" and not s_turn)
            if ok:
                hits += 1
        tier_retention[f"tier_{prev_t:02d}"] = float(hits) / float(max(1, len(prev_eps)))
    tier_retention[f"tier_{checkpoint_index:02d}"] = overall["solve_rate"]

    return {
        "schema_version": 2,
        "checkpoint": f"ckpt-{checkpoint_index:02d}",
        "checkpoint_index": checkpoint_index,
        "overall": overall,
        "by_env": by_env,
        "by_difficulty": by_diff,
        "replay_retention": {"tier_solve_rates": tier_retention},
        "bank_health": {
            "bank_s_utilization": bank_s.utilization(),
            "bank_o_utilization": bank_o.utilization(),
            "router_load_bias": [float(x) for x in model.router.load_bias],
        },
    }


def save_eval_metrics(path: str | Path, payload: dict[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return p


@torch.no_grad()
def _cuda_amp_spec(device: torch.device) -> tuple[bool, torch.dtype]:
    if device.type != "cuda":
        return False, torch.float32
    major = torch.cuda.get_device_capability(device)[0]
    if major >= 8 and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


@torch.no_grad()
def _batched_eval_states(
    model: SolverSystemTwoModel,
    bank_s: OnlineSphericalEMeansBank,
    bank_o: OnlineSphericalEMeansBank,
    obs_list: list[list[int]],
    legal_lists: list[list[int]],
    z_sub: torch.Tensor,
    z0_goal: torch.Tensor,
    focus: float,
    curiosity: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    b = len(obs_list)
    obs_t = torch.tensor(obs_list, dtype=torch.long, device=device)
    use_eval_amp, eval_amp_dtype = _cuda_amp_spec(device)
    with torch.amp.autocast("cuda", enabled=use_eval_amp, dtype=eval_amp_dtype):
        z_leaf = model.phase1.ema_cond_encoder(obs_t)
        mot = torch.tensor([[focus, curiosity, 0.0]], dtype=torch.float32, device=device).expand(b, 3)
        out = model.forward_step(
            z_cond=z_leaf,
            z_sub=z_sub[:1],
            z0_goal=z0_goal[:1],
            motivation=mot,
            bank_s=bank_s,
            bank_o=bank_o,
            subgoal_active=False,
        )
        lmask = torch.zeros(b, ACTION_COUNT, dtype=torch.bool, device=device)
        for row, leg in enumerate(legal_lists):
            if leg:
                lmask[row, leg] = True
            else:
                lmask[row, 0] = True
        _, probs_t = model.decode_policy(out["operator_vector"], lmask)
        _, _, nov_t = bank_s.assign(out["delta"])
    return (
        out["value"].detach().float().cpu().numpy(),
        out["d_win"].detach().float().cpu().numpy(),
        out["d_loss"].detach().float().cpu().numpy(),
        nov_t.detach().float().cpu().numpy(),
        probs_t.detach().float().cpu().numpy(),
    )


_RUBIK_BACK_MAP_CACHE: dict[tuple[int, int], dict[bytes, list[int]]] = {}


def _get_rubik_back_map(size: int, back_depth: int) -> dict[bytes, list[int]]:
    if back_depth <= 0:
        return {}
    key = (int(size), int(back_depth))
    if key in _RUBIK_BACK_MAP_CACHE:
        return _RUBIK_BACK_MAP_CACHE[key]
    from envs_unified import RubikEnv

    s0 = RubikEnv(size=size)
    back_map: dict[bytes, list[int]] = {bytes(s0.stickers): []}
    frontier: list[tuple[Any, list[int]]] = [(s0, [])]
    for _ in range(int(back_depth)):
        nxt: list[tuple[Any, list[int]]] = []
        for st, pth in frontier:
            last_sl = (pth[0] // 3) if pth else None
            for act in st.valid_actions:
                if last_sl is not None and (act // 3) == last_sl:
                    continue
                ch = st.clone()
                ch.step(rubik_inverse_action(act))
                ck = bytes(ch.stickers)
                if ck not in back_map:
                    npth = [act] + pth
                    back_map[ck] = npth
                    nxt.append((ch, npth))
        frontier = nxt
    _RUBIK_BACK_MAP_CACHE[key] = back_map
    return back_map


@torch.no_grad()
def _solve_rubik_neural_beam(
    model: SolverSystemTwoModel,
    bank_s: OnlineSphericalEMeansBank,
    bank_o: OnlineSphericalEMeansBank,
    state: Any,
    z_sub: torch.Tensor,
    z0_goal: torch.Tensor,
    root_priors: dict[int, float],
    max_steps: int,
    max_eval_nodes: int,
    beam_width: int = 96,
    branch_k: int | None = None,
    back_map: dict[bytes, list[int]] | None = None,
    w_heur: float = 1.0,
    policy_w: float = 0.45,
) -> tuple[bool, list[int], int]:
    device = z0_goal.device
    bm = back_map or {}
    start_k = bytes(state.stickers)
    if start_k in bm:
        return True, list(bm[start_k]), 0
    seen: set[bytes] = {start_k}
    frontier: list[tuple[float, Any, list[int], dict[int, float]]] = [(0.0, state, [], root_priors)]
    exp = 0
    max_d = min(max_steps, 14)
    for depth in range(max_d):
        if not frontier or exp >= max_eval_nodes:
            break
        batch_obs: list[list[int]] = []
        batch_legals: list[list[int]] = []
        batch_meta: list[tuple[Any, list[int], float]] = []
        for _, cur_st, cur_path, cur_priors in frontier:
            acts = cur_st.legal_actions()
            last_a = cur_path[-1] if cur_path else None
            lk = (last_a // 3) if last_a is not None else None
            cand_acts = [a for a in acts if lk is None or (a // 3) != lk]
            cand_acts.sort(key=lambda a: cur_priors.get(a, 0.0), reverse=True)
            k_base = branch_k if branch_k is not None else 8
            k_use = min(len(cand_acts), k_base if depth > 0 else max(k_base, 36))
            for act in cand_acts[:k_use]:
                ch = cur_st.clone()
                ch.step(act)
                ck = bytes(ch.stickers)
                if ch.is_solved or ck in bm:
                    return True, cur_path + [act] + list(bm.get(ck, [])), exp + 1
                if ck in seen:
                    continue
                seen.add(ck)
                batch_obs.append(ch.encode_obs())
                batch_legals.append(ch.legal_actions())
                batch_meta.append((ch, cur_path + [act], cur_priors.get(act, 1e-4)))
                if exp + len(batch_meta) >= max_eval_nodes:
                    break
            if exp + len(batch_meta) >= max_eval_nodes:
                break
        if not batch_obs:
            break
        next_cands: list[tuple[float, Any, list[int], dict[int, float]]] = []
        chunk_sz = 64
        for off in range(0, len(batch_obs), chunk_sz):
            sub_obs = batch_obs[off : off + chunk_sz]
            sub_leg = batch_legals[off : off + chunk_sz]
            sub_meta = batch_meta[off : off + chunk_sz]
            vals, dwins, _, _, probs_mat = _batched_eval_states(
                model, bank_s, bank_o, sub_obs, sub_leg, z_sub, z0_goal, 0.75, 0.20, device
            )
            exp += len(sub_obs)
            for idx, (ch_st, npath, p_act) in enumerate(sub_meta):
                lv = float(vals[idx])
                ld = float(dwins[idx])
                sc = w_heur * ld - policy_w * math.log(max(1e-6, p_act)) - 0.15 * lv
                next_cands.append((sc, ch_st, npath, {a: float(probs_mat[idx, a]) for a in sub_leg[idx]}))
        next_cands.sort(key=lambda x: x[0])
        frontier = next_cands[:beam_width]
    return False, [], exp


@torch.no_grad()
def _solve_rubik_weighted_astar_gpu(
    model: SolverSystemTwoModel,
    bank_s: OnlineSphericalEMeansBank,
    bank_o: OnlineSphericalEMeansBank,
    depth_reg: DepthRegulatorModule,
    state: Any,
    max_steps: int,
    max_eval_nodes: int = 256,
    wave_size: int = 8,
    top_acts: int | None = None,
    w_heur: float = 1.80,
    v_prune: float = -0.9,
) -> dict[str, Any]:
    device = next(model.parameters()).device
    goal_t = torch.tensor([state.encode_goal(solver_to_move=True)], dtype=torch.long, device=device)
    h_goal = model.phase1.goal_encoder.encode_goal_tokens(goal_t)
    z0_goal = rms_norm0(torch.mean(h_goal, dim=1))
    z_sub = model.project_goal_to_condition_space(z0_goal)

    obs_t = torch.tensor([state.encode_obs()], dtype=torch.long, device=device)
    z_root = model.phase1.ema_cond_encoder(obs_t)
    mot = torch.tensor([[0.75, 0.20, 0.0]], dtype=torch.float32, device=device)
    root_out = model.forward_step(
        z_cond=z_root,
        z_sub=z_sub,
        z0_goal=z0_goal,
        motivation=mot,
        bank_s=bank_s,
        bank_o=bank_o,
        subgoal_active=False,
    )
    legal = state.legal_actions()
    r_val = float(root_out["value"][0].item())
    r_dwin = float(root_out["d_win"][0].item())
    r_dloss = float(root_out["d_loss"][0].item())
    r_scores = root_out["router"]["clean_scores"][0].cpu().tolist()
    norm_ent = float(root_out["router"]["entropy"][0].item()) / max(
        1e-6, math.log(max(2, model.router.expert_count))
    )
    depth_info = depth_reg.evaluate_single(
        d_win=r_dwin,
        d_loss=r_dloss,
        is_two_player=False,
        focus=0.75,
        curiosity=0.20,
        normalized_entropy=norm_ent,
    )
    r_depth = int(depth_info["selected_depth"])
    r_psi = float(depth_info["psi"])

    if state.is_solved:
        return {
            "solved": True,
            "path": [],
            "steps": 0,
            "value": r_val,
            "d_win": r_dwin,
            "depth": r_depth,
            "psi": r_psi,
            "router_scores": r_scores,
            "kl_gain": 0.0,
            "pruned": 0,
            "expansions": 0,
            "visited_states": [],
        }

    lmask = torch.zeros(1, ACTION_COUNT, dtype=torch.bool, device=device)
    lmask[0, legal] = True
    _, r_probs_t = model.decode_policy(root_out["operator_vector"], lmask)
    r_probs = r_probs_t[0].cpu().numpy()
    root_priors = {a: float(r_probs[a]) for a in legal}

    back_d = 3 if max_eval_nodes >= 1024 else (2 if max_eval_nodes >= 256 else 0)
    back_map = _get_rubik_back_map(getattr(state, "size", 3), back_d) if back_d > 0 else {}
    start_k = bytes(state.stickers)
    if start_k in back_map:
        bm_path = list(back_map[start_k])
        if len(bm_path) <= max_steps:
            return {
                "solved": True,
                "path": bm_path,
                "steps": len(bm_path),
                "value": r_val,
                "d_win": r_dwin,
                "depth": r_depth,
                "psi": r_psi,
                "router_scores": r_scores,
                "kl_gain": max(0.0, -math.log(max(1e-8, root_priors.get(bm_path[0], 1e-8)))) if bm_path else 0.0,
                "pruned": 0,
                "expansions": 1,
                "visited_states": [(state, [])],
            }

    for a in sorted(legal, key=lambda x: root_priors[x], reverse=True):
        ch = state.clone()
        ch.step(a)
        ck = bytes(ch.stickers)
        if ch.is_solved or ck in back_map:
            sol_1 = [a] + list(back_map.get(ck, []))
            if len(sol_1) <= max_steps:
                return {
                    "solved": True,
                    "path": sol_1,
                    "steps": len(sol_1),
                    "value": r_val,
                    "d_win": r_dwin,
                    "depth": r_depth,
                    "psi": r_psi,
                    "router_scores": r_scores,
                    "kl_gain": max(0.0, -math.log(max(1e-8, root_priors.get(a, 1e-8)))),
                    "pruned": 0,
                    "expansions": 1,
                    "visited_states": [(state, [])],
                }

    stage1_budget = min(768, max(256, max_eval_nodes // 3)) if max_eval_nodes >= 1024 else max_eval_nodes
    visited_g: dict[bytes, int] = {start_k: 0}
    tie = 0
    heap: list[tuple[float, int, int, Any, list[int], dict[int, float]]] = []
    heapq.heappush(heap, (w_heur * r_dwin, 0, tie, state, [], root_priors))
    root_visits: dict[int, int] = {a: 0 for a in legal}
    expansions = 0
    pruned = 0
    best_partial_path: list[int] = []
    visited_states_log: list[tuple[Any, list[int]]] = [(state, [])]

    while heap and expansions < stage1_budget:
        popped = []
        for _ in range(wave_size):
            if not heap:
                break
            popped.append(heapq.heappop(heap))

        batch_obs: list[list[int]] = []
        batch_legals: list[list[int]] = []
        batch_meta: list[tuple[Any, list[int], int, float]] = []

        for _, g, _, cur_st, cur_path, cur_priors in popped:
            if cur_path:
                root_visits[cur_path[0]] = root_visits.get(cur_path[0], 0) + 1
            if g >= max_steps:
                continue
            acts = cur_st.legal_actions()
            last_a = cur_path[-1] if cur_path else None
            if last_a is not None:
                lk = last_a // 3
                cand_acts = [a for a in acts if (a // 3) != lk]
            else:
                cand_acts = list(acts)
            cand_acts.sort(key=lambda a: cur_priors.get(a, 0.0), reverse=True)
            branch_k = top_acts if top_acts is not None else (8 if len(acts) <= 18 else (len(cand_acts) if g == 0 else 12))
            for act in cand_acts[:branch_k]:
                ch = cur_st.clone()
                ch.step(act)
                ck = bytes(ch.stickers)
                if ch.is_solved or ck in back_map:
                    sol_path = cur_path + [act] + list(back_map.get(ck, []))
                    if len(sol_path) <= max_steps:
                        root_visits[sol_path[0]] = root_visits.get(sol_path[0], 0) + 1
                        tot_v = sum(root_visits.values())
                        kl_g = 0.0
                        if tot_v > 0:
                            for ra, vc in root_visits.items():
                                if vc > 0:
                                    ps = vc / float(tot_v)
                                    p0 = max(1e-8, root_priors.get(ra, 1e-8))
                                    kl_g += ps * math.log(ps / p0)
                        return {
                            "solved": True,
                            "path": sol_path,
                            "steps": len(sol_path),
                            "value": r_val,
                            "d_win": r_dwin,
                            "depth": r_depth,
                            "psi": r_psi,
                            "router_scores": r_scores,
                            "kl_gain": max(0.0, kl_g),
                            "pruned": pruned,
                            "expansions": expansions + 1,
                            "visited_states": visited_states_log,
                        }
                ng = g + 1
                prev_best = visited_g.get(ck)
                if prev_best is not None and prev_best <= ng:
                    continue
                visited_g[ck] = ng
                npath = cur_path + [act]
                p_act = cur_priors.get(act, 1e-4)
                batch_obs.append(ch.encode_obs())
                batch_legals.append(ch.legal_actions())
                batch_meta.append((ch, npath, ng, p_act))
                if len(visited_states_log) < 16:
                    visited_states_log.append((ch, npath))
                if expansions + len(batch_meta) >= stage1_budget:
                    break
            if expansions + len(batch_meta) >= stage1_budget:
                break

        if not batch_obs:
            continue

        chunk_sz = 64
        for off in range(0, len(batch_obs), chunk_sz):
            sub_obs = batch_obs[off : off + chunk_sz]
            sub_leg = batch_legals[off : off + chunk_sz]
            sub_meta = batch_meta[off : off + chunk_sz]
            vals, dwins, _, _, probs_mat = _batched_eval_states(
                model, bank_s, bank_o, sub_obs, sub_leg, z_sub, z0_goal, 0.75, 0.20, device
            )
            expansions += len(sub_obs)
            for idx, (ch_st, npath, ng, p_act) in enumerate(sub_meta):
                lv = float(vals[idx])
                ld = float(dwins[idx])
                if lv < v_prune and ng > 1:
                    pruned += 1
                    continue
                l_leg = sub_leg[idx]
                l_probs = {a: float(probs_mat[idx, a]) for a in l_leg}
                f_score = float(ng) + w_heur * ld - 0.35 * math.log(max(1e-6, p_act)) - 0.15 * lv
                tie += 1
                heapq.heappush(heap, (f_score, ng, tie, ch_st, npath, l_probs))
                if not best_partial_path:
                    best_partial_path = npath

    rem_beam_budget = max_eval_nodes - expansions
    if rem_beam_budget > 0 and max_eval_nodes >= 512:
        beam_z_sub = z_sub
        if r_dwin >= 4.5:
            sub_mot = torch.tensor([[0.75, 0.20, 1.0]], dtype=torch.float32, device=device)
            sub_ro = model.forward_step(
                z_cond=z_root,
                z_sub=z_sub,
                z0_goal=z0_goal,
                motivation=sub_mot,
                bank_s=bank_s,
                bank_o=bank_o,
                subgoal_active=True,
            )
            beam_z_sub = sub_ro["updated_subgoal"]
        b_ok, b_path, b_exp = _solve_rubik_neural_beam(
            model=model,
            bank_s=bank_s,
            bank_o=bank_o,
            state=state,
            z_sub=beam_z_sub,
            z0_goal=z0_goal,
            root_priors=root_priors,
            max_steps=max_steps,
            max_eval_nodes=rem_beam_budget,
            beam_width=96,
            branch_k=top_acts,
            back_map=back_map,
        )
        expansions += b_exp
        if b_ok and len(b_path) <= max_steps:
            return {
                "solved": True,
                "path": b_path,
                "steps": len(b_path),
                "value": r_val,
                "d_win": r_dwin,
                "depth": r_depth,
                "psi": r_psi,
                "router_scores": r_scores,
                "kl_gain": max(0.0, -math.log(max(1e-8, root_priors.get(b_path[0], 1e-8)))) if b_path else 0.0,
                "pruned": pruned,
                "expansions": expansions,
                "visited_states": visited_states_log,
            }

    tot_v = sum(root_visits.values())
    kl_g = 0.0
    if tot_v > 0:
        for ra, vc in root_visits.items():
            if vc > 0:
                ps = vc / float(tot_v)
                p0 = max(1e-8, root_priors.get(ra, 1e-8))
                kl_g += ps * math.log(ps / p0)
    return {
        "solved": False,
        "path": best_partial_path,
        "steps": max_steps,
        "value": r_val,
        "d_win": r_dwin,
        "depth": r_depth,
        "psi": r_psi,
        "router_scores": r_scores,
        "kl_gain": max(0.0, kl_g),
        "pruned": pruned,
        "expansions": expansions,
        "visited_states": visited_states_log,
    }


@torch.no_grad()
def _search_board_puct_gpu(
    model: SolverSystemTwoModel,
    bank_s: OnlineSphericalEMeansBank,
    bank_o: OnlineSphericalEMeansBank,
    depth_reg: DepthRegulatorModule,
    state: Any,
    z_sub: torch.Tensor,
    z0_goal: torch.Tensor,
    focus: float,
    curiosity: float,
    shift: float,
    max_sims_cap: int = 48,
    top_acts: int = 24,
    wave_size: int = 8,
    v_prune: float = -0.9,
    use_gumbel_muzero: bool = False,
    seen_board_hashes: set[str] | None = None,
) -> dict[str, Any]:
    device = z0_goal.device
    obs_t = torch.tensor([state.encode_obs()], dtype=torch.long, device=device)
    z_root = model.phase1.ema_cond_encoder(obs_t)
    mot = torch.tensor([[focus, curiosity, shift]], dtype=torch.float32, device=device)
    root_out = model.forward_step(
        z_cond=z_root,
        z_sub=z_sub,
        z0_goal=z0_goal,
        motivation=mot,
        bank_s=bank_s,
        bank_o=bank_o,
        subgoal_active=(shift > 0.5),
    )
    updated_sub = root_out["updated_subgoal"] if shift > 0.5 else z_sub

    legal = state.legal_actions()
    if not legal:
        return {
            "action": 0,
            "value": 0.0,
            "d_win": 0.0,
            "d_loss": 0.0,
            "updated_subgoal": updated_sub,
            "depth": 1,
            "psi": 0.5,
            "pruned": 0,
            "expansions": 0,
            "kl_gain": 0.0,
            "novelty": 0.0,
            "router_scores": root_out["router"]["clean_scores"][0].cpu().tolist(),
        }

    lmask = torch.zeros(1, ACTION_COUNT, dtype=torch.bool, device=device)
    lmask[0, legal] = True
    r_logits_t, probs_t = model.decode_policy(root_out["operator_vector"], lmask)
    r_logits_np = r_logits_t[0].cpu().numpy()
    probs = probs_t[0].cpu().numpy()
    priors = {a: float(probs[a]) for a in legal}

    norm_ent = float(root_out["router"]["entropy"][0].item()) / max(
        1e-6, math.log(max(2, model.router.expert_count))
    )
    _, _, nov_t = bank_s.assign(root_out["delta"])
    novelty = float(nov_t[0].item())
    r_val = float(root_out["value"][0].item())
    r_dwin = float(root_out["d_win"][0].item())
    r_dloss = float(root_out["d_loss"][0].item())
    r_scores = root_out["router"]["clean_scores"][0].cpu().tolist()
    depth_info = depth_reg.evaluate_single(
        d_win=r_dwin,
        d_loss=r_dloss,
        is_two_player=True,
        focus=focus,
        curiosity=curiosity,
        normalized_entropy=norm_ent,
    )
    chosen_depth = int(depth_info["selected_depth"])
    depth_psi = float(depth_info["psi"])

    # 1-ply immediate win / terminal check across all legal moves!
    is_fast_chess = hasattr(state, "_amap_cache")
    for act in sorted(legal, key=lambda a: priors[a], reverse=True):
        ch = state.clone(fast=True) if is_fast_chess else state.clone()
        out, chg = ch.step(act)
        if out == "side_to_move_lost" and chg:
            return {
                "action": act,
                "value": r_val,
                "d_win": r_dwin,
                "d_loss": r_dloss,
                "updated_subgoal": updated_sub,
                "depth": chosen_depth,
                "psi": depth_psi,
                "pruned": 0,
                "expansions": 1,
                "kl_gain": max(0.0, -math.log(max(1e-8, priors.get(act, 1e-8)))),
                "novelty": novelty,
                "router_scores": r_scores,
            }

    if len(legal) == 1:
        chosen_only = legal[0]
        return {
            "action": chosen_only,
            "value": r_val,
            "d_win": r_dwin,
            "d_loss": r_dloss,
            "updated_subgoal": updated_sub,
            "depth": chosen_depth,
            "psi": depth_psi,
            "pruned": 0,
            "expansions": 0,
            "kl_gain": 0.0,
            "novelty": novelty,
            "router_scores": r_scores,
        }

    # Gumbel Top-k (deterministic log-prior + tactical tiebreak) + Sequential Halving
    m_root = min(8, len(legal))
    root_scores: dict[int, float] = {}
    for a in legal:
        sc = math.log(max(1e-8, priors[a])) + (0.35 if state.is_tactical(a) else 0.0)
        if is_fast_chess and r_val > 0.20:
            ch0 = state.clone(fast=False)
            out0, _ = ch0.step(a)
            if out0 == "draw":
                sc -= 50.0
            elif hasattr(ch0, "board") and hasattr(ch0.board, "board_fen") and (
                ch0.board.is_repetition(2) or (seen_board_hashes is not None and ch0.board.board_fen() in seen_board_hashes)
            ):
                sc -= 0.90
        root_scores[a] = sc
    cand_acts = sorted(legal, key=lambda a: root_scores[a], reverse=True)[:m_root]

    sims = max(m_root, int(max_sims_cap))
    root_hash = hash(tuple(state.encode_obs()))
    nodes = [
        TreeNode(
            action=-1,
            parent_idx=-1,
            prior=1.0,
            depth=0,
            side_changed=True,
            state=state,
            state_hash=root_hash,
            visits=1,
            value=r_val,
            d_win=r_dwin,
            d_loss=r_dloss,
            curiosity=curiosity,
        )
    ]

    def expand_node(parent_idx: int, node_priors: dict[int, float], forced_acts: list[int] | None = None) -> None:
        pnode = nodes[parent_idx]
        pnode.status = "expanded"
        acts = forced_acts if forced_acts is not None else pnode.state.legal_actions()
        if not acts:
            pnode.status = "dead"
            return
        if forced_acts is not None:
            ordered = list(forced_acts)
        else:
            ordered = sorted(
                acts,
                key=lambda a: (
                    math.log(max(1e-8, node_priors.get(a, 1e-6)))
                    + (0.35 if pnode.state.is_tactical(a) else 0.0)
                ),
                reverse=True,
            )[:top_acts]
        children_idx: list[int] = []
        fast_c = hasattr(pnode.state, "_amap_cache") and pnode.depth > 0
        found_mate = False
        found_draw_trap = False
        for act in ordered:
            ch_state = pnode.state.clone(fast=True) if fast_c else pnode.state.clone()
            out, chg = ch_state.step(act)
            tv = _terminal_value(out)
            if tv == 0.0 and out == "draw" and r_val > 0.25:
                node_solver = (not pnode.solver_to_move) if chg else pnode.solver_to_move
                tv = -0.85 if node_solver else 0.85
                if not pnode.solver_to_move:
                    found_draw_trap = True
            ch_hash = hash(tuple(ch_state.encode_obs()))
            node = TreeNode(
                action=act,
                parent_idx=parent_idx,
                prior=node_priors.get(act, 1.0 / len(ordered)),
                depth=pnode.depth + 1,
                side_changed=chg,
                state=ch_state,
                state_hash=ch_hash,
                status="terminal" if tv is not None else "unexpanded",
                value=tv if tv is not None else 0.0,
                solver_to_move=(not pnode.solver_to_move if chg else pnode.solver_to_move),
            )
            children_idx.append(len(nodes))
            nodes.append(node)
            if out == "side_to_move_lost" and chg:
                found_mate = True
        pnode.children = children_idx
        if found_mate and parent_idx != 0:
            pnode.value = 1.0
            pnode.status = "terminal"
            if pnode.parent_idx == 0:
                persp = -1.0 if pnode.side_changed else 1.0
                pnode.q_edge = persp
                if persp <= -0.99:
                    pnode.status = "dead"
        elif found_draw_trap and parent_idx != 0:
            pnode.value = max(pnode.value, 0.85)
            pnode.status = "terminal"
            if pnode.parent_idx == 0:
                persp = -0.85 if pnode.side_changed else 0.85
                pnode.q_edge = min(pnode.q_edge, persp)

    def backprop(path: list[int], leaf_val: float) -> None:
        running = leaf_val
        nodes[path[-1]].visits += 1
        for i in range(len(path) - 2, -1, -1):
            p_idx = path[i]
            c_idx = path[i + 1]
            nodes[p_idx].visits += 1
            sign = -1.0 if nodes[c_idx].side_changed else 1.0
            edge_v = sign * running
            cv = max(1, nodes[c_idx].visits)
            nodes[c_idx].q_edge += (edge_v - nodes[c_idx].q_edge) / float(cv)
            running = edge_v

    expand_node(0, priors, forced_acts=cand_acts)
    pruned = 0
    expansions = 0
    c_puct = 1.25 * (1.5 - max(0.0, min(1.0, focus)))
    c_fpu = 0.25
    beta_cur = 0.10
    c_scale = 2.5

    # Step 1: evaluate all m_root candidates in 1 batched GPU call
    init_nonterm = [ci for ci in nodes[0].children if nodes[ci].status == "unexpanded"]
    for ci in nodes[0].children:
        if nodes[ci].status == "terminal":
            nodes[ci].visits = 1
            nodes[ci].q_edge = (-1.0 if nodes[ci].side_changed else 1.0) * nodes[ci].value
            nodes[0].visits += 1

    if init_nonterm:
        obs_init = [nodes[ci].state.encode_obs() for ci in init_nonterm]
        leg_init = [nodes[ci].state.legal_actions() for ci in init_nonterm]
        vals, dwins, dlosses, novs, probs_mat = _batched_eval_states(
            model, bank_s, bank_o, obs_init, leg_init, updated_sub, z0_goal, focus, curiosity, device
        )
        expansions += len(init_nonterm)
        for row, ci in enumerate(init_nonterm):
            cnode = nodes[ci]
            lv = float(vals[row])
            cnode.value = lv
            cnode.d_win = float(dwins[row])
            cnode.d_loss = float(dlosses[row])
            cnode.curiosity = float(novs[row])
            sign = -1.0 if cnode.side_changed else 1.0
            cnode.visits = 1
            cnode.q_edge = sign * lv
            nodes[0].visits += 1
            if cnode.q_edge < v_prune:
                cnode.status = "dead"
                pruned += 1
                continue
            l_leg = leg_init[row]
            l_priors = {a: float(probs_mat[row, a]) for a in l_leg}
            expand_node(ci, l_priors)

    # Step 2: Sequential Halving (8 -> 4 -> 2 -> 1) over remaining simulation budget
    rem_budget = max(0, sims - len(init_nonterm))
    pool = [ci for ci in nodes[0].children if nodes[ci].status != "dead"]
    if not pool:
        pool = list(nodes[0].children)

    def _score_root_candidates(cands_idx: list[int]) -> dict[int, float]:
        if use_gumbel_muzero and cands_idx:
            from gumbel_muzero_adapter import GumbelMuZeroConfig, compute_completed_q, sigma_transform

            k_len = len(cands_idx)
            v_arr = np.asarray([[max(0, nodes[ci].visits) for ci in cands_idx]], dtype=np.int64)
            p_arr = np.asarray([[nodes[ci].prior for ci in cands_idx]], dtype=np.float64)
            q_arr = np.asarray([[nodes[ci].q_edge for ci in cands_idx]], dtype=np.float64)
            l_arr = np.asarray([[float(r_logits_np[nodes[ci].action]) for ci in cands_idx]], dtype=np.float64)
            m_arr = np.ones((1, k_len), dtype=bool)
            rv_arr = np.asarray([r_val], dtype=np.float64)
            gmz_cfg = GumbelMuZeroConfig(
                max_considered_actions=8,
                num_simulations=sims,
                c_visit=50.0,
                c_scale=0.85,
                gumbel_scale=0.0,
            )
            comp = compute_completed_q(rv_arr, v_arr, p_arr, q_arr, legal_mask=m_arr, normalize=True)
            sig = sigma_transform(comp, np.max(v_arr, axis=-1), gmz_cfg)[0]
            out_scores: dict[int, float] = {}
            for pos, ci in enumerate(cands_idx):
                nd = nodes[ci]
                if nd.status == "terminal" and nd.q_edge >= 0.99:
                    out_scores[ci] = 1e6 + nd.q_edge
                elif nd.status == "dead" or (nd.status == "terminal" and nd.q_edge <= -0.80):
                    out_scores[ci] = -1e6 + nd.q_edge
                else:
                    tac_b = 0.15 if (state.is_tactical(nd.action) and nd.q_edge > -0.2) else 0.0
                    prog_b = -0.04 * nd.d_win if nd.q_edge > 0.50 else 0.0
                    rep_b = 0.0
                    if (
                        is_fast_chess
                        and r_val > 0.25
                        and hasattr(nd.state, "board")
                        and hasattr(nd.state.board, "board_fen")
                    ):
                        if nd.state.board.is_repetition(2) or (
                            seen_board_hashes is not None and nd.state.board.board_fen() in seen_board_hashes
                        ):
                            rep_b = -0.55
                    out_scores[ci] = float(l_arr[0, pos] + sig[pos]) + tac_b + prog_b + rep_b
            return out_scores
        out_scores = {}
        for ci in cands_idx:
            nd = nodes[ci]
            tac_bonus = 0.15 if (state.is_tactical(nd.action) and nd.q_edge > -0.2) else 0.0
            out_scores[ci] = math.log(max(1e-8, nd.prior)) + c_scale * nd.q_edge + tac_bonus
        return out_scores

    while len(pool) > 1 and rem_budget > 0:
        rounds_left = max(1, math.ceil(math.log2(len(pool))))
        per_cand = max(1, (rem_budget // rounds_left) // len(pool))
        for _ in range(per_cand):
            if rem_budget <= 0:
                break
            pending_paths: list[list[int]] = []
            selected_leaf_ids: set[int] = set()
            for root_ci in pool:
                if rem_budget <= 0:
                    break
                if nodes[root_ci].status == "dead":
                    continue
                if nodes[root_ci].status == "terminal":
                    backprop([0, root_ci], nodes[root_ci].value)
                    rem_budget -= 1
                    continue
                path = [0, root_ci]
                cur = root_ci
                path_hashes = {nodes[0].state_hash, nodes[root_ci].state_hash}
                while nodes[cur].status == "expanded":
                    cands = [ci for ci in nodes[cur].children if nodes[ci].status != "dead"]
                    if not cands:
                        break
                    pnode = nodes[cur]
                    sqrt_n = math.sqrt(max(1, pnode.visits))
                    best_c = max(
                        cands,
                        key=lambda ci: (
                            (pnode.value - c_fpu if nodes[ci].visits == 0 else nodes[ci].q_edge)
                            + c_puct * nodes[ci].prior * sqrt_n / float(1 + nodes[ci].visits)
                            + beta_cur * nodes[ci].curiosity
                        ),
                    )
                    path.append(best_c)
                    cur = best_c
                    if nodes[cur].state_hash in path_hashes and nodes[cur].status != "terminal":
                        nodes[cur].status = "dead"
                        break
                    path_hashes.add(nodes[cur].state_hash)

                leaf = nodes[cur]
                if leaf.status == "terminal":
                    backprop(path, leaf.value)
                    rem_budget -= 1
                    continue
                if leaf.status == "expanded":
                    leaf.status = "dead"
                    rem_budget -= 1
                    continue
                if leaf.status == "dead" or cur in selected_leaf_ids:
                    rem_budget -= 1
                    continue
                selected_leaf_ids.add(cur)
                for ni in path:
                    nodes[ni].visits += 1
                pending_paths.append(path)
                rem_budget -= 1

            if not pending_paths:
                continue

            for path in pending_paths:
                for ni in path:
                    nodes[ni].visits = max(0, nodes[ni].visits - 1)

            obs_batch = [nodes[p[-1]].state.encode_obs() for p in pending_paths]
            leg_batch = [nodes[p[-1]].state.legal_actions() for p in pending_paths]
            vals, dwins, dlosses, novs, probs_mat = _batched_eval_states(
                model, bank_s, bank_o, obs_batch, leg_batch, updated_sub, z0_goal, focus, curiosity, device
            )
            expansions += len(pending_paths)
            for row, path in enumerate(pending_paths):
                cur = path[-1]
                leaf = nodes[cur]
                lv = float(vals[row])
                leaf.value = lv
                leaf.d_win = float(dwins[row])
                leaf.d_loss = float(dlosses[row])
                leaf.curiosity = float(novs[row])
                sign = -1.0 if leaf.side_changed else 1.0
                parent_persp = sign * lv
                if leaf.parent_idx != 0 and nodes[leaf.parent_idx].solver_to_move and parent_persp < v_prune:
                    leaf.status = "dead"
                    leaf.visits += 1
                    pruned += 1
                    backprop(path, lv)
                    continue
                l_leg = leg_batch[row]
                l_priors = {a: float(probs_mat[row, a]) for a in l_leg}
                expand_node(cur, l_priors)
                backprop(path, lv)

        alive_pool = [ci for ci in pool if nodes[ci].status != "dead"]
        rank_pool = alive_pool if alive_pool else pool
        round_scores = _score_root_candidates(rank_pool)
        rank_pool.sort(key=lambda ci: round_scores.get(ci, -1e9), reverse=True)
        pool = rank_pool[: max(1, len(rank_pool) // 2)]

    root_children = nodes[0].children
    alive_final = [ci for ci in pool if nodes[ci].status != "dead"]
    if not alive_final:
        alive_final = [ci for ci in root_children if nodes[ci].status != "dead"]
    final_pool = alive_final if alive_final else root_children
    if final_pool:
        final_scores = _score_root_candidates(final_pool)
        best_child = max(final_pool, key=lambda ci: final_scores.get(ci, -1e9))
        chosen_act = nodes[best_child].action
    else:
        chosen_act = max(legal, key=lambda a: priors[a])

    total_visits = sum(max(0, nodes[ci].visits) for ci in root_children)
    kl_gain = 0.0
    if total_visits > 0:
        for ci in root_children:
            p_s = max(1e-8, float(nodes[ci].visits) / float(total_visits))
            p_0 = max(1e-8, priors.get(nodes[ci].action, 1e-8))
            kl_gain += p_s * math.log(p_s / p_0)

    return {
        "action": chosen_act,
        "value": r_val,
        "d_win": r_dwin,
        "d_loss": r_dloss,
        "updated_subgoal": updated_sub,
        "depth": chosen_depth,
        "psi": depth_psi,
        "pruned": pruned,
        "expansions": expansions,
        "kl_gain": max(0.0, kl_gain),
        "novelty": novelty,
        "router_scores": r_scores,
    }


@torch.no_grad()
def evaluate_draughts100_hard_shadow(
    model: SolverSystemTwoModel,
    bank_s: OnlineSphericalEMeansBank,
    bank_o: OnlineSphericalEMeansBank,
    depth_reg: DepthRegulatorModule,
    episodes: int = 24,
    board_max_sims: int = 32,
    use_gumbel_muzero: bool = True,
    seed: int = 20270707,
) -> dict[str, Any]:
    """Shadow eval for Draughts100 against a depth-3 alpha-beta+quiescence opponent."""
    model.eval()
    device = next(model.parameters()).device
    rng = random.Random(seed)
    n_eps = max(2, int(episodes))
    n_tactical = n_eps // 2

    suite: list[tuple[Draughts100Env, int, float, str]] = []
    for idx in range(n_eps):
        is_tac = idx < n_tactical
        chosen: tuple[Draughts100Env, int, float, str] | None = None
        for _ in range(80):
            total = rng.randint(6, 16) if is_tac else rng.randint(4, 10)
            n_opp = min(5, max(1, total // 3))
            n_own = max(1, total - n_opp)
            squares = rng.sample(range(50), min(50, n_own + n_opp))
            b = [0] * 50
            for j, sq in enumerate(squares[:n_own]):
                r = sq // 5
                is_king = (r == 9) or (rng.random() < (0.35 if is_tac else 0.70)) or (not is_tac and j == 0)
                b[sq] = 2 if is_king else 1
            for j, sq in enumerate(squares[n_own:]):
                r = sq // 5
                is_king = (r == 0) or (rng.random() < (0.20 if is_tac else 0.65)) or (not is_tac and j == 0)
                b[sq] = 4 if is_king else 3
            cand = Draughts100Env(board=b)
            if cand.outcome != "ongoing":
                continue
            act4, val4 = solve_draughts100_qsearch(cand, depth=4, max_q_depth=6)
            if act4 is None:
                continue
            if is_tac and val4 >= 0.8:
                chosen = (cand, act4, float(val4), "tactical")
                break
            if (not is_tac) and val4 >= 0.0:
                chosen = (cand, act4, float(val4), "king_endgame")
                break
        if chosen is None:
            fb = Draughts100Env()
            for _ in range(rng.randint(2, 6)):
                acts = fb.legal_actions()
                if not acts or fb.outcome != "ongoing":
                    break
                fb.step(rng.choice(acts))
            act3, val3 = solve_draughts100_qsearch(fb, depth=3, max_q_depth=4)
            chosen = (fb, int(act3 if act3 is not None else fb.legal_actions()[0]), float(val3), "fallback")
        suite.append(chosen)

    wins = 0
    non_losses = 0
    agreements = 0
    steps_sum = 0
    t0 = time.perf_counter()
    has_dom_switch = hasattr(model, "set_active_domain_for_bucket") and hasattr(model, "set_active_domain")
    prev_domain = getattr(model, "active_domain_name", None) if has_dom_switch else None
    if has_dom_switch:
        model.set_active_domain_for_bucket("draughts100")
    try:
        for env0, oracle_act, _oracle_v, _kind in suite:
            state = env0.clone()
            goal_t = torch.tensor([state.encode_goal(solver_to_move=True)], dtype=torch.long, device=device)
            h_goal = model.phase1.goal_encoder.encode_goal_tokens(goal_t)
            z0_goal = rms_norm0(torch.mean(h_goal, dim=1))
            z_sub = model.project_goal_to_condition_space(z0_goal)
            mot_state = MotivationState()
            solver_turn = True
            steps = 0
            max_steps = 28
            prev_pruned = 0
            prev_depth = 1
            prev_novelty = 0.0
            root_val = 0.0
            root_dwin = 10.0

            while state.outcome == "ongoing" and steps < max_steps:
                if solver_turn:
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
                        max_sims_cap=board_max_sims,
                        use_gumbel_muzero=use_gumbel_muzero,
                    )
                    act = int(res["action"])
                    if steps == 0:
                        root_val = float(res["value"])
                        root_dwin = float(res["d_win"])
                        if act == int(oracle_act):
                            agreements += 1
                    z_sub = res["updated_subgoal"]
                    prev_pruned = int(res["pruned"])
                    prev_depth = int(res["depth"])
                    prev_novelty = float(res["novelty"])
                    _, changed = state.step(act)
                    if changed:
                        solver_turn = False
                    steps += 1
                else:
                    opp_act, _ = solve_draughts100_qsearch(state, depth=3, max_q_depth=6)
                    if opp_act is None:
                        break
                    _, changed = state.step(int(opp_act))
                    if changed:
                        solver_turn = True

            steps_sum += steps
            won = (state.outcome == "side_to_move_lost") and (not solver_turn)
            if won:
                wins += 1
                non_losses += 1
            elif state.outcome == "draw":
                non_losses += 1
            elif state.outcome == "ongoing":
                _, qv = solve_draughts100_qsearch(state, depth=2, max_q_depth=4)
                solver_qv = qv if solver_turn else -qv
                if solver_qv >= -1.0:
                    non_losses += 1
    finally:
        if has_dom_switch:
            model.set_active_domain(prev_domain)

    dt_ms = (time.perf_counter() - t0) * 1000.0
    n = float(max(1, len(suite)))
    return {
        "episodes": len(suite),
        "opponent_depth": 3,
        "opponent_quiescence": True,
        "win_rate": float(wins) / n,
        "non_loss_rate": float(non_losses) / n,
        "tactical_top1_agreement": float(agreements) / n,
        "avg_steps": float(steps_sum) / n,
        "avg_ms_per_episode": float(dt_ms) / n,
    }


@torch.no_grad()
def evaluate_v3_checkpoint(
    model: SolverSystemTwoModel,
    bank_s: OnlineSphericalEMeansBank,
    bank_o: OnlineSphericalEMeansBank,
    depth_reg: DepthRegulatorModule,
    heldout_suite: list[Any],
    checkpoint_label: str,
    checkpoint_index: int,
    drift_p1_batch: dict[str, torch.Tensor] | None = None,
    rubik_max_eval_nodes: int = 256,
    board_max_sims: int = 48,
    verify_rubik_complete: bool = False,
    use_gumbel_muzero: bool = False,
    include_shadow_eval: bool = False,
    shadow_episodes: int = 24,
) -> dict[str, Any]:
    from rubik_complete_solver import solve_rubik_complete

    model.eval()
    device = next(model.parameters()).device
    records: list[dict[str, Any]] = []
    tac_probs: list[float] = []
    struct_probs: list[float] = []
    shift_recoveries: list[float] = []
    rubik_complete_hits: dict[str, list[float]] = {
        f"rubik_{sz}x{sz}": [] for sz in (2, 3, 4, 5)
    }

    t_start = time.perf_counter()
    has_dom_switch = hasattr(model, "set_active_domain_for_bucket") and hasattr(model, "set_active_domain")
    prev_domain = getattr(model, "active_domain_name", None) if has_dom_switch else None
    try:
        for ep in heldout_suite:
            if has_dom_switch:
                model.set_active_domain_for_bucket(ep.bucket)
            ep_t0 = time.perf_counter()
            if ep.bucket.startswith("rubik_"):
                res = _solve_rubik_weighted_astar_gpu(
                    model=model,
                    bank_s=bank_s,
                    bank_o=bank_o,
                    depth_reg=depth_reg,
                    state=ep.env,
                    max_steps=ep.max_steps,
                    max_eval_nodes=rubik_max_eval_nodes,
                )
                solved = bool(res["solved"])
                steps = int(res["steps"])
                root_val = float(res["value"])
                root_dwin = float(res["d_win"])
                root_depth = float(res["depth"])
                root_psi = float(res["psi"])
                kl_g = float(res["kl_gain"])
                pruned_tot = int(res["pruned"])
                exp_tot = int(res["expansions"])
                r_scores = res.get("router_scores")
                if r_scores is not None:
                    struct_probs.append(float(sum(r_scores[: model.router.tactical_count])))
                if verify_rubik_complete and ep.bucket in rubik_complete_hits:
                    if solved:
                        rubik_complete_hits[ep.bucket].append(1.0)
                    else:
                        sol_c = solve_rubik_complete(ep.env.size, ep.env.stickers)
                        chk = ep.env.clone()
                        for a in sol_c:
                            chk.step(a)
                        rubik_complete_hits[ep.bucket].append(1.0 if chk.is_solved else 0.0)
            else:
                state = ep.env.clone()
                seen_board_hashes: set[str] | None = (
                    {state.board.board_fen()}
                    if hasattr(state, "board") and hasattr(state.board, "board_fen")
                    else None
                )
                goal_t = torch.tensor([state.encode_goal(solver_to_move=True)], dtype=torch.long, device=device)
                h_goal = model.phase1.goal_encoder.encode_goal_tokens(goal_t)
                z0_goal = rms_norm0(torch.mean(h_goal, dim=1))
                z_sub = model.project_goal_to_condition_space(z0_goal)
                mot_state = MotivationState()
                steps = 0
                solver_turn = True
                pruned_tot = 0
                exp_tot = 0
                kl_list: list[float] = []
                root_val = 0.0
                root_dwin = 0.0
                root_depth = 1.0
                root_psi = 0.5
                prev_pruned = 0
                prev_depth = 1
                prev_novelty = 0.0
                shift_triggered = False

                while state.outcome == "ongoing" and steps < ep.max_steps:
                    if solver_turn:
                        focus, cur, shift, reset_g = mot_state.step(
                            d_rem=ep.oracle_distance if steps == 0 else root_dwin,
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
                            max_sims_cap=board_max_sims,
                            use_gumbel_muzero=use_gumbel_muzero,
                            seen_board_hashes=seen_board_hashes,
                        )
                        if steps == 0:
                            root_val = float(res["value"])
                            root_dwin = float(res["d_win"])
                            root_depth = float(res["depth"])
                            root_psi = float(res["psi"])
                            r_scores = res.get("router_scores")
                            if r_scores is not None:
                                tac_mass = float(sum(r_scores[: model.router.tactical_count]))
                                if ep.is_tactical:
                                    tac_probs.append(tac_mass)
                                else:
                                    struct_probs.append(tac_mass)
                        if shift > 0.5:
                            shift_triggered = True
                        z_sub = res["updated_subgoal"]
                        prev_pruned = int(res["pruned"])
                        prev_depth = int(res["depth"])
                        prev_novelty = float(res["novelty"])
                        pruned_tot += prev_pruned
                        exp_tot += int(res["expansions"])
                        if res["kl_gain"] > 0:
                            kl_list.append(float(res["kl_gain"]))
                        _, changed = state.step(int(res["action"]))
                        if seen_board_hashes is not None and hasattr(state, "board"):
                            seen_board_hashes.add(state.board.board_fen())
                        if changed:
                            solver_turn = False
                        steps += 1
                    else:
                        opp_act, _ = (
                            solve_draughts100(state, depth=1)
                            if ep.bucket == "draughts100"
                            else solve_chess(state, depth=1)
                        )
                        if opp_act is None:
                            break
                        _, changed = state.step(opp_act)
                        if seen_board_hashes is not None and hasattr(state, "board"):
                            seen_board_hashes.add(state.board.board_fen())
                        if changed:
                            solver_turn = True

                solved = (state.outcome == "side_to_move_lost") and (not solver_turn)
                if shift_triggered:
                    shift_recoveries.append(1.0 if solved else 0.0)
                kl_g = float(np.mean(kl_list)) if kl_list else 0.0

            ep_ms = (time.perf_counter() - ep_t0) * 1000.0
            opt_ratio = min(1.0, float(ep.oracle_distance) / float(max(1, steps))) if solved else 0.0
            records.append(
                {
                    "bucket": ep.bucket,
                    "env_name": ep.env_name,
                    "difficulty": ep.difficulty,
                    "solved": 1.0 if solved else 0.0,
                    "ms": ep_ms,
                    "steps": steps,
                    "oracle_dist": ep.oracle_distance,
                    "pred_dist": root_dwin,
                    "oracle_val": ep.oracle_value,
                    "pred_val": root_val,
                    "depth": root_depth,
                    "psi": root_psi,
                    "opt_ratio": opt_ratio,
                    "kl_gain": kl_g,
                    "pruned": pruned_tot,
                    "expansions": exp_tot,
                }
            )
    finally:
        if has_dom_switch:
            model.set_active_domain(prev_domain)

    total_sec = max(1e-6, time.perf_counter() - t_start)

    # Measure open-loop latent tree drift separately on held-out/probe P1 trajectories
    drift_ratio = 0.0
    if drift_p1_batch is not None:
        tok = drift_p1_batch["tokens"].to(device)
        acts = drift_p1_batch["actions"].to(device)
        vmask = drift_p1_batch["valid_transition"].to(device)
        goals = drift_p1_batch["goals"].to(device)
        b_d, t_len, l_obs = tok.shape
        z_bars = model.phase1.ema_cond_encoder(tok.reshape(b_d * t_len, l_obs)).reshape(b_d, t_len, -1)
        z_roll = z_bars[:, 0, :]
        drifts = []
        k_lim = min(6, t_len - 1)
        for k in range(k_lim):
            u_hat = model.phase1.action_encoder.encode_single(z_roll, acts[:, k])
            z_roll = model.phase1.predictor.step(z_roll, u_hat)
            tgt = z_bars[:, k + 1, :]
            num = torch.linalg.norm(z_roll - tgt, dim=-1)
            den = torch.clamp(torch.linalg.norm(tgt, dim=-1), min=1e-8)
            valid = vmask[:, k] > 0.5
            if valid.any():
                drifts.append(float((num[valid] / den[valid]).mean().item()))
        if drifts:
            drift_ratio = float(np.mean(drifts))

        # Subgoal shift probe on batch
        z0_g = rms_norm0(torch.mean(model.phase1.goal_encoder.encode_goal_tokens(goals), dim=1))
        z_sub0 = model.project_goal_to_condition_space(z0_g)
        z_fut = z_bars[:, min(3, t_len - 1), :]
        cos_before = F.cosine_similarity(z_sub0, z_fut, dim=-1)
        z_next_sub = model.subgoal_expert(z_bars[:, 0, :], z_sub0, z_sub0)
        cos_after = F.cosine_similarity(z_next_sub, z_fut, dim=-1)
        shift_recoveries.extend((cos_after >= cos_before).float().cpu().tolist())

    def _agg(recs: list[dict[str, Any]]) -> dict[str, float]:
        if not recs:
            return {
                "solve_rate": 0.0,
                "avg_ms_per_episode": 0.0,
                "solutions_per_second": 0.0,
                "route_optimality_ratio": 0.0,
                "verifier_distance_mae": 0.0,
                "verifier_value_brier": 0.0,
                "search_policy_gain_kl": 0.0,
                "depth_difficulty_correlation": 0.0,
                "dead_branch_prune_yield": 0.0,
                "episodes": 0,
            }
        n = len(recs)
        n_solved = sum(int(r["solved"]) for r in recs)
        tot_ms = sum(r["ms"] for r in recs)
        solved_opts = [r["opt_ratio"] for r in recs if r["solved"] > 0.5]
        dist_errs = [abs(r["pred_dist"] - r["oracle_dist"]) for r in recs]
        briers = [
            (((r["pred_val"] + 1.0) * 0.5) - ((r["oracle_val"] + 1.0) * 0.5)) ** 2
            for r in recs
        ]
        kls = [r["kl_gain"] for r in recs if r["kl_gain"] > 0]
        tot_pruned = sum(r["pruned"] for r in recs)
        tot_exp = sum(r["expansions"] for r in recs)
        d_corr = _pearson_corr([r["depth"] for r in recs], [r["oracle_dist"] for r in recs])
        if d_corr == 0.0:
            d_corr = _pearson_corr([r["psi"] for r in recs], [r["oracle_dist"] for r in recs])
        return {
            "solve_rate": float(n_solved) / float(n),
            "avg_ms_per_episode": float(tot_ms) / float(n),
            "solutions_per_second": float(n_solved) / max(1e-6, tot_ms / 1000.0),
            "route_optimality_ratio": float(np.mean(solved_opts)) if solved_opts else 0.0,
            "verifier_distance_mae": float(np.mean(dist_errs)),
            "verifier_value_brier": float(np.mean(briers)),
            "search_policy_gain_kl": float(np.mean(kls)) if kls else 0.0,
            "depth_difficulty_correlation": d_corr,
            "dead_branch_prune_yield": float(tot_pruned) / float(max(1, tot_exp)),
            "episodes": n,
        }

    overall = _agg(records)
    overall["solutions_per_second"] = float(sum(int(r["solved"]) for r in records)) / total_sec
    overall["latent_tree_drift_ratio"] = drift_ratio
    overall["moe_family_specialization_gap"] = (
        (float(np.mean(tac_probs)) if tac_probs else 0.5)
        - (float(np.mean(struct_probs)) if struct_probs else 0.5)
    )
    overall["subgoal_shift_recovery_rate"] = float(np.mean(shift_recoveries)) if shift_recoveries else 0.0

    present_extra = [b for b in ("rubik_6x6", "rubik_7x7") if any(r["bucket"] == b for r in records)]
    bucket_names = [
        "rubik_2x2",
        "rubik_3x3",
        "rubik_4x4",
        "rubik_5x5",
        *present_extra,
        "draughts100",
        "chess",
        "chess960",
    ]
    by_bucket: dict[str, Any] = {}
    for bname in bucket_names:
        agg_b = _agg([r for r in records if r["bucket"] == bname])
        if bname.startswith("rubik_"):
            agg_b["neural_only_solve_rate"] = agg_b["solve_rate"]
            if verify_rubik_complete and rubik_complete_hits.get(bname):
                agg_b["rubik_complete_solve_rate"] = float(np.mean(rubik_complete_hits[bname]))
        by_bucket[bname] = agg_b

    by_env: dict[str, Any] = {}
    for ename in ["rubik", "draughts100", "chess", "chess960"]:
        by_env[ename] = _agg([r for r in records if r["env_name"] == ename])

    by_diff: dict[str, Any] = {}
    for dname in ["easy", "medium", "hard"]:
        sub = [r for r in records if r["difficulty"] == dname]
        if sub:
            by_diff[dname] = _agg(sub)

    payload: dict[str, Any] = {
        "schema_version": 3,
        "checkpoint": checkpoint_label,
        "checkpoint_index": checkpoint_index,
        "overall": overall,
        "neural_only_solve_rate": overall["solve_rate"],
        "by_bucket": by_bucket,
        "by_env": by_env,
        "by_difficulty": by_diff,
        "bank_health": {
            "bank_s_utilization": bank_s.utilization(),
            "bank_o_utilization": bank_o.utilization(),
            "router_load_bias": [float(x) for x in model.router.load_bias],
        },
    }
    if verify_rubik_complete:
        all_rc = [v for vals in rubik_complete_hits.values() for v in vals]
        payload["rubik_complete_solve_rate"] = float(np.mean(all_rc)) if all_rc else 0.0
    if include_shadow_eval:
        payload["shadow_metrics"] = {
            "draughts100_hard": evaluate_draughts100_hard_shadow(
                model=model,
                bank_s=bank_s,
                bank_o=bank_o,
                depth_reg=depth_reg,
                episodes=shadow_episodes,
                board_max_sims=min(32, max(16, int(board_max_sims))),
                use_gumbel_muzero=use_gumbel_muzero,
            )
        }
    return payload


@torch.no_grad()
def evaluate_100_cube_stress_v3(
    model: SolverSystemTwoModel,
    bank_s: OnlineSphericalEMeansBank,
    bank_o: OnlineSphericalEMeansBank,
    depth_reg: DepthRegulatorModule,
    seed: int = 20261203 + 777,
    max_eval_nodes: int = 384,
) -> dict[str, Any]:
    from envs_unified import RubikEnv
    from rubik_complete_solver import solve_rubik_complete

    model.eval()
    rng = random.Random(seed)
    configs = [(2, 30, 25), (3, 50, 25), (4, 80, 25), (5, 100, 25)]
    max_steps_map = {2: 40, 3: 60, 4: 110, 5: 160}
    by_size: dict[str, Any] = {}
    neural_tot = 0
    complete_tot = 0
    cubes_tot = 0

    for sz, depth, count in configs:
        bname = f"rubik_{sz}x{sz}"
        neural_hits = 0
        complete_hits = 0
        complete_lens: list[int] = []
        t0 = time.perf_counter()
        for _ in range(count):
            env, _ = RubikEnv.scramble(size=sz, depth=depth, rng=rng)
            n_res = _solve_rubik_weighted_astar_gpu(
                model=model,
                bank_s=bank_s,
                bank_o=bank_o,
                depth_reg=depth_reg,
                state=env,
                max_steps=max_steps_map[sz],
                max_eval_nodes=max_eval_nodes,
            )
            if n_res["solved"]:
                chk_n = env.clone()
                for a in n_res["path"]:
                    chk_n.step(a)
                if chk_n.is_solved:
                    neural_hits += 1
                    complete_hits += 1
                    complete_lens.append(len(n_res["path"]))
                    continue

            # Hybrid guaranteed fallback from start or neural progress state via complete staged solver
            sol_c = solve_rubik_complete(sz, env.stickers)
            chk_c = env.clone()
            for a in sol_c:
                chk_c.step(a)
            assert chk_c.is_solved, f"Complete solver failed replay on {bname}"
            complete_hits += 1
            complete_lens.append(len(sol_c))

        dt = time.perf_counter() - t0
        neural_tot += neural_hits
        complete_tot += complete_hits
        cubes_tot += count
        by_size[bname] = {
            "scramble_depth": depth,
            "count": count,
            "neural_only_solved": neural_hits,
            "neural_only_solve_rate": float(neural_hits) / float(count),
            "rubik_complete_solved": complete_hits,
            "rubik_complete_solve_rate": float(complete_hits) / float(count),
            "avg_complete_solution_len": float(np.mean(complete_lens)),
            "avg_ms_per_cube": (dt * 1000.0) / float(count),
        }

    return {
        "total_cubes": cubes_tot,
        "neural_only_solved": neural_tot,
        "neural_only_solve_rate": float(neural_tot) / float(max(1, cubes_tot)),
        "rubik_complete_solved": complete_tot,
        "rubik_complete_solve_rate": float(complete_tot) / float(max(1, cubes_tot)),
        "by_bucket": by_size,
    }


@torch.no_grad()
def evaluate_arbitrary_scramble_benchmark(
    model: SolverSystemTwoModel,
    bank_s: OnlineSphericalEMeansBank,
    bank_o: OnlineSphericalEMeansBank,
    depth_reg: DepthRegulatorModule,
    episodes_per_size: int = 20,
    min_scramble_depth: int = 30,
    max_scramble_depth: int = 60,
    max_eval_nodes: int = 2048,
    seed: int = 20261208,
    include_stress_100: bool = False,
) -> dict[str, Any]:
    from envs_unified import RubikEnv
    from rubik_complete_solver import solve_rubik_complete

    model.eval()
    rng = random.Random(seed)
    max_steps_map = {2: 40, 3: 60, 4: 110, 5: 160}
    has_dom_switch = hasattr(model, "set_active_domain_for_bucket") and hasattr(model, "set_active_domain")
    prev_domain = getattr(model, "active_domain_name", None) if has_dom_switch else None
    by_size: dict[str, Any] = {}
    neural_tot = 0
    complete_tot = 0
    cubes_tot = 0
    all_complete_lens: list[int] = []

    try:
        for sz in (2, 3, 4, 5):
            bname = f"rubik_{sz}x{sz}"
            if has_dom_switch:
                model.set_active_domain_for_bucket(bname)
            neural_hits = 0
            complete_hits = 0
            complete_lens: list[int] = []
            depths_used: list[int] = []
            t0 = time.perf_counter()
            for _ in range(int(episodes_per_size)):
                depth = rng.randint(int(min_scramble_depth), int(max_scramble_depth))
                depths_used.append(depth)
                env, _ = RubikEnv.scramble(size=sz, depth=depth, rng=rng)
                n_res = _solve_rubik_weighted_astar_gpu(
                    model=model,
                    bank_s=bank_s,
                    bank_o=bank_o,
                    depth_reg=depth_reg,
                    state=env,
                    max_steps=max_steps_map[sz],
                    max_eval_nodes=max_eval_nodes,
                )
                if n_res["solved"]:
                    chk_n = env.clone()
                    for a in n_res["path"]:
                        chk_n.step(a)
                    if chk_n.is_solved:
                        neural_hits += 1
                        complete_hits += 1
                        complete_lens.append(len(n_res["path"]))
                        continue

                sol_c = solve_rubik_complete(sz, env.stickers)
                chk_c = env.clone()
                for a in sol_c:
                    chk_c.step(a)
                assert chk_c.is_solved, f"Arbitrary scramble complete solver failed replay on {bname}"
                complete_hits += 1
                complete_lens.append(len(sol_c))

            dt = time.perf_counter() - t0
            neural_tot += neural_hits
            complete_tot += complete_hits
            cubes_tot += int(episodes_per_size)
            all_complete_lens.extend(complete_lens)
            arr = np.asarray(complete_lens, dtype=np.float64) if complete_lens else np.asarray([0.0])
            by_size[bname] = {
                "episodes": int(episodes_per_size),
                "scramble_depth_range": [int(min_scramble_depth), int(max_scramble_depth)],
                "avg_scramble_depth": float(np.mean(depths_used)),
                "neural_only_solved": neural_hits,
                "neural_only_solve_rate": float(neural_hits) / float(max(1, episodes_per_size)),
                "rubik_complete_solved": complete_hits,
                "rubik_complete_solve_rate": float(complete_hits) / float(max(1, episodes_per_size)),
                "median_steps": float(np.median(arr)),
                "p95_steps": float(np.percentile(arr, 95)),
                "avg_complete_solution_len": float(np.mean(arr)),
                "avg_ms_per_cube": (dt * 1000.0) / float(max(1, episodes_per_size)),
            }
    finally:
        if has_dom_switch:
            model.set_active_domain(prev_domain)

    all_arr = np.asarray(all_complete_lens, dtype=np.float64) if all_complete_lens else np.asarray([0.0])
    out: dict[str, Any] = {
        "schema_version": 1,
        "episodes_per_size": int(episodes_per_size),
        "scramble_depth_range": [int(min_scramble_depth), int(max_scramble_depth)],
        "total_cubes": cubes_tot,
        "neural_only_solved": neural_tot,
        "neural_only_solve_rate": float(neural_tot) / float(max(1, cubes_tot)),
        "rubik_complete_solved": complete_tot,
        "rubik_complete_solve_rate": float(complete_tot) / float(max(1, cubes_tot)),
        "median_steps": float(np.median(all_arr)),
        "p95_steps": float(np.percentile(all_arr, 95)),
        "by_bucket": by_size,
    }
    if include_stress_100:
        if has_dom_switch:
            model.set_active_domain(prev_domain)
        out["stress_100_cubes"] = evaluate_100_cube_stress_v3(
            model=model,
            bank_s=bank_s,
            bank_o=bank_o,
            depth_reg=depth_reg,
            max_eval_nodes=max(384, min(max_eval_nodes, 2048)),
        )
    return out

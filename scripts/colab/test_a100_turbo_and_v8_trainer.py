from __future__ import annotations

import argparse
import copy
import math
import random
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import load_file as load_safetensors

_COLAB_DIR = str(Path(__file__).resolve().parent)
if _COLAB_DIR not in sys.path:
    sys.path.insert(0, _COLAB_DIR)

from corpus_v3 import BUCKETS, build_or_load_heldout_280  # noqa: E402
from corpus_v6_state_model import V6_DOMAINS  # noqa: E402
from corpus_v7 import build_or_load_corpus_v7  # noqa: E402
from envs_unified import (  # noqa: E402
    ACTION_COUNT,
    GOAL_LENGTH,
    OBS_LENGTH,
    ChessEnv,
    Draughts100Env,
    RubikEnv,
    rubik_inverse_action,
)
from solver_model import (  # noqa: E402
    DepthRegulatorModule,
    OnlineSphericalEMeansBank,
    PieceCountPhaseValueHead,
    SolverSystemTwoModel,
    UnifiedSolverConfig,
    load_checkpoint,
    save_checkpoint,
)
import train_solver_v3 as tv3  # noqa: E402
from train_solver_v3 import (  # noqa: E402
    BackgroundDAggerProducer,
    CompiledSolverView,
    DomainStratifiedRingBuffer,
    _apply_v8_opponent_child_schema,
    _build_legal_mask_and_policy_targets,
    _compute_head_l2_anchor_loss,
    _compute_policy_and_backbone_l2_anchor_loss,
    _compute_rubik_bellman_targets,
    _generate_online_dagger_items,
    _load_corpus_v8,
    _make_adamw,
    _masked_mean,
    _phase1_step_v3,
    _phase2_step_v3,
    _phase3_depth_step,
    _replenish_online_dagger,
    _unwrap_compiled,
    clean_state_dict_for_checkpoint,
    resolve_batch_size,
    resolve_corpus_version,
    resolve_run_paths,
    resolve_training_lr,
    split_optimizer_param_groups,
    train_v3,
)


def _tiny_cfg() -> UnifiedSolverConfig:
    return UnifiedSolverConfig(
        latent_dimensions=32,
        operator_dimensions=16,
        attention_heads=4,
        cond_layers=1,
        goal_layers=1,
        ks_clusters=8,
        ko_clusters=8,
        tactical_count=2,
        structural_count=2,
    )


def _make_chess_phase2_batch(
    batch_size: int = 4,
    is_quiet: bool = False,
    is_opponent_child: bool = False,
) -> dict[str, torch.Tensor]:
    ce = ChessEnv()
    leg = ce.legal_actions()
    padded_leg = leg + [-1] * (128 - len(leg))
    goal = ce.encode_goal(solver_to_move=True)
    return {
        "obs": torch.tensor([ce.encode_obs()] * batch_size, dtype=torch.long),
        "hs": torch.tensor([ce.encode_obs()] * batch_size, dtype=torch.long),
        "has_hs": torch.ones((batch_size,), dtype=torch.bool),
        "has_dist": torch.ones((batch_size,), dtype=torch.float32),
        "dom": torch.full((batch_size,), 4, dtype=torch.long),
        "goal": torch.tensor([goal] * batch_size, dtype=torch.long),
        "legal": torch.tensor([padded_leg] * batch_size, dtype=torch.long),
        "alts": torch.tensor([[leg[0], leg[1]] + [-1] * 6] * batch_size, dtype=torch.long),
        "alt_p": torch.tensor([[0.8, 0.2] + [0.0] * 6] * batch_size, dtype=torch.float32),
        "val": torch.full((batch_size,), -0.8 if is_opponent_child else 0.8, dtype=torch.float32),
        "dist": torch.full((batch_size,), 3.0, dtype=torch.float32),
        "is_2p": torch.ones((batch_size,), dtype=torch.float32),
        "is_tac": torch.ones((batch_size,), dtype=torch.float32),
        "cp_eval": torch.full((batch_size,), -300.0 if is_opponent_child else 300.0, dtype=torch.float32),
        "wdl_z": torch.full((batch_size,), 0.1 if is_opponent_child else 0.9, dtype=torch.float32),
        "is_quiet": torch.full((batch_size,), is_quiet, dtype=torch.bool),
        "is_endgame_mlh": torch.zeros((batch_size,), dtype=torch.bool),
        "is_opponent_child": torch.full((batch_size,), is_opponent_child, dtype=torch.bool),
    }


def test_branchless_masked_mean_and_scatter_policy_targets_zero_item_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    item_calls = 0
    orig_item = torch.Tensor.item

    def _spy_item(self: torch.Tensor):
        nonlocal item_calls
        item_calls += 1
        return orig_item(self)

    monkeypatch.setattr(torch.Tensor, "item", _spy_item)

    vals = torch.tensor([2.0, 4.0, 6.0, 8.0], dtype=torch.float32, requires_grad=True)
    zero_mask = torch.zeros((4,), dtype=torch.float32)
    out_zero = _masked_mean(vals, zero_mask)
    out_zero.backward()
    assert item_calls == 0
    assert float(orig_item(out_zero)) == 0.0
    assert vals.grad is not None and torch.allclose(vals.grad, torch.zeros_like(vals))

    vals2 = torch.tensor([1.0, 5.0, 9.0, 13.0], dtype=torch.float32, requires_grad=True)
    part_mask = torch.tensor([0.0, 1.0, 0.0, 1.0], dtype=torch.float32)
    out_part = _masked_mean(vals2, part_mask)
    out_part.backward()
    assert item_calls == 0
    assert float(orig_item(out_part)) == pytest.approx(9.0, abs=1e-6)
    assert vals2.grad is not None and torch.allclose(vals2.grad, torch.tensor([0.0, 0.5, 0.0, 0.5]))

    vals3 = torch.tensor([2.0, 6.0], dtype=torch.float32)
    frac_mask = torch.tensor([0.25, 0.25], dtype=torch.float32)
    out_frac = _masked_mean(vals3, frac_mask)
    assert item_calls == 0
    assert float(orig_item(out_frac)) == pytest.approx(4.0, abs=1e-5)

    # Verify _build_legal_mask_and_policy_targets parity (including action 0 legal vs illegal and -1 padding)
    legal_pk = torch.tensor([[0, 5, 12, -1], [7, 19, -1, -1]], dtype=torch.long)
    alts_pk = torch.tensor([[5, -1], [7, 19]], dtype=torch.long)
    alt_p = torch.tensor([[0.90, 0.0], [0.75, 0.25]], dtype=torch.float32)
    lmask, pi = _build_legal_mask_and_policy_targets(legal_pk, alts_pk, alt_p)
    assert item_calls == 0
    assert bool(orig_item(lmask[0, 0])) is True
    assert bool(orig_item(lmask[0, 5])) is True
    assert bool(orig_item(lmask[0, 12])) is True
    assert int(orig_item(lmask[0].sum())) == 3
    assert bool(orig_item(lmask[1, 0])) is False
    assert int(orig_item(lmask[1].sum())) == 2
    assert float(orig_item(pi[0].sum())) == pytest.approx(1.0, abs=1e-5)
    assert float(orig_item(pi[1].sum())) == pytest.approx(1.0, abs=1e-5)
    assert float(orig_item(pi[1, 7])) == pytest.approx(0.75, abs=1e-5)
    assert float(orig_item(pi[1, 19])) == pytest.approx(0.25, abs=1e-5)


def test_zero_sync_step_path_return_scalars_false(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(13)
    cfg = _tiny_cfg()
    model = SolverSystemTwoModel(cfg, seed=13)
    anchor = copy.deepcopy(model).eval()
    for p in anchor.parameters():
        p.requires_grad_(False)
    bank_s = OnlineSphericalEMeansBank(cfg.ks_clusters, cfg.latent_dimensions, total_steps=50, seed=13)
    bank_o = OnlineSphericalEMeansBank(cfg.ko_clusters, cfg.operator_dimensions, total_steps=50, seed=14)
    bank_s.update(torch.randn(32, cfg.latent_dimensions))
    bank_o.update(torch.randn(32, cfg.operator_dimensions))
    aux_pi = torch.nn.Linear(cfg.latent_dimensions, ACTION_COUNT)
    aux_vd = torch.nn.Linear(cfg.latent_dimensions, 2)
    aux_phase = PieceCountPhaseValueHead(cfg.latent_dimensions)
    opt = _make_adamw(
        list(model.parameters()) + list(aux_pi.parameters()) + list(aux_vd.parameters()) + list(aux_phase.parameters()),
        device=torch.device("cpu"),
        lr=1e-4,
    )
    assert not opt.defaults.get("fused", False)

    batch = _make_chess_phase2_batch(batch_size=4, is_quiet=False, is_opponent_child=False)
    abw = torch.full((len(BUCKETS),), 0.15, dtype=torch.float32)
    router_accum = torch.zeros((model.router.expert_count,), dtype=torch.float32)
    router_samples = [0]

    colab_item_callers: list[str] = []
    orig_item = torch.Tensor.item

    def _spy_item(self: torch.Tensor):
        frame = sys._getframe(1)
        fname = frame.f_code.co_filename
        if "scripts/colab/" in fname.replace("\\", "/"):
            colab_item_callers.append(f"{Path(fname).name}:{frame.f_lineno}")
        return orig_item(self)

    monkeypatch.setattr(torch.Tensor, "item", _spy_item)

    rep = _phase2_step_v3(
        model=model,
        optimizer=opt,
        scaler=None,
        amp_dtype=torch.float32,
        use_amp=False,
        bank_s=bank_s,
        bank_o=bank_o,
        batch=batch,
        aux_pi_head=aux_pi,
        aux_vd_head=aux_vd,
        aux_phase_head=aux_phase,
        bellman_ema_model=anchor,
        anchor_model=anchor,
        anchor_bucket_weights=abw,
        anchor_bank_s=bank_s,
        anchor_bank_o=bank_o,
        head_l2_anchor=0.015,
        run_bellman_targets=False,
        update_router_bias=False,
        return_scalars=False,
        router_usage_accum=router_accum,
        router_usage_samples=router_samples,
    )
    assert colab_item_callers == [], f"Expected ZERO .item() calls in scripts/colab during zero-sync _phase2_step_v3, got {colab_item_callers}"
    for key in ("p2_total", "p2_val", "p2_dist", "p2_pi", "p2_sub", "p2_phase", "p2_anchor", "p2_head_l2"):
        assert isinstance(rep[key], torch.Tensor)
        assert rep[key].ndim == 0
        assert not rep[key].requires_grad
        assert math.isfinite(float(orig_item(rep[key])))
    assert router_samples[0] == 4
    assert float(orig_item(router_accum.sum())) == pytest.approx(4.0 * model.router.top_k)

    # Phase 3 depth step with return_scalar=False also performs 0 .item() calls in scripts/colab
    dr = DepthRegulatorModule()
    dopt = _make_adamw(dr.parameters(), device=torch.device("cpu"), lr=1e-2)
    p3_t = _phase3_depth_step(dr, dopt, batch_size=8, rng=random.Random(5), device=torch.device("cpu"), return_scalar=False)
    assert colab_item_callers == []
    assert isinstance(p3_t, torch.Tensor) and p3_t.ndim == 0 and math.isfinite(float(orig_item(p3_t)))

    # Phase 1 step with return_scalars=False returns detached 0-d tensors with 0 .item() calls in train_solver_v3.py
    r2 = RubikEnv(2)
    obs_seq = [r2.encode_obs()]
    acts = [0, 6, 12, 1]
    for a in acts:
        r2.step(a)
        obs_seq.append(r2.encode_obs())
    b1 = {
        "tokens": torch.tensor([obs_seq, obs_seq], dtype=torch.long),
        "goals": torch.tensor([r2.encode_goal(), r2.encode_goal()], dtype=torch.long),
        "actions": torch.tensor([acts, acts], dtype=torch.long),
        "inv_actions": torch.tensor([[rubik_inverse_action(a) for a in acts], [-1, -1, -1, -1]], dtype=torch.long),
        "turn_changed": torch.zeros((2, 4), dtype=torch.float32),
        "valid_transition": torch.ones((2, 4), dtype=torch.float32),
        "valid_macro": torch.ones((2, 3), dtype=torch.float32),
        "valid_terminal": torch.zeros((2,), dtype=torch.float32),
        "terminal_index": torch.zeros((2,), dtype=torch.long),
        "winner_to_move": torch.ones((2, 5), dtype=torch.float32),
        "loser_to_move": torch.zeros((2, 5), dtype=torch.float32),
        "is_two_player": torch.tensor([0.0, 1.0], dtype=torch.float32),
    }
    colab_item_callers.clear()
    rep1 = _phase1_step_v3(
        model, opt, None, torch.float32, False, bank_s, bank_o, b1, rollout_horizon=8, tau_ema=0.96, return_scalars=False
    )
    tv3_callers = [c for c in colab_item_callers if c.startswith("train_solver_v3.py:")]
    assert tv3_callers == [], f"Expected ZERO .item() calls in train_solver_v3.py during _phase1_step_v3, got {tv3_callers}"
    monkeypatch.setattr(torch.Tensor, "item", orig_item)
    for key in ("p1_total", "p1_pred", "p1_act", "p1_cycle"):
        assert isinstance(rep1[key], torch.Tensor) and rep1[key].ndim == 0 and not rep1[key].requires_grad
        assert math.isfinite(float(rep1[key].item()))


def test_vectorized_bellman_targets_solved_and_mixed_cube_sizes() -> None:
    cfg = _tiny_cfg()
    bm = SolverSystemTwoModel(cfg, seed=21).eval()
    for p in bm.parameters():
        p.requires_grad_(False)

    env0 = RubikEnv(2)  # Already solved -> target must be 0.0
    env1 = RubikEnv(2)
    env1.step(0)  # Exactly 1 move from solved -> target must be 1.0
    env3, _ = RubikEnv.scramble(3, 5, random.Random(101))
    env4, _ = RubikEnv.scramble(4, 3, random.Random(102))
    ce = ChessEnv()

    obs_t = torch.tensor(
        [env0.encode_obs(), env1.encode_obs(), env3.encode_obs(), env4.encode_obs(), ce.encode_obs()],
        dtype=torch.long,
    )
    goal_t = torch.tensor(
        [env0.encode_goal(), env1.encode_goal(), env3.encode_goal(), env4.encode_goal(), ce.encode_goal(True)],
        dtype=torch.long,
    )
    dom_ids = torch.tensor([0, 0, 1, 2, 4], dtype=torch.long)
    t_dwin = torch.tensor([2.0, 1.0, 16.0, 4.0, 7.0], dtype=torch.float32)
    has_dist = torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0], dtype=torch.float32)

    eff_d, eff_hd, cnt = _compute_rubik_bellman_targets(
        bm, obs_t, goal_t, dom_ids, t_dwin, has_dist, use_amp=False, amp_dtype=torch.float32, max_rows=16, chunk_size=32
    )
    assert cnt == 4
    assert float(eff_d[0].item()) == pytest.approx(0.0, abs=1e-6)
    assert float(eff_d[1].item()) == pytest.approx(1.0, abs=1e-5)
    assert float(eff_hd[2].item()) == 1.0 and 1.5 <= float(eff_d[2].item()) <= 32.0
    assert float(eff_hd[3].item()) == 1.0 and 1.0 <= float(eff_d[3].item()) <= 32.0
    assert float(eff_d[4].item()) == pytest.approx(7.0, abs=1e-6)
    assert all(p.grad is None for p in bm.parameters())


def test_opponent_child_dagger_pairs_exact_pov_and_unshielded_loss(tmp_path: Path) -> None:
    rng = random.Random(2091)
    items = _generate_online_dagger_items(rng=rng, cache_dir=tmp_path, per_domain=6, v7_mode=True, max_alts=8)
    opp_items = [it for it in items if it.get("is_opponent_child")]
    assert len(opp_items) >= 4, "Expected opponent-child items across chess, chess960, and draughts100"

    opp_domains = {int(it["domain_id"]) for it in opp_items}
    assert 4 in opp_domains, "Expected chess (dom 4) opponent-child items"
    assert 5 in opp_domains, "Expected chess960 (dom 5) opponent-child items"
    assert 6 in opp_domains, "Expected draughts100 (dom 6) opponent-child items"

    # Match each opponent-child directly to its immediately preceding root item
    for idx, it in enumerate(items):
        if not it.get("is_opponent_child"):
            continue
        root = items[idx - 1]
        assert not root.get("is_opponent_child")
        assert int(root["domain_id"]) == int(it["domain_id"])
        assert it["is_2p"] is True
        assert it["is_tac"] is True
        assert it["has_hs"] is False
        assert all(v == 0 for v in it["hs"])
        assert float(it["val"]) == pytest.approx(-float(root["val"]), abs=1e-6)
        assert float(it["val"]) < 0.0, f"Expected negative POV value on losing opponent-child, got {it['val']}"
        assert it["oracle_act"] in it["legal"]
        assert all(a in it["legal"] for a in it["alts"])
        assert sum(p for _, p in it["prob_alts"]) == pytest.approx(1.0, abs=1e-5)

        if int(it["domain_id"]) in (4, 5):
            assert int(root["goal"][2]) == 76
            assert int(it["goal"][2]) == 76, "Expected canonical chess solver_to_move=True goal token 76 (no goal shortcut)"
        else:
            assert int(root["goal"][2]) == 73
            assert int(it["goal"][2]) == 73, "Expected canonical draughts100 solver_to_move=True goal token 73 (no goal shortcut)"
            assert int(it["obs"][52]) == 13, "Expected draughts100 opponent-child active_jump_square=-1 (token 13)"

    # Verify opponent-child rows stored in ring buffer preserve is_opponent_child flag in sample()
    ring = DomainStratifiedRingBuffer(capacity=400, max_alts=8)
    _replenish_online_dagger(ring, random.Random(2092), cache_dir=tmp_path, per_domain=4, v7_mode=True)
    samp = ring.sample(128, np.random.default_rng(7))
    assert "is_opponent_child" in samp and samp["is_opponent_child"].dtype == torch.bool
    assert bool(samp["is_opponent_child"].any().item())

    # Verify opponent-child rows are NOT shielded by quiet_chess even if is_quiet=True
    cfg = _tiny_cfg()
    m0 = SolverSystemTwoModel(cfg, seed=41)
    bs0 = OnlineSphericalEMeansBank(cfg.ks_clusters, cfg.latent_dimensions, seed=41)
    bo0 = OnlineSphericalEMeansBank(cfg.ko_clusters, cfg.operator_dimensions, seed=42)
    b_quiet_nonopp = _make_chess_phase2_batch(batch_size=4, is_quiet=True, is_opponent_child=False)
    b_quiet_opp = _make_chess_phase2_batch(batch_size=4, is_quiet=True, is_opponent_child=True)
    b_quiet_opp["goal"] = b_quiet_nonopp["goal"].clone()
    b_quiet_opp["val"] = b_quiet_nonopp["val"].clone()
    b_quiet_opp["cp_eval"] = b_quiet_nonopp["cp_eval"].clone()
    b_quiet_opp["wdl_z"] = b_quiet_nonopp["wdl_z"].clone()

    torch.manual_seed(77)
    m_a = copy.deepcopy(m0)
    rep_q = _phase2_step_v3(m_a, _make_adamw(m_a.parameters(), torch.device("cpu"), lr=1e-4), None, torch.float32, False, copy.deepcopy(bs0), copy.deepcopy(bo0), b_quiet_nonopp)
    torch.manual_seed(77)
    m_b = copy.deepcopy(m0)
    rep_o = _phase2_step_v3(m_b, _make_adamw(m_b.parameters(), torch.device("cpu"), lr=1e-4), None, torch.float32, False, copy.deepcopy(bs0), copy.deepcopy(bo0), b_quiet_opp)
    assert rep_o["p2_pi"] == pytest.approx(10.0 * rep_q["p2_pi"], rel=1e-4)


def test_head_l2_anchor_loss_exactness_and_drift_reduction() -> None:
    cfg = _tiny_cfg()
    model = SolverSystemTwoModel(cfg, seed=51)
    anchor = copy.deepcopy(model).eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    dev = torch.device("cpu")
    # 1. Identical weights -> exact 0.0
    l0 = _compute_head_l2_anchor_loss(model, anchor, weight=0.015, device=dev)
    assert float(l0.item()) == 0.0

    # 2. Perturb ONLY phase1.cond_encoder -> still exact 0.0 (strictly scoped to subgoal_expert/verifier/router)
    with torch.no_grad():
        model.phase1.cond_encoder.token_embed.weight.add_(0.5)
    l_bb = _compute_head_l2_anchor_loss(model, anchor, weight=0.015, device=dev)
    assert float(l_bb.item()) == 0.0

    # 3. Perturb subgoal_expert, verifier, router -> strictly positive exact 0.5 * w * ||delta||^2
    with torch.no_grad():
        model.subgoal_expert.gate.bias.add_(0.1)
        model.verifier.val_head.bias.add_(0.2)
        model.router.proj2.bias.add_(0.3)
    expected_sq = (
        model.subgoal_expert.gate.bias.numel() * 0.01
        + model.verifier.val_head.bias.numel() * 0.04
        + model.router.proj2.bias.numel() * 0.09
    )
    l_pert = _compute_head_l2_anchor_loss(model, anchor, weight=0.015, device=dev)
    assert float(l_pert.item()) == pytest.approx(0.5 * 0.015 * expected_sq, rel=1e-5)
    l_pert.backward()
    assert model.verifier.val_head.bias.grad is not None
    assert all(p.grad is None for p in anchor.parameters())

    # 4. Multi-step training with head_l2_anchor > 0 measurably reduces head drift vs 0.0
    m_base = SolverSystemTwoModel(cfg, seed=55)
    anc_base = copy.deepcopy(m_base).eval()
    for p in anc_base.parameters():
        p.requires_grad_(False)
    bs = OnlineSphericalEMeansBank(cfg.ks_clusters, cfg.latent_dimensions, seed=55)
    bo = OnlineSphericalEMeansBank(cfg.ko_clusters, cfg.operator_dimensions, seed=56)
    batch = _make_chess_phase2_batch(batch_size=4)

    def _run_drift(hl2: float) -> float:
        torch.manual_seed(88)
        m = copy.deepcopy(m_base)
        opt = _make_adamw(m.parameters(), dev, lr=5e-3)
        for _ in range(12):
            _phase2_step_v3(
                m, opt, None, torch.float32, False, copy.deepcopy(bs), copy.deepcopy(bo),
                copy.deepcopy(batch), anchor_model=anc_base, head_l2_anchor=hl2,
            )
        sq = 0.0
        for mod_name in ("subgoal_expert", "verifier", "router"):
            for pl, pa in zip(getattr(m, mod_name).parameters(), getattr(anc_base, mod_name).parameters()):
                sq += float(((pl.detach() - pa.detach()) ** 2).sum().item())
        return math.sqrt(sq)

    drift_free = _run_drift(0.0)
    drift_anchored = _run_drift(2.0)
    assert drift_anchored < drift_free * 0.85, f"Expected head_l2_anchor to reduce drift: {drift_anchored:.4f} vs {drift_free:.4f}"


def test_background_dagger_producer_lifecycle_determinism_and_teardown(tmp_path: Path) -> None:
    ring = DomainStratifiedRingBuffer(capacity=500, max_alts=8)
    with BackgroundDAggerProducer(
        cache_dir=tmp_path,
        per_domain=1,
        v7_mode=True,
        max_alts=8,
        seed=4242,
        max_queue=2,
    ) as prod:
        assert prod.is_alive
        deadline = time.perf_counter() + 15.0
        total_added = 0
        while total_added == 0 and time.perf_counter() < deadline:
            total_added += prod.drain_into(ring, max_batches=2)
            if total_added == 0:
                time.sleep(0.05)
        assert total_added >= 7
        assert prod.last_error is None
        counts = ring.domain_counts()
        for dom in range(7):
            assert counts[dom] >= 1, f"Expected domain {dom} populated by BackgroundDAggerProducer, got {counts}"
    # Context manager exit must stop cleanly with zero lingering thread
    assert not prod.is_alive

    # Deterministic seeding: two producers with same seed produce identical first batch
    p1 = BackgroundDAggerProducer(cache_dir=tmp_path, per_domain=1, v7_mode=True, max_alts=8, seed=777, max_queue=2).start()
    p2 = BackgroundDAggerProducer(cache_dir=tmp_path, per_domain=1, v7_mode=True, max_alts=8, seed=777, max_queue=2).start()
    try:
        b1: list[dict[str, Any]] = []
        b2: list[dict[str, Any]] = []
        deadline = time.perf_counter() + 15.0
        while (not b1 or not b2) and time.perf_counter() < deadline:
            if not b1:
                b1 = p1.drain_items(max_batches=1)
            if not b2:
                b2 = p2.drain_items(max_batches=1)
            if not b1 or not b2:
                time.sleep(0.05)
        assert len(b1) == len(b2) and len(b1) >= 7
        assert [x["obs"] for x in b1] == [x["obs"] for x in b2]
        assert [x["val"] for x in b1] == [x["val"] for x in b2]
    finally:
        p1.stop(timeout=5.0)
        p2.stop(timeout=5.0)
    assert not p1.is_alive and not p2.is_alive

    # Calling stop() twice or on exception never hangs
    with pytest.raises(RuntimeError, match="intentional"):
        with BackgroundDAggerProducer(cache_dir=tmp_path, per_domain=1, v7_mode=True, seed=99) as prod_err:
            assert prod_err.is_alive
            raise RuntimeError("intentional")
    assert not prod_err.is_alive
    prod_err.stop()


def test_resume_param_groups_move_phase1_world_model_to_backbone() -> None:
    cfg = _tiny_cfg()
    model = SolverSystemTwoModel(cfg, seed=61)
    aux_pi = torch.nn.Linear(cfg.latent_dimensions, ACTION_COUNT)
    aux_vd = torch.nn.Linear(cfg.latent_dimensions, 2)
    aux_phase = PieceCountPhaseValueHead(cfg.latent_dimensions)

    id_to_name = {id(p): n for n, p in model.named_parameters() if p.requires_grad}
    bb_fresh, hd_fresh = split_optimizer_param_groups(model, (aux_pi, aux_vd, aux_phase), resume_from=False)
    bb_res, hd_res = split_optimizer_param_groups(model, (aux_pi, aux_vd, aux_phase), resume_from=True)

    bb_fresh_names = {id_to_name[id(p)] for p in bb_fresh if id(p) in id_to_name}
    bb_res_names = {id_to_name[id(p)] for p in bb_res if id(p) in id_to_name}
    hd_res_names = {id_to_name[id(p)] for p in hd_res if id(p) in id_to_name}

    assert len(set(id(p) for p in bb_res) & set(id(p) for p in hd_res)) == 0
    assert len(bb_res) + len(hd_res) == len(bb_fresh) + len(hd_fresh)

    for moved_prefix in ("phase1.predictor.", "phase1.action_encoder.", "phase1.inverse_model."):
        matching = [n for n in id_to_name.values() if n.startswith(moved_prefix)]
        assert matching, f"Expected params under {moved_prefix}"
        assert all(n not in bb_fresh_names for n in matching)
        assert all(n in bb_res_names for n in matching)
        assert all(n not in hd_res_names for n in matching)

    # Heads like verifier/router/subgoal_expert remain in head_params
    assert any(n.startswith("verifier.") for n in hd_res_names)
    assert any(n.startswith("router.") for n in hd_res_names)
    assert any(n.startswith("subgoal_expert.") for n in hd_res_names)


def test_compile_state_dict_unwrap_run_tag_isolation_and_v8_corpus_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. CompiledSolverView numerical parity, clean state_dict, runtime fallback, and _orig_mod stripping
    cfg = _tiny_cfg()
    model = SolverSystemTwoModel(cfg, seed=71)
    bs = OnlineSphericalEMeansBank(cfg.ks_clusters, cfg.latent_dimensions, seed=71)
    bo = OnlineSphericalEMeansBank(cfg.ko_clusters, cfg.operator_dimensions, seed=72)
    dr = DepthRegulatorModule()
    bs.update(torch.randn(16, cfg.latent_dimensions))
    bo.update(torch.randn(16, cfg.operator_dimensions))

    view = CompiledSolverView(
        model,
        enable_compile=True,
        device=torch.device("cpu"),
        backend="eager",
        allow_cpu_compile=True,
    )
    assert view.is_compiled is True

    batch = _make_chess_phase2_batch(batch_size=3)
    lmask, _ = _build_legal_mask_and_policy_targets(batch["legal"], batch["alts"], batch["alt_p"])
    mot = torch.tensor([[0.7, 0.2, 1.0], [0.5, 0.3, 0.0], [0.9, 0.1, 1.0]], dtype=torch.float32)

    with torch.no_grad():
        z_c_e = model.phase1.cond_encoder(batch["obs"])
        z0_g_e = tv3.rms_norm0(torch.mean(model.phase1.goal_encoder.encode_goal_tokens(batch["goal"]), dim=1))
        z_s_e = model.project_goal_to_condition_space(z0_g_e)
        out_e = model.forward_step(z_c_e, z_s_e, z0_g_e, mot, bs, bo, subgoal_active=True)
        logits_e, _ = model.decode_policy(out_e["operator_vector"], lmask)

        z_c_c = view.encode_cond(batch["obs"])
        z0_g_c = tv3.rms_norm0(torch.mean(view.encode_goal(batch["goal"]), dim=1))
        z_s_c = model.project_goal_to_condition_space(z0_g_c)
        out_c, logits_c = view.forward_step_with_logits(z_c_c, z_s_c, z0_g_c, mot, bs, bo, lmask, subgoal_active=True)

    assert torch.allclose(out_c["value"], out_e["value"], atol=1e-5)
    assert torch.allclose(out_c["d_win"], out_e["d_win"], atol=1e-5)
    assert torch.allclose(out_c["updated_subgoal"], out_e["updated_subgoal"], atol=1e-5)
    finite_mask = torch.isfinite(logits_e)
    assert torch.allclose(logits_c[finite_mask], logits_e[finite_mask], atol=1e-5)

    # Underlying model state_dict and saved safetensors MUST have ZERO _orig_mod keys
    ckpt_dir = tmp_path / "compiled_ckpt"
    save_checkpoint(ckpt_dir, _unwrap_compiled(model), bs, bo, dr)
    saved_keys = set(load_safetensors(str(ckpt_dir / "model.safetensors")).keys())
    assert saved_keys and all("_orig_mod" not in k for k in saved_keys)
    reloaded, _, _, _, _ = load_checkpoint(ckpt_dir)
    assert set(dict(reloaded.named_parameters()).keys()) == set(dict(model.named_parameters()).keys())

    # clean_state_dict_for_checkpoint + _unwrap_compiled helpers handle wrapped modules safely
    dirty_sd = {"_orig_mod.phase1.cond_encoder._orig_mod.pos_embed": torch.zeros(1)}
    cleaned_sd = clean_state_dict_for_checkpoint(dirty_sd)
    assert list(cleaned_sd.keys()) == ["phase1.cond_encoder.pos_embed"]
    wrapper = types.SimpleNamespace(_orig_mod=types.SimpleNamespace(_orig_mod=model))
    assert _unwrap_compiled(wrapper) is model  # type: ignore[arg-type]

    # Runtime fallback to eager when first compiled call fails
    view_fb = CompiledSolverView(model, enable_compile=True, device=torch.device("cpu"), backend="eager", allow_cpu_compile=True)
    view_fb._verified_runtime = False

    def _boom(*_a, **_kw):
        raise RuntimeError("simulated triton failure")

    view_fb.cond_encoder = _boom
    z_fb = view_fb.encode_cond(batch["obs"])
    assert view_fb.is_compiled is False
    assert torch.allclose(z_fb, z_c_e, atol=1e-5)

    # 2. A100 batch-size & LR scaling & --run-tag isolation
    assert resolve_batch_size(0, vram_gb=80.0, a100_turbo=False) == 512
    assert resolve_batch_size(0, vram_gb=80.0, a100_turbo=True) == 1024
    assert resolve_batch_size(1024, vram_gb=40.0, a100_turbo=False) == 1024
    assert resolve_training_lr(1e-4, "cosine", "", batch_size=1024, scale_lr_by_bs=True) == pytest.approx(2e-4)
    assert resolve_training_lr(1e-4, "single_cycle", "ckpt", batch_size=1024, scale_lr_by_bs=True) == pytest.approx(1.2e-4)

    out_a, hf_a = resolve_run_paths(tmp_path / "shared_out", "", "a100_run_a")
    out_b, hf_b = resolve_run_paths(tmp_path / "shared_out", "", "a100_run_b")
    assert out_a != out_b and hf_a != hf_b
    assert out_a == tmp_path / "shared_out" / "a100_run_a"
    assert hf_a == "runs/a100_run_a"
    out_nodup, hf_nodup = resolve_run_paths(tmp_path / "shared_out" / "a100_run_a", "runs/a100_run_a", "a100_run_a")
    assert out_nodup == tmp_path / "shared_out" / "a100_run_a"
    assert hf_nodup == "runs/a100_run_a"

    # 3. corpus_v8 resolution, lazy import, fallback schema + canonical goal normalization, and 2-step train_v3
    ns_v8 = argparse.Namespace(corpus_version="v8", corpus_v8="", corpus_v7="", corpus_v6="", cache_dir=str(tmp_path))
    assert resolve_corpus_version(ns_v8) == ("v8", str(tmp_path / "corpus_v8.pt"))

    heldout_path = tmp_path / "heldout_280.pkl"
    build_or_load_heldout_280(heldout_path, episodes_per_bucket=1, seed=20261203)
    tiny_quotas = {d: (4, 12) for d in V6_DOMAINS}
    v7_obj, v7_path = build_or_load_corpus_v7(
        cache_dir=tmp_path / "c7",
        profile="smoke",
        quotas=tiny_quotas,
        workers=1,
        sf_depth=2,
        draughts_depth=2,
        auto_install_stockfish=False,
        output_filename="corpus_v7_tiny.pt",
        heldout_cache_path=heldout_path,
    )
    # Synthesize a v8-schema .pt with is_opponent_child flags on chess & draughts100 rows
    v8_obj = copy.deepcopy(v7_obj)
    n_p2 = v8_obj["p2_policy_value"]["obs"].shape[0]
    opp_flags = torch.zeros((n_p2,), dtype=torch.bool)
    ch_rows = torch.nonzero(v8_obj["p2_policy_value"]["domain_id"] == 4, as_tuple=False).squeeze(-1)[:5]
    dr_rows = torch.nonzero(v8_obj["p2_policy_value"]["domain_id"] == 6, as_tuple=False).squeeze(-1)[:5]
    opp_flags[ch_rows] = True
    opp_flags[dr_rows] = True
    v8_obj["p2_policy_value"]["is_opponent_child"] = opp_flags
    v8_obj["p2_policy_value"]["is_tactical"] = opp_flags.clone()
    v8_obj["meta"]["schema_version"] = 8
    v8_path = tmp_path / "corpus_v8_smoke.pt"
    torch.save(v8_obj, str(v8_path))

    # Fallback loader (without corpus_v8 module installed) preserves p2_is_opponent_child & keeps canonical goal[2]
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "corpus_v8", None)
        loaded_fb = _load_corpus_v8(v8_path, cache_dir=tmp_path, corpus_profile="smoke")
    assert "p2_is_opponent_child" in loaded_fb
    assert int(loaded_fb["p2_is_opponent_child"].sum().item()) == 10
    assert (loaded_fb["p2_goal"][ch_rows, 2] == 76).all()
    assert (loaded_fb["p2_goal"][dr_rows, 2] == 73).all()

    # Stale 82/74 goal[2] tokens in a pre-baked dict are normalized back to canonical 76/73
    stale_fb = copy.deepcopy(loaded_fb)
    stale_fb["p2_goal"][ch_rows, 2] = 82
    stale_fb["p2_goal"][dr_rows, 2] = 74
    norm_fb = _apply_v8_opponent_child_schema(stale_fb)
    assert (norm_fb["p2_goal"][ch_rows, 2] == 76).all()
    assert (norm_fb["p2_goal"][dr_rows, 2] == 73).all()

    # Lazy import path: inject a fake corpus_v8 module and confirm _load_corpus_v8 calls it
    called_v8_loader: list[Path] = []
    fake_cv8 = types.ModuleType("corpus_v8")

    def _fake_load_v8(path: str | Path) -> dict[str, torch.Tensor]:
        called_v8_loader.append(Path(path))
        return copy.deepcopy(loaded_fb)

    fake_cv8.load_corpus_v8_for_trainer = _fake_load_v8  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "corpus_v8", fake_cv8)
    loaded_lazy = _load_corpus_v8(v8_path, cache_dir=tmp_path, corpus_profile="smoke")
    assert called_v8_loader == [v8_path]
    assert int(loaded_lazy["p2_is_opponent_child"].sum().item()) == 10

    # End-to-end 2-step CPU train_v3 with --corpus-version v8 + --run-tag + --bellman-cadence + --head-l2-anchor
    out_base = tmp_path / "v8_runs"
    args_v8 = argparse.Namespace(
        cache_dir=str(tmp_path),
        output_dir=str(out_base),
        run_tag="exp_v8_smoke",
        resume_from="",
        hf_repo="goodmai/basalt-ts-v3-solver",
        push_hf=False,
        best_hf_root_floor=-1.0,
        hf_run_prefix="",
        hf_backup_interval=0,
        reexport_all_milestones=False,
        p1_total=0,
        p2_total=0,
        boost_corpus=False,
        boost_chess_total=0,
        boost_rubik_total=0,
        corpus_version="v8",
        corpus_v5="",
        corpus_v6="",
        corpus_v7="",
        corpus_v8=str(v8_path),
        corpus_profile="smoke",
        bellman_vi=True,
        no_bellman_vi=False,
        bellman_weight=0.55,
        bellman_cadence=2,
        nnue_lambda=0.80,
        nnue_cp_scale=410.0,
        nnue_gamma=2.5,
        ema_anchor_weight=0.10,
        head_l2_anchor=0.015,
        draughts_floor=0.95,
        eval_step0=False,
        shadow_eval=False,
        use_gumbel_muzero=True,
        use_pgx_selfplay=False,
        no_selfplay_updates=True,
        no_async_dagger=True,
        gumbel_sims=4,
        pgx_batch_size=4,
        full_reductions=0,
        eval_per_bucket=1,
        dev_per_bucket=1,
        warm_steps=1,
        max_steps=2,
        min_steps_before_early_stop=100,
        eval_interval=2,
        batch_size=8,
        compile=True,
        a100_turbo=True,
        scale_lr_by_bs=False,
        router_bias_cadence=2,
        latent_dim=384,
        lr=1e-4,
        lr_schedule="single_cycle",
        polyak_start=10,
        polyak_decay=0.99,
        eval_rubik_nodes=16,
        stress_rubik_nodes=16,
        skip_final_stress=True,
        eval_board_sims=8,
        seed=42,
    )
    train_v3(args_v8)
    iso_dir = out_base / "exp_v8_smoke"
    assert (iso_dir / "model.safetensors").exists()
    assert (iso_dir / "aux_heads.safetensors").exists()
    assert (iso_dir / "eval_metrics.json").exists()
    assert not (out_base / "model.safetensors").exists(), "Expected run-tag isolation inside output_dir/run_tag"
    v8_keys = set(load_safetensors(str(iso_dir / "model.safetensors")).keys())
    assert all("_orig_mod" not in k for k in v8_keys)


def test_warmstart_anchoring_best_solve_guard_aux_detach_and_dagger_pawn_scale(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    cfg = _tiny_cfg()
    dev = torch.device("cpu")
    model = SolverSystemTwoModel(cfg, seed=81)
    anchor = copy.deepcopy(model).eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    # 1. Policy & backbone L2-SP anchor exactness + backward grad isolation
    assert float(_compute_policy_and_backbone_l2_anchor_loss(model, anchor, 0.02, 0.005, dev).item()) == 0.0
    with torch.no_grad():
        model.tactical_experts[0].fc1.bias.add_(0.1)
        model.structural_experts[0].out_proj.bias.add_(0.2)
        model.goal_projector.bias.add_(0.3)
        model.phase1.cross_synth.cond_expand.bias.add_(0.4)
        model.phase1.action_classifier.log_scale.add_(0.5)
        model.phase1.cond_encoder.token_embed.weight.add_(0.05)
        model.phase1.goal_encoder.goal_embed.weight.add_(0.05)
    exp_pol = (
        model.tactical_experts[0].fc1.bias.numel() * 0.01
        + model.structural_experts[0].out_proj.bias.numel() * 0.04
        + model.goal_projector.bias.numel() * 0.09
        + model.phase1.cross_synth.cond_expand.bias.numel() * 0.16
        + model.phase1.action_classifier.log_scale.numel() * 0.25
    )
    exp_bb = (
        model.phase1.cond_encoder.token_embed.weight.numel() * 0.0025
        + model.phase1.goal_encoder.goal_embed.weight.numel() * 0.0025
    )
    l_pol_bb = _compute_policy_and_backbone_l2_anchor_loss(model, anchor, 0.02, 0.005, dev)
    assert float(l_pol_bb.item()) == pytest.approx(0.5 * 0.02 * exp_pol + 0.5 * 0.005 * exp_bb, rel=1e-4)
    l_pol_bb.backward()
    assert model.phase1.action_classifier.log_scale.grad is not None
    assert model.phase1.cond_encoder.token_embed.weight.grad is not None
    assert all(p.grad is None for p in anchor.parameters())

    # 2. _RESUME_BACKBONE_PREFIXES moves policy/conditioning stack into backbone_params while keeping verifier/router/subgoal in head_params
    m_grp = SolverSystemTwoModel(cfg, seed=82)
    aux_pi = torch.nn.Linear(cfg.latent_dimensions, ACTION_COUNT)
    aux_vd = torch.nn.Linear(cfg.latent_dimensions, 2)
    aux_phase = PieceCountPhaseValueHead(cfg.latent_dimensions)
    id_to_name = {id(p): n for n, p in m_grp.named_parameters() if p.requires_grad}
    bb_res, hd_res = split_optimizer_param_groups(m_grp, (aux_pi, aux_vd, aux_phase), resume_from=True)
    bb_names = {id_to_name[id(p)] for p in bb_res if id(p) in id_to_name}
    hd_names = {id_to_name[id(p)] for p in hd_res if id(p) in id_to_name}
    for pol_prefix in ("phase1.cross_synth.", "phase1.action_classifier.", "goal_projector.", "tactical_experts.", "structural_experts."):
        matched = [n for n in id_to_name.values() if n.startswith(pol_prefix)]
        assert matched and all(n in bb_names and n not in hd_names for n in matched)
    for hd_prefix in ("verifier.", "router.", "subgoal_expert."):
        matched = [n for n in id_to_name.values() if n.startswith(hd_prefix)]
        assert matched and all(n in hd_names and n not in bb_names for n in matched)

    # 3. detach_aux_backbone=True completely blocks aux_pi_head / aux_vd_head gradients from reaching cond_encoder
    def _cond_grad_for_aux_scale(aux_scale: float, detach_aux: bool) -> torch.Tensor:
        torch.manual_seed(101)
        m_t = SolverSystemTwoModel(cfg, seed=83)
        a_pi = torch.nn.Linear(cfg.latent_dimensions, ACTION_COUNT)
        a_vd = torch.nn.Linear(cfg.latent_dimensions, 2)
        with torch.no_grad():
            a_pi.weight.mul_(aux_scale)
            a_pi.bias.fill_(aux_scale)
            a_vd.weight.mul_(aux_scale)
            a_vd.bias.fill_(aux_scale)
        bs = OnlineSphericalEMeansBank(cfg.ks_clusters, cfg.latent_dimensions, seed=83)
        bo = OnlineSphericalEMeansBank(cfg.ko_clusters, cfg.operator_dimensions, seed=84)
        batch = _make_chess_phase2_batch(batch_size=4)
        g_holder: dict[str, torch.Tensor] = {}

        def _cap_grad(grad: torch.Tensor) -> torch.Tensor:
            g_holder["g"] = grad.detach().clone()
            return grad

        h = m_t.phase1.cond_encoder.token_embed.weight.register_hook(_cap_grad)
        try:
            _phase2_step_v3(
                m_t,
                _make_adamw(list(m_t.parameters()) + list(a_pi.parameters()) + list(a_vd.parameters()), dev, lr=1e-4),
                None,
                torch.float32,
                False,
                bs,
                bo,
                batch,
                aux_pi_head=a_pi,
                aux_vd_head=a_vd,
                detach_aux_backbone=detach_aux,
            )
        finally:
            h.remove()
        return g_holder["g"]

    g_det_0 = _cond_grad_for_aux_scale(0.0, detach_aux=True)
    g_det_big = _cond_grad_for_aux_scale(5.0, detach_aux=True)
    assert torch.allclose(g_det_0, g_det_big, atol=1e-6), "detach_aux_backbone=True must isolate cond_encoder from aux heads"
    g_nodet_0 = _cond_grad_for_aux_scale(0.0, detach_aux=False)
    g_nodet_big = _cond_grad_for_aux_scale(5.0, detach_aux=False)
    assert float((g_nodet_big - g_nodet_0).abs().max().item()) > 1e-4

    # 4. Online DAgger known_best pawn scale on mate-in-1 (diff_c=1) keeps prob_alts[0][1] > 0.90
    dag_items = _generate_online_dagger_items(
        rng=random.Random(1234), cache_dir=tmp_path, per_domain=8, v7_mode=True, max_alts=8
    )
    mate1_roots = [
        it
        for it in dag_items
        if (not it.get("is_opponent_child"))
        and int(it["domain_id"]) in (4, 5)
        and float(it["val"]) >= 0.999
        and float(it["dist"]) <= 1.5
        and len(it["legal"]) >= 2
        and len(it["prob_alts"]) >= 2
    ]
    assert mate1_roots, "Expected at least one multi-alternative mate-in-1 DAgger root item"
    assert any(
        sum(1 for _, p in m_it["prob_alts"] if p >= 0.05) == 1 and float(m_it["prob_alts"][0][1]) > 0.90
        for m_it in mate1_roots
    ), f"Expected at least one unique mate-in-1 item with top prob > 0.90, got {[m['prob_alts'] for m in mate1_roots]}"
    for m_it in mate1_roots:
        mate_mass = sum(float(p) for _, p in m_it["prob_alts"] if p >= 0.05)
        assert mate_mass > 0.95, f"Expected sharp mate-in-1 total probability mass > 0.95, got {m_it['prob_alts']}"

    # 5. Warm-start best_solve guard + frozen banks + router bias freeze + anchor preservation in train_v3
    heldout_path = tmp_path / "heldout_280.pkl"
    build_or_load_heldout_280(heldout_path, episodes_per_bucket=1, seed=20261203)
    tiny_quotas = {d: (4, 12) for d in V6_DOMAINS}
    v7_obj, _ = build_or_load_corpus_v7(
        cache_dir=tmp_path / "c7_ws",
        profile="smoke",
        quotas=tiny_quotas,
        workers=1,
        sf_depth=2,
        draughts_depth=2,
        auto_install_stockfish=False,
        output_filename="corpus_v7_tiny.pt",
        heldout_cache_path=heldout_path,
    )
    v8_obj = copy.deepcopy(v7_obj)
    v8_obj["p2_policy_value"]["is_opponent_child"] = torch.zeros((v8_obj["p2_policy_value"]["obs"].shape[0],), dtype=torch.bool)
    v8_obj["p2_policy_value"]["is_tactical"] = torch.zeros((v8_obj["p2_policy_value"]["obs"].shape[0],), dtype=torch.bool)
    v8_obj["meta"]["schema_version"] = 8
    v8_path = tmp_path / "corpus_v8_ws.pt"
    torch.save(v8_obj, str(v8_path))

    src_ckpt = tmp_path / "root_ckpt"
    bs_src = OnlineSphericalEMeansBank(cfg.ks_clusters, cfg.latent_dimensions, seed=91)
    bo_src = OnlineSphericalEMeansBank(cfg.ko_clusters, cfg.operator_dimensions, seed=92)
    bs_src.update(torch.randn(cfg.ks_clusters + 4, cfg.latent_dimensions))
    bo_src.update(torch.randn(cfg.ko_clusters + 4, cfg.operator_dimensions))
    dr_src = DepthRegulatorModule()
    m_src = SolverSystemTwoModel(cfg, seed=91)
    save_checkpoint(src_ckpt, m_src, bs_src, bo_src, dr_src)
    (src_ckpt / "eval_metrics.json").write_text(json.dumps({"overall": {"solve_rate": 0.99}}), encoding="utf-8")
    src_ref_m, _, _, _, _ = load_checkpoint(src_ckpt, device=dev)
    src_ref_params = {n: p.detach().clone() for n, p in src_ref_m.named_parameters()}

    observed: dict[str, Any] = {}
    orig_p2_step = tv3._phase2_step_v3

    def _spy_p2_step(*p_args, **p_kwargs):
        bs_arg = p_args[5]
        bo_arg = p_args[6]
        anc_m = p_kwargs.get("anchor_model")
        observed["bank_s_frozen"] = bool(bs_arg.is_frozen)
        observed["bank_o_frozen"] = bool(bo_arg.is_frozen)
        observed["update_router_bias"] = bool(p_kwargs.get("update_router_bias"))
        observed["detach_aux_backbone"] = bool(p_kwargs.get("detach_aux_backbone"))
        observed["policy_l2_anchor"] = float(p_kwargs.get("policy_l2_anchor", 0.0))
        observed["backbone_l2_anchor"] = float(p_kwargs.get("backbone_l2_anchor", 0.0))
        observed["anchor_kl_scale"] = float(p_kwargs.get("anchor_kl_scale", 1.0))
        if anc_m is not None:
            observed["anchor_matches_src"] = all(
                torch.equal(p.detach().cpu(), src_ref_params[n])
                for n, p in _unwrap_compiled(anc_m).named_parameters()
                if n in src_ref_params
            )
        return orig_p2_step(*p_args, **p_kwargs)

    monkeypatch.setattr(tv3, "_phase2_step_v3", _spy_p2_step)

    out_ws = tmp_path / "ws_out"
    args_ws = argparse.Namespace(
        cache_dir=str(tmp_path),
        output_dir=str(out_ws),
        run_tag="ws_guard",
        resume_from=str(src_ckpt),
        hf_repo="goodmai/basalt-ts-v3-solver",
        push_hf=False,
        best_hf_root_floor=-1.0,
        hf_run_prefix="",
        hf_backup_interval=0,
        reexport_all_milestones=False,
        p1_total=0,
        p2_total=0,
        boost_corpus=False,
        boost_chess_total=0,
        boost_rubik_total=0,
        corpus_version="v8",
        corpus_v5="",
        corpus_v6="",
        corpus_v7="",
        corpus_v8=str(v8_path),
        corpus_profile="smoke",
        bellman_vi=True,
        no_bellman_vi=False,
        bellman_weight=-1.0,
        bellman_cadence=2,
        nnue_lambda=0.80,
        nnue_cp_scale=410.0,
        nnue_gamma=2.5,
        ema_anchor_weight=0.50,
        head_l2_anchor=0.02,
        draughts_floor=0.95,
        eval_step0=True,
        shadow_eval=False,
        use_gumbel_muzero=True,
        use_pgx_selfplay=False,
        no_selfplay_updates=True,
        no_async_dagger=True,
        gumbel_sims=4,
        pgx_batch_size=4,
        full_reductions=0,
        eval_per_bucket=1,
        dev_per_bucket=1,
        warm_steps=0,
        max_steps=2,
        min_steps_before_early_stop=100,
        eval_interval=2,
        batch_size=8,
        compile=False,
        a100_turbo=False,
        scale_lr_by_bs=False,
        router_bias_cadence=1,
        latent_dim=32,
        lr=2e-5,
        lr_schedule="single_cycle",
        polyak_start=10,
        polyak_decay=0.99,
        eval_rubik_nodes=16,
        stress_rubik_nodes=16,
        skip_final_stress=True,
        eval_board_sims=8,
        seed=42,
    )
    train_v3(args_ws)
    out_log = capsys.readouterr().out
    assert observed["bank_s_frozen"] is True
    assert observed["bank_o_frozen"] is True
    assert observed["update_router_bias"] is False
    assert observed["detach_aux_backbone"] is True
    assert observed["policy_l2_anchor"] == pytest.approx(0.02)
    assert observed["backbone_l2_anchor"] == pytest.approx(0.005)
    assert observed["anchor_kl_scale"] == pytest.approx(2.5)
    assert observed["anchor_matches_src"] is True
    assert "Keeping anchor & best checkpoint at 99.00%" in out_log
    saved_meta = json.loads((out_ws / "ws_guard" / "eval_metrics.json").read_text(encoding="utf-8"))
    assert saved_meta.get("checkpoint") == "step-0000"


def test_no_chess_heuristic_dagger_and_anchored_phase1_step(tmp_path: Path) -> None:
    rng = random.Random(20261206)
    items = _generate_online_dagger_items(
        rng=rng,
        cache_dir=tmp_path,
        per_domain=3,
        v7_mode=True,
        max_alts=6,
        include_chess_heuristic=False,
    )
    dom_counts: dict[int, int] = {}
    for it in items:
        d = int(it["domain_id"])
        dom_counts[d] = dom_counts.get(d, 0) + 1
    assert dom_counts.get(4, 0) == 0
    assert dom_counts.get(5, 0) == 0
    for r_dom in (0, 1, 2, 3, 6):
        assert dom_counts.get(r_dom, 0) > 0

    ring = DomainStratifiedRingBuffer(capacity=128, max_alts=6)
    for it in items:
        ring.add(**it)
    sampled = ring.sample(16, np.random.default_rng(7), domain_weights=np.full((7,), 1.0 / 7.0))
    assert int(sampled["obs"].shape[0]) == 16
    assert bool(((sampled["domain_id"] != 4) & (sampled["domain_id"] != 5)).all())

    cfg = UnifiedSolverConfig(latent_dimensions=32, operator_dimensions=16, cond_layers=1, goal_layers=1, ks_clusters=4, ko_clusters=4)
    dev = torch.device("cpu")
    torch.manual_seed(11)
    m_free = SolverSystemTwoModel(cfg, seed=11).to(dev)
    m_anc = copy.deepcopy(m_free).to(dev)
    anc_ref = copy.deepcopy(m_free).to(dev).eval()
    for p in anc_ref.parameters():
        p.requires_grad_(False)

    opt_free = _make_adamw([p for p in m_free.parameters() if p.requires_grad], device=dev, lr=5e-3)
    opt_anc = _make_adamw([p for p in m_anc.parameters() if p.requires_grad], device=dev, lr=5e-3)
    bs_free = OnlineSphericalEMeansBank(cfg.ks_clusters, cfg.latent_dimensions, seed=3, device=dev)
    bo_free = OnlineSphericalEMeansBank(cfg.ko_clusters, cfg.operator_dimensions, seed=4, device=dev)
    bs_anc = copy.deepcopy(bs_free)
    bo_anc = copy.deepcopy(bo_free)

    b_sz = 4
    p1_batch = {
        "tokens": torch.randint(1, 20, (b_sz, 5, OBS_LENGTH), dtype=torch.long),
        "goals": torch.randint(1, 20, (b_sz, GOAL_LENGTH), dtype=torch.long),
        "actions": torch.randint(0, 18, (b_sz, 4), dtype=torch.long),
        "turn_changed": torch.zeros((b_sz, 4), dtype=torch.float32),
        "valid_transition": torch.ones((b_sz, 4), dtype=torch.float32),
        "valid_macro": torch.ones((b_sz, 3), dtype=torch.float32),
        "valid_terminal": torch.zeros((b_sz,), dtype=torch.float32),
        "terminal_index": torch.zeros((b_sz,), dtype=torch.long),
        "winner_to_move": torch.ones((b_sz, 5), dtype=torch.float32),
        "loser_to_move": torch.zeros((b_sz, 5), dtype=torch.float32),
        "is_two_player": torch.zeros((b_sz,), dtype=torch.float32),
    }

    for _ in range(3):
        _phase1_step_v3(m_free, opt_free, None, torch.float32, False, bs_free, bo_free, p1_batch, 4, 0.995)
        _phase1_step_v3(
            m_anc,
            opt_anc,
            None,
            torch.float32,
            False,
            bs_anc,
            bo_anc,
            p1_batch,
            4,
            0.995,
            anchor_model=anc_ref,
            policy_l2_anchor=5.0,
            backbone_l2_anchor=1.25,
            act_loss_weight=0.05,
        )

    def _drift(live_m: SolverSystemTwoModel) -> float:
        tot = 0.0
        for p1, p0 in zip(live_m.parameters(), anc_ref.parameters()):
            tot += float(((p1.detach() - p0.detach()) ** 2).sum().item())
        return tot

    assert _drift(m_anc) < _drift(m_free)
    assert math.isfinite(_drift(m_anc))

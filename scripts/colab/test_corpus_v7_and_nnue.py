from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import chess
import numpy as np
import pytest
import torch
from safetensors.torch import load_file as load_safetensors

sys.path.insert(0, str(Path(__file__).resolve().parent))

from corpus_v3 import BUCKETS, build_or_load_heldout_280
from corpus_v7 import V7_QUIET_THRESHOLD_CP, build_or_load_corpus_v7, load_corpus_v7_for_trainer
from envs_unified import (
    ACTION_COUNT,
    OBS_LENGTH,
    ChessEnv,
    Draughts100Env,
    RubikEnv,
    chess_phase_bucket,
    chess_piece_count,
    native_chess_qsearch,
    rubik_inverse_action,
    solve_draughts100_qsearch,
)
from eval_metrics_10 import evaluate_draughts100_hard_shadow, evaluate_v3_checkpoint
from solver_model import (
    DepthRegulatorModule,
    OnlineSphericalEMeansBank,
    PieceCountPhaseValueHead,
    SolverSystemTwoModel,
    UnifiedSolverConfig,
    compute_chess_piece_count_and_bucket,
    export_parity_fixture,
    load_aux_heads,
    load_checkpoint,
    nnue_interpolated_target_and_loss,
    save_aux_heads,
    save_checkpoint,
)
import train_solver_v3 as tv3
from train_solver_v3 import (
    DAggerBuffer,
    DomainStratifiedRingBuffer,
    _compute_rubik_bellman_targets,
    _phase2_step_v3,
    _replenish_online_dagger,
    train_v3,
)
from verify_corpus_v7 import verify_corpus_v7


def test_draughts100_qsearch_multi_jump_and_promotion() -> None:
    # Forced double-jump: white man on row 5 col 4 -> captures black men via middle landing -> active_jump_square
    from envs_unified import _draughts_coords

    sq_to_rc, rc_to_sq = _draughts_coords()
    board = [0] * 50
    w_sq = rc_to_sq[(6, 3)]
    b1_sq = rc_to_sq[(5, 4)]
    b2_sq = rc_to_sq[(3, 6)]
    board[w_sq] = 1
    board[b1_sq] = 3
    board[b2_sq] = 3
    board[rc_to_sq[(0, 9)]] = 3

    env = Draughts100Env(board=board)
    legal = env.legal_actions()
    assert len(legal) >= 1
    act1, val1 = solve_draughts100_qsearch(env, depth=4, max_q_depth=6)
    assert act1 in legal
    assert val1 > 1.0

    _, changed1 = env.step(act1)
    assert changed1 is False
    assert env.active_jump_square >= 0
    legal2 = env.legal_actions()
    assert len(legal2) == 1
    act2, val2 = solve_draughts100_qsearch(env, depth=4, max_q_depth=6)
    assert act2 == legal2[0]
    _, changed2 = env.step(act2)
    assert changed2 is True
    assert env.active_jump_square == -1
    assert val2 > 0.0

    # Quiet ply draw limit (80 quiet plies = draw) respected without crash
    draw_b = [0] * 50
    draw_b[0] = 2
    draw_b[49] = 4
    d_env = Draughts100Env(board=draw_b, quiet_plies=80)
    assert d_env.outcome == "draw"
    a_draw, _ = solve_draughts100_qsearch(d_env, depth=3, max_q_depth=4)
    assert a_draw is None


def test_chess_piece_count_bucket_and_native_qsearch() -> None:
    start_env = ChessEnv()
    assert chess_piece_count(start_env.board) == 32
    assert chess_phase_bucket(start_env.board) == 7

    end_board = chess.Board("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1")
    end_env = ChessEnv(board=end_board)
    assert chess_piece_count(end_env.board) == 3
    assert chess_phase_bucket(end_env.board) == 0

    r_env, _ = RubikEnv.scramble(2, 2, random.Random(11))
    obs_batch = torch.tensor(
        [start_env.encode_obs(), end_env.encode_obs(), r_env.encode_obs()],
        dtype=torch.long,
    )
    pc_t, bkt_t, is_c = compute_chess_piece_count_and_bucket(obs_batch)
    assert pc_t.tolist() == [32, 3, 0]
    assert bkt_t.tolist() == [7, 0, 0]
    assert is_c.tolist() == [True, True, False]

    # Quiet starting board vs hanging Queen position
    q_start = native_chess_qsearch(start_env.board, max_q_depth=4)
    assert abs(q_start) <= 50.0

    hanging_q = chess.Board("4k3/8/8/3q4/4P3/8/8/3QK3 w - - 0 1")
    q_hang = native_chess_qsearch(hanging_q, max_q_depth=4)
    # White Pawn/Queen can capture Black Queen; QSearch sees tactical gain >> 65 cp over material equality
    assert q_hang > 400.0


def test_piece_count_phase_head_and_nnue_loss_calibration() -> None:
    head = PieceCountPhaseValueHead(128, hidden_dimensions=64)
    feats = torch.randn(16, 128)
    buckets = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 0, 2, 4, 6, 1, 3, 5, 7], dtype=torch.long)
    sc, wdl = head(feats, buckets)
    assert sc.shape == (16,)
    assert wdl.shape == (16, 3)

    # Check exact NNUE interpolation + convergence to non-saturated calibrated win_prob
    cp_eval = torch.tensor([0.0, 410.0, -410.0, 9900.0, -9900.0], dtype=torch.float32)
    wdl_z = torch.tensor([0.5, 0.9, 0.1, 1.0, 0.0], dtype=torch.float32)
    logit_p = torch.zeros(5, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([logit_p], lr=0.25)
    for _ in range(180):
        pred_p = torch.sigmoid(logit_p)
        target_p, pwr_l, bce_l = nnue_interpolated_target_and_loss(
            pred_p, cp_eval, wdl_z, lam=0.80, cp_scale=410.0, gamma=2.5
        )
        loss = (6.0 * pwr_l + 0.15 * bce_l).mean()
        assert torch.isfinite(loss)
        opt.zero_grad()
        loss.backward()
        assert torch.isfinite(logit_p.grad).all()
        opt.step()

    with torch.no_grad():
        final_p = torch.sigmoid(logit_p)
        expected_p = 0.80 * torch.sigmoid(torch.clamp(cp_eval / 410.0, -12.0, 12.0)) + 0.20 * wdl_z
        assert torch.max(torch.abs(final_p - expected_p)).item() < 0.03
        assert float(final_p[1].item()) < 0.99  # Calibrated, NOT collapsed to hard +1.0!


def test_corpus_v7_smoke_and_negative_invariants(tmp_path: Path) -> None:
    heldout_path = tmp_path / "heldout_280.pkl"
    build_or_load_heldout_280(heldout_path, episodes_per_bucket=4, seed=20261203)

    corpus_obj, corpus_path = build_or_load_corpus_v7(
        cache_dir=tmp_path,
        profile="smoke",
        workers=2,
        sf_depth=6,
        draughts_depth=3,
        auto_install_stockfish=False,
        output_filename="corpus_v7_smoke.pt",
        heldout_cache_path=heldout_path,
    )
    rep = verify_corpus_v7(corpus_path, heldout_cache_path=heldout_path, run_terminal_reward_check=True)
    assert rep["n_p1"] == 700
    assert rep["n_p2"] == 1400
    assert rep["heldout_overlap"] == 0
    for c_dom in ("chess", "chess960"):
        st = rep["chess_nnue_stats"][c_dom]
        assert 0.78 <= st["quiet_frac"] <= 0.95
        assert 0.05 <= st["mlh_frac"] <= 0.22
        assert st["win_frac"] >= 0.18 and st["loss_frac"] >= 0.18

    # Negative 1: noisy chess position violating |cp - qsearch| <= 65 cp inside is_quiet=True
    bad_noisy = copy.deepcopy(corpus_obj)
    c_idx = int((bad_noisy["p2_policy_value"]["is_quiet"] & (bad_noisy["p2_policy_value"]["domain_id"] == 4)).nonzero(as_tuple=False)[0].item())
    bad_noisy["p2_policy_value"]["qsearch_cp"][c_idx] = bad_noisy["p2_policy_value"]["cp_eval"][c_idx] + (V7_QUIET_THRESHOLD_CP + 40.0)
    try:
        verify_corpus_v7(bad_noisy, heldout_cache_path=heldout_path, run_terminal_reward_check=False)
        raise AssertionError("Expected verify_corpus_v7 to reject noisy quiet chess row")
    except RuntimeError:
        pass

    # Negative 2: composed mate #10 (>= 5000 cp) leaked into quiet value pool
    bad_mate = copy.deepcopy(corpus_obj)
    bad_mate["p2_policy_value"]["cp_eval"][c_idx] = 9500.0
    bad_mate["p2_policy_value"]["qsearch_cp"][c_idx] = 9500.0
    try:
        verify_corpus_v7(bad_mate, heldout_cache_path=heldout_path, run_terminal_reward_check=False)
        raise AssertionError("Expected verify_corpus_v7 to reject mate >= 5000 cp in quiet pool")
    except RuntimeError:
        pass

    # Negative 3: Rubik subgoal horizon > 8
    bad_hs = copy.deepcopy(corpus_obj)
    r_idx = int(((bad_hs["p2_policy_value"]["domain_id"] <= 3) & bad_hs["p2_policy_value"]["has_hs"]).nonzero(as_tuple=False)[0].item())
    bad_hs["p2_policy_value"]["hs_horizon"][r_idx] = 12
    try:
        verify_corpus_v7(bad_hs, heldout_cache_path=heldout_path, run_terminal_reward_check=False)
        raise AssertionError("Expected verify_corpus_v7 to reject hs_horizon > 8")
    except RuntimeError:
        pass

    # Negative 4: Rubik P1 adjacent inverse move pair
    bad_inv = copy.deepcopy(corpus_obj)
    p1_r_idx = int((bad_inv["p1_transitions"]["domain_id"] <= 3).nonzero(as_tuple=False)[0].item())
    a0 = int(bad_inv["p1_transitions"]["action_seq"][p1_r_idx, 0].item())
    bad_inv["p1_transitions"]["action_seq"][p1_r_idx, 1] = rubik_inverse_action(a0)
    bad_inv["p1_transitions"]["step_mask"][p1_r_idx, 1] = True
    try:
        verify_corpus_v7(bad_inv, heldout_cache_path=heldout_path, run_terminal_reward_check=False)
        raise AssertionError("Expected verify_corpus_v7 to reject adjacent inverse Rubik moves")
    except RuntimeError:
        pass


def test_bellman_vi_targets_no_grad_and_terminal_exactness() -> None:
    cfg = UnifiedSolverConfig.v3_384()
    bellman_ema = SolverSystemTwoModel(cfg, seed=11).eval()
    for p in bellman_ema.parameters():
        p.requires_grad_(False)

    # Row 0: Rubik 2x2 exactly 1 move from solved -> Bellman target MUST equal 1.0!
    env1 = RubikEnv(2)
    env1.step(0)
    # Row 1: Rubik 3x3 depth 4 with has_dist=False -> Bellman VI assigns finite distance >= 1.5
    env3, _ = RubikEnv.scramble(3, 4, random.Random(31))
    # Row 2: Draughts100 -> untouched by Rubik Bellman VI
    denv = Draughts100Env()

    obs_t = torch.tensor([env1.encode_obs(), env3.encode_obs(), denv.encode_obs()], dtype=torch.long)
    goal_t = torch.tensor([env1.encode_goal(), env3.encode_goal(), denv.encode_goal(True)], dtype=torch.long)
    dom_ids = torch.tensor([0, 1, 6], dtype=torch.long)
    t_dwin = torch.tensor([1.0, 16.0, 9.0], dtype=torch.float32)
    has_dist = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float32)

    eff_d, eff_hd, cnt = _compute_rubik_bellman_targets(
        bellman_model=bellman_ema,
        obs_t=obs_t,
        goal_t=goal_t,
        dom_ids=dom_ids,
        t_dwin=t_dwin,
        has_dist=has_dist,
        use_amp=False,
        amp_dtype=torch.float32,
        max_rows=16,
    )
    assert cnt == 2
    assert abs(float(eff_d[0].item()) - 1.0) < 1e-5
    assert float(eff_hd[1].item()) == 1.0
    assert 1.5 <= float(eff_d[1].item()) <= 32.0
    assert abs(float(eff_d[2].item()) - 9.0) < 1e-5
    assert all(p.grad is None for p in bellman_ema.parameters())


def test_swift_checkpoint_compatibility_and_aux_heads(tmp_path: Path) -> None:
    cfg = UnifiedSolverConfig.v3_384()
    model = SolverSystemTwoModel(cfg, seed=7)
    bank_s = OnlineSphericalEMeansBank(cfg.ks_clusters, cfg.latent_dimensions, seed=7)
    bank_o = OnlineSphericalEMeansBank(cfg.ko_clusters, cfg.operator_dimensions, seed=8)
    depth_reg = DepthRegulatorModule()

    # Baseline keys in model.safetensors without aux heads
    base_dir = tmp_path / "base"
    save_checkpoint(base_dir, model, bank_s, bank_o, depth_reg)
    base_keys = set(load_safetensors(str(base_dir / "model.safetensors")).keys())

    # v7 checkpoint MUST keep exact same model.safetensors keys (no aux_phase keys breaking Swift verify: .all!)
    v7_dir = tmp_path / "v7"
    save_checkpoint(v7_dir, model, bank_s, bank_o, depth_reg)
    aux_pi = torch.nn.Linear(cfg.latent_dimensions, ACTION_COUNT)
    aux_vd = torch.nn.Linear(cfg.latent_dimensions, 2)
    aux_phase = PieceCountPhaseValueHead(cfg.latent_dimensions)
    save_aux_heads(v7_dir, {"aux_pi": aux_pi, "aux_vd": aux_vd, "aux_phase": aux_phase})

    v7_keys = set(load_safetensors(str(v7_dir / "model.safetensors")).keys())
    assert v7_keys == base_keys
    assert all(not k.startswith("aux_phase") for k in v7_keys)
    assert (v7_dir / "aux_heads.safetensors").exists()

    # Loading base checkpoint WITHOUT aux_heads.safetensors succeeds cleanly
    reloaded_pi = torch.nn.Linear(cfg.latent_dimensions, ACTION_COUNT)
    reloaded_phase = PieceCountPhaseValueHead(cfg.latent_dimensions)
    assert load_aux_heads(base_dir, {"aux_pi": reloaded_pi, "aux_phase": reloaded_phase}) is False
    assert load_aux_heads(v7_dir, {"aux_pi": reloaded_pi, "aux_phase": reloaded_phase}) is True
    assert torch.allclose(aux_phase.fc1.weight, reloaded_phase.fc1.weight)
    m_loaded, _, _, _, _ = load_checkpoint(v7_dir)
    assert sum(p.numel() for p in m_loaded.parameters()) == sum(p.numel() for p in model.parameters())

    prev_prec = torch.get_float32_matmul_precision()
    seen_inside: list[str] = []
    orig_forward = m_loaded.forward_step

    def _wrapped_forward(*f_args, **f_kwargs):
        seen_inside.append(torch.get_float32_matmul_precision())
        return orig_forward(*f_args, **f_kwargs)

    m_loaded.forward_step = _wrapped_forward  # type: ignore[method-assign]
    try:
        torch.set_float32_matmul_precision("high")
        ce = ChessEnv()
        obs_f = torch.tensor([ce.encode_obs()], dtype=torch.int32)
        goal_f = torch.tensor([ce.encode_goal(True)], dtype=torch.int32)
        mot_f = torch.tensor([[0.7, 0.2, 0.0]], dtype=torch.float32)
        lmask_f = torch.zeros((1, ACTION_COUNT), dtype=torch.bool)
        for la in ce.legal_actions():
            lmask_f[0, la] = True
        fix_path = export_parity_fixture(v7_dir / "parity_fixture.safetensors", m_loaded, bank_s, bank_o, depth_reg, obs_f, goal_f, mot_f, lmask_f)
        assert fix_path.exists()
        assert seen_inside == ["highest"]
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        m_loaded.forward_step = orig_forward  # type: ignore[method-assign]
        torch.set_float32_matmul_precision(prev_prec)


def test_dagger_has_dist_and_ema_anchor_step(tmp_path: Path) -> None:
    ring = DomainStratifiedRingBuffer(capacity=140, max_alts=8)
    ce = ChessEnv()
    re, rsol = RubikEnv.scramble(2, 2, random.Random(9))
    ring.add(
        obs=ce.encode_obs(),
        hs=[0] * OBS_LENGTH,
        goal=ce.encode_goal(True),
        legal=ce.legal_actions(),
        oracle_act=ce.legal_actions()[0],
        alts=ce.legal_actions()[:2],
        val=0.1,
        dist=16.0,
        is_2p=True,
        is_tac=False,
        has_hs=False,
        domain_id=4,
        has_dist=False,
    )
    ring.add(
        obs=re.encode_obs(),
        hs=re.encode_obs(),
        goal=re.encode_goal(),
        legal=re.legal_actions(),
        oracle_act=rsol[0],
        alts=rsol[:1],
        val=0.8,
        dist=2.0,
        is_2p=False,
        is_tac=False,
        has_hs=True,
        domain_id=0,
        has_dist=True,
    )
    samp = ring.sample(32, np.random.default_rng(5))
    assert "has_dist" in samp and "dom" in samp
    chess_rows = samp["dom"] == 4
    rubik_rows = samp["dom"] == 0
    assert chess_rows.any() and rubik_rows.any()
    assert bool((samp["has_dist"][chess_rows] == 0.0).all().item())
    assert bool((samp["has_dist"][rubik_rows] == 1.0).all().item())

    # Step _phase2_step_v3 with bellman_ema_model + anchor_model + aux_phase_head
    cfg = UnifiedSolverConfig.v3_384()
    model = SolverSystemTwoModel(cfg, seed=1)
    bellman_ema = copy.deepcopy(model).eval()
    anchor = copy.deepcopy(model).eval()
    for p in list(bellman_ema.parameters()) + list(anchor.parameters()):
        p.requires_grad_(False)
    bank_s = OnlineSphericalEMeansBank(cfg.ks_clusters, cfg.latent_dimensions, seed=1)
    bank_o = OnlineSphericalEMeansBank(cfg.ko_clusters, cfg.operator_dimensions, seed=2)
    aux_pi = torch.nn.Linear(cfg.latent_dimensions, ACTION_COUNT)
    aux_vd = torch.nn.Linear(cfg.latent_dimensions, 2)
    aux_phase = PieceCountPhaseValueHead(cfg.latent_dimensions)
    opt = torch.optim.AdamW(
        list(model.parameters()) + list(aux_pi.parameters()) + list(aux_vd.parameters()) + list(aux_phase.parameters()),
        lr=1e-4,
    )
    n_b = samp["obs"].shape[0]
    samp["cp_eval"] = torch.zeros(n_b, dtype=torch.float32)
    samp["qsearch_cp"] = torch.zeros(n_b, dtype=torch.float32)
    samp["wdl_z"] = torch.full((n_b,), 0.5, dtype=torch.float32)
    samp["is_quiet"] = chess_rows
    samp["is_endgame_mlh"] = torch.zeros(n_b, dtype=torch.bool)
    anc_before = anchor.verifier.fc1.weight.detach().clone()

    rep = _phase2_step_v3(
        model=model,
        optimizer=opt,
        scaler=None,
        amp_dtype=torch.float32,
        use_amp=False,
        bank_s=bank_s,
        bank_o=bank_o,
        batch=samp,
        aux_pi_head=aux_pi,
        aux_vd_head=aux_vd,
        aux_phase_head=aux_phase,
        bellman_ema_model=bellman_ema,
        anchor_model=anchor,
        bucket_loss_weights=torch.ones(len(BUCKETS), dtype=torch.float32),
        anchor_bucket_weights=torch.full((len(BUCKETS),), 0.15, dtype=torch.float32),
        dist_loss_weight=0.55,
        bellman_max_rows=4,
    )
    assert np.isfinite(rep["p2_total"])
    assert np.isfinite(rep["p2_phase"])
    assert np.isfinite(rep["p2_anchor"])
    assert torch.allclose(anchor.verifier.fc1.weight, anc_before)

    ring_rep = DomainStratifiedRingBuffer(capacity=200, max_alts=8)
    _replenish_online_dagger(ring_rep, random.Random(19), cache_dir=tmp_path, per_domain=1, v7_mode=True)
    rep_counts = ring_rep.domain_counts()
    for d_req in range(len(BUCKETS)):
        assert rep_counts[d_req] >= 1, f"Expected domain {d_req} replenished in v7_mode, got {rep_counts}"


def test_draughts100_hard_shadow_and_train_v3_2step_cpu(tmp_path: Path) -> None:
    heldout_path = tmp_path / "heldout_280.pkl"
    heldout = build_or_load_heldout_280(heldout_path, episodes_per_bucket=1, seed=20261203)
    smoke_cache = tmp_path / "smoke_shared"
    smoke_cache.mkdir(parents=True, exist_ok=True)
    _, corpus_path = build_or_load_corpus_v7(
        cache_dir=smoke_cache,
        profile="smoke",
        workers=2,
        sf_depth=6,
        draughts_depth=3,
        auto_install_stockfish=False,
        output_filename="corpus_v7_smoke.pt",
        heldout_cache_path=heldout_path,
    )

    # Check shadow eval without altering fixed overall / by_bucket keys
    cfg = UnifiedSolverConfig.v3_384()
    m = SolverSystemTwoModel(cfg, seed=3)
    bs = OnlineSphericalEMeansBank(cfg.ks_clusters, cfg.latent_dimensions, seed=3)
    bo = OnlineSphericalEMeansBank(cfg.ko_clusters, cfg.operator_dimensions, seed=4)
    dr = DepthRegulatorModule()
    sh = evaluate_draughts100_hard_shadow(m, bs, bo, dr, episodes=4, board_max_sims=8)
    assert sh["episodes"] == 4
    assert sh["opponent_depth"] == 3 and sh["opponent_quiescence"] is True
    assert 0.0 <= sh["non_loss_rate"] <= 1.0

    res_no_sh = evaluate_v3_checkpoint(m, bs, bo, dr, heldout, "c0", 0, rubik_max_eval_nodes=16, board_max_sims=8, include_shadow_eval=False)
    res_sh = evaluate_v3_checkpoint(m, bs, bo, dr, heldout, "c0", 0, rubik_max_eval_nodes=16, board_max_sims=8, include_shadow_eval=True, shadow_episodes=4)
    assert "shadow_metrics" not in res_no_sh
    assert "draughts100_hard" in res_sh["shadow_metrics"]
    assert res_sh["overall"]["solve_rate"] == res_no_sh["overall"]["solve_rate"]

    # End-to-end 2-step CPU train_v3 smoke run
    out_dir = tmp_path / "train_out"
    args = argparse.Namespace(
        cache_dir=str(tmp_path),
        output_dir=str(out_dir),
        resume_from="",
        hf_repo="goodmai/basalt-ts-v3-solver",
        push_hf=False,
        best_hf_root_floor=-1.0,
        hf_run_prefix="",
        hf_backup_interval=0,
        reexport_all_milestones=False,
        p1_total=100,
        p2_total=100,
        boost_corpus=False,
        boost_chess_total=0,
        boost_rubik_total=0,
        corpus_v5="",
        corpus_v6="",
        corpus_v7=str(corpus_path),
        corpus_profile="smoke",
        bellman_vi=True,
        no_bellman_vi=False,
        bellman_weight=0.55,
        nnue_lambda=0.80,
        nnue_cp_scale=410.0,
        nnue_gamma=2.5,
        ema_anchor_weight=0.10,
        draughts_floor=0.95,
        eval_step0=True,
        shadow_eval=True,
        use_gumbel_muzero=True,
        use_pgx_selfplay=False,
        gumbel_sims=4,
        pgx_batch_size=4,
        full_reductions=4,
        eval_per_bucket=1,
        dev_per_bucket=1,
        warm_steps=1,
        max_steps=2,
        min_steps_before_early_stop=100,
        eval_interval=2,
        batch_size=8,
        latent_dim=384,
        lr=1.0e-4,
        lr_schedule="single_cycle",
        polyak_start=10,
        polyak_decay=0.99,
        eval_rubik_nodes=16,
        stress_rubik_nodes=16,
        skip_final_stress=True,
        eval_board_sims=8,
        seed=42,
    )
    train_v3(args)
    assert (out_dir / "model.safetensors").exists()
    assert (out_dir / "aux_heads.safetensors").exists()
    assert (out_dir / "eval_metrics.json").exists()
    assert (out_dir / "parity_fixture.safetensors").exists()

    loaded = load_corpus_v7_for_trainer(corpus_path)
    for dom_id in (4, 5):
        no_dist_mask = (loaded["p2_dom"] == dom_id) & (loaded["p2_has_dist"] < 0.5)
        if int(no_dist_mask.sum().item()) >= 10:
            stages_seen = set(loaded["p2_stg"][no_dist_mask].tolist())
            assert len(stages_seen) == 5, f"Expected quiet domain {dom_id} spread across all 5 stages, got {stages_seen}"


def test_domain_stratified_ring_buffer_dynamic_domain_weights() -> None:
    buf = DomainStratifiedRingBuffer(capacity=1000, max_alts=8)
    samples = [
        (0, RubikEnv(2), False),
        (1, RubikEnv(3), False),
        (4, ChessEnv(), True),
        (5, ChessEnv(chess960=True, scharnagl=42), True),
        (6, Draughts100Env(), True),
    ]
    for dom, env_i, is2p in samples:
        act = env_i.valid_actions[0] if not is2p else env_i.legal_actions()[0]
        for _ in range(80):
            buf.add(
                obs=env_i.encode_obs(),
                hs=env_i.encode_obs(),
                goal=env_i.encode_goal(),
                legal=[act],
                oracle_act=act,
                alts=[act],
                prob_alts=[(act, 1.0)],
                val=0.1,
                dist=4.0,
                is_2p=is2p,
                is_tac=False,
                domain_id=dom,
            )

    rng_np = np.random.default_rng(17)
    base_b = buf.sample(600, rng_np)
    assert float((base_b["domain_id"] == 4).float().mean().item()) <= 0.25

    boost_c960 = np.asarray([0.05, 0.05, 0.05, 0.05, 0.05, 0.70, 0.05], dtype=np.float64)
    boosted_b = buf.sample(600, rng_np, domain_weights=boost_c960)
    c960_frac = float((boosted_b["domain_id"] == 5).float().mean().item())
    assert c960_frac >= 0.35, f"Expected boosted chess960 share >= 0.35, got {c960_frac:.3f}"


def test_anchor_uses_frozen_banks_and_resume_anti_forgetting(tmp_path: Path) -> None:
    cfg = UnifiedSolverConfig.v3_384()
    ce = ChessEnv()
    act = ce.legal_actions()[0]
    batch = {
        "obs": torch.tensor([ce.encode_obs()] * 4, dtype=torch.long),
        "hs": torch.tensor([ce.encode_obs()] * 4, dtype=torch.long),
        "has_hs": torch.ones((4,), dtype=torch.bool),
        "has_dist": torch.ones((4,), dtype=torch.float32),
        "dom": torch.full((4,), 4, dtype=torch.long),
        "goal": torch.tensor([ce.encode_goal(True)] * 4, dtype=torch.long),
        "legal": torch.tensor([([act] + [-1] * 31)] * 4, dtype=torch.long),
        "alts": torch.tensor([([act] + [-1] * 7)] * 4, dtype=torch.long),
        "alt_p": torch.tensor([([1.0] + [0.0] * 7)] * 4, dtype=torch.float32),
        "val": torch.ones((4,), dtype=torch.float32),
        "dist": torch.full((4,), 3.0, dtype=torch.float32),
        "is_2p": torch.ones((4,), dtype=torch.float32),
        "is_tac": torch.ones((4,), dtype=torch.float32),
    }

    m_a = SolverSystemTwoModel(cfg, seed=11)
    anc_a = copy.deepcopy(m_a).eval()
    for p in anc_a.parameters():
        p.requires_grad_(False)
    bs_live = OnlineSphericalEMeansBank(cfg.ks_clusters, cfg.latent_dimensions, seed=11)
    bo_live = OnlineSphericalEMeansBank(cfg.ko_clusters, cfg.operator_dimensions, seed=12)
    bs_live.update(torch.randn(16, cfg.latent_dimensions))
    bo_live.update(torch.randn(16, cfg.operator_dimensions))
    bs_anc = copy.deepcopy(bs_live)
    bo_anc = copy.deepcopy(bo_live)
    anc_s_before = bs_anc.centroids().clone()
    anc_o_before = bo_anc.centroids().clone()
    bs_live.update(torch.randn(16, cfg.latent_dimensions) + 3.0)
    bo_live.update(torch.randn(16, cfg.operator_dimensions) + 3.0)

    seen_anc_banks: list[tuple[object, object]] = []
    orig_anc_fwd = anc_a.forward_step

    def _spy_anc_fwd(*args_f, **kwargs_f):
        seen_anc_banks.append((kwargs_f.get("bank_s"), kwargs_f.get("bank_o")))
        return orig_anc_fwd(*args_f, **kwargs_f)

    anc_a.forward_step = _spy_anc_fwd  # type: ignore[method-assign]
    opt = torch.optim.AdamW(m_a.parameters(), lr=1e-4)
    abw = torch.ones((len(BUCKETS),), dtype=torch.float32) * 0.5
    rep = _phase2_step_v3(
        m_a,
        opt,
        None,
        torch.float32,
        False,
        bs_live,
        bo_live,
        copy.deepcopy(batch),
        anchor_model=anc_a,
        anchor_bucket_weights=abw,
        anchor_bank_s=bs_anc,
        anchor_bank_o=bo_anc,
    )
    assert np.isfinite(rep["p2_anchor"])
    assert seen_anc_banks == [(bs_anc, bo_anc)]
    assert torch.allclose(bs_anc.centroids(), anc_s_before)
    assert torch.allclose(bo_anc.centroids(), anc_o_before)

    heldout_path = tmp_path / "heldout_280.pkl"
    build_or_load_heldout_280(heldout_path, episodes_per_bucket=1, seed=20261203)
    smoke_cache = tmp_path / "smoke_shared"
    smoke_cache.mkdir(parents=True, exist_ok=True)
    _, corpus_path = build_or_load_corpus_v7(
        cache_dir=smoke_cache,
        profile="smoke",
        workers=2,
        sf_depth=6,
        draughts_depth=3,
        auto_install_stockfish=False,
        output_filename="corpus_v7_smoke.pt",
        heldout_cache_path=heldout_path,
    )

    resume_dir = tmp_path / "resume_ckpt"
    m_r = SolverSystemTwoModel(cfg, seed=5)
    bs_r = OnlineSphericalEMeansBank(cfg.ks_clusters, cfg.latent_dimensions, seed=5)
    bo_r = OnlineSphericalEMeansBank(cfg.ko_clusters, cfg.operator_dimensions, seed=6)
    dr_r = DepthRegulatorModule()
    save_checkpoint(resume_dir, m_r, bs_r, bo_r, dr_r)
    save_aux_heads(
        resume_dir,
        {
            "aux_pi": torch.nn.Linear(cfg.latent_dimensions, ACTION_COUNT),
            "aux_vd": torch.nn.Linear(cfg.latent_dimensions, 2),
            "aux_phase": PieceCountPhaseValueHead(cfg.latent_dimensions),
        },
    )

    out_dir = tmp_path / "resume_out"
    p1_records: list[tuple[float, float]] = []
    p2_records: list[dict[str, object]] = []
    sampled_stages: list[int] = []
    orig_p1 = tv3._phase1_step_v3
    orig_p2 = tv3._phase2_step_v3
    orig_sample = tv3.BucketIndexSampler.sample_indices

    def _spy_p1(model, optimizer, scaler, amp_dtype, use_amp, bank_s, bank_o, batch, horizon, tau_ema, **kwargs):
        p1_records.append((float(tau_ema), float(optimizer.param_groups[0]["initial_lr"])))
        return orig_p1(model, optimizer, scaler, amp_dtype, use_amp, bank_s, bank_o, batch, horizon, tau_ema, **kwargs)

    def _spy_p2(model, optimizer, scaler, amp_dtype, use_amp, bank_s, bank_o, batch, **kwargs):
        p2_records.append(
            {
                "tau_ema": float(kwargs.get("tau_ema", 0.0)),
                "dist_loss_weight": float(kwargs.get("dist_loss_weight", -1.0)),
                "abw": kwargs["anchor_bucket_weights"].detach().cpu().clone() if kwargs.get("anchor_bucket_weights") is not None else None,
                "anchor_bank_s_is_live": kwargs.get("anchor_bank_s") is bank_s,
                "anchor_bank_o_is_live": kwargs.get("anchor_bank_o") is bank_o,
                "bb_initial_lr": float(optimizer.param_groups[0]["initial_lr"]),
            }
        )
        return orig_p2(model, optimizer, scaler, amp_dtype, use_amp, bank_s, bank_o, batch, **kwargs)

    def _spy_sample(self, bs_arg, bprobs, max_stage, rng_np):
        sampled_stages.append(int(max_stage))
        return orig_sample(self, bs_arg, bprobs, max_stage, rng_np)

    tv3._phase1_step_v3 = _spy_p1  # type: ignore[assignment]
    tv3._phase2_step_v3 = _spy_p2  # type: ignore[assignment]
    tv3.BucketIndexSampler.sample_indices = _spy_sample  # type: ignore[method-assign]
    try:
        args = argparse.Namespace(
            cache_dir=str(tmp_path),
            output_dir=str(out_dir),
            resume_from=str(resume_dir),
            hf_repo="goodmai/basalt-ts-v3-solver",
            push_hf=False,
            best_hf_root_floor=0.7679,
            hf_run_prefix="",
            hf_backup_interval=0,
            reexport_all_milestones=False,
            p1_total=100,
            p2_total=100,
            boost_corpus=False,
            boost_chess_total=0,
            boost_rubik_total=0,
            corpus_v5="",
            corpus_v6="",
            corpus_v7=str(corpus_path),
            corpus_profile="smoke",
            bellman_vi=True,
            no_bellman_vi=False,
            bellman_weight=-1.0,
            nnue_lambda=0.80,
            nnue_cp_scale=410.0,
            nnue_gamma=2.5,
            ema_anchor_weight=0.45,
            draughts_floor=0.95,
            eval_step0=False,
            shadow_eval=False,
            use_gumbel_muzero=True,
            use_pgx_selfplay=False,
            no_selfplay_updates=True,
            gumbel_sims=4,
            pgx_batch_size=4,
            full_reductions=4,
            eval_per_bucket=1,
            dev_per_bucket=1,
            warm_steps=1,
            max_steps=10,
            min_steps_before_early_stop=100,
            eval_interval=10,
            batch_size=8,
            latent_dim=384,
            lr=2.5e-5,
            lr_schedule="single_cycle",
            polyak_start=100,
            polyak_decay=0.992,
            eval_rubik_nodes=16,
            stress_rubik_nodes=16,
            skip_final_stress=True,
            eval_board_sims=8,
            seed=42,
        )
        train_v3(args)
    finally:
        tv3._phase1_step_v3 = orig_p1  # type: ignore[assignment]
        tv3._phase2_step_v3 = orig_p2  # type: ignore[assignment]
        tv3.BucketIndexSampler.sample_indices = orig_sample  # type: ignore[method-assign]

    assert len(p1_records) == 2, f"Expected p1_cadence=8 over 10 steps (steps 1, 9), got {len(p1_records)}"
    assert all(tau >= 0.996 for tau, _ in p1_records), f"Expected resume tau_ema >= 0.996, got {p1_records}"
    assert p2_records[0]["dist_loss_weight"] == pytest.approx(0.20)
    assert p2_records[0]["anchor_bank_s_is_live"] is False
    assert p2_records[0]["anchor_bank_o_is_live"] is False
    assert p2_records[0]["bb_initial_lr"] == pytest.approx(2.5e-5 * 0.25)
    assert sampled_stages and all(stg == 4 for stg in sampled_stages if stg != 3), f"Unexpected stage sequence: {sampled_stages}"
    # Ignore stage=3 from the 40-step aux alignment pass; all training loop calls (last 12+) must use max_stage=4
    assert all(stg == 4 for stg in sampled_stages[40:]), f"Expected stage 4 from step 1 on resume, got {sampled_stages[40:]}"
    init_abw = p2_records[0]["abw"]
    assert isinstance(init_abw, torch.Tensor)
    assert float(init_abw[0].item()) == pytest.approx(0.45 * 0.60, abs=1e-5)
    assert float(init_abw[4].item()) == pytest.approx(0.45 * 2.50, abs=1e-5)
    assert float(init_abw[5].item()) == pytest.approx(0.45 * 1.25, abs=1e-5)
    assert float(init_abw[6].item()) == pytest.approx(0.45 * 1.25, abs=1e-5)


def test_quiet_chess_shielding_and_50pct_dagger() -> None:
    cfg = UnifiedSolverConfig.v3_384()
    ce = ChessEnv(chess960=True, scharnagl=42)
    act = ce.legal_actions()[0]
    base_batch = {
        "obs": torch.tensor([ce.encode_obs()] * 4, dtype=torch.long),
        "hs": torch.tensor([ce.encode_obs()] * 4, dtype=torch.long),
        "has_hs": torch.ones((4,), dtype=torch.bool),
        "has_dist": torch.zeros((4,), dtype=torch.float32),
        "dom": torch.full((4,), 5, dtype=torch.long),
        "goal": torch.tensor([ce.encode_goal(True)] * 4, dtype=torch.long),
        "legal": torch.tensor([([act] + [-1] * 31)] * 4, dtype=torch.long),
        "alts": torch.tensor([([act] + [-1] * 7)] * 4, dtype=torch.long),
        "alt_p": torch.tensor([([1.0] + [0.0] * 7)] * 4, dtype=torch.float32),
        "val": torch.full((4,), 0.4, dtype=torch.float32),
        "dist": torch.full((4,), 4.0, dtype=torch.float32),
        "is_2p": torch.ones((4,), dtype=torch.float32),
        "is_tac": torch.zeros((4,), dtype=torch.float32),
        "cp_eval": torch.full((4,), 120.0, dtype=torch.float32),
        "wdl_z": torch.full((4,), 0.65, dtype=torch.float32),
    }
    quiet_b = copy.deepcopy(base_batch)
    quiet_b["is_quiet"] = torch.ones((4,), dtype=torch.bool)
    quiet_b["is_endgame_mlh"] = torch.zeros((4,), dtype=torch.bool)

    endgame_b = copy.deepcopy(base_batch)
    endgame_b["is_quiet"] = torch.zeros((4,), dtype=torch.bool)
    endgame_b["is_endgame_mlh"] = torch.ones((4,), dtype=torch.bool)

    m0 = SolverSystemTwoModel(cfg, seed=29)
    bs0 = OnlineSphericalEMeansBank(cfg.ks_clusters, cfg.latent_dimensions, seed=29)
    bo0 = OnlineSphericalEMeansBank(cfg.ko_clusters, cfg.operator_dimensions, seed=30)
    api0 = torch.nn.Linear(cfg.latent_dimensions, ACTION_COUNT)
    avd0 = torch.nn.Linear(cfg.latent_dimensions, 2)
    aph0 = PieceCountPhaseValueHead(cfg.latent_dimensions)

    def _run_shield(batch_in: dict[str, torch.Tensor]) -> tuple[dict[str, float], float, float, float]:
        torch.manual_seed(99)
        m = copy.deepcopy(m0)
        bs = copy.deepcopy(bs0)
        bo = copy.deepcopy(bo0)
        api = copy.deepcopy(api0)
        avd = copy.deepcopy(avd0)
        aph = copy.deepcopy(aph0)
        opt = torch.optim.AdamW(
            list(m.parameters()) + list(api.parameters()) + list(avd.parameters()) + list(aph.parameters()),
            lr=1e-4,
        )
        rep = _phase2_step_v3(
            m,
            opt,
            None,
            torch.float32,
            False,
            bs,
            bo,
            copy.deepcopy(batch_in),
            aux_pi_head=api,
            aux_vd_head=avd,
            aux_phase_head=aph,
        )
        assert api.weight.grad is not None
        assert avd.weight.grad is not None
        assert aph.fc1.weight.grad is not None
        return (
            rep,
            float(api.weight.grad.norm().item()),
            float(avd.weight.grad.norm().item()),
            float(aph.fc1.weight.grad.norm().item()),
        )

    rep_q, gpi_q, gvd_q, gph_q = _run_shield(quiet_b)
    rep_e, gpi_e, gvd_e, gph_e = _run_shield(endgame_b)
    assert rep_q["p2_pi"] == pytest.approx(0.10 * rep_e["p2_pi"], rel=1e-4)
    assert rep_q["p2_val"] == pytest.approx(0.15 * rep_e["p2_val"], rel=1e-4)
    assert rep_q["p2_phase"] == pytest.approx(rep_e["p2_phase"], rel=1e-4)
    assert gph_q > 0.0 and gph_e > 0.0
    assert (gpi_q / gph_q) == pytest.approx(0.10 * (gpi_e / gph_e), rel=1e-3)
    assert (gvd_q / gph_q) == pytest.approx(0.15 * (gvd_e / gph_e), rel=1e-3)

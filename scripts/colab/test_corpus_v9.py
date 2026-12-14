from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import corpus_v9 as cv9
from corpus_v3 import build_or_load_heldout_280, build_or_load_rubik_6x6_7x7_heldout
from corpus_v6_state_model import compute_canonical_state_hash
from corpus_v9 import (
    RUBIK_HARD_DEPTH_BOUNDS,
    V9_DOMAINS,
    V9_DOMAIN_TO_ID,
    V9_NNUE_CP_SCALE,
    V9_NNUE_GAMMA,
    V9_NNUE_LAMBDA,
    V9_QUIET_THRESHOLD_CP,
    V9_SCHEMA_VERSION,
    V9_VALUE_KNOWN_WIN_CP,
    audit_corpus_v9,
    build_or_load_corpus_v9,
    compute_nnue_interpolated_soft_target,
    decode_obs_to_env_v9,
    load_corpus_v9_for_trainer,
    run_deepcubea_2round_gpu_bellman_vi,
)
from domain_adapters import DomainAdaptedSolverModel
from envs_unified import (
    GOAL_LENGTH,
    OBS_LENGTH,
    VAR_CHESS_960,
    VAR_CHESS_STD,
    ChessEnv,
    Draughts100Env,
    RubikEnv,
    rubik_inverse_action,
)
from solver_model import (
    DepthRegulatorModule,
    OnlineSphericalEMeansBank,
    SolverSystemTwoModel,
    UnifiedSolverConfig,
    nnue_interpolated_target_and_loss,
    save_checkpoint,
)
import train_domain_adapters as tda
from train_domain_adapters import (
    _domain_adapter_step,
    _extract_domain_corpus_tensors,
    _resolve_kl_anchor,
    _score_tuple,
    run_domain_adapter_training,
)


@pytest.fixture(scope="module")
def shared_smoke_v9(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("corpus_v9_shared")
    h_path = root / "heldout_280.pkl"
    h67_path = root / "heldout_rubik_6x6_7x7.pkl"
    heldout_280 = build_or_load_heldout_280(h_path, episodes_per_bucket=4, seed=20261203)
    heldout_67 = build_or_load_rubik_6x6_7x7_heldout(h67_path, episodes_per_bucket=4, seed=20261206)
    out_path = root / "corpus_v9_smoke.pt"
    audit_path = root / "corpus_v9_smoke_audit.json"
    corpus_obj, built_path, rep = build_or_load_corpus_v9(
        cache_dir=root,
        profile="smoke",
        seed=20270909,
        workers=2,
        sf_depth_min=4,
        sf_depth_max=4,
        auto_install_stockfish=False,
        output_path=out_path,
        heldout_cache_path=h_path,
        heldout67_cache_path=h67_path,
        audit_path=audit_path,
        run_audit=True,
        run_gpu_bellman=True,
    )
    return {
        "root": root,
        "h_path": h_path,
        "h67_path": h67_path,
        "heldout_280": heldout_280,
        "heldout_67": heldout_67,
        "out_path": built_path,
        "audit_path": audit_path,
        "corpus_obj": corpus_obj,
        "report": rep,
    }


def test_nnue_score_wdl_interpolation_math() -> None:
    for cp, z in ((-410.0, 0.20), (0.0, 0.50), (410.0, 0.90), (820.0, 1.0)):
        p_cp = 1.0 / (1.0 + math.exp(-cp / V9_NNUE_CP_SCALE))
        expected_p = max(1e-4, min(1.0 - 1e-4, V9_NNUE_LAMBDA * p_cp + (1.0 - V9_NNUE_LAMBDA) * z))
        actual_p = compute_nnue_interpolated_soft_target(cp, z, lam=V9_NNUE_LAMBDA, cp_scale=V9_NNUE_CP_SCALE)
        assert actual_p == pytest.approx(expected_p, abs=1e-6)

        pred_p = torch.tensor([0.62], dtype=torch.float32)
        t_cp = torch.tensor([cp], dtype=torch.float32)
        t_z = torch.tensor([z], dtype=torch.float32)
        tp_t, pwr_l, bce_l = nnue_interpolated_target_and_loss(
            pred_win_prob=pred_p,
            cp_eval=t_cp,
            wdl_z=t_z,
            lam=V9_NNUE_LAMBDA,
            cp_scale=V9_NNUE_CP_SCALE,
            gamma=V9_NNUE_GAMMA,
        )
        assert float(tp_t.item()) == pytest.approx(expected_p, abs=1e-5)
        exp_pwr = (abs(0.62 - float(tp_t.item())) + 1e-6) ** V9_NNUE_GAMMA
        exp_bce = -(float(tp_t.item()) * math.log(0.62) + (1.0 - float(tp_t.item())) * math.log(1.0 - 0.62))
        assert float(pwr_l.item()) == pytest.approx(exp_pwr, rel=1e-4, abs=1e-6)
        assert float(bce_l.item()) == pytest.approx(exp_bce, rel=1e-4, abs=1e-6)


def test_corpus_v9_smoke_audit_hard_tail_and_4way_chess(shared_smoke_v9: dict[str, Any]) -> None:
    out_path = shared_smoke_v9["out_path"]
    audit_path = shared_smoke_v9["audit_path"]
    corpus_obj = shared_smoke_v9["corpus_obj"]
    rep = shared_smoke_v9["report"]

    assert out_path.is_file()
    assert out_path.with_suffix(".legal_cache.pt").is_file()
    assert audit_path.is_file()
    assert rep is not None and rep["audit_passed"] is True

    disk_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert disk_audit["schema_version"] == V9_SCHEMA_VERSION
    assert disk_audit["audit_passed"] is True
    assert disk_audit["heldout_overlap"] == 0
    assert disk_audit["dev_overlap"] == 0
    assert disk_audit["legal_best_action_all_valid"] is True

    p2 = corpus_obj["p2_policy_value"]
    dom = p2["domain_id"]

    # Rubik hard-tail depth bounds & Bellman VI monotonicity
    for size in (2, 3, 4, 5, 6, 7):
        d_name = f"rubik_{size}x{size}"
        d_id = V9_DOMAIN_TO_ID[d_name]
        m = dom == d_id
        assert int(m.sum().item()) == 128
        lo_d, hi_d = RUBIK_HARD_DEPTH_BOUNDS[size]
        inv_sub = p2["inv_dist"][m]
        bell_sub = p2["bellman_dist"][m]
        assert int(inv_sub.min().item()) >= lo_d
        assert int(inv_sub.max().item()) <= hi_d
        assert bool((bell_sub >= 1.0 - 1e-4).all().item())
        assert bool((bell_sub <= inv_sub.float() + 1e-3).all().item())
        if size == 2:
            assert int(p2["dist_to_goal"][m].min().item()) >= 7
            assert int(p2["dist_to_goal"][m].max().item()) <= 11

    # Packed 6x6 and 7x7 decode roundtrip
    for size in (6, 7):
        d_id = V9_DOMAIN_TO_ID[f"rubik_{size}x{size}"]
        row_i = int((dom == d_id).nonzero(as_tuple=False)[0].item())
        env = decode_obs_to_env_v9(p2["obs"][row_i])
        assert isinstance(env, RubikEnv) and env.size == size
        assert env.encode_obs() == p2["obs"][row_i].tolist()

    # Chess & Chess960 4-way balance, quiet filter <= 65 cp, NNUE targets
    for d_name, exp_var in (("chess", VAR_CHESS_STD), ("chess960", VAR_CHESS_960)):
        cs = disk_audit["chess_stats"][d_name]
        assert 0.24 <= cs["tactical_root_frac"] <= 0.36
        assert 0.20 <= cs["opponent_child_frac"] <= 0.30
        assert 0.24 <= cs["quiet_frac"] <= 0.36
        assert 0.10 <= cs["endgame_mlh_frac"] <= 0.20
        assert cs["quiet_max_abs_cp_qsearch_diff"] <= V9_QUIET_THRESHOLD_CP
        assert cs["max_nnue_target_err"] < 1e-3
        assert cs["tactical_root_mean_val"] > 0.10
        assert cs["opponent_child_mean_val"] < -0.10
        m = dom == V9_DOMAIN_TO_ID[d_name]
        assert bool((p2["obs"][m, 1] == exp_var).all().item())


def test_corpus_v9_canonical_76_73_pov_and_trainer_step(shared_smoke_v9: dict[str, Any]) -> None:
    out_path = shared_smoke_v9["out_path"]
    loaded = load_corpus_v9_for_trainer(out_path, workers=1)

    dom = loaded["p2_dom"]
    is_opp = loaded["p2_is_opponent_child"]
    goal = loaded["p2_goal"]
    for dom_id, is960 in ((4, False), (5, True)):
        exp_t = torch.tensor(ChessEnv(chess960=is960).encode_goal(solver_to_move=True), dtype=torch.uint8)
        m_opp = (dom == dom_id) & is_opp
        m_root = (dom == dom_id) & (~is_opp)
        assert m_opp.any() and m_root.any()
        assert bool((goal[m_opp] == exp_t).all().item())
        assert bool((goal[m_root] == exp_t).all().item())
        assert int(exp_t[2].item()) == 76
        assert not bool((goal[m_opp, 2] == 82).any().item())

    # Also verify Draughts100 canonical 73 POV in goal table
    g_true, _ = cv9._domain_goal_tables_v9()
    assert int(g_true[V9_DOMAIN_TO_ID["draughts100"], 2].item()) == 73
    assert int(g_true[V9_DOMAIN_TO_ID["chess"], 2].item()) == 76
    assert int(g_true[V9_DOMAIN_TO_ID["chess960"], 2].item()) == 76

    # Verify trainer extraction & step across Rubik 2x2..7x7 + Chess/Chess960
    torch.manual_seed(17)
    cfg = UnifiedSolverConfig(latent_dimensions=64, operator_dimensions=32, attention_heads=4, cond_layers=2, goal_layers=1)
    base = SolverSystemTwoModel(cfg, seed=17)
    bank_s = OnlineSphericalEMeansBank(cfg.ks_clusters, cfg.latent_dimensions, seed=18)
    bank_o = OnlineSphericalEMeansBank(cfg.ko_clusters, cfg.operator_dimensions, seed=19)
    model = DomainAdaptedSolverModel(base, layout="fine", rank=4, alpha=4.0, use_dora=True)

    for d_name in ("rubik_2x2", "rubik_3x3", "rubik_6x6", "rubik_7x7", "chess", "chess960"):
        d_tensors = _extract_domain_corpus_tensors(loaded, d_name, device=torch.device("cpu"))
        batch = {k: v[:8] for k, v in d_tensors.items()}
        opt = torch.optim.SGD(model.trainable_parameter_groups_for(d_name, lr=0.05, lora_plus_ratio=4.0))
        rep = _domain_adapter_step(
            model=model,
            domain_name=d_name,
            optimizer=opt,
            scaler=None,
            amp_dtype=torch.float32,
            use_amp=False,
            bank_s=bank_s,
            bank_o=bank_o,
            batch=batch,
            kl_anchor=0.25 if d_name in ("chess", "chess960") else 0.08,
            bellman_now=True,
        )
        assert all(math.isfinite(v) for v in rep.values())


def test_corpus_v9_negative_audit_rejections(shared_smoke_v9: dict[str, Any]) -> None:
    heldout_280 = shared_smoke_v9["heldout_280"]
    heldout_67 = shared_smoke_v9["heldout_67"]
    corpus_obj = shared_smoke_v9["corpus_obj"]
    h_hashes = {compute_canonical_state_hash(ep.env.encode_obs()) for ep in (heldout_280 + heldout_67)}

    p2_base = corpus_obj["p2_policy_value"]
    q_chess_idx = int(((p2_base["domain_id"] == 4) & p2_base["is_quiet"]).nonzero(as_tuple=False)[0].item())
    opp_chess_mask = (p2_base["domain_id"] == 4) & p2_base["is_opponent_child"]

    # 1. Quiet filter violation: |cp_eval - qsearch_cp| > 65 cp
    bad_noisy = copy.deepcopy(corpus_obj)
    bad_noisy["p2_policy_value"]["qsearch_cp"][q_chess_idx] = (
        bad_noisy["p2_policy_value"]["cp_eval"][q_chess_idx] + V9_QUIET_THRESHOLD_CP + 20.0
    )
    with pytest.raises(RuntimeError, match="quiet filter violated"):
        audit_corpus_v9(bad_noisy, heldout_hashes=h_hashes, dev_hashes=set(), run_terminal_reward_check=False)

    # 2. Synthetic heldout leakage on Rubik 6x6
    bad_leak6 = copy.deepcopy(corpus_obj)
    leaked_ep6 = next(ep for ep in heldout_67 if ep.bucket == "rubik_6x6")
    leaked_obs6 = torch.tensor(leaked_ep6.env.encode_obs(), dtype=torch.uint8)
    leaked_next6 = leaked_ep6.env.clone()
    leaked_next6.step(leaked_ep6.oracle_action)
    r6_idx = int((bad_leak6["p2_policy_value"]["domain_id"] == V9_DOMAIN_TO_ID["rubik_6x6"]).nonzero(as_tuple=False)[0].item())
    bad_leak6["p2_policy_value"]["obs"][r6_idx] = leaked_obs6
    bad_leak6["p2_policy_value"]["next_obs"][r6_idx] = torch.tensor(leaked_next6.encode_obs(), dtype=torch.uint8)
    bad_leak6["p2_policy_value"]["best_action"][r6_idx] = leaked_ep6.oracle_action
    bad_leak6["p2_policy_value"]["alt_actions"][r6_idx] = -1
    bad_leak6["p2_policy_value"]["alt_actions"][r6_idx, 0] = leaked_ep6.oracle_action
    bad_leak6["p2_policy_value"]["alt_probs"][r6_idx] = 0.0
    bad_leak6["p2_policy_value"]["alt_probs"][r6_idx, 0] = 1.0
    bad_leak6["p2_policy_value"]["state_hash"][r6_idx] = compute_canonical_state_hash(leaked_obs6)
    with pytest.raises(RuntimeError, match="Strict heldout leakage"):
        audit_corpus_v9(bad_leak6, heldout_hashes=h_hashes, dev_hashes=set(), run_terminal_reward_check=False)

    # 3. Synthetic dev overlap rejection
    dev_ep = next(ep for ep in heldout_280 if ep.bucket == "chess")
    dev_hash = compute_canonical_state_hash(dev_ep.env.encode_obs())
    with pytest.raises(RuntimeError, match="Dev probe leakage"):
        audit_corpus_v9(
            corpus_obj,
            heldout_hashes=set(),
            dev_hashes={int(corpus_obj["p2_policy_value"]["state_hash"][0].item()), dev_hash},
            run_terminal_reward_check=False,
        )

    # 4. Rubik 2x2 hard-tail depth bound rejection (< 7)
    bad_r2 = copy.deepcopy(corpus_obj)
    r2_idx = int((bad_r2["p2_policy_value"]["domain_id"] == V9_DOMAIN_TO_ID["rubik_2x2"]).nonzero(as_tuple=False)[0].item())
    bad_r2["p2_policy_value"]["inv_dist"][r2_idx] = 3
    with pytest.raises(RuntimeError, match="rubik_2x2 inv_dist"):
        audit_corpus_v9(bad_r2, heldout_hashes=h_hashes, dev_hashes=set(), run_terminal_reward_check=False)

    # 5. NNUE soft target mismatch rejection
    bad_nnue = copy.deepcopy(corpus_obj)
    c_idx = int((bad_nnue["p2_policy_value"]["domain_id"] == 4).nonzero(as_tuple=False)[0].item())
    bad_nnue["p2_policy_value"]["nnue_win_prob"][c_idx] = 0.01 if float(bad_nnue["p2_policy_value"]["nnue_win_prob"][c_idx]) > 0.5 else 0.99
    with pytest.raises(RuntimeError, match="nnue_win_prob mismatch"):
        audit_corpus_v9(bad_nnue, heldout_hashes=h_hashes, dev_hashes=set(), run_terminal_reward_check=False)

    # 6. Opponent child positive mean value rejection
    bad_opp = copy.deepcopy(corpus_obj)
    bad_opp["p2_policy_value"]["value_target"][opp_chess_mask] = 0.75
    with pytest.raises(RuntimeError, match="opponent_child mean value"):
        audit_corpus_v9(bad_opp, heldout_hashes=h_hashes, dev_hashes=set(), run_terminal_reward_check=False)


def test_trainer_v9_kl_anchor_zero_dagger_and_brier_tiebreak(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ns = argparse.Namespace(kl_anchor=0.10, chess_kl_anchor=0.25, rubik_kl_anchor=0.08, kl_anchor_map="")
    assert _resolve_kl_anchor("chess", ns) == pytest.approx(0.25)
    assert _resolve_kl_anchor("chess960", ns) == pytest.approx(0.25)
    assert _resolve_kl_anchor("rubik_6x6", ns) == pytest.approx(0.08)

    # Brier tiebreak when solve_rate and mae match
    r_old = {"overall": {"solve_rate": 0.775, "verifier_distance_mae": 1.00, "verifier_value_brier": 0.05}, "shadow_metrics": {}}
    r_better_brier = {"overall": {"solve_rate": 0.775, "verifier_distance_mae": 1.00, "verifier_value_brier": 0.02}, "shadow_metrics": {}}
    r_worse_solve = {"overall": {"solve_rate": 0.750, "verifier_distance_mae": 0.50, "verifier_value_brier": 0.00}, "shadow_metrics": {}}
    assert _score_tuple("chess", r_better_brier) > _score_tuple("chess", r_old)
    assert _score_tuple("chess", r_worse_solve) < _score_tuple("chess", r_old)
    assert V9_VALUE_KNOWN_WIN_CP == 5000.0

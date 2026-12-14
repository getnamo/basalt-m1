from __future__ import annotations

import copy
import json
import random
import sys
from pathlib import Path
from typing import Any

import chess
import chess.engine
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import corpus_v8 as cv8
from corpus_v3 import BUCKETS, build_or_load_heldout_280
from corpus_v6_state_model import (
    V6_DOMAINS,
    V6_DOMAIN_TO_ID,
    _is_markov_exact_step,
    compute_canonical_state_hash,
    decode_obs_to_env,
)
from corpus_v8 import (
    V8_QUIET_THRESHOLD_CP,
    V8_SCHEMA_VERSION,
    V8_VALUE_KNOWN_WIN_CP,
    _analyze_chess_v8,
    _sample_draughts_hard_tactical,
    audit_corpus_v8,
    build_or_load_corpus_v8,
    build_or_load_legal_cache_v8,
    compute_v8_p2_stages,
    load_corpus_v8_for_trainer,
    resolve_stockfish_path,
)
from envs_unified import (
    ACTION_COUNT,
    GOAL_LENGTH,
    OBS_LENGTH,
    VAR_CHESS_960,
    VAR_CHESS_STD,
    ChessEnv,
    Draughts100Env,
    rubik_inverse_action,
)
from solver_model import (
    OnlineSphericalEMeansBank,
    PieceCountPhaseValueHead,
    SolverSystemTwoModel,
    UnifiedSolverConfig,
)
from train_solver_v3 import BucketIndexSampler, _phase2_step_v3


def test_resolve_stockfish_path_colab_fallbacks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_sf = tmp_path / "stockfish"
    fake_sf.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

    # 1. Explicit path succeeds when present and fails loudly when missing
    assert resolve_stockfish_path(explicit_path=str(fake_sf), auto_install=False) == str(fake_sf)
    with pytest.raises(FileNotFoundError):
        resolve_stockfish_path(explicit_path=str(tmp_path / "missing_sf"), auto_install=False)

    # 2. Colab Jupyter PATH case: shutil.which returns None, fallback /usr/games/stockfish resolves!
    monkeypatch.setattr(cv8.shutil, "which", lambda _name: None)
    monkeypatch.setattr(cv8, "STOCKFISH_FALLBACK_PATHS", (str(tmp_path / "nope"), str(fake_sf)))
    assert resolve_stockfish_path(explicit_path=None, auto_install=False) == str(fake_sf)

    # 3. Clean None fallback when unavailable and auto_install=False
    monkeypatch.setattr(cv8, "STOCKFISH_FALLBACK_PATHS", (str(tmp_path / "nope1"), str(tmp_path / "nope2")))
    assert resolve_stockfish_path(explicit_path=None, auto_install=False) is None


@pytest.fixture(scope="module")
def shared_smoke_v8(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("corpus_v8_shared")
    heldout_path = root / "heldout_280.pkl"
    heldout = build_or_load_heldout_280(heldout_path, episodes_per_bucket=4, seed=20261203)
    out_path = root / "corpus_v8_smoke.pt"
    manifest_path = root / "corpus_v8_smoke_manifest.json"
    corpus_obj, built_path, rep = build_or_load_corpus_v8(
        cache_dir=root,
        profile="smoke",
        seed=20270808,
        workers=4,
        sf_depth=4,
        draughts_depth=3,
        auto_install_stockfish=False,
        output_path=out_path,
        heldout_cache_path=heldout_path,
        manifest_path=manifest_path,
        run_audit=True,
    )
    return {
        "root": root,
        "heldout_path": heldout_path,
        "heldout": heldout,
        "out_path": built_path,
        "manifest_path": manifest_path,
        "corpus_obj": corpus_obj,
        "report": rep,
    }


def test_corpus_v8_smoke_build_manifest_determinism_and_resume(shared_smoke_v8: dict[str, Any]) -> None:
    root = shared_smoke_v8["root"]
    heldout_path = shared_smoke_v8["heldout_path"]
    out_path = shared_smoke_v8["out_path"]
    manifest_path = shared_smoke_v8["manifest_path"]
    corpus_obj = shared_smoke_v8["corpus_obj"]
    rep = shared_smoke_v8["report"]

    assert out_path.is_file()
    assert out_path.with_suffix(".legal_cache.pt").is_file()
    assert manifest_path.is_file()
    assert rep is not None and rep["audit_passed"] is True

    disk_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert disk_manifest["schema_version"] == V8_SCHEMA_VERSION
    assert disk_manifest["audit_passed"] is True
    assert disk_manifest["n_p1"] == 700
    assert disk_manifest["n_p2"] == 1400
    assert disk_manifest["heldout_overlap"] == 0
    assert disk_manifest["dev_overlap"] == 0
    assert disk_manifest["legal_best_action_all_valid"] is True
    assert disk_manifest["has_hs_share"] >= 0.95

    # All 7 domains must have zero stage collapse (ratio < 3.0)
    for d_name in V6_DOMAINS:
        sh = disk_manifest["stage_histograms"][d_name]
        assert min(sh["counts"]) > 0
        assert sh["max_min_ratio"] < 3.0

    # Chess & Chess960 4-way stratified composition & quiet NNUE hygiene
    for d_name in ("chess", "chess960"):
        cs = disk_manifest["chess_stats"][d_name]
        assert 0.20 <= cs["tactical_root_frac"] <= 0.30
        assert 0.20 <= cs["opponent_child_frac"] <= 0.30
        assert 0.28 <= cs["quiet_frac"] <= 0.42
        assert 0.10 <= cs["endgame_mlh_frac"] <= 0.20
        assert cs["quiet_max_abs_cp_qsearch_diff"] <= V8_QUIET_THRESHOLD_CP
        assert cs["tactical_root_mean_val"] > 0.10
        assert cs["opponent_child_mean_val"] < -0.10
        assert min(cs["tactical_stage_counts"]) > 0
        assert cs["var_token_verified"] is True

    # Draughts100 hard tactical + opponent-child coverage
    ds = disk_manifest["draughts_stats"]
    assert ds["tactical_plus_opp_frac"] >= 0.40
    assert ds["opponent_child_frac"] >= 0.15
    assert ds["opponent_child_mean_val"] < -0.10

    # Shard resume + deterministic reproducibility check:
    # Delete final .pt and 1 non-5x5 shard, rebuild -> bit-for-bit identical output!
    shard_dir = out_path.parent / f".{out_path.stem}_shards"
    shards = sorted(shard_dir.glob("*.pt"))
    assert len(shards) == 7
    r2_shard = next(sp for sp in shards if sp.name.startswith("rubik_2x2"))
    r2_shard.unlink()
    out_path.unlink()

    corpus_obj2, _, rep2 = build_or_load_corpus_v8(
        cache_dir=root,
        profile="smoke",
        seed=20270808,
        workers=2,
        sf_depth=4,
        draughts_depth=3,
        auto_install_stockfish=False,
        output_path=out_path,
        heldout_cache_path=heldout_path,
        manifest_path=manifest_path,
        run_audit=True,
    )
    assert rep2 is not None and rep2["audit_passed"] is True
    assert torch.equal(corpus_obj["p2_policy_value"]["obs"], corpus_obj2["p2_policy_value"]["obs"])
    assert torch.equal(corpus_obj["p2_policy_value"]["best_action"], corpus_obj2["p2_policy_value"]["best_action"])
    assert torch.equal(corpus_obj["p2_policy_value"]["value_target"], corpus_obj2["p2_policy_value"]["value_target"])
    assert torch.equal(corpus_obj["p2_policy_value"]["state_hash"], corpus_obj2["p2_policy_value"]["state_hash"])


def test_corpus_v8_negative_audit_rejections(shared_smoke_v8: dict[str, Any]) -> None:
    heldout = shared_smoke_v8["heldout"]
    corpus_obj = shared_smoke_v8["corpus_obj"]
    h_hashes = {compute_canonical_state_hash(ep.env.encode_obs()) for ep in heldout}

    p2_base = corpus_obj["p2_policy_value"]
    q_chess_idx = int(((p2_base["domain_id"] == 4) & p2_base["is_quiet"]).nonzero(as_tuple=False)[0].item())
    opp_chess_mask = (p2_base["domain_id"] == 4) & p2_base["is_opponent_child"]

    # Negative 1: |cp_eval - qsearch_cp| > 65 cp inside quiet pool
    bad_noisy = copy.deepcopy(corpus_obj)
    bad_noisy["p2_policy_value"]["qsearch_cp"][q_chess_idx] = (
        bad_noisy["p2_policy_value"]["cp_eval"][q_chess_idx] + V8_QUIET_THRESHOLD_CP + 35.0
    )
    with pytest.raises(RuntimeError, match="quiet filter violated"):
        audit_corpus_v8(bad_noisy, heldout_hashes=h_hashes, dev_hashes=set(), run_terminal_reward_check=False)

    # Negative 2: VALUE_KNOWN_WIN (>= 5000 cp) leaked into quiet pool
    bad_vkw = copy.deepcopy(corpus_obj)
    bad_vkw["p2_policy_value"]["cp_eval"][q_chess_idx] = V8_VALUE_KNOWN_WIN_CP + 100.0
    bad_vkw["p2_policy_value"]["qsearch_cp"][q_chess_idx] = V8_VALUE_KNOWN_WIN_CP + 100.0
    with pytest.raises(RuntimeError, match="cp_eval"):
        audit_corpus_v8(bad_vkw, heldout_hashes=h_hashes, dev_hashes=set(), run_terminal_reward_check=False)

    # Negative 3: opponent_child sign regression (positive mean value)
    bad_sign = copy.deepcopy(corpus_obj)
    bad_sign["p2_policy_value"]["value_target"][opp_chess_mask] = 0.85
    with pytest.raises(RuntimeError, match="opponent_child mean value"):
        audit_corpus_v8(bad_sign, heldout_hashes=h_hashes, dev_hashes=set(), run_terminal_reward_check=False)

    # Negative 4: strict heldout leakage (injecting a heldout hash)
    bad_leak = copy.deepcopy(corpus_obj)
    leaked_ep = next(ep for ep in heldout if ep.bucket == "chess")
    leaked_obs = torch.tensor(leaked_ep.env.encode_obs(), dtype=torch.uint8)
    leaked_next = leaked_ep.env.clone(fast=False)
    leaked_next.step(leaked_ep.oracle_action)
    opp_idx = int(opp_chess_mask.nonzero(as_tuple=False)[0].item())
    bad_leak["p2_policy_value"]["obs"][opp_idx] = leaked_obs
    bad_leak["p2_policy_value"]["next_obs"][opp_idx] = torch.tensor(leaked_next.encode_obs(), dtype=torch.uint8)
    bad_leak["p2_policy_value"]["best_action"][opp_idx] = leaked_ep.oracle_action
    bad_leak["p2_policy_value"]["alt_actions"][opp_idx] = -1
    bad_leak["p2_policy_value"]["alt_actions"][opp_idx, 0] = leaked_ep.oracle_action
    bad_leak["p2_policy_value"]["alt_probs"][opp_idx] = 0.0
    bad_leak["p2_policy_value"]["alt_probs"][opp_idx, 0] = 1.0
    bad_leak["p2_policy_value"]["state_hash"][opp_idx] = compute_canonical_state_hash(leaked_obs)
    with pytest.raises(RuntimeError, match="Strict heldout leakage"):
        audit_corpus_v8(bad_leak, heldout_hashes=h_hashes, dev_hashes=set(), run_terminal_reward_check=False)

    # Negative 5: stage collapse (forcing all chess rows to dist=1 -> stages 1..4 empty)
    bad_stg = copy.deepcopy(corpus_obj)
    bad_stg["p2_policy_value"]["dist_to_goal"][bad_stg["p2_policy_value"]["domain_id"] == 4] = 1
    with pytest.raises(RuntimeError, match="stage collapse"):
        audit_corpus_v8(bad_stg, heldout_hashes=h_hashes, dev_hashes=set(), run_terminal_reward_check=False)

    # Negative 6: wrong Chess960 variant token inside chess960 domain
    bad_var = copy.deepcopy(corpus_obj)
    c960_idx = int((bad_var["p2_policy_value"]["domain_id"] == 5).nonzero(as_tuple=False)[0].item())
    bad_var["p2_policy_value"]["obs"][c960_idx, 1] = VAR_CHESS_STD
    bad_var["p2_policy_value"]["next_obs"][c960_idx, 1] = VAR_CHESS_STD
    bad_var["p2_policy_value"]["state_hash"][c960_idx] = compute_canonical_state_hash(
        bad_var["p2_policy_value"]["obs"][c960_idx]
    )
    with pytest.raises(RuntimeError, match="variant token mismatch"):
        audit_corpus_v8(bad_var, heldout_hashes=h_hashes, dev_hashes=set(), run_terminal_reward_check=False)

    # Negative 7: Rubik P1 immediate inverse pair
    bad_inv = copy.deepcopy(corpus_obj)
    p1_r_idx = int((bad_inv["p1_transitions"]["domain_id"] <= 3).nonzero(as_tuple=False)[0].item())
    a0 = int(bad_inv["p1_transitions"]["action_seq"][p1_r_idx, 0].item())
    bad_inv["p1_transitions"]["action_seq"][p1_r_idx, 1] = rubik_inverse_action(a0)
    bad_inv["p1_transitions"]["step_mask"][p1_r_idx, 1] = True
    with pytest.raises(RuntimeError, match="inverse|transition|invertibility"):
        audit_corpus_v8(bad_inv, heldout_hashes=h_hashes, dev_hashes=set(), run_terminal_reward_check=False)

    # Negative 8: Rubik hs_horizon > 8
    bad_hs = copy.deepcopy(corpus_obj)
    r_idx = int(((bad_hs["p2_policy_value"]["domain_id"] <= 3) & bad_hs["p2_policy_value"]["has_hs"]).nonzero(as_tuple=False)[0].item())
    bad_hs["p2_policy_value"]["hs_horizon"][r_idx] = 11
    with pytest.raises(RuntimeError, match="hs_horizon"):
        audit_corpus_v8(bad_hs, heldout_hashes=h_hashes, dev_hashes=set(), run_terminal_reward_check=False)


def test_corpus_v8_trainer_integration_goals_legal_cache_and_phase2_step(shared_smoke_v8: dict[str, Any]) -> None:
    out_path = shared_smoke_v8["out_path"]
    loaded = load_corpus_v8_for_trainer(out_path, workers=1)

    expected_keys = {
        "p1_obs",
        "p1_goal",
        "p1_act",
        "p1_inv_act",
        "p1_tchg",
        "p1_vtrans",
        "p1_vmacro",
        "p1_vterm",
        "p1_tidx",
        "p1_win",
        "p1_lose",
        "p1_2p",
        "p1_bkt",
        "p1_stg",
        "p2_obs",
        "p2_hs",
        "p2_has_hs",
        "p2_goal",
        "p2_legal",
        "p2_alts",
        "p2_alt_p",
        "p2_val",
        "p2_dist",
        "p2_has_dist",
        "p2_2p",
        "p2_tac",
        "p2_bkt",
        "p2_stg",
        "p2_dom",
        "p2_cp_eval",
        "p2_qsearch_cp",
        "p2_wdl_z",
        "p2_piece_count",
        "p2_is_quiet",
        "p2_is_endgame_mlh",
        "p2_is_opponent_child",
        "p2_is_tactical",
    }
    assert expected_keys.issubset(set(loaded.keys()))
    assert loaded["p2_obs"].shape == (1400, OBS_LENGTH)
    assert loaded["p2_goal"].shape == (1400, GOAL_LENGTH)
    assert loaded["p2_is_opponent_child"].dtype == torch.bool
    assert loaded["p2_is_tactical"].dtype == torch.bool

    # Goal encoding check: all rows including opponent children MUST encode canonical solver_to_move=True POV!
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
        assert not bool((goal[m_opp, 2] == 82).any().item())

    d_exp_t = torch.tensor(Draughts100Env().encode_goal(solver_to_move=True), dtype=torch.uint8)
    d_opp = (dom == 6) & is_opp
    d_root = (dom == 6) & (~is_opp)
    assert d_opp.any() and d_root.any()
    assert bool((goal[d_opp] == d_exp_t).all().item())
    assert bool((goal[d_root] == d_exp_t).all().item())
    assert not bool((goal[d_opp, 2] == 74).any().item())

    # Stale legal_cache digest invalidation test
    lc_path = out_path.with_suffix(".legal_cache.pt")
    stale_lc = torch.load(str(lc_path), map_location="cpu", weights_only=True)
    stale_lc["state_hashes_digest"] = "0000000000000000deadbeef"
    stale_lc["p2_legal"].fill_(-1)
    torch.save(stale_lc, str(lc_path))
    rebuilt_leg, _, _ = build_or_load_legal_cache_v8(out_path, workers=1, save_cache=True)
    assert bool((rebuilt_leg[:, 0] >= 0).all().item())

    # Plug directly into train_solver_v3 BucketIndexSampler + _phase2_step_v3
    sampler = BucketIndexSampler(loaded["p2_bkt"], loaded["p2_stg"])
    rng_np = np.random.default_rng(77)
    bprobs = np.full((len(BUCKETS),), 1.0 / len(BUCKETS), dtype=np.float64)
    for max_stg in range(5):
        idxs = sampler.sample_indices(28, bprobs, max_stg, rng_np)
        assert idxs.shape == (28,)

    idxs = torch.from_numpy(sampler.sample_indices(16, bprobs, 4, rng_np)).long()
    batch = {
        "obs": loaded["p2_obs"][idxs].long(),
        "hs": loaded["p2_hs"][idxs].long(),
        "has_hs": loaded["p2_has_hs"][idxs].bool(),
        "goal": loaded["p2_goal"][idxs].long(),
        "legal": loaded["p2_legal"][idxs].long(),
        "alts": loaded["p2_alts"][idxs].long(),
        "alt_p": loaded["p2_alt_p"][idxs].float(),
        "val": loaded["p2_val"][idxs].float(),
        "dist": loaded["p2_dist"][idxs].float(),
        "has_dist": loaded["p2_has_dist"][idxs].float(),
        "is_2p": loaded["p2_2p"][idxs].float(),
        "is_tac": loaded["p2_tac"][idxs].float(),
        "dom": loaded["p2_dom"][idxs].long(),
        "cp_eval": loaded["p2_cp_eval"][idxs].float(),
        "qsearch_cp": loaded["p2_qsearch_cp"][idxs].float(),
        "wdl_z": loaded["p2_wdl_z"][idxs].float(),
        "piece_count": loaded["p2_piece_count"][idxs].long(),
        "is_quiet": loaded["p2_is_quiet"][idxs].bool(),
        "is_endgame_mlh": loaded["p2_is_endgame_mlh"][idxs].bool(),
    }

    cfg = UnifiedSolverConfig.v3_384()
    model = SolverSystemTwoModel(cfg, seed=13)
    bs = OnlineSphericalEMeansBank(cfg.ks_clusters, cfg.latent_dimensions, seed=13)
    bo = OnlineSphericalEMeansBank(cfg.ko_clusters, cfg.operator_dimensions, seed=14)
    aux_pi = torch.nn.Linear(cfg.latent_dimensions, ACTION_COUNT)
    aux_vd = torch.nn.Linear(cfg.latent_dimensions, 2)
    aux_phase = PieceCountPhaseValueHead(cfg.latent_dimensions)
    opt = torch.optim.AdamW(
        list(model.parameters()) + list(aux_pi.parameters()) + list(aux_vd.parameters()) + list(aux_phase.parameters()),
        lr=1e-4,
    )
    rep_step = _phase2_step_v3(
        model=model,
        optimizer=opt,
        scaler=None,
        amp_dtype=torch.float32,
        use_amp=False,
        bank_s=bs,
        bank_o=bo,
        batch=batch,
        aux_pi_head=aux_pi,
        aux_vd_head=aux_vd,
        aux_phase_head=aux_phase,
    )
    assert np.isfinite(rep_step["p2_total"])
    assert np.isfinite(rep_step["p2_val"])
    assert np.isfinite(rep_step["p2_pi"])


def test_chess960_castling_and_scharnagl_fidelity() -> None:
    rng = random.Random(960)
    sampled_sch = rng.sample(range(960), 60)
    castling_verified = 0

    for sch in sampled_sch:
        env = ChessEnv(chess960=True, scharnagl=sch)
        assert env.board.chess960 is True
        obs = env.encode_obs()
        assert obs[1] == VAR_CHESS_960
        rec = decode_obs_to_env(obs)
        assert isinstance(rec, ChessEnv) and rec.board.chess960 is True
        assert rec.encode_obs() == obs

        # Clear pieces between king and rooks on rank 1 to test legal Chess960 castling moves
        b = env.board.copy(stack=False)
        for sq in range(8):
            p = b.piece_at(sq)
            if p is not None and p.piece_type not in (chess.KING, chess.ROOK):
                b.remove_piece_at(sq)
        if not b.is_valid():
            continue
        c_env = ChessEnv(board=b, chess960=True, scharnagl=sch)
        amap = c_env.legal_action_map()
        castles = [(aid, mv) for aid, mv in amap.items() if c_env.board.is_castling(mv)]
        for aid, mv in castles:
            assert mv.uci() in {m.uci() for m in c_env.board.legal_moves}
            obs_arr = np.asarray(c_env.encode_obs(), dtype=np.uint8)
            nxt = c_env.clone(fast=False)
            nxt.step(aid)
            nxt_arr = np.asarray(nxt.encode_obs(), dtype=np.uint8)
            assert _is_markov_exact_step(obs_arr, aid, nxt_arr)
            castling_verified += 1

    assert castling_verified >= 40


def test_draughts100_hard_tactical_and_multi_capture_turn_ownership() -> None:
    rng = random.Random(100)
    multi_seen = 0
    for _ in range(40):
        env = _sample_draughts_hard_tactical(rng, search_depth=3)
        assert env.outcome == "ongoing"
        assert env.active_jump_square == -1
        raw = env._legal_moves_internal()
        if any(info[2] >= 0 and not info[4] for info in raw.values()):
            multi_seen += 1
        act = env.legal_actions()[0]
        obs_arr = np.asarray(env.encode_obs(), dtype=np.uint8)
        nxt = env.clone()
        nxt.step(act)
        assert _is_markov_exact_step(obs_arr, act, np.asarray(nxt.encode_obs(), dtype=np.uint8))
    assert multi_seen >= 1


def test_stockfish_mock_multipv_sorting_and_value_known_win_guard() -> None:
    env = ChessEnv()
    amap = env.legal_action_map()
    moves = list(amap.values())[:3]

    class _MockEngine:
        def analyse(self, board: chess.Board, limit: Any, multipv: int = 1) -> Any:
            if getattr(limit, "nodes", None) == 1:
                return {"score": chess.engine.PovScore(chess.engine.Cp(20), chess.WHITE)}
            # Deliberately return PV1 with LOWER score than PV2 to test sorting & root_cp selection
            return [
                {"pv": [moves[0]], "score": chess.engine.PovScore(chess.engine.Cp(40), chess.WHITE)},
                {"pv": [moves[1]], "score": chess.engine.PovScore(chess.engine.Cp(260), chess.WHITE)},
                {"pv": [moves[2]], "score": chess.engine.PovScore(chess.engine.Cp(-50), chess.WHITE)},
            ]

    res = _analyze_chess_v8(_MockEngine(), env, sf_depth=8, top_k=6)
    assert res is not None
    uci_map = {mv.uci(): aid for aid, mv in amap.items()}
    assert res["scored"][0][0] == uci_map[moves[1].uci()]
    assert res["cp_eval"] == pytest.approx(260.0)
    assert res["qsearch_cp"] == pytest.approx(20.0)

    # Verify stage balancer handles mixed finite + non-finite chess/chess960/draughts/rubik rows cleanly
    n = 50
    d2 = torch.full((n,), 4, dtype=torch.int8)
    dist = torch.full((n,), -1, dtype=torch.int16)
    is_q = torch.ones((n,), dtype=torch.bool)
    is_eg = torch.zeros((n,), dtype=torch.bool)
    is_tac = torch.zeros((n,), dtype=torch.bool)
    is_opp = torch.zeros((n,), dtype=torch.bool)
    stg = compute_v8_p2_stages(d2, dist, is_q, is_eg, is_tac, is_opp)
    assert [int((stg == s).sum().item()) for s in range(5)] == [10, 10, 10, 10, 10]


def test_cli_main_cached_invocation(shared_smoke_v8: dict[str, Any]) -> None:
    out_path = shared_smoke_v8["out_path"]
    heldout_path = shared_smoke_v8["heldout_path"]
    rc = cv8.main(
        [
            "--profile",
            "smoke",
            "--output",
            str(out_path),
            "--heldout-path",
            str(heldout_path),
            "--no-auto-stockfish",
        ]
    )
    assert rc == 0
    assert out_path.with_name(f"{out_path.stem}_manifest.json").is_file()

from __future__ import annotations

import copy
import math
import random
import sys
from pathlib import Path

import chess
import numpy as np
import pytest
import torch

_COLAB_DIR = str(Path(__file__).resolve().parent)
if _COLAB_DIR not in sys.path:
    sys.path.insert(0, _COLAB_DIR)

from corpus_v3 import build_fixed_eval_suite  # noqa: E402
from corpus_v6_state_model import (  # noqa: E402
    V6_DOMAINS,
    V6_DOMAIN_TO_ID,
    build_or_load_corpus_v6,
    compute_canonical_state_hash,
    extract_heldout_hashes,
    load_corpus_v6_for_trainer,
)
from envs_unified import ACTION_COUNT, OBS_LENGTH, ChessEnv, RubikEnv, _chess_canonical_action, rubik_inverse_action  # noqa: E402
from gumbel_muzero_adapter import (  # noqa: E402
    GumbelMuZeroConfig,
    compute_completed_q,
    normalize_q_values,
    sigma_transform,
)
from rubik2x2_bfs_oracle import (  # noqa: E402
    NUM_2X2_CANONICAL_STATES,
    NUM_CUBE_ROTATIONS,
    OEIS_A080601_COUNTS,
    build_or_load_2x2_bfs_table,
    compute_shannon_entropy,
    coord_to_stickers,
    phi_g_action,
    phi_g_stickers,
    query_2x2_state,
    query_canonical_coord_with_rotation,
    sample_2x2_stratified_coords,
    stickers_to_coord,
)
from solver_model import OnlineSphericalEMeansBank, SolverSystemTwoModel, UnifiedSolverConfig  # noqa: E402
from train_solver_v3 import (  # noqa: E402
    DAggerBuffer,
    DomainStratifiedRingBuffer,
    PgxGumbelSelfPlayRunner,
    _phase1_step_v3,
    _phase2_step_v3,
    _replenish_online_dagger,
    build_lr_lambda,
    compute_pgx_terminal_q,
    resolve_training_lr,
    train_v3,
)
from verify_corpus_v6 import verify_corpus_v6  # noqa: E402


# ---------------------------------------------------------------------------
# 1. rubik2x2_bfs_oracle tests
# ---------------------------------------------------------------------------


def test_rubik2x2_bfs_oeis_and_cache(tmp_path: Path) -> None:
    tbl = build_or_load_2x2_bfs_table(cache_dir=tmp_path)
    assert tbl.shape == (NUM_2X2_CANONICAL_STATES,)
    assert tbl.dtype == np.uint8
    assert (tmp_path / "rubik2x2_bfs_dist.npy").exists()

    counts = np.bincount(tbl, minlength=12)
    assert {int(d): int(counts[d]) for d in range(len(counts))} == OEIS_A080601_COUNTS
    assert int(counts.sum()) == NUM_2X2_CANONICAL_STATES

    # Reload from disk cache preserves exact OEIS table
    tbl_reload = build_or_load_2x2_bfs_table(cache_dir=tmp_path)
    assert np.array_equal(tbl, tbl_reload)


def test_rubik2x2_coord_roundtrip_and_phi_g_equivariance(tmp_path: Path) -> None:
    tbl = build_or_load_2x2_bfs_table(cache_dir=tmp_path)
    env_solved = RubikEnv(2)
    solved = list(env_solved.stickers)

    for c in (0, 1, 777, 123456, NUM_2X2_CANONICAL_STATES - 1):
        st = coord_to_stickers(c)
        assert stickers_to_coord(st) == c

    # Construct a canonical non-trivial state
    probe = RubikEnv(2, coord_to_stickers(424242)).stickers
    covered_actions: set[int] = set()
    for g in range(NUM_CUBE_ROTATIONS):
        assert phi_g_stickers(solved, g) == solved
        rot_probe = phi_g_stickers(probe, g)
        for a in range(18):
            ga = phi_g_action(g, a)
            covered_actions.add(ga)

            e_lhs = RubikEnv(2, rot_probe)
            e_lhs.step(ga)
            e_rhs = RubikEnv(2, probe)
            e_rhs.step(a)
            assert e_lhs.stickers == phi_g_stickers(e_rhs.stickers, g)

            assert phi_g_action(g, rubik_inverse_action(a)) == rubik_inverse_action(ga)

    assert covered_actions == set(range(18))

    # Verify arbitrary scrambles (using all 18 moves) and canonical stratified samples
    rng = random.Random(2026)
    for d in range(1, 12):
        e, _ = RubikEnv.scramble(2, d, rng)
        q = query_2x2_state(e.stickers, cache_dir=tmp_path)
        assert 0 <= q["d_star"] <= d
        assert len(q["path"]) == q["d_star"]
        chk = e.clone()
        for act in q["path"]:
            chk.step(act)
        assert chk.is_solved
        for opt_a in q["optimal_actions"]:
            nxt = e.clone()
            nxt.step(opt_a)
            assert query_2x2_state(nxt.stickers, cache_dir=tmp_path)["d_star"] == q["d_star"] - 1

    # Verify value monotonicity & entropy bound across stratified samples
    pairs = sample_2x2_stratified_coords(500, rng, cache_dir=tmp_path, hard_fraction=0.60)
    ents = []
    vals_by_d: dict[int, float] = {}
    for coord, g in pairs:
        info = query_canonical_coord_with_rotation(coord, g, tbl)
        vals_by_d[info["d_star"]] = info["value_target"]
        ents.append(compute_shannon_entropy(info["action_probs"]))
        assert abs(sum(p for _, p in info["action_probs"]) - 1.0) <= 1e-6
    assert sum(ents) / len(ents) <= 0.75
    for d in sorted(vals_by_d.keys()):
        if (d + 1) in vals_by_d:
            assert vals_by_d[d] > vals_by_d[d + 1]


# ---------------------------------------------------------------------------
# 2. corpus_v6_state_model smoke & verify_corpus_v6 negative/positive tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def smoke_corpus_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cdir = tmp_path_factory.mktemp("v6_smoke")
    _, out_path = build_or_load_corpus_v6(
        cache_dir=cdir,
        profile="smoke",
        workers=2,
        sf_depth=4,
        auto_install_stockfish=False,
    )
    return out_path


def test_smoke_corpus_v6_schema_and_trainer_loader(smoke_corpus_path: Path) -> None:
    loaded = torch.load(str(smoke_corpus_path), map_location="cpu", weights_only=True)
    p1 = loaded["p1_transitions"]
    p2 = loaded["p2_policy_value"]

    assert p1["domain_id"].dtype == torch.int8
    assert p1["obs_seq"].dtype == torch.uint8 and p1["obs_seq"].shape == (700, 5, OBS_LENGTH)
    assert p1["action_seq"].dtype == torch.int16 and p1["action_seq"].shape == (700, 4)
    assert p1["inv_act_seq"].dtype == torch.int16 and p1["inv_act_seq"].shape == (700, 4)
    assert p1["step_mask"].dtype == torch.bool and p1["step_mask"].shape == (700, 4)
    assert p1["is_terminal"].dtype == torch.bool and p1["is_terminal"].shape == (700, 4)
    assert p1["dist_delta"].dtype == torch.int8 and p1["dist_delta"].shape == (700, 4)

    assert p2["domain_id"].dtype == torch.int8
    assert p2["obs"].dtype == torch.uint8 and p2["obs"].shape == (1400, OBS_LENGTH)
    assert p2["next_obs"].dtype == torch.uint8 and p2["next_obs"].shape == (1400, OBS_LENGTH)
    assert p2["hs_obs"].dtype == torch.uint8 and p2["hs_obs"].shape == (1400, OBS_LENGTH)
    assert p2["has_hs"].dtype == torch.bool and p2["has_hs"].shape == (1400,)
    assert p2["hs_horizon"].dtype == torch.uint8 and p2["hs_horizon"].shape == (1400,)
    assert p2["best_action"].dtype == torch.int16 and p2["best_action"].shape == (1400,)
    assert p2["alt_actions"].dtype == torch.int16 and p2["alt_actions"].shape == (1400, 8)
    assert p2["alt_probs"].dtype == torch.float16 and p2["alt_probs"].shape == (1400, 8)
    assert p2["target_type"].dtype == torch.int8 and p2["target_type"].shape == (1400,)
    assert p2["value_target"].dtype == torch.float32 and p2["value_target"].shape == (1400,)
    assert p2["dist_to_goal"].dtype == torch.int16 and p2["dist_to_goal"].shape == (1400,)
    assert p2["state_hash"].dtype == torch.uint64 and p2["state_hash"].shape == (1400,)

    # All 7 domains present in both P1 and P2
    assert set(p1["domain_id"].tolist()) == set(range(len(V6_DOMAINS)))
    assert set(p2["domain_id"].tolist()) == set(range(len(V6_DOMAINS)))

    # Verify clean pass on all 6 invariants
    rep = verify_corpus_v6(smoke_corpus_path)
    assert rep["heldout_overlap"] == 0
    assert rep["has_hs_share"] >= 0.95
    assert rep["rubik_2x2_mean_entropy"] <= 0.75
    assert rep["max_prob_sum_err"] <= 1e-3

    # Verify trainer loader maps v6 into trainer tensors cleanly
    tr = load_corpus_v6_for_trainer(smoke_corpus_path)
    assert tr["p1_obs"].shape == (700, 5, OBS_LENGTH)
    assert tr["p1_inv_act"].shape == (700, 4)
    assert tr["p2_alts"].shape == (1400, 8)
    assert tr["p2_has_hs"].dtype == torch.bool
    assert (tr["p2_legal"][:, 0] >= 0).all()


def _clone_corpus(data: dict) -> dict:
    return {
        "p1_transitions": {k: v.clone() for k, v in data["p1_transitions"].items()},
        "p2_policy_value": {k: v.clone() for k, v in data["p2_policy_value"].items()},
        "meta": copy.deepcopy(data["meta"]),
    }


def test_verify_corpus_v6_fails_on_every_corrupted_invariant(smoke_corpus_path: Path) -> None:
    clean = torch.load(str(smoke_corpus_path), map_location="cpu", weights_only=True)
    heldout_hashes = extract_heldout_hashes()

    # 1. Flip 1 byte in next_obs
    bad_next = _clone_corpus(clean)
    bad_next["p2_policy_value"]["next_obs"][0, 5] ^= 1
    with pytest.raises(RuntimeError, match="next_obs"):
        verify_corpus_v6(bad_next, heldout_hashes=heldout_hashes, run_terminal_reward_check=False)

    # 2. Break 1 inverse action in P1 Rubik
    bad_inv = _clone_corpus(clean)
    r_idx = int(torch.nonzero(bad_inv["p1_transitions"]["domain_id"] == 0, as_tuple=False)[0].item())
    a0 = int(bad_inv["p1_transitions"]["action_seq"][r_idx, 0].item())
    bad_inv["p1_transitions"]["inv_act_seq"][r_idx, 0] = (a0 + 1) % 18
    with pytest.raises(RuntimeError, match="invertibility|inv_act_seq"):
        verify_corpus_v6(bad_inv, heldout_hashes=heldout_hashes, run_terminal_reward_check=False)

    # 3. Set all-zero hs_obs while has_hs=True
    bad_hs = _clone_corpus(clean)
    hs_idx = int(torch.nonzero(bad_hs["p2_policy_value"]["has_hs"], as_tuple=False)[0].item())
    bad_hs["p2_policy_value"]["hs_obs"][hs_idx].zero_()
    with pytest.raises(RuntimeError, match="Subgoal hygiene"):
        verify_corpus_v6(bad_hs, heldout_hashes=heldout_hashes, run_terminal_reward_check=False)

    # 4. Inject non-trivial heldout hash
    bad_leak = _clone_corpus(clean)
    suite = build_fixed_eval_suite(episodes_per_bucket=40, seed=20261203)
    target_ep = next(ep for ep in suite if ep.bucket == "rubik_3x3")
    r3_row = int(torch.nonzero(bad_leak["p2_policy_value"]["domain_id"] == V6_DOMAIN_TO_ID["rubik_3x3"], as_tuple=False)[0].item())
    # Make row observation match heldout ep cleanly by copying env obs/next/action
    ep_obs = np.asarray(target_ep.env.encode_obs(), dtype=np.uint8)
    nxt_e = target_ep.env.clone()
    nxt_e.step(target_ep.oracle_action)
    bad_leak["p2_policy_value"]["obs"][r3_row] = torch.from_numpy(ep_obs)
    bad_leak["p2_policy_value"]["next_obs"][r3_row] = torch.from_numpy(np.asarray(nxt_e.encode_obs(), dtype=np.uint8))
    bad_leak["p2_policy_value"]["best_action"][r3_row] = int(target_ep.oracle_action)
    bad_leak["p2_policy_value"]["alt_actions"][r3_row] = torch.tensor([int(target_ep.oracle_action)] + [-1] * 7, dtype=torch.int16)
    bad_leak["p2_policy_value"]["alt_probs"][r3_row] = torch.tensor([1.0] + [0.0] * 7, dtype=torch.float16)
    bad_leak["p2_policy_value"]["state_hash"][r3_row] = compute_canonical_state_hash(ep_obs)
    with pytest.raises(RuntimeError, match="leakage"):
        verify_corpus_v6(bad_leak, heldout_hashes=heldout_hashes, run_terminal_reward_check=False)

    # 5. Corrupt alt_probs sum
    bad_prob = _clone_corpus(clean)
    bad_prob["p2_policy_value"]["alt_probs"][0, 0] = 0.5
    with pytest.raises(RuntimeError, match="alt_probs"):
        verify_corpus_v6(bad_prob, heldout_hashes=heldout_hashes, run_terminal_reward_check=False)

    # 6. Drop all negative rewards in chess
    bad_val = _clone_corpus(clean)
    ch_mask = bad_val["p2_policy_value"]["domain_id"] == V6_DOMAIN_TO_ID["chess"]
    bad_val["p2_policy_value"]["value_target"][ch_mask] = bad_val["p2_policy_value"]["value_target"][ch_mask].abs()
    with pytest.raises(RuntimeError, match="Signed value"):
        verify_corpus_v6(bad_val, heldout_hashes=heldout_hashes, run_terminal_reward_check=False)


# ---------------------------------------------------------------------------
# 3. #1103 & v6 Training Pipeline Fixes
# ---------------------------------------------------------------------------


def test_dagger_prob_alts_preserves_sharp_distribution() -> None:
    buf = DAggerBuffer(capacity=32, max_alts=8)
    env = ChessEnv()
    sharp = [(10, 0.94), (20, 0.02), (30, 0.02), (40, 0.01), (50, 0.01)]
    buf.add(
        obs=env.encode_obs(),
        hs=env.encode_obs(),
        goal=env.encode_goal(),
        legal=[10, 20, 30, 40, 50],
        oracle_act=10,
        alts=[20, 30, 40, 50],
        val=0.2,
        dist=8.0,
        is_2p=True,
        is_tac=False,
        prob_alts=sharp,
        has_hs=True,
    )
    p_stored = buf.alt_p[0].astype(np.float64)
    assert float(p_stored[0]) >= 0.93
    assert abs(float(p_stored.sum()) - 1.0) <= 1e-3
    # Shannon entropy should remain sharp (~0.30), not flattened near ln(5)=1.61
    nz = p_stored[p_stored > 0]
    ent = float(-np.sum(nz * np.log(nz)))
    assert ent < 0.45

    # Compare against legacy scored_alts path to prove _pack_weighted_targets was bypassed
    buf_legacy = DAggerBuffer(capacity=32, max_alts=8)
    buf_legacy.add(
        obs=env.encode_obs(),
        hs=env.encode_obs(),
        goal=env.encode_goal(),
        legal=[10, 20, 30, 40, 50],
        oracle_act=10,
        alts=[20, 30, 40, 50],
        val=0.2,
        dist=8.0,
        is_2p=True,
        is_tac=False,
        scored_alts=sharp,
    )
    assert float(buf_legacy.alt_p[0][0]) < 0.40


def test_domain_stratified_ring_buffer_caps_chess_quota() -> None:
    buf = DomainStratifiedRingBuffer(capacity=1000, max_alts=8)
    c_env = ChessEnv()
    c960_env = ChessEnv(chess960=True, scharnagl=42)
    r2 = RubikEnv(2)
    r3 = RubikEnv(3)
    r4 = RubikEnv(4)
    r5 = RubikEnv(5)
    envs_by_dom = [(0, r2, False), (1, r3, False), (2, r4, False), (3, r5, False), (5, c960_env, True)]

    for dom, e, is2p in envs_by_dom:
        act = e.valid_actions[0] if not is2p else e.legal_actions()[0]
        for _ in range(150):
            buf.add(
                obs=e.encode_obs(),
                hs=e.encode_obs(),
                goal=e.encode_goal(),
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

    # Flood with 800 Pgx chess rows
    c_act = c_env.legal_actions()[0]
    for _ in range(800):
        buf.add(
            obs=c_env.encode_obs(),
            hs=c_env.encode_obs(),
            goal=c_env.encode_goal(),
            legal=[c_act],
            oracle_act=c_act,
            alts=[c_act],
            prob_alts=[(c_act, 1.0)],
            val=0.0,
            dist=8.0,
            is_2p=True,
            is_tac=False,
            domain_id=4,
        )

    counts = buf.domain_counts()
    assert counts[4] <= 200
    assert counts[4] / float(len(buf)) <= 0.25  # 200 / (150+150+120+150+200+150)

    rng_np = np.random.default_rng(7)
    batch = buf.sample(400, rng_np)
    chess_frac = float((batch["domain_id"] == 4).float().mean().item())
    assert chess_frac <= 0.26


def test_gumbel_c_scale_and_spread_clamp() -> None:
    cfg = GumbelMuZeroConfig()
    assert cfg.c_scale == pytest.approx(0.1)

    # Tiny 0.01 critic noise should NOT amplify normalized Q to [0, 1] or swing logits by +50
    q_np = np.array([[0.50, 0.51, 0.505]], dtype=np.float64)
    norm_np = normalize_q_values(q_np)
    assert float(norm_np.max() - norm_np.min()) <= 0.04 + 1e-9

    q_t = torch.tensor(q_np, dtype=torch.float32)
    norm_t = normalize_q_values(q_t)
    assert torch.allclose(norm_t, torch.tensor(norm_np, dtype=torch.float32), atol=1e-6)

    completed = compute_completed_q(
        root_value=np.array([0.505]),
        visits=np.array([[4, 2, 0]]),
        priors=np.array([[0.4, 0.4, 0.2]]),
        q_values=q_np,
        normalize=True,
    )
    sig = sigma_transform(completed, max_visit=np.array([4]), config=cfg)
    assert float(sig.max() - sig.min()) < 0.30  # vs +50 before fix!


def test_pgx_terminal_reward_sign_and_chess_self_mate() -> None:
    # 1. Verify Fool's Mate outcome & loss POV
    env = ChessEnv()
    for uci in ("f2f3", "e7e5", "g2g4", "d8h4"):
        env.step(_chess_canonical_action(env.board, chess.Move.from_uci(uci)))
    assert env.outcome == "side_to_move_lost"

    # 2. Verify compute_pgx_terminal_q on checkmate win (+1), draw (0), illegal move (-1), ongoing (-child_val)
    done_t = torch.tensor([True, True, True, False], dtype=torch.bool)
    rew_t = torch.tensor([-1.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    c_val = torch.tensor([0.2, 0.2, 0.2, 0.35], dtype=torch.float32)
    q_col = compute_pgx_terminal_q(done_t, rew_t, c_val)
    assert torch.allclose(q_col, torch.tensor([1.0, 0.0, -1.0, -0.35]), atol=1e-6)


def test_phase2_has_hs_false_masks_subgoal_and_phase1_cycle_and_lr() -> None:
    # Small CPU model to test _phase1_step_v3 L_cycle & _phase2_step_v3 has_hs masking
    torch.manual_seed(11)
    cfg = UnifiedSolverConfig(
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
    model = SolverSystemTwoModel(cfg, seed=11)
    bank_s = OnlineSphericalEMeansBank(cfg.ks_clusters, cfg.latent_dimensions, total_steps=50, seed=11)
    bank_o = OnlineSphericalEMeansBank(cfg.ko_clusters, cfg.operator_dimensions, total_steps=50, seed=12)
    bank_s.update(torch.randn(32, cfg.latent_dimensions))
    bank_o.update(torch.randn(32, cfg.operator_dimensions))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # Phase 1 K=4 with inv_actions (L_cycle)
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
    rep1 = _phase1_step_v3(model, opt, None, torch.float32, False, bank_s, bank_o, b1, rollout_horizon=8, tau_ema=0.96)
    assert math.isfinite(rep1["p1_total"])
    assert rep1["p1_cycle"] > 0.0

    # Phase 2 with has_hs=False + zeroed hs masks out sub_loss completely (== 0.0)
    c_env = ChessEnv()
    leg = c_env.legal_actions()
    b2 = {
        "obs": torch.tensor([c_env.encode_obs(), c_env.encode_obs()], dtype=torch.long),
        "hs": torch.zeros((2, OBS_LENGTH), dtype=torch.long),
        "has_hs": torch.tensor([False, False], dtype=torch.bool),
        "goal": torch.tensor([c_env.encode_goal(), c_env.encode_goal()], dtype=torch.long),
        "legal": torch.tensor([leg + [-1] * (128 - len(leg))] * 2, dtype=torch.long),
        "alts": torch.tensor([[leg[0]] + [-1] * 7] * 2, dtype=torch.long),
        "alt_p": torch.tensor([[1.0] + [0.0] * 7] * 2, dtype=torch.float32),
        "val": torch.tensor([0.1, -0.1], dtype=torch.float32),
        "dist": torch.tensor([16.0, 16.0], dtype=torch.float32),
        "has_dist": torch.tensor([0.0, 0.0], dtype=torch.float32),
        "is_2p": torch.tensor([1.0, 1.0], dtype=torch.float32),
        "is_tac": torch.tensor([0.0, 0.0], dtype=torch.float32),
    }
    rep2 = _phase2_step_v3(model, opt, None, torch.float32, False, bank_s, bank_o, b2)
    assert math.isfinite(rep2["p2_total"])
    assert rep2["p2_sub"] == 0.0

    # single_cycle LR monotonicity (no jump at half_steps=15,000) & warm-start peak cap <= 1.2e-4
    assert resolve_training_lr(2.8e-4, "single_cycle", "ckpt_dir") <= 1.2e-4
    lr_fn = build_lr_lambda("single_cycle", max_steps=30_000)
    vals = [lr_fn(s) for s in range(0, 30_001, 500)]
    warmup_end = min(200, max(10, 30_000 // 30))
    decay_vals = [lr_fn(s) for s in range(warmup_end, 30_001, 250)]
    assert all(decay_vals[i] >= decay_vals[i + 1] - 1e-12 for i in range(len(decay_vals) - 1))
    assert lr_fn(15_001) <= lr_fn(14_999) + 1e-12
    assert max(vals) <= 1.0 + 1e-9


def test_pgx_gumbel_runner_and_replenish_and_gate(smoke_corpus_path: Path, tmp_path: Path) -> None:
    torch.manual_seed(17)
    cfg = UnifiedSolverConfig(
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
    model = SolverSystemTwoModel(cfg, seed=17)
    bank_s = OnlineSphericalEMeansBank(cfg.ks_clusters, cfg.latent_dimensions, total_steps=50, seed=17)
    bank_o = OnlineSphericalEMeansBank(cfg.ko_clusters, cfg.operator_dimensions, total_steps=50, seed=18)
    bank_s.update(torch.randn(32, cfg.latent_dimensions))
    bank_o.update(torch.randn(32, cfg.operator_dimensions))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    buf = DomainStratifiedRingBuffer(capacity=500, max_alts=8)
    runner = PgxGumbelSelfPlayRunner(batch_size=4, gumbel_sims=4, use_pgx=False, seed=17, device=torch.device("cpu"))
    assert runner.gmz_cfg.c_scale == pytest.approx(0.1)

    rep = runner.step(model, opt, None, torch.float32, False, bank_s, bank_o, buf)
    assert math.isfinite(rep["kl"])
    _replenish_online_dagger(buf, random.Random(17), cache_dir=smoke_corpus_path.parent, per_domain=1)
    assert len(buf) > 0
    counts = buf.domain_counts()
    for d in (0, 1, 2, 3, 5, 6):
        assert counts[d] >= 1

    # Any valid entries pushed by runner with has_hs=True must have non-zero hs
    for b_dom in buf.buckets.values():
        for h_arr, h_flag in zip(b_dom.hs, b_dom.has_hs):
            if h_flag:
                assert bool(np.any(h_arr != 0))
            else:
                assert not bool(np.any(h_arr != 0))

    # Optional live PgxBatchAdapter("chess") reward sign check when pgx+jax installed
    try:
        from pgx_ludax_adapter import PgxBatchAdapter, detect_backends

        bk = detect_backends()
        if bk.get("pgx") and bk.get("jax"):
            adapter = PgxBatchAdapter("chess", batch_size=2, seed=0, output_backend="torch", device="cpu")
            e0 = ChessEnv()
            fools = ["f2f3", "e7e5", "g2g4", "d8h4"]
            for ply, uci in enumerate(fools):
                act_b = _chess_canonical_action(e0.board, chess.Move.from_uci(uci))
                e0.step(act_b)
                acts = np.array([act_b, 0 if ply == len(fools) - 1 else act_b], dtype=np.int32)
                step_out = adapter.step(acts)
            done_t = (step_out.terminated | step_out.truncated).bool()
            rew_t = step_out.reward.float()
            q_col = compute_pgx_terminal_q(done_t, rew_t, torch.zeros_like(rew_t))
            assert float(q_col[0].item()) == pytest.approx(1.0)
            assert float(q_col[1].item()) == pytest.approx(-1.0)
    except ImportError:
        pass

    # Corrupted corpus_v6 must block train_v3 BEFORE training starts
    corrupted_path = tmp_path / "corrupt_v6.pt"
    raw = torch.load(str(smoke_corpus_path), map_location="cpu", weights_only=True)
    raw["p2_policy_value"]["alt_probs"][0, 0] = 0.25
    torch.save(raw, str(corrupted_path))

    import argparse

    bad_args = argparse.Namespace(
        cache_dir=str(tmp_path / "cache_bad"),
        output_dir=str(tmp_path / "out_bad"),
        resume_from="",
        hf_repo="goodmai/basalt-ts-v3-solver",
        push_hf=False,
        best_hf_root_floor=-1.0,
        reexport_all_milestones=False,
        p1_total=0,
        p2_total=0,
        boost_corpus=False,
        boost_chess_total=0,
        boost_rubik_total=0,
        corpus_v5="",
        corpus_v6=str(corrupted_path),
        corpus_profile="smoke",
        use_gumbel_muzero=True,
        use_pgx_selfplay=False,
        gumbel_sims=4,
        pgx_batch_size=4,
        full_reductions=0,
        eval_per_bucket=1,
        dev_per_bucket=1,
        warm_steps=0,
        max_steps=2,
        min_steps_before_early_stop=10,
        eval_interval=2,
        batch_size=4,
        latent_dim=384,
        lr=1.2e-4,
        lr_schedule="",
        polyak_start=100,
        polyak_decay=0.995,
        eval_rubik_nodes=8,
        stress_rubik_nodes=8,
        eval_board_sims=4,
        seed=42,
    )
    with pytest.raises(RuntimeError, match="alt_probs"):
        train_v3(bad_args)


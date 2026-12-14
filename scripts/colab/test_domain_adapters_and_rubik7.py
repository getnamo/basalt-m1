from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import pytest
import torch

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from corpus_v3 import EXTENDED_BUCKETS, build_rubik_6x6_7x7_eval_suite
from corpus_v8 import resolve_stockfish_path
from domain_adapters import (
    BUCKET_TO_ADAPTER,
    DEFAULT_V9_TO_V10_WARM_START_MAP,
    DOMAIN_ADAPTER_NAMES,
    FINE_BUCKET_TO_ADAPTER,
    FINE_DOMAIN_ADAPTER_NAMES,
    DomainAdaptedSolverModel,
    route_domain_adapter_ids,
    route_domain_adapter_name,
)
from envs_unified import (
    ChessEnv,
    ENV_CHESS,
    ENV_DRAUGHTS100,
    ENV_RUBIK,
    GOAL_LENGTH,
    OBS_LENGTH,
    RUBIK_SIZE_TO_VAR,
    RubikEnv,
    VAR_CHESS_960,
    VAR_CHESS_STD,
    VAR_DRAUGHTS100,
    VAR_RUBIK_2,
    VAR_RUBIK_3,
    VAR_RUBIK_4,
    VAR_RUBIK_5,
    VAR_RUBIK_6,
    VAR_RUBIK_7,
    decode_rubik_packed_stickers,
    encode_rubik_packed_stickers,
    rubik_inverse_action,
)
from eval_metrics_10 import (
    _search_board_puct_gpu,
    _solve_rubik_weighted_astar_gpu,
    evaluate_arbitrary_scramble_benchmark,
)
from rubik_complete_solver import _normalize_unified_moves, commuting_first_moves
from solver_model import (
    DepthRegulatorModule,
    OnlineSphericalEMeansBank,
    SolverSystemTwoModel,
    UnifiedSolverConfig,
    rms_norm0,
    save_checkpoint,
)
import train_domain_adapters
from train_domain_adapters import (
    DEFAULT_V11_GENTLE_LRS,
    _align_rubik_value_targets,
    _build_rubik67_dataset,
    _build_rubik_hard_tail_replay,
    _compute_rubik67_bellman_targets,
    _domain_adapter_step,
    _eval_domain_subset,
    _extract_domain_corpus_tensors,
    _generate_domain_online_batch,
    _parse_lr_overrides,
    _resolve_kl_anchor,
    _sample_domain_batch,
    run_domain_adapter_training,
    train_domain_adapter,
)


def _tiny_model_and_banks(seed: int = 17) -> tuple[SolverSystemTwoModel, OnlineSphericalEMeansBank, OnlineSphericalEMeansBank, DepthRegulatorModule]:
    torch.manual_seed(seed)
    cfg = UnifiedSolverConfig(latent_dimensions=64, operator_dimensions=32, attention_heads=4, cond_layers=2, goal_layers=1)
    model = SolverSystemTwoModel(cfg, seed=seed)
    bank_s = OnlineSphericalEMeansBank(clusters=cfg.ks_clusters, dimensions=cfg.latent_dimensions, seed=seed + 1)
    bank_o = OnlineSphericalEMeansBank(clusters=cfg.ko_clusters, dimensions=cfg.operator_dimensions, seed=seed + 2)
    depth_reg = DepthRegulatorModule()
    return model, bank_s, bank_o, depth_reg


def test_rubik_6x6_and_7x7_env_encoding_and_all_inverses() -> None:
    expected = [
        (6, VAR_RUBIK_6, 216, 54, 108),
        (7, VAR_RUBIK_7, 294, 63, 147),
    ]
    for size, var_tok, n_stk, n_actions, n_pairs in expected:
        env = RubikEnv(size=size)
        assert RUBIK_SIZE_TO_VAR[env.size] == var_tok
        assert len(env.stickers) == n_stk
        valid = list(env.valid_actions)
        assert len(valid) == n_actions
        if size == 6:
            assert valid == list(range(54))

        obs = env.encode_obs()
        goal = env.encode_goal(solver_to_move=True)
        assert len(obs) == OBS_LENGTH
        assert len(goal) == GOAL_LENGTH
        assert obs[0] == ENV_RUBIK and obs[1] == var_tok
        assert goal[0] == ENV_RUBIK and goal[1] == var_tok
        assert all(0 <= t < 128 for t in obs)
        assert all(0 <= t < 128 for t in goal)
        assert decode_rubik_packed_stickers(obs[2 : 2 + n_pairs], size) == env.stickers
        assert encode_rubik_packed_stickers(env.stickers) == obs[2 : 2 + n_pairs]

        for act in valid:
            chk = env.clone()
            chk.step(act)
            assert not chk.is_solved
            chk.step(rubik_inverse_action(act))
            assert chk.is_solved, f"size={size} act={act} did not invert cleanly"

        rng = random.Random(100 + size)
        scr, inv_sol = RubikEnv.scramble(size=size, depth=7, rng=rng)
        norm_sol = _normalize_unified_moves(inv_sol, size)
        assert norm_sol
        comm = commuting_first_moves(norm_sol, size=size)
        assert comm
        replay = scr.clone()
        for a in norm_sol:
            replay.step(a)
        assert replay.is_solved

        comm_replay = scr.clone()
        comm_replay.step(comm[0])
        assert any(comm_replay.stickers[k] != scr.stickers[k] for k in range(n_stk))


def test_rubik_2x2_to_5x5_encoding_unchanged() -> None:
    for size, expected_var in ((2, VAR_RUBIK_2), (3, VAR_RUBIK_3), (4, VAR_RUBIK_4), (5, VAR_RUBIK_5)):
        env = RubikEnv(size=size)
        obs = env.encode_obs()
        assert obs[0] == ENV_RUBIK and obs[1] == expected_var
        n_stk = 6 * size * size
        assert all(1 <= t <= 6 for t in obs[2 : 2 + n_stk])
        for act in env.valid_actions:
            chk = env.clone()
            chk.step(act)
            chk.step(rubik_inverse_action(act))
            assert chk.is_solved


def test_build_rubik_6x6_7x7_eval_suite_balanced_and_unique() -> None:
    suite = build_rubik_6x6_7x7_eval_suite(episodes_per_bucket=8, seed=77)
    assert len(suite) == 16
    b6 = [ep for ep in suite if ep.bucket == "rubik_6x6"]
    b7 = [ep for ep in suite if ep.bucket == "rubik_7x7"]
    assert len(b6) == 8 and len(b7) == 8
    assert all(1.0 <= ep.oracle_distance <= 8.0 for ep in b6 + b7)
    assert len({ep.oracle_distance for ep in b6}) >= 6
    assert len({ep.oracle_distance for ep in b7}) >= 6
    assert len({tuple(ep.env.stickers) for ep in b6}) == 8
    assert len({tuple(ep.env.stickers) for ep in b7}) == 8


def test_domain_routing_and_step0_exact_parity() -> None:
    assert route_domain_adapter_name(ENV_RUBIK, VAR_RUBIK_2) == "rubik_2x2"
    assert route_domain_adapter_name(ENV_RUBIK, VAR_RUBIK_3) == "rubik_3x3_5x5"
    assert route_domain_adapter_name(ENV_RUBIK, VAR_RUBIK_4) == "rubik_3x3_5x5"
    assert route_domain_adapter_name(ENV_RUBIK, VAR_RUBIK_5) == "rubik_3x3_5x5"
    assert route_domain_adapter_name(ENV_RUBIK, VAR_RUBIK_6) == "rubik_6x6_7x7"
    assert route_domain_adapter_name(ENV_RUBIK, VAR_RUBIK_7) == "rubik_6x6_7x7"
    assert route_domain_adapter_name(ENV_DRAUGHTS100, VAR_DRAUGHTS100) == "draughts100"
    assert route_domain_adapter_name(ENV_CHESS, VAR_CHESS_STD) == "chess_and_960"
    assert len(BUCKET_TO_ADAPTER) == len(EXTENDED_BUCKETS)

    obs_rows = torch.tensor(
        [
            [ENV_RUBIK, VAR_RUBIK_2] + [0] * (OBS_LENGTH - 2),
            [ENV_RUBIK, VAR_RUBIK_5] + [0] * (OBS_LENGTH - 2),
            [ENV_RUBIK, VAR_RUBIK_7] + [0] * (OBS_LENGTH - 2),
            [ENV_DRAUGHTS100, VAR_DRAUGHTS100] + [0] * (OBS_LENGTH - 2),
            [ENV_CHESS, VAR_CHESS_STD] + [0] * (OBS_LENGTH - 2),
        ],
        dtype=torch.long,
    )
    ids = route_domain_adapter_ids(obs_rows)
    assert ids.tolist() == [0, 1, 2, 3, 4]

    ref_model, bank_s, bank_o, _ = _tiny_model_and_banks(seed=19)
    adapted_base, _, _, _ = _tiny_model_and_banks(seed=19)
    ref_model.eval()
    adapted = DomainAdaptedSolverModel(adapted_base, rank=8, alpha=8.0, use_dora=True)
    adapted.eval()

    obs = torch.tensor([RubikEnv(6).encode_obs(), RubikEnv(3).encode_obs()], dtype=torch.long)
    goal = torch.tensor([RubikEnv(6).encode_goal(), RubikEnv(3).encode_goal()], dtype=torch.long)
    legal_mask = torch.ones((2, adapted.config.action_count), dtype=torch.bool)
    mot = torch.tensor([[0.6, 0.2, 0.0], [0.6, 0.2, 0.0]], dtype=torch.float32)

    with torch.no_grad():
        rz_c = ref_model.phase1.cond_encoder(obs)
        rz_g = rms_norm0(ref_model.phase1.goal_encoder.encode_goal_tokens(goal).mean(dim=1))
        rout = ref_model.forward_step(rz_c, ref_model.project_goal_to_condition_space(rz_g), rz_g, mot, bank_s, bank_o, True)
        rlog, _ = ref_model.decode_policy(rout["operator_vector"], legal_mask)

        for d in (None, *DOMAIN_ADAPTER_NAMES):
            with adapted.active_domain(d):
                z_c = adapted.phase1.cond_encoder(obs)
                z_g = rms_norm0(adapted.phase1.goal_encoder.encode_goal_tokens(goal).mean(dim=1))
                out = adapted.forward_step(z_c, adapted.project_goal_to_condition_space(z_g), z_g, mot, bank_s, bank_o, True)
                log, _ = adapted.decode_policy(out["operator_vector"], legal_mask)
                assert torch.max(torch.abs(log - rlog)).item() < 1e-5
                assert torch.max(torch.abs(out["value"] - rout["value"])).item() < 1e-5


def test_zero_cross_domain_interference_ema_and_save_load(tmp_path: Path) -> None:
    base, bank_s, bank_o, _ = _tiny_model_and_banks(seed=23)
    model = DomainAdaptedSolverModel(base, rank=8, alpha=8.0, use_dora=True)
    obs = torch.tensor([RubikEnv(6).encode_obs(), RubikEnv(3).encode_obs()], dtype=torch.long)
    goal = torch.tensor([RubikEnv(6).encode_goal(), RubikEnv(3).encode_goal()], dtype=torch.long)
    legal_mask = torch.ones((2, model.config.action_count), dtype=torch.bool)
    mot = torch.tensor([[0.6, 0.2, 0.0], [0.6, 0.2, 0.0]], dtype=torch.float32)

    def _run_domain(dom: str | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        model.eval()
        with torch.no_grad(), model.active_domain(dom):
            z_c = model.phase1.cond_encoder(obs)
            ema_c = model.phase1.ema_cond_encoder(obs)
            z_g = rms_norm0(model.phase1.goal_encoder.encode_goal_tokens(goal).mean(dim=1))
            out = model.forward_step(z_c, model.project_goal_to_condition_space(z_g), z_g, mot, bank_s, bank_o, True)
            log, _ = model.decode_policy(out["operator_vector"], legal_mask)
            return log.clone(), out["value"].clone(), ema_c.clone()

    untouched_domains = (None, "rubik_2x2", "rubik_3x3_5x5", "draughts100")
    before = {d: _run_domain(d) for d in untouched_domains}
    before_67 = _run_domain("rubik_6x6_7x7")

    for target_dom in ("rubik_6x6_7x7", "chess_and_960"):
        model.train()
        params = model.configure_trainable_domain(target_dom)
        opt = torch.optim.SGD(params, lr=0.05)
        with model.active_domain(target_dom):
            for _ in range(3):
                opt.zero_grad()
                z_c = model.phase1.cond_encoder(obs)
                z_g = rms_norm0(model.phase1.goal_encoder.encode_goal_tokens(goal).mean(dim=1))
                out = model.forward_step(z_c, model.project_goal_to_condition_space(z_g), z_g, mot, bank_s, bank_o, True)
                log, _ = model.decode_policy(out["operator_vector"], legal_mask)
                loss = (out["value"] ** 2).mean() + 0.05 * (log[:, :8] ** 2).mean()
                loss.backward()
                opt.step()
            model.update_ema_adapter(target_dom, decay=0.5)

    for d in untouched_domains:
        after_d = _run_domain(d)
        assert torch.max(torch.abs(after_d[0] - before[d][0])).item() == 0.0
        assert torch.max(torch.abs(after_d[1] - before[d][1])).item() == 0.0
        assert torch.max(torch.abs(after_d[2] - before[d][2])).item() == 0.0

    after_67 = _run_domain("rubik_6x6_7x7")
    assert torch.max(torch.abs(after_67[0] - before_67[0])).item() > 1e-4
    assert torch.max(torch.abs(after_67[2] - before_67[2])).item() > 1e-4

    save_dir = tmp_path / "adapters"
    model.save_domain_adapters(save_dir)
    base2, _, _, _ = _tiny_model_and_banks(seed=23)
    model2 = DomainAdaptedSolverModel(base2, rank=8, alpha=8.0, use_dora=True)
    loaded = model2.load_domain_adapters(save_dir)
    assert loaded > 0
    model2.eval()
    with torch.no_grad(), model2.active_domain("rubik_6x6_7x7"):
        z_c2 = model2.phase1.cond_encoder(obs)
        z_g2 = rms_norm0(model2.phase1.goal_encoder.encode_goal_tokens(goal).mean(dim=1))
        out2 = model2.forward_step(z_c2, model2.project_goal_to_condition_space(z_g2), z_g2, mot, bank_s, bank_o, True)
        log2, _ = model2.decode_policy(out2["operator_vector"], legal_mask)
        assert torch.max(torch.abs(log2 - after_67[0])).item() < 1e-5
        assert torch.max(torch.abs(out2["value"] - after_67[1])).item() < 1e-5


def test_rubik67_dataset_and_bellman_targets() -> None:
    base, bank_s, bank_o, _ = _tiny_model_and_banks(seed=31)
    model = DomainAdaptedSolverModel(base, rank=8, alpha=8.0, use_dora=True)
    data = _build_rubik67_dataset(n_samples=16, forbidden_hashes=set(), seed=99, max_depth=6)
    assert data["obs"].shape == (16, OBS_LENGTH)
    assert set(data["dom"].tolist()) == {7, 8}
    with model.active_domain("rubik_6x6_7x7"):
        eff, count = _compute_rubik67_bellman_targets(
            model=model,
            bank_s=bank_s,
            bank_o=bank_o,
            obs_t=data["obs"],
            goal_t=data["goal"],
            dom_ids=data["dom"],
            t_dwin=data["dist"],
            use_amp=False,
            amp_dtype=torch.float32,
            chunk_size=128,
        )
    assert count == 16
    assert eff.shape == (16,)
    assert torch.isfinite(eff).all()
    assert float(eff.min().item()) >= 1.0
    assert float(eff.max().item()) <= 32.0


def test_mixed_online_padding_and_baseline_isolation() -> None:
    import numpy as np

    ref_base, bank_s, bank_o, depth_reg = _tiny_model_and_banks(seed=53)
    base, _, _, _ = _tiny_model_and_banks(seed=53)
    model = DomainAdaptedSolverModel(base, rank=4, alpha=4.0, use_dora=True)

    n = 16
    c_obs = torch.zeros((n, OBS_LENGTH), dtype=torch.long)
    c_obs[:, 0] = ENV_DRAUGHTS100
    c_obs[:, 1] = VAR_DRAUGHTS100
    c_legal = torch.full((n, 128), -1, dtype=torch.long)
    c_legal[:, 0] = 0
    c_legal[:, 1] = 1
    c_alts = torch.full((n, 8), -1, dtype=torch.long)
    c_alts[:, 0] = 0
    c_alt_p = torch.zeros((n, 8), dtype=torch.float32)
    c_alt_p[:, 0] = 1.0

    data = {
        "obs": c_obs,
        "hs": c_obs.clone(),
        "goal": c_obs[:, :GOAL_LENGTH].clone(),
        "legal": c_legal,
        "alts": c_alts,
        "alt_p": c_alt_p,
        "val": torch.zeros((n,), dtype=torch.float32),
        "dist": torch.full((n,), 6.0, dtype=torch.float32),
        "is_2p": torch.ones((n,), dtype=torch.float32),
        "is_tac": torch.ones((n,), dtype=torch.float32),
        "has_hs": torch.ones((n,), dtype=torch.bool),
        "has_dist": torch.ones((n,), dtype=torch.float32),
        "dom": torch.full((n,), 6, dtype=torch.long),
        "cp_eval": torch.zeros((n,), dtype=torch.float32),
        "wdl_z": torch.full((n,), 0.8, dtype=torch.float32),
        "is_quiet": torch.ones((n,), dtype=torch.bool),
        "is_endgame_mlh": torch.ones((n,), dtype=torch.bool),
        "is_opponent_child": torch.zeros((n,), dtype=torch.bool),
    }
    online_batch = {k: v[:10].clone() for k, v in data.items() if k not in ("cp_eval", "wdl_z", "is_quiet", "is_endgame_mlh", "is_opponent_child")}

    batch = _sample_domain_batch(data, batch_size=16, rng_np=np.random.default_rng(7), online_batch=online_batch, online_frac=0.25)
    for k, ten in batch.items():
        assert ten.shape[0] == 16, f"Batch mismatch for key {k}: {ten.shape[0]}"
    assert torch.allclose(batch["wdl_z"][-4:], torch.full((4,), 0.5))
    assert batch["is_quiet"][-4:].sum().item() == 0

    params = model.configure_trainable_domain("rubik_6x6_7x7")
    opt = torch.optim.SGD(params, lr=0.2)
    r_data = _build_rubik67_dataset(16, set(), seed=11, max_depth=4)
    _domain_adapter_step(
        model=model,
        domain_name="rubik_6x6_7x7",
        optimizer=opt,
        scaler=None,
        amp_dtype=torch.float32,
        use_amp=False,
        bank_s=bank_s,
        bank_o=bank_o,
        batch=r_data,
        kl_anchor=0.0,
        bellman_now=True,
    )

    eps = build_rubik_6x6_7x7_eval_suite(episodes_per_bucket=1, seed=13)[:1]
    base_res = _eval_domain_subset(model, bank_s, bank_o, depth_reg, eps, "rubik_6x6_7x7", None, "base-d", 0, 8, 2)
    ref_res = _eval_domain_subset(DomainAdaptedSolverModel(ref_base, rank=4, alpha=4.0, use_dora=True), bank_s, bank_o, depth_reg, eps, "rubik_6x6_7x7", None, "ref-d", 0, 8, 2)
    assert base_res["overall"]["solve_rate"] == ref_res["overall"]["solve_rate"]
    assert abs(base_res["overall"]["verifier_distance_mae"] - ref_res["overall"]["verifier_distance_mae"]) < 1e-6


def test_generate_domain_online_batch_all_domains(tmp_path: Path) -> None:
    rng = random.Random(123)
    dev = torch.device("cpu")
    cached = Path("/content/ts17_cache")
    cache_dir = cached if (cached / "rubik2x2_bfs_dist.npy").is_file() else tmp_path
    for dom in ("rubik_2x2", "rubik_3x3_5x5", "draughts100"):
        out = _generate_domain_online_batch(
            domain_name=dom,
            count=4,
            rng=rng,
            cache_dir=cache_dir,
            forbidden_hashes=set(),
            max_alts=8,
            device=dev,
        )
        assert out is not None, f"Online batch returned None for {dom}"
        assert out["obs"].shape == (4, OBS_LENGTH)
        assert out["hs"].shape == (4, OBS_LENGTH)
        assert out["goal"].shape == (4, GOAL_LENGTH)
        assert torch.isfinite(out["val"]).all()
        assert torch.all((out["val"] >= -1.0) & (out["val"] <= 1.0))
        assert torch.all(out["dist"] >= 0.0)
        p_sums = out["alt_p"].sum(dim=-1)
        assert torch.allclose(p_sums, torch.ones_like(p_sums), atol=1e-4)
        assert torch.all((out["alts"] >= 0).any(dim=-1))


def test_run_domain_adapter_training_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base, bank_s, bank_o, depth_reg = _tiny_model_and_banks(seed=41)
    ckpt_dir = tmp_path / "root_ckpt"
    save_checkpoint(ckpt_dir, base, bank_s, bank_o, depth_reg)

    n_rows = 12
    c_obs = torch.zeros((n_rows, OBS_LENGTH), dtype=torch.long)
    c_obs[:, 0] = ENV_CHESS
    c_obs[:, 1] = VAR_CHESS_STD
    c_goal = c_obs[:, :GOAL_LENGTH].clone()
    c_legal = torch.full((n_rows, 128), -1, dtype=torch.long)
    c_legal[:, 0] = 0
    c_legal[:, 1] = 1
    c_alts = torch.full((n_rows, 8), -1, dtype=torch.long)
    c_alts[:, 0] = 0
    c_alt_p = torch.zeros((n_rows, 8), dtype=torch.float32)
    c_alt_p[:, 0] = 1.0
    fake_corpus = {
        "p2_obs": c_obs,
        "p2_hs": c_obs.clone(),
        "p2_goal": c_goal,
        "p2_legal": c_legal,
        "p2_alts": c_alts,
        "p2_alt_p": c_alt_p,
        "p2_val": torch.zeros((n_rows,), dtype=torch.float32),
        "p2_dist": torch.full((n_rows,), 4.0, dtype=torch.float32),
        "p2_2p": torch.ones((n_rows,), dtype=torch.float32),
        "p2_tac": torch.ones((n_rows,), dtype=torch.float32),
        "p2_has_hs": torch.ones((n_rows,), dtype=torch.bool),
        "p2_has_dist": torch.ones((n_rows,), dtype=torch.float32),
        "p2_dom": torch.full((n_rows,), 4, dtype=torch.long),
        "p2_cp_eval": torch.zeros((n_rows,), dtype=torch.float32),
        "p2_wdl_z": torch.full((n_rows,), 0.5, dtype=torch.float32),
        "p2_is_quiet": torch.zeros((n_rows,), dtype=torch.bool),
        "p2_is_endgame_mlh": torch.zeros((n_rows,), dtype=torch.bool),
        "p2_is_opponent_child": torch.zeros((n_rows,), dtype=torch.bool),
    }
    monkeypatch.setattr(train_domain_adapters, "load_corpus_v8_for_trainer", lambda path: fake_corpus)

    fake_v8 = tmp_path / "corpus_v8_smoke.pt"
    fake_v8.write_bytes(b"ok")

    out_dir = tmp_path / "out_dora"
    args = argparse.Namespace(
        resume_from=str(ckpt_dir),
        corpus_v8=str(fake_v8),
        cache_dir=str(tmp_path / "cache"),
        output_dir=str(out_dir),
        domains="rubik_6x6_7x7,chess_and_960",
        rank=4,
        alpha=4.0,
        use_dora=True,
        lora_plus_ratio=4.0,
        steps_per_domain=2,
        batch_size=4,
        eval_interval=2,
        eval_per_bucket=1,
        eval_rubik_nodes=8,
        eval_board_sims=2,
        kl_anchor=0.10,
        lr_map="",
        rubik67_samples=16,
        rubik67_max_depth=4,
        load_existing_adapters="",
        skip_final_9bucket_eval=False,
        push_hf=False,
        hf_repo="goodmai/basalt-ts-v3-solver",
        hf_prefix="runs/test",
        seed=123,
    )
    summary = run_domain_adapter_training(args)
    assert len(summary["reports"]) == 2
    assert (out_dir / "adapter_rubik_6x6_7x7.safetensors").is_file()
    assert (out_dir / "adapter_chess_and_960.safetensors").is_file()
    assert (out_dir / "domain_adapters.safetensors").is_file()
    metrics_p = out_dir / "eval_metrics_9bucket.json"
    assert metrics_p.is_file()
    parsed = json.loads(metrics_p.read_text(encoding="utf-8"))
    assert "old_7b" in parsed and "new_7b" in parsed and "old_9b" in parsed and "new_9b" in parsed
    assert len(parsed["old_9b"]["by_bucket"]) == len(EXTENDED_BUCKETS)


def test_fine_layout_routing_zero_interference_and_identity_bypass(tmp_path: Path) -> None:
    assert len(FINE_DOMAIN_ADAPTER_NAMES) == 9
    assert set(FINE_BUCKET_TO_ADAPTER.keys()) == set(EXTENDED_BUCKETS)
    assert route_domain_adapter_name(ENV_RUBIK, VAR_RUBIK_2, layout="fine") == "rubik_2x2"
    assert route_domain_adapter_name(ENV_RUBIK, VAR_RUBIK_3, layout="fine") == "rubik_3x3"
    assert route_domain_adapter_name(ENV_RUBIK, VAR_RUBIK_4, layout="fine") == "rubik_4x4"
    assert route_domain_adapter_name(ENV_RUBIK, VAR_RUBIK_5, layout="fine") == "rubik_5x5"
    assert route_domain_adapter_name(ENV_RUBIK, VAR_RUBIK_6, layout="fine") == "rubik_6x6"
    assert route_domain_adapter_name(ENV_RUBIK, VAR_RUBIK_7, layout="fine") == "rubik_7x7"
    assert route_domain_adapter_name(ENV_DRAUGHTS100, VAR_DRAUGHTS100, layout="fine") == "draughts100"
    assert route_domain_adapter_name(ENV_CHESS, VAR_CHESS_STD, layout="fine") == "chess"
    assert route_domain_adapter_name(ENV_CHESS, VAR_CHESS_960, layout="fine") == "chess960"

    obs_rows = torch.tensor(
        [
            [ENV_RUBIK, VAR_RUBIK_2] + [0] * (OBS_LENGTH - 2),
            [ENV_RUBIK, VAR_RUBIK_3] + [0] * (OBS_LENGTH - 2),
            [ENV_RUBIK, VAR_RUBIK_4] + [0] * (OBS_LENGTH - 2),
            [ENV_RUBIK, VAR_RUBIK_5] + [0] * (OBS_LENGTH - 2),
            [ENV_RUBIK, VAR_RUBIK_6] + [0] * (OBS_LENGTH - 2),
            [ENV_RUBIK, VAR_RUBIK_7] + [0] * (OBS_LENGTH - 2),
            [ENV_DRAUGHTS100, VAR_DRAUGHTS100] + [0] * (OBS_LENGTH - 2),
            [ENV_CHESS, VAR_CHESS_STD] + [0] * (OBS_LENGTH - 2),
            [ENV_CHESS, VAR_CHESS_960] + [0] * (OBS_LENGTH - 2),
        ],
        dtype=torch.long,
    )
    assert route_domain_adapter_ids(obs_rows, layout="fine").tolist() == list(range(9))

    ref_base, bank_s, bank_o, _ = _tiny_model_and_banks(seed=61)
    fine_base, _, _, _ = _tiny_model_and_banks(seed=61)
    ref_base.eval()
    fine_model = DomainAdaptedSolverModel(fine_base, layout="fine", rank=4, alpha=4.0, use_dora=True)
    assert fine_model.embedding_adapters == ("rubik_6x6", "rubik_7x7")

    obs = torch.tensor([RubikEnv(6).encode_obs(), RubikEnv(7).encode_obs()], dtype=torch.long)
    goal = torch.tensor([RubikEnv(6).encode_goal(), RubikEnv(7).encode_goal()], dtype=torch.long)
    legal_mask = torch.ones((2, fine_model.config.action_count), dtype=torch.bool)
    mot = torch.tensor([[0.6, 0.2, 0.0], [0.6, 0.2, 0.0]], dtype=torch.float32)

    fine_model.train()
    params_6 = fine_model.configure_trainable_domain("rubik_6x6")
    opt_6 = torch.optim.SGD(params_6, lr=0.2)
    with fine_model.active_domain("rubik_6x6"):
        for _ in range(3):
            opt_6.zero_grad()
            zc = fine_model.phase1.cond_encoder(obs)
            zg = rms_norm0(fine_model.phase1.goal_encoder.encode_goal_tokens(goal).mean(dim=1))
            out = fine_model.forward_step(zc, fine_model.project_goal_to_condition_space(zg), zg, mot, bank_s, bank_o, True)
            lg, _ = fine_model.decode_policy(out["operator_vector"], legal_mask)
            loss = (out["value"] ** 2).mean() + 0.1 * (lg[:, :8] ** 2).mean()
            loss.backward()
            opt_6.step()
    assert fine_model.has_non_identity_adapter("rubik_6x6")
    assert not fine_model.has_non_identity_adapter("rubik_7x7")

    fine_model.eval()
    fine_model.set_identity_bypass("chess", True)
    fine_model.set_identity_bypass("rubik_6x6", True)
    with torch.no_grad():
        rzc = ref_base.phase1.cond_encoder(obs)
        rzg = rms_norm0(ref_base.phase1.goal_encoder.encode_goal_tokens(goal).mean(dim=1))
        rout = ref_base.forward_step(rzc, ref_base.project_goal_to_condition_space(rzg), rzg, mot, bank_s, bank_o, True)
        rlog, _ = ref_base.decode_policy(rout["operator_vector"], legal_mask)

        for bname in ("chess", "rubik_6x6"):
            fine_model.set_active_domain_for_bucket(bname)
            zc = fine_model.phase1.cond_encoder(obs)
            zg = rms_norm0(fine_model.phase1.goal_encoder.encode_goal_tokens(goal).mean(dim=1))
            out = fine_model.forward_step(zc, fine_model.project_goal_to_condition_space(zg), zg, mot, bank_s, bank_o, True)
            lg, _ = fine_model.decode_policy(out["operator_vector"], legal_mask)
            assert torch.equal(lg, rlog)
            assert torch.equal(out["value"], rout["value"])

    fine_model.save_domain_adapters(tmp_path / "bypass_bundle")
    fine_model.save_domain_adapters(tmp_path / "bypass_bundle", names=["chess"], filename="adapter_chess.safetensors")
    fine_model.save_domain_adapters(tmp_path / "bypass_bundle", names=["rubik_7x7"], filename="adapter_rubik_7x7.safetensors")

    fine_base2, _, _, _ = _tiny_model_and_banks(seed=61)
    fine_model2 = DomainAdaptedSolverModel(fine_base2, layout="fine", rank=4, alpha=4.0, use_dora=True)
    fine_model2.load_domain_adapters(tmp_path / "bypass_bundle" / "adapter_chess.safetensors", respect_bypass=True)
    fine_model2.load_domain_adapters(tmp_path / "bypass_bundle" / "adapter_rubik_7x7.safetensors", respect_bypass=True)
    assert "chess" in fine_model2.identity_bypass_adapters
    assert "rubik_7x7" not in fine_model2.identity_bypass_adapters


def test_v9_to_v10_warm_start_remapping_and_monotonic_reset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base_v9, bank_s, bank_o, _ = _tiny_model_and_banks(seed=71)
    m_v9 = DomainAdaptedSolverModel(base_v9, layout="coarse", rank=4, alpha=4.0, use_dora=True)
    obs = torch.tensor([RubikEnv(4).encode_obs(), RubikEnv(6).encode_obs()], dtype=torch.long)
    goal = torch.tensor([RubikEnv(4).encode_goal(), RubikEnv(6).encode_goal()], dtype=torch.long)
    legal_mask = torch.ones((2, m_v9.config.action_count), dtype=torch.bool)
    mot = torch.tensor([[0.6, 0.2, 0.0], [0.6, 0.2, 0.0]], dtype=torch.float32)

    for target in ("rubik_3x3_5x5", "rubik_6x6_7x7"):
        m_v9.train()
        params = m_v9.configure_trainable_domain(target)
        opt = torch.optim.SGD(params, lr=0.2)
        with m_v9.active_domain(target):
            for _ in range(3):
                opt.zero_grad()
                zc = m_v9.phase1.cond_encoder(obs)
                zg = rms_norm0(m_v9.phase1.goal_encoder.encode_goal_tokens(goal).mean(dim=1))
                out = m_v9.forward_step(zc, m_v9.project_goal_to_condition_space(zg), zg, mot, bank_s, bank_o, True)
                lg, _ = m_v9.decode_policy(out["operator_vector"], legal_mask)
                loss = (out["value"] ** 2).mean() + 0.1 * (lg[:, :8] ** 2).mean()
                loss.backward()
                opt.step()
        m_v9.save_domain_adapters(tmp_path / "v9_dir", names=[target], filename=f"adapter_{target}.safetensors")

    m_v9.eval()
    base_v10, _, _, depth_reg = _tiny_model_and_banks(seed=71)
    m_v10 = DomainAdaptedSolverModel(base_v10, layout="fine", rank=4, alpha=4.0, use_dora=True)
    loaded = m_v10.load_domain_adapters(
        tmp_path / "v9_dir",
        warm_start_map=DEFAULT_V9_TO_V10_WARM_START_MAP,
        respect_bypass=False,
    )
    assert loaded > 0
    m_v10.eval()
    with torch.no_grad():
        for src_v9, dst_v10 in (("rubik_3x3_5x5", "rubik_4x4"), ("rubik_6x6_7x7", "rubik_6x6"), ("rubik_6x6_7x7", "rubik_7x7")):
            with m_v9.active_domain(src_v9):
                o9 = m_v9.forward_step(
                    m_v9.phase1.cond_encoder(obs),
                    m_v9.project_goal_to_condition_space(rms_norm0(m_v9.phase1.goal_encoder.encode_goal_tokens(goal).mean(dim=1))),
                    rms_norm0(m_v9.phase1.goal_encoder.encode_goal_tokens(goal).mean(dim=1)),
                    mot,
                    bank_s,
                    bank_o,
                    True,
                )
            with m_v10.active_domain(dst_v10):
                o10 = m_v10.forward_step(
                    m_v10.phase1.cond_encoder(obs),
                    m_v10.project_goal_to_condition_space(rms_norm0(m_v10.phase1.goal_encoder.encode_goal_tokens(goal).mean(dim=1))),
                    rms_norm0(m_v10.phase1.goal_encoder.encode_goal_tokens(goal).mean(dim=1)),
                    mot,
                    bank_s,
                    bank_o,
                    True,
                )
            assert torch.max(torch.abs(o9["value"] - o10["value"])).item() < 1e-5
            assert torch.max(torch.abs(o9["operator_vector"] - o10["operator_vector"])).item() < 1e-5

    def _fake_eval(model, bank_s, bank_o, depth_reg, subset_eps, domain_name, active_name, *args, **kwargs):
        score = 0.725 if active_name is None else 0.700
        return {
            "overall": {"solve_rate": score, "verifier_distance_mae": 1.0},
            "by_bucket": {"rubik_3x3": {"solve_rate": score}},
            "shadow_metrics": {},
        }

    monkeypatch.setattr(train_domain_adapters, "_eval_domain_subset", _fake_eval)
    args = argparse.Namespace(
        seed=99,
        eval_rubik_nodes=8,
        eval_board_sims=2,
        steps_per_domain=0,
        anchor_to_warm_start=True,
    )
    rep = train_domain_adapter(
        model=m_v10,
        bank_s=bank_s,
        bank_o=bank_o,
        depth_reg=depth_reg,
        corpus=None,
        domain_name="rubik_3x3",
        domain_eps=[],
        cache_dir=tmp_path,
        out_dir=tmp_path / "reset_out",
        forbidden67_hashes=set(),
        args=args,
        lr=1e-4,
        use_amp=False,
        amp_dtype=torch.float32,
        scaler=None,
        device=torch.device("cpu"),
    )
    assert rep["promoted"] is False
    assert rep["identity_bypass"] is True
    assert not m_v10.has_non_identity_adapter("rubik_3x3")
    assert "rubik_3x3" in m_v10.identity_bypass_adapters


def test_fine_online_batch_generators_and_stockfish(tmp_path: Path) -> None:
    sf = resolve_stockfish_path(explicit_path=None, auto_install=False)
    if Path("/usr/games/stockfish").is_file():
        assert sf is not None
    rng = random.Random(321)
    dev = torch.device("cpu")
    cached = Path("/content/ts17_cache")
    cache_dir = cached if (cached / "rubik2x2_bfs_dist.npy").is_file() else tmp_path
    expected_dom = {
        "rubik_2x2": {0},
        "rubik_3x3": {1},
        "rubik_4x4": {2},
        "rubik_5x5": {3},
        "chess": {4},
        "chess960": {5},
        "draughts100": {6},
        "rubik_6x6": {7},
        "rubik_7x7": {8},
    }
    for dom, dom_ids in expected_dom.items():
        cnt = 16 if dom in ("rubik_6x6", "rubik_7x7") else (8 if dom in ("chess", "chess960") else 4)
        out = _generate_domain_online_batch(
            domain_name=dom,
            count=cnt,
            rng=rng,
            cache_dir=cache_dir,
            forbidden_hashes=set(),
            max_alts=8,
            device=dev,
            rubik67_max_depth=16 if dom in ("rubik_6x6", "rubik_7x7") else 6,
        )
        assert out is not None, f"Online batch returned None for {dom}"
        assert out["obs"].shape == (cnt, OBS_LENGTH)
        assert out["hs"].shape == (cnt, OBS_LENGTH)
        assert out["goal"].shape == (cnt, GOAL_LENGTH)
        assert set(out["dom"].tolist()).issubset(dom_ids)
        assert torch.isfinite(out["val"]).all()
        assert torch.all((out["val"] >= -1.0) & (out["val"] <= 1.0))
        assert torch.all(out["dist"] >= 0.0)
        p_sums = out["alt_p"].sum(dim=-1)
        assert torch.allclose(p_sums, torch.ones_like(p_sums), atol=1e-4)
        assert torch.all((out["alts"] >= 0).any(dim=-1))
        if dom in ("chess", "chess960"):
            assert torch.all(out["goal"][:, 2] == 76)
            assert bool(out["is_opponent_child"].any().item())

    base_c, b_s, b_o, _ = _tiny_model_and_banks(seed=83)
    m_c = DomainAdaptedSolverModel(base_c, layout="fine", rank=4, alpha=4.0, use_dora=True)
    chess_batch = _generate_domain_online_batch("chess", 4, rng, cache_dir, set(), 8, dev)
    assert chess_batch is not None
    anc_st = m_c.export_adapter_state("chess")
    opt_c = torch.optim.SGD(m_c.configure_trainable_domain("chess"), lr=0.05)
    rep_c = _domain_adapter_step(
        model=m_c,
        domain_name="chess",
        optimizer=opt_c,
        scaler=None,
        amp_dtype=torch.float32,
        use_amp=False,
        bank_s=b_s,
        bank_o=b_o,
        batch=chess_batch,
        kl_anchor=0.02,
        bellman_now=False,
        anchor_state=anc_st,
    )
    assert all(torch.isfinite(torch.tensor(v)) for v in rep_c.values())


def test_v11_corpus_v9_gentle_helpers_and_sharpen() -> None:
    batch_d = {"dist": torch.tensor([0.0, 10.5, 30.0], dtype=torch.float32)}
    _align_rubik_value_targets(batch_d, "rubik_4x4")
    assert torch.allclose(batch_d["val"], torch.tensor([1.0, 0.0, -0.88], dtype=torch.float32))
    assert torch.all((batch_d["nnue_win_prob"] >= 1e-4) & (batch_d["nnue_win_prob"] <= 1.0 - 1e-4))

    lr_v9 = _parse_lr_overrides("", -1.0, using_v9=True)
    for k, v in DEFAULT_V11_GENTLE_LRS.items():
        assert lr_v9[k] == pytest.approx(v)
    assert _resolve_kl_anchor("rubik_6x6", argparse.Namespace(kl_anchor=0.15, rubik_kl_anchor=-1.0, corpus_v9="/tmp/c9.pt")) == pytest.approx(1.5)
    assert _resolve_kl_anchor("rubik_6x6", argparse.Namespace(kl_anchor=0.15, rubik_kl_anchor=-1.0, corpus_v9="")) == pytest.approx(0.0)

    base_r, b_s, b_o, _ = _tiny_model_and_banks(seed=91)
    m_r = DomainAdaptedSolverModel(base_r, layout="fine", rank=4, alpha=4.0, use_dora=True)
    r4_batch = _build_rubik67_dataset(4, forbidden_hashes=set(), seed=91, max_depth=6, device=torch.device("cpu"), sizes=(4,), min_depth=2)
    r4_batch["dom"].fill_(2)
    opt_r = torch.optim.SGD(m_r.configure_trainable_domain("rubik_4x4"), lr=0.01)
    rep_r = _domain_adapter_step(
        model=m_r,
        domain_name="rubik_4x4",
        optimizer=opt_r,
        scaler=None,
        amp_dtype=torch.float32,
        use_amp=False,
        bank_s=b_s,
        bank_o=b_o,
        batch=r4_batch,
        kl_anchor=1.5,
        bellman_now=False,
        sharpen_rubik_pow=4.0,
    )
    assert all(torch.isfinite(torch.tensor(v)) for v in rep_r.values())


def test_v12_rank_expansion_parity_and_hard_tail_replay(tmp_path: Path) -> None:
    b_lo, bank_s, bank_o, depth_reg = _tiny_model_and_banks(seed=101)
    m_lo = DomainAdaptedSolverModel(b_lo, layout="fine", rank=4, alpha=4.0, use_dora=True)
    obs = torch.tensor([RubikEnv(4).encode_obs(), RubikEnv(6).encode_obs()], dtype=torch.long)
    goal = torch.tensor([RubikEnv(4).encode_goal(), RubikEnv(6).encode_goal()], dtype=torch.long)
    legal_mask = torch.ones((2, m_lo.config.action_count), dtype=torch.bool)
    mot = torch.tensor([[0.6, 0.2, 0.0], [0.6, 0.2, 0.0]], dtype=torch.float32)

    m_lo.train()
    opt_lo = torch.optim.SGD(m_lo.configure_trainable_domain("rubik_4x4"), lr=0.2)
    with m_lo.active_domain("rubik_4x4"):
        for _ in range(3):
            opt_lo.zero_grad()
            zc = m_lo.phase1.cond_encoder(obs)
            zg = rms_norm0(m_lo.phase1.goal_encoder.encode_goal_tokens(goal).mean(dim=1))
            out = m_lo.forward_step(zc, m_lo.project_goal_to_condition_space(zg), zg, mot, bank_s, bank_o, True)
            lg, _ = m_lo.decode_policy(out["operator_vector"], legal_mask)
            (out["value"].pow(2).mean() + 0.1 * lg[:, :8].pow(2).mean()).backward()
            opt_lo.step()
    save_dir = tmp_path / "r4_saved"
    m_lo.save_domain_adapters(save_dir, names=["rubik_4x4"], filename="adapter_rubik_4x4.safetensors")

    b_hi, _, _, _ = _tiny_model_and_banks(seed=101)
    m_hi = DomainAdaptedSolverModel(b_hi, layout="fine", rank=8, alpha=8.0, use_dora=True)
    loaded = m_hi.load_domain_adapters(save_dir / "adapter_rubik_4x4.safetensors", respect_bypass=True)
    assert loaded > 0
    m_lo.eval()
    m_hi.eval()
    with torch.no_grad():
        with m_lo.active_domain("rubik_4x4"):
            zg_lo = rms_norm0(m_lo.phase1.goal_encoder.encode_goal_tokens(goal).mean(dim=1))
            o_lo = m_lo.forward_step(m_lo.phase1.cond_encoder(obs), m_lo.project_goal_to_condition_space(zg_lo), zg_lo, mot, bank_s, bank_o, True)
            l_lo, _ = m_lo.decode_policy(o_lo["operator_vector"], legal_mask)
        with m_hi.active_domain("rubik_4x4"):
            zg_hi = rms_norm0(m_hi.phase1.goal_encoder.encode_goal_tokens(goal).mean(dim=1))
            o_hi = m_hi.forward_step(m_hi.phase1.cond_encoder(obs), m_hi.project_goal_to_condition_space(zg_hi), zg_hi, mot, bank_s, bank_o, True)
            l_hi, _ = m_hi.decode_policy(o_hi["operator_vector"], legal_mask)
        assert torch.max(torch.abs(o_lo["value"] - o_hi["value"])).item() < 1e-5
        assert torch.max(torch.abs(l_lo - l_hi)).item() < 1e-5

    m_hi.train()
    opt_hi = torch.optim.SGD(m_hi.configure_trainable_domain("rubik_4x4"), lr=0.1)
    with m_hi.active_domain("rubik_4x4"):
        opt_hi.zero_grad()
        zg_hi = rms_norm0(m_hi.phase1.goal_encoder.encode_goal_tokens(goal).mean(dim=1))
        o_hi = m_hi.forward_step(m_hi.phase1.cond_encoder(obs), m_hi.project_goal_to_condition_space(zg_hi), zg_hi, mot, bank_s, bank_o, True)
        (o_hi["value"] - 0.5).pow(2).mean().backward()
        opt_hi.step()
    b_tail_max = max(
        float(p.detach()[:, 4:].abs().max().item())
        for n, p in m_hi._adapter_named_params("rubik_4x4", include_ema=False)
        if n.endswith(".lora_b")
    )
    assert b_tail_max > 0.0

    ht6 = _build_rubik_hard_tail_replay("rubik_6x6", 12, set(), seed=55, device=torch.device("cpu"))
    assert ht6 is not None and set(ht6["dom"].tolist()) == {7}
    ht3 = _build_rubik_hard_tail_replay("rubik_3x3", 12, set(), seed=56, device=torch.device("cpu"))
    assert ht3 is not None and set(ht3["dom"].tolist()) == {1}

    m_hi.eval()
    with m_hi.active_domain("rubik_4x4"):
        r_ast = _solve_rubik_weighted_astar_gpu(m_hi, bank_s, bank_o, depth_reg, RubikEnv(4), max_steps=6, max_eval_nodes=16)
        assert "solved" in r_ast
    c_env = ChessEnv()
    c_goal = torch.tensor([c_env.encode_goal(solver_to_move=True)], dtype=torch.long)
    c_zg = rms_norm0(m_hi.phase1.goal_encoder.encode_goal_tokens(c_goal).mean(dim=1))
    with m_hi.active_domain("chess"):
        c_res = _search_board_puct_gpu(
            m_hi, bank_s, bank_o, depth_reg, c_env, m_hi.project_goal_to_condition_space(c_zg), c_zg, 0.7, 0.2, 0.0, max_sims_cap=12, use_gumbel_muzero=True
        )
        assert int(c_res["action"]) in c_env.legal_actions()


def test_v13_phase_head_step0_parity_and_chess_draw_trap_and_arbitrary_bench(tmp_path: Path) -> None:
    import chess

    b_base, bank_s, bank_o, depth_reg = _tiny_model_and_banks(seed=131)
    m_v12 = DomainAdaptedSolverModel(b_base, layout="fine", rank=8, alpha=8.0, use_dora=True)
    c_env = ChessEnv(board=chess.Board("8/6kN/2n5/8/8/4K3/7Q/8 w - - 0 1"))
    c_obs = torch.tensor([c_env.encode_obs()], dtype=torch.long)
    c_goal = torch.tensor([c_env.encode_goal(solver_to_move=True)], dtype=torch.long)
    c_mask = torch.ones((1, m_v12.config.action_count), dtype=torch.bool)
    mot = torch.tensor([[0.7, 0.2, 0.0]], dtype=torch.float32)

    m_v12.eval()
    with torch.no_grad():
        with m_v12.active_domain(None):
            zg0 = rms_norm0(m_v12.phase1.goal_encoder.encode_goal_tokens(c_goal).mean(dim=1))
            out0 = m_v12.forward_step(m_v12.phase1.cond_encoder(c_obs), m_v12.project_goal_to_condition_space(zg0), zg0, mot, bank_s, bank_o, False)
        with m_v12.active_domain("chess"):
            zg1 = rms_norm0(m_v12.phase1.goal_encoder.encode_goal_tokens(c_goal).mean(dim=1))
            out1 = m_v12.forward_step(m_v12.phase1.cond_encoder(c_obs), m_v12.project_goal_to_condition_space(zg1), zg1, mot, bank_s, bank_o, False)
            assert torch.max(torch.abs(out0["value"] - out1["value"])).item() < 1e-6
            assert "phase_score_logit" in out1 and out1["phase_wdl_logits"].shape == (1, 3)

    m_v12.train()
    opt = torch.optim.SGD(m_v12.configure_trainable_domain("chess"), lr=0.1)
    with m_v12.active_domain("chess"):
        opt.zero_grad()
        zg1 = rms_norm0(m_v12.phase1.goal_encoder.encode_goal_tokens(c_goal).mean(dim=1))
        out_t = m_v12.forward_step(m_v12.phase1.cond_encoder(c_obs), m_v12.project_goal_to_condition_space(zg1), zg1, mot, bank_s, bank_o, True)
        lg, _ = m_v12.decode_policy(out_t["operator_vector"], c_mask)
        loss = (out_t["value"] - 0.9).pow(2).mean() + out_t["phase_score_logit"].pow(2).mean() + 0.01 * lg[:, :8].pow(2).mean()
        loss.backward()
        opt.step()
    assert m_v12.has_non_identity_adapter("chess")
    save_dir = tmp_path / "v13_chess"
    m_v12.save_domain_adapters(save_dir, names=["chess"], filename="adapter_chess.safetensors")
    b_re, _, _, _ = _tiny_model_and_banks(seed=131)
    m_re = DomainAdaptedSolverModel(b_re, layout="fine", rank=8, alpha=8.0, use_dora=True)
    assert m_re.load_domain_adapters(save_dir / "adapter_chess.safetensors", respect_bypass=True) > 0
    m_v12.eval()
    m_re.eval()
    with torch.no_grad():
        with m_v12.active_domain("chess"):
            va = m_v12.forward_step(m_v12.phase1.cond_encoder(c_obs), m_v12.project_goal_to_condition_space(zg1), zg1, mot, bank_s, bank_o, False)["value"]
        with m_re.active_domain("chess"):
            vb = m_re.forward_step(m_re.phase1.cond_encoder(c_obs), m_re.project_goal_to_condition_space(zg1), zg1, mot, bank_s, bank_o, False)["value"]
        assert torch.max(torch.abs(va - vb)).item() < 1e-6

    mate_or_avoid = ChessEnv(board=chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1"))
    mg = torch.tensor([mate_or_avoid.encode_goal(solver_to_move=True)], dtype=torch.long)
    mzg = rms_norm0(m_re.phase1.goal_encoder.encode_goal_tokens(mg).mean(dim=1))
    with m_re.active_domain("chess"):
        res_m = _search_board_puct_gpu(
            m_re, bank_s, bank_o, depth_reg, mate_or_avoid, m_re.project_goal_to_condition_space(mzg), mzg, 0.75, 0.2, 0.0, max_sims_cap=16, use_gumbel_muzero=True, seen_board_hashes={mate_or_avoid.board.board_fen()}
        )
        ch_after = mate_or_avoid.clone(fast=False)
        ch_after.step(int(res_m["action"]))
        assert ch_after.outcome != "draw"

    arb = evaluate_arbitrary_scramble_benchmark(
        model=m_re,
        bank_s=bank_s,
        bank_o=bank_o,
        depth_reg=depth_reg,
        episodes_per_size=2,
        min_scramble_depth=12,
        max_scramble_depth=18,
        max_eval_nodes=32,
        seed=42,
        include_stress_100=False,
    )
    assert arb["total_cubes"] == 8
    assert arb["rubik_complete_solve_rate"] == 1.0
    assert arb["median_steps"] >= 1.0 and arb["p95_steps"] >= arb["median_steps"]
    assert "neural_only_solve_rate" in arb

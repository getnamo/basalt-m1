from __future__ import annotations

import importlib
import sys
import unittest
from pathlib import Path

import numpy as np

_COLAB_DIR = str(Path(__file__).resolve().parent)
if _COLAB_DIR not in sys.path:
    sys.path.insert(0, _COLAB_DIR)

from envs_unified import GOAL_LENGTH, OBS_LENGTH, RubikEnv  # noqa: E402
from gumbel_muzero_adapter import (  # noqa: E402
    GumbelMuZeroConfig,
    build_parity_vector,
    compute_completed_q,
    compute_improved_policy,
    compute_mixed_value,
    gumbel_muzero_root_search,
    gumbel_policy_kl_loss,
    run_mctx_gumbel_muzero,
    sequential_halving_phases,
)
from pgx_ludax_adapter import (  # noqa: E402
    ACTION_COUNT,
    BASALT_TO_PGX_CHESS_ACTION,
    ENV_CHESS,
    ENV_LUDAX,
    ENV_PGX,
    PGX_TO_BASALT_CHESS_ACTION,
    VAR_CHESS_STD,
    VectorizedRubikBatchAdapter,
    basalt_chess_action_to_pgx,
    detect_backends,
    encode_external_goal_batch,
    encode_external_obs_batch,
    encode_pgx_chess_obs_batch,
    make_batch_adapter,
    pgx_chess_action_to_basalt,
    pgx_chess_legal_mask_to_basalt,
)


def _optional_import(name: str):
    try:
        return importlib.import_module(name)
    except Exception:
        return None


def _synthesized_pgx_starting_chess_obs() -> np.ndarray:
    init_board = np.array(
        [
            4, 1, 0, 0, 0, 0, -1, -4,
            2, 1, 0, 0, 0, 0, -1, -2,
            3, 1, 0, 0, 0, 0, -1, -3,
            5, 1, 0, 0, 0, 0, -1, -5,
            6, 1, 0, 0, 0, 0, -1, -6,
            3, 1, 0, 0, 0, 0, -1, -3,
            2, 1, 0, 0, 0, 0, -1, -2,
            4, 1, 0, 0, 0, 0, -1, -4,
        ],
        dtype=np.int32,
    )
    obs = np.zeros((1, 8, 8, 119), dtype=np.float32)
    rot_board = np.rot90(init_board.reshape(8, 8), k=1)
    for p in range(1, 7):
        obs[0, :, :, p - 1] = (rot_board == p).astype(np.float32)
        obs[0, :, :, 6 + p - 1] = (rot_board == -p).astype(np.float32)
    obs[0, :, :, 12] = 1.0
    obs[0, :, :, 114:118] = 1.0
    return obs


class GumbelMuZeroAdapterTests(unittest.TestCase):
    def test_sequential_halving_budget_conservation(self) -> None:
        cases = [
            (0, 10),
            (4, 0),
            (1, 1),
            (1, 10),
            (3, 10),
            (4, 16),
            (8, 16),
            (16, 16),
            (16, 32),
            (16, 8),
            (32, 64),
        ]
        for considered, sims in cases:
            phases = sequential_halving_phases(considered, sims)
            total = sum(s * v for s, v in phases)
            self.assertLessEqual(total, max(0, sims))
            if considered <= 0 or sims <= 0:
                self.assertEqual(phases, [])
            else:
                self.assertGreater(len(phases), 0)
                for s, v in phases:
                    self.assertGreaterEqual(s, 1)
                    self.assertGreaterEqual(v, 1)
                    self.assertLessEqual(s, considered)

    def test_parity_vector_consistency(self) -> None:
        vec = build_parity_vector()
        self.assertEqual(vec["expected_phases"], [[4, 1], [2, 1]])
        completed = vec["expected_completed_q"]
        for val in completed.values():
            self.assertGreaterEqual(val, 0.0)
            self.assertLessEqual(val, 1.0)
        improved = vec["expected_improved_policy"]
        self.assertAlmostEqual(sum(improved.values()), 1.0, places=6)
        self.assertEqual(vec["expected_best_action"], 19)

        stats = vec["stats"]
        vmix = compute_mixed_value(
            vec["root_value"],
            np.array([s["visits"] for s in stats]),
            np.array([s["prior"] for s in stats]),
            np.array([s["q_value"] for s in stats]),
        )
        self.assertAlmostEqual(float(vmix), vec["expected_mixed_value"], places=9)

    def test_monotonic_policy_improvement_and_root_search(self) -> None:
        scenarios = [
            (np.array([0.5, -0.2, 1.1, 0.0]), np.array([True, True, True, False]), np.array([0.9, 0.2, -0.4, 0.0])),
            (np.array([-1.0, 0.0, 1.0, 0.5]), np.array([True, True, True, True]), np.array([0.8, 0.4, -0.6, 0.1])),
            (np.array([0.0, 0.0, 0.0, 0.0]), np.array([True, True, True, True]), np.array([-0.5, 0.95, 0.1, -0.2])),
        ]
        cfg = GumbelMuZeroConfig(max_considered_actions=4, num_simulations=12, c_visit=50.0, c_scale=1.0)
        for logits, mask, true_q in scenarios:
            res = gumbel_muzero_root_search(
                logits,
                root_value=0.0,
                legal_mask=mask,
                q_fn=lambda _, a, q=true_q: q[a],
                config=cfg,
                rng=np.random.default_rng(123),
            )
            masked = np.where(mask, logits, -1e9)
            exps = np.where(mask, np.exp(masked - np.max(masked)), 0.0)
            prior = exps / np.sum(exps)
            improved = res["improved_policy"]
            self.assertAlmostEqual(float(np.sum(improved)), 1.0, places=6)
            self.assertEqual(float(improved[~mask].sum()), 0.0)
            ev_prior = float(np.sum(prior * true_q))
            ev_improved = float(np.sum(improved * true_q))
            self.assertGreaterEqual(ev_improved + 1e-6, ev_prior)
            self.assertTrue(bool(mask[res["selected_action"]]))

    def test_kl_loss_and_optional_torch_gradients(self) -> None:
        logits = np.array([[1.2, -0.3, 0.7, 5.0], [0.1, 0.2, 0.3, -9.0]], dtype=np.float64)
        mask = np.array([[True, True, True, False], [True, True, False, False]], dtype=bool)
        q_vals = np.array([[0.8, 0.1, -0.4, 0.0], [0.2, 0.9, 0.0, 0.0]], dtype=np.float64)
        visits = np.array([[4, 2, 1, 0], [1, 3, 0, 0]], dtype=np.int64)
        cfg = GumbelMuZeroConfig(max_considered_actions=3, num_simulations=8)
        improved = compute_improved_policy(logits, np.array([0.1, 0.2]), visits, q_vals, config=cfg, legal_mask=mask)
        loss = gumbel_policy_kl_loss(logits, improved, legal_mask=mask)
        self.assertGreater(loss, 0.0)
        self.assertTrue(np.isfinite(loss))
        unmasked_loss = gumbel_policy_kl_loss(logits[:, :3], improved[:, :3] / np.sum(improved[:, :3], axis=-1, keepdims=True))
        self.assertTrue(np.isfinite(unmasked_loss))

        zero_loss = gumbel_policy_kl_loss(np.log(np.maximum(improved, 1e-12)), improved, legal_mask=mask)
        self.assertLess(zero_loss, 1e-6)

        torch = _optional_import("torch")
        if torch is not None:
            t_logits = torch.tensor(logits, dtype=torch.float32, requires_grad=True)
            t_mask = torch.tensor(mask, dtype=torch.bool)
            t_improved = torch.tensor(improved, dtype=torch.float32)
            t_loss = gumbel_policy_kl_loss(t_logits, t_improved, legal_mask=t_mask)
            t_loss.backward()
            self.assertIsNotNone(t_logits.grad)
            self.assertTrue(bool(torch.isfinite(t_logits.grad).all()))
            self.assertEqual(float(t_logits.grad[0, 3].item()), 0.0)
            self.assertAlmostEqual(float(t_loss.item()), loss, places=4)

    def test_mctx_wrapper_fallback(self) -> None:
        logits = np.array([[0.4, 0.8, -0.2, 0.0]], dtype=np.float32)
        mask = np.array([[True, True, True, False]], dtype=bool)
        q_table = np.array([0.9, -0.5, 0.1, 0.0], dtype=np.float32)
        out = run_mctx_gumbel_muzero(
            logits,
            root_value=np.array([0.0], dtype=np.float32),
            legal_mask=mask,
            recurrent_fn=lambda _, a: q_table[a],
            config=GumbelMuZeroConfig(max_considered_actions=3, num_simulations=6),
            rng=np.random.default_rng(9),
        )
        self.assertIn("selected_action", out)
        self.assertIn("improved_policy", out)


class PgxLudaxAdapterTests(unittest.TestCase):
    def test_vectorized_rubik_parity_all_sizes(self) -> None:
        import random

        backends = ["numpy"]
        if _optional_import("torch") is not None:
            backends.append("torch")

        for dev_backend in backends:
            device = "cpu" if dev_backend == "torch" else "numpy"
            for size in (2, 3, 4, 5):
                py_rng = random.Random(100 + size)
                envs = [RubikEnv(size=size)]
                for _ in range(5):
                    scrambled, _ = RubikEnv.scramble(size=size, depth=4, rng=py_rng)
                    envs.append(scrambled)

                adapter = VectorizedRubikBatchAdapter(size=size, batch_size=len(envs), device=device, auto_reset=False)
                adapter.set_states([e.stickers for e in envs])

                for _ in range(12):
                    step0 = adapter.observe()
                    obs_np = np.asarray(step0.obs.cpu() if hasattr(step0.obs, "cpu") else step0.obs)
                    goal_np = np.asarray(step0.goal.cpu() if hasattr(step0.goal, "cpu") else step0.goal)
                    mask_np = np.asarray(step0.legal_mask.cpu() if hasattr(step0.legal_mask, "cpu") else step0.legal_mask)
                    term_np = np.asarray(step0.terminated.cpu() if hasattr(step0.terminated, "cpu") else step0.terminated)

                    chosen = []
                    for i, env in enumerate(envs):
                        self.assertEqual(obs_np[i].tolist(), env.encode_obs())
                        self.assertEqual(goal_np[i].tolist(), env.encode_goal())
                        self.assertEqual(bool(term_np[i]), env.is_solved)
                        legal = env.legal_actions()
                        self.assertEqual(np.flatnonzero(mask_np[i]).tolist(), legal)
                        act = py_rng.choice(legal) if legal else adapter.valid_actions[0]
                        chosen.append(act)
                        if legal:
                            env.step(act)

                    adapter.step(np.array(chosen, dtype=np.int64))

    def test_pgx_chess_action_bijection_and_underpromotions(self) -> None:
        valid_pgx = np.flatnonzero(PGX_TO_BASALT_CHESS_ACTION >= 0)
        self.assertEqual(len(valid_pgx), 1858)
        mapped_basalt = pgx_chess_action_to_basalt(valid_pgx)
        self.assertEqual(len(np.unique(mapped_basalt)), 1858)
        roundtrip = basalt_chess_action_to_pgx(mapped_basalt)
        self.assertTrue(np.array_equal(roundtrip, valid_pgx))

        self.assertEqual(pgx_chess_action_to_basalt(2364), 4 * 73 + 6 * 7 + 1)
        self.assertEqual(pgx_chess_action_to_basalt(2367), 4 * 73 + 2 * 7 + 1)
        self.assertEqual(basalt_chess_action_to_pgx(335), 2364)
        self.assertEqual(basalt_chess_action_to_pgx(307), 2367)

        b1a3_pgx = 8 * 73 + 68
        b1a3_basalt = 1 * 73 + 56 + 7
        self.assertEqual(pgx_chess_action_to_basalt(b1a3_pgx), b1a3_basalt)
        self.assertEqual(basalt_chess_action_to_pgx(b1a3_basalt), b1a3_pgx)

        under_deltas = [(0, 0), (1, 1), (2, -1)]
        for col in range(8):
            pgx_from = col * 8 + 6
            basalt_from = 6 * 8 + col
            for pgx_promo in range(3):
                basalt_promo = 2 - pgx_promo
                for d_code, dc in under_deltas:
                    pgx_act = pgx_from * 73 + pgx_promo * 3 + d_code
                    if 0 <= col + dc < 8:
                        expected_basalt = basalt_from * 73 + 64 + basalt_promo * 3 + (dc + 1)
                        self.assertEqual(pgx_chess_action_to_basalt(pgx_act), expected_basalt)
                        self.assertEqual(basalt_chess_action_to_pgx(expected_basalt), pgx_act)
                    else:
                        self.assertEqual(pgx_chess_action_to_basalt(pgx_act), -1)

        pgx_opening = [89, 90, 652, 656, 673, 674, 1257, 1258, 1841, 1842, 2425, 2426, 3009, 3010, 3572, 3576, 3593, 3594, 4177, 4178]
        pgx_mask = np.zeros((ACTION_COUNT,), dtype=bool)
        pgx_mask[pgx_opening] = True
        basalt_mask = pgx_chess_legal_mask_to_basalt(pgx_mask)
        self.assertEqual(int(basalt_mask.sum()), 20)

    def test_pgx_chess_obs_encoding_and_optional_python_chess_parity(self) -> None:
        pgx_obs = _synthesized_pgx_starting_chess_obs()
        encoded = encode_pgx_chess_obs_batch(pgx_obs)
        self.assertEqual(encoded.shape, (1, OBS_LENGTH))
        row = encoded[0]
        self.assertEqual(int(row[0]), ENV_CHESS)
        self.assertEqual(int(row[1]), VAR_CHESS_STD)
        self.assertEqual(row[2:10].tolist(), [79, 77, 78, 80, 81, 78, 77, 79])
        self.assertEqual(row[10:18].tolist(), [76] * 8)
        self.assertEqual(row[18:50].tolist(), [75] * 32)
        self.assertEqual(row[50:58].tolist(), [82] * 8)
        self.assertEqual(row[58:66].tolist(), [85, 83, 84, 86, 87, 84, 83, 85])
        self.assertEqual(row[66:70].tolist(), [89, 89, 89, 89])
        self.assertEqual(int(row[70]), 90)
        self.assertEqual(int(row[71]), 99)
        self.assertEqual(int(row[72]), 109)
        self.assertTrue(np.all((row[2:73] >= 75) & (row[2:73] <= 111)))
        self.assertTrue(np.all(row[73:] == 0))

        mod_obs = pgx_obs.copy()
        mod_obs[0, :, :, 114] = 1.0
        mod_obs[0, :, :, 115] = 0.0
        mod_obs[0, :, :, 116] = 0.0
        mod_obs[0, :, :, 117] = 1.0
        mod_obs[0, :, :, 118] = 0.35
        mod_obs[0, :, :, 13] = 1.0
        encoded_mod = encode_pgx_chess_obs_batch(mod_obs, ep_squares=np.array([38]))[0]
        self.assertEqual(encoded_mod[66:70].tolist(), [88, 89, 89, 88])
        self.assertEqual(int(encoded_mod[70]), 75 + 16 + 4)
        self.assertEqual(int(encoded_mod[71]), 75 + 24 + 3)
        self.assertEqual(int(encoded_mod[72]), 75 + 34 + 1)

        if _optional_import("chess") is not None:
            from envs_unified import ChessEnv

            cenv = ChessEnv()
            self.assertEqual(row.tolist(), cenv.encode_obs())
            pgx_opening = [89, 90, 652, 656, 673, 674, 1257, 1258, 1841, 1842, 2425, 2426, 3009, 3010, 3572, 3576, 3593, 3594, 4177, 4178]
            pgx_mask = np.zeros((ACTION_COUNT,), dtype=bool)
            pgx_mask[pgx_opening] = True
            basalt_legal = np.flatnonzero(pgx_chess_legal_mask_to_basalt(pgx_mask)).tolist()
            self.assertEqual(basalt_legal, cenv.legal_actions())

    def test_external_obs_schemas_and_detect_backends(self) -> None:
        info = detect_backends()
        for key in ("numpy", "torch", "jax", "jax_gpu", "pgx", "ludax", "mctx", "mlx", "chess"):
            self.assertIn(key, info)
            self.assertIsInstance(info[key], bool)
        self.assertTrue(info["numpy"])

        go_obs = np.zeros((2, 9, 9, 17), dtype=np.float32)
        go_obs[0, 3, 4, 0] = 1.0
        go_obs[1, 0, 0, 5] = 1.0
        encoded_pgx = encode_external_obs_batch(go_obs, env_token=ENV_PGX, variant_token=7)
        self.assertEqual(encoded_pgx.shape, (2, OBS_LENGTH))
        self.assertEqual(int(encoded_pgx[0, 0]), ENV_PGX)
        self.assertEqual(int(encoded_pgx[0, 1]), 7)
        self.assertEqual(int(encoded_pgx[0, 2 + 3 * 9 + 4]), 1)
        self.assertEqual(int(encoded_pgx[1, 2]), 6)
        self.assertTrue(np.all((encoded_pgx >= 0) & (encoded_pgx < 128)))

        ludax_raw = np.zeros((2, 6, 7, 2), dtype=np.float32)
        ludax_raw[0, 5, 3, 1] = 1.0
        encoded_ludax = encode_external_obs_batch(ludax_raw, env_token=ENV_LUDAX, variant_token=3)
        self.assertEqual(int(encoded_ludax[0, 0]), ENV_LUDAX)
        self.assertEqual(int(encoded_ludax[0, 1]), 3)
        self.assertEqual(int(encoded_ludax[0, 2 + 5 * 7 + 3]), 2)
        self.assertTrue(np.all((encoded_ludax >= 0) & (encoded_ludax < 128)))

        goal = encode_external_goal_batch(2, env_token=ENV_LUDAX, variant_token=3, solver_to_move=False)
        self.assertEqual(goal.shape, (2, GOAL_LENGTH))
        self.assertEqual(int(goal[0, 0]), ENV_LUDAX)
        self.assertEqual(int(goal[0, 2]), 2)

        factory_rubik = make_batch_adapter("rubik", "rubik_2x2", batch_size=4, device="numpy")
        self.assertEqual(factory_rubik.size, 2)


if __name__ == "__main__":
    unittest.main()

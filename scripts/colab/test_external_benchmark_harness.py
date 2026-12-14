from __future__ import annotations

import sys
import unittest
from pathlib import Path

_COLAB_DIR = str(Path(__file__).resolve().parent)
if _COLAB_DIR not in sys.path:
    sys.path.insert(0, _COLAB_DIR)

from envs_unified import Draughts100Env
from external_benchmark_harness import (
    UCIGauntletConfig,
    build_disjoint_lichess_bands,
    classify_lichess_band,
    compute_acpl,
    encode_dxp_board,
    evaluate_deepcubea_dual_track,
    evaluate_sprt_pentanomial,
    evaluate_sprt_trinomial,
    generate_deepcubea_3x3_suite,
    lightzero_gumbel_scaling_probe,
    make_torch_ts_v4_upgrades,
    polygames_relative_coords_2d,
    polygames_relative_coords_3d,
    verify_draughts100_10k_trajectories,
)


class ExternalBenchmarkHarnessTests(unittest.TestCase):
    def test_lichess_bands_and_disjoint_filter(self) -> None:
        self.assertEqual(classify_lichess_band(950), "800-1200")
        self.assertEqual(classify_lichess_band(1400), "1200-1600")
        self.assertEqual(classify_lichess_band(1850), "1600-2000")
        self.assertEqual(classify_lichess_band(2250), "2000+")
        rows = [
            {"fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "rating": 900},
            {"fen": "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", "rating": 1400},
            {"fen": "4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1", "rating": 2150},
        ]
        res = build_disjoint_lichess_bands(rows, excluding_fens=["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"])
        self.assertEqual(res["overlap_rejected"], 1)
        self.assertEqual(res["total_verified"], 2)

    def test_sprt_pentanomial_trinomial_and_acpl(self) -> None:
        p = evaluate_sprt_pentanomial([4, 24, 300, 160, 112])
        self.assertEqual(p["status"], "H1")
        self.assertGreater(p["elo_delta"], 20.0)
        self.assertTrue(p["ci95_within_15"])
        t = evaluate_sprt_trinomial(wins=60, draws=80, losses=60)
        self.assertAlmostEqual(t["elo_delta"], 0.0, places=3)
        self.assertEqual(t["status"], "continue")
        w = evaluate_sprt_trinomial(wins=20, draws=40, losses=140)
        self.assertEqual(w["status"], "H0")
        self.assertAlmostEqual(compute_acpl([10.0, 20.0, 1500.0]), 343.333333, places=3)

    def test_uci_and_dxp_and_deepcubea_dual_track(self) -> None:
        cfg = UCIGauntletConfig(is_chess960=True, limit_strength=True, target_elo=1650, nodes=1000)
        cmds = cfg.startup_commands()
        self.assertIn("setoption name UCI_Chess960 value true", cmds)
        self.assertEqual(cfg.go_command(), "go nodes 1000")
        dxp = encode_dxp_board(Draughts100Env())
        self.assertEqual(len(dxp), 51)
        self.assertTrue(dxp.startswith("W"))
        cubes = generate_deepcubea_3x3_suite(count=12, depth=8, seed=7)
        self.assertEqual(len(cubes), 12)
        rep = evaluate_deepcubea_dual_track(
            cubes,
            neural_solver=lambda _: (False, 0, 16),
            verified_solver=lambda _: (True, 21, 1),
        )
        self.assertEqual(rep["neural_only"]["solve_rate"], 0.0)
        self.assertEqual(rep["verified_complete"]["solve_rate"], 1.0)

    def test_polygames_coords_and_10k_parity(self) -> None:
        c8 = polygames_relative_coords_2d(8, 8)
        c10 = polygames_relative_coords_2d(10, 10)
        self.assertEqual(c8.shape, c10.shape)
        c3 = polygames_relative_coords_3d(3)
        c5 = polygames_relative_coords_3d(5)
        self.assertAlmostEqual(float(c3[2, 3]), 0.0, places=5)
        self.assertAlmostEqual(float(c5[2, 3]), 0.0, places=5)
        parity = verify_draughts100_10k_trajectories(seed=99, trajectories=260, max_steps=44)
        self.assertGreaterEqual(parity["total_steps"], 10_000)
        self.assertTrue(parity["passed"])

    def test_optional_torch_ts_v4_upgrades(self) -> None:
        out = make_torch_ts_v4_upgrades(latent_dim=16, rank=8)
        if not out["available"]:
            return
        import torch
        zc = torch.randn(4, 16)
        zs = torch.randn(4, 16)
        delta = torch.randn(4, 16)
        mat, mob, prog = out["aux_heads"](zc, zs, delta)
        self.assertEqual(tuple(mat.shape), (4,))
        self.assertTrue(bool(((mob >= 0) & (mob <= 1)).all()))
        self.assertTrue(bool(((prog >= 0) & (prog <= 1)).all()))
        y = out["dora_linear"](zc)
        self.assertEqual(tuple(y.shape), (4, 16))

    def test_lightzero_gumbel_scaling(self) -> None:
        rows = lightzero_gumbel_scaling_probe((16, 32, 64))
        self.assertEqual([r["simulations"] for r in rows], [16, 32, 64])
        self.assertTrue(all(r["phases"] >= 1 for r in rows))


if __name__ == "__main__":
    unittest.main()

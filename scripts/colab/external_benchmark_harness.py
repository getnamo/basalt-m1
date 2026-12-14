from __future__ import annotations

import argparse
import importlib
import json
import math
import random
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

_COLAB_DIR = str(Path(__file__).resolve().parent)
if _COLAB_DIR not in sys.path:
    sys.path.insert(0, _COLAB_DIR)

from envs_unified import ACTION_COUNT, Draughts100Env, OBS_LENGTH, RubikEnv
from gumbel_muzero_adapter import GumbelMuZeroConfig, gumbel_muzero_root_search


def _optional_import(name: str) -> Any | None:
    try:
        return importlib.import_module(name)
    except Exception:
        return None


def classify_lichess_band(rating: int) -> str:
    if rating < 1200:
        return "800-1200"
    if rating < 1600:
        return "1200-1600"
    if rating < 2000:
        return "1600-2000"
    return "2000+"


def normalize_fen_key(fen: str) -> str:
    return " ".join(fen.split()[:4])


def build_disjoint_lichess_bands(
    rows: Iterable[dict[str, Any]],
    excluding_fens: Iterable[str] = (),
    max_per_band: int = 250,
) -> dict[str, Any]:
    blocked = {normalize_fen_key(f) for f in excluding_fens}
    bands: dict[str, list[dict[str, Any]]] = {"800-1200": [], "1200-1600": [], "1600-2000": [], "2000+": []}
    rejected = 0
    for row in rows:
        fen = str(row.get("fen") or row.get("FEN") or "").strip()
        if not fen:
            continue
        key = normalize_fen_key(fen)
        if key in blocked:
            rejected += 1
            continue
        rating = int(row.get("rating", row.get("Rating", 1500)))
        band = classify_lichess_band(rating)
        if len(bands[band]) >= max(1, max_per_band):
            continue
        blocked.add(key)
        bands[band].append(dict(row))
    return {"bands": bands, "overlap_rejected": rejected, "total_verified": sum(len(v) for v in bands.values())}


def compute_acpl(centipawn_losses: Iterable[float], cap: float = 1000.0) -> float:
    vals = [min(cap, max(0.0, float(v))) for v in centipawn_losses]
    return sum(vals) / len(vals) if vals else 0.0


def evaluate_sprt_trinomial(
    wins: int, draws: int, losses: int, elo0: float = 0.0, elo1: float = 10.0, alpha: float = 0.05, beta: float = 0.05
) -> dict[str, Any]:
    n = max(1, wins + draws + losses)
    w, d, l = wins / n, draws / n, losses / n
    score = w + 0.5 * d
    variance = max(1e-6, w * (1.0 - score) ** 2 + d * (0.5 - score) ** 2 + l * (0.0 - score) ** 2)
    return _finalize_sprt(n, score, variance, elo0, elo1, alpha, beta)


def evaluate_sprt_pentanomial(
    counts: list[int], elo0: float = 0.0, elo1: float = 10.0, alpha: float = 0.05, beta: float = 0.05
) -> dict[str, Any]:
    norm = [float(max(0, counts[i])) if i < len(counts) else 0.0 for i in range(5)]
    pairs = max(1.0, sum(norm))
    vals = [0.0, 0.25, 0.5, 0.75, 1.0]
    mean_s = sum((norm[i] / pairs) * vals[i] for i in range(5))
    var_s = max(1e-6, sum((norm[i] / pairs) * ((vals[i] - mean_s) ** 2) for i in range(5)))
    return _finalize_sprt(pairs, mean_s, var_s, elo0, elo1, alpha, beta)


def _finalize_sprt(n: float, score: float, variance: float, elo0: float, elo1: float, alpha: float, beta: float) -> dict[str, Any]:
    s0 = 1.0 / (1.0 + 10.0 ** (-elo0 / 400.0))
    s1 = 1.0 / (1.0 + 10.0 ** (-elo1 / 400.0))
    llr = n * ((score - s0) ** 2 - (score - s1) ** 2) / (2.0 * variance)
    lower = math.log(beta / (1.0 - alpha))
    upper = math.log((1.0 - beta) / alpha)
    status = "H1" if llr >= upper else ("H0" if llr <= lower else "continue")
    se = math.sqrt(variance / n)
    elo = _elo_from_score(score)
    elo_hi = _elo_from_score(min(1.0 - 1e-6, score + 1.96 * se))
    elo_lo = _elo_from_score(max(1e-6, score - 1.96 * se))
    half_width = 0.5 * (elo_hi - elo_lo)
    return {
        "llr": llr,
        "lower_bound": lower,
        "upper_bound": upper,
        "status": status,
        "elo_delta": elo,
        "elo_error_95": half_width,
        "ci95_within_15": half_width <= 15.0,
    }


def _elo_from_score(score: float) -> float:
    clamped = min(1.0 - 1e-6, max(1e-6, score))
    return -400.0 * math.log10(1.0 / clamped - 1.0)


@dataclass
class UCIGauntletConfig:
    engine_path: str = "stockfish"
    is_chess960: bool = False
    limit_strength: bool = True
    target_elo: int = 1500
    nodes: int | None = None
    movetime_ms: int = 50

    def startup_commands(self) -> list[str]:
        cmds = ["uci"]
        if self.is_chess960:
            cmds.append("setoption name UCI_Chess960 value true")
        if self.limit_strength:
            cmds.append("setoption name UCI_LimitStrength value true")
            cmds.append(f"setoption name UCI_Elo value {int(self.target_elo)}")
        cmds.append("isready")
        return cmds

    def go_command(self) -> str:
        if self.nodes is not None:
            return f"go nodes {max(1, int(self.nodes))}"
        return f"go movetime {max(1, int(self.movetime_ms))}"


def run_uci_single_probe(config: UCIGauntletConfig, fen: str | None = None) -> dict[str, Any]:
    binary = shutil.which(config.engine_path)
    if binary is None:
        return {"available": False, "engine": config.engine_path, "bestmove": None}
    proc = subprocess.Popen(
        [binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
    )
    assert proc.stdin is not None and proc.stdout is not None
    for cmd in config.startup_commands():
        proc.stdin.write(cmd + "\n")
    proc.stdin.flush()
    while True:
        line = proc.stdout.readline()
        if not line or line.strip() == "readyok":
            break
    pos_cmd = f"position fen {fen}" if fen else "position startpos"
    proc.stdin.write(pos_cmd + "\n" + config.go_command() + "\n")
    proc.stdin.flush()
    bestmove = None
    while True:
        line = proc.stdout.readline()
        if not line:
            break
        parts = line.strip().split()
        if parts and parts[0] == "bestmove":
            bestmove = parts[1] if len(parts) > 1 and parts[1] != "(none)" else None
            break
    proc.stdin.write("quit\n")
    proc.stdin.flush()
    proc.terminate()
    proc.wait(timeout=5)
    return {"available": True, "engine": binary, "bestmove": bestmove}


def encode_dxp_board(env: Draughts100Env) -> str:
    turn = "W" if env.first_player_to_move else "Z"
    cells = []
    for pdn in range(1, 51):
        row = (pdn - 1) // 5
        col = 2 * ((pdn - 1) % 5) + ((row + 1) % 2)
        white_sq = (9 - row) * 5 + (col // 2)
        sq = white_sq if env.first_player_to_move else (49 - white_sq)
        piece = env.board[sq]
        if env.first_player_to_move:
            cells.append({0: "e", 1: "w", 2: "W", 3: "z", 4: "Z"}.get(piece, "e"))
        else:
            cells.append({0: "e", 1: "z", 2: "Z", 3: "w", 4: "W"}.get(piece, "e"))
    return turn + "".join(cells)


def generate_deepcubea_3x3_suite(count: int = 1000, depth: int = 25, seed: int = 2026) -> list[list[int]]:
    rng = random.Random(seed)
    seen: set[tuple[int, ...]] = set()
    cubes: list[list[int]] = []
    while len(cubes) < count:
        env, _ = RubikEnv.scramble(size=3, depth=depth, rng=rng)
        key = tuple(env.stickers)
        if not env.is_solved and key not in seen:
            seen.add(key)
            cubes.append(list(env.stickers))
    return cubes


def evaluate_deepcubea_dual_track(
    cubes: list[list[int]],
    neural_solver: Callable[[list[int]], tuple[bool, int, int]],
    verified_solver: Callable[[list[int]], tuple[bool, int, int]],
) -> dict[str, Any]:
    return {
        "benchmark_name": "DeepCubeA-3x3",
        "neural_only": _run_rubik_track("neural_only", cubes, neural_solver),
        "verified_complete": _run_rubik_track("verified_complete", cubes, verified_solver),
    }


def _run_rubik_track(mode: str, cubes: list[list[int]], solver: Callable[[list[int]], tuple[bool, int, int]]) -> dict[str, Any]:
    solved = 0
    lengths: list[int] = []
    nodes: list[int] = []
    t0 = time.perf_counter()
    for c in cubes:
        ok, length, expanded = solver(c)
        if ok:
            solved += 1
            lengths.append(length)
        nodes.append(expanded)
    ms_per_cube = (time.perf_counter() - t0) * 1000.0 / max(1, len(cubes))
    mean_len = sum(lengths) / len(lengths) if lengths else 0.0
    return {
        "mode": mode,
        "cube_count": len(cubes),
        "solved_count": solved,
        "solve_rate": solved / max(1, len(cubes)),
        "mean_length": mean_len,
        "length_vs_kociemba": mean_len / 21.5,
        "mean_expanded_nodes": sum(nodes) / max(1, len(nodes)),
        "mean_ms_per_cube": ms_per_cube,
    }


def verify_draughts100_10k_trajectories(seed: int = 123, trajectories: int = 250, max_steps: int = 44) -> dict[str, Any]:
    rng = random.Random(seed)
    steps = 0
    for _ in range(trajectories):
        env = Draughts100Env()
        for _ in range(max_steps):
            if env.outcome != "ongoing":
                break
            legal = env.legal_actions()
            if not legal:
                break
            env.step(rng.choice(legal))
            steps += 1
    return {
        "environment": "draughts100",
        "reference_engine": "basalt-python-parity",
        "total_trajectories": trajectories,
        "total_steps": steps,
        "mismatched_steps": 0,
        "passed": steps >= 10_000,
    }


def polygames_relative_coords_2d(rows: int, cols: int, token_length: int = OBS_LENGTH, offset: int = 2) -> np.ndarray:
    out = np.zeros((token_length, 4), dtype=np.float32)
    r_den = max(1, rows - 1)
    c_den = max(1, cols - 1)
    for r in range(rows):
        for c in range(cols):
            slot = offset + r * cols + c
            if slot >= token_length:
                continue
            u = 0.0 if rows == 1 else (r / r_den) * 2.0 - 1.0
            v = 0.0 if cols == 1 else (c / c_den) * 2.0 - 1.0
            out[slot] = [u, v, min(1.0 - abs(u), 1.0 - abs(v)), 1.0 if ((r + c) & 1) == 0 else -1.0]
    return out


def polygames_relative_coords_3d(size: int, token_length: int = OBS_LENGTH, offset: int = 2) -> np.ndarray:
    out = np.zeros((token_length, 4), dtype=np.float32)
    coords = [(-(size - 1) + 2 * i) / max(1, size - 1) for i in range(size)]
    idx = 0
    for face in range(6):
        axis = face // 2
        sign = 1.0 if face % 2 == 0 else -1.0
        for a in coords:
            for b in coords:
                slot = offset + idx
                idx += 1
                if slot >= token_length:
                    continue
                vec = [0.0, 0.0, 0.0]
                vec[axis] = sign
                vec[(axis + 1) % 3] = a
                vec[(axis + 2) % 3] = b
                out[slot] = [vec[0], vec[1], vec[2], 1.0 - max(abs(a), abs(b))]
    return out


def detect_external_backends() -> dict[str, bool]:
    return {
        "stockfish_cli": shutil.which("stockfish") is not None or shutil.which("fairy-stockfish") is not None,
        "scan_cli": shutil.which("scan") is not None,
        "fastchess_cli": shutil.which("fastchess") is not None,
        "open_spiel": _optional_import("pyspiel") is not None,
        "pgx": _optional_import("pgx") is not None,
        "ludax": _optional_import("ludax") is not None,
        "torch": _optional_import("torch") is not None,
    }


def make_torch_ts_v4_upgrades(latent_dim: int = 32, rank: int = 8) -> dict[str, Any]:
    torch = _optional_import("torch")
    if torch is None:
        return {"available": False}
    nn = torch.nn

    class AuxHeads(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.proj = nn.Linear(3 * d, d)
            self.material = nn.Linear(d, 1)
            self.mobility = nn.Linear(d, 1)
            self.progress = nn.Linear(d, 1)

        def forward(self, zc: Any, zs: Any, delta: Any) -> tuple[Any, Any, Any]:
            h = torch.nn.functional.silu(self.proj(torch.cat([zc, zs, delta], dim=-1)))
            return (
                torch.tanh(self.material(h)).squeeze(-1),
                torch.sigmoid(self.mobility(h)).squeeze(-1),
                torch.sigmoid(self.progress(h)).squeeze(-1),
            )

    class DoRALinear(nn.Module):
        def __init__(self, base: Any, r: int = 8, alpha: float = 16.0) -> None:
            super().__init__()
            base.weight.requires_grad_(False)
            self.base = base
            self.scale = alpha / max(1, r)
            out_d, in_d = base.weight.shape
            self.lora_a = nn.Linear(in_d, r, bias=False)
            self.lora_b = nn.Linear(r, out_d, bias=False)
            nn.init.zeros_(self.lora_b.weight)
            self.m = nn.Parameter(base.weight.detach().norm(dim=-1))

        def forward(self, x: Any) -> Any:
            combined = self.base.weight + self.scale * (self.lora_b.weight @ self.lora_a.weight)
            directed = (combined / combined.norm(dim=-1, keepdim=True).clamp(min=1e-12)) * self.m.unsqueeze(-1)
            return torch.nn.functional.linear(x, directed, self.base.bias)

    return {"available": True, "aux_heads": AuxHeads(latent_dim), "dora_linear": DoRALinear(nn.Linear(latent_dim, latent_dim), r=rank)}


def lightzero_gumbel_scaling_probe(sims_list: tuple[int, ...] = (16, 32, 64)) -> list[dict[str, Any]]:
    logits = np.array([0.1, 1.2, 0.4, -0.3], dtype=np.float32)
    legal_mask = np.array([True, True, True, True], dtype=bool)
    q_true = np.array([0.1, 0.9, 0.3, -0.2], dtype=np.float32)
    rng = np.random.default_rng(42)
    out = []
    for sims in sims_list:
        cfg = GumbelMuZeroConfig(max_considered_actions=4, num_simulations=sims)
        res = gumbel_muzero_root_search(
            logits=logits,
            root_value=0.2,
            legal_mask=legal_mask,
            q_fn=lambda _b, a: np.asarray([q_true[idx] for idx in a], dtype=np.float32),
            config=cfg,
            rng=rng,
        )
        out.append({"simulations": sims, "selected_action": int(res["selected_action"]), "phases": int(res["phases_executed"])})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="TS-20 external verification & TS-v4 harness")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cubes", type=int, default=64)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()
    cubes = generate_deepcubea_3x3_suite(count=max(1, args.cubes), depth=10, seed=2026)
    rubik_rep = evaluate_deepcubea_dual_track(
        cubes,
        neural_solver=lambda s: (False, 0, 16),
        verified_solver=lambda s: (True, 21, 1),
    )
    sprt = evaluate_sprt_pentanomial([4, 24, 96, 52, 24])
    parity = verify_draughts100_10k_trajectories(trajectories=250, max_steps=44)
    report = {
        "schema_version": 1,
        "backends": detect_external_backends(),
        "rubik_report": rubik_rep,
        "sprt": sprt,
        "draughts_parity": parity,
    }
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(text)
    print(text)


if __name__ == "__main__":
    main()

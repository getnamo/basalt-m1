from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_plots(
    history: list[dict[str, Any]],
    output_dir: str | Path,
) -> tuple[Path, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not history:
        raise ValueError("Cannot generate plots from empty checkpoint history")

    ckpts = [h["checkpoint_index"] for h in history]
    labels = [h["checkpoint"] for h in history]
    is_v3 = "by_bucket" in history[-1]

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.fontsize": 8,
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#fafafa",
            "axes.grid": True,
            "grid.alpha": 0.3,
        }
    )

    # 1. 2x3 Learning Curves Dashboard
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.8), dpi=200)
    title_str = (
        "TS-LAJEPA-MoE v3 (goodmai/basalt-ts-v3-solver) — 7-Bucket Mastery-Gated Dashboard"
        if is_v3
        else "TS-LAJEPA-MoE v2 (goodmai/basalt-ts-v2-solver) — 12-Checkpoint Curriculum Dashboard"
    )
    fig.suptitle(
        title_str,
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # Panel (0, 0): Solve % by Bucket/Env & Overall
    ax = axes[0, 0]
    overall_solve = [h["overall"]["solve_rate"] * 100.0 for h in history]
    ax.plot(ckpts, overall_solve, "o-", lw=2.5, color="#111827", label="Overall")
    if is_v3:
        bucket_styles = [
            ("rubik_2x2", "s-", "#2563eb", "Rubik 2x2"),
            ("rubik_3x3", "o--", "#3b82f6", "Rubik 3x3"),
            ("rubik_4x4", "^:", "#0284c7", "Rubik 4x4"),
            ("rubik_5x5", "v:", "#0ea5e9", "Rubik 5x5"),
            ("draughts100", "^-", "#16a34a", "Draughts100"),
            ("chess", "d-", "#dc2626", "Chess"),
            ("chess960", "P--", "#9333ea", "Chess960"),
        ]
        for bname, fmt, color, disp in bucket_styles:
            vals = [h["by_bucket"].get(bname, {}).get("solve_rate", 0.0) * 100.0 for h in history]
            ax.plot(ckpts, vals, fmt, lw=1.45, ms=4.2, color=color, label=disp)
        for m_pct in (50, 60, 70, 80, 85, 90, 95):
            ax.axhline(m_pct, ls=":", lw=0.75, color="#94a3b8", alpha=0.6)
        ax.set_title("Held-Out 7-Bucket Solve Rate (%)")
        ax.set_xlabel("Evaluation Step Index")
    else:
        env_styles = [
            ("rubik", "s--", "#2563eb", "Rubik 2x2..5x5"),
            ("draughts100", "^--", "#16a34a", "Draughts100"),
            ("chess", "d--", "#dc2626", "Chess"),
            ("chess960", "v--", "#9333ea", "Chess960"),
        ]
        for ename, fmt, color, disp in env_styles:
            vals = [h["by_env"].get(ename, {}).get("solve_rate", 0.0) * 100.0 for h in history]
            ax.plot(ckpts, vals, fmt, lw=1.5, ms=4.5, color=color, label=disp)
        ax.set_title("Curriculum Solve Rate (%)")
        ax.set_xlabel("Checkpoint")
    ax.set_ylabel("Solve %")
    ax.set_ylim(-2, 105)
    ax.set_xticks(ckpts)
    ax.legend(loc="lower right", ncol=2, frameon=True)

    # Panel (0, 1): Training Losses
    ax = axes[0, 1]
    loss_keys = [
        ("p1_total", "P1 Total", "#2563eb"),
        ("p1_pred", "P1 JEPA Pred", "#0891b2"),
        ("p1_act", "P1 Action CE", "#7c3aed"),
        ("p2_total", "P2 MoE Total", "#dc2626"),
        ("p2_pi", "P2 Policy CE", "#ea580c"),
        ("p2_val", "P2 Value MSE", "#16a34a"),
    ]
    for k, disp, color in loss_keys:
        vals = [h.get("training_losses", {}).get(k, 0.0) for h in history]
        if any(v > 0 for v in vals):
            ax.plot(ckpts, vals, "o-", lw=1.6, ms=4, color=color, label=disp)
    ax.set_title("Phase 1 & Phase 2 Training Losses")
    ax.set_xlabel("Checkpoint")
    ax.set_ylabel("Loss")
    ax.set_xticks(ckpts)
    ax.legend(loc="upper right", ncol=2, frameon=True)

    # Panel (0, 2): Verifier Calibration
    ax = axes[0, 2]
    d_mae = [h["overall"]["verifier_distance_mae"] for h in history]
    v_brier = [h["overall"]["verifier_value_brier"] for h in history]
    ax2 = ax.twinx()
    l1 = ax.plot(ckpts, d_mae, "o-", lw=2.0, color="#2563eb", label="Distance MAE (left)")
    l2 = ax2.plot(ckpts, v_brier, "s--", lw=2.0, color="#dc2626", label="Value Brier (right)")
    ax.set_title("Verifier Calibration (MAE & Brier)")
    ax.set_xlabel("Checkpoint")
    ax.set_ylabel("Distance MAE", color="#2563eb")
    ax2.set_ylabel("Value Brier Score", color="#dc2626")
    ax.set_xticks(ckpts)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", frameon=True)

    # Panel (1, 0): Search & Latent Tree Dynamics
    ax = axes[1, 0]
    kl_gain = [h["overall"]["search_policy_gain_kl"] for h in history]
    drift = [h["overall"]["latent_tree_drift_ratio"] for h in history]
    opt_r = [h["overall"]["route_optimality_ratio"] for h in history]
    ax.plot(ckpts, kl_gain, "o-", lw=1.9, color="#7c3aed", label="Search Policy Gain KL")
    ax.plot(ckpts, drift, "s--", lw=1.9, color="#ea580c", label="Latent Tree Drift Ratio")
    ax.plot(ckpts, opt_r, "^-", lw=1.9, color="#16a34a", label="Route Optimality Ratio")
    ax.set_title("Search Gain, Latent Drift & Optimality")
    ax.set_xlabel("Checkpoint")
    ax.set_ylabel("Metric Value")
    ax.set_xticks(ckpts)
    ax.legend(loc="best", frameon=True)

    # Panel (1, 1): MoE Specialization, Depth Corr, Subgoal & Prune
    ax = axes[1, 1]
    moe_gap = [h["overall"]["moe_family_specialization_gap"] for h in history]
    d_corr = [h["overall"]["depth_difficulty_correlation"] for h in history]
    sub_rec = [h["overall"]["subgoal_shift_recovery_rate"] for h in history]
    prune_y = [h["overall"]["dead_branch_prune_yield"] for h in history]
    ax.plot(ckpts, moe_gap, "o-", lw=1.8, color="#2563eb", label="MoE Family Spec Gap")
    ax.plot(ckpts, d_corr, "s-", lw=1.8, color="#16a34a", label="Depth-Difficulty Corr")
    ax.plot(ckpts, sub_rec, "^--", lw=1.8, color="#9333ea", label="Subgoal Shift Recovery")
    ax.plot(ckpts, prune_y, "d--", lw=1.8, color="#dc2626", label="Dead Branch Prune Yield")
    ax.set_title("MoE Routing, Depth Regulator & Subgoal")
    ax.set_xlabel("Checkpoint")
    ax.set_ylabel("Ratio / Correlation")
    ax.set_xticks(ckpts)
    ax.legend(loc="best", frameon=True)

    # Panel (1, 2): Solve Speed & E-Means Bank Health
    ax = axes[1, 2]
    sps = [h["overall"]["solutions_per_second"] for h in history]
    ms_ep = [h["overall"]["avg_ms_per_episode"] for h in history]
    bank_s = [h.get("bank_health", {}).get("bank_s_utilization", 0.0) * 100.0 for h in history]
    bank_o = [h.get("bank_health", {}).get("bank_o_utilization", 0.0) * 100.0 for h in history]
    ax_r = ax.twinx()
    l_s = ax.plot(ckpts, sps, "o-", lw=2.0, color="#0891b2", label="Solutions/sec (left)")
    l_ms = ax.plot(ckpts, [m / 100.0 for m in ms_ep], "v:", lw=1.5, color="#64748b", label="ms/ep ÷ 100 (left)")
    l_bs = ax_r.plot(ckpts, bank_s, "s--", lw=1.8, color="#16a34a", label="Bank S Util % (right)")
    l_bo = ax_r.plot(ckpts, bank_o, "^--", lw=1.8, color="#ea580c", label="Bank O Util % (right)")
    ax.set_title("Solve Throughput & E-Means Utilization")
    ax.set_xlabel("Checkpoint")
    ax.set_ylabel("Speed (sol/s)", color="#0891b2")
    ax_r.set_ylabel("Alive Clusters (%)", color="#16a34a")
    ax_r.set_ylim(-5, 108)
    ax.set_xticks(ckpts)
    lines = l_s + l_ms + l_bs + l_bo
    ax.legend(lines, [l.get_label() for l in lines], loc="lower right", frameon=True)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    lc_path = out / "learning_curves.png"
    fig.savefig(lc_path, dpi=200)
    plt.close(fig)

    # 2. Checkpoints x Bucket/Env Heatmap Matrix
    if is_v3:
        col_names = [
            "Overall",
            "Rubik\n2x2",
            "Rubik\n3x3",
            "Rubik\n4x4",
            "Rubik\n5x5",
            "Draughts\n100",
            "Chess",
            "Chess960",
            "Rubik\nComplete",
            "Speed\n(sol/s)",
        ]
        mat = np.zeros((len(history), len(col_names)), dtype=np.float64)
        solve_mat = np.zeros((len(history), len(col_names)), dtype=np.float64)
        for r_idx, h in enumerate(history):
            bb = h.get("by_bucket", {})
            solve_mat[r_idx, 0] = h["overall"]["solve_rate"] * 100.0
            solve_mat[r_idx, 1] = bb.get("rubik_2x2", {}).get("solve_rate", 0.0) * 100.0
            solve_mat[r_idx, 2] = bb.get("rubik_3x3", {}).get("solve_rate", 0.0) * 100.0
            solve_mat[r_idx, 3] = bb.get("rubik_4x4", {}).get("solve_rate", 0.0) * 100.0
            solve_mat[r_idx, 4] = bb.get("rubik_5x5", {}).get("solve_rate", 0.0) * 100.0
            solve_mat[r_idx, 5] = bb.get("draughts100", {}).get("solve_rate", 0.0) * 100.0
            solve_mat[r_idx, 6] = bb.get("chess", {}).get("solve_rate", 0.0) * 100.0
            solve_mat[r_idx, 7] = bb.get("chess960", {}).get("solve_rate", 0.0) * 100.0
            rc = h.get("rubik_complete_solve_rate", bb.get("rubik_complete", {}).get("solve_rate", 1.0))
            solve_mat[r_idx, 8] = float(rc) * 100.0
            solve_mat[r_idx, 9] = h["overall"]["solutions_per_second"]
            mat[r_idx, :9] = solve_mat[r_idx, :9]
        speed_col = 9
        max_sps = max(1e-6, float(solve_mat[:, speed_col].max()))
        mat[:, speed_col] = (solve_mat[:, speed_col] / max_sps) * 100.0
        matrix_title = "TS-LAJEPA-MoE v3 — 7-Bucket Mastery Matrix + Rubik Complete & Speed"
    else:
        col_names = [
            "Overall",
            "Rubik",
            "Draughts100",
            "Chess",
            "Chess960",
            "Easy",
            "Medium",
            "Hard",
            "Speed\n(sol/s)",
        ]
        mat = np.zeros((len(history), len(col_names)), dtype=np.float64)
        solve_mat = np.zeros((len(history), len(col_names)), dtype=np.float64)
        for r_idx, h in enumerate(history):
            solve_mat[r_idx, 0] = h["overall"]["solve_rate"] * 100.0
            solve_mat[r_idx, 1] = h["by_env"].get("rubik", {}).get("solve_rate", 0.0) * 100.0
            solve_mat[r_idx, 2] = h["by_env"].get("draughts100", {}).get("solve_rate", 0.0) * 100.0
            solve_mat[r_idx, 3] = h["by_env"].get("chess", {}).get("solve_rate", 0.0) * 100.0
            solve_mat[r_idx, 4] = h["by_env"].get("chess960", {}).get("solve_rate", 0.0) * 100.0
            solve_mat[r_idx, 5] = h["by_difficulty"].get("easy", {}).get("solve_rate", 0.0) * 100.0
            solve_mat[r_idx, 6] = h["by_difficulty"].get("medium", {}).get("solve_rate", 0.0) * 100.0
            solve_mat[r_idx, 7] = h["by_difficulty"].get("hard", {}).get("solve_rate", 0.0) * 100.0
            sps_val = h["overall"]["solutions_per_second"]
            solve_mat[r_idx, 8] = sps_val
            mat[r_idx, :8] = solve_mat[r_idx, :8]
        speed_col = 8
        max_sps = max(1e-6, float(solve_mat[:, speed_col].max()))
        mat[:, speed_col] = (solve_mat[:, speed_col] / max_sps) * 100.0
        matrix_title = "TS-LAJEPA-MoE v2 — Checkpoint Matrix (Solve % by Env & Difficulty + Speed)"

    fig2, ax2 = plt.subplots(figsize=(14.5, max(5.5, 0.72 * len(history) + 2.2)), dpi=200)
    im = ax2.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=100.0, aspect="auto")
    ax2.set_xticks(range(len(col_names)))
    ax2.set_xticklabels(col_names, fontweight="bold")
    ax2.set_yticks(range(len(labels)))
    ax2.set_yticklabels(labels, fontweight="bold")
    ax2.set_title(
        matrix_title,
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax2.grid(False)

    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            val = solve_mat[r, c]
            txt = f"{val:.1f}%" if c < speed_col else f"{val:.2f}/s"
            color = "#ffffff" if mat[r, c] > 58.0 else "#111827"
            ax2.text(c, r, txt, ha="center", va="center", color=color, fontsize=8.8, fontweight="bold")

    cbar = fig2.colorbar(im, ax=ax2, fraction=0.025, pad=0.02)
    cbar.set_label("Solve % (or Normalized Speed %)")
    plt.tight_layout()
    cm_path = out / "checkpoint_matrix.png"
    fig2.savefig(cm_path, dpi=200)
    plt.close(fig2)
    return lc_path, cm_path


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 2:
        metrics = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
        hist = metrics.get("history", [metrics])
        out_dir = Path(sys.argv[1]).parent
        lc, cm = generate_plots(hist, out_dir)
        print(f"Saved {lc} and {cm}")

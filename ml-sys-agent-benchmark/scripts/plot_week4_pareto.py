#!/usr/bin/env python3
"""Week 4 plotter: 2D uncertainty Quality-Cost Pareto frontier + task-paired forest plot."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def _load_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_pareto_and_forest(in_dir: Path, out_prefix: Path, max_clouds_pts: int = 450) -> None:
    summary_rows = _load_csv(in_dir / "week4_config_summary.csv")
    paired_rows = _load_csv(in_dir / "week4_paired_tests.csv")
    npz_path = in_dir / "week4_bootstrap_draws.npz"
    if not summary_rows or not npz_path.exists():
        raise FileNotFoundError(f"Run analyze_week4_stats.py first; missing files in {in_dir}")

    npz = np.load(npz_path, allow_pickle=True)
    configs = [str(x) for x in npz["configs"]]
    boot_pass = npz["boot_pass"] * 100.0
    boot_cost = npz["boot_cost"]

    has_paired = len(paired_rows) > 0
    fig_w = 14.5 if has_paired else 8.2
    fig, axes = plt.subplots(
        1, 2 if has_paired else 1, figsize=(fig_w, 6.2), dpi=200,
        gridspec_kw={"width_ratios": [1.25, 1.0]} if has_paired else None,
    )
    ax_pareto = axes[0] if has_paired else axes

    cmap = plt.get_cmap("tab10")
    rng = np.random.default_rng(42)

    pareto_pts: list[tuple[float, float]] = []
    max_cost = 0.0

    for idx, row in enumerate(summary_rows):
        cfg = row["config_id"]
        color = cmap(idx % 10)
        p_val = float(row["pass_at_1"]) * 100.0
        p_lo = float(row["pass_ci_low"]) * 100.0
        p_hi = float(row["pass_ci_high"]) * 100.0
        c_val = float(row["mean_cost_usd"])
        c_lo = float(row["cost_ci_low"])
        c_hi = float(row["cost_ci_high"])
        p_prob = float(row["pareto_prob"]) * 100.0
        is_front = int(row["is_empirical_pareto"]) == 1
        max_cost = max(max_cost, c_hi)

        if is_front:
            pareto_pts.append((c_val, p_val))

        if cfg in configs:
            b_idx = configs.index(cfg)
            n_total_b = boot_pass.shape[1]
            sub = rng.choice(n_total_b, size=min(max_clouds_pts, n_total_b), replace=False)
            ax_pareto.scatter(
                boot_cost[b_idx, sub],
                boot_pass[b_idx, sub],
                s=10,
                color=color,
                alpha=0.05,
                edgecolors="none",
                zorder=1,
            )

        ax_pareto.errorbar(
            c_val,
            p_val,
            xerr=[[max(0.0, c_val - c_lo)], [max(0.0, c_hi - c_val)]],
            yerr=[[max(0.0, p_val - p_lo)], [max(0.0, p_hi - p_val)]],
            fmt="D" if is_front else "o",
            markersize=8 if is_front else 6.5,
            color=color,
            ecolor=color,
            elinewidth=1.6,
            capsize=3.5,
            markeredgecolor="black" if is_front else "white",
            markeredgewidth=1.1,
            label=f"{cfg} (P_front={p_prob:.0f}%)",
            zorder=4,
        )

        ax_pareto.annotate(
            f"{cfg}\n[P={p_prob:.0f}%]",
            xy=(c_val, p_val),
            xytext=(6, -12 if idx % 2 else 7),
            textcoords="offset points",
            fontsize=8,
            color="#1f2937",
            zorder=5,
        )

    if pareto_pts:
        pareto_pts.sort(key=lambda x: (x[0], -x[1]))
        xs = [pt[0] for pt in pareto_pts]
        ys = [pt[1] for pt in pareto_pts]
        xs_ext = xs + [max_cost * 1.08]
        ys_ext = ys + [ys[-1]]
        ax_pareto.step(
            xs_ext,
            ys_ext,
            where="post",
            linestyle="--",
            linewidth=1.8,
            color="#111827",
            alpha=0.8,
            label="Empirical Pareto Envelope",
            zorder=3,
        )

    x_grid = np.linspace(0.0, max_cost * 1.12, 100)
    for cps_ref in (0.20, 0.40, 0.80):
        y_ray = np.clip(100.0 * x_grid / cps_ref, 0.0, 105.0)
        ax_pareto.plot(
            x_grid, y_ray, linestyle=":", linewidth=0.9, color="#9ca3af", alpha=0.6, zorder=0
        )

    ax_pareto.set_title("Quality-Cost Pareto Frontier (95% Stratified BCa CI)", fontsize=11, pad=10)
    ax_pareto.set_xlabel("Mean Cost per Task (USD)", fontsize=10)
    ax_pareto.set_ylabel("Pass@1 Accuracy (%)", fontsize=10)
    ax_pareto.set_xlim(left=0.0, right=max_cost * 1.15 if max_cost > 0 else 1.0)
    ax_pareto.set_ylim(-2.0, 105.0)
    ax_pareto.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
    ax_pareto.legend(loc="lower right", fontsize=7.5, framealpha=0.92)

    if has_paired:
        ax_forest = axes[1]
        top_pairs: list[dict[str, Any]] = sorted(
            paired_rows, key=lambda r: abs(float(r["delta_pass_b_minus_a"])), reverse=True
        )[:10]
        top_pairs.reverse()

        y_pos = np.arange(len(top_pairs))
        ax_forest.axvline(0.0, color="#dc2626", linestyle="--", linewidth=1.2, alpha=0.8)

        for idx, r in enumerate(top_pairs):
            dp = float(r["delta_pass_b_minus_a"]) * 100.0
            lo = float(r["delta_pass_ci_low"]) * 100.0
            hi = float(r["delta_pass_ci_high"]) * 100.0
            p_holm = float(r["perm_pass_p_holm"])
            sig_color = "#059669" if (lo > 0.0 or hi < 0.0) else "#4b5563"

            ax_forest.errorbar(
                dp,
                idx,
                xerr=[[max(0.0, dp - lo)], [max(0.0, hi - dp)]],
                fmt="s",
                markersize=6,
                color=sig_color,
                ecolor=sig_color,
                elinewidth=1.8,
                capsize=3.5,
            )
            ax_forest.annotate(
                f"{dp:+.1f}% (p_Holm={p_holm:.3f})",
                xy=(dp, idx),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=7.8,
                color=sig_color,
            )

        labels = [f"{r['config_b']}\nvs {r['config_a']}" for r in top_pairs]
        ax_forest.set_yticks(y_pos)
        ax_forest.set_yticklabels(labels, fontsize=7.8)
        ax_forest.set_xlabel("Paired dPass@1: B minus A (%)", fontsize=10)
        ax_forest.set_title("Task-Paired Accuracy Differences (95% Paired CI)", fontsize=11, pad=10)
        ax_forest.grid(True, axis="x", linestyle="--", linewidth=0.5, alpha=0.4)

    fig.tight_layout()
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out_prefix}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out_prefix}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Pareto & Paired Forest figures to {out_prefix}.png and {out_prefix}.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot Week 4 Pareto Frontier & Paired Forest")
    parser.add_argument("--in-dir", type=Path, default=Path("./analysis_week4"))
    parser.add_argument(
        "--out-prefix", type=Path, default=Path("./analysis_week4/week4_pareto_and_paired")
    )
    args = parser.parse_args()
    plot_pareto_and_forest(args.in_dir, args.out_prefix)

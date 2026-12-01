#!/usr/bin/env python
"""
Generate high-DPI, 16:9 slide-optimized figures for the ECE 285 3-minute Beamer deck.

Re-run this script anytime (e.g., once Condition B finishes) to automatically refresh
``slides/figures/results_abc_slide.{png,pdf}`` and ``slides/figures/training_abc_slide.{png,pdf}``
from the latest JSON / JSONL logs.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.plot_training_curves import (
    REGIME_SPECS,
    compute_pareto_score,
    load_eval_json,
    load_run_dir,
    wilson_ci_from_pct,
)

ROOT = Path(__file__).resolve().parents[1]
SLIDES_FIG_DIR = ROOT / "slides" / "figures"

# UCSD-harmonized Okabe-Ito palette
NAVY = "#182B49"
BLUE = "#00629B"
GOLD = "#C69214"
VERMILION = "#D55E00"
GREEN = "#009E73"
GRAY = "#5A6570"


def make_results_abc_figure() -> None:
    """
    2-panel slide hero figure:
      (a) Paired N=200 benchmark comparison: Cond A (Pretrained) vs Cond C (Recovery DPPO),
          plus Cond B final N=200 automatically once available!
      (b) Paired eval trajectories over DPPO iterations (N=30/regime): Cond C vs Cond B
          highlighting monotonic HO Approach degradation in Cond B vs steady gains in Cond C.
    """
    cond_a = load_eval_json(ROOT / "results/exp_cond_a_baseline/eval_results.json")
    cond_c = load_run_dir(ROOT / "results/exp_cond_c_recovery")
    cond_b_dir = ROOT / "results/exp_cond_b_nominal"
    cond_b = load_run_dir(cond_b_dir) if cond_b_dir.exists() else None

    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 11.8,
            "axes.labelsize": 10.5,
            "legend.fontsize": 8.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, (ax_bar, ax_traj) = plt.subplots(
        1, 2, figsize=(13.2, 4.4), gridspec_kw={"width_ratios": [1.18, 1.0]}, constrained_layout=True
    )

    # ------------------------------------------------------------------
    # Panel (a): Paired Benchmark Bars (N=200, 95% Wilson CI)
    # ------------------------------------------------------------------
    bar_conditions = [
        ("Cond A: Pretrained", cond_a["metrics"], cond_a["n_per_regime"], BLUE),
    ]
    if cond_b is not None and cond_b["benchmark_is_final"] and cond_b["benchmark_metrics"] is not None:
        m_b = cond_b["benchmark_metrics"]
        n_b = int(round(float(m_b.get("eval_episodes_per_regime", 200))))
        bar_conditions.append(("Cond B: Nominal DPPO", m_b, n_b, GOLD))

    if cond_c["benchmark_metrics"] is not None:
        m_c = cond_c["benchmark_metrics"]
        n_c = int(round(float(m_c.get("eval_episodes_per_regime", 200))))
        bar_conditions.append(("Cond C: Recovery DPPO", m_c, n_c, VERMILION))

    n_regimes = len(REGIME_SPECS)
    n_conds = len(bar_conditions)
    x = np.arange(n_regimes, dtype=float)
    bar_w = 0.74 / max(1, n_conds)

    ax_bar.axvspan(2.5, n_regimes - 0.5, color="#FFF3E0", alpha=0.55, zorder=0)
    ax_bar.axvline(2.5, color="#888888", linestyle="--", linewidth=1.1, zorder=1)
    ax_bar.text(1.0, 107.0, "In-Distribution", ha="center", va="bottom", fontsize=9.2, color="#444444", fontstyle="italic")
    ax_bar.text(3.5, 107.0, "Disjoint Held-Out OOD", ha="center", va="bottom", fontsize=9.2, color="#A64B00", fontweight="bold")

    for idx, (lbl, m, n_ep, col) in enumerate(bar_conditions):
        offset = (idx - (n_conds - 1) / 2.0) * bar_w
        vals, lo_e, hi_e = [], [], []
        for key, _, _ in REGIME_SPECS:
            v = float(m[key])
            lo, hi = wilson_ci_from_pct(v, n_ep)
            vals.append(v)
            lo_e.append(max(0.0, v - lo))
            hi_e.append(max(0.0, hi - v))
        pareto = compute_pareto_score(m)
        bars = ax_bar.bar(
            x + offset,
            vals,
            width=bar_w * 0.90,
            color=col,
            edgecolor="#1D1D1D",
            linewidth=0.8,
            yerr=[lo_e, hi_e],
            capsize=3.5,
            error_kw={"elinewidth": 1.1, "ecolor": "#1D1D1D"},
            label=f"{lbl} (Pareto {pareto:.1f})",
            zorder=3,
        )
        for bar, v, hi in zip(bars, vals, hi_e):
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(104.0, v + hi + 1.0),
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.3 if n_conds == 2 else 7.4,
                fontweight="bold",
            )

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([disp for _, disp, _ in REGIME_SPECS])
    ax_bar.set_ylabel("Success Rate (%)")
    ax_bar.set_ylim(58, 113)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_bar.set_title("(a) Paired Benchmark (N=200/regime, 95% Wilson CI)", fontweight="bold", color=NAVY)
    ax_bar.legend(loc="lower left", frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel (b): Causal Divergence Over Training (Cond C vs Cond B)
    # ------------------------------------------------------------------
    ev_c = cond_c["eval_records"]
    it_c = [int(r["iteration"]) for r in ev_c]
    ho_app_c = [float(r["eval_ho_approach_success"]) for r in ev_c]
    pareto_c = [compute_pareto_score(r) for r in ev_c]

    ax_traj.plot(
        it_c,
        pareto_c,
        color=VERMILION,
        marker="D",
        ms=4.5,
        lw=2.2,
        label="Cond C (Recovery) — Pareto",
    )
    ax_traj.plot(
        it_c,
        ho_app_c,
        color=VERMILION,
        linestyle="--",
        marker="s",
        ms=4.2,
        lw=1.7,
        alpha=0.85,
        label="Cond C (Recovery) — HO App",
    )

    if cond_b is not None and cond_b["eval_records"]:
        ev_b = cond_b["eval_records"]
        it_b = [int(r["iteration"]) for r in ev_b]
        ho_app_b = [float(r["eval_ho_approach_success"]) for r in ev_b]
        pareto_b = [compute_pareto_score(r) for r in ev_b]
        max_it_b = max(it_b)
        b_tag = "Final" if cond_b["benchmark_is_final"] else f"iter 0–{max_it_b}"

        ax_traj.plot(
            it_b,
            pareto_b,
            color=BLUE,
            marker="o",
            ms=4.8,
            lw=2.2,
            label=f"Cond B (Nominal, {b_tag}) — Pareto",
        )
        ax_traj.plot(
            it_b,
            ho_app_b,
            color=BLUE,
            linestyle="--",
            marker="^",
            ms=4.8,
            lw=1.8,
            alpha=0.85,
            label=f"Cond B (Nominal, {b_tag}) — HO App",
        )
        # Annotate Cond B HO App monotonic drop at latest eval (placed in clean lower-left space)
        ax_traj.annotate(
            f"Cond B HO App:\n{ho_app_b[0]:.0f}% → {ho_app_b[-1]:.1f}%",
            xy=(it_b[-1], ho_app_b[-1]),
            xytext=(3.0, 61.5),
            fontsize=8.4,
            fontweight="bold",
            color=BLUE,
            arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.3, "connectionstyle": "arc3,rad=0.12"},
            bbox={"boxstyle": "round,pad=0.28", "fc": "#EEF5FA", "ec": BLUE, "lw": 0.9},
        )

    # Annotate best Cond C Pareto
    best_idx = int(np.argmax(pareto_c))
    ax_traj.scatter(
        [it_c[best_idx]],
        [pareto_c[best_idx]],
        color=GOLD,
        edgecolor="#111111",
        marker="*",
        s=155,
        zorder=6,
    )
    ax_traj.annotate(
        f"Best Cond C (iter {it_c[best_idx]}: {pareto_c[best_idx]:.1f})",
        xy=(it_c[best_idx], pareto_c[best_idx]),
        xytext=(34.0, 99.8),
        fontsize=8.4,
        fontweight="bold",
        color=VERMILION,
        arrowprops={"arrowstyle": "->", "color": VERMILION, "lw": 1.3},
        bbox={"boxstyle": "round,pad=0.28", "fc": "#FFF5EE", "ec": VERMILION, "lw": 0.9},
    )

    ax_traj.set_xlabel("DPPO Iteration")
    ax_traj.set_ylabel("Eval Success / Pareto Score (%)")
    ax_traj.set_ylim(58, 104)
    ax_traj.set_xlim(-3, 104)
    ax_traj.grid(True, linestyle="--", alpha=0.32)
    ax_traj.set_title("(b) Causal Separation: Recovery vs. Nominal DPPO (N=30)", fontweight="bold", color=NAVY)
    ax_traj.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.0)

    SLIDES_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(SLIDES_FIG_DIR / "results_abc_slide.png", dpi=300, bbox_inches="tight")
    fig.savefig(SLIDES_FIG_DIR / "results_abc_slide.pdf", bbox_inches="tight")
    plt.close(fig)


def copy_supporting_figures() -> None:
    """Copy existing baseline disturbance analysis figure into slides/figures/ for self-containment."""
    SLIDES_FIG_DIR.mkdir(parents=True, exist_ok=True)
    src_candidates = [
        ROOT / "results/results/phase_disturbance_analysis.png",
        ROOT / "results/results/phase_disturbance_analysis.pdf",
        ROOT / "results/figures/training_curves.png",
        ROOT / "results/figures/training_curves.pdf",
    ]
    for src in src_candidates:
        if src.exists():
            shutil.copy2(src, SLIDES_FIG_DIR / src.name)


def main() -> None:
    make_results_abc_figure()
    copy_supporting_figures()
    print(f"Refreshed slide figures in: {SLIDES_FIG_DIR}")


if __name__ == "__main__":
    main()

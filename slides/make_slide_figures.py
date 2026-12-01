#!/usr/bin/env python
"""
Generate clean, single-focus, big-font figures for the ECE 285 Beamer presentation:
  1. slide_cond_a_vs_c.{png,pdf}      — Paired N=200 benchmark (Cond A, Cond B, Cond C)
  2. slide_cond_b_vs_c.{png,pdf}      — Causal trajectory over iters 0..100 (Cond B vs Cond C)
  3. slide_heatmap_approaching.{png,pdf} — Separate 2D Approaching recovery heatmap (Cond A vs C + Δ)
  4. slide_heatmap_pre_grasp.{png,pdf}   — Separate 2D Pre-Grasp recovery heatmap (Cond A vs C + Δ)
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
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

NAVY = "#182B49"
BLUE = "#00629B"
GOLD = "#C69214"
VERMILION = "#D55E00"
GREEN = "#008562"


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 12.0,
            "axes.titlesize": 13.0,
            "axes.labelsize": 11.8,
            "xtick.labelsize": 11.0,
            "ytick.labelsize": 10.8,
            "legend.fontsize": 10.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def make_cond_a_vs_c_figure() -> None:
    """Single-focus grouped bar chart across all completed N=200 conditions."""
    _set_style()
    cond_a = load_eval_json(ROOT / "results/exp_cond_a_baseline/eval_results.json")
    cond_c = load_run_dir(ROOT / "results/exp_cond_c_recovery")
    cond_b_dir = ROOT / "results/exp_cond_b_nominal"
    cond_b = load_run_dir(cond_b_dir) if cond_b_dir.exists() else None

    bar_conditions = [
        ("Cond A: Pretrained BC", cond_a["metrics"], cond_a["n_per_regime"], BLUE),
    ]
    if cond_b is not None and cond_b["benchmark_is_final"] and cond_b["benchmark_metrics"] is not None:
        m_b = cond_b["benchmark_metrics"]
        n_b = int(round(float(m_b.get("eval_episodes_per_regime", 200))))
        bar_conditions.append(("Cond B: Nominal DPPO", m_b, n_b, GOLD))

    m_c = cond_c["benchmark_metrics"]
    assert m_c is not None
    n_c = int(round(float(m_c.get("eval_episodes_per_regime", 200))))
    bar_conditions.append(("Cond C: Recovery DPPO (Ours)", m_c, n_c, VERMILION))

    fig, ax = plt.subplots(figsize=(10.8, 4.5), constrained_layout=True)

    n_regimes = len(REGIME_SPECS)
    n_conds = len(bar_conditions)
    x = np.arange(n_regimes, dtype=float)
    bar_w = (0.78 if n_conds >= 3 else 0.72) / n_conds

    ax.axvspan(2.5, n_regimes - 0.5, color="#FFF3E0", alpha=0.60, zorder=0)
    ax.axvline(2.5, color="#777777", linestyle="--", linewidth=1.2, zorder=1)
    ax.text(1.0, 108.5, "In-Distribution", ha="center", va="bottom", fontsize=11.0, color="#444444", fontstyle="italic")
    ax.text(3.5, 108.5, "Disjoint Held-Out OOD", ha="center", va="bottom", fontsize=11.0, color="#A64B00", fontweight="bold")

    vals_by_label = {}
    hi_by_label = {}
    for idx, (lbl, m, n_ep, col) in enumerate(bar_conditions):
        offset = (idx - (n_conds - 1) / 2.0) * bar_w
        vals, lo_e, hi_e = [], [], []
        for key, _, _ in REGIME_SPECS:
            v = float(m[key])
            lo, hi = wilson_ci_from_pct(v, n_ep)
            vals.append(v)
            lo_e.append(max(0.0, v - lo))
            hi_e.append(max(0.0, hi - v))
        vals_by_label[lbl] = vals
        hi_by_label[lbl] = hi_e
        pareto = compute_pareto_score(m)
        bars = ax.bar(
            x + offset,
            vals,
            width=bar_w * 0.90,
            color=col,
            edgecolor="#1D1D1D",
            linewidth=0.85,
            yerr=[lo_e, hi_e],
            capsize=3.6,
            error_kw={"elinewidth": 1.15, "ecolor": "#1D1D1D"},
            label=f"{lbl}  (Pareto {pareto:.1f})",
            zorder=3,
        )
        for bar, v, hi in zip(bars, vals, hi_e):
            txt = f"{v:.1f}" if n_conds >= 3 else f"{v:.1f}%"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(104.2, v + hi + 1.0),
                txt,
                ha="center",
                va="bottom",
                fontsize=8.9 if n_conds >= 3 else 10.0,
                fontweight="bold",
                color="#1E293B",
            )

    a_vals = vals_by_label["Cond A: Pretrained BC"]
    c_vals = vals_by_label["Cond C: Recovery DPPO (Ours)"]
    c_hi = hi_by_label["Cond C: Recovery DPPO (Ours)"]
    c_offset = (n_conds - 1 - (n_conds - 1) / 2.0) * bar_w
    for r_idx in (3, 4):
        delta = c_vals[r_idx] - a_vals[r_idx]
        y_top = c_vals[r_idx] + c_hi[r_idx] + 5.6
        ax.text(
            x[r_idx] + c_offset,
            min(105.0, y_top) if r_idx == 3 else 104.2,
            f"+{delta:.1f} pp",
            ha="center",
            va="bottom",
            fontsize=9.8,
            fontweight="bold",
            color=GREEN,
            bbox={"boxstyle": "round,pad=0.20", "fc": "#EBF8F3", "ec": GREEN, "lw": 1.0},
            zorder=5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(["Nominal", "Train\nApproach", "Train\nPre-Grasp", "Held-Out\nApproach", "Held-Out\nPre-Grasp"])
    ax.set_ylabel("Task Success Rate (%)")
    ax.set_ylim(58, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.legend(loc="lower left", frameon=True, framealpha=0.95)

    SLIDES_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(SLIDES_FIG_DIR / "slide_cond_a_vs_c.png", dpi=300, bbox_inches="tight")
    fig.savefig(SLIDES_FIG_DIR / "slide_cond_a_vs_c.pdf", bbox_inches="tight")
    plt.close(fig)


def make_cond_b_vs_c_figure() -> None:
    """Single-focus causal trajectory plot: Cond C (Recovery) vs Cond B (Nominal-Only), iters 0..100."""
    _set_style()
    cond_c = load_run_dir(ROOT / "results/exp_cond_c_recovery")
    cond_b = load_run_dir(ROOT / "results/exp_cond_b_nominal")

    ev_c = cond_c["eval_records"]
    it_c = [int(r["iteration"]) for r in ev_c]
    pareto_c = [compute_pareto_score(r) for r in ev_c]
    ho_app_c = [float(r["eval_ho_approach_success"]) for r in ev_c]

    ev_b = cond_b["eval_records"]
    it_b = [int(r["iteration"]) for r in ev_b]
    pareto_b = [compute_pareto_score(r) for r in ev_b]
    ho_app_b = [float(r["eval_ho_approach_success"]) for r in ev_b]

    fig, ax = plt.subplots(figsize=(10.2, 4.4), constrained_layout=True)

    common_iters = sorted(set(it_c) & set(it_b))
    c_map = dict(zip(it_c, pareto_c))
    b_map = dict(zip(it_b, pareto_b))
    if common_iters:
        ax.fill_between(
            common_iters,
            [b_map[i] for i in common_iters],
            [c_map[i] for i in common_iters],
            color=VERMILION,
            alpha=0.10,
            zorder=1,
        )

    ax.plot(it_c, pareto_c, color=VERMILION, marker="D", ms=6.0, lw=2.6, label="Cond C (Recovery DPPO) — Pareto Score", zorder=4)
    ax.plot(it_b, pareto_b, color=BLUE, marker="o", ms=6.0, lw=2.6, label="Cond B (Nominal-Only DPPO) — Pareto Score", zorder=4)

    ax.plot(it_c, ho_app_c, color=VERMILION, linestyle="--", marker="s", ms=5.0, lw=1.8, alpha=0.82, label="Cond C — Held-Out Approach", zorder=3)
    ax.plot(it_b, ho_app_b, color=BLUE, linestyle="--", marker="^", ms=5.5, lw=1.8, alpha=0.82, label="Cond B — Held-Out Approach", zorder=3)

    best_idx = int(np.argmax(pareto_c))
    ax.scatter([it_c[best_idx]], [pareto_c[best_idx]], color=GOLD, edgecolor="#111111", marker="*", s=210, zorder=6)
    ax.annotate(
        f"Cond C peak: {pareto_c[best_idx]:.1f}",
        xy=(it_c[best_idx], pareto_c[best_idx]),
        xytext=(56.0, 100.2),
        fontsize=10.2,
        fontweight="bold",
        color=VERMILION,
        arrowprops={"arrowstyle": "->", "color": VERMILION, "lw": 1.4},
        bbox={"boxstyle": "round,pad=0.25", "fc": "#FFF5EE", "ec": VERMILION, "lw": 0.9},
    )

    # Point cleanly to Cond B iter 90 HO App trough (no crossing lines!)
    target_i = 90 if 90 in it_b else it_b[-1]
    target_y = dict(zip(it_b, ho_app_b))[target_i]
    ax.annotate(
        "Cond B stuck at baseline\n(Final N=200 Pareto: 89.5 vs 94.9)",
        xy=(target_i, target_y),
        xytext=(54.0, 57.5),
        fontsize=9.6,
        fontweight="bold",
        color=BLUE,
        arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.4, "connectionstyle": "arc3,rad=0.10"},
        bbox={"boxstyle": "round,pad=0.26", "fc": "#EEF5FA", "ec": BLUE, "lw": 0.9},
    )

    ax.set_xlabel("DPPO Fine-Tuning Iteration")
    ax.set_ylabel("Paired Eval Success / Pareto Score (%)")
    ax.set_ylim(54, 104)
    ax.set_xlim(-3, 104)
    ax.grid(True, linestyle="--", alpha=0.32)
    ax.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=8.8)

    SLIDES_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(SLIDES_FIG_DIR / "slide_cond_b_vs_c.png", dpi=300, bbox_inches="tight")
    fig.savefig(SLIDES_FIG_DIR / "slide_cond_b_vs_c.pdf", bbox_inches="tight")
    plt.close(fig)


def _render_clean_slide_heatmap(
    json_path: Path,
    phase_title: str,
    train_box: Tuple[float, float],
    ho_box: Tuple[float, float],
    out_stem: str,
) -> None:
    """Render a slide-optimized, zero-overlap 3-panel heatmap for ONE phase from saved JSON."""
    if not json_path.exists():
        return
    with open(json_path, "r") as f:
        data_by_label: Dict[str, Dict[str, Any]] = json.load(f)

    labels = list(data_by_label.keys())
    if len(labels) < 2:
        return
    lbl_a, lbl_c = labels[0], labels[1]
    disp_names = {lbl_a: "Cond A: Pretrained BC", lbl_c: "Cond C: Recovery DPPO"}

    first = data_by_label[lbl_a]
    xs_cm = np.array(first["xs_m"]) * 100.0
    ys_cm = np.array(first["ys_m"]) * 100.0
    dx_step = float(xs_cm[1] - xs_cm[0]) if len(xs_cm) > 1 else 2.0
    dy_step = float(ys_cm[1] - ys_cm[0]) if len(ys_cm) > 1 else 2.0
    extent = [
        xs_cm[0] - dx_step / 2.0,
        xs_cm[-1] + dx_step / 2.0,
        ys_cm[0] - dy_step / 2.0,
        ys_cm[-1] + dy_step / 2.0,
    ]
    tx, ty = train_box[0] * 100.0, train_box[1] * 100.0
    hx, hy = ho_box[0] * 100.0, ho_box[1] * 100.0

    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 9.8,
            "axes.spines.top": True,
            "axes.spines.right": True,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.35), constrained_layout=True)

    def _draw_boxes(ax: Any) -> Tuple[Any, Any]:
        r_tr = patches.Rectangle(
            (-tx, -ty),
            2 * tx,
            2 * ty,
            linewidth=2.1,
            edgecolor="#00629B",
            facecolor="none",
            linestyle="--",
            zorder=4,
        )
        r_ho = patches.Rectangle(
            (-hx, -hy),
            2 * hx,
            2 * hy,
            linewidth=1.6,
            edgecolor="#182B49",
            facecolor="none",
            linestyle=":",
            alpha=0.65,
            zorder=4,
        )
        ax.add_patch(r_tr)
        ax.add_patch(r_ho)
        return r_tr, r_ho

    im_main = None
    legend_handles = None
    for idx, lbl in enumerate((lbl_a, lbl_c)):
        ax = axes[idx]
        d = data_by_label[lbl]
        grid = np.array(d["success_rate_grid"], dtype=float)
        im_main = ax.imshow(
            grid,
            origin="lower",
            extent=extent,
            cmap="RdYlGn",
            vmin=0.0,
            vmax=100.0,
            aspect="auto",
            interpolation="nearest",
        )
        for iy, y_val in enumerate(ys_cm):
            for ix, x_val in enumerate(xs_cm):
                val = grid[iy, ix]
                txt_col = "white" if (val < 30.0 or val > 85.0) else "#111111"
                ax.text(
                    x_val,
                    y_val,
                    f"{val:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=9.8,
                    fontweight="bold",
                    color=txt_col,
                    zorder=5,
                )
        handles = _draw_boxes(ax)
        if legend_handles is None:
            legend_handles = handles
        ax.set_xticks(xs_cm)
        ax.set_yticks(ys_cm)
        ax.set_xticklabels([f"{v:+.0f}" if abs(v - round(v)) < 1e-6 else f"{v:+.1f}" for v in xs_cm])
        ax.set_yticklabels([f"{v:+.0f}" if abs(v - round(v)) < 1e-6 else f"{v:+.1f}" for v in ys_cm])
        ax.set_xlabel("Disturbance ΔX (cm)")
        if idx == 0:
            ax.set_ylabel("Disturbance ΔY (cm)")
        ax.set_title(
            f"{disp_names[lbl]}\nMean Recovery: {d['overall_success_rate']:.1f}%",
            fontweight="bold",
            color=NAVY,
        )

    assert im_main is not None
    cbar0 = fig.colorbar(im_main, ax=axes[:2], fraction=0.025, pad=0.02)
    cbar0.set_label("Recovery Success (%)")

    # Panel 3: Gain (Cond C - Cond A)
    ax_d = axes[2]
    g0 = np.array(data_by_label[lbl_a]["success_rate_grid"], dtype=float)
    g1 = np.array(data_by_label[lbl_c]["success_rate_grid"], dtype=float)
    diff = g1 - g0
    im_d = ax_d.imshow(
        diff,
        origin="lower",
        extent=extent,
        cmap="RdBu",
        vmin=-50.0,
        vmax=50.0,
        aspect="auto",
        interpolation="nearest",
    )
    for iy, y_val in enumerate(ys_cm):
        for ix, x_val in enumerate(xs_cm):
            val = diff[iy, ix]
            txt_col = "white" if abs(val) >= 30.0 else "#111111"
            sign_str = f"{val:+.0f}" if abs(val) > 0.5 else "0"
            ax_d.text(
                x_val,
                y_val,
                sign_str,
                ha="center",
                va="center",
                fontsize=9.8,
                fontweight="bold",
                color=txt_col,
                zorder=5,
            )
    _draw_boxes(ax_d)
    ax_d.set_xticks(xs_cm)
    ax_d.set_yticks(ys_cm)
    ax_d.set_xticklabels([f"{v:+.0f}" if abs(v - round(v)) < 1e-6 else f"{v:+.1f}" for v in xs_cm])
    ax_d.set_yticklabels([f"{v:+.0f}" if abs(v - round(v)) < 1e-6 else f"{v:+.1f}" for v in ys_cm])
    ax_d.set_xlabel("Disturbance ΔX (cm)")
    mean_diff = data_by_label[lbl_c]["overall_success_rate"] - data_by_label[lbl_a]["overall_success_rate"]
    ax_d.set_title(
        f"Gain: Cond C − Cond A\nMean Δ: {mean_diff:+.1f} pp",
        fontweight="bold",
        color=GREEN,
    )
    cbar1 = fig.colorbar(im_d, ax=ax_d, fraction=0.048, pad=0.03)
    cbar1.set_label("Gain (pp)")

    # Shared figure-level legend ABOVE panels — zero overlap on any grid cell!
    assert legend_handles is not None
    fig.legend(
        handles=list(legend_handles),
        labels=[
            f"RL Train Box (±{tx:g} × ±{ty:g} cm)",
            f"Held-Out Shell (±{hx:g} × ±{hy:g} cm)",
        ],
        loc="upper center",
        ncol=2,
        frameon=True,
        framealpha=0.95,
        fontsize=9.8,
        bbox_to_anchor=(0.48, 1.07),
    )

    SLIDES_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(SLIDES_FIG_DIR / f"{out_stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(SLIDES_FIG_DIR / f"{out_stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def copy_supporting_figures() -> None:
    SLIDES_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for src in (
        ROOT / "results/results/phase_disturbance_analysis.png",
        ROOT / "results/results/heatmaps/failure_heatmap_yaw_0deg.png",
    ):
        if src.exists():
            shutil.copy2(src, SLIDES_FIG_DIR / src.name)


def main() -> None:
    make_cond_a_vs_c_figure()
    make_cond_b_vs_c_figure()
    _render_clean_slide_heatmap(
        json_path=ROOT / "results/heatmaps_phase_cond_c/heatmap_approach_results.json",
        phase_title="Approaching",
        train_box=(0.04, 0.04),
        ho_box=(0.06, 0.06),
        out_stem="slide_heatmap_approaching",
    )
    _render_clean_slide_heatmap(
        json_path=ROOT / "results/heatmaps_phase_cond_c/heatmap_pre_grasp_results.json",
        phase_title="Pre-Grasp",
        train_box=(0.03, 0.02),
        ho_box=(0.05, 0.03),
        out_stem="slide_heatmap_pre_grasp",
    )
    copy_supporting_figures()
    print(f"Generated all clean slide figures in: {SLIDES_FIG_DIR}")


if __name__ == "__main__":
    main()

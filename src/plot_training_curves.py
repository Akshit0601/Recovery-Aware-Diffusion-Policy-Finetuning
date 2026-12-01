#!/usr/bin/env python
"""
Training Dynamics & Paired Benchmark Plotting Suite.

Reads ``metrics.jsonl`` from one or more DPPO training runs and optional
baseline ``eval_results.json`` (Condition A) to render publication-ready figures:

  1. ``training_curves.{png,pdf}``:
       (a) Paired evaluation success across DPPO iterations (Nominal, HO Approach,
           HO Pre-Grasp, and Pareto selection score) with baseline reference lines.
       (b) Rolling-window training rollout success by regime.
       (c) PPO optimization & KL anchor diagnostics (KL loss, clip fraction,
           critic loss, and warm-up shading).
  2. ``benchmark_comparison.{png,pdf}``:
       Grouped bar chart across all 5 evaluation regimes (Nominal, Train App,
       Train Pre, HO App, HO Pre) with 95% Wilson score confidence intervals.
  3. ``grasp_timing_comparison.{png,pdf}`` (enabled by default):
       Mean grasp step and bimodal re-grasp rate (P(t_grasp > 60)) across regimes.

Also saves ``benchmark_summary.json`` and prints a concise Markdown summary table.

Example usage:
    python -m src.plot_training_curves \\
        --baseline-json results/exp_cond_a_baseline/eval_results.json \\
        --runs "Cond C: Recovery DPPO=results/exp_cond_c_recovery" \\
        --output-dir results/figures
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REGIME_SPECS: List[Tuple[str, str, str]] = [
    ("eval_nominal_success", "Nominal", "nominal"),
    ("eval_train_approach_success", "Train App", "train_approach"),
    ("eval_train_pre_grasp_success", "Train Pre", "train_pre_grasp"),
    ("eval_ho_approach_success", "HO App", "ho_approach"),
    ("eval_ho_pre_grasp_success", "HO Pre", "ho_pre_grasp"),
]

OKABE_ITO = [
    "#0072B2",  # blue
    "#D55E00",  # vermilion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#333333",  # dark gray
]


def wilson_ci_from_pct(rate_pct: float, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Compute 95% Wilson score CI (in percent) from a percentage rate and sample size."""
    if n <= 0 or math.isnan(rate_pct):
        return (0.0, 0.0)
    p = max(0.0, min(1.0, float(rate_pct) / 100.0))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return (max(0.0, center - half) * 100.0, min(1.0, center + half) * 100.0)


def compute_pareto_score(metrics: Dict[str, Any]) -> float:
    """Compute the 0.4*Nominal + 0.3*HO_App + 0.3*HO_Pre selection score."""
    nom = float(metrics.get("eval_nominal_success", 0.0))
    ho_app = float(metrics.get("eval_ho_approach_success", 0.0))
    ho_pre = float(metrics.get("eval_ho_pre_grasp_success", 0.0))
    return 0.4 * nom + 0.3 * ho_app + 0.3 * ho_pre


def rolling_mean(values: List[Optional[float]], window: int = 5) -> np.ndarray:
    """Compute trailing rolling mean ignoring NaN/None entries."""
    arr = np.array([np.nan if v is None else float(v) for v in values], dtype=float)
    out = np.full_like(arr, np.nan)
    w = max(1, int(window))
    for i in range(len(arr)):
        chunk = arr[max(0, i - w + 1) : i + 1]
        valid = chunk[~np.isnan(chunk)]
        if valid.size > 0:
            out[i] = float(np.mean(valid))
    return out


def parse_run_specs(specs: List[str]) -> List[Tuple[str, Path]]:
    """Parse ``LABEL=DIR`` CLI arguments."""
    runs: List[Tuple[str, Path]] = []
    for spec in specs:
        if "=" in spec:
            label, path_str = spec.split("=", 1)
            runs.append((label.strip(), Path(path_str.strip())))
        else:
            p = Path(spec.strip())
            runs.append((p.name, p))
    return runs


def load_eval_json(path: Path) -> Dict[str, Any]:
    """Load an ``eval_results.json`` file produced by ``src/train_dppo.py --eval-only``."""
    with open(path, "r") as f:
        data = json.load(f)
    metrics = data.get("metrics", data)
    return {
        "source": str(path),
        "metrics": metrics,
        "n_per_regime": int(round(float(metrics.get("eval_episodes_per_regime", 200)))),
        "pareto_score": compute_pareto_score(metrics),
    }


def load_run_dir(run_dir: Path) -> Dict[str, Any]:
    """
    Parse ``metrics.jsonl`` (and optional ``eval_results.json``) from a DPPO run directory.

    Gracefully handles both completed runs (with ``iteration == "final"``) and
    in-progress runs (using the latest intermediate eval as a fallback summary).
    """
    metrics_path = run_dir / "metrics.jsonl"
    eval_records: List[Dict[str, Any]] = []
    train_records: List[Dict[str, Any]] = []
    final_eval: Optional[Dict[str, Any]] = None

    if metrics_path.exists():
        with open(metrics_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                it = rec.get("iteration")
                if it == "final":
                    final_eval = rec
                elif isinstance(it, (int, float)):
                    it_int = int(it)
                    rec["iteration"] = it_int
                    if "eval_nominal_success" in rec:
                        eval_records.append(rec)
                    if it_int >= 1 and (
                        "actor_loss" in rec or "nominal_success_rate" in rec
                    ):
                        train_records.append(rec)

    eval_records.sort(key=lambda r: int(r["iteration"]))
    train_records.sort(key=lambda r: int(r["iteration"]))

    # Determine canonical final benchmark metrics (prefer final jsonl -> eval_results.json -> best eval)
    benchmark_metrics: Optional[Dict[str, Any]] = None
    benchmark_is_final = False
    eval_json_path = run_dir / "eval_results.json"

    if final_eval is not None:
        benchmark_metrics = final_eval
        benchmark_is_final = True
    elif eval_json_path.exists():
        benchmark_metrics = load_eval_json(eval_json_path)["metrics"]
        benchmark_is_final = True
    elif eval_records:
        # In-progress fallback: pick highest Pareto intermediate eval
        benchmark_metrics = max(eval_records, key=compute_pareto_score)
        benchmark_is_final = False

    return {
        "run_dir": str(run_dir),
        "eval_records": eval_records,
        "train_records": train_records,
        "final_eval": final_eval,
        "benchmark_metrics": benchmark_metrics,
        "benchmark_is_final": benchmark_is_final,
    }


def plot_training_curves(
    runs_data: Dict[str, Dict[str, Any]],
    baseline: Optional[Dict[str, Any]],
    output_dir: Path,
    rolling_window: int = 5,
) -> Tuple[Path, Path]:
    """Render 3-panel training progression & diagnostics figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), constrained_layout=True)
    ax_eval, ax_roll, ax_diag = axes

    line_styles = ["-", "--", "-.", ":"]
    run_items = list(runs_data.items())
    single_run = len(run_items) == 1

    # ------------------------------------------------------------------
    # Panel (a): Paired Evaluation Progression
    # ------------------------------------------------------------------
    if baseline is not None:
        bm = baseline["metrics"]
        b_pareto = compute_pareto_score(bm)
        ax_eval.axhline(
            bm["eval_nominal_success"],
            color="#0072B2",
            linestyle=":",
            linewidth=1.1,
            alpha=0.55,
            label="Cond A Nominal" if single_run else None,
        )
        ax_eval.axhline(
            bm["eval_ho_approach_success"],
            color="#D55E00",
            linestyle=":",
            linewidth=1.1,
            alpha=0.55,
            label="Cond A HO App" if single_run else None,
        )
        ax_eval.axhline(
            bm["eval_ho_pre_grasp_success"],
            color="#009E73",
            linestyle=":",
            linewidth=1.1,
            alpha=0.55,
            label="Cond A HO Pre" if single_run else None,
        )
        ax_eval.axhline(
            b_pareto,
            color="#333333",
            linestyle=":",
            linewidth=1.2,
            alpha=0.65,
            label=f"Cond A Pareto ({b_pareto:.1f})",
        )

    for idx, (label, data) in enumerate(run_items):
        ev = data["eval_records"]
        if not ev:
            continue
        iters = [int(r["iteration"]) for r in ev]
        nom = [float(r["eval_nominal_success"]) for r in ev]
        ho_app = [float(r["eval_ho_approach_success"]) for r in ev]
        ho_pre = [float(r["eval_ho_pre_grasp_success"]) for r in ev]
        pareto = [compute_pareto_score(r) for r in ev]
        ls = line_styles[idx % len(line_styles)]

        if single_run:
            ax_eval.plot(iters, nom, color="#0072B2", marker="o", ms=4.5, lw=1.8, label="Nominal")
            ax_eval.plot(iters, ho_app, color="#D55E00", marker="s", ms=4.5, lw=1.8, label="HO Approach")
            ax_eval.plot(iters, ho_pre, color="#009E73", marker="^", ms=4.8, lw=1.8, label="HO Pre-Grasp")
            ax_eval.plot(
                iters,
                pareto,
                color="#222222",
                marker="D",
                ms=4.5,
                lw=2.1,
                label="Pareto Score",
            )
            best_i = int(np.argmax(pareto))
            ax_eval.scatter(
                [iters[best_i]],
                [pareto[best_i]],
                color="#E69F00",
                edgecolor="#111111",
                marker="*",
                s=150,
                zorder=6,
                label=f"Best (iter {iters[best_i]}: {pareto[best_i]:.1f})",
            )
        else:
            col = OKABE_ITO[idx % len(OKABE_ITO)]
            ax_eval.plot(
                iters, pareto, color=col, linestyle=ls, marker="o", ms=4, lw=2.0, label=f"{label} Pareto"
            )
            ax_eval.plot(
                iters, ho_pre, color=col, linestyle=ls, alpha=0.45, lw=1.2, label=f"{label} HO Pre"
            )

    ax_eval.set_xlabel("DPPO Iteration")
    ax_eval.set_ylabel("Success Rate / Score (%)")
    ax_eval.set_ylim(55, 104)
    ax_eval.grid(True, linestyle="--", alpha=0.3)
    ax_eval.set_title("(a) Paired Eval Progression (N=30/regime)")
    ax_eval.legend(loc="lower right", frameon=True, framealpha=0.88, ncol=2 if single_run else 1)

    # ------------------------------------------------------------------
    # Panel (b): Rolling Training Rollout Success
    # ------------------------------------------------------------------
    for idx, (label, data) in enumerate(run_items):
        tr = data["train_records"]
        if not tr:
            continue
        iters = [int(r["iteration"]) for r in tr]
        ls = line_styles[idx % len(line_styles)]
        prefix = "" if single_run else f"{label} "

        for key, disp, col in [
            ("nominal_success_rate", "Nominal", "#0072B2"),
            ("approach_success_rate", "Train App", "#D55E00"),
            ("pre_grasp_success_rate", "Train Pre", "#009E73"),
        ]:
            raw = [r.get(key) for r in tr]
            if all(v is None for v in raw):
                continue
            sm = rolling_mean(raw, window=rolling_window)
            if single_run:
                ax_roll.plot(
                    iters,
                    [np.nan if v is None else float(v) for v in raw],
                    color=col,
                    alpha=0.20,
                    lw=0.9,
                )
            ax_roll.plot(
                iters,
                sm,
                color=col if single_run else OKABE_ITO[idx % len(OKABE_ITO)],
                linestyle=ls if not single_run else "-",
                lw=1.9,
                label=f"{prefix}{disp} ({rolling_window}-it avg)",
            )

    ax_roll.set_xlabel("DPPO Iteration")
    ax_roll.set_ylabel("Training Rollout Success (%)")
    ax_roll.set_ylim(45, 104)
    ax_roll.grid(True, linestyle="--", alpha=0.3)
    ax_roll.set_title(f"(b) On-Policy Rollouts ({rolling_window}-Iter Rolling Mean)")
    ax_roll.legend(loc="lower right", frameon=True, framealpha=0.88)

    # ------------------------------------------------------------------
    # Panel (c): PPO & KL Anchor Diagnostics
    # ------------------------------------------------------------------
    ax_diag_r = ax_diag.twinx()
    ax_diag_r.spines["top"].set_visible(False)

    warmup_end = 0
    for idx, (label, data) in enumerate(run_items):
        tr = data["train_records"]
        if not tr:
            continue
        iters = [int(r["iteration"]) for r in tr]
        kl = [float(r.get("kl_loss", 0.0)) for r in tr]
        clip = [float(r.get("clip_fraction", 0.0)) for r in tr]
        critic = [float(r.get("critic_loss", 0.0)) for r in tr]
        warmup_iters = [int(r["iteration"]) for r in tr if float(r.get("epochs_run", 1.0)) == 0.0]
        if warmup_iters:
            warmup_end = max(warmup_end, max(warmup_iters))

        ls = line_styles[idx % len(line_styles)]
        prefix = "" if single_run else f"{label} "

        ax_diag.plot(
            iters, kl, color="#0072B2", linestyle=ls, lw=1.9, label=f"{prefix}KL Anchor Loss"
        )
        ax_diag_r.plot(
            iters, clip, color="#D55E00", linestyle=ls, lw=1.6, alpha=0.9, label=f"{prefix}Clip Frac"
        )
        ax_diag_r.plot(
            iters,
            critic,
            color="#009E73",
            linestyle="--" if single_run else ls,
            lw=1.5,
            alpha=0.85,
            label=f"{prefix}Critic Loss",
        )

    if warmup_end > 0:
        ax_diag.axvspan(
            0.5,
            warmup_end + 0.5,
            color="#CCCCCC",
            alpha=0.35,
            label=f"Critic Warmup (1–{warmup_end})",
        )

    ax_diag.set_xlabel("DPPO Iteration")
    ax_diag.set_ylabel("KL Anchor Loss", color="#0072B2")
    ax_diag_r.set_ylabel("Clip Fraction / Critic Loss", color="#D55E00")
    ax_diag.tick_params(axis="y", colors="#0072B2")
    ax_diag_r.tick_params(axis="y", colors="#D55E00")
    ax_diag.grid(True, linestyle="--", alpha=0.3)
    ax_diag.set_title("(c) PPO & KL Anchor Diagnostics")

    h1, l1 = ax_diag.get_legend_handles_labels()
    h2, l2 = ax_diag_r.get_legend_handles_labels()
    ax_diag.legend(h1 + h2, l1 + l2, loc="center right", frameon=True, framealpha=0.88)

    png_path = output_dir / "training_curves.png"
    pdf_path = output_dir / "training_curves.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def plot_benchmark_comparison(
    conditions: List[Tuple[str, Dict[str, Any], int, bool]],
    output_dir: Path,
) -> Tuple[Path, Path]:
    """
    Render grouped bar chart across the 5 paired evaluation regimes with 95% Wilson CIs.

    Args:
        conditions: list of ``(label, metrics_dict, n_per_regime, is_final)``.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "legend.fontsize": 9.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    n_regimes = len(REGIME_SPECS)
    n_conds = len(conditions)
    x = np.arange(n_regimes, dtype=float)
    total_width = 0.76
    bar_w = total_width / max(1, n_conds)

    fig, ax = plt.subplots(figsize=(10.5, 4.8), constrained_layout=True)

    # Shaded background for Held-Out OOD regimes
    ax.axvspan(2.5, n_regimes - 0.5, color="#FFF3E0", alpha=0.45, zorder=0)
    ax.axvline(2.5, color="#888888", linestyle="--", linewidth=1.1, zorder=1)
    ax.text(
        1.0,
        106.5,
        "In-Distribution (Nominal + Train Disturbances)",
        ha="center",
        va="bottom",
        fontsize=9.0,
        color="#444444",
        fontstyle="italic",
    )
    ax.text(
        3.5,
        106.5,
        "Outward OOD (Held-Out Shell)",
        ha="center",
        va="bottom",
        fontsize=9.0,
        color="#A64B00",
        fontstyle="italic",
    )

    for c_idx, (label, metrics, n_ep, is_final) in enumerate(conditions):
        offset = (c_idx - (n_conds - 1) / 2.0) * bar_w
        vals: List[float] = []
        lo_err: List[float] = []
        hi_err: List[float] = []
        for key, _, _ in REGIME_SPECS:
            v = float(metrics.get(key, 0.0))
            lo, hi = wilson_ci_from_pct(v, n_ep)
            vals.append(v)
            lo_err.append(max(0.0, v - lo))
            hi_err.append(max(0.0, hi - v))

        pareto = compute_pareto_score(metrics)
        suffix = f"N={n_ep}" if is_final else f"N={n_ep}*"
        legend_lbl = f"{label} ({suffix}, Pareto={pareto:.1f})"
        color = OKABE_ITO[c_idx % len(OKABE_ITO)]

        bars = ax.bar(
            x + offset,
            vals,
            width=bar_w * 0.92,
            color=color,
            edgecolor="#222222",
            linewidth=0.75,
            yerr=[lo_err, hi_err],
            capsize=3.5 if n_conds <= 4 else 2.5,
            error_kw={"elinewidth": 1.05, "ecolor": "#222222"},
            label=legend_lbl,
            zorder=3,
        )

        if n_conds <= 4:
            for bar, v, hi in zip(bars, vals, hi_err):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    min(103.5, v + hi + 1.1),
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.2 if n_conds <= 3 else 7.2,
                    fontweight="bold",
                )

    ax.set_xticks(x)
    ax.set_xticklabels([disp for _, disp, _ in REGIME_SPECS])
    ax.set_ylabel("Success Rate (%)")
    ax.set_ylim(55, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.set_title("Paired Recovery Benchmark Across Disturbance Regimes (95% Wilson CI)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)

    png_path = output_dir / "benchmark_comparison.png"
    pdf_path = output_dir / "benchmark_comparison.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def plot_grasp_timing_comparison(
    conditions: List[Tuple[str, Dict[str, Any], int, bool]],
    output_dir: Path,
) -> Tuple[Path, Path]:
    """Render 2-panel comparison of Mean Grasp Step and Bimodal Re-Grasp Rate (>60 steps)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.8,
            "axes.titlesize": 10.8,
            "axes.labelsize": 9.8,
            "legend.fontsize": 8.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    n_regimes = len(REGIME_SPECS)
    n_conds = len(conditions)
    x = np.arange(n_regimes, dtype=float)
    bar_w = 0.76 / max(1, n_conds)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), constrained_layout=True)

    for c_idx, (label, metrics, n_ep, _is_final) in enumerate(conditions):
        offset = (c_idx - (n_conds - 1) / 2.0) * bar_w
        color = OKABE_ITO[c_idx % len(OKABE_ITO)]

        grasp_steps = [
            float(metrics.get(f"eval_{slug}_mean_grasp_step", np.nan))
            for _, _, slug in REGIME_SPECS
        ]
        regrasp_rates = [
            float(metrics.get(f"eval_{slug}_regrasp_rate", np.nan))
            for _, _, slug in REGIME_SPECS
        ]

        bars0 = axes[0].bar(
            x + offset,
            np.nan_to_num(grasp_steps, nan=0.0),
            width=bar_w * 0.9,
            color=color,
            edgecolor="#222222",
            linewidth=0.7,
            label=f"{label} (N={n_ep})",
            zorder=3,
        )
        bars1 = axes[1].bar(
            x + offset,
            np.nan_to_num(regrasp_rates, nan=0.0),
            width=bar_w * 0.9,
            color=color,
            edgecolor="#222222",
            linewidth=0.7,
            label=f"{label} (N={n_ep})",
            zorder=3,
        )
        if n_conds <= 3:
            for b, v in zip(bars0, grasp_steps):
                if not math.isnan(v):
                    axes[0].text(
                        b.get_x() + b.get_width() / 2.0,
                        v + 1.5,
                        f"{v:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=8.0,
                    )
            for b, v in zip(bars1, regrasp_rates):
                if not math.isnan(v):
                    axes[1].text(
                        b.get_x() + b.get_width() / 2.0,
                        v + 1.5,
                        f"{v:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=7.8,
                    )

    for ax, ylabel, title, ylim in [
        (axes[0], "Mean Grasp Step (successful eps)", "(a) Mean Grasp Completion Step", (0, 112)),
        (axes[1], "Re-Grasp Mode Rate P(t_grasp > 60) (%)", "(b) Bimodal Re-Grasp Mode Rate", (0, 108)),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels([disp for _, disp, _ in REGIME_SPECS])
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
        ax.set_title(title)

    axes[0].legend(loc="upper left", frameon=True, framealpha=0.9)

    png_path = output_dir / "grasp_timing_comparison.png"
    pdf_path = output_dir / "grasp_timing_comparison.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def format_markdown_table(conditions: List[Tuple[str, Dict[str, Any], int, bool]]) -> str:
    """Format a Markdown benchmark summary table with 95% Wilson CIs."""
    header = (
        "| Condition | N/regime | Nominal | Train App | Train Pre | HO App | HO Pre | Pareto |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|"
    )
    rows = [header]
    for label, m, n_ep, is_final in conditions:
        cells = []
        for key, _, _ in REGIME_SPECS:
            v = float(m.get(key, 0.0))
            lo, hi = wilson_ci_from_pct(v, n_ep)
            cells.append(f"{v:.1f}% [{lo:.1f}, {hi:.1f}]")
        pareto = compute_pareto_score(m)
        tag = f"{n_ep}" if is_final else f"{n_ep}*"
        rows.append(f"| {label} | {tag} | " + " | ".join(cells) + f" | **{pareto:.2f}** |")
    return "\n".join(rows)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot DPPO training curves and paired 5-regime benchmark comparisons."
    )
    parser.add_argument(
        "--runs",
        nargs="*",
        default=[],
        help="One or more LABEL=RUN_DIR specs containing metrics.jsonl.",
    )
    parser.add_argument(
        "--baseline-json",
        type=str,
        default="results/exp_cond_a_baseline/eval_results.json",
        help="Optional Condition A baseline eval_results.json (set '' to disable).",
    )
    parser.add_argument(
        "--baseline-label",
        type=str,
        default="Cond A: Pretrained",
        help="Display label for baseline condition.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/figures",
        help="Output directory for PNG, PDF, and summary JSON files.",
    )
    parser.add_argument(
        "--rolling-window",
        type=int,
        default=5,
        help="Rolling-mean window size (iterations) for training rollout curves.",
    )
    parser.add_argument(
        "--no-timing-plot",
        action="store_true",
        help="Skip rendering grasp_timing_comparison.{png,pdf}.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline: Optional[Dict[str, Any]] = None
    if args.baseline_json:
        b_path = Path(args.baseline_json)
        if b_path.exists():
            baseline = load_eval_json(b_path)

    runs_data: Dict[str, Dict[str, Any]] = {}
    for label, r_dir in parse_run_specs(args.runs):
        runs_data[label] = load_run_dir(r_dir)

    conditions: List[Tuple[str, Dict[str, Any], int, bool]] = []
    if baseline is not None:
        conditions.append((args.baseline_label, baseline["metrics"], baseline["n_per_regime"], True))
    for label, data in runs_data.items():
        bm = data["benchmark_metrics"]
        if bm is not None:
            n_ep = int(round(float(bm.get("eval_episodes_per_regime", 200))))
            conditions.append((label, bm, n_ep, bool(data["benchmark_is_final"])))

    artifacts: Dict[str, str] = {}
    if any(d["eval_records"] or d["train_records"] for d in runs_data.values()):
        tc_png, tc_pdf = plot_training_curves(
            runs_data=runs_data,
            baseline=baseline,
            output_dir=out_dir,
            rolling_window=args.rolling_window,
        )
        artifacts["training_curves_png"] = str(tc_png)
        artifacts["training_curves_pdf"] = str(tc_pdf)

    if conditions:
        bc_png, bc_pdf = plot_benchmark_comparison(conditions=conditions, output_dir=out_dir)
        artifacts["benchmark_comparison_png"] = str(bc_png)
        artifacts["benchmark_comparison_pdf"] = str(bc_pdf)

        if not args.no_timing_plot:
            gt_png, gt_pdf = plot_grasp_timing_comparison(conditions=conditions, output_dir=out_dir)
            artifacts["grasp_timing_comparison_png"] = str(gt_png)
            artifacts["grasp_timing_comparison_pdf"] = str(gt_pdf)

    summary_payload = {
        "artifacts": artifacts,
        "conditions": [
            {
                "label": lbl,
                "n_per_regime": n_ep,
                "is_final": is_final,
                "pareto_score": compute_pareto_score(m),
                "metrics": m,
            }
            for lbl, m, n_ep, is_final in conditions
        ],
    }
    summary_path = out_dir / "benchmark_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary_payload, f, indent=2)
    artifacts["benchmark_summary_json"] = str(summary_path)

    if conditions:
        print("\n" + format_markdown_table(conditions) + "\n")
    for k, v in artifacts.items():
        print(f"Saved {k}: {v}")
    return summary_payload


if __name__ == "__main__":
    main()

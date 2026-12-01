#!/usr/bin/env python
"""
Separate Phase-Conditioned Disturbance Recovery Heatmaps (Approach vs. Pre-Grasp).

Evaluates one or more policies (e.g., Condition A pretrained vs. Condition C
Recovery-Aware DPPO) over a 2D spatial grid of mid-rollout cube displacements
(Δx, Δy) injected separately during:
  1. Approaching phase (delay = 20 steps) -> standalone heatmap figure
  2. Pre-Grasp phase  (delay = 5 steps, matching HO Pre-Grasp) -> standalone heatmap figure

The two phases are NEVER merged; each produces its own JSON metrics and its own
side-by-side (or single-policy) PNG + PDF figure with explicit Train (Ξ_train)
and Held-Out (Ξ_ho) disturbance boundary overlays.

Example:
    PYTHONPATH=. uv run python -m src.eval_disturbance_heatmap \\
        --config config/experiments/cond_c_recovery.yaml \\
        --checkpoints CondA=pretrained CondC=results/exp_cond_c_recovery/dppo_best_iter_90.pt \\
        --resolution 5 --trials 4 --device cpu \\
        --output-dir results/heatmaps_phase_cond_c
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.dppo.disturbances import (
    PHASE_APPROACHING,
    PHASE_PRE_GRASP,
    DisturbanceManager,
)
from src.dppo.trainer import DPPOTrainer, _get_rng_state, _seed_everything, _set_rng_state
from src.eval_action_ood import parse_checkpoint_specs
from src.train_dppo import resolve_path

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def build_grid_plan(
    phase: str,
    xs: np.ndarray,
    ys: np.ndarray,
    trials: int,
    delay_steps: int,
    yaw_deg: float = 0.0,
) -> List[Dict[str, Any]]:
    """Build deterministic (Δx, Δy) grid episode plan for a single phase."""
    plan: List[Dict[str, Any]] = []
    for iy, dy in enumerate(ys):
        for ix, dx in enumerate(xs):
            for trial_idx in range(trials):
                plan.append(
                    {
                        "phase": phase,
                        "delta_x": float(dx),
                        "delta_y": float(dy),
                        "delta_z": 0.0,
                        "delta_yaw_deg": float(yaw_deg),
                        "delay_steps": int(delay_steps),
                        "ix": int(ix),
                        "iy": int(iy),
                        "trial": int(trial_idx),
                    }
                )
    return plan


def evaluate_phase_grid(
    trainer: DPPOTrainer,
    phase: str,
    xs: np.ndarray,
    ys: np.ndarray,
    trials: int,
    delay_steps: int,
    eval_seed: int = 1234,
    yaw_deg: float = 0.0,
) -> Dict[str, Any]:
    """Run batched true-DDPM rollouts over every (Δx, Δy) cell for one phase."""
    trainer.noise_pred_net.eval()
    max_horizon = int(trainer.config.get("rollout", {}).get("horizon", 400))
    Ta = trainer.algo.algo_config.horizon.action_horizon

    plan = build_grid_plan(
        phase=phase,
        xs=xs,
        ys=ys,
        trials=trials,
        delay_steps=delay_steps,
        yaw_deg=yaw_deg,
    )

    saved_rng = _get_rng_state()
    _seed_everything(eval_seed)
    try:
        reset_seeds = np.random.randint(0, 2**31 - 1, size=len(plan))
        managers = [DisturbanceManager(trainer.dist_manager.cfg) for _ in trainer.envs]
        slots: List[Optional[Dict[str, Any]]] = [None] * len(trainer.envs)
        finished: List[Dict[str, Any]] = []
        next_ep = 0

        def start_slot(i: int) -> None:
            nonlocal next_ep
            if next_ep >= len(plan):
                slots[i] = None
                return
            spec = plan[next_ep]
            managers[i].reset_episode(spec)
            obs = trainer._seeded_reset(trainer.envs[i], int(reset_seeds[next_ep]))
            slots[i] = {
                "plan_idx": next_ep,
                "spec": spec,
                "obs": obs,
                "sim_step": 0,
                "success": False,
                "perturbed": False,
                "done": False,
            }
            next_ep += 1

        for i in range(len(trainer.envs)):
            start_slot(i)

        while any(s is not None for s in slots):
            active_ids = [i for i, s in enumerate(slots) if s is not None]
            ob_list = [trainer.policy._prepare_observation(slots[i]["obs"]) for i in active_ids]
            batched_obs = {
                k: torch.cat([o[k] for o in ob_list], dim=0) for k in ob_list[0].keys()
            }

            with torch.no_grad():
                executed_actions, _, _ = trainer.sampler.sample_action_chunk_with_trajectory(
                    obs_dict=batched_obs,
                    noise_pred_net=trainer.noise_pred_net,
                    k_ft_set=set(),
                    min_sampling_std=0.0,
                )
            actions_np = executed_actions.detach().cpu().numpy()

            for b_idx, slot_idx in enumerate(active_ids):
                sl = slots[slot_idx]
                assert sl is not None
                env = trainer.envs[slot_idx]
                mgr = managers[slot_idx]

                for sub_i in range(Ta):
                    act = actions_np[b_idx, sub_i]
                    next_obs, r, d, _ = env.step(act)
                    sl["sim_step"] += 1
                    mgr.detect_phase(act, r, step_i=sl["sim_step"])
                    if mgr.should_perturb():
                        rec = mgr.inject_disturbance(env, action=act)
                        if rec is not None:
                            sl["perturbed"] = True
                            next_obs = trainer._get_current_stacked_obs(env)

                    res = env.is_success() if hasattr(env, "is_success") else False
                    is_succ = bool(res.get("task", False)) if isinstance(res, dict) else bool(res)
                    sl["obs"] = next_obs
                    if is_succ:
                        sl["success"] = True
                        sl["done"] = True
                        break
                    if d or sl["sim_step"] >= max_horizon:
                        sl["done"] = True
                        break

                if sl["done"]:
                    finished.append(
                        {
                            "ix": sl["spec"]["ix"],
                            "iy": sl["spec"]["iy"],
                            "dx": sl["spec"]["delta_x"],
                            "dy": sl["spec"]["delta_y"],
                            "trial": sl["spec"]["trial"],
                            "success": sl["success"],
                            "perturbed": sl["perturbed"],
                            "horizon": sl["sim_step"],
                        }
                    )
                    if len(finished) % 25 == 0 or len(finished) == len(plan):
                        curr_rate = np.mean([r["success"] for r in finished]) * 100.0
                        logger.info(
                            f"  [{phase}] {len(finished)}/{len(plan)} episodes done "
                            f"(running success={curr_rate:.1f}%)"
                        )
                    start_slot(slot_idx)
    finally:
        _set_rng_state(saved_rng)

    ny, nx = len(ys), len(xs)
    succ_grid = np.zeros((ny, nx), dtype=float)
    cnt_grid = np.zeros((ny, nx), dtype=int)
    for rec in finished:
        cnt_grid[rec["iy"], rec["ix"]] += 1
        if rec["success"]:
            succ_grid[rec["iy"], rec["ix"]] += 1.0

    success_rate_grid = np.divide(
        succ_grid * 100.0,
        np.maximum(cnt_grid, 1),
    )
    overall_success = float(np.mean([r["success"] for r in finished]) * 100.0) if finished else 0.0

    return {
        "phase": phase,
        "xs_m": [float(v) for v in xs],
        "ys_m": [float(v) for v in ys],
        "trials_per_cell": int(trials),
        "delay_steps": int(delay_steps),
        "overall_success_rate": overall_success,
        "success_rate_grid": success_rate_grid.tolist(),  # shape (ny, nx)
        "counts_grid": cnt_grid.tolist(),
    }


def _plot_single_phase_heatmap(
    phase: str,
    phase_title: str,
    data_by_label: Dict[str, Dict[str, Any]],
    train_box: Tuple[float, float],
    ho_box: Tuple[float, float],
    out_dir: Path,
    filename_stem: str,
) -> Tuple[Path, Path]:
    """
    Plot a standalone recovery-success heatmap for ONE phase (never merged).
    If 2 conditions are passed (e.g. CondA and CondC), renders a 3-panel row:
      (a) Cond A Success %, (b) Cond C Success %, (c) Gain Δ(Cond C − Cond A) pp.
    Otherwise renders one panel per condition.
    """
    labels = list(data_by_label.keys())
    show_diff = len(labels) == 2
    n_panels = 3 if show_diff else len(labels)

    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 11.8,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
        }
    )

    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(4.8 * n_panels + 0.8, 4.6),
        constrained_layout=True,
    )
    if n_panels == 1:
        axes = [axes]

    first = data_by_label[labels[0]]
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

    def _overlay_boxes(ax: Any, add_legend: bool = False) -> None:
        r_train = patches.Rectangle(
            (-tx, -ty),
            2 * tx,
            2 * ty,
            linewidth=2.0,
            edgecolor="#00629B",
            facecolor="none",
            linestyle="--",
            label=f"Train Box (±{tx:g}×±{ty:g} cm)",
            zorder=4,
        )
        r_ho = patches.Rectangle(
            (-hx, -hy),
            2 * hx,
            2 * hy,
            linewidth=1.8,
            edgecolor="#182B49",
            facecolor="none",
            linestyle=":",
            label=f"HO Shell (±{hx:g}×±{hy:g} cm)",
            zorder=4,
        )
        ax.add_patch(r_train)
        ax.add_patch(r_ho)
        if add_legend:
            ax.legend(loc="upper right", fontsize=7.8, framealpha=0.90)

    im_main = None
    for idx, lbl in enumerate(labels):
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
                    fontsize=9.2,
                    fontweight="bold",
                    color=txt_col,
                    zorder=5,
                )
        _overlay_boxes(ax, add_legend=(idx == 0))
        ax.set_xticks(xs_cm)
        ax.set_yticks(ys_cm)
        ax.set_xticklabels([f"{v:+.0f}" if abs(v - round(v)) < 1e-6 else f"{v:+.1f}" for v in xs_cm])
        ax.set_yticklabels([f"{v:+.0f}" if abs(v - round(v)) < 1e-6 else f"{v:+.1f}" for v in ys_cm])
        ax.set_xlabel("Disturbance ΔX (cm)")
        if idx == 0:
            ax.set_ylabel("Disturbance ΔY (cm)")
        ax.set_title(f"{lbl}\n(Mean Recovery: {d['overall_success_rate']:.1f}%)", fontweight="bold")

    assert im_main is not None
    if show_diff:
        cbar0 = fig.colorbar(im_main, ax=axes[:2], fraction=0.028, pad=0.02)
        cbar0.set_label("Recovery Success Rate (%)")

        # Panel 3: Gain (Second - First)
        ax_d = axes[2]
        g0 = np.array(data_by_label[labels[0]]["success_rate_grid"], dtype=float)
        g1 = np.array(data_by_label[labels[1]]["success_rate_grid"], dtype=float)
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
                    fontsize=9.2,
                    fontweight="bold",
                    color=txt_col,
                    zorder=5,
                )
        _overlay_boxes(ax_d, add_legend=False)
        ax_d.set_xticks(xs_cm)
        ax_d.set_yticks(ys_cm)
        ax_d.set_xticklabels([f"{v:+.0f}" if abs(v - round(v)) < 1e-6 else f"{v:+.1f}" for v in xs_cm])
        ax_d.set_yticklabels([f"{v:+.0f}" if abs(v - round(v)) < 1e-6 else f"{v:+.1f}" for v in ys_cm])
        ax_d.set_xlabel("Disturbance ΔX (cm)")
        mean_diff = data_by_label[labels[1]]["overall_success_rate"] - data_by_label[labels[0]]["overall_success_rate"]
        ax_d.set_title(
            f"Gain: {labels[1]} − {labels[0]}\n(Mean Δ: {mean_diff:+.1f} pp)",
            fontweight="bold",
            color="#182B49",
        )
        cbar1 = fig.colorbar(im_d, ax=ax_d, fraction=0.052, pad=0.03)
        cbar1.set_label("Recovery Gain (pp)")
    else:
        cbar0 = fig.colorbar(im_main, ax=axes, fraction=0.04, pad=0.03)
        cbar0.set_label("Recovery Success Rate (%)")

    fig.suptitle(
        f"{phase_title} Disturbance Recovery Heatmap ({first['trials_per_cell']} trials/cell, delay={first['delay_steps']} steps)",
        fontsize=13.0,
        fontweight="bold",
        color="#182B49",
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{filename_stem}.png"
    pdf_path = out_dir / f"{filename_stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate separate 2D recovery heatmaps for Approach and Pre-Grasp disturbances."
    )
    parser.add_argument("--config", type=str, default="config/experiments/cond_c_recovery.yaml")
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="LABEL=PATH specs (use 'pretrained' for base policy), e.g. CondA=pretrained CondC=results/.../dppo_best_iter_90.pt",
    )
    parser.add_argument("--resolution", type=int, default=5, help="Grid points per axis (N x N)")
    parser.add_argument("--trials", type=int, default=4, help="Rollout trials per (Δx, Δy) grid cell")
    parser.add_argument("--app-range", type=float, default=0.06, help="Approaching ±X, ±Y sweep half-range (m)")
    parser.add_argument("--pre-x-range", type=float, default=0.05, help="Pre-Grasp ±X sweep half-range (m)")
    parser.add_argument("--pre-y-range", type=float, default=0.04, help="Pre-Grasp ±Y sweep half-range (m)")
    parser.add_argument("--app-delay", type=int, default=20, help="Delay steps for approaching disturbance")
    parser.add_argument("--pre-delay", type=int, default=5, help="Delay steps for pre-grasp disturbance (matches HO Pre)")
    parser.add_argument("--eval-seed", type=int, default=1234)
    parser.add_argument("--horizon", type=int, default=200, help="Max sim steps per episode (default 200)")
    parser.add_argument("--device", type=str, default="mps", help="Device ('mps', 'cuda', 'cpu')")
    parser.add_argument("--num-envs", type=int, default=16, help="Parallel environments for batched rollout")
    parser.add_argument("--output-dir", type=str, default="results/heatmaps_phase_cond_c")
    args = parser.parse_args(argv)

    cfg_path = resolve_path(args.config)
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("rollout", {})["num_envs"] = int(args.num_envs)
    cfg["rollout"]["horizon"] = int(args.horizon)
    base_ckpt = str(resolve_path(cfg["weights"]["pretrained_checkpoint"]))

    trainer = DPPOTrainer(checkpoint_path=base_ckpt, config=cfg, device=args.device)
    pretrained_state = {
        k: v.detach().cpu().clone() for k, v in trainer.noise_pred_net.state_dict().items()
    }

    app_xs = np.linspace(-args.app_range, args.app_range, args.resolution)
    app_ys = np.linspace(-args.app_range, args.app_range, args.resolution)
    pre_xs = np.linspace(-args.pre_x_range, args.pre_x_range, args.resolution)
    pre_ys = np.linspace(-args.pre_y_range, args.pre_y_range, args.resolution)

    specs = parse_checkpoint_specs(args.checkpoints)
    approach_results: Dict[str, Dict[str, Any]] = {}
    pre_grasp_results: Dict[str, Dict[str, Any]] = {}

    for label, ckpt_spec in specs:
        if ckpt_spec.lower() in ("pretrained", "base", "none"):
            trainer.noise_pred_net.load_state_dict(
                {k: v.to(trainer.device) for k, v in pretrained_state.items()}
            )
            logger.info(f"[{label}] Loaded pretrained θ_0")
        else:
            ckpt_file = resolve_path(ckpt_spec)
            trainer.load_finetuned_weights(ckpt_file)
            logger.info(f"[{label}] Loaded DPPO checkpoint: {ckpt_file}")

        logger.info(
            f"[{label}] Evaluating Approaching grid ({args.resolution}x{args.resolution} x {args.trials} trials)..."
        )
        approach_results[label] = evaluate_phase_grid(
            trainer=trainer,
            phase=PHASE_APPROACHING,
            xs=app_xs,
            ys=app_ys,
            trials=args.trials,
            delay_steps=args.app_delay,
            eval_seed=args.eval_seed,
        )
        logger.info(
            f"[{label}] Approaching grid mean recovery: {approach_results[label]['overall_success_rate']:.2f}%"
        )

        logger.info(
            f"[{label}] Evaluating Pre-Grasp grid ({args.resolution}x{args.resolution} x {args.trials} trials)..."
        )
        pre_grasp_results[label] = evaluate_phase_grid(
            trainer=trainer,
            phase=PHASE_PRE_GRASP,
            xs=pre_xs,
            ys=pre_ys,
            trials=args.trials,
            delay_steps=args.pre_delay,
            eval_seed=args.eval_seed + 10_000,
        )
        logger.info(
            f"[{label}] Pre-Grasp grid mean recovery: {pre_grasp_results[label]['overall_success_rate']:.2f}%"
        )

    out_dir = resolve_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save separate JSONs & separate figures (never merged!)
    with open(out_dir / "heatmap_approach_results.json", "w") as f:
        json.dump(approach_results, f, indent=2)
    with open(out_dir / "heatmap_pre_grasp_results.json", "w") as f:
        json.dump(pre_grasp_results, f, indent=2)

    app_png, app_pdf = _plot_single_phase_heatmap(
        phase=PHASE_APPROACHING,
        phase_title="Approaching",
        data_by_label=approach_results,
        train_box=(0.04, 0.04),
        ho_box=(0.06, 0.06),
        out_dir=out_dir,
        filename_stem="heatmap_approaching",
    )
    pre_png, pre_pdf = _plot_single_phase_heatmap(
        phase=PHASE_PRE_GRASP,
        phase_title="Pre-Grasp",
        data_by_label=pre_grasp_results,
        train_box=(0.03, 0.02),
        ho_box=(0.05, 0.03),
        out_dir=out_dir,
        filename_stem="heatmap_pre_grasp",
    )

    # Also render standalone single-policy heatmaps for the final checkpoint (e.g. CondC)
    last_label = specs[-1][0]
    if len(specs) > 1:
        _plot_single_phase_heatmap(
            phase=PHASE_APPROACHING,
            phase_title=f"Approaching — {last_label}",
            data_by_label={last_label: approach_results[last_label]},
            train_box=(0.04, 0.04),
            ho_box=(0.06, 0.06),
            out_dir=out_dir,
            filename_stem=f"heatmap_approaching_{last_label.lower()}",
        )
        _plot_single_phase_heatmap(
            phase=PHASE_PRE_GRASP,
            phase_title=f"Pre-Grasp — {last_label}",
            data_by_label={last_label: pre_grasp_results[last_label]},
            train_box=(0.03, 0.02),
            ho_box=(0.05, 0.03),
            out_dir=out_dir,
            filename_stem=f"heatmap_pre_grasp_{last_label.lower()}",
        )

    logger.info(f"Saved separate Approaching heatmap: {app_png} / {app_pdf}")
    logger.info(f"Saved separate Pre-Grasp heatmap:   {pre_png} / {pre_pdf}")


if __name__ == "__main__":
    main()

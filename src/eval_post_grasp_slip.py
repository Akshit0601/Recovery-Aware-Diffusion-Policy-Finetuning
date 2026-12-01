#!/usr/bin/env python
"""
Phase 3 Mechanistic Probe (Analysis 3.3): Zero-Shot Post-Grasp Slip Transfer.

Evaluates whether recovery-aware DPPO fine-tuning (trained strictly on
approaching and pre-grasp disturbances) transfers zero-shot to an unseen
physical failure mode: mid-air post-grasp cube slip.

Protocol:
  1. Let the policy approach, grasp, and lift the cube normally into PHASE_GRASPED.
  2. Wait ``delay`` steps (default 5) after entering PHASE_GRASPED.
  3. Drop the cube back to its initial table height ``init_cube_z`` with random
     lateral slip ``dx, dy ~ U[-xy_range, +xy_range]`` m (default +-4 cm) and
     yaw rotation ``dyaw ~ U[-yaw_range, +yaw_range]`` deg (default +-30 deg),
     zeroing its 6-DoF velocity.
  4. Continue the episode until horizon (default 400) and count success ONLY if
     the policy re-opens, re-approaches, re-grasps, and re-lifts the cube on a
     step strictly after the slip.

Example usage:
    python -m src.eval_post_grasp_slip \\
        --checkpoints CondA=pretrained \\
                      CondB=results/exp_cond_b_nominal/dppo_best.pt \\
                      CondC=results/exp_cond_c_recovery/dppo_best_iter_90.pt \\
        --n-rollouts 100 \\
        --output-dir results/phase3_post_grasp_slip
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from src.diffusion_policy_runner import PHASE_GRASPED
from src.eval_phase_disturbances import (
    DEFAULT_CHECKPOINT_PATH,
    PhaseDisturbanceRunner,
)

logger = logging.getLogger(__name__)


def wilson_ci(successes: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    """Compute 95% Wilson score confidence interval in percentage [0, 100]."""
    if total <= 0:
        return (0.0, 0.0)
    p = float(successes) / float(total)
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    low = max(0.0, center - half) * 100.0
    high = min(1.0, center + half) * 100.0
    return (low, high)


def parse_checkpoint_specs(
    specs: List[str],
    default_pretrained: str = DEFAULT_CHECKPOINT_PATH,
) -> List[Tuple[str, str]]:
    """Parse ``LABEL=PATH`` CLI arguments (supporting ``pretrained`` alias)."""
    parsed: List[Tuple[str, str]] = []
    for spec in specs:
        if "=" in spec:
            label, raw_path = spec.split("=", 1)
            label = label.strip()
            raw_path = raw_path.strip()
        else:
            raw_path = spec.strip()
            label = Path(raw_path).stem if raw_path.lower() != "pretrained" else "Pretrained"
        resolved = default_pretrained if raw_path.lower() == "pretrained" else raw_path
        parsed.append((label, resolved))
    return parsed


class PostGraspSlipRunner(PhaseDisturbanceRunner):
    """
    PhaseDisturbanceRunner subclass that injects a post-grasp slip disturbance
    after the robot has lifted the cube, and requires genuine re-grasp + re-lift
    after the slip for episode success.

    Crucially, ``DiffusionPolicyRunner.should_terminate()`` normally exits on the
    very first step with ``success == True`` (which coincides with entering
    ``PHASE_GRASPED``), before ``perturb_step_delay`` can elapse. This subclass
    overrides ``should_terminate()`` so the rollout continues past the initial
    lift, applies the slip drop to ``init_cube_z``, and only terminates on a
    subsequent ``success`` strictly after ``slip_step`` (or ``done``/horizon).
    """

    def __init__(
        self,
        checkpoint_path: str = DEFAULT_CHECKPOINT_PATH,
        base_checkpoint: Optional[str] = None,
        perturb_step_delay: int = 5,
        xy_range: float = 0.04,
        yaw_range: float = 30.0,
        use_random: bool = True,
        delta_x: float = 0.03,
        delta_y: float = 0.03,
        delta_yaw_deg: float = 20.0,
        n_rollouts: int = 100,
        horizon: int = 400,
        render: bool = False,
        video_path: Optional[str] = None,
        output_dir: str = "results/phase3_post_grasp_slip",
        seed: int = 1234,
        device: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        policy: Optional[Any] = None,
        env: Optional[Any] = None,
    ) -> None:
        self.seed = int(seed)
        self.init_cube_z: Optional[float] = None
        self._episode_idx: int = 0
        self._slip_rng: np.random.RandomState = np.random.RandomState(self.seed)
        self.reopened_after_slip: bool = False

        overrides: Dict[str, Any] = {}
        if base_checkpoint is not None:
            overrides.setdefault("weights", {})["base_checkpoint"] = base_checkpoint

        super().__init__(
            checkpoint_path=checkpoint_path,
            perturb_phase=PHASE_GRASPED,
            delta_x=delta_x,
            delta_y=delta_y,
            delta_z=0.0,
            delta_yaw_deg=delta_yaw_deg,
            perturb_once=True,
            perturb_step_delay=perturb_step_delay,
            use_random=use_random,
            random_x_range=(-abs(float(xy_range)), abs(float(xy_range))),
            random_y_range=(-abs(float(xy_range)), abs(float(xy_range))),
            random_yaw_range=(-abs(float(yaw_range)), abs(float(yaw_range))),
            n_rollouts=n_rollouts,
            horizon=horizon,
            render=render,
            video_path=video_path,
            output_dir=output_dir,
            seed=seed,
            config=config,
            overrides=overrides if overrides else None,
            policy=policy,
            env=env,
        )

        if device is not None:
            self.device = torch.device(device)

    def on_episode_start(self, episode_idx: int) -> None:
        """Reset episode-specific slip state and seed per-episode slip RNG."""
        super().on_episode_start(episode_idx)
        self._episode_idx = int(episode_idx)
        self.init_cube_z = None
        self.reopened_after_slip = False
        # Paired per-episode slip RNG ensures identical slip vectors across checkpoints.
        self._slip_rng = np.random.RandomState(self.seed + 100_000 + self._episode_idx)

    def reset_env(
        self, env: Any = None, policy: Any = None
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Reset environment and record initial resting cube height on the table."""
        obs, state_dict = super().reset_env(env=env, policy=policy)
        pos, _ = self.get_object_pose()
        self.init_cube_z = float(pos[2])
        return obs, state_dict

    def apply_object_disturbance(
        self,
        delta_x: Optional[float] = None,
        delta_y: Optional[float] = None,
        delta_z: Optional[float] = None,
        delta_yaw_deg: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Drop the lifted cube back onto the table (``z = init_cube_z``) with lateral
        slip ``(dx, dy)`` and yaw rotation ``dyaw``, zeroing linear/angular velocity.
        """
        dx = float(delta_x if delta_x is not None else self.delta_x)
        dy = float(delta_y if delta_y is not None else self.delta_y)
        dyaw = float(delta_yaw_deg if delta_yaw_deg is not None else self.delta_yaw_deg)

        if self.use_random and delta_x is None and delta_y is None and delta_yaw_deg is None:
            dx = float(self._slip_rng.uniform(*self.random_x_range))
            dy = float(self._slip_rng.uniform(*self.random_y_range))
            dyaw = float(self._slip_rng.uniform(*self.random_yaw_range))

        orig_pos, orig_quat = self.get_object_pose()
        new_pos = orig_pos.copy()
        new_pos[0] += dx
        new_pos[1] += dy
        if self.init_cube_z is not None:
            new_pos[2] = float(self.init_cube_z)
        elif delta_z is not None:
            new_pos[2] += float(delta_z)
        else:
            new_pos[2] += float(self.delta_z)
        dz_actual = float(new_pos[2] - orig_pos[2])

        new_quat = orig_quat.copy()
        if abs(dyaw) > 1e-4:
            dyaw_rad = np.deg2rad(dyaw)
            qw, qx, qy, qz = (
                float(np.cos(dyaw_rad / 2.0)),
                0.0,
                0.0,
                float(np.sin(dyaw_rad / 2.0)),
            )
            w, x, y, z = orig_quat
            new_quat = np.array(
                [
                    qw * w - qx * x - qy * y - qz * z,
                    qw * x + qx * w + qy * z - qz * y,
                    qw * y - qx * z + qy * w + qz * x,
                    qw * z + qx * y - qy * x + qz * w,
                ],
                dtype=float,
            )
            norm = float(np.linalg.norm(new_quat))
            if norm > 1e-6:
                new_quat = new_quat / norm

        self.set_object_pose(pos=new_pos, quat=new_quat)

        record = {
            "step": int(self.current_step),
            "phase": self.current_phase,
            "phase_step": int(self.phase_step_count),
            "orig_pos": orig_pos.tolist(),
            "new_pos": new_pos.tolist(),
            "orig_quat": orig_quat.tolist(),
            "new_quat": new_quat.tolist(),
            "delta_trans": [dx, dy, dz_actual],
            "delta_yaw_deg": dyaw,
            "init_cube_z": self.init_cube_z,
        }
        self.applied_disturbances.append(record)
        self.has_perturbed_in_episode = True
        return record

    def on_step_end(
        self,
        step_i: int,
        obs: Dict[str, Any],
        action: np.ndarray,
        next_obs: Dict[str, Any],
        reward: float,
        done: bool,
        success: bool,
        info: Dict[str, Any],
    ) -> None:
        """Track whether the policy opens its gripper (action[-1] < 0) after slip."""
        super().on_step_end(step_i, obs, action, next_obs, reward, done, success, info)
        if self.has_perturbed_in_episode and self.applied_disturbances:
            slip_step = int(self.applied_disturbances[-1]["step"])
            if step_i > slip_step:
                act = np.asarray(action).ravel()
                if act.size > 0 and float(act[-1]) < 0.0:
                    self.reopened_after_slip = True

    def should_terminate(self, done: bool, success: bool, step_i: int) -> bool:
        """
        Do NOT terminate on the initial grasp/lift. Only terminate early once
        the slip has been injected AND the policy re-achieves ``success`` on a
        strictly later step ``step_i > slip_step``.
        """
        if done:
            return True
        if not self.has_perturbed_in_episode or not self.applied_disturbances:
            return False
        slip_step = int(self.applied_disturbances[-1]["step"])
        return bool(success and step_i > slip_step)

    def on_episode_end(
        self, episode_idx: int, stats: Dict[str, Any], traj: Dict[str, Any]
    ) -> None:
        """Record post-slip recovery outcome and recovery latency in stats."""
        super().on_episode_end(episode_idx, stats, traj)
        triggered = bool(self.has_perturbed_in_episode and len(self.applied_disturbances) > 0)
        if triggered:
            slip_step = int(self.applied_disturbances[-1]["step"])
            final_step = int(stats.get("Horizon", 0)) - 1
            post_slip_success = bool(stats.get("Success_Rate", 0.0) >= 0.5 and final_step > slip_step)
            recovery_steps: Optional[int] = (
                int(final_step - slip_step) if post_slip_success else None
            )
        else:
            slip_step = None
            post_slip_success = False
            recovery_steps = None

        stats["PostSlip_Triggered"] = triggered
        stats["PostSlip_Success"] = post_slip_success
        stats["PostSlip_Step"] = slip_step
        stats["PostSlip_Recovery_Steps"] = recovery_steps
        stats["PostSlip_Reopened"] = bool(self.reopened_after_slip) if triggered else False

    def compute_summary(self, rollout_stats: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Aggregate post-grasp slip recovery rate, Wilson CI, reopen rate, and latency."""
        summary = super().compute_summary(rollout_stats)
        triggered = [s for s in rollout_stats if s.get("PostSlip_Triggered", False)]
        n_total = len(rollout_stats)
        n_triggered = len(triggered)
        n_recovered = sum(1 for s in triggered if s.get("PostSlip_Success", False))
        n_reopened = sum(1 for s in triggered if s.get("PostSlip_Reopened", False))

        recovery_rate = (n_recovered / n_triggered * 100.0) if n_triggered > 0 else 0.0
        ci_low, ci_high = wilson_ci(n_recovered, n_triggered)
        reopen_rate = (n_reopened / n_triggered * 100.0) if n_triggered > 0 else 0.0
        overall_rate = (n_recovered / n_total * 100.0) if n_total > 0 else 0.0
        overall_ci_low, overall_ci_high = wilson_ci(n_recovered, n_total)

        rec_steps = [
            float(s["PostSlip_Recovery_Steps"])
            for s in triggered
            if s.get("PostSlip_Recovery_Steps") is not None
        ]
        slip_steps = [
            float(s["PostSlip_Step"])
            for s in triggered
            if s.get("PostSlip_Step") is not None
        ]

        summary.update(
            {
                "post_slip_triggered": n_triggered,
                "post_slip_successes": n_recovered,
                "post_slip_recovery_rate": recovery_rate,
                "post_slip_ci95_low": ci_low,
                "post_slip_ci95_high": ci_high,
                "post_slip_overall_rate": overall_rate,
                "post_slip_overall_ci95_low": overall_ci_low,
                "post_slip_overall_ci95_high": overall_ci_high,
                "post_slip_reopen_rate": reopen_rate,
                "post_slip_mean_slip_step": float(np.mean(slip_steps)) if slip_steps else None,
                "post_slip_mean_recovery_steps": float(np.mean(rec_steps)) if rec_steps else None,
                "post_slip_median_recovery_steps": (
                    float(np.median(rec_steps)) if rec_steps else None
                ),
            }
        )
        return summary


def plot_post_grasp_slip(
    results_by_label: Dict[str, Dict[str, Any]],
    output_dir: Path,
) -> Tuple[Path, Path]:
    """Render a 2-panel PNG and PDF figure comparing zero-shot post-grasp slip recovery."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    labels = list(results_by_label.keys())
    palette = ["#4E79A7", "#F28E2B", "#2CA02C", "#E15759", "#B07AA1", "#76B7B2"]

    rec_rates: List[float] = []
    err_low: List[float] = []
    err_high: List[float] = []
    reopen_rates: List[float] = []
    mean_steps: List[float] = []
    triggered_counts: List[int] = []

    for lbl in labels:
        s = results_by_label[lbl]["summary"]
        rate = float(s.get("post_slip_recovery_rate", 0.0))
        lo = float(s.get("post_slip_ci95_low", rate))
        hi = float(s.get("post_slip_ci95_high", rate))
        rec_rates.append(rate)
        err_low.append(max(0.0, rate - lo))
        err_high.append(max(0.0, hi - rate))
        reopen_rates.append(float(s.get("post_slip_reopen_rate", 0.0)))
        ms = s.get("post_slip_mean_recovery_steps")
        mean_steps.append(float(ms) if ms is not None else float("nan"))
        triggered_counts.append(int(s.get("post_slip_triggered", 0)))

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    x = np.arange(len(labels))
    colors = [palette[i % len(palette)] for i in range(len(labels))]

    # Panel (a): Zero-shot Post-Grasp Slip Recovery Rate (%) with 95% Wilson CI
    ax0 = axes[0]
    bars = ax0.bar(
        x,
        rec_rates,
        width=0.58,
        color=colors,
        edgecolor="#222222",
        linewidth=0.8,
        yerr=[err_low, err_high],
        capsize=5,
        error_kw={"elinewidth": 1.2, "ecolor": "#222222"},
        zorder=3,
    )
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, rotation=12 if len(labels) > 3 else 0)
    ax0.set_ylabel("Post-Slip Re-Grasp Success (%)")
    ax0.set_ylim(0, 112)
    ax0.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax0.set_title("(a) Zero-Shot Post-Grasp Slip Recovery (95% Wilson CI)")
    for idx, (bar, rate, hi, n_tr) in enumerate(zip(bars, rec_rates, err_high, triggered_counts)):
        ax0.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(108.0, rate + hi + 2.5),
            f"{rate:.1f}%\n(n={n_tr})",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )

    # Panel (b): Post-Slip Gripper Reopen Rate (%) + Recovery Latency annotations
    ax1 = axes[1]
    bars1 = ax1.bar(
        x,
        reopen_rates,
        width=0.58,
        color=colors,
        alpha=0.82,
        edgecolor="#222222",
        linewidth=0.8,
        zorder=3,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=12 if len(labels) > 3 else 0)
    ax1.set_ylabel("Post-Slip Gripper Reopen Rate (%)")
    ax1.set_ylim(0, 115)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax1.set_title("(b) Gripper Reopen Rate & Mean Recovery Latency")
    for bar, ro, ms in zip(bars1, reopen_rates, mean_steps):
        step_str = f"Δt={ms:.0f}st" if not math.isnan(ms) else "Δt=N/A"
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(109.0, ro + 2.5),
            f"{ro:.1f}%\n({step_str})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    png_path = output_dir / "post_grasp_slip.png"
    pdf_path = output_dir / "post_grasp_slip.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Zero-shot post-grasp slip recovery transfer evaluation (Analysis 3.3)."
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=[f"CondA={DEFAULT_CHECKPOINT_PATH}"],
        help="List of LABEL=PATH specs (use 'pretrained' for the default Robomimic checkpoint).",
    )
    parser.add_argument(
        "--base-checkpoint",
        type=str,
        default=None,
        help="Optional base Robomimic .pth path when loading DPPO .pt checkpoints.",
    )
    parser.add_argument("--n-rollouts", type=int, default=100, help="Episodes per checkpoint.")
    parser.add_argument("--horizon", type=int, default=400, help="Max steps per episode.")
    parser.add_argument(
        "--delay",
        type=int,
        default=5,
        help="Steps after entering PHASE_GRASPED before injecting cube slip.",
    )
    parser.add_argument(
        "--xy-range",
        type=float,
        default=0.04,
        help="Uniform lateral slip half-range in meters (default +-0.04 m).",
    )
    parser.add_argument(
        "--yaw-range",
        type=float,
        default=30.0,
        help="Uniform yaw slip half-range in degrees (default +-30 deg).",
    )
    parser.add_argument("--seed", type=int, default=1234, help="Base evaluation RNG seed.")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional torch device override (e.g. 'mps', 'cuda', 'cpu').",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/phase3_post_grasp_slip",
        help="Directory for JSON metrics and plots.",
    )
    parser.add_argument("--render", dest="render", action="store_true", help="Enable GUI render.")
    parser.add_argument("--no-render", dest="render", action="store_false", help="Disable GUI render.")
    parser.set_defaults(render=False)
    parser.add_argument(
        "--plot-only",
        type=str,
        default=None,
        help="Path to existing post_grasp_slip_results.json to re-plot without running rollouts.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(message)s")
    args = build_arg_parser().parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        with open(args.plot_only, "r") as f:
            payload = json.load(f)
        png_path, pdf_path = plot_post_grasp_slip(payload["conditions"], out_dir)
        print(f"Re-rendered plots to {png_path} and {pdf_path}")
        return payload

    specs = parse_checkpoint_specs(args.checkpoints)
    conditions: Dict[str, Any] = {}

    for label, ckpt_path in specs:
        print(f"\n{'=' * 72}")
        print(f"  Post-Grasp Slip Transfer Eval :: {label}")
        print(f"  Checkpoint: {ckpt_path}")
        print(f"{'=' * 72}")
        runner = PostGraspSlipRunner(
            checkpoint_path=ckpt_path,
            base_checkpoint=args.base_checkpoint,
            perturb_step_delay=args.delay,
            xy_range=args.xy_range,
            yaw_range=args.yaw_range,
            n_rollouts=args.n_rollouts,
            horizon=args.horizon,
            render=args.render,
            output_dir=str(out_dir / label),
            seed=args.seed,
            device=args.device,
        )
        res = runner.run(n_rollouts=args.n_rollouts)
        summary = res["summary"]
        conditions[label] = {
            "checkpoint": ckpt_path,
            "summary": summary,
            "rollout_stats": res["rollout_stats"],
        }
        ms = summary.get("post_slip_mean_recovery_steps")
        ms_str = f"{ms:.1f} steps" if ms is not None else "N/A"
        print(
            f"[{label}] Triggered={summary['post_slip_triggered']}/{args.n_rollouts} | "
            f"Recovery={summary['post_slip_recovery_rate']:.2f}% "
            f"[{summary['post_slip_ci95_low']:.1f}%, {summary['post_slip_ci95_high']:.1f}%] | "
            f"Reopen={summary['post_slip_reopen_rate']:.1f}% | Mean Δt={ms_str}"
        )

    payload = {
        "config": {
            "n_rollouts": args.n_rollouts,
            "horizon": args.horizon,
            "delay": args.delay,
            "xy_range": args.xy_range,
            "yaw_range": args.yaw_range,
            "seed": args.seed,
        },
        "conditions": conditions,
    }

    json_path = out_dir / "post_grasp_slip_results.json"
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)
    png_path, pdf_path = plot_post_grasp_slip(conditions, out_dir)
    print(f"\nSaved post-grasp slip results to: {json_path}")
    print(f"Saved plots to: {png_path} and {pdf_path}")
    return payload


if __name__ == "__main__":
    main()

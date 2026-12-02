#!/usr/bin/env python
"""
Phase-conditioned recovery heatmaps (Approaching / Pre-Grasp) for several policies.

Port of origin/kumaran:src/eval_disturbance_heatmap.py with the SAME grid settings
(5x5 grid, 3 trials/cell, horizon 200, eval seed 1234 / 11234, 16 envs), so the
sparse-reward heatmaps on the branch can be reproduced next to the dense-reward (v5) ones.

For every policy in POLICIES and each phase, a deterministic (Δx, Δy) grid of mid-rollout
cube displacements is rolled out with the true DDPM chain (no exploration noise).
All policies see the same reset seeds per grid episode.

Outputs (OUT_DIR):
    heatmap_approach_results.json   {label: {success_rate_grid, overall_success_rate, ...}}
    heatmap_pre_grasp_results.json
    heatmap6_approaching.{png,pdf}  2x3: [Pretrained | Sparse | Gain] / [Pretrained | Dense | Gain]
    heatmap6_pre_grasp.{png,pdf}

Run (from repo root):
    PYTHONPATH=. python -m src.eval_phase_heatmaps
Set RUN_EVAL = False to only re-plot from existing JSONs.
"""

from __future__ import annotations

# ==============================================================================
# SETTINGS (edit here)
# ==============================================================================
CONFIG = "config/train_dppo.yaml"          # supplies weights.pretrained_checkpoint (base θ_0) + disturbance cfg
POLICIES = {                                 # label -> "pretrained" or DPPO checkpoint path
    "Pretrained": "pretrained",
    "Sparse": "ckpt/kumaran_ckpt_dppo_best_iter_90.pt",
    "Dense": "ckpt/v5_dppo_best_iter_60.pt",
}
RESOLUTION = 5               # grid points per axis
TRIALS = 3                   # rollouts per cell (branch heatmaps used 3)
APP_RANGE = 0.06             # approaching sweep ±x, ±y (m)
PRE_X_RANGE = 0.05           # pre-grasp sweep ±x (m)
PRE_Y_RANGE = 0.04           # pre-grasp sweep ±y (m)
APP_DELAY = 20               # approaching disturbance delay (steps)
PRE_DELAY = 5                # pre-grasp disturbance delay (steps)
EVAL_SEED = 1234             # pre-grasp grid uses EVAL_SEED + 10000 (as on the branch)
HORIZON = 200                # max sim steps per episode (branch default)
NUM_ENVS = 16                # keep at 16: batch composition affects the denoising noise draws
DEVICE = None                # None -> cuda if available else cpu
OUT_DIR = "results/heatmaps_phase"
RUN_EVAL = True              # False -> only re-plot from OUT_DIR/*.json
# ==============================================================================

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

TRAIN_BOX = {"approach": (0.04, 0.04), "pre_grasp": (0.03, 0.02)}
HO_BOX = {"approach": (0.06, 0.06), "pre_grasp": (0.05, 0.03)}


# ------------------------------------------------------------------------------
# Evaluation (identical logic to the branch's evaluate_phase_grid)
# ------------------------------------------------------------------------------
def build_grid_plan(phase: str, xs: np.ndarray, ys: np.ndarray, trials: int, delay_steps: int) -> List[Dict[str, Any]]:
    plan: List[Dict[str, Any]] = []
    for iy, dy in enumerate(ys):
        for ix, dx in enumerate(xs):
            for t in range(trials):
                plan.append({
                    "phase": phase, "delta_x": float(dx), "delta_y": float(dy), "delta_z": 0.0,
                    "delta_yaw_deg": 0.0, "delay_steps": int(delay_steps), "ix": ix, "iy": iy, "trial": t,
                })
    return plan


def evaluate_phase_grid(trainer: Any, phase: str, xs: np.ndarray, ys: np.ndarray, trials: int,
                        delay_steps: int, eval_seed: int) -> Dict[str, Any]:
    import torch
    from src.dppo.disturbances import DisturbanceManager
    from src.dppo.trainer import _get_rng_state, _seed_everything, _set_rng_state

    trainer.noise_pred_net.eval()
    max_horizon = int(trainer.config.get("rollout", {}).get("horizon", 400))
    Ta = trainer.algo.algo_config.horizon.action_horizon
    plan = build_grid_plan(phase, xs, ys, trials, delay_steps)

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
            slots[i] = {"spec": spec, "obs": obs, "sim_step": 0, "success": False, "done": False}
            next_ep += 1

        for i in range(len(trainer.envs)):
            start_slot(i)

        while any(s is not None for s in slots):
            active = [i for i, s in enumerate(slots) if s is not None]
            obs_list = [trainer.policy._prepare_observation(slots[i]["obs"]) for i in active]
            batched = {k: torch.cat([o[k] for o in obs_list], dim=0) for k in obs_list[0]}
            with torch.no_grad():
                actions, _, _ = trainer.sampler.sample_action_chunk_with_trajectory(
                    obs_dict=batched, noise_pred_net=trainer.noise_pred_net, k_ft_set=set(), min_sampling_std=0.0,
                )
            actions = actions.detach().cpu().numpy()

            for b, si in enumerate(active):
                sl, env, mgr = slots[si], trainer.envs[si], managers[si]
                for sub in range(Ta):
                    act = actions[b, sub]
                    next_obs, r, d, _ = env.step(act)
                    sl["sim_step"] += 1
                    mgr.detect_phase(act, r, step_i=sl["sim_step"])
                    if mgr.should_perturb():
                        if mgr.inject_disturbance(env, action=act) is not None:
                            next_obs = trainer._get_current_stacked_obs(env)
                    res = env.is_success() if hasattr(env, "is_success") else False
                    succ = bool(res.get("task", False)) if isinstance(res, dict) else bool(res)
                    sl["obs"] = next_obs
                    if succ:
                        sl["success"] = sl["done"] = True
                        break
                    if d or sl["sim_step"] >= max_horizon:
                        sl["done"] = True
                        break
                if sl["done"]:
                    finished.append({"ix": sl["spec"]["ix"], "iy": sl["spec"]["iy"], "success": sl["success"]})
                    if len(finished) % 25 == 0 or len(finished) == len(plan):
                        logger.info(f"  [{phase}] {len(finished)}/{len(plan)} done "
                                    f"(running success={100 * np.mean([f['success'] for f in finished]):.1f}%)")
                    start_slot(si)
    finally:
        _set_rng_state(saved_rng)

    succ = np.zeros((len(ys), len(xs)))
    cnt = np.zeros((len(ys), len(xs)), dtype=int)
    for f in finished:
        cnt[f["iy"], f["ix"]] += 1
        succ[f["iy"], f["ix"]] += float(f["success"])
    return {
        "phase": phase, "xs_m": xs.tolist(), "ys_m": ys.tolist(), "trials_per_cell": trials,
        "delay_steps": delay_steps, "overall_success_rate": float(100 * np.mean([f["success"] for f in finished])),
        "success_rate_grid": (100 * succ / np.maximum(cnt, 1)).tolist(), "counts_grid": cnt.tolist(),
    }


def run_eval(out_dir: Path) -> None:
    import torch
    import yaml
    from src.dppo.disturbances import PHASE_APPROACHING, PHASE_PRE_GRASP
    from src.dppo.trainer import DPPOTrainer
    from src.train_dppo import resolve_path

    with open(resolve_path(CONFIG)) as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("rollout", {})["num_envs"] = NUM_ENVS
    cfg["rollout"]["horizon"] = HORIZON
    (cfg.get("disturbances") or {}).pop("disjoint_from_train", None)
    device = DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")

    trainer = DPPOTrainer(checkpoint_path=str(resolve_path(cfg["weights"]["pretrained_checkpoint"])),
                          config=cfg, device=device)
    theta0 = {k: v.detach().cpu().clone() for k, v in trainer.noise_pred_net.state_dict().items()}

    app_xs = np.linspace(-APP_RANGE, APP_RANGE, RESOLUTION)
    pre_xs = np.linspace(-PRE_X_RANGE, PRE_X_RANGE, RESOLUTION)
    pre_ys = np.linspace(-PRE_Y_RANGE, PRE_Y_RANGE, RESOLUTION)

    app_res: Dict[str, Any] = {}
    pre_res: Dict[str, Any] = {}
    for label, spec in POLICIES.items():
        if spec.lower() == "pretrained":
            trainer.noise_pred_net.load_state_dict({k: v.to(trainer.device) for k, v in theta0.items()})
            logger.info(f"[{label}] pretrained θ_0")
        else:
            trainer.load_finetuned_weights(resolve_path(spec))
            logger.info(f"[{label}] {spec}")
        app_res[label] = evaluate_phase_grid(trainer, PHASE_APPROACHING, app_xs, app_xs, TRIALS, APP_DELAY, EVAL_SEED)
        pre_res[label] = evaluate_phase_grid(trainer, PHASE_PRE_GRASP, pre_xs, pre_ys, TRIALS, PRE_DELAY,
                                             EVAL_SEED + 10_000)
        logger.info(f"[{label}] approach {app_res[label]['overall_success_rate']:.1f}%  "
                    f"pre-grasp {pre_res[label]['overall_success_rate']:.1f}%")
        # save after every policy so a crash doesn't lose finished work
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "heatmap_approach_results.json").write_text(json.dumps(app_res, indent=2))
        (out_dir / "heatmap_pre_grasp_results.json").write_text(json.dumps(pre_res, indent=2))


# ------------------------------------------------------------------------------
# Plotting: 2x3 grid per phase (top: sparse, bottom: dense)
# ------------------------------------------------------------------------------
def plot_six(data: Dict[str, Any], phase_key: str, out_stem: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    NAVY, BLUE, GREEN = "#182B49", "#00629B", "#008562"
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.5, "axes.labelsize": 10,
                         "xtick.labelsize": 9, "ytick.labelsize": 9})
    first = data["Pretrained"]
    xs = np.array(first["xs_m"]) * 100
    ys = np.array(first["ys_m"]) * 100
    dx, dy = xs[1] - xs[0], ys[1] - ys[0]
    extent = [xs[0] - dx / 2, xs[-1] + dx / 2, ys[0] - dy / 2, ys[-1] + dy / 2]
    tx, ty = (v * 100 for v in TRAIN_BOX[phase_key])
    hx, hy = (v * 100 for v in HO_BOX[phase_key])
    fmt = lambda v: f"{v:+.0f}" if abs(v - round(v)) < 1e-6 else f"{v:+.1f}"

    fig, axes = plt.subplots(2, 3, figsize=(18.5, 8.4), constrained_layout=True)
    rows = [("Sparse", "Sparse-Reward DPPO"), ("Dense", "Dense-Reward DPPO")]
    base = np.array(first["success_rate_grid"])
    im_s = im_d = None

    def decorate(ax: Any, title: str, color: str, ylabel: bool) -> None:
        ax.add_patch(patches.Rectangle((-tx, -ty), 2 * tx, 2 * ty, lw=2.0, ec=BLUE, fc="none", ls="--", zorder=4,
                                       label=f"RL Train Box (±{tx:g}×±{ty:g} cm)"))
        ax.add_patch(patches.Rectangle((-hx, -hy), 2 * hx, 2 * hy, lw=1.8, ec=NAVY, fc="none", ls=":", zorder=4,
                                       label=f"Held-Out Shell (±{hx:g}×±{hy:g} cm)"))
        ax.set_xticks(xs); ax.set_yticks(ys)
        ax.set_xticklabels([fmt(v) for v in xs]); ax.set_yticklabels([fmt(v) for v in ys])
        ax.set_xlabel("ΔX (cm)")
        if ylabel:
            ax.set_ylabel("ΔY (cm)")
        ax.set_title(title, fontweight="bold", color=color)

    for r, (key, name) in enumerate(rows):
        grid = np.array(data[key]["success_rate_grid"])
        for c, (g, title) in enumerate([
            (base, f"Pretrained BC\nMean Recovery: {first['overall_success_rate']:.1f}%"),
            (grid, f"{name}\nMean Recovery: {data[key]['overall_success_rate']:.1f}%"),
        ]):
            ax = axes[r, c]
            im_s = ax.imshow(g, origin="lower", extent=extent, cmap="RdYlGn", vmin=0, vmax=100,
                             aspect="auto", interpolation="nearest")
            for iy, yv in enumerate(ys):
                for ix, xv in enumerate(xs):
                    v = g[iy, ix]
                    ax.text(xv, yv, f"{v:.0f}%", ha="center", va="center", fontsize=9, fontweight="bold",
                            color="white" if (v < 30 or v > 85) else "#111111", zorder=5)
            decorate(ax, title, NAVY, ylabel=(c == 0))
        diff = grid - base
        ax = axes[r, 2]
        im_d = ax.imshow(diff, origin="lower", extent=extent, cmap="RdBu", vmin=-50, vmax=50,
                         aspect="auto", interpolation="nearest")
        for iy, yv in enumerate(ys):
            for ix, xv in enumerate(xs):
                v = diff[iy, ix]
                ax.text(xv, yv, f"{v:+.0f}" if abs(v) > 0.5 else "0", ha="center", va="center", fontsize=9,
                        fontweight="bold", color="white" if abs(v) >= 30 else "#111111", zorder=5)
        md = data[key]["overall_success_rate"] - first["overall_success_rate"]
        decorate(ax, f"Gain: {key} − Pretrained\nMean Δ: {md:+.1f} pp", GREEN, ylabel=False)

    fig.colorbar(im_s, ax=axes[:, :2], fraction=0.025, pad=0.01).set_label("Recovery Success (%)")
    fig.colorbar(im_d, ax=axes[:, 2], fraction=0.05, pad=0.02).set_label("Gain (pp)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=2, frameon=True, fontsize=10)

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"), dpi=250, bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {out_stem}.png/.pdf")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / OUT_DIR
    if RUN_EVAL:
        run_eval(out_dir)
    for fname, phase_key, stem in (("heatmap_approach_results.json", "approach", "heatmap6_approaching"),
                                   ("heatmap_pre_grasp_results.json", "pre_grasp", "heatmap6_pre_grasp")):
        data = json.loads((out_dir / fname).read_text())
        plot_six(data, phase_key, out_dir / stem)


if __name__ == "__main__":
    main()

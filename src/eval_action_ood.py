#!/usr/bin/env python
"""
Phase 3 — Analysis 3.1: Action-Chunk Nearest-Neighbor OOD Distance & Strategy Shift.

Answers the core generative-modeling question (H4 & H3):
  Does Recovery-Aware DPPO improve held-out recovery by re-routing OOD states back
  onto in-distribution action chunks, or by synthesizing genuinely novel recovery
  action chunks (such as aborting a missed grasp and reopening the gripper)?

Metrics computed on paired held-out episodes (Ξ_ho, eval_seed=1234, true DDPM):
  1. RMS action-chunk nearest-neighbor distance to reference bank D (16 x 7 = 112D):
         d_NN(a_t^0, D) = min_{c in D} (1 / sqrt(112)) * ||a_t^0 - c||_2
     aligned to post-perturbation time Δt = t_sim - t_pert, split by Recovered vs Failed.
  2. Pre-grasp Gripper Reopen Probability P_reopen:
         P(min_{τ in [t_pert, t_pert + 2*Ta]} a_{grip, τ} < 0 | pre-grasp perturbation)
  3. Full episode horizon H (including 400-step timeouts), paired jointly-solved t_grasp,
     In-Box vs OOD landing region breakdown, and shift magnitude bins.

Usage:
  PYTHONPATH=. uv run python -m src.eval_action_ood \
    --config config/experiments/cond_c_recovery.yaml \
    --checkpoints A=pretrained B=results/exp_cond_b_nominal/dppo_best_iter_X.pt \
                  C=results/exp_cond_c_recovery/dppo_best_iter_90.pt \
    --n-episodes 200 --device mps --output-dir results/phase3_action_ood
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.dppo.disturbances import DisturbanceManager, PHASE_APPROACHING, PHASE_PRE_GRASP
from src.dppo.trainer import DPPOTrainer, _get_rng_state, _seed_everything, _set_rng_state
from src.train_dppo import PROJECT_ROOT, resolve_path

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_checkpoint_specs(specs: List[str]) -> List[Tuple[str, str]]:
    """Parse ['A=pretrained', 'C=path/to/ckpt.pt'] into [(label, path), ...]."""
    parsed: List[Tuple[str, str]] = []
    for item in specs:
        if "=" in item:
            label, path = item.split("=", 1)
            parsed.append((label.strip(), path.strip()))
        else:
            p = Path(item)
            parsed.append((p.stem, item.strip()))
    return parsed


def load_demo_action_bank(hdf5_path: Path, tp: int = 16) -> np.ndarray:
    """Extract all sliding (Tp, Da) action chunks from a Robomimic demonstration HDF5."""
    chunks: List[np.ndarray] = []
    with h5py.File(hdf5_path, "r") as f:
        data_grp = f["data"]
        for demo_key in sorted(data_grp.keys()):
            actions = np.asarray(data_grp[demo_key]["actions"], dtype=np.float32)
            T = actions.shape[0]
            if T < tp:
                pad = np.repeat(actions[-1:], tp - T, axis=0)
                actions = np.concatenate([actions, pad], axis=0)
                T = tp
            for start in range(T - tp + 1):
                chunks.append(actions[start : start + tp].reshape(-1))
    bank = np.stack(chunks, axis=0)
    logger.info(f"Loaded {bank.shape[0]} demonstration action chunks ({bank.shape[1]}D) from {hdf5_path}")
    return bank


def compute_rms_nn_distances(
    query_chunks: np.ndarray,
    ref_bank: torch.Tensor,
    batch_size: int = 256,
) -> np.ndarray:
    """
    Compute RMS nearest-neighbor Euclidean distance in 112D chunk space:
        d_NN(q, D) = min_{c in D} ||q - c||_2 / sqrt(D)
    """
    if len(query_chunks) == 0:
        return np.zeros((0,), dtype=np.float32)
    device = ref_bank.device
    dim = ref_bank.shape[1]
    scale = math.sqrt(float(dim))
    ref_sq = torch.sum(ref_bank ** 2, dim=1, keepdim=True).T  # (1, M)

    dists_out: List[np.ndarray] = []
    q_tensor = torch.as_tensor(query_chunks, dtype=torch.float32, device=device)
    with torch.no_grad():
        for i in range(0, q_tensor.shape[0], batch_size):
            q = q_tensor[i : i + batch_size]  # (B, D)
            q_sq = torch.sum(q ** 2, dim=1, keepdim=True)  # (B, 1)
            sq_dist = (q_sq + ref_sq - 2.0 * (q @ ref_bank.T)).clamp(min=0.0)
            min_dist = torch.sqrt(torch.min(sq_dist, dim=1).values) / scale
            dists_out.append(min_dist.cpu().numpy())
    return np.concatenate(dists_out, axis=0)


def collect_nominal_action_bank(
    trainer: DPPOTrainer,
    n_episodes: int = 50,
    eval_seed: int = 1234,
) -> np.ndarray:
    """Zero-download fallback: collect full 16x7 action chunks from pretrained nominal rollouts."""
    logger.info(f"Collecting fallback nominal action bank from pretrained π_θ0 ({n_episodes} nominal episodes)...")
    saved_rng = _get_rng_state()
    _seed_everything(eval_seed)
    try:
        plan = trainer.dist_manager.plan_episodes(n_episodes, 0, 0, mode="train")
        records = run_probe_rollouts(trainer, episode_plan=plan)
    finally:
        _set_rng_state(saved_rng)

    chunks = [c for ep in records for c in ep["full_chunks"]]
    bank = np.asarray(chunks, dtype=np.float32)
    logger.info(f"Built nominal reference bank: {bank.shape[0]} chunks ({bank.shape[1]}D)")
    return bank


def _get_cube_xy(env: Any) -> Tuple[float, float]:
    robosuite_env = env
    while hasattr(robosuite_env, "env") and not hasattr(robosuite_env, "sim"):
        robosuite_env = robosuite_env.env
    sim = robosuite_env.sim
    jname = "cube_joint0"
    for i in range(sim.model.njnt):
        n = sim.model.joint_id2name(i)
        if "cube" in n or "object" in n:
            jname = n
            break
    pos = sim.data.get_joint_qpos(jname)[:2]
    return float(pos[0]), float(pos[1])


def run_probe_rollouts(
    trainer: DPPOTrainer,
    episode_plan: List[Optional[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """
    Run batched true-DDPM rollouts (min_sampling_std=0.0) recording full 16x7 chunks,
    exact perturbation step t_pert, landing pose, gripper trajectory, and horizon.
    """
    trainer.noise_pred_net.eval()
    max_horizon = int(trainer.config.get("rollout", {}).get("horizon", 400))
    Ta = trainer.algo.algo_config.horizon.action_horizon
    reset_seeds = np.random.randint(0, 2**31 - 1, size=len(episode_plan))

    managers = [DisturbanceManager(trainer.dist_manager.cfg) for _ in trainer.envs]
    slots: List[Optional[Dict[str, Any]]] = [None] * len(trainer.envs)
    finished: List[Dict[str, Any]] = []
    next_ep = 0

    def start_slot(i: int) -> None:
        nonlocal next_ep
        if next_ep >= len(episode_plan):
            slots[i] = None
            return
        spec = episode_plan[next_ep]
        managers[i].reset_episode(spec)
        phase_type = spec["phase"] if spec is not None else "nominal"
        slots[i] = {
            "plan_idx": next_ep,
            "phase_type": phase_type,
            "spec": spec,
            "obs": trainer._seeded_reset(trainer.envs[i], int(reset_seeds[next_ep])),
            "sim_step": 0,
            "success": False,
            "grasp_step": None,
            "t_pert": None,
            "post_pert_xy": None,
            "chunk_steps": [],
            "full_chunks": [],
            "gripper_actions": [],
        }
        next_ep += 1

    for i in range(len(trainer.envs)):
        start_slot(i)

    while any(sl is not None for sl in slots):
        active = [i for i, sl in enumerate(slots) if sl is not None]
        ob_tensors = [trainer.policy._prepare_observation(slots[i]["obs"]) for i in active]
        ob_batch = {k: torch.cat([ob[k] for ob in ob_tensors], dim=0) for k in ob_tensors[0]}

        with torch.no_grad():
            executed_actions, _, _, full_chunks = trainer.sampler.sample_action_chunk_with_trajectory(
                obs_dict=ob_batch,
                noise_pred_net=trainer.noise_pred_net,
                k_ft_set=set(),
                min_sampling_std=0.0,
                return_full_chunk=True,
            )
        chunk_actions = executed_actions.detach().cpu().numpy()  # (B, Ta, Da)
        full_chunks_np = full_chunks.detach().cpu().numpy().reshape(len(active), -1)  # (B, Tp*Da)

        for b, i in enumerate(active):
            sl, env, mgr = slots[i], trainer.envs[i], managers[i]
            sl["chunk_steps"].append(sl["sim_step"])
            sl["full_chunks"].append(full_chunks_np[b].astype(np.float32))

            chunk_done = False
            obs = sl["obs"]
            for sub_i in range(Ta):
                act = chunk_actions[b, sub_i]
                sl["gripper_actions"].append(float(act[-1]))
                next_obs, r, d, _ = env.step(act)
                sl["sim_step"] += 1

                mgr.detect_phase(act, r, step_i=sl["sim_step"])
                if mgr.should_perturb():
                    record = mgr.inject_disturbance(env, action=act)
                    if record is not None:
                        sl["t_pert"] = sl["sim_step"]
                        sl["post_pert_xy"] = (float(record["new_pos"][0]), float(record["new_pos"][1]))
                        next_obs = trainer._get_current_stacked_obs(env)

                is_succ = False
                if hasattr(env, "is_success"):
                    res = env.is_success()
                    is_succ = bool(res.get("task", False)) if isinstance(res, dict) else bool(res)
                elif r >= 1.0:
                    is_succ = True

                obs = next_obs
                if is_succ:
                    chunk_done = True
                    sl["success"] = True
                    sl["grasp_step"] = sl["sim_step"]
                    break
                if d or sl["sim_step"] >= max_horizon:
                    chunk_done = True
                    break

            sl["obs"] = obs
            if chunk_done or sl["sim_step"] >= max_horizon:
                spec = sl["spec"]
                shift_m = (
                    math.hypot(float(spec["delta_x"]), float(spec["delta_y"]))
                    if spec is not None
                    else 0.0
                )
                post_xy = sl["post_pert_xy"]
                in_box = (
                    (abs(post_xy[0]) <= 0.03 and abs(post_xy[1]) <= 0.03)
                    if post_xy is not None
                    else True
                )
                # Pre-grasp gripper reopen indicator within 2 action chunks after perturbation
                reopened = None
                if sl["t_pert"] is not None:
                    start_idx = sl["t_pert"]
                    end_idx = min(len(sl["gripper_actions"]), start_idx + 2 * Ta)
                    window = sl["gripper_actions"][start_idx:end_idx]
                    reopened = bool(any(g < 0.0 for g in window)) if window else False

                finished.append({
                    "plan_idx": sl["plan_idx"],
                    "phase_type": sl["phase_type"],
                    "success": sl["success"],
                    "horizon": sl["sim_step"],
                    "grasp_step": sl["grasp_step"],
                    "t_pert": sl["t_pert"],
                    "shift_m": shift_m,
                    "post_pert_xy": list(post_xy) if post_xy is not None else None,
                    "in_box": in_box,
                    "reopened_gripper": reopened,
                    "chunk_steps": sl["chunk_steps"],
                    "full_chunks": sl["full_chunks"],
                })
                start_slot(i)

    finished.sort(key=lambda r: r["plan_idx"])
    return finished


def summarize_condition(
    episodes: List[Dict[str, Any]],
    ref_bank_tensor: torch.Tensor,
    dt_bins: Tuple[int, int, int] = (-16, 88, 8),
) -> Dict[str, Any]:
    """Compute d_NN(Δt) curves, P_reopen, horizon H, OOD/magnitude splits, and per-episode summaries."""
    all_chunks = [c for ep in episodes for c in ep["full_chunks"]]
    all_dists = compute_rms_nn_distances(np.asarray(all_chunks, dtype=np.float32), ref_bank_tensor)

    # Attach chunk distances back onto episodes
    cursor = 0
    for ep in episodes:
        n_c = len(ep["full_chunks"])
        ep["chunk_d_nn"] = all_dists[cursor : cursor + n_c].tolist()
        cursor += n_c

    def _subset_metrics(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return {"n": 0, "success_rate": 0.0, "mean_horizon": None, "mean_grasp_step": None, "regrasp_rate": 0.0}
        succ = [e for e in sub if e["success"]]
        grasp_steps = [e["grasp_step"] for e in succ if e["grasp_step"] is not None]
        return {
            "n": len(sub),
            "success_rate": len(succ) / len(sub) * 100.0,
            "mean_horizon": float(np.mean([e["horizon"] for e in sub])),
            "mean_grasp_step": float(np.mean(grasp_steps)) if grasp_steps else None,
            "regrasp_rate": (sum(1 for t in grasp_steps if t > 60) / len(grasp_steps) * 100.0) if grasp_steps else 0.0,
        }

    # Aligned d_NN(Δt) curve across perturbed episodes
    lo, hi, step = dt_bins
    bin_edges = list(range(lo, hi + step, step))
    bin_centers = [0.5 * (bin_edges[i] + bin_edges[i + 1]) for i in range(len(bin_edges) - 1)]

    def _aligned_curve(sub: List[Dict[str, Any]]) -> Dict[str, List[Optional[float]]]:
        buckets: List[List[float]] = [[] for _ in bin_centers]
        for ep in sub:
            if ep["t_pert"] is None:
                continue
            for t_c, d_val in zip(ep["chunk_steps"], ep["chunk_d_nn"]):
                dt = t_c - ep["t_pert"]
                if lo <= dt < hi:
                    idx = int((dt - lo) // step)
                    if 0 <= idx < len(buckets):
                        buckets[idx].append(float(d_val))
        return {
            "bin_centers": bin_centers,
            "mean": [float(np.mean(b)) if b else None for b in buckets],
            "std": [float(np.std(b)) if b else None for b in buckets],
            "count": [len(b) for b in buckets],
        }

    ho_app = [e for e in episodes if e["phase_type"] == PHASE_APPROACHING]
    ho_pre = [e for e in episodes if e["phase_type"] == PHASE_PRE_GRASP]
    pre_pert = [e for e in ho_pre if e["reopened_gripper"] is not None]
    p_reopen = (
        sum(1 for e in pre_pert if e["reopened_gripper"]) / len(pre_pert) * 100.0
        if pre_pert
        else 0.0
    )

    # Strip heavy raw chunks before JSON export
    compact_episodes = [{k: v for k, v in ep.items() if k != "full_chunks"} for ep in episodes]

    return {
        "ho_approach": {
            "overall": _subset_metrics(ho_app),
            "in_box": _subset_metrics([e for e in ho_app if e["in_box"]]),
            "ood_pose": _subset_metrics([e for e in ho_app if not e["in_box"]]),
            "shift_lt_4cm": _subset_metrics([e for e in ho_app if e["shift_m"] < 0.04]),
            "shift_ge_4cm": _subset_metrics([e for e in ho_app if e["shift_m"] >= 0.04]),
        },
        "ho_pre_grasp": {
            "overall": _subset_metrics(ho_pre),
            "in_box": _subset_metrics([e for e in ho_pre if e["in_box"]]),
            "ood_pose": _subset_metrics([e for e in ho_pre if not e["in_box"]]),
            "gripper_reopen_rate": p_reopen,
            "n_perturbed": len(pre_pert),
        },
        "d_nn_aligned": {
            "all_disturbed": _aligned_curve(episodes),
            "recovered": _aligned_curve([e for e in episodes if e["success"]]),
            "failed": _aligned_curve([e for e in episodes if not e["success"]]),
            "ho_approach": _aligned_curve(ho_app),
            "ho_pre_grasp": _aligned_curve(ho_pre),
        },
        "episodes": compact_episodes,
    }


def compute_paired_joint_grasp_steps(results_by_label: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Compare t_grasp on the exact same episode indices solved by EVERY evaluated condition."""
    labels = list(results_by_label.keys())
    if len(labels) < 2:
        return {}
    paired: Dict[str, Any] = {}
    for phase in (PHASE_APPROACHING, PHASE_PRE_GRASP):
        ep_maps = {
            lbl: {e["plan_idx"]: e for e in results_by_label[lbl]["episodes"] if e["phase_type"] == phase}
            for lbl in labels
        }
        common_ids = set.intersection(*(set(m.keys()) for m in ep_maps.values()))
        joint_ids = sorted(
            idx for idx in common_ids
            if all(ep_maps[lbl][idx]["success"] and ep_maps[lbl][idx]["grasp_step"] is not None for lbl in labels)
        )
        paired[phase] = {
            "n_jointly_solved": len(joint_ids),
            "mean_grasp_step": {
                lbl: (float(np.mean([ep_maps[lbl][idx]["grasp_step"] for idx in joint_ids])) if joint_ids else None)
                for lbl in labels
            },
            "regrasp_rate": {
                lbl: (
                    sum(1 for idx in joint_ids if ep_maps[lbl][idx]["grasp_step"] > 60) / len(joint_ids) * 100.0
                    if joint_ids
                    else 0.0
                )
                for lbl in labels
            },
        }
    return paired


def plot_action_ood_figures(
    results_by_label: Dict[str, Dict[str, Any]],
    output_dir: Path,
) -> None:
    """Save 2-panel publication figure: (a) aligned d_NN(Δt) and (b) P_reopen + bimodal t_grasp."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=300)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    # Panel (a): d_NN aligned to perturbation time Δt
    ax0 = axes[0]
    for idx, (lbl, res) in enumerate(results_by_label.items()):
        curve = res["d_nn_aligned"]["recovered"]
        xs = [x for x, y in zip(curve["bin_centers"], curve["mean"]) if y is not None]
        ys = [y for y in curve["mean"] if y is not None]
        if xs:
            ax0.plot(xs, ys, marker="o", linewidth=2, color=colors[idx % len(colors)], label=f"{lbl} (Recovered)")
    ax0.axvline(0.0, color="crimson", linestyle="--", linewidth=1.3, label="Perturbation ($t_{pert}$)")
    ax0.set_title("(a) Action-Chunk OOD Distance Around $t_{pert}$", fontweight="bold")
    ax0.set_xlabel(r"$\Delta t = t_{\mathrm{sim}} - t_{\mathrm{pert}}$ (sim steps)")
    ax0.set_ylabel(r"RMS Nearest-Neighbor $d_{\mathrm{NN}}(a_t^0, \mathcal{D})$")
    ax0.grid(alpha=0.3)
    ax0.legend(fontsize=8)

    # Panel (b): Pre-Grasp Gripper Reopen Probability
    ax1 = axes[1]
    labels = list(results_by_label.keys())
    reopen_vals = [results_by_label[l]["ho_pre_grasp"]["gripper_reopen_rate"] for l in labels]
    bars = ax1.bar(labels, reopen_vals, color=[colors[i % len(colors)] for i in range(len(labels))], alpha=0.85)
    for bar, val in zip(bars, reopen_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_ylim(0, max(105.0, max(reopen_vals, default=0) + 12))
    ax1.set_title("(b) Pre-Grasp Gripper Reopen ($P_{\\mathrm{reopen}}$)", fontweight="bold")
    ax1.set_ylabel("Reopen Within 2 Chunks (%)")
    ax1.grid(axis="y", alpha=0.3)

    # Panel (c): Bimodal t_grasp Histogram on Held-Out Pre-Grasp
    ax2 = axes[2]
    bins = np.arange(20, 200, 8)
    for idx, (lbl, res) in enumerate(results_by_label.items()):
        steps = [
            e["grasp_step"] for e in res["episodes"]
            if e["phase_type"] == PHASE_PRE_GRASP and e["success"] and e["grasp_step"] is not None
        ]
        if steps:
            ax2.hist(steps, bins=bins, alpha=0.45, color=colors[idx % len(colors)], label=f"{lbl} (μ={np.mean(steps):.1f})")
    ax2.axvline(60, color="black", linestyle="--", linewidth=1.3, label="Mode Split (t=60)")
    ax2.set_title("(c) Held-Out Pre-Grasp $t_{\\mathrm{grasp}}$ Distribution", fontweight="bold")
    ax2.set_xlabel("Grasp Completion Step ($t_{\\mathrm{grasp}}$)")
    ax2.set_ylabel("Successful Episodes")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        out = output_dir / f"action_ood_analysis.{ext}"
        fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved action OOD figures to {output_dir}")


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Phase 3.1: Action-Chunk OOD Distance & Gripper Reopen Probe")
    parser.add_argument("--config", type=str, default="config/experiments/cond_c_recovery.yaml")
    parser.add_argument(
        "--checkpoints",
        type=str,
        nargs="+",
        required=True,
        help="Checkpoint specs as LABEL=PATH (use 'pretrained' for base θ_0), e.g. A=pretrained C=results/.../dppo_best_iter_90.pt",
    )
    parser.add_argument("--n-episodes", type=int, default=200, help="Held-out episodes per phase (approach & pre-grasp)")
    parser.add_argument("--ref-episodes", type=int, default=50, help="Nominal episodes for fallback reference bank if HDF5 absent")
    parser.add_argument("--demo-hdf5", type=str, default=None, help="Optional Robomimic demonstration HDF5 for reference bank D")
    parser.add_argument("--eval-seed", type=int, default=1234)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="results/phase3_action_ood")
    args = parser.parse_args(argv)

    cfg_path = resolve_path(args.config)
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)
    base_ckpt = str(resolve_path(cfg["weights"]["pretrained_checkpoint"]))
    device = args.device or cfg.get("experiment", {}).get("device", "cuda")

    trainer = DPPOTrainer(checkpoint_path=base_ckpt, config=cfg, device=device)
    pretrained_state = {k: v.detach().cpu().clone() for k, v in trainer.noise_pred_net.state_dict().items()}

    # Build reference bank D
    default_hdf5 = PROJECT_ROOT / "robomimic/datasets/lift/ph/low_dim_v15.hdf5"
    hdf5_candidate = resolve_path(args.demo_hdf5) if args.demo_hdf5 else default_hdf5
    if hdf5_candidate.exists():
        ref_bank_np = load_demo_action_bank(hdf5_candidate, tp=trainer.sampler.Tp)
        bank_source = str(hdf5_candidate)
    else:
        ref_bank_np = collect_nominal_action_bank(trainer, n_episodes=args.ref_episodes, eval_seed=args.eval_seed)
        bank_source = f"pretrained_nominal_{args.ref_episodes}_episodes"
    ref_bank_tensor = torch.as_tensor(ref_bank_np, dtype=torch.float32, device=trainer.device)

    specs = parse_checkpoint_specs(args.checkpoints)
    results_by_label: Dict[str, Dict[str, Any]] = {}

    for label, ckpt_spec in specs:
        if ckpt_spec.lower() in ("pretrained", "base", "none"):
            trainer.noise_pred_net.load_state_dict(pretrained_state)
            trainer.noise_pred_net.eval()
            logger.info(f"[{label}] Loaded pretrained θ_0")
        else:
            ckpt_file = resolve_path(ckpt_spec)
            trainer.load_finetuned_weights(ckpt_file)
            logger.info(f"[{label}] Loaded DPPO weights from {ckpt_file}")

        _seed_everything(args.eval_seed)
        ho_plan = trainer.dist_manager.plan_episodes(0, args.n_episodes, args.n_episodes, mode="held_out")
        episodes = run_probe_rollouts(trainer, episode_plan=ho_plan)
        summary = summarize_condition(episodes, ref_bank_tensor=ref_bank_tensor)
        results_by_label[label] = summary

        ha = summary["ho_approach"]["overall"]
        hp = summary["ho_pre_grasp"]["overall"]
        logger.info(
            f"[{label}] HO App={ha['success_rate']:.1f}% (H={ha['mean_horizon']:.1f}, t={ha['mean_grasp_step']:.1f}), "
            f"HO Pre={hp['success_rate']:.1f}% (H={hp['mean_horizon']:.1f}, t={hp['mean_grasp_step']:.1f}, "
            f"P_reopen={summary['ho_pre_grasp']['gripper_reopen_rate']:.1f}%)"
        )

    paired_joint = compute_paired_joint_grasp_steps(results_by_label)
    out_dir = resolve_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": str(cfg_path),
        "eval_seed": args.eval_seed,
        "n_episodes_per_phase": args.n_episodes,
        "reference_bank_source": bank_source,
        "reference_bank_size": int(ref_bank_np.shape[0]),
        "paired_jointly_solved": paired_joint,
        "conditions": results_by_label,
    }
    out_json = out_dir / "action_ood_results.json"
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info(f"Saved full Action-OOD results to {out_json}")
    plot_action_ood_figures(results_by_label, out_dir)


if __name__ == "__main__":
    main()

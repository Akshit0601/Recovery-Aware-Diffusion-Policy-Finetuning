#!/usr/bin/env python
"""
Phase 3 — Analysis 3.2: Per-Step Denoising Chain Drift Profile Across k ∈ {1..99}.

Measures WHERE in the 100-step reverse diffusion chain (k = 1..99) and ON WHICH STATES
(Nominal vs. Post-Disturbance OOD) DPPO fine-tuning modifies the reverse distribution:
  - Anchored KL (with min_logprob_std=0.1):
        KL(π_θ || π_{θ_0})|_{s,k} = ||μ_θ - μ_{θ_0}||_2^2 / (2 * max(σ_k, 0.1)^2)
  - Unscaled squared mean shift:
        ||μ_θ - μ_{θ_0}||_2^2

Usage:
  PYTHONPATH=. uv run python -m src.eval_chain_drift \
    --config config/experiments/cond_c_recovery.yaml \
    --checkpoints C=results/exp_cond_c_recovery/dppo_best_iter_90.pt \
                  B=results/exp_cond_b_nominal/dppo_best_iter_X.pt \
    --n-episodes 20 --device mps --output-dir results/phase3_chain_drift
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.dppo.disturbances import DisturbanceManager
from src.dppo.losses import compute_kl_regularization
from src.dppo.trainer import DPPOTrainer, _seed_everything
from src.eval_action_ood import parse_checkpoint_specs
from src.train_dppo import resolve_path

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def collect_shared_probe_tuples(
    trainer: DPPOTrainer,
    n_nominal: int = 20,
    n_ho_per_phase: int = 10,
    eval_seed: int = 1234,
    max_chunks_per_group: int = 120,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Collect shared (obs_cond, a^k, k) tuples for ALL k ∈ {1..99} using pretrained π_{θ_0}
    across Nominal episodes and Held-Out disturbed episodes, partitioning chunks into:
      - 'nominal': chunks from undisturbed episodes
      - 'ood_disturbed': post-perturbation chunks when the cube lies outside [-0.03, +0.03]^2 m
    """
    trainer.noise_pred_net.eval()
    _seed_everything(eval_seed)
    Ta = trainer.algo.algo_config.horizon.action_horizon
    max_horizon = int(trainer.config.get("rollout", {}).get("horizon", 400))

    nom_plan = trainer.dist_manager.plan_episodes(n_nominal, 0, 0, mode="train")
    ho_plan = trainer.dist_manager.plan_episodes(0, n_ho_per_phase, n_ho_per_phase, mode="held_out")
    full_plan = nom_plan + ho_plan
    reset_seeds = np.random.randint(0, 2**31 - 1, size=len(full_plan))

    groups: Dict[str, List[Dict[str, Any]]] = {"nominal": [], "ood_disturbed": []}
    env = trainer.envs[0]
    mgr = DisturbanceManager(trainer.dist_manager.cfg)

    for idx, spec in enumerate(full_plan):
        if len(groups["nominal"]) >= max_chunks_per_group and len(groups["ood_disturbed"]) >= max_chunks_per_group:
            break
        is_nom = spec is None
        if is_nom and len(groups["nominal"]) >= max_chunks_per_group:
            continue
        if (not is_nom) and len(groups["ood_disturbed"]) >= max_chunks_per_group:
            continue

        mgr.reset_episode(spec)
        obs = trainer._seeded_reset(env, int(reset_seeds[idx]))
        sim_step = 0
        perturbed_ood = False

        while sim_step < max_horizon:
            ob_t = trainer.policy._prepare_observation(obs)
            want_record = (
                (is_nom and len(groups["nominal"]) < max_chunks_per_group)
                or ((not is_nom) and perturbed_ood and len(groups["ood_disturbed"]) < max_chunks_per_group)
            )
            with torch.no_grad():
                executed_actions, obs_cond, transitions = trainer.sampler.sample_action_chunk_with_trajectory(
                    obs_dict=ob_t,
                    noise_pred_net=trainer.ref_noise_pred_net,
                    k_ft_set=None if want_record else set(),
                    min_sampling_std=0.0,
                )
            if want_record and transitions:
                entry = {
                    "obs_cond": obs_cond[0].detach().cpu(),
                    "transitions": [
                        {
                            "timestep": int(tr["timestep"]),
                            "sample": tr["sample"][0].detach().cpu(),
                        }
                        for tr in transitions
                    ],
                }
                groups["nominal" if is_nom else "ood_disturbed"].append(entry)

            chunk_np = executed_actions[0].detach().cpu().numpy()
            done_ep = False
            for sub_i in range(Ta):
                act = chunk_np[sub_i]
                next_obs, r, d, _ = env.step(act)
                sim_step += 1
                mgr.detect_phase(act, r, step_i=sim_step)
                if mgr.should_perturb():
                    rec = mgr.inject_disturbance(env, action=act)
                    if rec is not None:
                        nx, ny = float(rec["new_pos"][0]), float(rec["new_pos"][1])
                        perturbed_ood = (abs(nx) > 0.03 or abs(ny) > 0.03)
                        next_obs = trainer._get_current_stacked_obs(env)
                res = env.is_success() if hasattr(env, "is_success") else False
                is_succ = bool(res.get("task", False)) if isinstance(res, dict) else bool(res)
                obs = next_obs
                if is_succ or d or sim_step >= max_horizon:
                    done_ep = True
                    break
            if done_ep:
                break

    logger.info(
        f"Collected shared probe chunks: nominal={len(groups['nominal'])}, "
        f"ood_disturbed={len(groups['ood_disturbed'])} (99 steps/chunk)"
    )
    return groups


def evaluate_chain_drift(
    trainer: DPPOTrainer,
    probe_chunks: List[Dict[str, Any]],
    min_logprob_std: float = 0.1,
    batch_size: int = 256,
) -> Dict[str, Any]:
    """Compute per-k mean anchored KL and unscaled ||μ_θ - μ_{θ_0}||^2 for k = 1..99."""
    trainer.noise_pred_net.eval()
    trainer.ref_noise_pred_net.eval()

    by_k_kl: Dict[int, List[float]] = {k: [] for k in range(1, trainer.sampler.num_timesteps)}
    by_k_l2: Dict[int, List[float]] = {k: [] for k in range(1, trainer.sampler.num_timesteps)}

    flat_conds: List[torch.Tensor] = []
    flat_samples: List[torch.Tensor] = []
    flat_steps: List[int] = []
    for chunk in probe_chunks:
        c = chunk["obs_cond"]
        for tr in chunk["transitions"]:
            flat_conds.append(c)
            flat_samples.append(tr["sample"])
            flat_steps.append(tr["timestep"])

    if not flat_steps:
        return {"k": list(range(1, trainer.sampler.num_timesteps)), "kl_mean": [], "l2_mean": []}

    cond_all = torch.stack(flat_conds, dim=0)
    samp_all = torch.stack(flat_samples, dim=0)
    step_all = torch.tensor(flat_steps, dtype=torch.long)

    with torch.no_grad():
        for i in range(0, len(flat_steps), batch_size):
            cond = cond_all[i : i + batch_size].to(trainer.device)
            sample = samp_all[i : i + batch_size].to(trainer.device)
            t_step = step_all[i : i + batch_size].to(trainer.device)
            B = sample.shape[0]

            alpha_prod_t = trainer.sampler.alpha_prod_t[t_step].view(B, 1, 1)
            beta_prod_t = trainer.sampler.beta_prod_t[t_step].view(B, 1, 1)
            c_orig = trainer.sampler.pred_x0_coeff[t_step].view(B, 1, 1)
            c_curr = trainer.sampler.current_sample_coeff[t_step].view(B, 1, 1)

            n_curr = trainer.noise_pred_net(sample=sample, timestep=t_step, global_cond=cond)
            x0_curr = torch.clamp((sample - torch.sqrt(beta_prod_t) * n_curr) / torch.sqrt(alpha_prod_t), -1.0, 1.0)
            mu_curr = c_orig * x0_curr + c_curr * sample

            n_ref = trainer.ref_noise_pred_net(sample=sample, timestep=t_step, global_cond=cond)
            x0_ref = torch.clamp((sample - torch.sqrt(beta_prod_t) * n_ref) / torch.sqrt(alpha_prod_t), -1.0, 1.0)
            mu_ref = c_orig * x0_ref + c_curr * sample

            sigma = trainer.sampler.sigmas[t_step].clamp(min=min_logprob_std).view(B, 1, 1)
            diff = (mu_curr - mu_ref).view(B, -1)
            l2_sq = torch.sum(diff ** 2, dim=-1)  # (B,)
            var_k = (sigma.view(B) ** 2).clamp(min=1e-8)
            kl_vals = l2_sq / (2.0 * var_k)

            for k_val, kl_v, l2_v in zip(t_step.cpu().tolist(), kl_vals.cpu().tolist(), l2_sq.cpu().tolist()):
                if k_val in by_k_kl:
                    by_k_kl[k_val].append(kl_v)
                    by_k_l2[k_val].append(l2_v)

    ks = sorted(by_k_kl.keys())
    tail_vals = [float(np.mean(by_k_kl[k])) for k in range(1, 11) if by_k_kl.get(k)]
    early_vals = [float(np.mean(by_k_kl[k])) for k in range(11, trainer.sampler.num_timesteps) if by_k_kl.get(k)]
    return {
        "k": ks,
        "kl_mean": [float(np.mean(by_k_kl[k])) if by_k_kl[k] else 0.0 for k in ks],
        "l2_mean": [float(np.mean(by_k_l2[k])) if by_k_l2[k] else 0.0 for k in ks],
        "tail_1_10_kl": float(np.mean(tail_vals)) if tail_vals else 0.0,
        "early_11_99_kl": float(np.mean(early_vals)) if early_vals else 0.0,
    }


def plot_chain_drift(results_by_label: Dict[str, Dict[str, Any]], output_dir: Path) -> None:
    """Plot per-k anchored KL and unscaled mean shift for Nominal vs OOD states."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), dpi=300)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for ax, metric_key, ylabel, title in (
        (axes[0], "kl_mean", r"Anchored $\mathrm{KL}(\pi_\theta \parallel \pi_{\theta_0})|_{s,k}$", "(a) Per-Step Anchored KL Across Chain"),
        (axes[1], "l2_mean", r"Mean Shift $\|\mu_\theta - \mu_{\theta_0}\|_2^2$", "(b) Unscaled Reverse Mean Shift"),
    ):
        ax.axvspan(1, 10, color="gold", alpha=0.18, label=r"Fine-tuned tail $\mathcal{K}_{\mathrm{ft}}=\{1..10\}$")
        for idx, (lbl, grp) in enumerate(results_by_label.items()):
            col = colors[idx % len(colors)]
            nom = grp["nominal"]
            ood = grp["ood_disturbed"]
            ax.plot(ood["k"], ood[metric_key], color=col, linewidth=2.0, linestyle="-", label=f"{lbl} — OOD States")
            ax.plot(nom["k"], nom[metric_key], color=col, linewidth=1.6, linestyle="--", alpha=0.75, label=f"{lbl} — Nominal States")
        ax.set_xlabel("Denoising Step $k$ ($1=$ fine polish, $99=$ coarse noise)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(output_dir / f"chain_drift_profile.{ext}", bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved chain drift plots to {output_dir}")


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Phase 3.2: Per-Step Denoising Chain Drift (k=1..99)")
    parser.add_argument("--config", type=str, default="config/experiments/cond_c_recovery.yaml")
    parser.add_argument("--checkpoints", type=str, nargs="+", required=True, help="LABEL=PATH checkpoint specs")
    parser.add_argument("--n-nominal", type=int, default=20, help="Nominal episodes for probe tuples")
    parser.add_argument("--n-ho-per-phase", type=int, default=15, help="Held-out episodes per phase for OOD probe tuples")
    parser.add_argument("--max-chunks", type=int, default=100, help="Max chunks per state group")
    parser.add_argument("--eval-seed", type=int, default=1234)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="results/phase3_chain_drift")
    args = parser.parse_args(argv)

    cfg_path = resolve_path(args.config)
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)
    # Only 1 env needed for probe collection
    cfg.setdefault("rollout", {})["num_envs"] = 1
    base_ckpt = str(resolve_path(cfg["weights"]["pretrained_checkpoint"]))
    device = args.device or cfg.get("experiment", {}).get("device", "cuda")

    trainer = DPPOTrainer(checkpoint_path=base_ckpt, config=cfg, device=device)
    probe_groups = collect_shared_probe_tuples(
        trainer,
        n_nominal=args.n_nominal,
        n_ho_per_phase=args.n_ho_per_phase,
        eval_seed=args.eval_seed,
        max_chunks_per_group=args.max_chunks,
    )

    results_by_label: Dict[str, Dict[str, Any]] = {}
    for label, ckpt_spec in parse_checkpoint_specs(args.checkpoints):
        ckpt_file = resolve_path(ckpt_spec)
        trainer.load_finetuned_weights(ckpt_file)
        nom_res = evaluate_chain_drift(trainer, probe_groups["nominal"])
        ood_res = evaluate_chain_drift(trainer, probe_groups["ood_disturbed"])
        results_by_label[label] = {"nominal": nom_res, "ood_disturbed": ood_res}
        logger.info(
            f"[{label}] Tail(1..10) KL: Nominal={nom_res['tail_1_10_kl']:.4f}, OOD={ood_res['tail_1_10_kl']:.4f} | "
            f"Early(11..99) KL: Nominal={nom_res['early_11_99_kl']:.4f}, OOD={ood_res['early_11_99_kl']:.4f}"
        )

    out_dir = resolve_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "chain_drift_results.json", "w") as f:
        json.dump({"config": str(cfg_path), "eval_seed": args.eval_seed, "conditions": results_by_label}, f, indent=2)
    plot_chain_drift(results_by_label, out_dir)


if __name__ == "__main__":
    main()

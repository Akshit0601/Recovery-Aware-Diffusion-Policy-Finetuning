#!/usr/bin/env python
"""
Replay specific evaluation scenarios (initial cube pose + phase disturbance) and record videos.

A scenario is fully defined by the eval's `reset_seed` (initial object pose) and its
disturbance (phase, Δx, Δy, Δyaw, delay). This script rebuilds it with the same reset,
disturbance injection, success check and true-DDPM sampling (σ floor 0) as
DPPOTrainer.evaluate(), so the scene is identical to the eval.

The diffusion sampling noise is NOT the eval's: during eval it comes from one RNG stream
shared by 16 parallel envs. Use --trials to replay each scenario with several noise seeds;
a scenario that fails on most trials is a genuinely hard one, one that fails rarely was
sampling noise.

Usage: set CSV_PATH (and anything else) in the parameter block below, then run
  PYTHONPATH=. python -m src.replay_scenario

  - Scenarios: every row of the CSV (an eval_episodes CSV written by evaluate(), or
    persistent_failures.csv). Make a smaller CSV to replay fewer.
  - Policies: CHECKPOINTS, or by default the pretrained policy plus the latest
    dppo_best_iter_*.pt found next to the CSV (same folder, its parent, or a
    dppo_checkpoints/ folder in either).
  - Output: <csv folder>/replays/<csv name>/ with one .mp4 per scenario x policy and
    replay_summary.csv.

Headless server: set MUJOCO_GL=egl (or osmesa) for off-screen rendering.
"""

from __future__ import annotations

import csv
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import imageio
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw

import robomimic.utils.file_utils as FileUtils

from src.dppo.disturbances import PHASE_APPROACHING, PHASE_PRE_GRASP, DisturbanceManager
from src.dppo.trainer import DPPOTrainer

# ==============================================================================
# Parameters (edit directly here)
# ==============================================================================
CSV_PATH = "results_v5/persistent_failures/persistent_failures.csv"  # every row is replayed
CHECKPOINTS: Optional[List[str]] = ["ckpt/v5_dppo_best_iter_60.pt"]  # None = ["pretrained", latest dppo_best_iter_*.pt next to the CSV];
                                         # or e.g. ["pretrained", "results_v2/dppo_checkpoints/dppo_best_iter_100.pt"]
BASE_CHECKPOINT: Optional[str] = None    # base robomimic .pth; None = auto (stored in the DPPO .pt, then config)
CONFIG_PATH = "config/train_dppo.yaml"   # disturbance delays, horizon, pretrained checkpoint path
OUTPUT_DIR: Optional[str] = "results_v5/persistent_failures"  # None = <csv folder>/replays/<csv name>
TRIALS = 3                # noise seeds per scenario and policy
NOISE_SEED = 0            # trial i uses NOISE_SEED + i
MIN_SAMPLING_STD = 0.0    # 0 = true DDPM chain, as in evaluate()
HORIZON: Optional[int] = None  # max env steps; None = rollout.horizon from the config
LOG_POTENTIAL = False     # write per-chunk shaping potential Φ terms to <OUTPUT_DIR>/phi_traces.csv
RECORD_VIDEO = False       # False = only write replay_summary.csv
CAMERAS = ["agentview"]   # several names = side-by-side views, e.g. ["agentview", "robot0_eye_in_hand"]
FRAME_SIZE = 384          # pixels per camera view
VIDEO_SKIP = 2            # write every N-th env step
DEVICE: Optional[str] = None  # None = cuda if available

logger = logging.getLogger("replay")
PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------------------
# Scenario loading
# ------------------------------------------------------------------------------
def _phase_from_regime(regime: str) -> Optional[str]:
    if "approach" in regime:
        return PHASE_APPROACHING
    if "pre" in regime:
        return PHASE_PRE_GRASP
    return None  # nominal


def _default_delay(cfg: Dict[str, Any], regime: str, phase: Optional[str]) -> int:
    """delay_steps from the config's disturbance spec of this regime (train vs held-out)."""
    if phase is None:
        return 0
    split = "held_out" if regime.startswith("ho") else "train"
    key = "approach" if phase == PHASE_APPROACHING else "pre_grasp"
    return int(cfg.get("disturbances", {}).get(split, {}).get(key, {}).get("delay_steps", 0))


def _float(row: Dict[str, str], *names: str, scale: float = 1.0) -> float:
    for n in names:
        if row.get(n, "") not in ("", None):
            return float(row[n]) * scale
    return 0.0


def load_scenarios(csv_path: str, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return one scenario per CSV row as {name, regime, reset_seed, spec (None = nominal)}."""
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    scenarios: List[Dict[str, Any]] = []
    for row in rows:
        regime = row["regime"]
        phase = _phase_from_regime(regime)
        spec = None
        if phase is not None:
            # eval_episodes CSVs store meters (delta_x); persistent_failures.csv stores cm (dx_cm)
            delay = row.get("delay_steps", "")
            spec = {
                "phase": phase,
                "delta_x": _float(row, "delta_x") or _float(row, "dx_cm", scale=0.01),
                "delta_y": _float(row, "delta_y") or _float(row, "dy_cm", scale=0.01),
                "delta_z": 0.0,
                "delta_yaw_deg": _float(row, "delta_yaw_deg", "dyaw_deg"),
                "delay_steps": int(float(delay)) if delay not in ("", None)
                else _default_delay(cfg, regime, phase),
                "mode": "held_out" if regime.startswith("ho") else "train",
            }
        scenarios.append({
            "name": f"{regime}_{row['reset_seed']}",
            "regime": regime,
            "reset_seed": int(row["reset_seed"]),
            "spec": spec,
        })
    if not scenarios:
        raise SystemExit(f"{csv_path} has no rows.")
    return scenarios


def find_finetuned_checkpoint(csv_path: str) -> Optional[str]:
    """Latest dppo_best_iter_*.pt next to the CSV (its folder, parent, or a dppo_checkpoints/ in either)."""
    here = Path(csv_path).resolve().parent
    dirs = [here, here / "dppo_checkpoints", here.parent, here.parent / "dppo_checkpoints"]
    found = [p for d in dirs if d.is_dir() for p in d.glob("dppo_best_iter_*.pt")]
    if not found:
        return None

    def iteration(p: Path) -> int:
        try:
            return int(p.stem.rsplit("_", 1)[-1])
        except ValueError:
            return -1

    return str(max(found, key=iteration))


# ------------------------------------------------------------------------------
# Policy / env setup
# ------------------------------------------------------------------------------
def resolve_base_checkpoint(checkpoints: List[str], cfg: Dict[str, Any], override: Optional[str]) -> str:
    """Base robomimic checkpoint: --base-checkpoint, else one stored in a DPPO .pt, else the config's."""
    candidates = [override] if override else []
    for c in checkpoints:
        if c != "pretrained" and os.path.exists(c):
            loaded = torch.load(c, map_location="cpu", weights_only=False)
            if isinstance(loaded, dict) and "policy_state_dict" in loaded:
                candidates.append(loaded.get("base_checkpoint"))
            else:
                candidates.append(c)  # plain robomimic checkpoint
    candidates.append(cfg.get("weights", {}).get("pretrained_checkpoint"))
    for c in candidates:
        if not c:
            continue
        p = Path(c)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        if p.exists():
            return str(p)
    raise FileNotFoundError(f"No base robomimic checkpoint found among {candidates}; pass --base-checkpoint")


def load_weights(trainer: DPPOTrainer, ckpt: str) -> str:
    """Load `ckpt` into the trainer's policy net; 'pretrained' restores θ_0. Returns a short label."""
    if ckpt == "pretrained":
        trainer.noise_pred_net.load_state_dict(trainer.ref_noise_pred_net.state_dict())
        trainer.noise_pred_net.eval()
        return "pretrained"
    loaded = torch.load(ckpt, map_location="cpu", weights_only=False)
    if isinstance(loaded, dict) and "policy_state_dict" in loaded:
        trainer.load_finetuned_weights(ckpt)
        return Path(ckpt).stem
    # A plain robomimic checkpoint: only valid if it is the base the trainer was built from
    if Path(ckpt).resolve() == Path(trainer.checkpoint_path).resolve():
        return load_weights(trainer, "pretrained")
    raise ValueError(f"{ckpt} is a robomimic checkpoint other than the base; use 'pretrained' or a DPPO .pt")


# ------------------------------------------------------------------------------
# Rendering
# ------------------------------------------------------------------------------
def render_frame(env, cameras: List[str], size: int, lines: List[str], flash: bool) -> np.ndarray:
    views = [env.render(mode="rgb_array", height=size, width=size, camera_name=c) for c in cameras]
    img = Image.fromarray(np.concatenate(views, axis=1).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    pad = 10
    line_h = 14
    draw.rectangle([0, 0, img.width, pad * 2 + line_h * len(lines)], fill=(0, 0, 0))
    for i, text in enumerate(lines):
        draw.text((pad, pad + i * line_h), text, fill=(255, 255, 255))
    if flash:  # red border for the frames right after the disturbance
        draw.rectangle([0, 0, img.width - 1, img.height - 1], outline=(230, 40, 40), width=6)
    return np.asarray(img)


# ------------------------------------------------------------------------------
# One episode (mirrors DPPOTrainer.collect_rollouts for a single env)
# ------------------------------------------------------------------------------
def run_episode(
    trainer: DPPOTrainer,
    env,
    scenario: Dict[str, Any],
    noise_seed: int,
    horizon: int,
    min_sampling_std: float,
    video_path: Optional[Path],
    cameras: List[str],
    size: int,
    video_skip: int,
    label: str,
    phi_log: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    spec = scenario["spec"]
    mgr = DisturbanceManager(trainer.dist_manager.cfg)
    mgr.reset_episode(spec)
    trainer.policy.start_episode()
    obs = trainer._seeded_reset(env, scenario["reset_seed"])
    torch.manual_seed(noise_seed)
    np.random.seed(noise_seed)

    Ta = trainer.algo.algo_config.horizon.action_horizon
    writer = imageio.get_writer(str(video_path), fps=20) if video_path else None
    if spec is None:
        dist_text = "nominal (no disturbance)"
    else:
        dist_text = (f"{spec['phase']} disturbance: dx={100 * spec['delta_x']:+.1f}cm "
                     f"dy={100 * spec['delta_y']:+.1f}cm dyaw={spec['delta_yaw_deg']:+.0f}deg")

    step, success, grasp_step, disturb_step = 0, False, None, None
    done = False
    trace: List[Dict[str, Any]] = []

    def log_phi() -> None:
        if phi_log is not None:
            terms = trainer._potential_terms(env)
            trace.append({"step": step, "phase": mgr.current_phase, "disturbed": int(disturb_step is not None),
                          **{f"phi_{k}": round(v, 5) for k, v in terms.items()},
                          "phi": round(sum(terms.values()), 5)})

    log_phi()
    try:
        while not done and step < horizon:
            ob = trainer.policy._prepare_observation(obs)
            with torch.no_grad():
                actions, _, _ = trainer.sampler.sample_action_chunk_with_trajectory(
                    obs_dict=ob,
                    noise_pred_net=trainer.noise_pred_net,
                    k_ft_set=set(),  # record nothing
                    min_sampling_std=min_sampling_std,
                )
            chunk = actions.detach().cpu().numpy()[0]
            for act in chunk[:Ta]:
                next_obs, r, d, _ = env.step(act)
                step += 1
                mgr.detect_phase(act, r, step_i=step)
                if mgr.should_perturb():
                    if mgr.inject_disturbance(env, action=act) is not None:
                        next_obs = trainer._get_current_stacked_obs(env)
                        disturb_step = step
                res = env.is_success() if hasattr(env, "is_success") else {"task": r >= 1.0}
                is_succ = bool(res.get("task", False)) if isinstance(res, dict) else bool(res)
                obs = next_obs

                if writer is not None and (step % video_skip == 0 or is_succ):
                    status = "SUCCESS" if is_succ else ""
                    lines = [
                        f"{label} | {scenario['name']} | noise seed {noise_seed}",
                        dist_text + (f" @ step {disturb_step}" if disturb_step else ""),
                        f"step {step:3d}  phase: {mgr.current_phase}  {status}",
                    ]
                    flash = disturb_step is not None and step - disturb_step < 12
                    writer.append_data(render_frame(env, cameras, size, lines, flash))

                if is_succ:
                    success, grasp_step, done = True, step, True
                    break
                if d or step >= horizon:
                    done = True
                    break
            log_phi()  # chunk boundary (Φ of the terminal state is logged too; training sets it to 0)
        if writer is not None and success:  # hold the final frame for ~1 s
            last = render_frame(env, cameras, size, [f"{label} | {scenario['name']}", dist_text,
                                                     f"SUCCESS at step {grasp_step}"], False)
            for _ in range(20):
                writer.append_data(last)
    finally:
        if writer is not None:
            writer.close()
    if phi_log is not None:
        for i, row in enumerate(trace):
            phi_log.append({"checkpoint": label, "scenario": scenario["name"], "noise_seed": noise_seed,
                            "success": int(success), "chunk": i, **row})

    return {
        "success": int(success),
        "grasp_step": grasp_step if grasp_step is not None else "",
        "episode_steps": step,
        "disturbance_applied": int(disturb_step is not None),
        "disturb_step": disturb_step if disturb_step is not None else "",
    }


# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    csv_path = str(PROJECT_ROOT / CSV_PATH) if not Path(CSV_PATH).is_absolute() else CSV_PATH
    if CHECKPOINTS:
        checkpoints = list(CHECKPOINTS)
    else:
        checkpoints = ["pretrained"]
        finetuned = find_finetuned_checkpoint(csv_path)
        if finetuned:
            checkpoints.append(finetuned)
        else:
            logger.info("No dppo_best_iter_*.pt found next to the CSV; replaying the pretrained policy only")
    logger.info(f"Policies: {checkpoints}")
    cameras = list(CAMERAS)

    cfg_path = Path(CONFIG_PATH)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("rollout", {})["num_envs"] = 1  # we build our own render-capable env below
    out_dir = Path(OUTPUT_DIR) if OUTPUT_DIR else Path(csv_path).resolve().parent / "replays" / Path(csv_path).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.setdefault("weights", {})["save_dir"] = str(out_dir)  # trainer creates it; keep results/ untouched

    scenarios = load_scenarios(csv_path, cfg)
    logger.info(f"{len(scenarios)} scenarios from {csv_path}")
    base = resolve_base_checkpoint(checkpoints, cfg, BASE_CHECKPOINT)
    device = DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Base checkpoint: {base}")
    trainer = DPPOTrainer(checkpoint_path=base, config=cfg, device=device)

    if not RECORD_VIDEO:
        env = trainer.envs[0]
    else:
        env, _ = FileUtils.env_from_checkpoint(
            ckpt_dict=trainer.ckpt_dict, render=False, render_offscreen=True, verbose=False
        )
        trainer.envs, trainer.env = [env], env
    horizon = HORIZON or int(cfg.get("rollout", {}).get("horizon", 400))

    summary_path = out_dir / "replay_summary.csv"
    fields = ["checkpoint", "scenario", "regime", "reset_seed", "noise_seed", "delta_x", "delta_y",
              "delta_yaw_deg", "delay_steps", "success", "grasp_step", "episode_steps",
              "disturbance_applied", "disturb_step", "video"]
    rows: List[Dict[str, Any]] = []
    phi_rows: List[Dict[str, Any]] = []
    for ckpt in checkpoints:
        label = load_weights(trainer, ckpt)
        for sc in scenarios:
            for t in range(TRIALS):
                noise_seed = NOISE_SEED + t
                video = None if not RECORD_VIDEO else out_dir / f"{sc['name']}__{label}__noise{noise_seed}.mp4"
                res = run_episode(trainer, env, sc, noise_seed, horizon, MIN_SAMPLING_STD,
                                  video, cameras, FRAME_SIZE, VIDEO_SKIP, label,
                                  phi_rows if LOG_POTENTIAL else None)
                spec = sc["spec"] or {}
                rows.append({
                    "checkpoint": label, "scenario": sc["name"], "regime": sc["regime"],
                    "reset_seed": sc["reset_seed"], "noise_seed": noise_seed,
                    "delta_x": spec.get("delta_x", ""), "delta_y": spec.get("delta_y", ""),
                    "delta_yaw_deg": spec.get("delta_yaw_deg", ""), "delay_steps": spec.get("delay_steps", ""),
                    **res, "video": str(video) if video else "",
                })
                logger.info(f"{label:>24s} {sc['name']:<32s} noise {noise_seed}: "
                            f"{'SUCCESS @ ' + str(res['grasp_step']) if res['success'] else 'FAIL'}"
                            f"{'' if res['disturbance_applied'] or sc['spec'] is None else ' (disturbance never triggered)'}")
                with open(summary_path, "w", newline="") as f:  # rewrite after every episode
                    w = csv.DictWriter(f, fieldnames=fields)
                    w.writeheader()
                    w.writerows(rows)
                if LOG_POTENTIAL and phi_rows:
                    with open(out_dir / "phi_traces.csv", "w", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=list(phi_rows[0].keys()))
                        w.writeheader()
                        w.writerows(phi_rows)

    # Per scenario x checkpoint success over trials
    labels = list(dict.fromkeys(r["checkpoint"] for r in rows))
    print(f"\n{'scenario':<34}" + "".join(f"{lab:>26s}" for lab in labels))
    for sc in scenarios:
        cells = []
        for lab in labels:
            s = [r["success"] for r in rows if r["scenario"] == sc["name"] and r["checkpoint"] == lab]
            cells.append(f"{sum(s)}/{len(s)} succeeded")
        print(f"{sc['name']:<34}" + "".join(f"{c:>26s}" for c in cells))
    print(f"\nSummary CSV: {summary_path}")
    if RECORD_VIDEO:
        print(f"Videos:      {out_dir}/*.mp4")


if __name__ == "__main__":
    main()

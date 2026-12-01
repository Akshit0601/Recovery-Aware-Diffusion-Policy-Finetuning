#!/usr/bin/env python
"""
Standalone evaluation with a held-out disturbance set that is disjoint from the training set.

The standard eval (DPPOTrainer.evaluate) draws held-out disturbances uniformly from the
held_out box, which contains the train box, so ~22% of "held-out" episodes are really
in-distribution. This script runs the same 5-regime evaluation, but every held-out draw
that falls inside the matching train box (x, y, yaw) is redrawn until it lies outside.

Pairing with the standard eval (same config, same rl.eval_seed, same n):
  * nominal / train-approach / train-pre-grasp episodes are identical (same plan, same
    reset seeds), so those numbers match `train_dppo --eval-only`.
  * held-out episodes keep their initial object pose and plan order; only the in-box
    disturbances are replaced (column `redrawn` = 1 in the CSV). Redraws use a separate
    RNG, so the global RNG stream, and therefore every reset seed, is unchanged.

Usage:
    PYTHONPATH=. python -m src.eval_disjoint_heldout --checkpoint results/dppo_checkpoints/dppo_best_iter_40.pt
    PYTHONPATH=. python -m src.eval_disjoint_heldout --checkpoint a.pt b.pt pretrained.pth --n 100
    PYTHONPATH=. python -m src.eval_disjoint_heldout --checkpoint a.pt --strict   # outside on ALL of x, y, yaw

Accepts DPPO .pt checkpoints (loaded on top of their base robomimic checkpoint) or a
robomimic .pth (evaluated as-is, e.g. the pretrained baseline).
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml

from src.checkpoint_utils import _torch_load, describe_checkpoint, resolve_path
from src.dppo.disturbances import PHASE_APPROACHING, PHASE_PRE_GRASP, PhaseDisturbanceSpec
from src.dppo.trainer import DPPOTrainer, _get_rng_state, _seed_everything, _set_rng_state

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    force=True,
)
logger = logging.getLogger("eval_disjoint_heldout")

MAX_REDRAWS = 10_000


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="5-regime eval with held-out disturbances disjoint from train")
    p.add_argument("--checkpoint", nargs="+", required=True,
                   help="One or more DPPO .pt or robomimic .pth checkpoints")
    p.add_argument("--config", default="config/train_dppo.yaml",
                   help="Config providing disturbance ranges, num_envs, horizon, eval_seed (default: %(default)s)")
    p.add_argument("--base-checkpoint", default=None,
                   help="Robomimic checkpoint DPPO weights are loaded onto (default: stored path, then repo default)")
    p.add_argument("--n", type=int, default=None, help="Episodes per regime (default: rl.eval_episodes_per_regime)")
    p.add_argument("--eval-seed", type=int, default=None, help="Override rl.eval_seed")
    p.add_argument("--strict", action="store_true",
                   help="Require the draw to be outside the train range on EVERY axis (x, y and yaw), "
                        "not just one of them")
    p.add_argument("--device", default=None, help="cuda / cuda:1 / cpu (default: experiment.device)")
    p.add_argument("--out-dir", default="results/eval_disjoint",
                   help="Outputs go to <out-dir>/<checkpoint-name>/ (default: %(default)s)")
    return p.parse_args()


# --------------------------------------------------------------------------- sampling

def _outside_axes(d: Dict[str, Any], box: PhaseDisturbanceSpec) -> Tuple[bool, bool, bool]:
    return (
        not (box.x_range[0] <= d["delta_x"] <= box.x_range[1]),
        not (box.y_range[0] <= d["delta_y"] <= box.y_range[1]),
        not (box.yaw_range_deg[0] <= d["delta_yaw_deg"] <= box.yaw_range_deg[1]),
    )


def _is_disjoint(d: Dict[str, Any], box: PhaseDisturbanceSpec, strict: bool) -> bool:
    out = _outside_axes(d, box)
    return all(out) if strict else any(out)


def make_disjoint(
    ho_plan: List[Optional[Dict[str, Any]]],
    trainer: DPPOTrainer,
    rng: np.random.Generator,
    strict: bool,
) -> Tuple[List[Optional[Dict[str, Any]]], Dict[str, int]]:
    """Replace in-train-box held-out draws with fresh draws from the held-out box that lie outside it."""
    cfg = trainer.dist_manager.cfg
    boxes = {
        PHASE_APPROACHING: (cfg.ho_approach, cfg.train_approach),
        PHASE_PRE_GRASP: (cfg.ho_pre_grasp, cfg.train_pre_grasp),
    }
    counts = {PHASE_APPROACHING: 0, PHASE_PRE_GRASP: 0}
    new_plan: List[Optional[Dict[str, Any]]] = []
    for spec in ho_plan:
        if spec is None:
            new_plan.append(None)
            continue
        ho_box, train_box = boxes[spec["phase"]]
        spec = dict(spec, redrawn=0)
        if not _is_disjoint(spec, train_box, strict):
            for _ in range(MAX_REDRAWS):
                cand = {
                    "delta_x": float(rng.uniform(*ho_box.x_range)),
                    "delta_y": float(rng.uniform(*ho_box.y_range)),
                    "delta_yaw_deg": float(rng.uniform(*ho_box.yaw_range_deg)),
                }
                if _is_disjoint(cand, train_box, strict):
                    spec.update(cand, redrawn=1)
                    counts[spec["phase"]] += 1
                    break
            else:
                raise ValueError(
                    f"Could not draw a held-out '{spec['phase']}' disturbance outside the train box "
                    f"{train_box} from held-out box {ho_box} (strict={strict})."
                )
        new_plan.append(spec)
    return new_plan, counts


# --------------------------------------------------------------------------- eval

def evaluate_disjoint(trainer: DPPOTrainer, n: int, eval_seed: int, strict: bool) -> Tuple[Dict[str, Any], List[Dict]]:
    """Mirror of DPPOTrainer.evaluate() with a disjoint held-out plan."""
    trainer.noise_pred_net.eval()
    saved_rng = _get_rng_state()
    _seed_everything(eval_seed)
    try:
        # Same global-RNG calls, in the same order, as DPPOTrainer.evaluate().
        train_plan = trainer.dist_manager.plan_episodes(n, n, n, mode="train")
        ho_plan = trainer.dist_manager.plan_episodes(0, n, n, mode="held_out")
        # Redraws come from a separate generator so the global stream (reset seeds) is untouched.
        ho_plan, redraw_counts = make_disjoint(
            ho_plan, trainer, np.random.default_rng([eval_seed, 0xD15]), strict
        )
        train_stats = trainer.collect_rollouts(0, mode="train", min_sampling_std=0.0, episode_plan=train_plan)
        ho_stats = trainer.collect_rollouts(0, mode="held_out", min_sampling_std=0.0, episode_plan=ho_plan)
    finally:
        _set_rng_state(saved_rng)
        trainer.buffer.clear()

    records = trainer._eval_episode_records(train_stats["episodes"], "train", eval_seed, n)
    ho_records = trainer._eval_episode_records(ho_stats["episodes"], "held_out", eval_seed, n)
    cfg = trainer.dist_manager.cfg
    train_boxes = {PHASE_APPROACHING: cfg.train_approach, PHASE_PRE_GRASP: cfg.train_pre_grasp}
    for rec, ep in zip(ho_records, ho_stats["episodes"]):
        spec = ep.get("spec") or {}
        rec["redrawn"] = spec.get("redrawn", 0)
        ox, oy, oyaw = _outside_axes(spec, train_boxes[spec["phase"]])
        rec["outside_axes"] = "".join(a for a, o in zip(("x", "y", "yaw"), (ox, oy, oyaw)) if o)
    for rec in records:
        rec["redrawn"] = 0
        rec["outside_axes"] = ""
    records += ho_records

    metrics = {
        "eval_nominal_success": train_stats["nominal_success_rate"],
        "eval_train_approach_success": train_stats["approach_success_rate"],
        "eval_train_pre_grasp_success": train_stats["pre_grasp_success_rate"],
        "eval_ho_approach_success": ho_stats["approach_success_rate"],
        "eval_ho_pre_grasp_success": ho_stats["pre_grasp_success_rate"],
        "eval_episodes_per_regime": float(n),
    }
    metrics["selection_score"] = trainer._selection_score(metrics)
    metrics["ho_approach_redrawn"] = redraw_counts[PHASE_APPROACHING]
    metrics["ho_pre_grasp_redrawn"] = redraw_counts[PHASE_PRE_GRASP]
    return metrics, records


def build_trainer(cfg: Dict[str, Any], base_ckpt: str, device: str, out_dir: Path) -> DPPOTrainer:
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("weights", {})["save_dir"] = str(out_dir)
    cfg["weights"]["pretrained_checkpoint"] = base_ckpt
    return DPPOTrainer(checkpoint_path=base_ckpt, config=cfg, device=device)


def main() -> None:
    args = parse_args()
    config_path = Path(resolve_path(args.config))
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    rl_cfg = cfg.get("rl", {})
    n = int(args.n or rl_cfg.get("eval_episodes_per_regime", 30))
    eval_seed = int(args.eval_seed if args.eval_seed is not None else rl_cfg.get("eval_seed", 1234))
    device = args.device or cfg.get("experiment", {}).get("device", "cuda")
    out_root = Path(resolve_path(args.out_dir))

    summary_rows = []
    for ckpt_arg in args.checkpoint:
        info = describe_checkpoint(ckpt_arg, args.base_checkpoint)
        name = Path(info["path"]).stem
        out_dir = out_root / name
        out_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(out_dir / "eval.log")
        fh.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S"))
        logging.getLogger().addHandler(fh)
        try:
            base = info["base_checkpoint"] if info["kind"] == "dppo" else info["path"]
            logger.info(f"=== {name} ({info['kind']}, iteration={info['iteration']}) base={base}")
            trainer = build_trainer(cfg, base, device, out_dir)
            if info["kind"] == "dppo":
                # Only the policy is needed; skipping the critic avoids failures when the
                # critic architecture changed between config versions.
                state = _torch_load(info["path"])["policy_state_dict"]
                trainer.noise_pred_net.load_state_dict(state)
                trainer.noise_pred_net.eval()

            metrics, records = evaluate_disjoint(trainer, n, eval_seed, args.strict)
            tag = f"disjoint{'_strict' if args.strict else ''}_seed{eval_seed}_n{n}"
            csv_path = trainer._write_eval_episodes(records, tag)
            payload = {
                "checkpoint": info["path"],
                "kind": info["kind"],
                "iteration": info["iteration"],
                "base_checkpoint": base,
                "config": str(config_path),
                "eval_seed": eval_seed,
                "n_per_regime": n,
                "strict": args.strict,
                "metrics": metrics,
                "episodes_csv": str(csv_path),
            }
            json_path = out_dir / f"{tag}.json"
            with open(json_path, "w") as f:
                json.dump(payload, f, indent=2)
            logger.info(
                f"{name}: Nominal={metrics['eval_nominal_success']:.1f}% "
                f"TrainApp={metrics['eval_train_approach_success']:.1f}% "
                f"TrainPre={metrics['eval_train_pre_grasp_success']:.1f}% "
                f"HO-disjoint App={metrics['eval_ho_approach_success']:.1f}% "
                f"HO-disjoint Pre={metrics['eval_ho_pre_grasp_success']:.1f}% "
                f"score={metrics['selection_score']:.2f} "
                f"(redrawn: app={metrics['ho_approach_redrawn']}/{n}, pre={metrics['ho_pre_grasp_redrawn']}/{n})"
            )
            logger.info(f"Wrote {json_path} and {csv_path}")
            summary_rows.append((name, metrics))
            del trainer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        finally:
            logging.getLogger().removeHandler(fh)
            fh.close()

    hdr = f"{'checkpoint':40s} {'Nom':>6s} {'TrApp':>6s} {'TrPre':>6s} {'HOApp':>6s} {'HOPre':>6s} {'score':>6s}"
    print("\n" + "=" * len(hdr))
    print(f"DISJOINT HELD-OUT EVAL (n={n}/regime, eval_seed={eval_seed}, strict={args.strict})")
    print("=" * len(hdr))
    print(hdr)
    for name, m in summary_rows:
        print(f"{name[:40]:40s} {m['eval_nominal_success']:6.1f} {m['eval_train_approach_success']:6.1f} "
              f"{m['eval_train_pre_grasp_success']:6.1f} {m['eval_ho_approach_success']:6.1f} "
              f"{m['eval_ho_pre_grasp_success']:6.1f} {m['selection_score']:6.2f}")
    print("=" * len(hdr) + "\n")


if __name__ == "__main__":
    main()

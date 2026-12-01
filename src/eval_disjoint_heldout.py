#!/usr/bin/env python
"""
Standalone evaluation with a held-out disturbance set that is disjoint from the training set.

The standard eval (DPPOTrainer.evaluate) draws held-out disturbances uniformly from the
held_out box, which contains the train box, so ~22% of "held-out" episodes are really
in-distribution. This script runs the same 5-regime evaluation, but every held-out draw
that falls inside the matching train box (x, y, yaw) is redrawn until it lies outside.

Pairing with the standard eval (same config, same rl.eval_seed, same n):
  * every episode has the same initial object pose (reset seed) and plan position, so
    `episode_key` joins rows across CSVs;
  * nominal / train-approach / train-pre-grasp episodes have identical scenarios;
  * held-out episodes keep their disturbance unless it was inside the train box, in which
    case it is redrawn (column `redrawn` = 1). Redraws use a separate RNG.
Scenarios are identical; outcomes may still differ episode-by-episode because diffusion
sampling noise depends on --workers / --num-envs (and on the GPU).

Speed: episodes are sharded over up to --workers processes (each with its own envs and a copy
of the policy on the same GPU). Env stepping is single-threaded per process, so throughput
scales with workers up to roughly the number of free CPU cores; within a worker, --num-envs
episodes are denoised in one UNet batch. Workers are reused across checkpoints (weights are
swapped, envs are not rebuilt), and they don't keep PPO rollout data in memory.

Memory safety: workers are started one at a time; each reports its RAM / GPU footprint and
another is added only if it fits with headroom (and --mem-reserve-gb of RAM left free). Each
worker holds --num-envs MuJoCo envs, so lowering --num-envs lowers RAM per worker.

Usage:
    PYTHONPATH=. python -m src.eval_disjoint_heldout --checkpoint results/dppo_v6/dppo_best_iter_40.pt
    PYTHONPATH=. python -m src.eval_disjoint_heldout --checkpoint a.pt b.pt pretrained.pth \\
        --config config/train_dppo_v6.yaml --n 100 --workers 8 --num-envs 16
    PYTHONPATH=. python -m src.eval_disjoint_heldout --checkpoint a.pt --strict   # outside on ALL of x, y, yaw

Accepts DPPO .pt checkpoints (loaded on top of their base robomimic checkpoint) or a
robomimic .pth (evaluated as-is, e.g. the pretrained baseline).
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

from src.checkpoint_utils import describe_checkpoint, resolve_path
from src.dppo.disturbances import (
    PHASE_APPROACHING,
    PHASE_PRE_GRASP,
    DisturbanceConfig,
    DisturbanceManager,
    PhaseDisturbanceSpec,
)

LOG_FMT = "[%(asctime)s] [%(levelname)s] %(message)s"
logger = logging.getLogger("eval_disjoint_heldout")

MAX_REDRAWS = 10_000


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="5-regime eval with held-out disturbances disjoint from train")
    p.add_argument("--checkpoint", nargs="+", required=True,
                   help="One or more DPPO .pt or robomimic .pth checkpoints")
    p.add_argument("--config", default="config/train_dppo.yaml",
                   help="Config providing disturbance ranges, horizon, eval_seed, selection (default: %(default)s)")
    p.add_argument("--base-checkpoint", default=None,
                   help="Robomimic checkpoint DPPO weights are loaded onto (default: stored path, then repo default)")
    p.add_argument("--n", type=int, default=None, help="Episodes per regime (default: rl.eval_episodes_per_regime)")
    p.add_argument("--eval-seed", type=int, default=None, help="Override rl.eval_seed")
    p.add_argument("--strict", action="store_true",
                   help="Require the draw to be outside the train range on EVERY axis (x, y and yaw), "
                        "not just one of them")
    p.add_argument("--sampling", choices=("branch", "paired"), default="branch",
                   help="branch (default): held-out scenarios + reset seeds identical to the `kumaran` "
                        "branch's evals (disjoint_from_train: true). paired: identical to main's standard "
                        "eval except in-train-box held-out draws, which are replaced")
    p.add_argument("--workers", type=int, default=1,
                   help="MAX parallel worker processes (default: %(default)s); about the number of free CPU "
                        "cores is a good value. Workers start one at a time and stop being added once "
                        "another would not fit in free RAM / GPU memory")
    p.add_argument("--mem-reserve-gb", type=float, default=4.0,
                   help="Host RAM to always leave free when deciding whether to add a worker "
                        "(default: %(default)s)")
    p.add_argument("--num-envs", type=int, default=None,
                   help="Envs per worker, denoised in one batch (default: rollout.num_envs from the config)")
    p.add_argument("--device", default=None, help="cuda / cuda:1 / cpu (default: experiment.device)")
    p.add_argument("--out-dir", default="results/eval_disjoint",
                   help="Outputs go to <out-dir>/<checkpoint-name>/ (default: %(default)s)")
    return p.parse_args()


# --------------------------------------------------------------------------- planning

def _outside_axes(d: Dict[str, Any], box: PhaseDisturbanceSpec) -> Tuple[bool, bool, bool]:
    return (
        not (box.x_range[0] <= d["delta_x"] <= box.x_range[1]),
        not (box.y_range[0] <= d["delta_y"] <= box.y_range[1]),
        not (box.yaw_range_deg[0] <= d["delta_yaw_deg"] <= box.yaw_range_deg[1]),
    )


def _is_disjoint(d: Dict[str, Any], box: PhaseDisturbanceSpec, strict: bool) -> bool:
    out = _outside_axes(d, box)
    return all(out) if strict else any(out)


def _train_boxes(cfg: DisturbanceConfig) -> Dict[str, PhaseDisturbanceSpec]:
    return {PHASE_APPROACHING: cfg.train_approach, PHASE_PRE_GRASP: cfg.train_pre_grasp}


def make_disjoint(
    ho_plan: List[Optional[Dict[str, Any]]],
    cfg: DisturbanceConfig,
    rng: np.random.Generator,
    strict: bool,
) -> Tuple[List[Optional[Dict[str, Any]]], Dict[str, int]]:
    """Replace in-train-box held-out draws with fresh draws from the held-out box that lie outside it."""
    ho_boxes = {PHASE_APPROACHING: cfg.ho_approach, PHASE_PRE_GRASP: cfg.ho_pre_grasp}
    train_boxes = _train_boxes(cfg)
    counts = {PHASE_APPROACHING: 0, PHASE_PRE_GRASP: 0}
    new_plan: List[Optional[Dict[str, Any]]] = []
    for spec in ho_plan:
        if spec is None:
            new_plan.append(None)
            continue
        ho_box, train_box = ho_boxes[spec["phase"]], train_boxes[spec["phase"]]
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


def _branch_heldout_plan(
    n: int, cfg: DisturbanceConfig, strict: bool
) -> Tuple[List[Optional[Dict[str, Any]]], Dict[str, int]]:
    """
    Held-out plan exactly as the `kumaran` branch's DisturbanceManager.plan_episodes builds it
    (disjoint_from_train: true): rejection-sample (dx, dy, dyaw) from the global np.random
    stream until the draw is outside the train box, then shuffle with np.random.permutation.
    Must be called with the global RNG positioned right after the train plan.
    """
    counts = {PHASE_APPROACHING: 0, PHASE_PRE_GRASP: 0}
    plan: List[Optional[Dict[str, Any]]] = []
    for phase, spec, train_spec in (
        (PHASE_APPROACHING, cfg.ho_approach, cfg.train_approach),
        (PHASE_PRE_GRASP, cfg.ho_pre_grasp, cfg.train_pre_grasp),
    ):
        for _ in range(n):
            for attempt in range(1000):  # same cap as the branch
                d = {
                    "delta_x": float(np.random.uniform(*spec.x_range)),
                    "delta_y": float(np.random.uniform(*spec.y_range)),
                    "delta_yaw_deg": float(np.random.uniform(*spec.yaw_range_deg)),
                }
                if _is_disjoint(d, train_spec, strict):
                    break
            else:
                raise ValueError(f"Could not sample disjoint held-out disturbance for '{phase}'")
            counts[phase] += int(attempt > 0)
            plan.append({
                "phase": phase,
                "delta_x": d["delta_x"],
                "delta_y": d["delta_y"],
                "delta_z": 0.0,
                "delta_yaw_deg": d["delta_yaw_deg"],
                "delay_steps": spec.delay_steps,
                "mode": "held_out",
                "redrawn": int(attempt > 0),
            })
    indices = np.random.permutation(len(plan))
    return [plan[i] for i in indices], counts


def build_eval_items(
    cfg: Dict[str, Any], n: int, eval_seed: int, strict: bool, sampling: str = "branch"
) -> Tuple[List[Dict[str, Any]], Dict[str, int], DisturbanceConfig]:
    """
    Reproduce exactly the global-RNG calls the trainer's evaluate() makes, in order:
    train plan, held-out plan, train reset seeds, held-out reset seeds (rollouts themselves
    do not consume the global numpy RNG). Returns one item per episode.

    sampling="branch": held-out plan drawn as on the `kumaran` branch (redraws consume the
      global stream), so every scenario and reset seed matches that branch's evals.
    sampling="paired": held-out plan drawn as on `main` (no disjointness), then in-box draws
      are replaced from a separate RNG, so every scenario and reset seed matches main's evals
      except the replaced disturbances.
    """
    dist_cfg = dict(cfg.get("disturbances", {}) or {})
    dist_cfg.pop("disjoint_from_train", None)  # branch-only key; main's parser rejects it
    dcfg = DisturbanceConfig.from_config(rollout_cfg=cfg.get("rollout", {}), dist_cfg=dist_cfg)
    dm = DisturbanceManager(dcfg)
    saved = np.random.get_state()
    np.random.seed(eval_seed)
    try:
        train_plan = dm.plan_episodes(n, n, n, mode="train")
        if sampling == "branch":
            ho_plan, redraw_counts = _branch_heldout_plan(n, dcfg, strict)
        else:
            ho_plan = dm.plan_episodes(0, n, n, mode="held_out")
        train_seeds = np.random.randint(0, 2**31 - 1, size=len(train_plan))
        ho_seeds = np.random.randint(0, 2**31 - 1, size=len(ho_plan))
    finally:
        np.random.set_state(saved)
    if sampling != "branch":
        ho_plan, redraw_counts = make_disjoint(ho_plan, dcfg, np.random.default_rng([eval_seed, 0xD15]), strict)

    items = []
    for mode, plan, seeds in (("train", train_plan, train_seeds), ("held_out", ho_plan, ho_seeds)):
        for i, (spec, seed) in enumerate(zip(plan, seeds)):
            items.append({"gidx": len(items), "mode": mode, "local_idx": i, "spec": spec, "seed": int(seed)})
    return items, redraw_counts, dcfg


# --------------------------------------------------------------------------- workers

def _worker_main(wid: int, cfg: Dict[str, Any], device: str, work_dir: str, task_q, result_q) -> None:
    """Long-lived worker: builds one trainer per base checkpoint and evaluates shards of episodes."""
    logging.basicConfig(level=logging.INFO, format=f"[w{wid}] {LOG_FMT}", datefmt="%H:%M:%S", force=True)
    import torch
    from src.checkpoint_utils import _torch_load
    from src.dppo.trainer import DPPOTrainer, _seed_everything

    torch.backends.cudnn.benchmark = True
    torch.set_num_threads(1)  # one core per worker; parallelism comes from the processes
    cache: Dict[str, Tuple[Any, Dict[str, Any]]] = {}

    def get_trainer(base: str) -> Tuple[Any, Dict[str, Any]]:
        if base not in cache:
            c = copy.deepcopy(cfg)
            c.setdefault("weights", {})["save_dir"] = work_dir
            c["weights"]["pretrained_checkpoint"] = base
            c.setdefault("experiment", {})["seed"] = None  # eval seeds below
            trainer = DPPOTrainer(checkpoint_path=base, config=c, device=device)
            # Eval only needs per-episode outcomes; don't accumulate the denoising chain of
            # every step in RAM (that is what PPO updates need, and it grows with n).
            trainer.buffer.add_step_to = lambda *a, **k: None
            trainer.buffer.finish_episode_obj = lambda *a, **k: None
            orig = {k: v.detach().clone() for k, v in trainer.noise_pred_net.state_dict().items()}
            cache[base] = (trainer, orig)
        return cache[base]

    while True:
        task = task_q.get()
        if task is None:
            return
        try:
            if "init" in task:
                # Build envs + policy now so the parent can measure this worker's footprint
                # before deciding whether another worker fits.
                get_trainer(task["init"])
                gpu_free = gpu_total = gpu_used = 0
                if torch.cuda.is_available() and str(device).startswith("cuda"):
                    gpu_free, gpu_total = torch.cuda.mem_get_info(torch.device(device))
                    gpu_used = torch.cuda.memory_reserved(torch.device(device))
                result_q.put({"wid": wid, "ready": True, "rss": _rss_bytes(), "gpu_used": gpu_used,
                              "gpu_free": gpu_free, "gpu_total": gpu_total, "error": None})
                continue
            info, base, items, seed = task["info"], task["base"], task["items"], task["seed"]
            trainer, orig = get_trainer(base)
            if info["kind"] == "dppo":
                # Only the policy is needed; skipping the critic avoids failures when the
                # critic architecture changed between config versions.
                trainer.noise_pred_net.load_state_dict(_torch_load(info["path"])["policy_state_dict"])
            else:
                trainer.noise_pred_net.load_state_dict(orig)
            trainer.noise_pred_net.eval()

            t0 = time.time()
            if items:
                _seed_everything(seed)
                stats = trainer.collect_rollouts(
                    0,
                    min_sampling_std=0.0,
                    episode_plan=[it["spec"] for it in items],
                    reset_seeds=[it["seed"] for it in items],
                )
                trainer.buffer.clear()
                episodes = stats["episodes"]
                for ep in episodes:
                    ep["gidx"] = items[ep["plan_idx"]]["gidx"]
            else:
                episodes = []
            result_q.put({"wid": wid, "episodes": episodes, "secs": time.time() - t0, "rss": _rss_bytes(),
                          "error": None})
        except Exception:
            result_q.put({"wid": wid, "episodes": None, "secs": 0.0, "error": traceback.format_exc()})


def _rss_bytes() -> int:
    """Current resident memory of this process (Linux); 0 if unavailable."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def _mem_available_bytes() -> Optional[int]:
    """MemAvailable from /proc/meminfo (Linux), or None if unknown."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


GB = 1024 ** 3


class WorkerPool:
    """
    Starts workers ONE AT A TIME. Each worker builds its envs and policy, reports its RAM / GPU
    footprint, and the next worker is only started if another one of that size (plus headroom)
    still fits in free RAM and GPU memory. So --workers is an upper bound, never an OOM.
    """

    HEADROOM = 1.5  # footprint multiplier: rollouts grow a worker beyond its post-init size

    def __init__(self, max_workers: int, cfg: Dict[str, Any], device: str, work_dir: Path, init_base: str,
                 reserve_gb: float):
        import torch.multiprocessing as mp

        self.ctx = mp.get_context("spawn")  # CUDA cannot be re-initialised in forked children
        self.result_q = self.ctx.Queue()
        self.task_qs: List[Any] = []
        self.procs: List[Any] = []
        reserve = reserve_gb * GB
        try:
            for w in range(max_workers):
                q = self.ctx.Queue()
                p = self.ctx.Process(target=_worker_main, args=(w, cfg, device, str(work_dir), q, self.result_q),
                                     daemon=True)
                p.start()
                self.task_qs.append(q)
                self.procs.append(p)
                q.put({"init": init_base})
                r = self._get(expect=1)[0]
                avail = _mem_available_bytes()
                need_ram = self.HEADROOM * r["rss"]
                need_gpu = self.HEADROOM * r["gpu_used"]
                logger.info(
                    f"Worker {w} ready: RSS={r['rss'] / GB:.2f} GB, GPU reserved={r['gpu_used'] / GB:.2f} GB; "
                    f"free RAM={'?' if avail is None else f'{avail / GB:.1f} GB'}, "
                    f"free GPU={r['gpu_free'] / GB:.1f}/{r['gpu_total'] / GB:.1f} GB"
                )
                if w + 1 >= max_workers:
                    break
                if avail is None:
                    logger.warning("Cannot read /proc/meminfo; not starting more workers to be safe.")
                    break
                # Every running worker may still grow to HEADROOM x its post-init size.
                growth = (self.HEADROOM - 1.0) * r["rss"] * len(self.procs)
                if avail - growth - need_ram < reserve:
                    logger.warning(
                        f"Stopping at {len(self.procs)} worker(s): another needs ~{need_ram / GB:.1f} GB RAM, "
                        f"only {avail / GB:.1f} GB free (keeping {reserve_gb:.1f} GB reserve)."
                    )
                    break
                if r["gpu_total"] and r["gpu_free"] - need_gpu < 0.5 * GB:
                    logger.warning(
                        f"Stopping at {len(self.procs)} worker(s): not enough free GPU memory for another."
                    )
                    break
        except BaseException:
            self.close()
            raise
        self.n = len(self.procs)

    def _get(self, expect: int) -> List[Dict[str, Any]]:
        results = []
        while len(results) < expect:
            try:
                r = self.result_q.get(timeout=30)
            except Exception:
                dead = [w for w, p in enumerate(self.procs) if not p.is_alive()]
                if dead:
                    raise RuntimeError(f"Worker(s) {dead} died (killed for out-of-memory? see log above)")
                continue
            if r["error"]:
                raise RuntimeError(f"Worker {r['wid']} failed:\n{r['error']}")
            results.append(r)
        return results

    def run(self, tasks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        assert len(tasks) == len(self.task_qs)
        for q, t in zip(self.task_qs, tasks):
            q.put(t)
        return self._get(expect=len(tasks))

    def close(self) -> None:
        for q in self.task_qs:
            q.put(None)
        for p in self.procs:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()


# --------------------------------------------------------------------------- aggregation

def _rate(eps: List[Dict[str, Any]], phase: str) -> float:
    sel = [e for e in eps if e["phase_type"] == phase]
    return sum(e["success"] for e in sel) / len(sel) * 100.0 if sel else 0.0


def aggregate(
    episodes: List[Dict[str, Any]], items: List[Dict[str, Any]], dcfg: DisturbanceConfig,
    rl_cfg: Dict[str, Any], n: int, eval_seed: int,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    from src.dppo.trainer import DPPOTrainer

    by_mode: Dict[str, List[Dict[str, Any]]] = {"train": [], "held_out": []}
    for ep in episodes:
        it = items[ep["gidx"]]
        ep = dict(ep, plan_idx=it["local_idx"])
        by_mode[it["mode"]].append(ep)
    for eps in by_mode.values():
        eps.sort(key=lambda e: e["plan_idx"])
    tr, ho = by_mode["train"], by_mode["held_out"]
    if len(tr) != 3 * n or len(ho) != 2 * n:
        raise RuntimeError(f"Expected {3 * n} train / {2 * n} held-out episodes, got {len(tr)} / {len(ho)}")

    records = DPPOTrainer._eval_episode_records(tr, "train", eval_seed, n)
    for rec in records:
        rec["redrawn"], rec["outside_axes"] = 0, ""
    boxes = _train_boxes(dcfg)
    for rec, ep in zip(DPPOTrainer._eval_episode_records(ho, "held_out", eval_seed, n), ho):
        spec = ep["spec"]
        out = _outside_axes(spec, boxes[spec["phase"]])
        rec["redrawn"] = spec.get("redrawn", 0)
        rec["outside_axes"] = "".join(a for a, o in zip(("x", "y", "yaw"), out) if o)
        records.append(rec)

    metrics = {
        "eval_nominal_success": _rate(tr, "nominal"),
        "eval_train_approach_success": _rate(tr, PHASE_APPROACHING),
        "eval_train_pre_grasp_success": _rate(tr, PHASE_PRE_GRASP),
        "eval_ho_approach_success": _rate(ho, PHASE_APPROACHING),
        "eval_ho_pre_grasp_success": _rate(ho, PHASE_PRE_GRASP),
        "eval_episodes_per_regime": float(n),
    }
    sel = SimpleNamespace(
        selection_mode=str(rl_cfg.get("selection", "pareto")),
        selection_nominal_floor=float(rl_cfg.get("selection_nominal_floor", 0.0)),
    )
    metrics["selection_score"] = DPPOTrainer._selection_score(sel, metrics)
    # The kumaran branch's (and main's "pareto") score, for comparison with that branch's numbers.
    metrics["score_pareto"] = (
        0.4 * metrics["eval_nominal_success"]
        + 0.3 * metrics["eval_ho_approach_success"]
        + 0.3 * metrics["eval_ho_pre_grasp_success"]
    )
    return metrics, records


def _write_csv(records: List[Dict[str, Any]], path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)


# --------------------------------------------------------------------------- main

def main() -> None:
    logging.basicConfig(level=logging.INFO, format=LOG_FMT, datefmt="%H:%M:%S", force=True)
    args = parse_args()
    config_path = Path(resolve_path(args.config))
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    rl_cfg = cfg.get("rl", {})
    # Branch configs carry disturbances.disjoint_from_train, which main's trainer rejects.
    if isinstance(cfg.get("disturbances"), dict):
        cfg["disturbances"].pop("disjoint_from_train", None)
    n = int(args.n or rl_cfg.get("eval_episodes_per_regime", 30))
    eval_seed = int(args.eval_seed if args.eval_seed is not None else rl_cfg.get("eval_seed", 1234))
    device = args.device or cfg.get("experiment", {}).get("device", "cuda")
    out_root = Path(resolve_path(args.out_dir))
    out_root.mkdir(parents=True, exist_ok=True)

    n_total = 5 * n
    workers = max(1, min(args.workers, n_total))
    # Each worker only needs as many envs as it has episodes.
    num_envs = args.num_envs or int(cfg.get("rollout", {}).get("num_envs", 1))
    num_envs = max(1, min(num_envs, -(-n_total // workers)))
    cfg.setdefault("rollout", {})["num_envs"] = num_envs

    # Resolve checkpoints up front so a bad path fails before workers spin up.
    infos = [describe_checkpoint(c, args.base_checkpoint) for c in args.checkpoint]
    items, redraw_counts, dcfg = build_eval_items(cfg, n, eval_seed, args.strict, args.sampling)
    logger.info(
        f"{len(infos)} checkpoint(s), n={n}/regime ({n_total} episodes each), eval_seed={eval_seed}, "
        f"strict={args.strict}, sampling={args.sampling}, max workers={workers}, num_envs/worker={num_envs}, device={device}, "
        f"redrawn held-out: approach={redraw_counts[PHASE_APPROACHING]}/{n}, "
        f"pre-grasp={redraw_counts[PHASE_PRE_GRASP]}/{n}"
    )

    first = infos[0]
    init_base = first["base_checkpoint"] if first["kind"] == "dppo" else first["path"]
    pool = WorkerPool(workers, cfg, device, out_root / "_worker_tmp", init_base, args.mem_reserve_gb)
    workers = pool.n
    logger.info(f"Running with {workers} worker(s)")
    # Interleave regimes across workers so every shard has a similar mix of episode lengths.
    shards = [items[w::workers] for w in range(workers)]
    summary_rows = []
    try:
        for info in infos:
            name = Path(info["path"]).stem
            base = info["base_checkpoint"] if info["kind"] == "dppo" else info["path"]
            logger.info(f"=== {name} ({info['kind']}, iteration={info['iteration']}) base={base}")
            t0 = time.time()
            results = pool.run([
                {"info": info, "base": base, "items": shards[w], "seed": eval_seed * 1000 + w}
                for w in range(workers)
            ])
            wall = time.time() - t0
            episodes = [ep for r in results for ep in r["episodes"]]
            metrics, records = aggregate(episodes, items, dcfg, rl_cfg, n, eval_seed)
            metrics["ho_approach_redrawn"] = redraw_counts[PHASE_APPROACHING]
            metrics["ho_pre_grasp_redrawn"] = redraw_counts[PHASE_PRE_GRASP]

            out_dir = out_root / name
            out_dir.mkdir(parents=True, exist_ok=True)
            tag = f"disjoint_{args.sampling}{'_strict' if args.strict else ''}_seed{eval_seed}_n{n}"
            csv_path = out_dir / f"{tag}.csv"
            _write_csv(records, csv_path)
            json_path = out_dir / f"{tag}.json"
            with open(json_path, "w") as f:
                json.dump({
                    "checkpoint": info["path"],
                    "kind": info["kind"],
                    "iteration": info["iteration"],
                    "base_checkpoint": base,
                    "config": str(config_path),
                    "eval_seed": eval_seed,
                    "n_per_regime": n,
                    "strict": args.strict,
                    "sampling": args.sampling,
                    "workers": workers,
                    "num_envs_per_worker": num_envs,
                    "wall_seconds": round(wall, 1),
                    "metrics": metrics,
                    "episodes_csv": str(csv_path),
                }, f, indent=2)
            logger.info(
                f"{name}: Nominal={metrics['eval_nominal_success']:.1f}% "
                f"TrainApp={metrics['eval_train_approach_success']:.1f}% "
                f"TrainPre={metrics['eval_train_pre_grasp_success']:.1f}% "
                f"HO-disjoint App={metrics['eval_ho_approach_success']:.1f}% "
                f"HO-disjoint Pre={metrics['eval_ho_pre_grasp_success']:.1f}% "
                f"score={metrics['selection_score']:.2f} pareto={metrics['score_pareto']:.2f} [{wall:.0f}s; worker busy "
                f"{min(r['secs'] for r in results):.0f}-{max(r['secs'] for r in results):.0f}s]"
            )
            logger.info(f"Wrote {json_path} and {csv_path}")
            summary_rows.append((name, metrics))
    finally:
        pool.close()

    hdr = f"{'checkpoint':40s} {'Nom':>6s} {'TrApp':>6s} {'TrPre':>6s} {'HOApp':>6s} {'HOPre':>6s} {'score':>6s} {'pareto':>6s}"
    print("\n" + "=" * len(hdr))
    print(f"DISJOINT HELD-OUT EVAL (n={n}/regime, eval_seed={eval_seed}, strict={args.strict}, sampling={args.sampling})")
    print("=" * len(hdr))
    print(hdr)
    for name, m in summary_rows:
        print(f"{name[:40]:40s} {m['eval_nominal_success']:6.1f} {m['eval_train_approach_success']:6.1f} "
              f"{m['eval_train_pre_grasp_success']:6.1f} {m['eval_ho_approach_success']:6.1f} "
              f"{m['eval_ho_pre_grasp_success']:6.1f} {m['selection_score']:6.2f} {m['score_pareto']:6.2f}")
    print("=" * len(hdr) + "\n")


if __name__ == "__main__":
    main()

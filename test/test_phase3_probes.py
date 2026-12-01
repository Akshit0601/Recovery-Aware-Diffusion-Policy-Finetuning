"""
CPU-only unit tests for Phase 3 mechanistic probes and training/benchmark plotters:
  - DDPMSampler return_full_chunk=True
  - src/eval_action_ood.py (RMS NN distance, paired joint t_grasp, summarization, plotting)
  - src/eval_chain_drift.py (per-k drift math & plotting)
  - src/eval_post_grasp_slip.py (PostGraspSlipRunner termination, z-drop, summary, plotting)
  - src/plot_training_curves.py (Wilson CIs, metrics.jsonl parsing, figure rendering)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest
import torch

from src.dppo.disturbances import PHASE_APPROACHING, PHASE_PRE_GRASP
from src.dppo.sampler import DDPMSampler
from src.eval_action_ood import (
    compute_paired_joint_grasp_steps,
    compute_rms_nn_distances,
    parse_checkpoint_specs as parse_ood_specs,
    plot_action_ood_figures,
    summarize_condition,
)
from src.eval_chain_drift import evaluate_chain_drift, plot_chain_drift
from src.eval_post_grasp_slip import (
    PostGraspSlipRunner,
    parse_checkpoint_specs as parse_slip_specs,
    plot_post_grasp_slip,
    wilson_ci,
)
from src.plot_training_curves import (
    compute_pareto_score,
    format_markdown_table,
    load_run_dir,
    main as plot_curves_main,
    rolling_mean,
    wilson_ci_from_pct,
)


# ---------------------------------------------------------------------------
# Helpers: Lightweight CPU mocks (no Robosuite / MuJoCo / MPS GPU required)
# ---------------------------------------------------------------------------


class _DummyScheduler:
    def __init__(self, num_train_timesteps: int = 12):
        betas = torch.linspace(1e-4, 0.02, num_train_timesteps, dtype=torch.float32)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = alphas_cumprod
        self.timesteps = torch.arange(num_train_timesteps - 1, -1, -1, dtype=torch.long)

    def set_timesteps(self, num_inference_steps: int) -> None:
        self.timesteps = torch.arange(num_inference_steps - 1, -1, -1, dtype=torch.long)


class _DummyObsEncoder(torch.nn.Module):
    def forward(self, obs: Dict[str, torch.Tensor], goal: Any = None) -> torch.Tensor:
        return obs["obs"]


class _ConstantNet(torch.nn.Module):
    def __init__(self, value: float = 0.0):
        super().__init__()
        self.value = float(value)

    def forward(self, sample: torch.Tensor, timestep: torch.Tensor, global_cond: torch.Tensor) -> torch.Tensor:
        return torch.full_like(sample, self.value)


def _make_dummy_sampler(
    To: int = 2, Tp: int = 16, Ta: int = 8, Da: int = 7, num_steps: int = 12
) -> DDPMSampler:
    net = _ConstantNet(0.0)
    return DDPMSampler(
        noise_scheduler=_DummyScheduler(num_train_timesteps=num_steps),
        obs_encoder=_DummyObsEncoder(),
        noise_pred_net=net,
        obs_shapes={"obs": (4,)},
        device=torch.device("cpu"),
        num_timesteps=num_steps,
        prediction_horizon=Tp,
        action_horizon=Ta,
        observation_horizon=To,
        action_dim=Da,
    )


# ---------------------------------------------------------------------------
# 1. DDPMSampler return_full_chunk=True
# ---------------------------------------------------------------------------


def test_sampler_return_full_chunk_shapes() -> None:
    sampler = _make_dummy_sampler(To=2, Tp=16, Ta=8, Da=7, num_steps=12)
    net = _ConstantNet(0.0)
    obs_dict = {"obs": torch.zeros(2, 2, 4, dtype=torch.float32)}

    # Default backwards-compatible 3-tuple
    out3 = sampler.sample_action_chunk_with_trajectory(
        obs_dict=obs_dict, noise_pred_net=net, k_ft_set={1, 2}, min_sampling_std=0.0
    )
    assert len(out3) == 3
    exec_actions, obs_cond, transitions = out3
    assert exec_actions.shape == (2, 8, 7)
    assert obs_cond.shape == (2, 8)
    assert len(transitions) == 2

    # Extended 4-tuple with full (B, Tp, Da) action chunk
    out4 = sampler.sample_action_chunk_with_trajectory(
        obs_dict=obs_dict,
        noise_pred_net=net,
        k_ft_set={1},
        min_sampling_std=0.0,
        return_full_chunk=True,
    )
    assert len(out4) == 4
    exec_actions4, obs_cond4, transitions4, full_chunk = out4
    assert full_chunk.shape == (2, 16, 7)
    assert exec_actions4.shape == (2, 8, 7)
    assert torch.allclose(exec_actions4, full_chunk[:, 1:9, :])


# ---------------------------------------------------------------------------
# 2. Action-Chunk OOD Probe (src/eval_action_ood.py)
# ---------------------------------------------------------------------------


def test_action_ood_rms_nn_and_summary(tmp_path: Path) -> None:
    assert parse_ood_specs(["A=pretrained", "C=results/c.pt"]) == [
        ("A", "pretrained"),
        ("C", "results/c.pt"),
    ]

    dim = 112
    ref = torch.zeros(3, dim, dtype=torch.float32)
    ref[1] = 1.0
    ref[2] = -0.5

    queries = np.stack(
        [
            np.zeros(dim, dtype=np.float32),       # exact match -> 0.0
            np.full(dim, 1.5, dtype=np.float32),   # distance 0.5 per coord -> RMS = 0.5
        ],
        axis=0,
    )
    dists = compute_rms_nn_distances(queries, ref, batch_size=2)
    assert dists.shape == (2,)
    assert abs(float(dists[0]) - 0.0) < 1e-6
    assert abs(float(dists[1]) - 0.5) < 1e-5

    # Synthetic episode records for summary, paired t_grasp, and plotting
    def _make_eps(grasp_offset: int, reopen_flag: bool) -> List[Dict[str, Any]]:
        return [
            {
                "plan_idx": 0,
                "phase_type": PHASE_APPROACHING,
                "success": True,
                "horizon": 70 + grasp_offset,
                "grasp_step": 70 + grasp_offset,
                "t_pert": 20,
                "in_box": False,
                "shift_m": 0.05,
                "reopened_gripper": False,
                "full_chunks": [np.zeros(dim, dtype=np.float32), np.full(dim, 0.2, dtype=np.float32)],
                "chunk_steps": [16, 24],
            },
            {
                "plan_idx": 1,
                "phase_type": PHASE_PRE_GRASP,
                "success": True,
                "horizon": 85 + grasp_offset,
                "grasp_step": 85 + grasp_offset,
                "t_pert": 35,
                "in_box": False,
                "shift_m": 0.06,
                "reopened_gripper": reopen_flag,
                "full_chunks": [np.full(dim, 0.1, dtype=np.float32), np.full(dim, 0.3, dtype=np.float32)],
                "chunk_steps": [32, 40],
            },
        ]

    res_a = summarize_condition(_make_eps(grasp_offset=10, reopen_flag=False), ref_bank_tensor=ref)
    res_c = summarize_condition(_make_eps(grasp_offset=0, reopen_flag=True), ref_bank_tensor=ref)

    assert res_a["ho_pre_grasp"]["gripper_reopen_rate"] == pytest.approx(0.0)
    assert res_c["ho_pre_grasp"]["gripper_reopen_rate"] == pytest.approx(100.0)
    assert "full_chunks" not in res_a["episodes"][0]

    paired = compute_paired_joint_grasp_steps({"A": res_a, "C": res_c})
    assert paired[PHASE_APPROACHING]["n_jointly_solved"] == 1
    assert paired[PHASE_APPROACHING]["mean_grasp_step"]["A"] == pytest.approx(80.0)
    assert paired[PHASE_APPROACHING]["mean_grasp_step"]["C"] == pytest.approx(70.0)

    plot_action_ood_figures({"A": res_a, "C": res_c}, tmp_path)
    assert (tmp_path / "action_ood_analysis.png").exists()
    assert (tmp_path / "action_ood_analysis.pdf").exists()


# ---------------------------------------------------------------------------
# 3. Chain Drift Probe (src/eval_chain_drift.py)
# ---------------------------------------------------------------------------


def test_chain_drift_eval_and_plot(tmp_path: Path) -> None:
    sampler = _make_dummy_sampler(To=2, Tp=4, Ta=2, Da=2, num_steps=15)

    fake_trainer = SimpleNamespace(
        device=torch.device("cpu"),
        sampler=sampler,
        noise_pred_net=_ConstantNet(0.15),
        ref_noise_pred_net=_ConstantNet(0.0),
    )

    probe_chunks = [
        {
            "obs_cond": torch.zeros(8, dtype=torch.float32),
            "transitions": [
                {"timestep": k, "sample": torch.zeros(4, 2, dtype=torch.float32)}
                for k in range(1, 15)
            ],
        }
    ]
    res = evaluate_chain_drift(fake_trainer, probe_chunks, min_logprob_std=0.1, batch_size=8)
    assert res["k"] == list(range(1, 15))
    assert len(res["kl_mean"]) == 14
    assert all(v >= 0.0 for v in res["kl_mean"])
    assert res["tail_1_10_kl"] > 0.0

    # Zero drift when fine-tuned == ref
    fake_trainer.noise_pred_net = _ConstantNet(0.0)
    res_zero = evaluate_chain_drift(fake_trainer, probe_chunks, min_logprob_std=0.1)
    assert max(res_zero["kl_mean"]) == pytest.approx(0.0, abs=1e-7)

    plot_chain_drift({"CondC": {"nominal": res_zero, "ood_disturbed": res}}, tmp_path)
    assert (tmp_path / "chain_drift_profile.png").exists()
    assert (tmp_path / "chain_drift_profile.pdf").exists()


# ---------------------------------------------------------------------------
# 4. Post-Grasp Slip Transfer Probe (src/eval_post_grasp_slip.py)
# ---------------------------------------------------------------------------


class _FakeSlipEnv:
    """Minimal mock env with pose state for PostGraspSlipRunner unit testing."""

    def __init__(self, init_z: float = 0.82):
        self.pos = np.array([0.0, 0.0, init_z], dtype=float)
        self.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)


def test_post_grasp_slip_termination_and_z_drop(tmp_path: Path) -> None:
    specs = parse_slip_specs(["CondA=pretrained", "CondC=results/c.pt"])
    assert specs[0][0] == "CondA" and specs[0][1].endswith(".pth")
    assert specs[1] == ("CondC", "results/c.pt")

    fake_env = _FakeSlipEnv(init_z=0.825)
    runner = PostGraspSlipRunner(
        policy=object(),
        env=fake_env,
        perturb_step_delay=5,
        xy_range=0.04,
        yaw_range=30.0,
        seed=1234,
        output_dir=str(tmp_path),
    )

    # Patch pose getter/setter to operate on fake_env directly
    runner.get_object_pose = lambda: (fake_env.pos.copy(), fake_env.quat.copy())  # type: ignore[method-assign]

    def _set_pose(pos: np.ndarray, quat: np.ndarray | None = None) -> None:
        fake_env.pos = np.asarray(pos, dtype=float).copy()
        if quat is not None:
            fake_env.quat = np.asarray(quat, dtype=float).copy()

    runner.set_object_pose = _set_pose  # type: ignore[method-assign]

    runner.on_episode_start(0)
    runner.init_cube_z = 0.825

    # Before slip: even when success=True (initial lift), must NOT terminate!
    assert runner.should_terminate(done=False, success=True, step_i=45) is False
    # Horizon / done=True still terminates
    assert runner.should_terminate(done=True, success=False, step_i=399) is True

    # Lift cube up in the air and inject slip at step 50
    fake_env.pos = np.array([0.01, -0.01, 0.95], dtype=float)
    runner.current_step = 50
    runner.current_phase = "grasped"
    runner.phase_step_count = 5
    rec = runner.apply_object_disturbance()

    # Cube must drop back to resting table height init_cube_z
    assert fake_env.pos[2] == pytest.approx(0.825)
    assert rec["new_pos"][2] == pytest.approx(0.825)
    assert rec["delta_trans"][2] == pytest.approx(0.825 - 0.95)
    assert -0.04 <= rec["delta_trans"][0] <= 0.04
    assert -0.04 <= rec["delta_trans"][1] <= 0.04
    assert -30.0 <= rec["delta_yaw_deg"] <= 30.0

    # On the exact slip step (step_i == 50), must NOT terminate even if success=True
    assert runner.should_terminate(done=False, success=True, step_i=50) is False
    # On a strictly later step after slip with success=True, MUST terminate
    assert runner.should_terminate(done=False, success=True, step_i=95) is True
    assert runner.should_terminate(done=False, success=False, step_i=95) is False

    # Episode end + summary + plotting
    runner.on_step_end(55, {}, np.array([0, 0, 0, 0, 0, 0, -1.0]), {}, 0.0, False, False, {})
    stats: Dict[str, Any] = {"Success_Rate": 1.0, "Horizon": 96, "Return": 1.0}
    runner.on_episode_end(0, stats, {})
    assert stats["PostSlip_Triggered"] is True
    assert stats["PostSlip_Success"] is True
    assert stats["PostSlip_Step"] == 50
    assert stats["PostSlip_Recovery_Steps"] == 45
    assert stats["PostSlip_Reopened"] is True

    summary = runner.compute_summary([stats])
    assert summary["post_slip_recovery_rate"] == pytest.approx(100.0)
    assert summary["post_slip_mean_recovery_steps"] == pytest.approx(45.0)
    lo, hi = wilson_ci(1, 1)
    assert 0.0 < lo < hi <= 100.0

    png_path, pdf_path = plot_post_grasp_slip({"CondC": {"summary": summary}}, tmp_path)
    assert png_path.exists() and pdf_path.exists()


# ---------------------------------------------------------------------------
# 5. Training Curves & Benchmark Plotter (src/plot_training_curves.py)
# ---------------------------------------------------------------------------


def test_plot_training_curves_end_to_end(tmp_path: Path) -> None:
    lo, hi = wilson_ci_from_pct(90.0, 200)
    assert 84.0 < lo < 90.0 < hi < 95.0

    rm = rolling_mean([10.0, 20.0, None, 40.0], window=2)
    assert rm[0] == pytest.approx(10.0)
    assert rm[1] == pytest.approx(15.0)
    assert rm[2] == pytest.approx(20.0)
    assert rm[3] == pytest.approx(40.0)

    # Create mock baseline eval_results.json and mock run dir with metrics.jsonl
    baseline_path = tmp_path / "cond_a.json"
    baseline_metrics = {
        "eval_nominal_success": 99.0,
        "eval_train_approach_success": 82.0,
        "eval_train_pre_grasp_success": 95.0,
        "eval_ho_approach_success": 76.5,
        "eval_ho_pre_grasp_success": 89.5,
        "eval_nominal_mean_grasp_step": 44.8,
        "eval_nominal_regrasp_rate": 1.5,
        "eval_train_approach_mean_grasp_step": 64.3,
        "eval_train_approach_regrasp_rate": 28.0,
        "eval_train_pre_grasp_mean_grasp_step": 57.0,
        "eval_train_pre_grasp_regrasp_rate": 21.1,
        "eval_ho_approach_mean_grasp_step": 87.2,
        "eval_ho_approach_regrasp_rate": 60.1,
        "eval_ho_pre_grasp_mean_grasp_step": 89.4,
        "eval_ho_pre_grasp_regrasp_rate": 85.5,
        "eval_episodes_per_regime": 200.0,
    }
    baseline_path.write_text(json.dumps({"metrics": baseline_metrics}))
    assert compute_pareto_score(baseline_metrics) == pytest.approx(89.4)

    run_dir = tmp_path / "run_c"
    run_dir.mkdir()
    lines = [
        {
            "iteration": 0,
            "eval_nominal_success": 100.0,
            "eval_train_approach_success": 73.3,
            "eval_train_pre_grasp_success": 100.0,
            "eval_ho_approach_success": 80.0,
            "eval_ho_pre_grasp_success": 80.0,
            "eval_episodes_per_regime": 30.0,
        },
        {
            "iteration": 1,
            "nominal_success_rate": 95.0,
            "approach_success_rate": 75.0,
            "pre_grasp_success_rate": 90.0,
            "actor_loss": 0.0,
            "kl_loss": 0.0,
            "critic_loss": 0.12,
            "clip_fraction": 0.0,
            "epochs_run": 0.0,
        },
        {
            "iteration": 10,
            "nominal_success_rate": 100.0,
            "approach_success_rate": 85.0,
            "pre_grasp_success_rate": 95.0,
            "actor_loss": -0.03,
            "kl_loss": 0.04,
            "critic_loss": 0.03,
            "clip_fraction": 0.18,
            "epochs_run": 6.0,
            "eval_nominal_success": 100.0,
            "eval_train_approach_success": 83.3,
            "eval_train_pre_grasp_success": 100.0,
            "eval_ho_approach_success": 86.7,
            "eval_ho_pre_grasp_success": 96.7,
            "eval_episodes_per_regime": 30.0,
        },
        {
            "iteration": "final",
            "eval_nominal_success": 100.0,
            "eval_train_approach_success": 84.5,
            "eval_train_pre_grasp_success": 98.5,
            "eval_ho_approach_success": 84.0,
            "eval_ho_pre_grasp_success": 99.0,
            "eval_nominal_mean_grasp_step": 44.8,
            "eval_nominal_regrasp_rate": 3.0,
            "eval_train_approach_mean_grasp_step": 70.2,
            "eval_train_approach_regrasp_rate": 33.7,
            "eval_train_pre_grasp_mean_grasp_step": 61.5,
            "eval_train_pre_grasp_regrasp_rate": 29.9,
            "eval_ho_approach_mean_grasp_step": 84.3,
            "eval_ho_approach_regrasp_rate": 58.9,
            "eval_ho_pre_grasp_mean_grasp_step": 93.4,
            "eval_ho_pre_grasp_regrasp_rate": 89.4,
            "eval_episodes_per_regime": 200.0,
        },
    ]
    (run_dir / "metrics.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")

    parsed = load_run_dir(run_dir)
    assert parsed["benchmark_is_final"] is True
    assert len(parsed["eval_records"]) == 2
    assert len(parsed["train_records"]) == 2

    out_dir = tmp_path / "figs"
    summary = plot_curves_main(
        [
            "--baseline-json",
            str(baseline_path),
            "--runs",
            f"Cond C={run_dir}",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert (out_dir / "training_curves.png").exists()
    assert (out_dir / "training_curves.pdf").exists()
    assert (out_dir / "benchmark_comparison.png").exists()
    assert (out_dir / "benchmark_comparison.pdf").exists()
    assert (out_dir / "grasp_timing_comparison.png").exists()
    assert (out_dir / "grasp_timing_comparison.pdf").exists()
    assert (out_dir / "benchmark_summary.json").exists()
    assert len(summary["conditions"]) == 2

    md = format_markdown_table(
        [
            ("Cond A", baseline_metrics, 200, True),
            ("Cond C", lines[-1], 200, True),
        ]
    )
    assert "94.90" in md and "89.40" in md

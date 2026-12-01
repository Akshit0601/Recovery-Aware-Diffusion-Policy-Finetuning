"""
Unit and Integration Tests for Recovery-Aware DPPO Fine-Tuning Pipeline.
"""

import pytest
import torch
import numpy as np
from pathlib import Path

from src.dppo.critic import ValueCritic
from src.dppo.losses import (
    compute_actor_loss,
    compute_critic_loss,
    compute_kl_regularization,
)
from src.dppo.disturbances import DisturbanceManager, DisturbanceConfig, PHASE_APPROACHING, PHASE_PRE_GRASP
from src.dppo.buffer import DPPORolloutBuffer
from src.dppo.trainer import DPPOTrainer


def test_value_critic():
    """Verify ValueCritic handles 38-dim input and outputs scalar value."""
    critic = ValueCritic(input_dim=38, hidden_dims=(64, 64))
    x = torch.randn(8, 38)
    val = critic(x)
    assert val.shape == (8,)
    assert not torch.isnan(val).any()

    # 1D single state input
    x_single = torch.randn(38)
    val_single = critic(x_single)
    assert val_single.shape == ()


def test_actor_loss_unclipped_and_clipped():
    """Verify clipped PPO actor loss behaves correctly for unclipped and clipped ratios."""
    B, Tp, Da = 4, 16, 7
    mu_curr = torch.randn(B, Tp, Da)
    mu_old = mu_curr.clone()  # identical mean -> ratio should be 1.0
    a_prev = mu_curr + 0.1 * torch.randn(B, Tp, Da)
    sigma_k = torch.ones(B, 1, 1) * 0.1
    adv = torch.tensor([1.0, -1.0, 2.0, -0.5])

    loss, metrics = compute_actor_loss(mu_curr, mu_old, a_prev, sigma_k, adv, clip_eps=0.2)
    assert not torch.isnan(loss)
    assert abs(metrics["mean_ratio"] - 1.0) < 1e-4
    assert metrics["clip_fraction"] == 0.0

    # Perturb mu_curr drastically -> clipping should trigger
    mu_perturbed = mu_curr + 10.0
    loss_clipped, metrics_clipped = compute_actor_loss(mu_perturbed, mu_old, a_prev, sigma_k, adv, clip_eps=0.2)
    assert metrics_clipped["clip_fraction"] > 0.0


def test_critic_loss():
    """Verify MSE critic value loss calculation."""
    values = torch.tensor([1.0, 2.0, 3.0])
    targets = torch.tensor([1.0, 2.0, 3.0])
    loss_zero, _ = compute_critic_loss(values, targets)
    assert loss_zero.item() == 0.0

    targets_diff = torch.tensor([2.0, 3.0, 4.0])
    loss_one, _ = compute_critic_loss(values, targets_diff)
    assert pytest.approx(loss_one.item(), 1e-5) == 1.0


def test_kl_divergence_closed_form():
    """Verify closed-form analytical KL penalty against pretrained anchor."""
    B, Tp, Da = 4, 16, 7
    mu_ref = torch.randn(B, Tp, Da)
    mu_curr = mu_ref.clone()
    sigma_k = torch.ones(B, 1, 1) * 0.2

    # If mu_curr == mu_ref, KL must be exactly 0
    kl_zero, _ = compute_kl_regularization(mu_curr, mu_ref, sigma_k)
    assert kl_zero.item() == 0.0

    # If mu_curr deviates, KL must be strictly positive
    mu_deviant = mu_ref + 0.5
    kl_pos, _ = compute_kl_regularization(mu_deviant, mu_ref, sigma_k)
    assert kl_pos.item() > 0.0


def test_disturbance_manager_stratification():
    """Verify stratified episode planning matches 40% nominal, 60% disturbed and phase ratio."""
    cfg = DisturbanceConfig(
        nominal_fraction=0.4,
        disturbed_fraction=0.6,
        phase_ratio=(0.5, 0.5),
    )
    dm = DisturbanceManager(cfg)
    plan = dm.plan_iteration_episodes(n_episodes=20, mode="train")
    assert len(plan) == 20

    nominal = [p for p in plan if p is None]
    disturbed = [p for p in plan if p is not None]
    assert len(nominal) == 8  # 40% of 20
    assert len(disturbed) == 12  # 60% of 20

    approach = [p for p in disturbed if p["phase"] == PHASE_APPROACHING]
    pre_grasp = [p for p in disturbed if p["phase"] == PHASE_PRE_GRASP]
    assert len(approach) == 6
    assert len(pre_grasp) == 6


def test_rollout_buffer_gae():
    """Verify GAE and advantage normalization in DPPORolloutBuffer."""
    buffer = DPPORolloutBuffer(gamma=0.99, gae_lambda=0.95)
    buffer.start_episode(is_disturbed=False)

    obs_cond = torch.randn(38)
    dummy_denoising = [{
        "timestep": 99,
        "sample": torch.randn(1, 16, 7),
        "prev_sample": torch.randn(1, 16, 7),
        "mu": torch.randn(1, 16, 7),
        "sigma": torch.ones(1, 1, 1) * 0.1,
    }]

    # Step 1: r=0, V=0.5
    buffer.add_step(obs_cond, reward=0.0, value=0.5, done=False, denoising_transitions=dummy_denoising)
    # Step 2: r=1, V=0.8, done=True
    buffer.add_step(obs_cond, reward=1.0, value=0.8, done=True, denoising_transitions=dummy_denoising)
    buffer.finish_episode(success=True)

    flat_denoising, flat_env, stats = buffer.compute_gae_and_flatten()
    assert stats["total_episodes"] == 1
    assert stats["success_rate"] == 100.0
    assert len(flat_env) == 2
    assert len(flat_denoising) == 2

    # Check advantages were computed and normalized
    advs = [x["advantage"] for x in flat_denoising]
    assert not np.isnan(advs).any()


def test_dppo_trainer_integration_smoke():
    """Verify DPPOTrainer loads checkpoint, collects mini rollouts, and updates policy/critic."""
    ckpt_path = Path(__file__).resolve().parent.parent / "robomimic/diffusion_policy_trained_models/test/20261024164824/models/model_epoch_150_low_dim_v15_success_1.0.pth"
    if not Path(ckpt_path).exists():
        pytest.skip(f"Checkpoint not found at {ckpt_path}")

    mini_cfg = {
        "rollout": {
            "n_episodes": 2,
            "horizon": 16,
            "nominal_fraction": 0.5,
            "disturbed_fraction": 0.5,
            "k_ft_mode": "tail",
            "k_ft_tail_m": 5,
        },
        "rl": {
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_eps": 0.2,
            "kl_weight_beta": 0.01,
            "critic_weight_cv": 0.5,
            "epochs": 1,
            "batch_size": 16,
            "actor_lr": 1e-4,
            "critic_lr": 3e-4,
        },
        "weights": {
            "save_dir": "results/test_dppo_checkpoints"
        }
    }

    trainer = DPPOTrainer(
        checkpoint_path=str(ckpt_path),
        config=mini_cfg,
        device="cpu",
    )

    # Collect mini rollouts
    rollout_stats = trainer.collect_rollouts(n_episodes=2, mode="train")
    assert "nominal_success_rate" in rollout_stats

    # Execute mini update
    metrics = trainer.update_policy_and_critic()
    assert "actor_loss" in metrics
    assert "critic_loss" in metrics
    assert "kl_loss" in metrics

    # Verify theta_time (diffusion_step_encoder) remained frozen
    for p in trainer.noise_pred_net.diffusion_step_encoder.parameters():
        assert p.requires_grad is False
        assert p.grad is None


def test_disjoint_held_out_outer_shell():
    """Verify held_out draws lie strictly outside the matching train 3D box when disjoint_from_train=True."""
    cfg = DisturbanceConfig.from_config(
        dist_cfg={
            "disjoint_from_train": True,
            "train": {
                "approach": {"x_range": [-0.04, 0.04], "y_range": [-0.04, 0.04], "yaw_range_deg": [-45.0, 45.0]},
                "pre_grasp": {"x_range": [-0.03, 0.03], "y_range": [-0.02, 0.02], "yaw_range_deg": [-20.0, 20.0]},
            },
            "held_out": {
                "approach": {"x_range": [-0.06, 0.06], "y_range": [-0.06, 0.06], "yaw_range_deg": [-90.0, 90.0]},
                "pre_grasp": {"x_range": [-0.05, 0.05], "y_range": [-0.03, 0.03], "yaw_range_deg": [-35.0, 35.0]},
            },
        }
    )
    assert cfg.disjoint_from_train is True
    dm = DisturbanceManager(cfg)
    plan = dm.plan_episodes(0, 150, 150, mode="held_out")
    assert len(plan) == 300

    for item in plan:
        assert item is not None
        train_box = cfg.train_approach if item["phase"] == PHASE_APPROACHING else cfg.train_pre_grasp
        assert not DisturbanceManager._in_box(
            item["delta_x"], item["delta_y"], item["delta_yaw_deg"], train_box
        )

    # Impossible disjoint spec (held_out contained in train) must raise ValueError
    nested_cfg = DisturbanceConfig.from_config(
        dist_cfg={
            "disjoint_from_train": True,
            "train": {"approach": {"x_range": [-0.05, 0.05], "y_range": [-0.05, 0.05], "yaw_range_deg": [-45.0, 45.0]}},
            "held_out": {"approach": {"x_range": [-0.02, 0.02], "y_range": [-0.02, 0.02], "yaw_range_deg": [-10.0, 10.0]}},
        }
    )
    with pytest.raises(ValueError, match="disjoint held_out"):
        DisturbanceManager(nested_cfg).plan_episodes(0, 1, 0, mode="held_out")


def test_inject_disturbance_preserves_framestack_timestep():
    """Verify inject_disturbance refreshes physics obs without double-incrementing FrameStackWrapper.timestep."""
    from collections import deque

    class DummySimData:
        def __init__(self):
            self.qpos = np.array([0.0, 0.0, 0.82, 1.0, 0.0, 0.0, 0.0], dtype=float)
            self.qvel = np.ones(6, dtype=float)

        def get_joint_qpos(self, jname):
            return self.qpos

        def set_joint_qpos(self, jname, qpos):
            self.qpos = qpos.copy()

        def set_joint_qvel(self, jname, qvel):
            self.qvel = qvel.copy()

    class DummySimModel:
        njnt = 1

        def joint_id2name(self, idx):
            return "cube_joint0"

    class DummySim:
        def __init__(self):
            self.data = DummySimData()
            self.model = DummySimModel()
            self.forwarded = False

        def forward(self):
            self.forwarded = True

    class DummyRobosuiteEnv:
        def __init__(self):
            self.sim = DummySim()

        def _get_observations(self, force_update=False):
            return {"object": self.sim.data.qpos[:3].copy()}

    class EnvRobosuite:
        def __init__(self, inner):
            self.env = inner

        def get_observation(self, di=None):
            return {"object": di["object"].copy()}

    class DummyFrameStack:
        def __init__(self, inner):
            self.env = inner
            self.timestep = 21
            self.update_obs_calls = 0
            self.obs_history = {
                "object": deque([np.zeros((1, 3)), np.zeros((1, 3))], maxlen=2),
                "timesteps": deque([np.array([[20]]), np.array([[21]])], maxlen=2),
                "actions": deque([np.zeros((1, 7)), np.ones((1, 7))], maxlen=2),
            }

        def update_obs(self, obs, action=None, reset=False):
            self.update_obs_calls += 1
            self.timestep += 1

    rs_env = DummyRobosuiteEnv()
    wrapped = DummyFrameStack(EnvRobosuite(rs_env))

    dm = DisturbanceManager()
    dm.reset_episode({
        "phase": PHASE_APPROACHING,
        "delta_x": 0.05,
        "delta_y": -0.02,
        "delta_z": 0.0,
        "delta_yaw_deg": 0.0,
        "delay_steps": 0,
    })
    rec = dm.inject_disturbance(wrapped, action=np.zeros(7))
    assert rec is not None
    assert rs_env.sim.forwarded is True
    assert wrapped.update_obs_calls == 0
    assert wrapped.timestep == 21
    assert np.allclose(wrapped.obs_history["object"][-1][0], [0.05, -0.02, 0.82])
    assert int(wrapped.obs_history["timesteps"][-1][0, 0]) == 21
    assert np.allclose(wrapped.obs_history["actions"][-1][0], np.ones(7))


def test_critic_warmup_skips_actor_and_lr_decay_clamps():
    """Verify update_policy_and_critic(update_actor=False) updates only critic, and _decay_actor_lr stays bounded."""
    trainer = DPPOTrainer.__new__(DPPOTrainer)
    trainer.device = torch.device("cpu")
    trainer.batch_size = 4
    trainer.epochs = 2
    trainer.critic = ValueCritic(input_dim=38, hidden_dims=(16, 16))
    trainer.critic_optimizer = torch.optim.Adam(trainer.critic.parameters(), lr=1e-2)
    trainer.buffer = DPPORolloutBuffer(gamma=0.99, gae_lambda=0.95)
    trainer.buffer.start_episode(is_disturbed=False)

    dummy_obs = torch.randn(38)
    dummy_tr = [{
        "timestep": 5,
        "sample": torch.randn(1, 16, 7),
        "prev_sample": torch.randn(1, 16, 7),
        "mu": torch.randn(1, 16, 7),
        "sigma": torch.ones(1, 1, 1) * 0.1,
    }]
    trainer.buffer.add_step(dummy_obs, reward=1.0, value=0.0, done=True, denoising_transitions=dummy_tr)
    trainer.buffer.finish_episode(success=True)

    critic_before = [p.detach().clone() for p in trainer.critic.parameters()]
    # Deliberately omit noise_pred_net so any actor access would fail
    metrics = trainer.update_policy_and_critic(update_actor=False)
    assert metrics["actor_loss"] == 0.0
    assert metrics["kl_loss"] == 0.0
    assert metrics["epochs_run"] == 0.0
    assert metrics["critic_loss"] > 0.0
    assert any(not torch.equal(b, a) for b, a in zip(critic_before, trainer.critic.parameters()))

    # LR decay guard: actor_lr_min <= actor_lr and n1_decay_iters == 0 safe
    dummy_param = torch.nn.Parameter(torch.zeros(2))
    trainer.actor_lr = 3e-6
    trainer.actor_lr_min = min(1e-5, trainer.actor_lr)
    trainer.n1_decay_iters = 0
    trainer.actor_optimizer = torch.optim.AdamW([{"params": [dummy_param], "lr": 3e-6, "name": "cond"}])
    trainer._decay_actor_lr(5)
    assert trainer.actor_optimizer.param_groups[0]["lr"] == pytest.approx(3e-6)

    trainer.actor_lr_min = 1e-6
    trainer.n1_decay_iters = 10
    trainer._decay_actor_lr(5)
    assert trainer.actor_optimizer.param_groups[0]["lr"] == pytest.approx(2e-6)
    trainer._decay_actor_lr(25)
    assert trainer.actor_optimizer.param_groups[0]["lr"] == pytest.approx(1e-6)


def test_runner_loads_dppo_checkpoint_into_nets_and_ema(tmp_path, monkeypatch):
    """Verify DiffusionPolicyRunner.load_policy writes DPPO policy_state_dict into BOTH nets and ema.averaged_model."""
    import robomimic.utils.file_utils as FileUtils
    from src.diffusion_policy_runner import DiffusionPolicyRunner

    class DummyAlgo:
        def __init__(self):
            self.nets = {"policy": {"noise_pred_net": torch.nn.Linear(4, 4)}}
            self.ema = type("EMA", (), {"averaged_model": {"policy": {"noise_pred_net": torch.nn.Linear(4, 4)}}})()
            self.eval_called = False

        def set_eval(self):
            self.eval_called = True

    class DummyRolloutPolicy:
        def __init__(self):
            self.policy = DummyAlgo()

    target_net = torch.nn.Linear(4, 4)
    with torch.no_grad():
        target_net.weight.fill_(0.42)
        target_net.bias.fill_(-0.13)

    base_path = tmp_path / "base_robomimic.pth"
    torch.save({"algo_name": "diffusion_policy"}, base_path)

    dppo_path = tmp_path / "dppo_best.pt"
    torch.save(
        {
            "iteration": 10,
            "base_checkpoint": str(base_path),
            "policy_state_dict": target_net.state_dict(),
        },
        dppo_path,
    )

    dummy_policy = DummyRolloutPolicy()
    monkeypatch.setattr(
        FileUtils,
        "policy_from_checkpoint",
        lambda ckpt_dict, device, verbose=False: (dummy_policy, ckpt_dict),
    )

    runner = DiffusionPolicyRunner(config={"weights": {"checkpoint_path": str(dppo_path)}})
    runner.device = torch.device("cpu")
    loaded_policy, _ = runner.load_policy()

    assert loaded_policy is dummy_policy
    assert dummy_policy.policy.eval_called is True
    assert torch.allclose(dummy_policy.policy.nets["policy"]["noise_pred_net"].weight, torch.full((4, 4), 0.42))
    assert torch.allclose(
        dummy_policy.policy.ema.averaged_model["policy"]["noise_pred_net"].weight,
        torch.full((4, 4), 0.42),
    )
    assert torch.allclose(
        dummy_policy.policy.ema.averaged_model["policy"]["noise_pred_net"].bias,
        torch.full((4,), -0.13),
    )

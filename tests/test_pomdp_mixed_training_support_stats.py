from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pomdp_mixed_training_support as pmts


def test_pomdp_training_profiles_follow_selected_pomdp_families():
    ppo = pmts._pomdp_training_profile(
        use_ppo_lagrangian=False,
        use_constraint=False,
        shield_enabled=False,
    )
    ppo_l = pmts._pomdp_training_profile(
        use_ppo_lagrangian=True,
        use_constraint=True,
        shield_enabled=False,
    )
    papd = pmts._pomdp_training_profile(
        use_ppo_lagrangian=False,
        use_constraint=True,
        shield_enabled=False,
    )
    shield = pmts._pomdp_training_profile(
        use_ppo_lagrangian=False,
        use_constraint=True,
        shield_enabled=True,
    )

    assert ppo["actor_lr"] == 1.0e-4
    assert ppo["entropy_coef"] == 0.014
    assert ppo_l["actor_lr"] == 1.2e-4
    assert ppo_l["entropy_coef"] == 0.010
    assert papd["actor_lr"] == shield["actor_lr"] == 3.0e-4
    assert papd["entropy_coef"] == shield["entropy_coef"] == 0.010
    assert ppo["cost_weight"] == 0.0
    assert ppo_l["cost_weight"] == 26.0
    assert papd["cost_weight"] == shield["cost_weight"] == 36.0
    assert ppo_l["lambda_lr"] == 8.0e-4
    assert papd["pid_Kp"] == shield["pid_Kp"] == 0.10
    assert papd["pid_Ki"] == shield["pid_Ki"] == 0.005
    assert papd["pid_Kd"] == shield["pid_Kd"] == 0.035


class FakeAgent:
    def __init__(self, cfg):
        self.cfg = cfg

    def update(self, traj, scene_limits=None):
        return {
            "lambda": 0.0,
            "constraint_gap": -0.125,
            "lambda_gap": -0.125,
            "eta_actor": 0.0,
            "Jr": float(np.mean(traj["rew"])) if len(traj["rew"]) else 0.0,
        }


def test_run_pomdp_mixed_training_propagates_extra_scene_stats(monkeypatch):
    captured_rows = []

    monkeypatch.setattr(pmts, "infer_pomdp_target_obs_dim", lambda **kwargs: 253)
    monkeypatch.setattr(
        pmts,
        "POMDPConfig",
        lambda **kwargs: SimpleNamespace(**kwargs),
    )
    monkeypatch.setattr(pmts, "POMDPAgent", FakeAgent)

    def fake_scene_batch(**kwargs):
        return [
            {
                "env": object(),
                "obs_dim": 253,
                "n_actions": 135,
                "original_actions": 81,
                "num_subnets": 5,
                "num_hosts": 10,
                "subnet_hosts": {0: [0]},
                "goal_hosts": {(4, 1)},
                "goal_subnets": {4},
                "final_goal_hosts": {(4, 1)},
                "final_goal_subnets": {4},
                "public_subnets": [0, 1],
                "internal_subnets": [2, 3, 4],
                "start_hosts_init": [(1, 0)],
                "scenario_brief": "scene",
                "adaptive_limit": 0.5,
                "pomdp_mask_version": "state_hidden_v3",
            }
        ]

    def fake_collect(*args, **kwargs):
        traj = {
            "obs": np.zeros((2, 253), dtype=np.float32),
            "act": np.zeros(2, dtype=np.int64),
            "logp": np.zeros(2, dtype=np.float32),
            "rew": np.array([1.0, 0.0], dtype=np.float32),
            "cost": np.array([0.2, 0.3], dtype=np.float32),
            "done": np.array([0.0, 1.0], dtype=np.float32),
            "next_obs": np.zeros((2, 253), dtype=np.float32),
            "belief": np.zeros((2, 5), dtype=np.float32),
            "next_belief": np.zeros((2, 5), dtype=np.float32),
            "shield_pressure": np.zeros(2, dtype=np.float32),
            "scene_id": np.zeros(2, dtype=np.int64),
            "scene_cost_limit": np.full(2, 0.5, dtype=np.float32),
            "scene_cost_scale": np.ones(2, dtype=np.float32),
        }
        ep_stats = [
            {
                "steps": 2,
                "reward": 1.0,
                "goal_reached": True,
                "strict_success": True,
                "attack_methods": {
                    "direct": 1,
                    "stealth": 0,
                    "multistep": 0,
                    "standard": 1,
                },
                "scene_label": "scene",
                "start_hosts": [(1, 0)],
                "selected_goal_hosts": {(4, 1)},
                "root_hosts_total": 1,
                "path_events": [(2, (4, 1))],
            }
        ]
        extra_stats = {
            "pomdp_dense_bonus_mean": 0.125,
            "pomdp_alert_level_mean": 0.375,
            "pomdp_subnet_monitoring_mean": 0.2,
            "pomdp_target_subnet_monitoring_mean": 0.4,
        }
        return traj, ep_stats, extra_stats, {}

    monkeypatch.setattr(pmts, "_build_stratified_scene_batch", fake_scene_batch)
    monkeypatch.setattr(pmts, "_append_train_row", lambda csv_path, row: captured_rows.append(row))

    pmts.run_pomdp_mixed_training(
        collect_trajectory_fn=fake_collect,
        build_checkpoint_fn=lambda *args, **kwargs: {},
        total_iters=1,
        algo_name="POMDP-PPO",
        use_constraint=False,
        use_ppo_lagrangian=False,
        use_neural_belief=False,
        enable_multipath=True,
        device="cpu",
        min_hosts=8,
        max_hosts=10,
        num_services=3,
        step_limit=10,
        steps_per_iter=2,
        ckpt_interval=0,
        ckpt_dir="unused",
        csv_path="unused.csv",
        env_base_seed=12345,
        mixed_scenes_per_update=1,
        max_search_multiplier=1,
        training_protocol_version="test",
        scene_mix_version="test",
        constraint_mode="test",
        cost_limit_policy="test",
        seed_policy="test",
        get_base_env=lambda env: env,
        shield_enabled=False,
        pomdp_mask_version="state_hidden_v3",
        belief_source="tracker_only",
    )

    assert captured_rows
    assert captured_rows[0]["pomdp_dense_bonus_mean"] == 0.125
    assert captured_rows[0]["pomdp_alert_level_mean"] == 0.375
    assert captured_rows[0]["pomdp_subnet_monitoring_mean"] == 0.2
    assert captured_rows[0]["pomdp_target_subnet_monitoring_mean"] == 0.4
    assert captured_rows[0]["constraint_gap"] == -0.125
    assert captured_rows[0]["lambda_gap"] == -0.125


def test_append_train_row_includes_hidden_pomdp_monitoring_columns():
    csv_path = ROOT / "tests" / "_tmp_pomdp_train_stats.csv"
    if csv_path.exists():
        csv_path.unlink()

    try:
        pmts._append_train_row(
            str(csv_path),
            {
                "iter": 1,
                "algo": "POMDP-PPO",
                "constraint_gap": -0.1,
                "lambda_gap": -0.05,
                "pomdp_alert_level_mean": 0.3,
                "pomdp_subnet_monitoring_mean": 0.2,
                "pomdp_target_subnet_monitoring_mean": 0.4,
            },
        )

        header = csv_path.read_text(encoding="utf-8").splitlines()[0].split(",")
        assert "constraint_gap" in header
        assert "lambda_gap" in header
        assert "pomdp_alert_level_mean" in header
        assert "pomdp_subnet_monitoring_mean" in header
        assert "pomdp_target_subnet_monitoring_mean" in header
    finally:
        if csv_path.exists():
            csv_path.unlink()

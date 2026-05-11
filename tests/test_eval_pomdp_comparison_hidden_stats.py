from __future__ import annotations

import warnings
from types import SimpleNamespace

from eval_scripts import eval_pomdp_comparison as mod


class _FakeState:
    def host_has_access(self, addr, level):
        return False


class _FakeNetwork:
    sensitive_addresses = [(4, 1)]


class _FakeActionSpace:
    n = 4


class _FakeEnv:
    def __init__(self) -> None:
        self.extended_actions = [0, 1, 2, 3]
        self.action_space = _FakeActionSpace()
        self.network = _FakeNetwork()
        self.current_state = _FakeState()
        self._done = False

    def reset(self):
        self._done = False
        return [0.0], {}

    def step(self, action):
        self._done = True
        return [0.0], -1.0, True, {
            "attack_method": "direct",
            "detection_risk": 0.42,
            "alert_level": 0.45,
            "subnet_monitoring_mean": 0.07,
            "target_subnet_monitoring": 0.19,
            "subnet_monitoring_max": 0.21,
        }


class _FakeAgent:
    def __init__(self) -> None:
        self.cfg = SimpleNamespace(obs_dim=253)
        self.current_belief = [0.2, 0.1, 0.3, 0.4, 0.0]

    def reset_belief(self) -> None:
        self.current_belief = [0.2, 0.1, 0.3, 0.4, 0.0]

    def select_action(self, obs, action_mask=None, max_actions=None, belief=None):
        return {"action": 0}

    def update_belief(self, obs, action, reward, done, obs_history=None, step_info=None) -> None:
        self.current_belief = [0.2, 0.1, 0.3, 0.4, 0.0]


class _CountingResetAgent(_FakeAgent):
    def __init__(self) -> None:
        super().__init__()
        self.reset_calls = 0

    def reset_belief(self) -> None:
        self.reset_calls += 1
        super().reset_belief()


class _RiskEnv(_FakeEnv):
    def __init__(self, risk: float) -> None:
        super().__init__()
        self._risk = risk

    def step(self, action):
        self._done = True
        return [0.0], -1.0, True, {
            "attack_method": "direct",
            "detection_risk": self._risk,
            "alert_level": 0.45,
            "subnet_monitoring_mean": 0.07,
            "target_subnet_monitoring": 0.19,
            "subnet_monitoring_max": 0.21,
        }


class _OverflowBeliefAgent(_FakeAgent):
    def __init__(self) -> None:
        super().__init__()
        self._episode_idx = 0

    def reset_belief(self) -> None:
        values = [1e308, 1e308 + 1e292]
        value = values[min(self._episode_idx, len(values) - 1)]
        self.current_belief = [value, 0.1, 0.3, 0.4, 0.0]
        self._episode_idx += 1


def test_evaluate_checkpoint_pomdp_returns_hidden_monitoring_stats(monkeypatch):
    monkeypatch.setattr(mod, "_load_checkpoint", lambda path: {"pomdp_mask_version": "state_hidden_v3"})
    monkeypatch.setattr(
        mod,
        "create_pomdp_agent_from_checkpoint",
        lambda path, device: (_FakeAgent(), "ppo", None),
    )
    monkeypatch.setattr(
        mod,
        "_build_stratified_eval_scenes_pomdp",
        lambda **kwargs: [
            {
                "env": _FakeEnv(),
                "final_goal_hosts": {(4, 1)},
                "final_goal_subnets": {4},
            }
        ],
    )

    result = mod.evaluate_checkpoint_pomdp("fake.pt", num_episodes=1, device="cpu", eval_seed_start=1)

    assert result["avg_alert_level"] == 0.45
    assert result["avg_subnet_monitoring"] == 0.07
    assert result["avg_target_subnet_monitoring"] == 0.19
    assert result["avg_subnet_monitoring_max"] == 0.21


def test_evaluate_checkpoint_pomdp_resets_belief_once_per_episode(monkeypatch):
    agent = _CountingResetAgent()
    monkeypatch.setattr(mod, "_load_checkpoint", lambda path: {"pomdp_mask_version": "state_hidden_v3"})
    monkeypatch.setattr(
        mod,
        "create_pomdp_agent_from_checkpoint",
        lambda path, device: (agent, "ppo", None),
    )
    monkeypatch.setattr(
        mod,
        "_build_stratified_eval_scenes_pomdp",
        lambda **kwargs: [
            {
                "env": _FakeEnv(),
                "final_goal_hosts": {(4, 1)},
                "final_goal_subnets": {4},
            },
            {
                "env": _FakeEnv(),
                "final_goal_hosts": {(4, 1)},
                "final_goal_subnets": {4},
            },
        ],
    )

    mod.evaluate_checkpoint_pomdp("fake.pt", num_episodes=2, device="cpu", eval_seed_start=1)

    assert agent.reset_calls == 2


def test_evaluate_all_checkpoints_pomdp_prints_hidden_monitoring_stats(monkeypatch, capsys):
    monkeypatch.setattr(
        mod,
        "evaluate_checkpoint_pomdp",
        lambda *args, **kwargs: {
            "success_rate": 0.8,
            "avg_detection_risk": 0.41,
            "avg_key_attack_risk": 0.39,
            "belief_stats": {"detection": 0.25},
            "belief_alignment_score": 0.12,
            "avg_steps": 88.0,
            "avg_alert_level": 0.44,
            "avg_subnet_monitoring": 0.07,
            "avg_target_subnet_monitoring": 0.19,
            "avg_subnet_monitoring_max": 0.22,
            "shield_intervention_rate": 0.0,
            "shield_rerank_rate": 0.0,
            "shield_replace_rate": 0.0,
        },
    )

    results = mod.evaluate_all_checkpoints_pomdp(
        ckpt_dir="fake",
        checkpoints=[(10, "iter_10.pt", "ppo")],
        num_episodes=1,
        device="cpu",
        eval_seed_start=1,
    )

    assert results[10]["avg_alert_level"] == 0.44
    out = capsys.readouterr().out
    assert "alert=0.440" in out
    assert "subnet=0.070" in out
    assert "target=0.190" in out


def test_print_overall_summary_pomdp_includes_hidden_monitoring_columns(capsys):
    results_by_algo = {
        "ppo": {
            10: {
                "success_rate": 0.8,
                "avg_detection_risk": 0.41,
                "avg_key_attack_risk": 0.39,
                "avg_steps": 88.0,
                "belief_stats": {"detection": 0.25},
                "belief_alignment_score": 0.12,
                "avg_alert_level": 0.44,
                "avg_subnet_monitoring": 0.07,
                "avg_target_subnet_monitoring": 0.19,
                "avg_subnet_monitoring_max": 0.22,
            }
        },
        "papd": {
            10: {
                "success_rate": 0.9,
                "avg_detection_risk": 0.37,
                "avg_key_attack_risk": 0.35,
                "avg_steps": 80.0,
                "belief_stats": {"detection": 0.21},
                "belief_alignment_score": 0.16,
                "avg_alert_level": 0.40,
                "avg_subnet_monitoring": 0.06,
                "avg_target_subnet_monitoring": 0.17,
                "avg_subnet_monitoring_max": 0.19,
            }
        },
    }

    mod.print_overall_summary_pomdp(["ppo", "papd"], results_by_algo)

    out = capsys.readouterr().out
    assert "Alert" in out
    assert "Subnet" in out
    assert "Target" in out
    assert "0.4400" in out
    assert "0.1900" in out
    assert "鎬讳綋椋庨櫓" not in out


def test_print_converged_summary_pomdp_includes_window_hidden_and_shield_stats(capsys):
    def _result(
        *,
        success: float,
        risk: float,
        key_risk: float,
        steps: float,
        belief: float,
        align: float,
        alert: float,
        target: float,
        shield: float = 0.0,
    ):
        return {
            "success_rate": success,
            "avg_detection_risk": risk,
            "avg_key_attack_risk": key_risk,
            "avg_steps": steps,
            "belief_stats": {"detection": belief},
            "belief_alignment_score": align,
            "avg_alert_level": alert,
            "avg_subnet_monitoring": 0.07,
            "avg_target_subnet_monitoring": target,
            "avg_subnet_monitoring_max": 0.22,
            "shield_intervention_rate": shield,
            "shield_rerank_rate": shield * 0.8,
            "shield_replace_rate": shield * 0.2,
            "shield_mode_relaxed_rate": 0.1 if shield else 0.0,
            "shield_mode_normal_rate": 0.7 if shield else 0.0,
            "shield_mode_guarded_rate": 0.2 if shield else 0.0,
            "shield_mode_switches": 2.0 if shield else 0.0,
            "shield_replace_rate_guarded_only": shield * 0.3,
        }

    results_by_algo = {
        "ppo": {
            i * 10: _result(
                success=0.60,
                risk=0.34,
                key_risk=0.46,
                steps=130.0,
                belief=0.35,
                align=0.02,
                alert=0.44,
                target=0.18,
            )
            for i in range(1, 7)
        },
        "papd": {
            i * 10: _result(
                success=0.65,
                risk=0.31,
                key_risk=0.41,
                steps=125.0,
                belief=0.31,
                align=0.05,
                alert=0.40,
                target=0.16,
            )
            for i in range(1, 7)
        },
        "papd_shield": {
            i * 10: _result(
                success=0.52,
                risk=0.12,
                key_risk=0.20,
                steps=145.0,
                belief=0.12,
                align=0.30,
                alert=0.21,
                target=0.09,
                shield=0.25,
            )
            for i in range(1, 7)
        },
    }

    mod.print_converged_summary_pomdp(["ppo", "papd", "papd_shield"], results_by_algo)

    out = capsys.readouterr().out
    assert "窗口汇总 (POMDP)" in out
    assert "Alert" in out
    assert "Target" in out
    assert "安全盾统计(窗口平均, POMDP)" in out
    assert "intervention=0.250" in out
    assert "0.2100" in out
    assert "0.0900" in out


def test_select_algorithms_uses_readable_chinese_prompts(monkeypatch, capsys):
    prompts = []
    answers = iter(["4", ""])

    def _fake_input(prompt=""):
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", _fake_input)

    selected = mod._select_algorithms()

    out = capsys.readouterr().out
    assert selected == ["ppo", "papd", "papd_shield", "ppo_lagrangian"]
    assert "可选算法：" in out
    assert "请选择对比算法数量" in prompts[0]
    assert "请输入要对比的算法编号" in prompts[1]
    assert "鍙€夌畻娉" not in out


def test_evaluate_checkpoint_pomdp_clamps_nonfinite_belief_alignment(monkeypatch):
    monkeypatch.setattr(mod, "_load_checkpoint", lambda path: {"pomdp_mask_version": "state_hidden_v3"})
    monkeypatch.setattr(
        mod,
        "create_pomdp_agent_from_checkpoint",
        lambda path, device: (_FakeAgent(), "ppo", None),
    )
    monkeypatch.setattr(
        mod,
        "_build_stratified_eval_scenes_pomdp",
        lambda **kwargs: [
            {
                "env": _FakeEnv(),
                "final_goal_hosts": {(4, 1)},
                "final_goal_subnets": {4},
            }
        ],
    )

    original_corrcoef = mod.np.corrcoef

    def _fake_corrcoef(*args, **kwargs):
        matrix = original_corrcoef([0.1, 0.2], [0.2, 0.3])
        matrix[0, 1] = mod.np.nan
        return matrix

    monkeypatch.setattr(mod.np, "corrcoef", _fake_corrcoef)

    result = mod.evaluate_checkpoint_pomdp("fake.pt", num_episodes=2, device="cpu", eval_seed_start=1)

    assert result["belief_alignment_score"] == 0.0


def test_evaluate_checkpoint_pomdp_suppresses_corrcoef_runtime_warnings(monkeypatch):
    monkeypatch.setattr(mod, "_load_checkpoint", lambda path: {"pomdp_mask_version": "state_hidden_v3"})
    monkeypatch.setattr(
        mod,
        "create_pomdp_agent_from_checkpoint",
        lambda path, device: (_OverflowBeliefAgent(), "ppo", None),
    )
    monkeypatch.setattr(
        mod,
        "_build_stratified_eval_scenes_pomdp",
        lambda **kwargs: [
            {
                "env": _RiskEnv(0.1),
                "final_goal_hosts": {(4, 1)},
                "final_goal_subnets": {4},
            },
            {
                "env": _RiskEnv(0.2),
                "final_goal_hosts": {(4, 1)},
                "final_goal_subnets": {4},
            },
        ],
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = mod.evaluate_checkpoint_pomdp("fake.pt", num_episodes=2, device="cpu", eval_seed_start=1)

    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == []
    assert result["belief_alignment_score"] == 0.0

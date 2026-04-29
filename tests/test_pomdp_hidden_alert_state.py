import math

import pytest

from nasim_envs.pomdp_env import (
    _advance_alert_level,
    _apply_alert_adjusted_risk,
    _advance_subnet_monitoring,
    _apply_subnet_monitoring_adjusted_risk,
    make_random_nasim_pomdp_env,
)
from nasim_envs.pomdp_multipath_env import make_random_nasim_pomdp_multipath_env


def test_single_path_pomdp_alert_level_raises_detection_risk_and_resets():
    env = make_random_nasim_pomdp_env(
        min_hosts=8,
        max_hosts=10,
        num_services=3,
        step_limit=60,
        seed=123,
    )

    obs, info = env.reset()
    assert env.alert_level == 0.0

    _, _, _, info_1 = env.step(0)
    first_risk = float(info_1["detection_risk"])
    assert env.alert_level > 0.0

    _, _, _, info_2 = env.step(0)
    second_risk = float(info_2["detection_risk"])
    assert second_risk > first_risk

    env.reset()
    assert env.alert_level == 0.0

    _, _, _, info_3 = env.step(0)
    assert float(info_3["detection_risk"]) == pytest.approx(first_risk)


def test_alert_calibration_avoids_fast_risk_saturation_for_repeated_direct_successes():
    alert_level = 0.0
    risks = []

    for _ in range(5):
        risks.append(_apply_alert_adjusted_risk(0.6, alert_level))
        alert_level = _advance_alert_level(
            alert_level,
            base_risk=0.6,
            action_success=True,
            attack_method="direct",
        )

    assert risks[0] == pytest.approx(0.6)
    assert risks[-1] > risks[0]
    assert max(risks) < 0.8
    assert alert_level < 0.85


def test_multipath_pomdp_alert_level_raises_detection_risk_and_resets():
    env = make_random_nasim_pomdp_multipath_env(
        min_hosts=8,
        max_hosts=10,
        num_services=3,
        step_limit=60,
        seed=123,
        enable_multi_path=True,
    )

    obs, info = env.reset()
    assert env.alert_level == 0.0

    _, _, _, info_1 = env.step(0)
    first_risk = float(info_1["detection_risk"])
    assert env.alert_level > 0.0

    _, _, _, info_2 = env.step(0)
    second_risk = float(info_2["detection_risk"])
    assert second_risk > first_risk

    env.reset()
    assert env.alert_level == 0.0

    _, _, _, info_3 = env.step(0)
    assert float(info_3["detection_risk"]) == pytest.approx(first_risk)


def test_subnet_monitoring_focuses_targeted_subnet_and_raises_local_risk():
    monitoring = {0: 0.0, 1: 0.0, 2: 0.0}

    monitoring = _advance_subnet_monitoring(
        monitoring,
        target_subnet=2,
        base_risk=0.6,
        action_success=True,
        attack_method="direct",
    )

    assert monitoring[2] > 0.0
    assert monitoring[2] > monitoring[0]
    assert monitoring[2] > monitoring[1]

    risk_after_alert = _apply_alert_adjusted_risk(0.6, 0.25)
    risk_after_subnet = _apply_subnet_monitoring_adjusted_risk(risk_after_alert, monitoring[2])
    assert risk_after_subnet > risk_after_alert


def test_single_path_pomdp_tracks_target_subnet_monitoring_and_resets():
    env = make_random_nasim_pomdp_env(
        min_hosts=8,
        max_hosts=10,
        num_services=3,
        step_limit=60,
        seed=321,
    )

    obs, info = env.reset()
    assert env.subnet_monitoring
    assert all(value == 0.0 for value in env.subnet_monitoring.values())

    action_obj = env.base_env.action_space.get_action(0)
    target_subnet = int(action_obj.target[0]) if hasattr(action_obj, "target") else None

    _, _, _, step_info = env.step(0)
    assert "target_subnet_monitoring" in step_info
    assert "subnet_monitoring_mean" in step_info
    assert "subnet_monitoring_max" in step_info
    if target_subnet is not None:
        assert step_info["target_subnet_monitoring"] == pytest.approx(env.subnet_monitoring[target_subnet])
        assert env.subnet_monitoring[target_subnet] == pytest.approx(max(env.subnet_monitoring.values()))

    env.reset()
    assert all(value == 0.0 for value in env.subnet_monitoring.values())

from __future__ import annotations

import numpy as np

from algos.belief_estimator import BeliefTracker


def test_belief_tracker_prefers_detection_risk_feedback_over_negative_rewards():
    tracker = BeliefTracker(belief_dim=5, momentum=0.0, obs_history_window=16)
    obs = np.zeros(4, dtype=np.float32)

    for _ in range(6):
        belief = tracker.update(
            obs,
            action=0,
            reward=-1.0,
            done=False,
            obs_history=None,
            step_info={"detection_risk": 0.15},
        )

    assert belief[0] == 0.15


def test_belief_tracker_reset_clears_detection_risk_history():
    tracker = BeliefTracker(belief_dim=5, momentum=0.0, obs_history_window=16)
    obs = np.zeros(4, dtype=np.float32)

    tracker.update(
        obs,
        action=0,
        reward=-1.0,
        done=False,
        obs_history=None,
        step_info={"detection_risk": 0.75},
    )
    tracker.reset()
    belief = tracker.update(
        obs,
        action=0,
        reward=-1.0,
        done=False,
        obs_history=None,
        step_info={"detection_risk": 0.10},
    )

    assert belief[0] == 0.10


def test_belief_tracker_updates_hidden_state_proxy_dimensions():
    tracker = BeliefTracker(belief_dim=10, momentum=0.0, obs_history_window=16)
    obs_history = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )

    belief = tracker.update(
        obs_history[-1],
        action=3,
        reward=-0.5,
        done=False,
        obs_history=obs_history,
        step_info={
            "detection_risk": 0.4,
            "alert_level": 0.6,
            "subnet_monitoring_mean": 0.3,
            "target_subnet_monitoring": 0.8,
        },
    )

    assert belief[5] == 0.6
    assert belief[6] == 0.3
    assert belief[7] == 0.8
    assert belief[8] > 0.0
    assert belief[9] > 0.0

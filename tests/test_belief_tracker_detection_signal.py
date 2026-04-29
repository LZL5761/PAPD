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

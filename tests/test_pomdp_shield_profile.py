from __future__ import annotations

import numpy as np
import pytest

from algos.safety_shield import SafetyShield, ShieldActionMeta
from algos.shield_profiles import build_pomdp_shield_config, get_pomdp_weak_coupling_terms


def test_pomdp_shield_profile_matches_selected_pomdp_family():
    cfg = build_pomdp_shield_config()
    relaxed = cfg.mode_profiles["relaxed"]
    guarded = cfg.mode_profiles["guarded"]
    normal = cfg.mode_profiles["normal"]

    assert cfg.high_risk_cutoff == 0.72
    assert cfg.relaxed_to_normal_pressure == 0.36
    assert cfg.normal_to_guarded_pressure == 0.68
    assert cfg.normal_to_relaxed_pressure == 0.29
    assert cfg.guarded_to_normal_pressure == 0.54
    assert relaxed.candidate_top_k == 2
    assert relaxed.rerank_threshold == 0.96
    assert relaxed.rerank_margin == 0.38
    assert normal.candidate_top_k == 3
    assert normal.rerank_threshold == 0.94
    assert normal.rerank_margin == 0.35
    assert guarded.rerank_threshold == 0.86
    assert guarded.replace_enabled is True
    assert guarded.replace_threshold == 0.97
    assert guarded.replace_margin == 0.30
    assert cfg.belief_score_enabled is True
    assert cfg.belief_detection_score_weight == pytest.approx(0.10)
    assert cfg.belief_uncertainty_score_weight == pytest.approx(0.08)
    assert cfg.belief_alert_score_weight == pytest.approx(0.08)
    assert cfg.belief_target_pressure_score_weight == pytest.approx(0.08)
    assert cfg.belief_ambiguity_score_weight == pytest.approx(0.06)


def test_pomdp_shield_can_leave_guarded_under_moderate_pressure():
    shield = SafetyShield(build_pomdp_shield_config())
    shield.mode = "guarded"
    shield.steps_since_switch = shield.cfg.min_mode_dwell_steps

    for idx in range(shield.cfg.history_window):
        shield.record_step(
            action=idx,
            info={"attack_method": "standard", "detection_risk": 0.35},
            reward=1.0,
            done=False,
            belief=np.array([0.30, 0.05, 0.35], dtype=np.float32),
            decision_type="allow",
        )

    assert shield.mode in {"normal", "relaxed"}


def test_pomdp_weak_coupling_terms_are_not_overly_punitive():
    normal_bonus, normal_intervention = get_pomdp_weak_coupling_terms("normal", True)
    guarded_bonus, guarded_intervention = get_pomdp_weak_coupling_terms("guarded", True)

    assert normal_bonus == 0.01
    assert guarded_bonus == 0.03
    assert normal_intervention == guarded_intervention
    assert normal_intervention == 0.015


def test_pomdp_v5_candidate_score_uses_hidden_belief_pressure():
    shield = SafetyShield(build_pomdp_shield_config())
    meta = ShieldActionMeta(
        action=1,
        probability=0.4,
        attack_method="standard",
        detection_risk=0.2,
        target_subnet=1,
        target_host=(1, 0),
        is_remote=False,
        action_type="exploit",
    )
    low_belief = np.zeros(16, dtype=np.float32)
    high_belief = np.zeros(16, dtype=np.float32)
    high_belief[0] = 0.6
    high_belief[2] = 0.7
    high_belief[5] = 0.8
    high_belief[7] = 0.9
    high_belief[9] = 0.5

    assert shield._score_candidate(meta, belief=high_belief) > shield._score_candidate(meta, belief=low_belief)

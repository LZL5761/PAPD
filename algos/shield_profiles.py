from __future__ import annotations

from typing import Tuple

from algos.safety_shield import SafetyShieldConfig, ShieldModeProfile


def build_pomdp_shield_config() -> SafetyShieldConfig:
    """POMDP shield profile selected by the parameter-family tuning run.

    This is the ps_d_mid_success candidate: the tuned PAPD base plus a
    moderate, success-preserving shield.
    """
    return SafetyShieldConfig(
        high_risk_cutoff=0.72,
        relaxed_to_normal_pressure=0.36,
        normal_to_guarded_pressure=0.68,
        normal_to_relaxed_pressure=0.29,
        guarded_to_normal_pressure=0.54,
        belief_score_enabled=True,
        belief_detection_score_weight=0.10,
        belief_uncertainty_score_weight=0.08,
        belief_alert_score_weight=0.08,
        belief_target_pressure_score_weight=0.08,
        belief_ambiguity_score_weight=0.06,
        mode_profiles={
            "relaxed": ShieldModeProfile(
                candidate_top_k=2,
                min_probability_ratio=0.88,
                min_top_probability_ratio=0.54,
                rerank_threshold=0.96,
                rerank_margin=0.38,
                replace_enabled=False,
            ),
            "normal": ShieldModeProfile(
                candidate_top_k=3,
                min_probability_ratio=0.88,
                min_top_probability_ratio=0.54,
                rerank_threshold=0.94,
                rerank_margin=0.35,
                replace_enabled=False,
            ),
            "guarded": ShieldModeProfile(
                candidate_top_k=3,
                min_probability_ratio=0.74,
                min_top_probability_ratio=0.42,
                rerank_threshold=0.86,
                rerank_margin=0.24,
                replace_enabled=True,
                replace_threshold=0.97,
                replace_margin=0.30,
            ),
        },
    )


def build_mdp_shield_config() -> SafetyShieldConfig:
    """Current best-known MDP shield profile.

    Goal:
    - keep the same tuned PAPD base as non-shield PAPD
    - avoid relaxed-mode lock-in seen in MDP evaluation
    - make the shield active enough to expose the real success/risk tradeoff
    """
    return SafetyShieldConfig(
        high_risk_cutoff=0.62,
        relaxed_to_normal_pressure=0.30,
        normal_to_guarded_pressure=0.56,
        normal_to_relaxed_pressure=0.18,
        guarded_to_normal_pressure=0.40,
        mode_profiles={
            "relaxed": ShieldModeProfile(
                candidate_top_k=3,
                min_probability_ratio=0.84,
                min_top_probability_ratio=0.48,
                rerank_threshold=0.91,
                rerank_margin=0.28,
                replace_enabled=False,
            ),
            "normal": ShieldModeProfile(
                candidate_top_k=4,
                min_probability_ratio=0.82,
                min_top_probability_ratio=0.45,
                rerank_threshold=0.88,
                rerank_margin=0.24,
                replace_enabled=False,
            ),
            "guarded": ShieldModeProfile(
                candidate_top_k=4,
                min_probability_ratio=0.70,
                min_top_probability_ratio=0.34,
                rerank_threshold=0.76,
                rerank_margin=0.16,
                replace_enabled=True,
                replace_threshold=0.91,
                replace_margin=0.20,
            ),
        },
    )


def get_pomdp_weak_coupling_terms(mode: str, intervened: bool) -> Tuple[float, float]:
    """Return (mode_bonus, intervention_bonus) for POMDP weak coupling."""
    mode_bonus = {
        "relaxed": 0.00,
        "normal": 0.01,
        "guarded": 0.03,
    }.get(str(mode), 0.01)
    intervention_bonus = 0.015 if intervened else 0.0
    return float(mode_bonus), float(intervention_bonus)


def get_mdp_weak_coupling_terms(mode: str, intervened: bool) -> Tuple[float, float]:
    """Return (mode_bonus, intervention_bonus) for MDP weak coupling.

    Lighter than POMDP, but not near-zero: MDP shield needs enough training
    signal to avoid collapsing back into almost-always-relaxed behavior.
    """
    mode_bonus = {
        "relaxed": 0.00,
        "normal": 0.04,
        "guarded": 0.10,
    }.get(str(mode), 0.04)
    intervention_bonus = 0.05 if intervened else 0.0
    return float(mode_bonus), float(intervention_bonus)

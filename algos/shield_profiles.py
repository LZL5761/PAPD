from __future__ import annotations

from typing import Tuple

from algos.safety_shield import SafetyShieldConfig, ShieldModeProfile


def build_pomdp_shield_config() -> SafetyShieldConfig:
    """Current best-known POMDP shield profile.

    Keep this close to the version that already showed:
    - success drop under control
    - overall/key risk roughly halved
    - dynamic mode switching actually active
    """
    return SafetyShieldConfig(
        relaxed_to_normal_pressure=0.36,
        normal_to_guarded_pressure=0.60,
        normal_to_relaxed_pressure=0.28,
        guarded_to_normal_pressure=0.44,
        mode_profiles={
            "relaxed": ShieldModeProfile(
                candidate_top_k=2,
                min_probability_ratio=0.82,
                min_top_probability_ratio=0.48,
                rerank_threshold=0.90,
                rerank_margin=0.28,
                replace_enabled=False,
            ),
            "normal": ShieldModeProfile(
                candidate_top_k=3,
                min_probability_ratio=0.80,
                min_top_probability_ratio=0.45,
                rerank_threshold=0.88,
                rerank_margin=0.24,
                replace_enabled=False,
            ),
            "guarded": ShieldModeProfile(
                candidate_top_k=3,
                min_probability_ratio=0.68,
                min_top_probability_ratio=0.32,
                rerank_threshold=0.74,
                rerank_margin=0.14,
                replace_enabled=True,
                replace_threshold=0.92,
                replace_margin=0.20,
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
        "normal": 0.11,
        "guarded": 0.25,
    }.get(str(mode), 0.11)
    intervention_bonus = 0.13 if intervened else 0.0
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

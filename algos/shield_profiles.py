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
    )


def build_mdp_shield_config() -> SafetyShieldConfig:
    """MDP-specific shield profile.

    Goal:
    - keep a useful amount of risk suppression
    - avoid letting `normal` rerank so aggressively that success collapses
    - keep `guarded` rare and only as a tail-risk fallback
    """
    return SafetyShieldConfig(
        relaxed_to_normal_pressure=0.26,
        normal_to_guarded_pressure=0.58,
        normal_to_relaxed_pressure=0.20,
        guarded_to_normal_pressure=0.46,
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
                min_probability_ratio=0.79,
                min_top_probability_ratio=0.44,
                rerank_threshold=0.86,
                rerank_margin=0.26,
                replace_enabled=False,
            ),
            "guarded": ShieldModeProfile(
                candidate_top_k=3,
                min_probability_ratio=0.68,
                min_top_probability_ratio=0.32,
                rerank_threshold=0.72,
                rerank_margin=0.14,
                replace_enabled=True,
                replace_threshold=0.90,
                replace_margin=0.18,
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

    Slightly lighter than POMDP because MDP already observes more,
    and we do not want weak coupling to over-amplify conservatism.
    """
    mode_bonus = {
        "relaxed": 0.00,
        "normal": 0.05,
        "guarded": 0.14,
    }.get(str(mode), 0.05)
    intervention_bonus = 0.08 if intervened else 0.0
    return float(mode_bonus), float(intervention_bonus)

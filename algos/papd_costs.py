from __future__ import annotations

from typing import Iterable


METHOD_MULTIPLIERS = {
    "direct": 1.70,
    "standard": 1.00,
    "stealth": 0.90,
    "multistep": 0.90,
}

GOAL_SUBNET_MULTIPLIER = 1.30
REMOTE_ACTION_MULTIPLIER = 1.20
DIRECT_KEY_RISK_BONUS = 0.08
MAX_WEIGHTED_COST = 1.6


def get_adaptive_cost_limit(max_goal_depth: float) -> float:
    """Return a tighter depth-aware cost limit for PAPD training."""
    if max_goal_depth <= 1.0:
        return 0.36
    if max_goal_depth <= 2.0:
        return 0.40
    if max_goal_depth <= 3.0:
        return 0.44
    return 0.48


def compute_weighted_detect_cost(
    *,
    base_detection_risk: float,
    attack_method: str,
    target_subnet: int | None,
    goal_subnets: Iterable[int],
    final_goal_subnets: Iterable[int] | None = None,
    is_remote: bool,
) -> float:
    """Amplify training cost for key risky actions without changing env rewards."""
    base = max(0.0, float(base_detection_risk))
    if base == 0.0:
        return 0.0

    weighted = base * METHOD_MULTIPLIERS.get(attack_method, 1.0)
    goal_subnet_set = set(goal_subnets)
    final_goal_subnet_set = set(final_goal_subnets or [])

    if target_subnet is not None and target_subnet in goal_subnet_set:
        weighted *= GOAL_SUBNET_MULTIPLIER
    if is_remote:
        weighted *= REMOTE_ACTION_MULTIPLIER
    if (
        attack_method == "direct"
        and target_subnet is not None
        and (target_subnet in goal_subnet_set or target_subnet in final_goal_subnet_set)
    ):
        weighted += DIRECT_KEY_RISK_BONUS

    return min(weighted, MAX_WEIGHTED_COST)

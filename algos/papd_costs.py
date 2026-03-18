from __future__ import annotations

from typing import Iterable


METHOD_MULTIPLIERS = {
    "direct": 1.45,
    "standard": 1.10,
    "stealth": 0.92,
    "multistep": 0.90,
}

GOAL_SUBNET_MULTIPLIER = 1.18
REMOTE_ACTION_MULTIPLIER = 1.10
MAX_WEIGHTED_COST = 1.6


def get_adaptive_cost_limit(max_goal_depth: float) -> float:
    """Return a moderated depth-aware cost limit for PAPD training (方案一：平衡型)."""
    if max_goal_depth <= 1.0:
        return 0.40  # 从 0.30 提高
    if max_goal_depth <= 2.0:
        return 0.45  # 从 0.35 提高
    if max_goal_depth <= 3.0:
        return 0.50  # 从 0.40 提高
    return 0.55     # 从 0.45 提高


def compute_weighted_detect_cost(
    *,
    base_detection_risk: float,
    attack_method: str,
    target_subnet: int | None,
    goal_subnets: Iterable[int],
    is_remote: bool,
) -> float:
    """Amplify training cost for key risky actions without changing env rewards."""
    base = max(0.0, float(base_detection_risk))
    if base == 0.0:
        return 0.0

    weighted = base * METHOD_MULTIPLIERS.get(attack_method, 1.0)
    goal_subnet_set = set(goal_subnets)
    if target_subnet is not None and target_subnet in goal_subnet_set:
        weighted *= GOAL_SUBNET_MULTIPLIER
    if is_remote:
        weighted *= REMOTE_ACTION_MULTIPLIER

    return min(weighted, MAX_WEIGHTED_COST)

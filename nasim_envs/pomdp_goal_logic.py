from __future__ import annotations

from collections.abc import Mapping
import random
from typing import Iterable


FAR_GOAL_SUBNETS = {4, 5}
SPECIAL_HOST_2_0 = (2, 0)
SPECIAL_HOST_2_0_PROB = 0.3


def _normalize_depths(subnet_depths: Mapping[int, float] | Iterable[float] | None) -> dict[int, float]:
    if subnet_depths is None:
        return {}
    if isinstance(subnet_depths, Mapping):
        return {int(k): float(v) for k, v in subnet_depths.items()}
    return {int(idx): float(depth) for idx, depth in enumerate(subnet_depths)}


def derive_mdp_final_goal_targets(
    goal_hosts: set[tuple[int, int]],
    goal_subnets: set[int],
    subnet_depths: Mapping[int, float] | Iterable[float] | None = None,
) -> tuple[set[tuple[int, int]], set[int]]:
    goal_hosts = set(goal_hosts)
    goal_subnets = set(int(s) for s in goal_subnets)
    depths = _normalize_depths(subnet_depths)

    if not goal_hosts or not goal_subnets or not depths:
        return goal_hosts, goal_subnets

    max_depth = max(depths[int(subnet)] for subnet in goal_subnets)
    final_goal_subnets = {int(subnet) for subnet in goal_subnets if depths[int(subnet)] == max_depth}
    final_goal_hosts = {(int(subnet), int(host)) for (subnet, host) in goal_hosts if int(subnet) in final_goal_subnets}
    return final_goal_hosts, final_goal_subnets


def apply_special_final_goal_host_selection(
    final_goal_hosts: set[tuple[int, int]],
    rng: random.Random | None = None,
) -> set[tuple[int, int]]:
    final_goal_hosts = {(int(subnet), int(host)) for (subnet, host) in final_goal_hosts}
    if len(final_goal_hosts) != 2 or SPECIAL_HOST_2_0 not in final_goal_hosts:
        return final_goal_hosts

    other_host = next(iter(final_goal_hosts - {SPECIAL_HOST_2_0}))
    chooser = rng if rng is not None else random
    if chooser.random() < SPECIAL_HOST_2_0_PROB:
        return {SPECIAL_HOST_2_0}
    return {other_host}


def resolve_final_goal_targets(
    goal_hosts: set[tuple[int, int]],
    goal_subnets: set[int],
    subnet_depths: Mapping[int, float] | Iterable[float] | None = None,
    rng: random.Random | None = None,
) -> tuple[set[tuple[int, int]], set[int]]:
    final_goal_hosts, final_goal_subnets = derive_mdp_final_goal_targets(
        goal_hosts,
        goal_subnets,
        subnet_depths,
    )
    selected_goal_hosts = apply_special_final_goal_host_selection(final_goal_hosts, rng=rng)
    if not selected_goal_hosts:
        return final_goal_hosts, final_goal_subnets
    selected_goal_subnets = {int(subnet) for (subnet, _) in selected_goal_hosts}
    return selected_goal_hosts, selected_goal_subnets


def compute_mdp_style_goal_bonus(
    goal_subnets: set[int],
    ep_steps: int,
    step_limit: int,
    speed_bonus_scale: float,
) -> float:
    goal_subnets = {int(subnet) for subnet in goal_subnets}
    is_far_goal_scene = bool(goal_subnets) and all(subnet in FAR_GOAL_SUBNETS for subnet in goal_subnets)
    has_subnet5_goal = 5 in goal_subnets

    if is_far_goal_scene:
        base_goal_reward = 35.0 if has_subnet5_goal else 25.0
    else:
        base_goal_reward = 15.0

    speed_bonus = float(speed_bonus_scale) * max(0.0, 1.0 - float(ep_steps) / float(step_limit))
    return float(base_goal_reward + speed_bonus)

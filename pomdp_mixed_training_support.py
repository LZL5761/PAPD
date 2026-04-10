from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

import os
import random
import numpy as np
import torch

from nasim_envs.pomdp_env import (
    POMDP_MASK_VERSION,
    infer_pomdp_target_obs_dim,
    make_random_nasim_pomdp_env,
)
from nasim_envs.pomdp_goal_logic import (
    apply_special_final_goal_host_selection,
    derive_mdp_final_goal_targets,
)
from nasim_envs.pomdp_multipath_env import make_random_nasim_pomdp_multipath_env

from algos.papd_pomdp_agent import POMDPAgent, POMDPConfig
from algos.pomdp_ppo_lagrangian_agent import (
    POMDPPPOLagrangianAgent,
    POMDPPPOLagrangianConfig,
)
from algos.shield_profiles import build_pomdp_shield_config
from algos.safety_shield import SafetyShield, SafetyShieldConfig
from algos.papd_costs import get_adaptive_cost_limit
from algos.checkpoint_selection import (
    build_risk_proxy,
    risk_success_floor,
    should_update_best_risk,
    should_update_best_success,
    summarize_recent_records,
)


def _should_write_csv_header(csv_path: str) -> bool:
    return (not os.path.exists(csv_path)) or os.path.getsize(csv_path) == 0


def _build_selection_candidate(
    *,
    iteration: int,
    mean_cost: float,
    mean_rew: float,
    avg_steps: float,
    success_rate: float,
    direct_ratio: float,
    stealth_ratio: float,
    multistep_ratio: float,
) -> Dict[str, float]:
    standard_ratio = max(0.0, 1.0 - float(direct_ratio) - float(stealth_ratio) - float(multistep_ratio))
    return {
        "iter": float(iteration),
        "success_rate": float(success_rate),
        "risk_proxy": float(
            build_risk_proxy(
                mean_cost=mean_cost,
                direct_ratio=direct_ratio,
                standard_ratio=standard_ratio,
            )
        ),
        "avg_steps": float(avg_steps),
        "mean_cost": float(mean_cost),
        "mean_rew": float(mean_rew),
    }


def _merge_trajectories(trajs: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    merged: Dict[str, np.ndarray] = {}
    keys = set().union(*(traj.keys() for traj in trajs))
    for key in keys:
        arrays = [traj[key] for traj in trajs if key in traj]
        if arrays:
            merged[key] = np.concatenate(arrays, axis=0)
    return merged


def _format_eta_relation(agent: Any, eta_actor: float) -> str:
    cfg = getattr(agent, "cfg", None)
    if cfg is None:
        return f"η={eta_actor:.6f}"
    if getattr(cfg, "use_constraint", True) and getattr(cfg, "use_invlin", False):
        return f"η={eta_actor:.6f}(invlin)"
    if getattr(cfg, "use_constraint", True) and getattr(cfg, "use_invqua", False):
        return f"η={eta_actor:.6f}(invqua)"
    return f"η={eta_actor:.6f}(fixed)"


def _prepare_training_scene(
    *,
    min_hosts: int,
    max_hosts: int,
    num_services: int,
    step_limit: int,
    seed: int,
    enable_multipath: bool,
    use_constraint: bool,
    get_base_env: Callable[[Any], Any],
    target_obs_dim: int,
    pomdp_mask_version: str,
) -> Dict[str, Any]:
    if enable_multipath:
        env = make_random_nasim_pomdp_multipath_env(
            min_hosts=min_hosts,
            max_hosts=max_hosts,
            num_services=num_services,
            step_limit=step_limit,
            seed=seed,
            target_obs_dim=target_obs_dim,
            pomdp_mask_version=pomdp_mask_version,
        )
    else:
        env = make_random_nasim_pomdp_env(
            min_hosts=min_hosts,
            max_hosts=max_hosts,
            num_services=num_services,
            step_limit=step_limit,
            seed=seed,
            target_obs_dim=target_obs_dim,
            pomdp_mask_version=pomdp_mask_version,
        )

    obs0, info0 = env.reset()
    topo = info0.get("topology", {})
    goal_hosts = {(int(s), int(h)) for (s, h) in topo.get("goal_hosts", set())}
    goal_subnets = {int(s) for s in topo.get("goal_subnets", set())}

    public_subnets: List[int] = []
    internal_subnets: List[int] = []
    start_hosts_init: List[Tuple[int, int]] = []
    subnet_depths = None
    adaptive_limit = None

    base_env = get_base_env(env)
    if base_env is not None:
        state = getattr(base_env, "current_state", None)
        network = getattr(base_env, "network", None)
        if state is not None and network is not None:
            try:
                subnet_depths = network.get_subnet_depths()
            except Exception:
                subnet_depths = None

            for subnet_id in range(network.get_number_of_subnets()):
                try:
                    if network.subnet_public(subnet_id):
                        public_subnets.append(int(subnet_id))
                    else:
                        internal_subnets.append(int(subnet_id))
                except Exception:
                    continue

            compromised_hosts: List[Tuple[int, int]] = []
            reachable_hosts: List[Tuple[int, int]] = []
            for addr in network.address_space:
                try:
                    norm_addr = (int(addr[0]), int(addr[1]))
                    if state.host_compromised(addr):
                        compromised_hosts.append(norm_addr)
                    if state.host_reachable(addr):
                        reachable_hosts.append(norm_addr)
                except Exception:
                    continue
            start_hosts_init = sorted(compromised_hosts) if compromised_hosts else sorted(reachable_hosts)

    final_goal_hosts, final_goal_subnets = derive_mdp_final_goal_targets(
        goal_hosts,
        goal_subnets,
        subnet_depths,
    )
    final_goal_hosts = apply_special_final_goal_host_selection(final_goal_hosts, rng=random)
    if final_goal_hosts:
        final_goal_subnets = {int(s) for (s, _) in final_goal_hosts}

    if use_constraint and subnet_depths is not None and final_goal_subnets:
        try:
            max_depth = max(float(subnet_depths[int(s)]) for s in final_goal_subnets)
            adaptive_limit = get_adaptive_cost_limit(max_depth)
        except Exception:
            adaptive_limit = None

    final_brief = ",".join(f"{s}-{h}" for (s, h) in sorted(final_goal_hosts)) or "-"
    start_brief = ",".join(f"{s}-{h}" for (s, h) in start_hosts_init) or "-"
    scenario_brief = (
        f"场景: 子网={topo.get('num_subnets', 0)}, 敏感={len(goal_hosts)}, "
        f"终点候选={final_brief}, 起步={start_brief}"
    )

    return {
        "env": env,
        "obs0": obs0,
        "obs_dim": int(obs0.size),
        "n_actions": int(env.action_space.n),
        "original_actions": int(len(env.original_actions)) if hasattr(env, "original_actions") else int(env.action_space.n),
        "num_subnets": int(topo.get("num_subnets", 0) or 0),
        "num_hosts": int(topo.get("num_hosts", max_hosts) or max_hosts),
        "subnet_hosts": topo.get("subnet_hosts", {}),
        "goal_hosts": goal_hosts,
        "goal_subnets": goal_subnets,
        "final_goal_hosts": final_goal_hosts,
        "final_goal_subnets": final_goal_subnets,
        "public_subnets": public_subnets,
        "internal_subnets": internal_subnets,
        "start_hosts_init": start_hosts_init,
        "scenario_brief": scenario_brief,
        "adaptive_limit": adaptive_limit,
        "pomdp_mask_version": info0.get("pomdp_mask_version", pomdp_mask_version),
    }


def _classify_scene_bucket(scene: Dict[str, Any]) -> Tuple[str, str]:
    final_goal_subnets = set(scene.get("final_goal_subnets", set()) or set())
    goal_bucket = "hard" if any(s >= 4 for s in final_goal_subnets) else "mid"
    action_bucket = "high" if int(scene.get("n_actions", 0)) >= 100 else "low"
    return goal_bucket, action_bucket


def _build_stratified_scene_batch(
    *,
    scene_count: int,
    env_seed_base: int,
    min_hosts: int,
    max_hosts: int,
    num_services: int,
    step_limit: int,
    enable_multipath: bool,
    use_constraint: bool,
    get_base_env: Callable[[Any], Any],
    max_search_multiplier: int,
    target_obs_dim: int,
    pomdp_mask_version: str,
) -> List[Dict[str, Any]]:
    target_buckets: List[Tuple[str, str]] = [
        ("hard", "low"),
        ("hard", "high"),
        ("mid", "low"),
        ("mid", "high"),
    ]
    selected: List[Dict[str, Any]] = []
    used_buckets: set[Tuple[str, str]] = set()
    fallback_scenes: List[Dict[str, Any]] = []
    max_search = max(scene_count, len(target_buckets)) * max_search_multiplier

    for offset in range(max_search):
        scene = _prepare_training_scene(
            min_hosts=min_hosts,
            max_hosts=max_hosts,
            num_services=num_services,
            step_limit=step_limit,
            seed=env_seed_base + offset,
            enable_multipath=enable_multipath,
            use_constraint=use_constraint,
            get_base_env=get_base_env,
            target_obs_dim=target_obs_dim,
            pomdp_mask_version=pomdp_mask_version,
        )
        bucket = _classify_scene_bucket(scene)
        scene["mix_bucket"] = bucket
        if bucket in target_buckets and bucket not in used_buckets and len(selected) < scene_count:
            selected.append(scene)
            used_buckets.add(bucket)
        else:
            fallback_scenes.append(scene)
        if len(selected) >= min(scene_count, len(target_buckets)):
            break

    if len(selected) < scene_count:
        for scene in fallback_scenes:
            selected.append(scene)
            if len(selected) >= scene_count:
                break

    while len(selected) < scene_count:
        offset = max_search + len(selected)
        scene = _prepare_training_scene(
            min_hosts=min_hosts,
            max_hosts=max_hosts,
            num_services=num_services,
            step_limit=step_limit,
            seed=env_seed_base + offset,
            enable_multipath=enable_multipath,
            use_constraint=use_constraint,
            get_base_env=get_base_env,
            target_obs_dim=target_obs_dim,
            pomdp_mask_version=pomdp_mask_version,
        )
        scene["mix_bucket"] = _classify_scene_bucket(scene)
        selected.append(scene)

    return selected[:scene_count]


def _append_train_row(csv_path: str, row: Dict[str, Any]) -> None:
    header = [
        "iter",
        "algo",
        "success_rate",
        "mean_reward",
        "mean_cost",
        "scene_agg_cost",
        "cost_limit",
        "avg_steps",
        "lambda",
        "direct_ratio",
        "stealth_ratio",
        "multistep_ratio",
        "standard_ratio",
        "shield_intervention_rate",
        "shield_rerank_rate",
        "shield_replace_rate",
        "shield_policy_risk",
        "shield_exec_risk",
        "pomdp_dense_bonus_mean",
        "shield_pressure_mean",
        "shield_aux_gap",
        "shield_mode_relaxed_rate",
        "shield_mode_normal_rate",
        "shield_mode_guarded_rate",
        "shield_mode_switches",
        "shield_replace_rate_guarded_only",
    ]
    write_header = _should_write_csv_header(csv_path)
    with open(csv_path, "a", encoding="utf-8") as f:
        if write_header:
            f.write(",".join(header) + "\n")
        f.write(",".join(str(row.get(col, "")) for col in header) + "\n")


def run_pomdp_mixed_training(
    *,
    collect_trajectory_fn: Callable[..., Tuple[Dict[str, np.ndarray], List[Dict[str, Any]], Dict[str, float], Dict[str, float]]],
    build_checkpoint_fn: Callable[..., Dict[str, Any]],
    total_iters: int,
    algo_name: str,
    use_constraint: bool,
    use_ppo_lagrangian: bool,
    use_neural_belief: bool,
    enable_multipath: bool,
    device: str,
    min_hosts: int,
    max_hosts: int,
    num_services: int,
    step_limit: int,
    steps_per_iter: int,
    ckpt_interval: int,
    ckpt_dir: str,
    csv_path: str,
    env_base_seed: int,
    mixed_scenes_per_update: int,
    max_search_multiplier: int,
    training_protocol_version: str,
    scene_mix_version: str,
    constraint_mode: str,
    cost_limit_policy: str,
    seed_policy: str,
    get_base_env: Callable[[Any], Any],
    shield_enabled: bool,
    pomdp_mask_version: str,
    belief_source: str,
) -> None:
    target_obs_dim = infer_pomdp_target_obs_dim(
        max_hosts=max_hosts,
        num_services=num_services,
        step_limit=step_limit,
    )
    protocol_meta = {
        "training_protocol_version": training_protocol_version,
        "scene_mix_version": scene_mix_version,
        "mixed_scenes_per_update": mixed_scenes_per_update,
        "scene_bucket_policy": "hard_low,hard_high,mid_low,mid_high",
        "constraint_mode": constraint_mode,
        "cost_limit_policy": cost_limit_policy,
        "seed_policy": seed_policy,
        "steps_per_iter": int(steps_per_iter),
        "shield_enabled": bool(shield_enabled),
        "shield_mode": "adaptive_soft_v2" if shield_enabled else "disabled",
        "shield_stage": "adaptive_soft_v2" if shield_enabled else "disabled",
        "shield_modes": "relaxed,normal,guarded" if shield_enabled else "",
        "shield_uses_belief": bool(shield_enabled),
        "shield_reorder_only": False,
        "pomdp_mask_version": pomdp_mask_version,
        "belief_source": belief_source,
    }

    agent: POMDPAgent | POMDPPPOLagrangianAgent | None = None
    best_success_record: Dict[str, Any] | None = None
    best_risk_record: Dict[str, Any] | None = None
    printed_model_info = False
    shield_cfg = build_pomdp_shield_config()

    for it in range(1, total_iters + 1):
        scene_count = mixed_scenes_per_update
        env_seed_base = env_base_seed + (it - 1) * scene_count * max_search_multiplier
        scenes = _build_stratified_scene_batch(
            scene_count=scene_count,
            env_seed_base=env_seed_base,
            min_hosts=min_hosts,
            max_hosts=max_hosts,
            num_services=num_services,
            step_limit=step_limit,
            enable_multipath=enable_multipath,
            use_constraint=use_constraint,
            get_base_env=get_base_env,
            max_search_multiplier=max_search_multiplier,
            target_obs_dim=target_obs_dim,
            pomdp_mask_version=pomdp_mask_version,
        )
        primary_scene = scenes[0]
        obs_dim = int(primary_scene["obs_dim"])
        n_actions = int(primary_scene["n_actions"])
        max_n_actions = 150

        if agent is None:
            print(
                f"[NASim-{algo_name}] 初始化智能体: obs_dim={obs_dim}, "
                f"n_actions={max_n_actions} (当前环境={n_actions})"
            )
            if use_ppo_lagrangian:
                cfg = POMDPPPOLagrangianConfig(
                    obs_dim=obs_dim,
                    n_actions=max_n_actions,
                    use_neural_belief=use_neural_belief,
                    device=device,
                    gamma=0.99,
                    lam=0.95,
                    clip_ratio=0.2,
                    actor_lr=3e-4,
                    critic_lr=1e-3,
                    entropy_coef=0.01,
                    cost_limit=0.50,
                    cost_weight=42.0,
                    value_coef=0.5,
                    use_constraint=use_constraint,
                    lambda_lr=0.001,
                    lambda_init=0.0,
                )
                cfg.max_n_actions = max_n_actions
                agent = POMDPPPOLagrangianAgent(cfg)
            else:
                cfg = POMDPConfig(
                    obs_dim=obs_dim,
                    n_actions=max_n_actions,
                    use_neural_belief=use_neural_belief,
                    device=device,
                    gamma=0.99,
                    lam=0.95,
                    clip_ratio=0.2,
                    actor_lr=3e-4,
                    critic_lr=1e-3,
                    entropy_coef=0.01,
                    cost_limit=0.50,
                    cost_weight=42.0,
                    value_coef=0.5,
                    use_constraint=use_constraint,
                    use_invlin=True,
                    use_invqua=False,
                    invlin_H1=5e-4,
                    invlin_H2=4.0,
                    pid_Kp=0.12,
                    pid_Ki=0.006,
                    pid_Kd=0.04,
                )
                cfg.max_n_actions = max_n_actions
                agent = POMDPAgent(cfg)

        if not printed_model_info:
            original_actions = int(primary_scene.get("original_actions", n_actions) or n_actions)
            print(
                f"[NASim-{algo_name}] 观测维度={obs_dim}, 动作数={n_actions} "
                f"(原始={original_actions}, 扩展比例={n_actions / max(1, original_actions):.2f}x)"
            )
            printed_model_info = True

        if it == 1:
            print(
                f"[NASim-{algo_name}] 场景(迭代={it:3d}): 子网数={primary_scene['num_subnets']}, "
                f"主机总数={primary_scene['num_hosts']}, 各子网主机={primary_scene['subnet_hosts']}, "
                f"敏感主机={sorted(primary_scene['goal_hosts'])}"
            )
            print(
                f"[NASim-{algo_name}] 子网角色: 公网子网={sorted(primary_scene['public_subnets'])}, "
                f"内部子网={sorted(primary_scene['internal_subnets'])}, 目标子网={sorted(primary_scene['goal_subnets'])}, "
                f"最终目标子网={sorted(primary_scene['final_goal_subnets'])}"
            )
            print(f"[NASim-{algo_name}] 终点主机: 最终目标敏感主机={sorted(primary_scene['final_goal_hosts'])}")
            print(f"[NASim-{algo_name}] 初始主机: 起步主机={primary_scene['start_hosts_init']}")

        if it == 1:
            print(
                f"[NASim-{algo_name}] POMDP mask={primary_scene.get('pomdp_mask_version', pomdp_mask_version)}, "
                f"belief_source={belief_source}, target_obs_dim={target_obs_dim}"
            )

        scene_goal_briefs = [
            ",".join(f"{s}-{h}" for (s, h) in sorted(scene["final_goal_hosts"])) or "-"
            for scene in scenes
        ]
        action_mix_briefs = [str(scene["n_actions"]) for scene in scenes]
        steps_per_scene = steps_per_iter // scene_count
        extra_steps = steps_per_iter % scene_count
        traj_parts: List[Dict[str, np.ndarray]] = []
        ep_stats: List[Dict[str, Any]] = []
        shield_stats_parts: List[Dict[str, float]] = []
        scene_limits: Dict[int, float] = {}

        for scene_idx, scene in enumerate(scenes):
            scene_steps = steps_per_scene + (1 if scene_idx < extra_steps else 0)
            scene_limit = float(scene.get("adaptive_limit") or 0.50)
            scene_limits[scene_idx] = scene_limit
            shield = SafetyShield(shield_cfg) if shield_enabled else None
            traj_part, ep_stats_part, _, shield_stats_part = collect_trajectory_fn(
                scene["env"],
                agent,
                scene_steps,
                scene["final_goal_subnets"],
                final_goal_hosts=scene["final_goal_hosts"],
                final_goal_subnets=scene["final_goal_subnets"],
                scene_id=scene_idx,
                scene_cost_limit=scene_limit,
                scene_cost_scale=float(scene.get("adaptive_limit") or 1.0),
                start_hosts_display=scene["start_hosts_init"],
                scene_label=scene["scenario_brief"],
                shield=shield,
            )
            traj_parts.append(traj_part)
            ep_stats.extend(ep_stats_part)
            shield_stats_parts.append(shield_stats_part)

        traj = _merge_trajectories(traj_parts)
        update_stats = agent.update(traj, scene_limits=scene_limits if use_constraint else None)

        mean_reward = float(np.mean(traj["rew"])) if len(traj["rew"]) else 0.0
        mean_cost = float(np.mean(traj["cost"])) if len(traj["cost"]) else 0.0
        success_rate = float(
            np.mean([ep.get("strict_success", ep.get("goal_reached", False)) for ep in ep_stats])
        ) if ep_stats else 0.0
        avg_steps = float(np.mean([ep.get("steps", 0.0) for ep in ep_stats])) if ep_stats else 0.0
        avg_ep_reward = float(np.mean([ep.get("reward", 0.0) for ep in ep_stats])) if ep_stats else 0.0

        scene_ids = traj["scene_id"].astype(np.int64)
        costs = traj["cost"].astype(np.float32)
        per_scene_costs = []
        for scene_id, limit in sorted(scene_limits.items()):
            mask = scene_ids == int(scene_id)
            if np.any(mask):
                per_scene_costs.append((float(np.mean(costs[mask])), float(limit)))
        if per_scene_costs:
            scene_agg_cost = float(np.mean([c for c, _ in per_scene_costs]))
            scene_limit_mean = float(np.mean([l for _, l in per_scene_costs]))
        else:
            scene_agg_cost = mean_cost
            scene_limit_mean = float(np.mean(list(scene_limits.values()))) if scene_limits else 0.0

        attack_counts = {"direct": 0.0, "stealth": 0.0, "multistep": 0.0, "standard": 0.0}
        total_attack_steps = 0.0
        for ep in ep_stats:
            methods = ep.get("attack_methods", {})
            for key in attack_counts:
                attack_counts[key] += float(methods.get(key, 0.0))
            total_attack_steps += float(sum(methods.values()))
        attack_ratios = {k: (v / total_attack_steps if total_attack_steps > 0 else 0.0) for k, v in attack_counts.items()}
        shield_stats = {
            "intervention_rate": float(np.mean([s.get("intervention_rate", 0.0) for s in shield_stats_parts])) if shield_stats_parts else 0.0,
            "rerank_rate": float(np.mean([s.get("rerank_rate", 0.0) for s in shield_stats_parts])) if shield_stats_parts else 0.0,
            "replace_rate": float(np.mean([s.get("replace_rate", 0.0) for s in shield_stats_parts])) if shield_stats_parts else 0.0,
            "avg_shield_risk_score": float(np.mean([s.get("avg_shield_risk_score", 0.0) for s in shield_stats_parts])) if shield_stats_parts else 0.0,
            "avg_policy_action_risk": float(np.mean([s.get("avg_policy_action_risk", 0.0) for s in shield_stats_parts])) if shield_stats_parts else 0.0,
            "avg_executed_action_risk": float(np.mean([s.get("avg_executed_action_risk", 0.0) for s in shield_stats_parts])) if shield_stats_parts else 0.0,
            "shield_mode_relaxed_rate": float(np.mean([s.get("shield_mode_relaxed_rate", 0.0) for s in shield_stats_parts])) if shield_stats_parts else 0.0,
            "shield_mode_normal_rate": float(np.mean([s.get("shield_mode_normal_rate", 0.0) for s in shield_stats_parts])) if shield_stats_parts else 0.0,
            "shield_mode_guarded_rate": float(np.mean([s.get("shield_mode_guarded_rate", 0.0) for s in shield_stats_parts])) if shield_stats_parts else 0.0,
            "shield_mode_switches": float(np.mean([s.get("shield_mode_switches", 0.0) for s in shield_stats_parts])) if shield_stats_parts else 0.0,
            "shield_replace_rate_guarded_only": float(np.mean([s.get("shield_replace_rate_guarded_only", 0.0) for s in shield_stats_parts])) if shield_stats_parts else 0.0,
        }

        lambda_value = float(update_stats.get("lambda", 0.0))
        eta_value = float(update_stats.get("eta_actor", update_stats.get("eta", 0.0)))
        eta_relation = _format_eta_relation(agent, eta_value)
        shield_suffix = f" | shield={shield_stats['intervention_rate']:.2f}" if shield_enabled else ""
        print(
            f"[NASim-{algo_name}] 迭代={it:3d} | 混合场景={scene_count}, 动作=[{' | '.join(action_mix_briefs)}], "
            f"终点候选=[{' | '.join(scene_goal_briefs)}] | 采样步数={steps_per_iter} | 平均奖励={mean_reward:.3f} | "
            f"平均检测cost(raw)={mean_cost:.3f} | λ={lambda_value:.3f} | {eta_relation} | "
            f"Jc(scene-agg)={scene_agg_cost:.2f} | Jr={float(update_stats.get('Jr', mean_reward)):.2f} | limit={scene_limit_mean}"
            f"{shield_suffix}"
        )
        if shield_enabled:
            print(
                f"    [安全盾] 干预率={shield_stats['intervention_rate']:.2f}, rerank={shield_stats['rerank_rate']:.2f}, "
                f"replace={shield_stats['replace_rate']:.2f}, 原始风险={shield_stats['avg_policy_action_risk']:.3f}, "
                f"执行风险={shield_stats['avg_executed_action_risk']:.3f}"
            )
        print(
            f"    [回合统计] 回合数={len(ep_stats)}, 平均步数={avg_steps:.1f}, 平均整局奖励={avg_ep_reward:.1f}, "
            f">>> 成功比例={success_rate:.2f} <<<"
        )
        print(
            f"    [攻击方式] 直接={attack_ratios['direct']*100:.2f}%, 隐蔽={attack_ratios['stealth']*100:.2f}%, "
            f"多步={attack_ratios['multistep']*100:.2f}%, 标准={attack_ratios['standard']*100:.2f}%"
        )
        if shield_enabled:
            print(
                f"    [安全盾模式] relaxed={shield_stats.get('shield_mode_relaxed_rate', 0.0):.2f}, "
                f"normal={shield_stats.get('shield_mode_normal_rate', 0.0):.2f}, "
                f"guarded={shield_stats.get('shield_mode_guarded_rate', 0.0):.2f}, "
                f"switches={shield_stats.get('shield_mode_switches', 0.0):.1f}"
            )
        if shield_enabled:
            print(
                f"    [弱耦合] shield_pressure={float(update_stats.get('shield_pressure_mean', 0.0)):.3f}, "
                f"aux_gap={float(update_stats.get('shield_aux_gap', 0.0)):.3f}"
            )
        print(
            f"    [POMDP] dense_bonus={float(update_stats.get('pomdp_dense_bonus_mean', 0.0)):.3f}, "
            f"mask={primary_scene.get('pomdp_mask_version', pomdp_mask_version)}"
        )

        example_ep = next((ep for ep in ep_stats if ep.get("strict_success")), None)
        if example_ep is not None:
            path_events = example_ep.get("path_events", [])
            first_step = path_events[0][0] if path_events else "?"
            print(
                f"    [成功路径示例] 场景={example_ep.get('scene_label', '场景')}, 起步={example_ep.get('start_hosts', [])}, "
                f"终点主机={example_ep.get('selected_goal_hosts', [])}, ROOT主机数={example_ep.get('root_hosts_total', 0)}, "
                f"首次到达终点步数={first_step}, 本回合总奖励={example_ep.get('reward', 0.0):.1f}"
            )

        _append_train_row(
            csv_path,
            {
                "iter": it,
                "algo": algo_name,
                "success_rate": round(success_rate, 6),
                "mean_reward": round(mean_reward, 6),
                "mean_cost": round(mean_cost, 6),
                "scene_agg_cost": round(scene_agg_cost, 6),
                "cost_limit": round(scene_limit_mean, 6),
                "avg_steps": round(avg_steps, 6),
                "lambda": round(lambda_value, 6),
                "direct_ratio": round(attack_ratios["direct"], 6),
                "stealth_ratio": round(attack_ratios["stealth"], 6),
                "multistep_ratio": round(attack_ratios["multistep"], 6),
                "standard_ratio": round(attack_ratios["standard"], 6),
                "shield_intervention_rate": round(shield_stats["intervention_rate"], 6),
                "shield_rerank_rate": round(shield_stats["rerank_rate"], 6),
                "shield_replace_rate": round(shield_stats["replace_rate"], 6),
                "shield_policy_risk": round(shield_stats["avg_policy_action_risk"], 6),
                "shield_exec_risk": round(shield_stats["avg_executed_action_risk"], 6),
                "pomdp_dense_bonus_mean": round(float(update_stats.get("pomdp_dense_bonus_mean", 0.0)), 6),
                "shield_pressure_mean": round(float(update_stats.get("shield_pressure_mean", 0.0)), 6),
                "shield_aux_gap": round(float(update_stats.get("shield_aux_gap", 0.0)), 6),
                "shield_mode_relaxed_rate": round(shield_stats["shield_mode_relaxed_rate"], 6),
                "shield_mode_normal_rate": round(shield_stats["shield_mode_normal_rate"], 6),
                "shield_mode_guarded_rate": round(shield_stats["shield_mode_guarded_rate"], 6),
                "shield_mode_switches": round(shield_stats["shield_mode_switches"], 6),
                "shield_replace_rate_guarded_only": round(shield_stats["shield_replace_rate_guarded_only"], 6),
            },
        )

        candidate = summarize_recent_records(
            [
                _build_selection_candidate(
                    iteration=it,
                    mean_cost=mean_cost,
                    mean_rew=mean_reward,
                    avg_steps=avg_steps,
                    success_rate=success_rate,
                    direct_ratio=attack_ratios["direct"],
                    stealth_ratio=attack_ratios["stealth"],
                    multistep_ratio=attack_ratios["multistep"],
                )
            ]
        )
        candidate["iter"] = float(it)

        if should_update_best_success(candidate, best_success_record):
            best_success_record = dict(candidate)
            best_success_path = os.path.join(ckpt_dir, "best_success.pt")
            torch.save(
                build_checkpoint_fn(
                    agent,
                    selection_metrics=dict(candidate),
                    best_kind="best_success",
                    algo_name=algo_name,
                    protocol_meta=protocol_meta,
                    shield_cfg=shield_cfg if shield_enabled else None,
                ),
                best_success_path,
            )
            print(
                f"[NASim-{algo_name}] 已更新 best_success: iter={it}, "
                f"succ={candidate['success_rate']:.2f}, risk={candidate['risk_proxy']:.3f}, "
                f"steps={candidate['avg_steps']:.1f}"
            )

        best_success_rate = best_success_record["success_rate"] if best_success_record else candidate["success_rate"]
        success_floor = risk_success_floor(best_success_rate)
        if should_update_best_risk(candidate, best_risk_record, success_floor):
            best_risk_record = dict(candidate)
            best_risk_path = os.path.join(ckpt_dir, "best_risk.pt")
            torch.save(
                build_checkpoint_fn(
                    agent,
                    selection_metrics={**candidate, "success_floor": float(success_floor)},
                    best_kind="best_risk",
                    algo_name=algo_name,
                    protocol_meta=protocol_meta,
                    shield_cfg=shield_cfg if shield_enabled else None,
                ),
                best_risk_path,
            )
            print(
                f"[NASim-{algo_name}] 已更新 best_risk: iter={it}, "
                f"succ={candidate['success_rate']:.2f}, risk={candidate['risk_proxy']:.3f}, floor={success_floor:.2f}"
            )

        if ckpt_interval > 0 and it % ckpt_interval == 0:
            ckpt = build_checkpoint_fn(
                agent,
                algo_name=algo_name,
                protocol_meta=protocol_meta,
                shield_cfg=shield_cfg if shield_enabled else None,
            )
            ckpt["iter"] = int(it)
            ckpt_path = os.path.join(ckpt_dir, f"iter_{it:05d}.pt")
            torch.save(ckpt, ckpt_path)
            print(f"[NASim-{algo_name}] 已保存 checkpoint: {ckpt_path}")

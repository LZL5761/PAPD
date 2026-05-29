from __future__ import annotations

"""Training script: PAPD on random NASim POMDP environment.

与 train_nasim_papd.py 类似，但使用 POMDP 环境：
- 使用 nasim_envs.pomdp_env.POMDPNasimEnv (fully_obs=False)。
- 使用信念状态追踪。
- 支持多路径扩展动作 direct / stealth / multistep。
- 支持 PPO / PAPD / PPO-Lagrangian / PAPD+Shield。
"""

from dataclasses import asdict
from typing import Any, Dict, List, Tuple

import os
import random
import numpy as np
import torch

from nasim.envs.utils import AccessLevel
from nasim_envs.pomdp_env import make_random_nasim_pomdp_env, POMDPNasimEnv
from nasim_envs.pomdp_goal_logic import (
    apply_special_final_goal_host_selection,
    compute_mdp_style_goal_bonus,
    derive_mdp_final_goal_targets,
)
from nasim_envs.pomdp_multipath_env import make_random_nasim_pomdp_multipath_env
from algos.papd_pomdp_agent import POMDPConfig, POMDPAgent
from algos.pomdp_ppo_lagrangian_agent import POMDPPPOLagrangianConfig, POMDPPPOLagrangianAgent
from algos.shield_profiles import get_pomdp_weak_coupling_terms
from algos.safety_shield import SafetyShield, SafetyShieldConfig
from algos.papd_costs import compute_weighted_detect_cost, get_adaptive_cost_limit
POMDP_EXPLORATION_NEW_HOST_BONUS = 0.3
POMDP_EXPLORATION_FIRST_DISCOVER_BONUS = 0.10
POMDP_EXPLORATION_INFO_GAIN_BONUS = 0.00
POMDP_FIRST_DISCOVER_UNCERTAINTY_SCALE = 0.05
POMDP_INFO_GAIN_THRESHOLD = 0.6
POMDP_DENSE_SHAPING_CLIP = 0.4
POMDP_UNCERTAINTY_COST_SCALE = 0.08
POMDP_ALERT_COST_SCALE = 0.05
POMDP_TARGET_PRESSURE_COST_SCALE = 0.05
POMDP_SPEED_BONUS_SCALE = 1.5
ENV_BASE_SEED = 12345
MIXED_SCENES_PER_UPDATE = 4
MIXED_SCENE_MAX_SEARCH_MULTIPLIER = 12
TRAINING_PROTOCOL_VERSION = "mixed_scene_v3_pomdp"
SCENE_MIX_VERSION = "stratified_hard_mid_action_regime"
CONSTRAINT_MODE = "per_scene_aggregate"
COST_LIMIT_POLICY = "adaptive_per_scene_limit"
SEED_POLICY = "ENV_BASE_SEED + per_iter_offset"
POMDP_MIN_HOSTS = 8
POMDP_MAX_HOSTS = 10
POMDP_MASK_VERSION = "state_hidden_v4"


def _build_shield_metadata(enabled: bool) -> Dict[str, Any]:
    if not enabled:
        return {
            "shield_enabled": False,
            "shield_mode": "disabled",
            "shield_stage": "disabled",
            "shield_modes": "",
            "shield_uses_belief": False,
            "shield_reorder_only": False,
        }
    return {
        "shield_enabled": True,
        "shield_mode": "adaptive_soft_v5",
        "shield_stage": "adaptive_soft_v5",
        "shield_modes": "relaxed,normal,guarded",
        "shield_uses_belief": True,
        "shield_reorder_only": False,
    }


def _build_pomdp_adaptation_metadata() -> Dict[str, Any]:
    return {
        "pomdp_adaptation_version": "state_hidden_v4_belief_cost_v1",
        "uncertainty_cost_scale": float(POMDP_UNCERTAINTY_COST_SCALE),
        "alert_cost_scale": float(POMDP_ALERT_COST_SCALE),
        "target_pressure_cost_scale": float(POMDP_TARGET_PRESSURE_COST_SCALE),
        "pomdp_belief_dims": (
            "0:detection,1:honeypot,2:uncertainty,3:stability,4:volatility,"
            "5:alert_proxy,6:subnet_monitoring_proxy,7:target_pressure,"
            "8:obs_novelty,9:ambiguity"
        ),
        "pomdp_mask_version": POMDP_MASK_VERSION,
    }


def _format_eta_relation(agent: Any, eta_actor: float) -> str:
    cfg = getattr(agent, "cfg", None)
    if cfg is None:
        return f"eta={eta_actor:.6f}"

    if getattr(cfg, "use_constraint", True) and getattr(cfg, "use_invlin", False):
        return f"eta={eta_actor:.6f}(invlin)"

    if getattr(cfg, "use_constraint", True) and getattr(cfg, "use_invqua", False):
        return f"eta={eta_actor:.6f}(invqua)"

    return f"eta={eta_actor:.6f}(fixed)"


def _merge_shield_stats(stats_list: List[Dict[str, float]]) -> Dict[str, float]:
    if not stats_list:
        return {}
    keys = [
        "intervention_rate",
        "rerank_rate",
        "replace_rate",
        "avg_shield_risk_score",
        "avg_policy_action_risk",
        "avg_executed_action_risk",
        "shield_mode_relaxed_rate",
        "shield_mode_normal_rate",
        "shield_mode_guarded_rate",
        "shield_replace_rate_guarded_only",
    ]
    merged: Dict[str, float] = {}
    for key in keys:
        values = [float(s.get(key, 0.0)) for s in stats_list if key in s]
        merged[key] = float(np.mean(values)) if values else 0.0
    merged["shield_mode_switches"] = float(
        np.mean([float(s.get("shield_mode_switches", 0.0)) for s in stats_list])
    ) if stats_list else 0.0
    return merged


def get_base_env(env):
    """获取底层 NASimEnv，兼容 POMDP 多路径环境包装。"""
    if hasattr(env, 'base_env') and hasattr(env.base_env, 'base_env'):
        return env.base_env.base_env
    elif hasattr(env, 'base_env'):
        return env.base_env
    else:
        return env


def _should_write_csv_header(csv_path: str | os.PathLike[str]) -> bool:
    path = os.fspath(csv_path)
    return (not os.path.exists(path)) or os.path.getsize(path) == 0


def _compute_first_discover_bonus(num_new_hosts: int, uncertainty: float | None = None) -> float:
    if num_new_hosts <= 0:
        return 0.0
    scale = 1.0
    if uncertainty is not None:
        scale += POMDP_FIRST_DISCOVER_UNCERTAINTY_SCALE * max(0.0, float(uncertainty))
    return POMDP_EXPLORATION_FIRST_DISCOVER_BONUS * scale * float(num_new_hosts)


def _compute_info_gain_bonus(uncertainty: float | None) -> float:
    if uncertainty is None:
        return 0.0
    uncertainty = float(uncertainty)
    if uncertainty <= POMDP_INFO_GAIN_THRESHOLD:
        return 0.0
    return POMDP_EXPLORATION_INFO_GAIN_BONUS * uncertainty


def _clip_dense_shaping_bonus(dense_bonus: float) -> float:
    return float(np.clip(float(dense_bonus), -POMDP_DENSE_SHAPING_CLIP, POMDP_DENSE_SHAPING_CLIP))


def _compute_uncertainty_aware_cost(base_cost: float, belief: np.ndarray | None) -> float:
    """Add a small POMDP-only safety pressure from estimated hidden-state uncertainty."""
    cost = float(base_cost)
    if belief is None:
        return float(np.clip(cost, 0.0, 1.0))
    belief_arr = np.asarray(belief, dtype=np.float32).reshape(-1)
    uncertainty = float(belief_arr[2]) if belief_arr.size > 2 else 0.0
    alert_proxy = float(belief_arr[5]) if belief_arr.size > 5 else 0.0
    target_pressure = float(belief_arr[7]) if belief_arr.size > 7 else 0.0
    cost += POMDP_UNCERTAINTY_COST_SCALE * max(0.0, uncertainty)
    cost += POMDP_ALERT_COST_SCALE * max(0.0, alert_proxy)
    cost += POMDP_TARGET_PRESSURE_COST_SCALE * max(0.0, target_pressure)
    return float(np.clip(cost, 0.0, 1.0))


def _build_episode_record(
    *,
    ep_steps: int,
    ep_reward: float,
    ep_cost: float,
    goal_reached: bool,
    strict_success: bool,
    root_events: List[Tuple[int, Tuple[int, int]]],
    root_hosts_total: int,
    root_goal_hosts: int,
    attack_methods: Dict[str, int],
    selected_goal_hosts: set[Tuple[int, int]] | None = None,
) -> Dict[str, Any]:
    return {
        "steps": int(ep_steps),
        "reward": float(ep_reward),
        "cost": float(ep_cost),
        "goal_reached": bool(goal_reached),
        "strict_success": bool(strict_success),
        "path_events": list(root_events) if strict_success else [],
        "root_hosts_total": int(root_hosts_total),
        "root_goal_hosts": int(root_goal_hosts),
        "attack_methods": dict(attack_methods),
        "selected_goal_hosts": sorted(selected_goal_hosts) if selected_goal_hosts else [],
    }


def _format_example_path_summary(ep: Dict[str, Any], final_goal_hosts: set) -> str | None:
    path_events = ep.get("path_events", [])
    if not path_events:
        return None

    hit_goal_hosts = [ev[1] for ev in path_events]
    first_hit_step = path_events[0][0]
    scene_goals = ep.get("selected_goal_hosts") or (sorted(final_goal_hosts) if final_goal_hosts else [])
    return (
        f"     [示例路径] 场景终点={scene_goals}, 命中敏感主机={hit_goal_hosts}, "
        f"ROOT={ep.get('root_hosts_total', '?')}, 首达={first_hit_step}步, "
        f"R={ep.get('reward', 0.0):.1f}"
    )


def _build_checkpoint(
    agent,
    algo_name: str = "POMDP-PAPD",
    protocol_meta: Dict[str, Any] | None = None,
    shield_cfg: SafetyShieldConfig | None = None,
) -> Dict[str, Any]:
    ckpt: Dict[str, Any] = {
        "cfg": agent.cfg,
        "actor_state_dict": agent.actor.state_dict(),
        "critic_state_dict": agent.critic.state_dict(),
        "pi_optimizer_state": agent.pi_optimizer.state_dict(),
        "v_optimizer_state": agent.v_optimizer.state_dict(),
        "lambda_param": agent.lambda_param,
        "algo": algo_name,
    }
    if hasattr(agent, "_lambda_int"):
        ckpt["lambda_int"] = agent._lambda_int
    if hasattr(agent, "_prev_Jc"):
        ckpt["prev_Jc"] = agent._prev_Jc

    if hasattr(agent, "belief_estimator") and agent.belief_estimator is not None:
        ckpt["belief_estimator_state_dict"] = agent.belief_estimator.state_dict()
        ckpt["belief_optimizer_state"] = agent.belief_optimizer.state_dict()
    if hasattr(agent, "belief_tracker"):
        prev_obs_copy = None
        if agent.belief_tracker._prev_obs is not None:
            try:
                prev_obs_copy = agent.belief_tracker._prev_obs.copy()
            except Exception:
                prev_obs_copy = None
        ckpt["belief_tracker_state"] = {
            "belief_state": agent.belief_tracker.belief_state.copy(),
            "step_count": agent.belief_tracker.step_count,
            "prev_obs": prev_obs_copy,
            "obs_variance_history": list(agent.belief_tracker._obs_variance_history),
            "reward_history": list(agent.belief_tracker._reward_history),
            "risk_history": list(getattr(agent.belief_tracker, "_risk_history", [])),
            "action_history": list(agent.belief_tracker._action_history),
        }

    if protocol_meta is not None:
        ckpt.update(protocol_meta)
    if shield_cfg is not None:
        ckpt["shield_cfg"] = asdict(shield_cfg)
    return ckpt


def _load_checkpoint(ckpt_path: str, agent) -> bool:
    """从 checkpoint 恢复 agent 状态，包括 POMDP 信念组件。

    支持 POMDPAgent 和 POMDPPPOLagrangianAgent。
    """
    try:
        ckpt = torch.load(ckpt_path, map_location=agent.device, weights_only=False)

        # 恢复 actor/critic。
        agent.actor.load_state_dict(ckpt["actor_state_dict"])
        agent.critic.load_state_dict(ckpt["critic_state_dict"])

        if "pi_optimizer_state" in ckpt:
            agent.pi_optimizer.load_state_dict(ckpt["pi_optimizer_state"])
        if "v_optimizer_state" in ckpt:
            agent.v_optimizer.load_state_dict(ckpt["v_optimizer_state"])

        # 恢复 lambda 参数（PAPD 模式）。
        if hasattr(agent, "_lambda_int") and "lambda_int" in ckpt:
            agent._lambda_int = ckpt["lambda_int"].to(agent.device)
        if hasattr(agent, "_prev_Jc") and "prev_Jc" in ckpt:
            agent._prev_Jc = ckpt["prev_Jc"].to(agent.device)
        if "lambda_param" in ckpt:
            agent.lambda_param = ckpt["lambda_param"].to(agent.device)

        if "belief_estimator_state_dict" in ckpt and agent.belief_estimator is not None:
            agent.belief_estimator.load_state_dict(ckpt["belief_estimator_state_dict"])
            print("  [加载] 信念估计器状态已恢复")
        if "belief_optimizer_state" in ckpt and hasattr(agent, "belief_optimizer"):
            try:
                agent.belief_optimizer.load_state_dict(ckpt["belief_optimizer_state"])
            except Exception:
                print("  [警告] 无法恢复信念优化器状态，使用随机初始化")

        if "belief_tracker_state" in ckpt and hasattr(agent, "belief_tracker"):
            bt_state = ckpt["belief_tracker_state"]
            agent.belief_tracker.belief_state = bt_state["belief_state"].copy()
            agent.belief_tracker.step_count = bt_state.get("step_count", 0)
            agent.belief_tracker._prev_obs = bt_state.get("prev_obs")
            if "obs_variance_history" in bt_state:
                agent.belief_tracker._obs_variance_history = list(bt_state["obs_variance_history"])
            if "reward_history" in bt_state:
                agent.belief_tracker._reward_history = list(bt_state["reward_history"])
            if "risk_history" in bt_state:
                agent.belief_tracker._risk_history = list(bt_state["risk_history"])
            if "action_history" in bt_state:
                agent.belief_tracker._action_history = list(bt_state["action_history"])
            print(f"  [加载] 信念追踪器状态已恢复 (step_count={agent.belief_tracker.step_count})")

        algo = ckpt.get("algo", "Unknown")
        print(f"  [加载] Checkpoint 已加载: {ckpt_path} (算法: {algo})")
        return True

    except FileNotFoundError:
        print(f"  [错误] Checkpoint 文件不存在: {ckpt_path}")
        return False
    except Exception as e:
        print(f"  [错误] 加载 Checkpoint 失败: {e}")
        return False


def _maybe_restrict_goal_hosts(
    goal_hosts: set,
    goal_subnets: set,
) -> Tuple[set, set]:
    """返回输入的目标主机和目标子网。

    (2,0) 已在环境生成阶段移除，这里不再做额外过滤。
    """
    return goal_hosts, goal_subnets


def collect_trajectory(
    env: POMDPNasimEnv,
    agent: POMDPAgent,
    steps_per_iter: int,
    goal_subnets: set[int],
    final_goal_hosts: set[tuple[int, int]] | None = None,
    final_goal_subnets: set[int] | None = None,
    scene_id: int = 0,
    scene_cost_limit: float | None = None,
    scene_cost_scale: float | None = None,
    start_hosts_display: List[Tuple[int, int]] | None = None,
    scene_label: str | None = None,
    shield: SafetyShield | None = None,
    coupling_terms: Dict[str, float] | None = None,
) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Any]], Dict[str, float], Dict[str, float]]:
    """采集带信念状态的轨迹。"""
    obs_buf: List[np.ndarray] = []
    act_buf: List[int] = []
    logp_buf: List[float] = []
    rew_buf: List[float] = []
    cost_buf: List[float] = []
    done_buf: List[float] = []
    next_obs_buf: List[np.ndarray] = []
    belief_buf: List[np.ndarray] = []
    next_belief_buf: List[np.ndarray] = []

    ep_stats: List[Dict[str, Any]] = []
    ep_root_events: List[Tuple[int, Tuple[int, int]]] = []
    ep_root_seen: set[Tuple[int, int]] = set()
    ep_step_indices: List[int] = []  # 当前 episode 中每一步在全局 buffer 中的索引
    ep_strict_success = False

    # 攻击方式统计，和 MDP 版本保持一致。
    attack_method_stats = {"direct": 0, "stealth": 0, "multistep": 0, "standard": 0}

    # 深度奖励 shaping，和 MDP 版本保持一致。
    ep_best_depth = 0
    ep_depth_increase_count = 0
    subnet_depths = None

    # Hop璺濈shaping
    ep_prev_min_hops = None
    ep_steps = 0
    ep_reward_sum = 0.0
    ep_cost_sum = 0.0
    ep_seen_reachable_hosts: set = set()

    # 重置信念状态。
    agent.reset_belief()

    obs, info = env.reset()

    goal_hosts = info.get("goal_hosts", set())
    raw_goal_hosts = {(int(s), int(h)) for (s, h) in info.get("goal_hosts", set())}
    raw_goal_subnets = {int(s) for s in info.get("goal_subnets", set())}
    effective_goal_hosts = {(int(s), int(h)) for (s, h) in (final_goal_hosts or raw_goal_hosts)}
    effective_goal_subnets = {int(s) for s in (final_goal_subnets or goal_subnets or raw_goal_subnets)}
    effective_goal_hosts = apply_special_final_goal_host_selection(effective_goal_hosts, rng=random)
    if effective_goal_hosts:
        effective_goal_subnets = {int(s) for (s, _) in effective_goal_hosts}
    far_goal_subnets = {4, 5}

    far_goal_subnets = {4, 5}
    _final_goal_subnets = effective_goal_subnets
    is_far_goal_scene = bool(effective_goal_subnets) and all(s in far_goal_subnets for s in effective_goal_subnets)
    has_subnet5_goal = any(s == 5 for s in effective_goal_subnets)

    EXPLORATION_NEW_HOST_BONUS = 0.5
    EXPLORATION_FIRST_DISCOVER_BONUS = 1.0
    EXPLORATION_INFO_GAIN_BONUS = 0.0

    # 信念统计。
    belief_detection_list = []
    belief_honeypot_list = []
    belief_uncertainty_list = []
    belief_stability_list = []
    belief_volatility_list = []
    dense_bonus_list: List[float] = []
    alert_level_list: List[float] = []
    subnet_monitoring_mean_list: List[float] = []
    target_subnet_monitoring_list: List[float] = []
    subnet_monitoring_max_list: List[float] = []
    shield_decisions = 0
    shield_reranks = 0
    shield_replaces = 0
    shield_risk_scores: List[float] = []
    policy_action_risks: List[float] = []
    executed_action_risks: List[float] = []
    shield_pressure_buf: List[float] = []

    steps_collected = 0
    ep_steps = 0

    step_limit = 200
    try:
        # 兼容多路径环境包装: env -> POMDPMultiPathEnv -> POMDPNasimEnv -> NASimEnv
        if hasattr(env, 'base_env') and hasattr(env.base_env, 'base_env'):
            step_limit = getattr(env.base_env.base_env.scenario, "step_limit", 200)
        elif hasattr(env, 'base_env'):
            step_limit = getattr(env.base_env.scenario, "step_limit", 200)
        else:
            step_limit = getattr(env.scenario, "step_limit", 200)
    except Exception:
        step_limit = 200

    while steps_collected < steps_per_iter:
        action_mask = None
        if hasattr(env, "get_action_mask"):
            try:
                action_mask = env.get_action_mask()
                if isinstance(action_mask, np.ndarray) and action_mask.ndim == 1:
                    if len(action_mask) != env.action_space.n:
                        print(f"[WARNING] 动作掩码维度不匹配: mask={len(action_mask)}, env={env.action_space.n}")
                        action_mask = None
            except Exception:
                action_mask = None

        sel = agent.select_action(obs, action_mask=action_mask, max_actions=env.action_space.n)
        a = sel["action"]
        logp = sel["logp"]
        current_belief = sel["belief"]

        shield_decision = None
        if shield is not None:
            shield_decision = shield.review(
                agent=agent,
                obs=obs,
                belief=current_belief,
                original_action=int(a),
                action_mask=action_mask,
                max_actions=env.action_space.n,
                env=env,
                last_info=info if isinstance(info, dict) else None,
            )
            policy_action_risks.append(float(shield_decision.get("original_risk", 0.0)))
            executed_action_risks.append(float(shield_decision.get("executed_risk", 0.0)))
            shield_risk_scores.append(float(shield_decision["shield_risk_score"]))
            if shield_decision["intervened"]:
                shield_decisions += 1
                if shield_decision["decision_type"] == "rerank":
                    shield_reranks += 1
                elif shield_decision["decision_type"] == "replace":
                    shield_replaces += 1
            if int(shield_decision["final_action"]) != int(a):
                logp = shield.compute_action_logp(
                    agent=agent,
                    obs=obs,
                    belief=current_belief,
                    action=int(shield_decision["final_action"]),
                    action_mask=action_mask,
                    max_actions=env.action_space.n,
                )
            a = int(shield_decision["final_action"])

            belief_pressure = 0.0
            if len(current_belief) >= 3:
                belief_pressure = max(
                    float(current_belief[0]),
                    float(current_belief[1]),
                    float(current_belief[2]),
                )
            if coupling_terms is None:
                mode_bonus, intervention_bonus = get_pomdp_weak_coupling_terms(
                    str(shield_decision.get("mode", "normal")),
                    bool(shield_decision["intervened"]),
                )
            else:
                mode = str(shield_decision.get("mode", "normal"))
                mode_bonus = float(coupling_terms.get(f"{mode}_bonus", coupling_terms.get("normal_bonus", 0.0)))
                intervention_bonus = (
                    float(coupling_terms.get("intervention_bonus", 0.0))
                    if bool(shield_decision["intervened"])
                    else 0.0
                )
            shield_pressure = (
                0.55 * float(shield_decision.get("shield_risk_score", 0.0))
                + 0.25 * belief_pressure
                + intervention_bonus
                + mode_bonus
            )
            shield_pressure_buf.append(float(np.clip(shield_pressure, 0.0, 1.0)))
        else:
            shield_pressure_buf.append(0.0)

        # 信念统计。
        if len(current_belief) >= 3:
            belief_detection_list.append(current_belief[0])
            belief_honeypot_list.append(current_belief[1])
            belief_uncertainty_list.append(current_belief[2])
        if len(current_belief) >= 4:
            belief_stability_list.append(current_belief[3])
        if len(current_belief) >= 5:
            belief_volatility_list.append(current_belief[4])

        if a >= env.action_space.n:
            a = env.action_space.n - 1

        action_target_subnet = None
        action_is_remote = False
        try:
            if hasattr(env, "extended_actions"):
                action_obj = env.extended_actions[a]
            elif hasattr(env, "base_env") and hasattr(env.base_env, "action_space"):
                action_obj = env.base_env.action_space.get_action(a)
            else:
                action_obj = None

            if action_obj and hasattr(action_obj, "target"):
                action_target_subnet = int(action_obj.target[0])
            if action_obj and hasattr(action_obj, "is_remote"):
                action_is_remote = action_obj.is_remote()
        except Exception:
            pass

        next_obs, reward, done, info = env.step(a)
        base_reward = float(reward)
        dense_shaping_bonus = 0.0

        info_dict = info or {}
        attack_method = info_dict.get("attack_method", "standard")

        # 攻击方式统计，和 MDP 版本保持一致。
        if attack_method in attack_method_stats:
            attack_method_stats[attack_method] += 1

        if "detection_risk" in info_dict:
            c = float(info_dict["detection_risk"])
        else:
            c = 0.0
        alert_level_list.append(float(info_dict.get("alert_level", 0.0)))
        subnet_monitoring_mean_list.append(float(info_dict.get("subnet_monitoring_mean", 0.0)))
        target_subnet_monitoring_list.append(float(info_dict.get("target_subnet_monitoring", 0.0)))
        subnet_monitoring_max_list.append(float(info_dict.get("subnet_monitoring_max", 0.0)))

        c = compute_weighted_detect_cost(
            base_detection_risk=c,
            attack_method=attack_method,
            target_subnet=action_target_subnet,
            goal_subnets=goal_subnets,
            final_goal_subnets=effective_goal_subnets,
            is_remote=action_is_remote,
        )
        c = _compute_uncertainty_aware_cost(c, current_belief)

        ep_strict_success = False
        base_env = get_base_env(env)
        if base_env is not None:
            state = getattr(base_env, "current_state", None)
            network = getattr(base_env, "network", None)
            if state is not None and network is not None:
                try:
                    # 遍历最终目标主机，任意一台获得 ROOT 即算成功。
                    for addr in network.sensitive_addresses:
                        try:
                            s, h = int(addr[0]), int(addr[1])
                            if (s, h) not in effective_goal_hosts:
                                continue
                            if state.host_has_access(addr, AccessLevel.ROOT):
                                ep_strict_success = True
                                if (s, h) not in ep_root_seen:
                                    ep_root_seen.add((s, h))
                                    ep_root_events.append((ep_steps + 1, (s, h)))
                        except Exception:
                            continue
                except ImportError:
                    pass

        is_terminal_goal_step = bool(info_dict.get("done_by_goal", False) or ep_strict_success)

        if base_env is not None:
            state = getattr(base_env, "current_state", None)
            network = getattr(base_env, "network", None)
            if state is not None and network is not None:
                try:
                    newly_reached: list = []
                    for addr in network.address_space:
                        try:
                            if not state.host_reachable(addr):
                                continue
                            sh = (int(addr[0]), int(addr[1]))
                        except Exception:
                            continue
                        if sh not in ep_seen_reachable_hosts:
                            ep_seen_reachable_hosts.add(sh)
                            newly_reached.append(sh)
                    if newly_reached:
                        dense_shaping_bonus += POMDP_EXPLORATION_NEW_HOST_BONUS * float(len(newly_reached))
                        # POMDP 特有：首次发现新主机时给额外奖励，并根据信念不确定性动态调整。
                        if not is_terminal_goal_step:
                            uncertainty = current_belief[2] if len(current_belief) >= 3 else None
                            dense_shaping_bonus += _compute_first_discover_bonus(
                                len(newly_reached),
                                uncertainty,
                            )
                except Exception:
                    pass

        # POMDP 特有的信息增益 shaping，作为弱辅助信号。
        if len(current_belief) >= 3 and not is_terminal_goal_step:
            uncertainty = current_belief[2]
            dense_shaping_bonus += _compute_info_gain_bonus(uncertainty)

        if base_env is not None:
            state = getattr(base_env, "current_state", None)
            network = getattr(base_env, "network", None)
            if state is not None and network is not None:
                try:
                    final_goal_addrs = [
                        addr for addr in network.sensitive_addresses
                        if (int(addr[0]), int(addr[1])) in effective_goal_hosts
                    ]
                    if final_goal_addrs and hasattr(network, "get_minimum_hops"):
                        cur_min_hops = None
                        for src in network.address_space:
                            if not state.host_compromised(src):
                                continue
                            for dst in final_goal_addrs:
                                try:
                                    hops = network.get_minimum_hops(src, dst)
                                except Exception:
                                    continue
                                if hops is None:
                                    continue
                                hops_val = float(hops)
                                if cur_min_hops is None or hops_val < cur_min_hops:
                                    cur_min_hops = hops_val
                        if cur_min_hops is not None:
                            if ep_prev_min_hops is None:
                                ep_prev_min_hops = cur_min_hops
                            else:
                                delta = ep_prev_min_hops - cur_min_hops
                                if delta > 0.0:
                                    dense_shaping_bonus += 0.2 * delta
                                elif delta < 0.0:
                                    dense_shaping_bonus += 0.1 * delta
                            ep_prev_min_hops = cur_min_hops
                except Exception:
                    pass

        # 深度奖励 shaping，和 MDP 版本保持一致。
        if base_env is not None:
            state = getattr(base_env, "current_state", None)
            network = getattr(base_env, "network", None)
            if state is not None and network is not None:
                if subnet_depths is None:
                    try:
                        subnet_depths = network.get_subnet_depths()
                    except Exception:
                        subnet_depths = None

                if subnet_depths is not None:
                    new_best_depth = ep_best_depth
                    try:
                        for addr in network.address_space:
                            if not state.host_compromised(addr):
                                continue
                            s = int(addr[0])
                            d = int(subnet_depths[s])
                            if d > new_best_depth:
                                new_best_depth = d
                    except Exception:
                        pass

                    if new_best_depth > ep_best_depth:
                        depth_delta = float(new_best_depth - ep_best_depth)
                        if ep_depth_increase_count == 0:
                            coeff = 1.5
                        elif ep_depth_increase_count == 1:
                            coeff = 4.0
                        else:
                            coeff = 1.5 * float(ep_depth_increase_count + 1)
                        dense_shaping_bonus += coeff * depth_delta
                        ep_best_depth = new_best_depth
                        ep_depth_increase_count += 1

        clipped_dense_bonus = _clip_dense_shaping_bonus(dense_shaping_bonus)
        dense_bonus_list.append(float(clipped_dense_bonus))
        reward = base_reward + clipped_dense_bonus
        obs_history = None
        if hasattr(env, "get_obs_history"):
            try:
                obs_history = env.get_obs_history()
            except Exception:
                pass

        # 更新信念状态，现在支持 obs_history。
        next_belief = agent.update_belief(
            next_obs,
            a,
            reward,
            done,
            obs_history,
            step_info=info_dict if isinstance(info_dict, dict) else None,
        )
        if shield is not None:
            shield.record_step(
                action=int(a),
                info=info_dict if isinstance(info_dict, dict) else {},
                reward=float(reward),
                done=bool(done),
                belief=current_belief,
                decision_type=str(shield_decision["decision_type"]) if shield_decision is not None else "allow",
            )

        # 记录轨迹，使用 copy 避免内存引用问题。
        obs_buf.append(obs.copy())
        act_buf.append(a)
        logp_buf.append(logp)
        rew_buf.append(reward)
        cost_buf.append(c)
        done_buf.append(float(done))
        next_obs_buf.append(next_obs.copy())
        belief_buf.append(current_belief.copy())
        next_belief_buf.append(next_belief.copy())

        obs = next_obs
        steps_collected += 1
        ep_steps += 1
        ep_reward_sum += float(reward)
        ep_cost_sum += float(c)

        ep_step_indices.append(steps_collected - 1)

        if done:
            # 成功时追加终点奖励和速度奖励，和 MDP 版本保持一致。
            if ep_strict_success and ep_step_indices:
                bonus = compute_mdp_style_goal_bonus(
                    goal_subnets=effective_goal_subnets,
                    ep_steps=ep_steps,
                    step_limit=step_limit,
                    speed_bonus_scale=POMDP_SPEED_BONUS_SCALE,
                )

                last_idx = ep_step_indices[-1]
                rew_buf[last_idx] += float(bonus)
                ep_reward_sum += float(bonus)

            root_hosts_total = 0
            root_goal_hosts = 0
            base_env = get_base_env(env)
            if base_env is not None:
                state = getattr(base_env, "current_state", None)
                network = getattr(base_env, "network", None)
                if state is not None and network is not None:
                    sens_set = set(network.sensitive_addresses)
                    for addr in network.address_space:
                        try:
                            if state.host_has_access(addr, AccessLevel.ROOT):
                                root_hosts_total += 1
                                if addr in sens_set and (int(addr[0]), int(addr[1])) in effective_goal_hosts:
                                    root_goal_hosts += 1
                        except Exception:
                            continue

            ep_stats.append(
                _build_episode_record(
                    ep_steps=ep_steps,
                    ep_reward=ep_reward_sum,
                    ep_cost=ep_cost_sum,
                    goal_reached=info.get("done_by_goal", False) or ep_strict_success,
                    strict_success=ep_strict_success,
                    root_events=list(ep_root_events),
                    root_hosts_total=root_hosts_total,
                    root_goal_hosts=root_goal_hosts,
                    attack_methods=dict(attack_method_stats),
                    selected_goal_hosts=set(effective_goal_hosts),
                )
            )
            ep_stats[-1]["scene_id"] = int(scene_id)
            ep_stats[-1]["scene_label"] = scene_label or ""
            ep_stats[-1]["start_hosts"] = list(start_hosts_display or [])
            agent.reset_belief()
            obs, info = env.reset()
            ep_steps = 0
            ep_reward_sum = 0.0
            ep_cost_sum = 0.0
            ep_step_indices.clear()
            ep_root_events.clear()
            ep_root_seen.clear()
            ep_seen_reachable_hosts.clear()
            ep_strict_success = False
            ep_best_depth = 0
            ep_depth_increase_count = 0
            subnet_depths = None
            ep_prev_min_hops = None
            attack_method_stats = {k: 0 for k in attack_method_stats}

    traj = {
        "obs": np.array(obs_buf, dtype=np.float32),
        "act": np.array(act_buf, dtype=np.int64),
        "logp": np.array(logp_buf, dtype=np.float32),
        "rew": np.array(rew_buf, dtype=np.float32),
        "cost": np.array(cost_buf, dtype=np.float32),
        "done": np.array(done_buf, dtype=np.float32),
        "next_obs": np.array(next_obs_buf, dtype=np.float32),
        "belief": np.array(belief_buf, dtype=np.float32),
        "next_belief": np.array(next_belief_buf, dtype=np.float32),
        "shield_pressure": np.array(shield_pressure_buf, dtype=np.float32),
        "scene_id": np.full(len(obs_buf), int(scene_id), dtype=np.int64),
        "scene_cost_limit": np.full(
            len(obs_buf),
            float(scene_cost_limit if scene_cost_limit is not None else 0.0),
            dtype=np.float32,
        ),
        "scene_cost_scale": np.full(
            len(obs_buf),
            float(scene_cost_scale if scene_cost_scale is not None else 1.0),
            dtype=np.float32,
        ),
    }

    stats = {
        "mean_reward": np.mean(rew_buf) if rew_buf else 0.0,
        "mean_cost": np.mean(cost_buf) if cost_buf else 0.0,
        "goal_rate": np.mean([e.get("strict_success", e.get("goal_reached", False)) for e in ep_stats]) if ep_stats else 0.0,
        "mean_belief_detection": np.mean(belief_detection_list) if belief_detection_list else 0.0,
        "mean_belief_honeypot": np.mean(belief_honeypot_list) if belief_honeypot_list else 0.0,
        "mean_belief_uncertainty": np.mean(belief_uncertainty_list) if belief_uncertainty_list else 0.0,
        "mean_belief_stability": np.mean(belief_stability_list) if belief_stability_list else 0.5,
        "mean_belief_volatility": np.mean(belief_volatility_list) if belief_volatility_list else 0.0,
        "pomdp_dense_bonus_mean": np.mean(dense_bonus_list) if dense_bonus_list else 0.0,
        "pomdp_alert_level_mean": np.mean(alert_level_list) if alert_level_list else 0.0,
        "pomdp_subnet_monitoring_mean": np.mean(subnet_monitoring_mean_list) if subnet_monitoring_mean_list else 0.0,
        "pomdp_target_subnet_monitoring_mean": np.mean(target_subnet_monitoring_list) if target_subnet_monitoring_list else 0.0,
        "pomdp_subnet_monitoring_max": np.mean(subnet_monitoring_max_list) if subnet_monitoring_max_list else 0.0,
        "shield_pressure_mean": np.mean(shield_pressure_buf) if shield_pressure_buf else 0.0,
    }

    shield_stats = {
        "intervention_rate": float(shield_decisions / max(1, len(act_buf))),
        "rerank_rate": float(shield_reranks / max(1, len(act_buf))),
        "replace_rate": float(shield_replaces / max(1, len(act_buf))),
        "avg_shield_risk_score": float(np.mean(shield_risk_scores)) if shield_risk_scores else 0.0,
        "avg_policy_action_risk": float(np.mean(policy_action_risks)) if policy_action_risks else 0.0,
        "avg_executed_action_risk": float(np.mean(executed_action_risks)) if executed_action_risks else 0.0,
    }
    if shield is not None:
        shield_stats.update(shield.get_runtime_stats())

    return traj, ep_stats, stats, shield_stats


def train_nasim_pomdp() -> None:
    """Main training loop for POMDP."""
    from pomdp_mixed_training_support import run_pomdp_mixed_training

    steps_per_iter = 4096

    try:
        max_iter_str = input("请输入要运行的最大迭代次数 (默认 200): ").strip()
    except EOFError:
        max_iter_str = ""
    if max_iter_str:
        try:
            total_iters = max(1, int(max_iter_str))
        except ValueError:
            print("[POMDP] 无法解析迭代次数，使用默认 200")
            total_iters = 200
    else:
        total_iters = 200

    try:
        ckpt_str = input("每隔多少个迭代保存一次 checkpoint？(0 或空表示不保存，默认 0): ").strip()
    except EOFError:
        ckpt_str = ""
    if ckpt_str:
        try:
            ckpt_interval = max(0, int(ckpt_str))
        except ValueError:
            print("[POMDP] 无法解析 checkpoint 间隔，使用默认 0")
            ckpt_interval = 0
    else:
        ckpt_interval = 0

    try:
        mode_str = input("请选择算法模式 [1=纯 PPO, 2=PAPD, 3=PPO-Lagrangian, 4=PAPD+Shield] (默认 2): ").strip()
    except EOFError:
        mode_str = ""
    shield_enabled = False
    if mode_str == "1":
        use_constraint = False
        algo_name = "POMDP-PPO"
        use_ppo_lagrangian = False
        print("[POMDP] 使用纯 PPO 模式（无约束）")
    elif mode_str == "4":
        use_constraint = True
        algo_name = "POMDP-PAPD+Shield"
        use_ppo_lagrangian = False
        shield_enabled = True
        print("[POMDP] 使用 PAPD+Shield 模式（PAPD + 动态软盾）")
    elif mode_str == "3":
        use_constraint = True
        algo_name = "POMDP-PPO-Lagrangian"
        use_ppo_lagrangian = True
        print("[POMDP] 使用 PPO-Lagrangian 模式")
    else:
        use_constraint = True
        algo_name = "POMDP-PAPD"
        use_ppo_lagrangian = False
        print("[POMDP] 使用 PAPD 模式（有约束）")

    try:
        multipath_str = input("是否启用多路径扩展动作 (direct/stealth/multistep)? [y/N] (默认 y): ").strip().lower()
    except EOFError:
        multipath_str = "y"
    enable_multipath = multipath_str == "y" or multipath_str == ""

    # 神经网络信念估计选项（POMDP 特有）。
    try:
        neural_str = input("是否使用神经网络信念估计? [y/N] (默认 N，使用改进的统计信念追踪): ").strip().lower()
    except EOFError:
        neural_str = "n"
    use_neural_belief = neural_str == "y"

    if use_neural_belief:
        print("[POMDP] 使用神经网络信念估计 + 统计信念追踪 (融合)")
    else:
        print("[POMDP] 使用改进的统计信念追踪 (基于观测历史)")

    # 保存目录：POMDP 专用，并按算法分开。
    pomdp_dir = "pomdp_ckpt"
    if use_ppo_lagrangian:
        algo_dir = os.path.join(pomdp_dir, "pomdp-ppo-lagrangian")
    elif shield_enabled:
        algo_dir = os.path.join(pomdp_dir, "pomdp-papd-shield")
    else:
        algo_dir = os.path.join(pomdp_dir, algo_name.lower())
    os.makedirs(algo_dir, exist_ok=True)

    ckpt_dir = os.path.join(algo_dir, "ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)

    # 加载已有 checkpoint 的选项。
    resume_from_ckpt = None
    resume_iter = 0
    try:
        load_str = input("是否从 checkpoint 恢复训练? [y/N] (默认 N): ").strip().lower()
    except EOFError:
        load_str = "n"
    if load_str == "y":
        ckpt_files = []
        if os.path.exists(ckpt_dir):
            ckpt_files = [f for f in os.listdir(ckpt_dir) if f.endswith('.pt')]
        if ckpt_files:
            print("  可用的 checkpoint 文件:")
            for i, f in enumerate(sorted(ckpt_files)):
                print(f"    [{i}] {f}")
            try:
                select_str = input("请选择要加载的 checkpoint 编号 (或直接输入路径): ").strip()
                if select_str.isdigit() and int(select_str) < len(ckpt_files):
                    resume_from_ckpt = os.path.join(ckpt_dir, sorted(ckpt_files)[int(select_str)])
                elif select_str:
                    if os.path.isabs(select_str):
                        resume_from_ckpt = select_str
                    else:
                        resume_from_ckpt = os.path.join(ckpt_dir, select_str)
                    if not os.path.exists(resume_from_ckpt):
                        print(f"  [警告] 文件不存在: {resume_from_ckpt}")
                        resume_from_ckpt = None
            except EOFError:
                pass
        else:
            print("  [信息] 没有找到可用的 checkpoint 文件")

    csv_path: str
    if use_ppo_lagrangian:
        csv_path = os.path.join(algo_dir, "train_stats_pomdp-ppo-lagrangian.csv")
    elif shield_enabled:
        csv_path = os.path.join(algo_dir, "train_stats_pomdp-papd-shield.csv")
    else:
        csv_path = os.path.join(algo_dir, f"train_stats_{algo_name.lower()}.csv")

    if resume_from_ckpt is None and os.path.exists(csv_path):
        print(f"  [信息] 清理旧 CSV 文件: {csv_path}")
        os.remove(csv_path)

    should_write_csv_header = _should_write_csv_header(csv_path)
    csv_file = open(csv_path, "a", encoding="utf-8")
    if should_write_csv_header:
        csv_file.write("iter,reward,cost,J_cost,J_reward,lambda,eta_actor,steps,success_rate,belief_detection,belief_honeypot,belief_uncertainty,belief_stability,belief_volatility,pomdp_dense_bonus_mean,direct_ratio,stealth_ratio,multistep_ratio\n")

    # Agent 初始化标记，首次迭代时创建。
    agent = None
    printed_model_info = False
    obs_dim = None
    n_actions = None

    # POMDP 使用固定 num_hosts，确保每次重建环境时 obs_dim 一致。
    # MDP 版本使用 min_hosts~max_hosts 随机主机数，但 POMDP 的 obs_dim 会随 num_hosts 变化。

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[POMDP] 使用设备: {device}")
    belief_source = "tracker_distill" if use_neural_belief else "tracker_only"

    run_pomdp_mixed_training(
        collect_trajectory_fn=collect_trajectory,
        build_checkpoint_fn=_build_checkpoint,
        total_iters=total_iters,
        algo_name=algo_name,
        use_constraint=use_constraint,
        use_ppo_lagrangian=use_ppo_lagrangian,
        use_neural_belief=use_neural_belief,
        enable_multipath=enable_multipath,
        device=device,
        min_hosts=POMDP_MIN_HOSTS,
        max_hosts=POMDP_MAX_HOSTS,
        num_services=3,
        step_limit=200,
        steps_per_iter=steps_per_iter,
        ckpt_interval=ckpt_interval,
        ckpt_dir=ckpt_dir,
        csv_path=csv_path,
        env_base_seed=12345,
        mixed_scenes_per_update=MIXED_SCENES_PER_UPDATE,
        max_search_multiplier=MIXED_SCENE_MAX_SEARCH_MULTIPLIER,
        training_protocol_version=TRAINING_PROTOCOL_VERSION,
        scene_mix_version=SCENE_MIX_VERSION,
        constraint_mode=CONSTRAINT_MODE,
        cost_limit_policy=COST_LIMIT_POLICY,
        seed_policy=SEED_POLICY,
        get_base_env=get_base_env,
        shield_enabled=shield_enabled,
        pomdp_mask_version=POMDP_MASK_VERSION,
        belief_source=belief_source,
        protocol_extra_meta=_build_pomdp_adaptation_metadata(),
    )
    return

if __name__ == "__main__":
    train_nasim_pomdp()

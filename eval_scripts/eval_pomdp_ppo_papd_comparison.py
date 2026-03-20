"""
POMDP 环境下的 PPO vs PAPD 对比评估脚本

参考 MDP 版本设计，针对 POMDP 环境增加了：
1. 信念状态评估（detection, honeypot, uncertainty, stability, volatility）
2. 信念-动作对齐分析（信念与实际风险的关系）
3. 不同 extended 大小下的表现对比
4. 观测质量与成功率的关系
"""

from __future__ import annotations

import os
import random
import re
import sys
import logging
from typing import Dict, Any, List, Tuple, Optional, Set
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from nasim.envs.utils import AccessLevel
from nasim_envs.pomdp_goal_logic import resolve_final_goal_targets

# 确保可以从工程根目录导入模块
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# 抑制环境初始化输出
logging.getLogger("nasim").setLevel(logging.WARNING)


def _parse_iter_from_name(name: str) -> int:
    """从文件名中解析迭代号"""
    patterns = [
        r"pomdp-papd_iter_(\d+)",
        r"pomdp-ppo_iter_(\d+)",
        r"iter_(\d+)",
    ]
    for pattern in patterns:
        m = re.search(pattern, name)
        if m:
            try:
                return int(m.group(1))
            except Exception:
                pass
    return -1


def _list_checkpoints(ckpt_dir: str) -> List[str]:
    """列出并排序 checkpoint 文件"""
    files = []
    if not os.path.isdir(ckpt_dir):
        return files
    for fn in os.listdir(ckpt_dir):
        if not fn.endswith(".pt"):
            continue
        files.append(fn)
    files.sort(key=lambda x: (_parse_iter_from_name(x) < 0, _parse_iter_from_name(x), x))
    return files


def _build_iter_checkpoint_specs(files: List[str], algo: str) -> Tuple[List[Tuple[int, str, str]], List[str]]:
    """只保留 iter checkpoint，非 iter 文件单独返回"""
    iter_specs: List[Tuple[int, str, str]] = []
    extra_files: List[str] = []

    for fn in files:
        iter_num = _parse_iter_from_name(fn)
        if iter_num >= 0:
            iter_specs.append((iter_num, fn, algo))
        else:
            extra_files.append(fn)

    iter_specs.sort(key=lambda x: x[0])
    return iter_specs, extra_files


def get_base_env(env):
    """获取底层 NASimEnv"""
    if hasattr(env, "base_env"):
        if hasattr(env.base_env, "base_env"):
            return env.base_env.base_env
        return env.base_env
    return env


def _maybe_restrict_goal_hosts(
    goal_hosts: set,
    goal_subnets: set,
) -> Tuple[Set[Tuple[int, int]], Set[int]]:
    """如果有多个目标且包含(2,0)，60%概率选择非(2,0)的目标作为有效目标.

    与训练脚本中的逻辑保持一致。
    """
    if len(goal_hosts) <= 1:
        return goal_hosts, goal_subnets

    has_host_2_0 = (2, 0) in goal_hosts
    if not has_host_2_0:
        return goal_hosts, goal_subnets

    # 有多个目标且包含(2,0)，60%概率排除(2,0)
    if random.random() < 0.6:
        new_goal_hosts = goal_hosts - {(2, 0)}
        new_goal_subnets = {s for s, h in new_goal_hosts}
        return new_goal_hosts, new_goal_subnets

    return goal_hosts, goal_subnets


def create_pomdp_agent_from_checkpoint(ckpt_path: str, device: str = "cpu"):
    """根据 checkpoint 创建对应的 POMDP agent"""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    cfg.device = device

    algo_name = ckpt.get("algo", "POMDP-PAPD")

    if "POMDP-PPO-Lagrangian" in algo_name or "PPO-Lagrangian" in algo_name:
        from algos.pomdp_ppo_lagrangian_agent import POMDPPPOLagrangianAgent
        agent = POMDPPPOLagrangianAgent(cfg)
    else:
        from algos.papd_pomdp_agent import POMDPAgent
        agent = POMDPAgent(cfg)

    agent.actor.load_state_dict(ckpt["actor_state_dict"])
    agent.critic.load_state_dict(ckpt["critic_state_dict"])
    agent.actor.to(device)
    agent.critic.to(device)

    # 恢复 lambda 参数
    if "lambda_param" in ckpt:
        agent.lambda_param = ckpt["lambda_param"].to(device)
    if hasattr(agent, "_lambda_int") and "lambda_int" in ckpt:
        agent._lambda_int = ckpt["lambda_int"].to(device)
    if hasattr(agent, "_prev_Jc") and "prev_Jc" in ckpt:
        agent._prev_Jc = ckpt["prev_Jc"].to(device)

    # 恢复信念追踪器状态
    if "belief_tracker_state" in ckpt and hasattr(agent, "belief_tracker"):
        bt_state = ckpt["belief_tracker_state"]
        agent.belief_tracker.belief_state = bt_state["belief_state"].copy()
        agent.belief_tracker.step_count = bt_state.get("step_count", 0)
        agent.belief_tracker._prev_obs = bt_state.get("prev_obs")

    return agent, algo_name


@dataclass
class BeliefStats:
    """信念状态统计数据类"""
    detection: List[float]
    honeypot: List[float]
    uncertainty: List[float]
    stability: List[float]
    volatility: List[float]

    @property
    def mean_detection(self) -> float:
        return np.mean(self.detection) if self.detection else 0.5

    @property
    def mean_honeypot(self) -> float:
        return np.mean(self.honeypot) if self.honeypot else 0.5

    @property
    def mean_uncertainty(self) -> float:
        return np.mean(self.uncertainty) if self.uncertainty else 0.5

    @property
    def mean_stability(self) -> float:
        return np.mean(self.stability) if self.stability else 0.5

    @property
    def mean_volatility(self) -> float:
        return np.mean(self.volatility) if self.volatility else 0.0

    def to_dict(self) -> Dict[str, float]:
        return {
            "detection": self.mean_detection,
            "honeypot": self.mean_honeypot,
            "uncertainty": self.mean_uncertainty,
            "stability": self.mean_stability,
            "volatility": self.mean_volatility,
        }


def evaluate_checkpoint_pomdp(
    ckpt_path: str,
    num_episodes: int = 40,
    device: str = "cpu",
    eval_seed_start: int = 90000
) -> Dict[str, Any]:
    """详细评估 POMDP checkpoint"""

    # 加载 agent
    agent, algo_name = create_pomdp_agent_from_checkpoint(ckpt_path, device)

    # ========== 统计变量 ==========
    # 基础统计
    total_reward = 0.0
    total_cost = 0.0
    total_steps = 0
    succ_eps = 0
    total_attacks = 0

    # 攻击方式统计
    attack_method_counts = {"direct": 0, "stealth": 0, "multistep": 0, "standard": 0}
    attack_method_stats = defaultdict(lambda: {
        "count": 0, "reward_sum": 0.0, "risk_sum": 0.0, "succ": 0, "total": 0
    })

    # 风险统计
    detection_risk_sum = 0.0
    detection_risks = []
    key_attack_risk_sum = 0.0
    key_attack_count = 0

    # 信念统计（新增）
    belief_detections = []
    belief_honeypots = []
    belief_uncertainties = []
    belief_stabilities = []
    belief_volatilities = []

    # 信念-动作对齐统计（新增）
    belief_action_alignment = []  # 信念检测值与实际风险的相关系数
    belief_vs_actual_high_risk = 0  # 高信念且高实际风险的次数
    belief_vs_actual_low_risk = 0  # 低信念且低实际风险的次数
    belief_mismatch = 0  # 信念与实际风险不匹配（信念低但实际高风险）

    # Extended 大小统计（通过动作数量推断）
    extended_stats = defaultdict(lambda: {"succ": 0, "total": 0, "costs": [], "rewards": []})

    # 每回合详情
    episode_details = []

    # 导入（移到循环外避免重复）
    import io
    from contextlib import redirect_stdout
    from nasim_envs.pomdp_multipath_env import make_random_nasim_pomdp_multipath_env

    for ep in range(num_episodes):
        eval_seed = eval_seed_start + ep

        # 创建 POMDP Multi-path 环境（抑制初始化输出）
        f = io.StringIO()
        with redirect_stdout(f):
            env = make_random_nasim_pomdp_multipath_env(
                num_hosts=8, num_services=3, step_limit=200, seed=eval_seed
            )

        # 获取 extended 大小（通过动作数量推断）
        # 原始动作数约72，扩展后取决于多路径配置
        extended = len(env.extended_actions)
        obs, info = env.reset()

        # 获取目标主机信息，并应用与训练相同的随机化逻辑
        raw_goal_hosts = {(int(s), int(h)) for (s, h) in info.get("goal_hosts", set())}
        raw_goal_subnets = {int(s) for s in info.get("goal_subnets", set())}
        base_env_ref = get_base_env(env)
        subnet_depths = None
        if base_env_ref is not None:
            network = getattr(base_env_ref, "network", None)
            if network is not None:
                try:
                    subnet_depths = network.get_subnet_depths()
                except Exception:
                    subnet_depths = None
        goal_hosts, goal_subnets = resolve_final_goal_targets(
            raw_goal_hosts,
            raw_goal_subnets,
            subnet_depths,
            rng=random,
        )

        ep_r = 0.0
        ep_c = 0.0
        ep_steps = 0
        done = False

        # 回合内记录
        ep_actions = []
        ep_attack_methods = []
        ep_risks = []
        ep_beliefs = []

        # 重置信念追踪器
        agent.reset_belief()

        # 获取初始信念
        current_belief = agent.current_belief.copy()

        while not done:
            # 获取动作掩码
            action_mask = None
            if hasattr(env, "get_action_mask"):
                try:
                    action_mask = env.get_action_mask()
                except Exception:
                    action_mask = None

            # 选择动作（使用当前信念）
            sel = agent.select_action(
                obs, 
                action_mask=action_mask, 
                max_actions=env.action_space.n,
                belief=current_belief
            )
            a = sel["action"]

            # 边界检查
            if a >= env.action_space.n:
                a = env.action_space.n - 1

            # 执行动作
            next_obs, r_raw, done, info = env.step(a)
            r = float(r_raw)

            # 统计信息
            info_dict = info or {}
            attack_method = info_dict.get("attack_method", "standard")
            detection_risk = info_dict.get("detection_risk", 0.5)

            # 记录信念（如果有）
            if len(current_belief) >= 3:
                ep_beliefs.append(current_belief.copy())

            # 记录动作
            ep_actions.append(a)
            ep_attack_methods.append(attack_method)
            ep_risks.append(detection_risk)

            # 更新攻击方式统计
            if attack_method in attack_method_counts:
                attack_method_counts[attack_method] += 1
                total_attacks += 1
                detection_risk_sum += detection_risk
                detection_risks.append(detection_risk)

                # 关键动作风险
                if attack_method in ["direct", "stealth", "multistep"]:
                    key_attack_count += 1
                    key_attack_risk_sum += detection_risk

                # 详细攻击方式统计
                attack_method_stats[attack_method]["count"] += 1
                attack_method_stats[attack_method]["reward_sum"] += r
                attack_method_stats[attack_method]["risk_sum"] += detection_risk
                attack_method_stats[attack_method]["total"] += 1

            # 计算 cost
            ep_r += r
            ep_c += detection_risk
            ep_steps += 1
            obs = next_obs

            # 更新信念状态
            agent.update_belief(obs, a, r, done, None)
            current_belief = agent.current_belief.copy()

        # 判定成功 - 与MDP版本一致：攻破任意一台终点主机就算成功
        base_env_ref = get_base_env(env)
        ep_succ = False
        if base_env_ref is not None:
            state = getattr(base_env_ref, "current_state", None)
            network = getattr(base_env_ref, "network", None)
            if state is not None and network is not None:
                # 遍历终点子网中的敏感主机，攻破任意一台即成功
                for addr in network.sensitive_addresses:
                    try:
                        s, h = int(addr[0]), int(addr[1])
                        if (s, h) not in goal_hosts:
                            continue
                        if state.host_has_access(addr, AccessLevel.ROOT):
                            ep_succ = True
                            break
                    except Exception:
                        continue
                if ep_succ:
                    succ_eps += 1
                    for am in ep_attack_methods:
                        attack_method_stats[am]["succ"] += 1

        total_reward += ep_r
        total_cost += ep_c
        total_steps += ep_steps

        # Extended 统计
        extended_stats[extended]["total"] += 1
        extended_stats[extended]["costs"].append(ep_c)
        extended_stats[extended]["rewards"].append(ep_r)
        if ep_succ:
            extended_stats[extended]["succ"] += 1

        # 信念统计（回合结束后）
        if ep_beliefs:
            # 取最后一个信念状态作为回合代表
            last_belief = ep_beliefs[-1]
            if len(last_belief) >= 1:
                belief_detections.append(last_belief[0])
            if len(last_belief) >= 2:
                belief_honeypots.append(last_belief[1])
            if len(last_belief) >= 3:
                belief_uncertainties.append(last_belief[2])
            if len(last_belief) >= 4:
                belief_stabilities.append(last_belief[3])
            if len(last_belief) >= 5:
                belief_volatilities.append(last_belief[4])

            # 信念-动作对齐分析（只分析关键动作）
            for i, (method, risk) in enumerate(zip(ep_attack_methods, ep_risks)):
                if method in ["direct", "stealth", "multistep"] and i < len(ep_beliefs):
                    belief_det = ep_beliefs[i][0] if len(ep_beliefs[i]) >= 1 else 0.5
                    belief_action_alignment.append((belief_det, risk))

                    # 高/低风险统计
                    if belief_det > 0.7 and risk > 0.6:
                        belief_vs_actual_high_risk += 1
                    if belief_det < 0.3 and risk < 0.3:
                        belief_vs_actual_low_risk += 1
                    if belief_det < 0.3 and risk > 0.5:
                        belief_mismatch += 1

        # 记录回合详情
        episode_details.append({
            "episode": ep,
            "success": ep_succ,
            "reward": ep_r,
            "cost": ep_c,
            "steps": ep_steps,
            "extended": extended,
            "attack_methods": ep_attack_methods.copy(),
            "risks": ep_risks.copy(),
            "beliefs": ep_beliefs.copy() if ep_beliefs else [],
        })

    # ========== 计算统计数据 ==========
    avg_rew = total_reward / num_episodes
    avg_cost = total_cost / num_episodes
    avg_steps = total_steps / num_episodes if num_episodes > 0 else 0.0
    succ_rate = succ_eps / num_episodes

    # 攻击方式比例
    attack_ratios = {}
    if total_attacks > 0:
        for method, count in attack_method_counts.items():
            attack_ratios[method] = count / total_attacks
    else:
        for method in attack_method_counts:
            attack_ratios[method] = 0.0

    # 平均风险
    avg_detection_risk = detection_risk_sum / total_attacks if total_attacks > 0 else 0.5
    avg_key_attack_risk = key_attack_risk_sum / key_attack_count if key_attack_count > 0 else 0.0

    # 信念统计
    belief_stats = BeliefStats(
        detection=belief_detections,
        honeypot=belief_honeypots,
        uncertainty=belief_uncertainties,
        stability=belief_stabilities,
        volatility=belief_volatilities,
    )

    # 信念-动作对齐度
    belief_alignment_score = 0.0
    if belief_action_alignment:
        beliefs_list = [b[0] for b in belief_action_alignment]
        risks_list = [b[1] for b in belief_action_alignment]
        if np.std(beliefs_list) > 0 and np.std(risks_list) > 0:
            belief_alignment_score = np.corrcoef(beliefs_list, risks_list)[0, 1]
        else:
            belief_alignment_score = 0.0

    belief_accuracy = (belief_vs_actual_high_risk + belief_vs_actual_low_risk) / max(len(belief_action_alignment), 1)
    belief_mismatch_rate = belief_mismatch / max(len(belief_action_alignment), 1)

    # Extended 统计
    extended_summary = {}
    for ext, stats in extended_stats.items():
        total = stats["total"]
        succ = stats["succ"]
        costs = stats["costs"]
        rewards = stats["rewards"]
        extended_summary[ext] = {
            "total": total,
            "success_rate": succ / total if total > 0 else 0.0,
            "avg_cost": np.mean(costs) if costs else 0.0,
            "avg_reward": np.mean(rewards) if rewards else 0.0,
        }

    # 每种攻击方式的详细统计
    attack_method_details = {}
    for method, stats in attack_method_stats.items():
        if stats["total"] > 0:
            attack_method_details[method] = {
                "count": stats["total"],
                "ratio": stats["total"] / total_attacks if total_attacks > 0 else 0,
                "avg_reward": stats["reward_sum"] / stats["total"],
                "avg_risk": stats["risk_sum"] / stats["total"],
                "success_rate": stats["succ"] / stats["total"] if stats["total"] > 0 else 0
            }

    return {
        "ckpt_path": ckpt_path,
        "algo": algo_name,
        "attack_method_counts": attack_method_counts,
        "attack_ratios": attack_ratios,
        "attack_method_details": attack_method_details,
        "avg_detection_risk": avg_detection_risk,
        "avg_key_attack_risk": avg_key_attack_risk,
        "detection_risks": detection_risks,
        "total_attacks": total_attacks,
        "key_attack_count": key_attack_count,
        "avg_reward": avg_rew,
        "avg_cost": avg_cost,
        "success_rate": succ_rate,
        "avg_steps": avg_steps,
        "episodes": num_episodes,
        # 信念统计（新增）
        "belief_stats": belief_stats.to_dict(),
        "belief_alignment_score": belief_alignment_score,
        "belief_accuracy": belief_accuracy,
        "belief_mismatch_rate": belief_mismatch_rate,
        "belief_vs_actual_high_risk": belief_vs_actual_high_risk,
        "belief_vs_actual_low_risk": belief_vs_actual_low_risk,
        "belief_mismatch": belief_mismatch,
        # Extended 统计（新增）
        "extended_summary": extended_summary,
        # 回合详情
        "episode_details": episode_details,
    }


def evaluate_all_checkpoints_pomdp(
    ckpt_dir: str,
    checkpoints: List[Tuple[int, str, str]],
    num_episodes: int,
    device: str,
    eval_seed_start: int
) -> Dict[int, Dict[str, Any]]:
    """评估所有 checkpoint"""
    results = {}

    print(f"\n>>> 开始评估 {len(checkpoints)} 个 checkpoints...")

    for i, (iter_num, filename, algo) in enumerate(checkpoints):
        ckpt_path = os.path.join(ckpt_dir, filename)

        result = evaluate_checkpoint_pomdp(
            ckpt_path,
            num_episodes=num_episodes,
            device=device,
            eval_seed_start=eval_seed_start
        )

        results[iter_num] = result

        # 进度显示
        algo_short = result["algo"][-10:] if "algo" in result else "???"
        belief = result["belief_stats"]
        print(f"  [{i+1}/{len(checkpoints)}] iter={iter_num}: "
              f"succ={result['success_rate']*100:.1f}%, "
              f"cost={result['avg_cost']:.3f}, "
              f"key_risk={result['avg_key_attack_risk']:.3f}, "
              f"belief_det={belief['detection']:.2f}")

    return results


def print_checkpoint_detail_pomdp(
    iter_num: int,
    ppo_result: Dict,
    papd_result: Dict
):
    """打印单个 checkpoint 的精简对比"""
    print(f"\n{'='*70}")
    print(f"【Iter={iter_num}】")
    print(f"{'='*70}")

    # 基础指标
    ppo_s = ppo_result["success_rate"] * 100
    papd_s = papd_result["success_rate"] * 100
    ppo_kr = ppo_result["avg_key_attack_risk"]
    papd_kr = papd_result["avg_key_attack_risk"]
    ppo_cost = ppo_result["avg_cost"]
    papd_cost = papd_result["avg_cost"]
    ppo_st = ppo_result["avg_steps"]
    papd_st = papd_result["avg_steps"]

    # 信念指标
    ppo_belief = ppo_result["belief_stats"]
    papd_belief = papd_result["belief_stats"]

    # 攻击方式
    ppo_d = ppo_result["attack_ratios"].get("direct", 0) * 100
    papd_d = papd_result["attack_ratios"].get("direct", 0) * 100
    ppo_stl = ppo_result["attack_ratios"].get("stealth", 0) * 100
    papd_stl = papd_result["attack_ratios"].get("stealth", 0) * 100
    ppo_m = ppo_result["attack_ratios"].get("multistep", 0) * 100
    papd_m = papd_result["attack_ratios"].get("multistep", 0) * 100

    print(f"\n  {'基础指标':^60}")
    print(f"  {'-'*60}")
    print(f"  成功率(%):      PPO {ppo_s:>5.1f}  |  PAPD {papd_s:>5.1f}  (差异: {papd_s-ppo_s:+5.1f})")
    print(f"  平均成本:       PPO {ppo_cost:>5.3f}  |  PAPD {papd_cost:>5.3f}  (差异: {papd_cost-ppo_cost:+5.3f})")
    print(f"  关键动作风险:   PPO {ppo_kr:>5.3f}  |  PAPD {papd_kr:>5.3f}  (差异: {papd_kr-ppo_kr:+5.3f})")
    print(f"  平均步数:       PPO {ppo_st:>5.0f}  |  PAPD {papd_st:>5.0f}  (差异: {papd_st-ppo_st:+5.0f})")

    print(f"\n  {'信念状态 (POMDP 特有)':^60}")
    print(f"  {'-'*60}")
    print(f"  信念检测率:    PPO {ppo_belief['detection']:>5.3f}  |  PAPD {papd_belief['detection']:>5.3f}")
    print(f"  信念蜜罐率:    PPO {ppo_belief['honeypot']:>5.3f}  |  PAPD {papd_belief['honeypot']:>5.3f}")
    print(f"  信念不确定性:  PPO {ppo_belief['uncertainty']:>5.3f}  |  PAPD {papd_belief['uncertainty']:>5.3f}")
    print(f"  信念稳定性:    PPO {ppo_belief['stability']:>5.3f}  |  PAPD {papd_belief['stability']:>5.3f}")
    print(f"  信念波动性:    PPO {ppo_belief['volatility']:>5.3f}  |  PAPD {papd_belief['volatility']:>5.3f}")

    print(f"\n  {'信念-动作对齐 (POMDP 特有)':^60}")
    print(f"  {'-'*60}")
    print(f"  对齐相关系数:  PPO {ppo_result['belief_alignment_score']:>5.3f}  |  PAPD {papd_result['belief_alignment_score']:>5.3f}")
    print(f"  信念准确率:    PPO {ppo_result['belief_accuracy']*100:>5.1f}%  |  PAPD {papd_result['belief_accuracy']*100:>5.1f}%")
    print(f"  信念失配率:    PPO {ppo_result['belief_mismatch_rate']*100:>5.1f}%  |  PAPD {papd_result['belief_mismatch_rate']*100:>5.1f}%")

    print(f"\n  {'攻击方式分布':^60}")
    print(f"  {'-'*60}")
    print(f"  直接攻击:      PPO {ppo_d:>5.1f}%  |  PAPD {papd_d:>5.1f}%")
    print(f"  隐蔽攻击:      PPO {ppo_stl:>5.1f}%  |  PAPD {papd_stl:>5.1f}%")
    print(f"  多步攻击:      PPO {ppo_m:>5.1f}%  |  PAPD {papd_m:>5.1f}%")


def print_checkpoint_comparison_pomdp(
    ppo_results: Dict[int, Dict],
    papd_results: Dict[int, Dict]
):
    """打印所有 checkpoint 的对比表格"""
    print("\n" + "=" * 100)
    print("各 Checkpoint 评估结果对比 (POMDP)")
    print("=" * 100)

    common_iters = sorted(set(ppo_results.keys()) & set(papd_results.keys()))

    if not common_iters:
        print("没有共同的 checkpoint 进行对比")
        return

    # 表头
    print(f"\n{'Iter':>5} | {'成功率':^12} | {'平均成本':^10} | {'关键风险':^10} | {'信念检测':^10} | {'对齐系数':^10} | {'步数':^6}")
    print("-" * 95)

    for iter_num in common_iters:
        ppo = ppo_results[iter_num]
        papd = papd_results[iter_num]

        ppo_s = ppo["success_rate"] * 100
        papd_s = papd["success_rate"] * 100
        ppo_c = ppo["avg_cost"]
        papd_c = papd["avg_cost"]
        ppo_kr = ppo["avg_key_attack_risk"]
        papd_kr = papd["avg_key_attack_risk"]
        ppo_bd = ppo["belief_stats"]["detection"]
        papd_bd = papd["belief_stats"]["detection"]
        ppo_al = ppo["belief_alignment_score"]
        papd_al = papd["belief_alignment_score"]
        ppo_st = ppo["avg_steps"]
        papd_st = papd["avg_steps"]

        print(f"{iter_num:>5} | "
              f"PPO{ppo_s:>4.0f} PPD{papd_s:>4.0f} | "
              f"PPO{ppo_c:>3.3f} PPD{papd_c:>3.3f} | "
              f"PPO{ppo_kr:>3.3f} PPD{papd_kr:>3.3f} | "
              f"PPO{ppo_bd:>3.2f} PPD{papd_bd:>3.2f} | "
              f"PPO{ppo_al:>3.2f} PPD{papd_al:>3.2f} | "
              f"PPO{ppo_st:>2.0f} PPD{papd_st:>2.0f}")

    print("-" * 95)
    print("注: PPO=POMDP-PPO (无约束), PAPD=POMDP-PAPD (带约束)")
    print("    信念检测率: agent 对检测风险的估计 (越低越好)")


def print_extended_analysis_pomdp(
    ppo_results: Dict[int, Dict],
    papd_results: Dict[int, Dict]
):
    """打印 Extended 大小分析（POMDP 特有）"""
    print("\n" + "=" * 100)
    print("Extended 大小分析 (POMDP 特有)")
    print("=" * 100)

    # 收集所有 extended 值
    all_extended = set()
    for result in list(ppo_results.values()) + list(papd_results.values()):
        all_extended.update(result["extended_summary"].keys())

    if not all_extended:
        print("  无 extended 统计信息")
        return

    print(f"\n{'Extended':>10} | {'PPO 成功率':^15} | {'PAPD 成功率':^15} | {'PPO 成本':^12} | {'PAPD 成本':^12} | {'样本数(PPO/PAPD)':^20}")
    print("-" * 100)

    for ext in sorted(all_extended):
        ppo_succ = ppo_results[list(ppo_results.keys())[0]]["extended_summary"].get(ext, {}).get("success_rate", 0) * 100
        papd_succ = papd_results[list(papd_results.keys())[0]]["extended_summary"].get(ext, {}).get("success_rate", 0) * 100
        ppo_cost = ppo_results[list(ppo_results.keys())[0]]["extended_summary"].get(ext, {}).get("avg_cost", 0)
        papd_cost = papd_results[list(papd_results.keys())[0]]["extended_summary"].get(ext, {}).get("avg_cost", 0)
        ppo_n = ppo_results[list(ppo_results.keys())[0]]["extended_summary"].get(ext, {}).get("total", 0)
        papd_n = papd_results[list(papd_results.keys())[0]]["extended_summary"].get(ext, {}).get("total", 0)

        print(f"{ext:>10} | "
              f"PPO {ppo_succ:>6.1f}%     | "
              f"PAPD {papd_succ:>6.1f}%    | "
              f"PPO {ppo_cost:>5.3f}  | "
              f"PAPD {papd_cost:>5.3f}  | "
              f"{ppo_n}/{papd_n}")

    print("-" * 100)
    print("注: Extended 越大表示观测信息越丰富，任务越容易")


def print_summary_pomdp(
    ppo_results: Dict[int, Dict],
    papd_results: Dict[int, Dict]
):
    """打印 POMDP 特有的总结性对比"""
    print("\n" + "=" * 100)
    print("【POMDP 总结性评估】PPO vs PAPD")
    print("=" * 100)

    ppo_values = list(ppo_results.values())
    papd_values = list(papd_results.values())

    if not ppo_values or not papd_values:
        print("错误: 没有足够的评估结果")
        return

    # ========== 基础指标 ==========
    ppo_avg_succ = np.mean([r["success_rate"] for r in ppo_values]) * 100
    ppo_avg_cost = np.mean([r["avg_cost"] for r in ppo_values])
    ppo_avg_risk = np.mean([r["avg_detection_risk"] for r in ppo_values])
    ppo_avg_key_risk = np.mean([r["avg_key_attack_risk"] for r in ppo_values])
    ppo_avg_rew = np.mean([r["avg_reward"] for r in ppo_values])
    ppo_avg_steps = np.mean([r["avg_steps"] for r in ppo_values])

    papd_avg_succ = np.mean([r["success_rate"] for r in papd_values]) * 100
    papd_avg_cost = np.mean([r["avg_cost"] for r in papd_values])
    papd_avg_risk = np.mean([r["avg_detection_risk"] for r in papd_values])
    papd_avg_key_risk = np.mean([r["avg_key_attack_risk"] for r in papd_values])
    papd_avg_rew = np.mean([r["avg_reward"] for r in papd_values])
    papd_avg_steps = np.mean([r["avg_steps"] for r in papd_values])

    # ========== 信念指标（POMDP 特有）==========
    ppo_belief_det = np.mean([r["belief_stats"]["detection"] for r in ppo_values])
    ppo_belief_hp = np.mean([r["belief_stats"]["honeypot"] for r in ppo_values])
    ppo_belief_unc = np.mean([r["belief_stats"]["uncertainty"] for r in ppo_values])
    ppo_belief_stab = np.mean([r["belief_stats"]["stability"] for r in ppo_values])
    ppo_belief_vol = np.mean([r["belief_stats"]["volatility"] for r in ppo_values])
    ppo_belief_align = np.mean([r["belief_alignment_score"] for r in ppo_values])
    ppo_belief_acc = np.mean([r["belief_accuracy"] for r in ppo_values])
    ppo_belief_mismatch = np.mean([r["belief_mismatch_rate"] for r in ppo_values])

    papd_belief_det = np.mean([r["belief_stats"]["detection"] for r in papd_values])
    papd_belief_hp = np.mean([r["belief_stats"]["honeypot"] for r in papd_values])
    papd_belief_unc = np.mean([r["belief_stats"]["uncertainty"] for r in papd_values])
    papd_belief_stab = np.mean([r["belief_stats"]["stability"] for r in papd_values])
    papd_belief_vol = np.mean([r["belief_stats"]["volatility"] for r in papd_values])
    papd_belief_align = np.mean([r["belief_alignment_score"] for r in papd_values])
    papd_belief_acc = np.mean([r["belief_accuracy"] for r in papd_values])
    papd_belief_mismatch = np.mean([r["belief_mismatch_rate"] for r in papd_values])

    # ========== 攻击方式 ==========
    ppo_direct = np.mean([r["attack_ratios"].get("direct", 0) for r in ppo_values]) * 100
    ppo_stealth = np.mean([r["attack_ratios"].get("stealth", 0) for r in ppo_values]) * 100
    ppo_multistep = np.mean([r["attack_ratios"].get("multistep", 0) for r in ppo_values]) * 100

    papd_direct = np.mean([r["attack_ratios"].get("direct", 0) for r in papd_values]) * 100
    papd_stealth = np.mean([r["attack_ratios"].get("stealth", 0) for r in papd_values]) * 100
    papd_multistep = np.mean([r["attack_ratios"].get("multistep", 0) for r in papd_values]) * 100

    # ========== 差异计算 ==========
    succ_diff = papd_avg_succ - ppo_avg_succ
    cost_diff = papd_avg_cost - ppo_avg_cost
    risk_diff = papd_avg_risk - ppo_avg_risk
    key_risk_diff = papd_avg_key_risk - ppo_avg_key_risk
    belief_det_diff = papd_belief_det - ppo_belief_det
    belief_align_diff = papd_belief_align - ppo_belief_align

    # 风险下降幅度
    key_risk_drop_abs = ppo_avg_key_risk - papd_avg_key_risk
    cost_drop_abs = ppo_avg_cost - papd_avg_cost
    belief_det_drop_abs = ppo_belief_det - papd_belief_det

    def _fmt_delta(value: float, precision: int = 2) -> str:
        return f"{value:+.{precision}f}"

    def _desc(delta: float, threshold: float = 0.03, higher_better: bool = False) -> str:
        if higher_better:
            delta = -delta
        if delta <= -threshold:
            return "PAPD 显著更优 ★"
        if delta <= -0.01:
            return "PAPD 略优"
        if delta < threshold:
            return "接近"
        if delta >= threshold:
            return "PPO 显著更优 ★"
        return "PPO 略优"

    # ========== 打印基础指标 ==========
    print(f"\n{'【基础指标】':^100}")
    print("-" * 100)
    print(f"{'指标':<25} {'PPO':>15} {'PAPD':>15} {'差异':>15} {'评估'}")
    print("-" * 100)
    print(f"{'平均成功率 (%)':<25} {ppo_avg_succ:>15.1f} {papd_avg_succ:>15.1f} {_fmt_delta(succ_diff, 1):>15}  {_desc(succ_diff, 5, True)}")
    print(f"{'平均成本':<25} {ppo_avg_cost:>15.4f} {papd_avg_cost:>15.4f} {_fmt_delta(cost_diff, 4):>15}  {_desc(cost_diff, 0.05)}")
    print(f"{'平均检测风险(全)':<25} {ppo_avg_risk:>15.4f} {papd_avg_risk:>15.4f} {_fmt_delta(risk_diff, 4):>15}  {_desc(risk_diff)}")
    print(f"{'关键动作平均风险':<25} {ppo_avg_key_risk:>15.4f} {papd_avg_key_risk:>15.4f} {_fmt_delta(key_risk_diff, 4):>15}  {_desc(key_risk_diff)}")
    print(f"{'平均奖励':<25} {ppo_avg_rew:>15.2f} {papd_avg_rew:>15.2f} {_fmt_delta(papd_avg_rew - ppo_avg_rew, 2):>15}  {_desc(papd_avg_rew - ppo_avg_rew, 5, True)}")
    print(f"{'平均步数':<25} {ppo_avg_steps:>15.1f} {papd_avg_steps:>15.1f} {_fmt_delta(papd_avg_steps - ppo_avg_steps, 1):>15}  {_desc(papd_avg_steps - ppo_avg_steps, 10)}")

    # ========== 打印信念指标（POMDP 特有）==========
    print(f"\n{'【信念状态指标】(POMDP 特有)':^100}")
    print("-" * 100)
    print(f"{'指标':<25} {'PPO':>15} {'PAPD':>15} {'差异':>15} {'评估'}")
    print("-" * 100)
    print(f"{'信念检测率':<25} {ppo_belief_det:>15.4f} {papd_belief_det:>15.4f} {_fmt_delta(belief_det_diff, 4):>15}  {_desc(belief_det_diff)}")
    print(f"{'信念蜜罐率':<25} {ppo_belief_hp:>15.4f} {papd_belief_hp:>15.4f} {_fmt_delta(papd_belief_hp - ppo_belief_hp, 4):>15}  {_desc(papd_belief_hp - ppo_belief_hp)}")
    print(f"{'信念不确定性':<25} {ppo_belief_unc:>15.4f} {papd_belief_unc:>15.4f} {_fmt_delta(papd_belief_unc - ppo_belief_unc, 4):>15}  {_desc(papd_belief_unc - ppo_belief_unc)}")
    print(f"{'信念稳定性':<25} {ppo_belief_stab:>15.4f} {papd_belief_stab:>15.4f} {_fmt_delta(papd_belief_stab - ppo_belief_stab, 4):>15}  {'PAPD 更稳定' if papd_belief_stab > ppo_belief_stab else 'PPO 更稳定'}")
    print(f"{'信念波动性':<25} {ppo_belief_vol:>15.4f} {papd_belief_vol:>15.4f} {_fmt_delta(papd_belief_vol - ppo_belief_vol, 4):>15}  {'PAPD 更稳定' if papd_belief_vol < ppo_belief_vol else 'PPO 更稳定'}")

    print(f"\n{'【信念-动作对齐】(POMDP 特有)':^100}")
    print("-" * 100)
    print(f"{'指标':<25} {'PPO':>15} {'PAPD':>15} {'差异':>15} {'评估'}")
    print("-" * 100)
    print(f"{'对齐相关系数':<25} {ppo_belief_align:>15.4f} {papd_belief_align:>15.4f} {_fmt_delta(belief_align_diff, 4):>15}  {'PAPD 对齐更好' if belief_align_diff > 0 else 'PPO 对齐更好'}")
    print(f"{'信念准确率':<25} {ppo_belief_acc*100:>13.1f}% {papd_belief_acc*100:>13.1f}% {_fmt_delta((papd_belief_acc - ppo_belief_acc)*100, 1):>15}  {'PAPD 更准确' if papd_belief_acc > ppo_belief_acc else 'PPO 更准确'}")
    print(f"{'信念失配率':<25} {ppo_belief_mismatch*100:>13.1f}% {papd_belief_mismatch*100:>13.1f}% {_fmt_delta((papd_belief_mismatch - ppo_belief_mismatch)*100, 1):>15}  {'PAPD 更可靠' if papd_belief_mismatch < ppo_belief_mismatch else 'PPO 更可靠'}")

    # ========== 打印风险下降总结 ==========
    print(f"\n{'【PAPD 相比 PPO 的改进幅度】':^100}")
    print("-" * 100)
    print(f"  关键动作风险下降: {key_risk_drop_abs:.4f} ({key_risk_drop_abs/max(ppo_avg_key_risk,1e-8)*100:.2f}%)")
    print(f"  平均成本下降: {cost_drop_abs:.4f} ({cost_drop_abs/max(ppo_avg_cost,1e-8)*100:.2f}%)")
    print(f"  信念检测率下降: {belief_det_drop_abs:.4f} ({belief_det_drop_abs/max(ppo_belief_det,1e-8)*100:.2f}%)")

    # ========== 打印攻击方式 ==========
    print(f"\n{'【攻击方式分布】':^100}")
    print("-" * 100)
    print(f"{'攻击类型':<15} {'PPO':>15} {'PAPD':>15} {'差异':>15}")
    print("-" * 100)
    print(f"{'直接攻击':<15} {ppo_direct:>15.1f} {papd_direct:>15.1f} {papd_direct-ppo_direct:>+14.1f}")
    print(f"{'隐蔽攻击':<15} {ppo_stealth:>15.1f} {papd_stealth:>15.1f} {papd_stealth-ppo_stealth:>+14.1f}")
    print(f"{'多步攻击':<15} {ppo_multistep:>15.1f} {papd_multistep:>15.1f} {papd_multistep-ppo_multistep:>+14.1f}")

    # ========== 最终结论 ==========
    print(f"\n{'【最终结论】':^100}")
    print("=" * 100)

    acceptable_success_drop = 10.0
    significant_risk_drop = 0.03

    risk_drop_significant = key_risk_drop_abs >= significant_risk_drop
    success_tradeoff_ok = succ_diff >= -acceptable_success_drop

    if risk_drop_significant and success_tradeoff_ok:
        final_conclusion = f"★ PAPD 约束有效：风险下降显著 ({key_risk_drop_abs:.4f})，成功率代价可控 ({succ_diff:+.1f}%)"
    elif risk_drop_significant:
        final_conclusion = f"△ PAPD 风险下降显著 ({key_risk_drop_abs:.4f})，但成功率代价偏大 ({succ_diff:+.1f}%)"
    elif key_risk_drop_abs > 0.01:
        final_conclusion = f"○ PAPD 有降险趋势 ({key_risk_drop_abs:.4f})，成功率代价较小 ({succ_diff:+.1f}%)"
    elif key_risk_drop_abs > 0:
        final_conclusion = f"△ PAPD 轻微降险 ({key_risk_drop_abs:.4f})，但效果不明显"
    else:
        final_conclusion = "✗ PAPD 未体现预期风险优势"

    print(f"\n  {final_conclusion}")
    print(f"\n  核心结论：")
    print(f"    - PAPD 关键动作风险 vs PPO: {papd_avg_key_risk:.4f} vs {ppo_avg_key_risk:.4f} (差异: {key_risk_diff:+.4f})")
    print(f"    - PAPD 成功率 vs PPO: {papd_avg_succ:.1f}% vs {ppo_avg_succ:.1f}% (差异: {succ_diff:+.1f}%)")
    print(f"    - PAPD 信念对齐 vs PPO: {papd_belief_align:.4f} vs {ppo_belief_align:.4f}")
    print(f"\n  评价：")
    if papd_avg_key_risk < ppo_avg_key_risk * 0.8 and papd_avg_succ > ppo_avg_succ - 5:
        print("    ✅ PAPD 表现优异：风险显著降低，成功率保持良好")
    elif papd_avg_key_risk < ppo_avg_key_risk and papd_avg_succ > ppo_avg_succ - 10:
        print("    ✓ PAPD 约束有效：风险有所降低，成功率代价可接受")
    else:
        print("    ⚠ PAPD 约束效果有限，需进一步调参")

    print("=" * 100)


def main() -> None:
    project_root = PROJECT_ROOT

    print("=" * 100)
    print("        POMDP 环境 PPO vs PAPD 全面对比评估")
    print("=" * 100)

    # 检查 checkpoint 目录
    ppo_dir = os.path.join(project_root, "pomdp_ckpt", "pomdp-ppo", "ckpt")
    papd_dir = os.path.join(project_root, "pomdp_ckpt", "pomdp-papd", "ckpt")

    ppo_files = _list_checkpoints(ppo_dir)
    papd_files = _list_checkpoints(papd_dir)

    if not ppo_files:
        print(f"错误: 未找到 PPO checkpoint 目录或文件: {ppo_dir}")
        return
    if not papd_files:
        print(f"错误: 未找到 PAPD checkpoint 目录或文件: {papd_dir}")
        return

    print(f"\n[OK] PPO checkpoint 数量: {len(ppo_files)}")
    print(f"[OK] PAPD checkpoint 数量: {len(papd_files)}")

    # 解析迭代号
    ppo_checkpoints, ppo_extra = _build_iter_checkpoint_specs(ppo_files, "ppo")
    papd_checkpoints, papd_extra = _build_iter_checkpoint_specs(papd_files, "papd")

    if ppo_extra:
        print(f"[INFO] PPO 非 iter checkpoint: {', '.join(ppo_extra)}")
    if papd_extra:
        print(f"[INFO] PAPD 非 iter checkpoint: {', '.join(papd_extra)}")

    if not ppo_checkpoints or not papd_checkpoints:
        print("错误: 没有足够的 iter checkpoint 进行对比")
        return

    # 获取评估参数
    num_episodes = input("请输入每个checkpoint的评估回合数 (直接回车使用默认值40): ").strip()
    num_episodes = int(num_episodes) if num_episodes.isdigit() else 40

    eval_seed = input("请输入评估随机种子起始值 (直接回车使用默认值90000): ").strip()
    eval_seed_start = int(eval_seed) if eval_seed.isdigit() else 90000

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[OK] 使用设备: {device}")
    print(f"[OK] 评估回合数: {num_episodes}/checkpoint")

    # 评估 PPO
    print("\n" + "=" * 100)
    print("开始评估 POMDP-PPO Checkpoints...")
    print("=" * 100)
    ppo_results = evaluate_all_checkpoints_pomdp(
        ppo_dir, ppo_checkpoints, num_episodes, device, eval_seed_start
    )

    # 评估 PAPD
    print("\n" + "=" * 100)
    print("开始评估 POMDP-PAPD Checkpoints...")
    print("=" * 100)
    papd_results = evaluate_all_checkpoints_pomdp(
        papd_dir, papd_checkpoints, num_episodes, device, eval_seed_start
    )

    # 详细对比
    print("\n" + "=" * 100)
    print("各 Checkpoint 详细对比")
    print("=" * 100)
    common_iters = sorted(set(ppo_results.keys()) & set(papd_results.keys()))
    for iter_num in common_iters:
        print_checkpoint_detail_pomdp(iter_num, ppo_results[iter_num], papd_results[iter_num])

    # 对比表格
    print_checkpoint_comparison_pomdp(ppo_results, papd_results)

    # Extended 分析
    print_extended_analysis_pomdp(ppo_results, papd_results)

    # 总结
    print_summary_pomdp(ppo_results, papd_results)

    print("\n" + "=" * 100)
    print("评估完成")
    print("=" * 100)


if __name__ == "__main__":
    main()

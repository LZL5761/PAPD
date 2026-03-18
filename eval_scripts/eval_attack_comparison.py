from __future__ import annotations

import os
import re
import sys
import logging
from typing import Dict, Any, List, Tuple
from collections import defaultdict

import numpy as np
import torch

# 确保可以从工程根目录导入模块
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from nasim_envs.mdp_env import make_random_nasim_env
from algos.papd_agent import PAPDAgent

# 抑制 MultiPath 环境初始化输出
logging.getLogger("nasim").setLevel(logging.WARNING)


def _parse_iter_from_name(name: str) -> int:
    """从文件名中解析迭代号"""
    m = re.search(r"iter_(\d+)", name)
    if not m:
        return -1
    try:
        return int(m.group(1))
    except Exception:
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


def evaluate_checkpoint_detailed(
    ckpt_path: str,
    num_episodes: int = 20,
    device: str = "cpu",
    enable_multipath: bool = True,
    verbose: bool = False,
    eval_seed_start: int = 90000
) -> Dict[str, Any]:
    """详细评估 checkpoint，统计攻击方式选择、动作分布等"""

    # 加载 checkpoint
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    cfg.device = device

    agent = PAPDAgent(cfg)
    agent.actor.load_state_dict(ckpt["actor_state_dict"])
    agent.critic.load_state_dict(ckpt["critic_state_dict"])
    agent.actor.to(device)
    agent.critic.to(device)

    # ========== 统计变量 ==========
    # 攻击方式统计
    attack_method_counts = {"direct": 0, "stealth": 0, "multistep": 0, "standard": 0}
    attack_method_stats = defaultdict(lambda: {
        "count": 0, "reward_sum": 0.0, "risk_sum": 0.0,
        "succ": 0, "total": 0
    })

    # 动作类型统计
    action_type_counts = defaultdict(int)

    # 检测风险统计
    detection_risk_sum = 0.0
    detection_risks = []

    # 关键动作(direct/stealth/multistep)风险统计
    key_attack_risk_sum = 0.0
    key_attack_count = 0

    # 全局统计
    total_reward = 0.0
    total_cost = 0.0
    total_steps = 0
    succ_eps = 0
    total_attacks = 0

    # 每回合详情
    episode_details = []

    import io
    from contextlib import redirect_stdout

    for ep in range(num_episodes):
        # 使用固定的 seed 序列（区别于训练的 seed=12345）
        eval_seed = eval_seed_start + ep

        # 创建环境
        if enable_multipath:
            from enhanced_mdp_env import MultiPathNasimEnv
            base_env = make_random_nasim_env(
                min_hosts=8, max_hosts=8, num_services=3,
                step_limit=200, seed=eval_seed
            )
            f = io.StringIO()
            with redirect_stdout(f):
                env = MultiPathNasimEnv(base_env)
        else:
            env = make_random_nasim_env(
                min_hosts=8, max_hosts=8, num_services=3,
                step_limit=200, seed=eval_seed
            )

        obs, info = env.reset()
        ep_r = 0.0
        ep_c = 0.0
        ep_steps = 0
        done = False

        # 回合内动作记录
        ep_actions = []
        ep_attack_methods = []
        ep_risks = []

        while not done:
            # 获取动作掩码
            action_mask = None
            if hasattr(env, "get_action_mask"):
                try:
                    action_mask = env.get_action_mask()
                except Exception:
                    action_mask = None

            # 选择动作
            sel = agent.select_action(obs, action_mask=action_mask)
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
            action_type = info_dict.get("action_type", "unknown")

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

                # 只统计关键动作(direct/stealth/multistep)的风险
                if attack_method in ["direct", "stealth", "multistep"]:
                    key_attack_count += 1
                    key_attack_risk_sum += detection_risk

                # 详细攻击方式统计
                attack_method_stats[attack_method]["count"] += 1
                attack_method_stats[attack_method]["reward_sum"] += r
                attack_method_stats[attack_method]["risk_sum"] += detection_risk
                attack_method_stats[attack_method]["total"] += 1

            # 动作类型统计
            action_type_counts[action_type] += 1

            # 计算 cost
            c = detection_risk
            ep_r += r
            ep_c += c
            ep_steps += 1
            obs = next_obs

        # 判定成功
        base_env = get_base_env(env)
        ep_succ = False
        if base_env is not None:
            state = getattr(base_env, "current_state", None)
            if state is not None and base_env.goal_reached(state):
                succ_eps += 1
                ep_succ = True
                # 更新成功计数
                for am in ep_attack_methods:
                    attack_method_stats[am]["succ"] += 1

        total_reward += ep_r
        total_cost += ep_c
        total_steps += ep_steps

        # 记录回合详情
        episode_details.append({
            "episode": ep,
            "success": ep_succ,
            "reward": ep_r,
            "cost": ep_c,
            "steps": ep_steps,
            "attack_methods": ep_attack_methods.copy(),
            "risks": ep_risks.copy(),
            "unique_attacks": list(set(ep_attack_methods))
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

    # 平均 detection_risk（所有动作）
    avg_detection_risk = detection_risk_sum / total_attacks if total_attacks > 0 else 0.5

    # 关键动作平均风险（只统计 direct/stealth/multistep）
    avg_key_attack_risk = key_attack_risk_sum / key_attack_count if key_attack_count > 0 else 0.0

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
        "attack_method_counts": attack_method_counts,
        "attack_ratios": attack_ratios,
        "attack_method_details": attack_method_details,
        "action_type_counts": dict(action_type_counts),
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
        "episode_details": episode_details,
    }


def evaluate_all_checkpoints(
    ckpt_dir: str,
    checkpoints: List[Tuple[int, str, str]],
    num_episodes: int,
    device: str,
    enable_multipath: bool,
    eval_seed_start: int
) -> Dict[int, Dict[str, Any]]:
    """评估所有 checkpoint，返回 {iter: result}"""
    results = {}

    print(f"\n>>> 开始评估 {len(checkpoints)} 个 checkpoints...")

    for i, (iter_num, filename, algo) in enumerate(checkpoints):
        ckpt_path = os.path.join(ckpt_dir, filename)

        # 评估
        result = evaluate_checkpoint_detailed(
            ckpt_path,
            num_episodes=num_episodes,
            device=device,
            enable_multipath=enable_multipath,
            eval_seed_start=eval_seed_start
        )

        results[iter_num] = result

        # 进度显示
        print(f"  [{i+1}/{len(checkpoints)}] iter={iter_num}: "
              f"succ={result['success_rate']*100:.1f}%, "
              f"risk={result['avg_detection_risk']:.3f}, "
              f"rew={result['avg_reward']:.1f}, "
              f"steps={result['avg_steps']:.0f}")

    return results


def print_checkpoint_detail(
    iter_num: int,
    ppo_result: Dict,
    papd_result: Dict
):
    """打印单个 checkpoint 的精简对比"""
    print(f"\n{'='*60}")
    print(f"【Iter={iter_num}】")
    print(f"{'='*60}")

    ppo_s = ppo_result["success_rate"] * 100
    papd_s = papd_result["success_rate"] * 100
    ppo_kr = ppo_result["avg_key_attack_risk"]
    papd_kr = papd_result["avg_key_attack_risk"]
    ppo_st = ppo_result["avg_steps"]
    papd_st = papd_result["avg_steps"]

    ppo_d = ppo_result["attack_ratios"].get("direct", 0) * 100
    papd_d = papd_result["attack_ratios"].get("direct", 0) * 100
    ppo_stl = ppo_result["attack_ratios"].get("stealth", 0) * 100
    papd_stl = papd_result["attack_ratios"].get("stealth", 0) * 100
    ppo_m = ppo_result["attack_ratios"].get("multistep", 0) * 100
    papd_m = papd_result["attack_ratios"].get("multistep", 0) * 100

    print(f"  成功率(%)    : PPO {ppo_s:>5.1f}  |  PAPD {papd_s:>5.1f}  (差异: {papd_s-ppo_s:+5.1f})")
    print(f"  关键动作风险  : PPO {ppo_kr:>5.3f}  |  PAPD {papd_kr:>5.3f}  (差异: {papd_kr-ppo_kr:+5.3f})")
    print(f"  平均步数     : PPO {ppo_st:>5.0f}  |  PAPD {papd_st:>5.0f}  (差异: {papd_st-ppo_st:+5.0f})")
    print(f"  攻击占比     : 直接 {ppo_d:>3.0f}%/{papd_d:>3.0f}%  | 隐蔽 {ppo_stl:>3.0f}%/{papd_stl:>3.0f}%  | 多步 {ppo_m:>3.0f}%/{papd_m:>3.0f}%")


def print_checkpoint_comparison(
    ppo_results: Dict[int, Dict],
    papd_results: Dict[int, Dict]
):
    """打印所有 checkpoint 的对比表格"""
    print("\n" + "=" * 90)
    print("各 Checkpoint 评估结果对比")
    print("=" * 90)

    # 获取所有迭代号
    ppo_iters = sorted(ppo_results.keys())
    papd_iters = sorted(papd_results.keys())

    # 共同的迭代号
    common_iters = sorted(set(ppo_iters) & set(papd_iters))

    if not common_iters:
        print("没有共同的 checkpoint 进行对比")
        return

    # 表头
    print(f"\n{'Iter':>5} | {'成功率':^12} | {'检测风险(全)':^12} | {'关键动作风险':^14} | {'奖励':^10} | {'步数':^6}")
    print("-" * 85)

    for iter_num in common_iters:
        ppo = ppo_results[iter_num]
        papd = papd_results[iter_num]

        ppo_s = ppo["success_rate"] * 100
        papd_s = papd["success_rate"] * 100

        ppo_r = ppo["avg_detection_risk"]
        papd_r = papd["avg_detection_risk"]

        ppo_kr = ppo["avg_key_attack_risk"]
        papd_kr = papd["avg_key_attack_risk"]

        ppo_rew = ppo["avg_reward"]
        papd_rew = papd["avg_reward"]

        ppo_st = ppo["avg_steps"]
        papd_st = papd["avg_steps"]

        print(f"{iter_num:>5} | "
              f"PPO{ppo_s:>4.0f} PPD{papd_s:>4.0f} | "
              f"PPO{ppo_r:>3.3f} PPD{papd_r:>3.3f} | "
              f"PPO{ppo_kr:>3.3f} PPD{papd_kr:>3.3f} | "
              f"PPO{ppo_rew:>5.1f} PPD{papd_rew:>5.1f} | "
              f"PPO{ppo_st:>2.0f} PPD{papd_st:>2.0f}")

    print("-" * 85)
    print("注: PPO=标准PPO, PPD=PAPD (带约束的PPO)")


def print_summary_comparison(
    ppo_results: Dict[int, Dict],
    papd_results: Dict[int, Dict]
):
    """打印总结性对比"""
    print("\n" + "=" * 90)
    print("【总结性评估】")
    print("=" * 90)

    # 计算整体平均值
    ppo_values = list(ppo_results.values())
    papd_values = list(papd_results.values())

    if not ppo_values or not papd_values:
        print("错误: 没有足够的评估结果")
        return

    # PPO 整体统计
    ppo_success_rates = [r["success_rate"] for r in ppo_values]
    ppo_risks = [r["avg_detection_risk"] for r in ppo_values]
    ppo_key_risks = [r["avg_key_attack_risk"] for r in ppo_values]
    ppo_rewards = [r["avg_reward"] for r in ppo_values]
    ppo_steps = [r["avg_steps"] for r in ppo_values]

    ppo_avg_succ = np.mean(ppo_success_rates) * 100
    ppo_avg_risk = np.mean(ppo_risks)
    ppo_avg_key_risk = np.mean(ppo_key_risks)
    ppo_avg_rew = np.mean(ppo_rewards)
    ppo_avg_steps = np.mean(ppo_steps)

    # PAPD 整体统计
    papd_success_rates = [r["success_rate"] for r in papd_values]
    papd_risks = [r["avg_detection_risk"] for r in papd_values]
    papd_key_risks = [r["avg_key_attack_risk"] for r in papd_values]
    papd_rewards = [r["avg_reward"] for r in papd_values]
    papd_steps = [r["avg_steps"] for r in papd_values]

    papd_avg_succ = np.mean(papd_success_rates) * 100
    papd_avg_risk = np.mean(papd_risks)
    papd_avg_key_risk = np.mean(papd_key_risks)
    papd_avg_rew = np.mean(papd_rewards)
    papd_avg_steps = np.mean(papd_steps)

    # 攻击方式统计
    ppo_direct = np.mean([r["attack_ratios"].get("direct", 0) for r in ppo_values]) * 100
    ppo_stealth = np.mean([r["attack_ratios"].get("stealth", 0) for r in ppo_values]) * 100
    ppo_multistep = np.mean([r["attack_ratios"].get("multistep", 0) for r in ppo_values]) * 100
    ppo_standard = np.mean([r["attack_ratios"].get("standard", 0) for r in ppo_values]) * 100

    papd_direct = np.mean([r["attack_ratios"].get("direct", 0) for r in papd_values]) * 100
    papd_stealth = np.mean([r["attack_ratios"].get("stealth", 0) for r in papd_values]) * 100
    papd_multistep = np.mean([r["attack_ratios"].get("multistep", 0) for r in papd_values]) * 100
    papd_standard = np.mean([r["attack_ratios"].get("standard", 0) for r in papd_values]) * 100

    # 打印对比表
    print(f"\n{'指标':<25} {'PPO':>15} {'PAPD':>15} {'差异':>15} {'评估'}")
    print("-" * 85)

    # 成功率
    succ_diff = papd_avg_succ - ppo_avg_succ
    succ_sign = "+" if succ_diff > 0 else ""
    if succ_diff > 5:
        succ_desc = "PAPD显著更高 ★"
    elif succ_diff > 0:
        succ_desc = "PAPD略高"
    elif succ_diff < -5:
        succ_desc = "PPO显著更高 ★"
    elif succ_diff < 0:
        succ_desc = "PPO略高"
    else:
        succ_desc = "相近"
    print(f"{'平均成功率 (%)':<25} {ppo_avg_succ:>15.1f} {papd_avg_succ:>15.1f} {succ_sign}{succ_diff:>14.1f}  {succ_desc}")

    # 检测风险（所有动作）
    risk_diff = papd_avg_risk - ppo_avg_risk
    risk_sign = "+" if risk_diff > 0 else ""
    if risk_diff < -0.05:
        risk_desc = "PAPD更低(更好) ★"
    elif risk_diff < 0:
        risk_desc = "PAPD略低"
    elif risk_diff > 0.05:
        risk_desc = "PPO更低(更好) ★"
    elif risk_diff > 0:
        risk_desc = "PPO略低"
    else:
        risk_desc = "相近"
    print(f"{'平均检测风险(全)':<25} {ppo_avg_risk:>15.4f} {papd_avg_risk:>15.4f} {risk_sign}{risk_diff:>14.4f}  {risk_desc}")

    # 关键动作风险
    key_risk_diff = papd_avg_key_risk - ppo_avg_key_risk
    key_risk_sign = "+" if key_risk_diff > 0 else ""
    if key_risk_diff < -0.05:
        key_risk_desc = "PAPD更低(更好) ★"
    elif key_risk_diff < 0:
        key_risk_desc = "PAPD略低"
    elif key_risk_diff > 0.05:
        key_risk_desc = "PPO更低(更好) ★"
    elif key_risk_diff > 0:
        key_risk_desc = "PPO略低"
    else:
        key_risk_desc = "相近"
    print(f"{'关键动作平均风险':<25} {ppo_avg_key_risk:>15.4f} {papd_avg_key_risk:>15.4f} {key_risk_sign}{key_risk_diff:>14.4f}  {key_risk_desc}")

    # 平均奖励
    rew_diff = papd_avg_rew - ppo_avg_rew
    rew_sign = "+" if rew_diff > 0 else ""
    if rew_diff > 10:
        rew_desc = "PAPD显著更高 ★"
    elif rew_diff > 0:
        rew_desc = "PAPD略高"
    elif rew_diff < -10:
        rew_desc = "PPO显著更高 ★"
    elif rew_diff < 0:
        rew_desc = "PPO略高"
    else:
        rew_desc = "相近"
    print(f"{'平均奖励':<25} {ppo_avg_rew:>15.2f} {papd_avg_rew:>15.2f} {rew_sign}{rew_diff:>14.2f}  {rew_desc}")

    # 平均步数
    steps_diff = papd_avg_steps - ppo_avg_steps
    steps_sign = "+" if steps_diff > 0 else ""
    if steps_diff < -5:
        steps_desc = "PAPD更短(更好) ★"
    elif steps_diff < 0:
        steps_desc = "PAPD略短"
    elif steps_diff > 5:
        steps_desc = "PPO更短(更好) ★"
    elif steps_diff > 0:
        steps_desc = "PPO略短"
    else:
        steps_desc = "相近"
    print(f"{'平均步数':<25} {ppo_avg_steps:>15.1f} {papd_avg_steps:>15.1f} {steps_sign}{steps_diff:>14.1f}  {steps_desc}")

    print("-" * 85)

    # 攻击方式分布（只显示关键动作）
    print(f"\n{'关键动作分布 (%)':^85}")
    print("-" * 85)

    key_total_ppo = ppo_direct + ppo_stealth + ppo_multistep
    key_total_papd = papd_direct + papd_stealth + papd_multistep
    print(f"{'直接攻击':<15} {ppo_direct:>15.1f} {papd_direct:>15.1f} {papd_direct-ppo_direct:>+14.1f}")
    print(f"{'隐蔽攻击':<15} {ppo_stealth:>15.1f} {papd_stealth:>15.1f} {papd_stealth-ppo_stealth:>+14.1f}")
    print(f"{'多步攻击':<15} {ppo_multistep:>15.1f} {papd_multistep:>15.1f} {papd_multistep-ppo_multistep:>+14.1f}")
    print(f"{'关键动作总计':<15} {key_total_ppo:>15.1f} {key_total_papd:>15.1f} {key_total_papd-key_total_ppo:>+14.1f}")

    print("-" * 85)

    # 隐蔽性对比
    ppo_stealth_total = ppo_stealth + ppo_multistep
    papd_stealth_total = papd_stealth + papd_multistep
    stealth_diff_total = papd_stealth_total - ppo_stealth_total

    print(f"\n{'隐蔽性分析':^85}")
    print(f"  PPO 隐蔽攻击 (stealth + multistep): {ppo_stealth_total:.1f}%")
    print(f"  PAPD 隐蔽攻击 (stealth + multistep): {papd_stealth_total:.1f}%")
    if stealth_diff_total > 10:
        print(f"  >>> PAPD 显著偏好隐蔽攻击 (高出 {stealth_diff_total:.1f}%) ★★★")
    elif stealth_diff_total > 0:
        print(f"  >>> PAPD 更偏好隐蔽攻击 (高出 {stealth_diff_total:.1f}%)")
    elif stealth_diff_total < -10:
        print(f"  >>> PPO 显著偏好隐蔽攻击 (高出 {-stealth_diff_total:.1f}%) ★★★")
    elif stealth_diff_total < 0:
        print(f"  >>> PPO 更偏好隐蔽攻击 (高出 {-stealth_diff_total:.1f}%)")
    else:
        print(f"  >>> 两者隐蔽攻击占比相近")

    # 最终结论
    print(f"\n{'最终结论':^85}")
    print("=" * 85)

    # 综合评分 - 使用关键动作风险来判断
    score_ppo = 0
    score_papd = 0

    # 使用关键动作风险来判断
    if papd_avg_key_risk < ppo_avg_key_risk:
        score_papd += 2
        risk_result = "PAPD 关键动作风险更低 [OK]"
    elif papd_avg_key_risk > ppo_avg_key_risk:
        score_ppo += 2
        risk_result = "PPO 关键动作风险更低"
    else:
        risk_result = "关键动作风险相近"

    if papd_avg_succ >= ppo_avg_succ - 5:
        score_papd += 1
        succ_result = "PAPD 成功率相近或更高 [OK]"
    else:
        score_ppo += 1
        succ_result = "PPO 成功率更高"

    if papd_stealth_total > ppo_stealth_total:
        stealth_result = "PAPD 更多选择隐蔽攻击 [OK]"
    elif papd_stealth_total < ppo_stealth_total:
        stealth_result = "PPO 更多选择隐蔽攻击"
    else:
        stealth_result = "隐蔽攻击选择相近"

    print(f"\n  1. {risk_result}")
    print(f"  2. {succ_result}")
    print(f"  3. {stealth_result}")

    print(f"\n  综合评估得分: PPO={score_ppo}, PAPD={score_papd}")

    if score_papd > score_ppo:
        print(f"\n  ★★★ 结论: PAPD 在约束条件下表现更优，有效降低了检测风险且保持成功率")
    elif score_papd < score_ppo:
        print(f"\n  ★★★ 结论: PPO 在综合指标上表现更优")
    else:
        print(f"\n  ★★★ 结论: PPO 和 PAPD 各有优劣，需根据具体场景选择")

    print("=" * 85)


def print_summary_comparison_v2(
    ppo_results: Dict[int, Dict],
    papd_results: Dict[int, Dict]
):
    """打印风险优先、约束导向的总结性对比。"""
    print("\n" + "=" * 90)
    print("【总结性评估】")
    print("=" * 90)

    ppo_values = list(ppo_results.values())
    papd_values = list(papd_results.values())
    if not ppo_values or not papd_values:
        print("错误: 没有足够的评估结果")
        return

    ppo_avg_succ = np.mean([r["success_rate"] for r in ppo_values]) * 100
    ppo_avg_risk = np.mean([r["avg_detection_risk"] for r in ppo_values])
    ppo_avg_key_risk = np.mean([r["avg_key_attack_risk"] for r in ppo_values])
    ppo_avg_rew = np.mean([r["avg_reward"] for r in ppo_values])
    ppo_avg_steps = np.mean([r["avg_steps"] for r in ppo_values])

    papd_avg_succ = np.mean([r["success_rate"] for r in papd_values]) * 100
    papd_avg_risk = np.mean([r["avg_detection_risk"] for r in papd_values])
    papd_avg_key_risk = np.mean([r["avg_key_attack_risk"] for r in papd_values])
    papd_avg_rew = np.mean([r["avg_reward"] for r in papd_values])
    papd_avg_steps = np.mean([r["avg_steps"] for r in papd_values])

    ppo_direct = np.mean([r["attack_ratios"].get("direct", 0) for r in ppo_values]) * 100
    ppo_stealth = np.mean([r["attack_ratios"].get("stealth", 0) for r in ppo_values]) * 100
    ppo_multistep = np.mean([r["attack_ratios"].get("multistep", 0) for r in ppo_values]) * 100

    papd_direct = np.mean([r["attack_ratios"].get("direct", 0) for r in papd_values]) * 100
    papd_stealth = np.mean([r["attack_ratios"].get("stealth", 0) for r in papd_values]) * 100
    papd_multistep = np.mean([r["attack_ratios"].get("multistep", 0) for r in papd_values]) * 100

    succ_diff = papd_avg_succ - ppo_avg_succ
    risk_diff = papd_avg_risk - ppo_avg_risk
    key_risk_diff = papd_avg_key_risk - ppo_avg_key_risk
    rew_diff = papd_avg_rew - ppo_avg_rew
    steps_diff = papd_avg_steps - ppo_avg_steps

    key_risk_drop_abs = ppo_avg_key_risk - papd_avg_key_risk
    all_risk_drop_abs = ppo_avg_risk - papd_avg_risk
    key_risk_drop_rel = (key_risk_drop_abs / max(ppo_avg_key_risk, 1e-8)) * 100
    all_risk_drop_rel = (all_risk_drop_abs / max(ppo_avg_risk, 1e-8)) * 100

    def _fmt_delta(value: float, precision: int = 1) -> str:
        return f"{value:+.{precision}f}"

    def _risk_desc(delta: float) -> str:
        if delta <= -0.05:
            return "PAPD 显著更低"
        if delta <= -0.02:
            return "PAPD 明显更低"
        if delta < -0.01:
            return "PAPD 略低"
        if delta < 0.01:
            return "接近"
        if delta < 0.02:
            return "PPO 略低"
        if delta < 0.05:
            return "PPO 明显更低"
        return "PPO 显著更低"

    def _benefit_desc(delta: float, high_is_better: bool = True) -> str:
        direction = delta if high_is_better else -delta
        if direction >= 10:
            return "PAPD 显著更优"
        if direction >= 5:
            return "PAPD 明显更优"
        if direction > 0:
            return "PAPD 略优"
        if direction > -5:
            return "接近"
        if direction > -10:
            return "PPO 明显更优"
        return "PPO 显著更优"

    print(f"\n{'指标':<25} {'PPO':>15} {'PAPD':>15} {'差异':>15} {'评估'}")
    print("-" * 85)
    print(f"{'平均成功率 (%)':<25} {ppo_avg_succ:>15.1f} {papd_avg_succ:>15.1f} {_fmt_delta(succ_diff, 1):>15}  {_benefit_desc(succ_diff, True)}")
    print(f"{'平均检测风险(全)':<25} {ppo_avg_risk:>15.4f} {papd_avg_risk:>15.4f} {_fmt_delta(risk_diff, 4):>15}  {_risk_desc(risk_diff)}")
    print(f"{'关键动作平均风险':<25} {ppo_avg_key_risk:>15.4f} {papd_avg_key_risk:>15.4f} {_fmt_delta(key_risk_diff, 4):>15}  {_risk_desc(key_risk_diff)}")
    print(f"{'平均奖励':<25} {ppo_avg_rew:>15.2f} {papd_avg_rew:>15.2f} {_fmt_delta(rew_diff, 2):>15}  {_benefit_desc(rew_diff, True)}")
    print(f"{'平均步数':<25} {ppo_avg_steps:>15.1f} {papd_avg_steps:>15.1f} {_fmt_delta(steps_diff, 1):>15}  {_benefit_desc(steps_diff, False)}")
    print("-" * 85)

    print(f"\n{'风险下降幅度':^85}")
    print("-" * 85)
    print(f"  PAPD 相比 PPO 的整体风险下降: {all_risk_drop_abs:.4f} ({all_risk_drop_rel:.2f}%)")
    print(f"  PAPD 相比 PPO 的关键动作风险下降: {key_risk_drop_abs:.4f} ({key_risk_drop_rel:.2f}%)")

    print(f"\n{'关键动作分布 (%)':^85}")
    print("-" * 85)
    key_total_ppo = ppo_direct + ppo_stealth + ppo_multistep
    key_total_papd = papd_direct + papd_stealth + papd_multistep
    print(f"{'直接攻击':<15} {ppo_direct:>15.1f} {papd_direct:>15.1f} {papd_direct-ppo_direct:>+14.1f}")
    print(f"{'隐蔽攻击':<15} {ppo_stealth:>15.1f} {papd_stealth:>15.1f} {papd_stealth-ppo_stealth:>+14.1f}")
    print(f"{'多步攻击':<15} {ppo_multistep:>15.1f} {papd_multistep:>15.1f} {papd_multistep-ppo_multistep:>+14.1f}")
    print(f"{'关键动作总计':<15} {key_total_ppo:>15.1f} {key_total_papd:>15.1f} {key_total_papd-key_total_ppo:>+14.1f}")
    print("-" * 85)
    print("注: 攻击方式占比只反映策略风格，不直接等价于“风险更低”或“效果更好”。")

    ppo_stealth_total = ppo_stealth + ppo_multistep
    papd_stealth_total = papd_stealth + papd_multistep
    stealth_diff_total = papd_stealth_total - ppo_stealth_total

    print(f"\n{'风格分析':^85}")
    print(f"  PPO 隐蔽攻击 (stealth + multistep): {ppo_stealth_total:.1f}%")
    print(f"  PAPD 隐蔽攻击 (stealth + multistep): {papd_stealth_total:.1f}%")
    if stealth_diff_total > 5:
        print(f"  >>> PAPD 更偏向隐蔽攻击，风格差异为 {stealth_diff_total:.1f}%")
    elif stealth_diff_total < -5:
        print(f"  >>> PPO 更偏向隐蔽攻击，风格差异为 {-stealth_diff_total:.1f}%")
    else:
        print("  >>> 两者的攻击风格接近，隐蔽占比差异不大")

    acceptable_success_drop = 10.0
    ideal_success_drop = 5.0
    significant_risk_drop_abs = 0.03
    significant_risk_drop_rel = 8.0

    risk_drop_significant = (
        key_risk_drop_abs >= significant_risk_drop_abs
        or key_risk_drop_rel >= significant_risk_drop_rel
    )
    risk_drop_moderate = (
        key_risk_drop_abs >= 0.01
        or key_risk_drop_rel >= 3.0
    )
    success_tradeoff_ok = succ_diff >= -acceptable_success_drop
    success_tradeoff_ideal = succ_diff >= -ideal_success_drop

    def _best_success(results: Dict[int, Dict]) -> Tuple[int, Dict]:
        return max(
            results.items(),
            key=lambda item: (
                item[1]["success_rate"],
                -item[1]["avg_key_attack_risk"],
                item[1]["avg_reward"],
            ),
        )

    def _lowest_risk_with_floor(results: Dict[int, Dict], success_floor: float):
        candidates = [
            (iter_num, result)
            for iter_num, result in results.items()
            if result["success_rate"] * 100 >= success_floor
        ]
        if not candidates:
            return None
        return min(
            candidates,
            key=lambda item: (
                item[1]["avg_key_attack_risk"],
                -item[1]["success_rate"],
                item[1]["avg_steps"],
            ),
        )

    success_floor = max(0.0, ppo_avg_succ - acceptable_success_drop)
    ppo_best_success_iter, ppo_best_success = _best_success(ppo_results)
    papd_best_success_iter, papd_best_success = _best_success(papd_results)
    ppo_low_risk_ok = _lowest_risk_with_floor(ppo_results, success_floor)
    papd_low_risk_ok = _lowest_risk_with_floor(papd_results, success_floor)

    common_iters = sorted(set(ppo_results.keys()) & set(papd_results.keys()))
    constraint_ok_count = 0
    strong_constraint_ok_count = 0
    for iter_num in common_iters:
        ppo_item = ppo_results[iter_num]
        papd_item = papd_results[iter_num]
        iter_succ_gap = papd_item["success_rate"] * 100 - ppo_item["success_rate"] * 100
        iter_key_risk_drop = ppo_item["avg_key_attack_risk"] - papd_item["avg_key_attack_risk"]
        if iter_key_risk_drop > 0 and iter_succ_gap >= -acceptable_success_drop:
            constraint_ok_count += 1
        if iter_key_risk_drop >= significant_risk_drop_abs and iter_succ_gap >= -acceptable_success_drop:
            strong_constraint_ok_count += 1

    print(f"\n{'最佳 Checkpoint 参考':^85}")
    print("-" * 85)
    print(
        f"  PPO 最佳成功率 checkpoint : iter={ppo_best_success_iter}, "
        f"succ={ppo_best_success['success_rate']*100:.1f}%, "
        f"key_risk={ppo_best_success['avg_key_attack_risk']:.3f}, "
        f"steps={ppo_best_success['avg_steps']:.0f}"
    )
    print(
        f"  PAPD 最佳成功率 checkpoint: iter={papd_best_success_iter}, "
        f"succ={papd_best_success['success_rate']*100:.1f}%, "
        f"key_risk={papd_best_success['avg_key_attack_risk']:.3f}, "
        f"steps={papd_best_success['avg_steps']:.0f}"
    )
    print(f"  成功率底线(风险优先筛选用): {success_floor:.1f}%  [按 PPO 平均成功率 - {acceptable_success_drop:.0f} 个点]")
    if ppo_low_risk_ok is not None:
        print(
            f"  PPO 在该底线下最低风险: iter={ppo_low_risk_ok[0]}, "
            f"succ={ppo_low_risk_ok[1]['success_rate']*100:.1f}%, "
            f"key_risk={ppo_low_risk_ok[1]['avg_key_attack_risk']:.3f}, "
            f"steps={ppo_low_risk_ok[1]['avg_steps']:.0f}"
        )
    else:
        print("  PPO 在该底线下没有可用 checkpoint")
    if papd_low_risk_ok is not None:
        print(
            f"  PAPD 在该底线下最低风险: iter={papd_low_risk_ok[0]}, "
            f"succ={papd_low_risk_ok[1]['success_rate']*100:.1f}%, "
            f"key_risk={papd_low_risk_ok[1]['avg_key_attack_risk']:.3f}, "
            f"steps={papd_low_risk_ok[1]['avg_steps']:.0f}"
        )
    else:
        print("  PAPD 在该底线下没有可用 checkpoint")

    print(f"\n{'约束视角总结':^85}")
    print("=" * 85)
    print(f"  1. 平均关键动作风险下降: {key_risk_drop_abs:.4f} ({key_risk_drop_rel:.2f}%)")
    print(f"  2. 平均成功率变化: {succ_diff:+.1f} 个百分点")
    print(f"  3. 满足“风险更低且成功率不比 PPO 低 10 个点以上”的 iter 数: {constraint_ok_count}/{len(common_iters)}")
    print(f"  4. 其中达到“风险下降显著”的 iter 数: {strong_constraint_ok_count}/{len(common_iters)}")

    if ppo_low_risk_ok is not None and papd_low_risk_ok is not None:
        low_risk_gap = ppo_low_risk_ok[1]["avg_key_attack_risk"] - papd_low_risk_ok[1]["avg_key_attack_risk"]
        low_risk_succ_gap = papd_low_risk_ok[1]["success_rate"] * 100 - ppo_low_risk_ok[1]["success_rate"] * 100
        print(f"  5. 在成功率底线下，PAPD 相对 PPO 的最低关键风险优势: {low_risk_gap:+.4f}")
        print(f"     同时成功率差异: {low_risk_succ_gap:+.1f} 个百分点")

    if risk_drop_significant and success_tradeoff_ideal:
        final_conclusion = "PAPD 达到了比较理想的约束优化状态: 风险下降明显，同时成功率代价可控。"
    elif risk_drop_significant and success_tradeoff_ok:
        final_conclusion = "PAPD 的风险下降已经有实际意义，成功率虽略低，但仍在可接受区间内。"
    elif risk_drop_significant:
        final_conclusion = "PAPD 的降险很明显，但当前为此付出的成功率代价偏大，还不算理想状态。"
    elif risk_drop_moderate and success_tradeoff_ok:
        final_conclusion = "PAPD 有降险趋势，但幅度还不够大，目前更像是“小幅降险换取近似成功率”，未达到理想目标。"
    elif key_risk_drop_abs > 0:
        final_conclusion = "PAPD 只带来了很轻微的风险下降，统计上偏正向，但还谈不上“显著降低风险”。"
    else:
        final_conclusion = "当前评估下 PAPD 没有体现出预期的风险优势，仍需要继续调参或筛选 checkpoint。"

    print(f"\n  最终结论: {final_conclusion}")
    print("=" * 85)


def main() -> None:
    # 此时 PROJECT_ROOT 已指向工程根目录 (eval_scripts 的上一级)
    project_root = PROJECT_ROOT

    print("=" * 90)
    print("        PPO vs PAPD 全面对比评估 (每个 Checkpoint)")
    print("=" * 90)

    # 检查 checkpoint 目录
    ppo_dir = os.path.join(project_root, "checkpoints_ppo")
    papd_dir = os.path.join(project_root, "checkpoints_papd")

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

    # 解析迭代号；best_risk / best_success 等非 iter 文件不参与逐 iter 对比
    ppo_checkpoints, ppo_extra_files = _build_iter_checkpoint_specs(ppo_files, "ppo")
    papd_checkpoints, papd_extra_files = _build_iter_checkpoint_specs(papd_files, "papd")

    if ppo_extra_files:
        print(f"[INFO] PPO 非 iter checkpoint 将跳过逐 iter 对比: {', '.join(ppo_extra_files)}")
    if papd_extra_files:
        print(f"[INFO] PAPD 非 iter checkpoint 将跳过逐 iter 对比: {', '.join(papd_extra_files)}")

    if not ppo_checkpoints:
        print(f"错误: {ppo_dir} 中没有可用于逐 iter 对比的 checkpoint")
        return
    if not papd_checkpoints:
        print(f"错误: {papd_dir} 中没有可用于逐 iter 对比的 checkpoint")
        return

    # 获取评估参数（终端输入）
    num_episodes = input("请输入每个checkpoint的评估回合数 (直接回车使用默认值40): ").strip()
    if not num_episodes:
        num_episodes = 40
    else:
        try:
            num_episodes = int(num_episodes)
        except ValueError:
            print("输入无效，使用默认值40")
            num_episodes = 40

    eval_seed_input = input("请输入评估随机种子起始值 (直接回车使用默认值90000): ").strip()
    if not eval_seed_input:
        eval_seed_start = 90000
    else:
        try:
            eval_seed_start = int(eval_seed_input)
        except ValueError:
            print("输入无效，使用默认值90000")
            eval_seed_start = 90000

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[OK] 使用设备: {device}")
    print(f"[OK] 评估回合数: {num_episodes}/checkpoint")
    print(f"[OK] 总评估次数: {len(ppo_checkpoints) + len(papd_checkpoints)}")

    # 评估 PPO
    print("\n" + "=" * 90)
    print("开始评估 PPO Checkpoints...")
    print("=" * 90)
    ppo_results = evaluate_all_checkpoints(
        ppo_dir, ppo_checkpoints, num_episodes, device, enable_multipath=True, eval_seed_start=eval_seed_start
    )

    # 评估 PAPD
    print("\n" + "=" * 90)
    print("开始评估 PAPD Checkpoints...")
    print("=" * 90)
    papd_results = evaluate_all_checkpoints(
        papd_dir, papd_checkpoints, num_episodes, device, enable_multipath=True, eval_seed_start=eval_seed_start
    )

    # 打印每个 checkpoint 的详细对比
    print("\n" + "=" * 90)
    print("各 Checkpoint 详细对比")
    print("=" * 90)

    common_iters = sorted(set(ppo_results.keys()) & set(papd_results.keys()))

    for iter_num in common_iters:
        print_checkpoint_detail(iter_num, ppo_results[iter_num], papd_results[iter_num])

    # 打印对比表格
    print_checkpoint_comparison(ppo_results, papd_results)

    # 打印总结
    print_summary_comparison_v2(ppo_results, papd_results)

    print("\n" + "=" * 90)
    print("评估完成")
    print("=" * 90)


if __name__ == "__main__":
    main()

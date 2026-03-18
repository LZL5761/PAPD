from __future__ import annotations

"""Training script: PAPD on random NASim MDP environment.

- Env: nasim_envs.mdp_env.make_random_nasim_env
- Algo: algos.papd_agent.PAPDAgent

Reward / cost:
- reward: env 提供的原始 NASim reward + 终点 / 速度 shaping。
- cost:   在本脚本中基于 NASim info/动作类型构造的"检测 cost(c_detect_t)"，
         作为 PAPD 约束目标；纯 PPO 模式下仅用于监控。

严格成功定义（简化版）:
- 将 NASimEnv 的 goal_reached() 作为严格成功: 所有敏感主机在 ROOT 权限下被攻破。
- 可以近似理解为"至少一个敏感主机被高权限攻破且所有敏感主机最终被攻破"。
"""

from typing import Any, Dict, List, Tuple

import os
import numpy as np
import torch

from nasim.envs.utils import AccessLevel
from nasim_envs.mdp_env import make_random_nasim_env
from algos.checkpoint_selection import (
    build_risk_proxy,
    risk_success_floor,
    should_update_best_risk,
    should_update_best_success,
    summarize_recent_records,
)
from algos.papd_agent import PAPDConfig, PAPDAgent
from algos.papd_costs import compute_weighted_detect_cost, get_adaptive_cost_limit
from algos.ppo_lagrangian_agent import PPOLagrangianConfig, PPOLagrangianAgent


def get_base_env(env):
    """获取底层的NASimEnv，兼容多路径环境包装"""
    if hasattr(env, 'base_env') and hasattr(env.base_env, 'base_env'):
        # 多路径环境: env -> MultiPathNasimEnv -> NasimPAPDEnv -> NASimEnv
        return env.base_env.base_env
    elif hasattr(env, 'base_env'):
        # 标准环境: env -> NasimPAPDEnv -> NASimEnv
        return env.base_env
    else:
        # 直接是NASimEnv
        return env


def _build_checkpoint(agent, selection_metrics: Dict[str, Any] | None = None, best_kind: str | None = None, algo_name: str = "PAPD") -> Dict[str, Any]:
    ckpt: Dict[str, Any] = {
        "cfg": agent.cfg,
        "actor_state_dict": agent.actor.state_dict(),
        "critic_state_dict": agent.critic.state_dict(),
        "pi_optimizer_state": agent.pi_optimizer.state_dict(),
        "v_optimizer_state": agent.v_optimizer.state_dict(),
        "lambda_param": agent.lambda_param,
        "algo": algo_name,  # 记录算法类型
    }
    # PAPD 特有状态
    if hasattr(agent, "_lambda_int"):
        ckpt["lambda_int"] = agent._lambda_int
    if hasattr(agent, "_prev_Jc"):
        ckpt["prev_Jc"] = agent._prev_Jc
    if selection_metrics is not None:
        ckpt["selection_metrics"] = selection_metrics
    if best_kind is not None:
        ckpt["best_kind"] = best_kind
    return ckpt


# 若希望在 PPO 与 PAPD 两次训练 run 之间实现按迭代号对齐的严格比较，
# 可以使用固定的 per-iteration 环境随机种子：
# - 对第 it 轮训练，环境种子设为 ENV_BASE_SEED + (it - 1)
# - 这样在相同脚本下分别以纯 PPO / PAPD 模式运行时，两条训练的第 it 轮
#   将看到完全相同的随机 NASim 场景（包括拓扑和终点设置），便于逐迭代对比。
ENV_BASE_SEED = 12345


def collect_trajectory(
    env,
    agent,
    steps_per_iter: int,
    goal_subnets: set[int],
) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Any]], Dict[str, float]]:
    obs_buf: List[np.ndarray] = []
    act_buf: List[int] = []
    logp_buf: List[float] = []
    rew_buf: List[float] = []
    cost_buf: List[float] = []
    done_buf: List[float] = []
    next_obs_buf: List[np.ndarray] = []

    ep_stats: List[Dict[str, Any]] = []
    ep_steps = 0
    ep_reward = 0.0
    ep_cost = 0.0
    ep_strict_success = False
    ep_step_indices: List[int] = []  # 记录当前 episode 中每一步在全局 buffer 中的索引
    ep_root_events: List[Tuple[int, Tuple[int, int]]] = []  # (步数, (subnet, host))
    ep_root_seen: set[Tuple[int, int]] = set()

    # 深度奖励 shaping: 记录当前 episode 中到达过的"最深子网"的深度
    ep_best_depth = 0
    subnet_depths = None
    # 递增式深度奖励: 记录本局中已经发生了多少次"提升最深子网深度"的事件
    ep_depth_increase_count = 0

    # 到最终目标敏感主机的最短 hop 距离 shaping: 记录前一步的最小距离
    ep_prev_min_hops = None

    # 攻击方式统计: 记录每种攻击方式的使用次数
    attack_method_stats = {
        "direct": 0,
        "stealth": 0,
        "multistep": 0,
        "standard": 0
    }

    # 远端场景标志: 根据最终目标子网是否位于 {4,5} 自动推断
    # - 若所有最终目标子网都在 {4,5}, 视为远端场景
    # - 若目标子网集合中包含 5, 视为包含"最远端"子网
    far_goal_subnets = {4, 5}
    is_far_goal_scene = bool(goal_subnets) and all(s in far_goal_subnets for s in goal_subnets)
    has_subnet5_goal = any(s == 5 for s in goal_subnets)

    # 动作掩码相关统计: 统计每步可用动作数量, 便于在日志中观察 mask 效果
    mask_steps = 0
    mask_valid_actions_sum = 0.0

    # 仅对本 episode 记录"首次变为 reachable 的 host"，用于探索奖励
    ep_seen_reachable_hosts: set[Tuple[int, int]] = set()

    # 新主机探索奖励 (适度偏小, 避免压过主任务):
    EXPLORATION_NEW_HOST_BONUS = 0.3

    obs, info = env.reset()
    steps_collected = 0

    step_limit = 200
    # 尝试从环境中获取step_limit，兼容多路径环境包装
    try:
        if hasattr(env, 'base_env') and hasattr(env.base_env, 'base_env'):
            # 多路径环境: env -> MultiPathNasimEnv -> NasimPAPDEnv -> NASimEnv
            step_limit = getattr(env.base_env.base_env.scenario, "step_limit", 200)
        elif hasattr(env, 'base_env'):
            # 标准环境: env -> NasimPAPDEnv -> NASimEnv
            step_limit = getattr(env.base_env.scenario, "step_limit", 200)
        else:
            # 直接是NASimEnv
            step_limit = getattr(env.scenario, "step_limit", 200)
    except Exception:
        step_limit = 200

    # 预先从底层 NASimEnv 中提取子网总数, 以便区分"目标相关子网"和"非关键子网"
    base_env0 = get_base_env(env)
    non_goal_subnets: set[int] = set()
    if base_env0 is not None:
        try:
            net0 = getattr(base_env0, "network", None)
            if net0 is not None and hasattr(net0, "get_number_of_subnets"):
                num_subnets_total = int(net0.get_number_of_subnets())
                non_goal_subnets = {s for s in range(num_subnets_total) if s not in goal_subnets}
        except Exception:
            non_goal_subnets = set()

    while steps_collected < steps_per_iter:
        # 若环境提供动作掩码, 则使用; 否则传入 None
        action_mask = None
        if hasattr(env, "get_action_mask"):
            try:
                action_mask = env.get_action_mask()
                if isinstance(action_mask, np.ndarray) and action_mask.ndim == 1:
                    # 检查动作掩码维度是否匹配
                    if len(action_mask) != env.action_space.n:
                        print(f"[WARNING] 动作掩码维度不匹配: mask_len={len(action_mask)}, action_space={env.action_space.n}")
                        action_mask = None
                    else:
                        mask_steps += 1
                        mask_valid_actions_sum += float(action_mask.astype(bool).sum())
            except Exception as e:
                print(f"[WARNING] 获取动作掩码失败: {e}")
                action_mask = None

        sel = agent.select_action(obs, action_mask=action_mask, max_actions=env.action_space.n)
        a = sel["action"]
        logp = sel["logp"]

        # 动作边界检查（双重保护）
        if a >= env.action_space.n:
            print(f"[ERROR] 动作越界: a={a}, max_action={env.action_space.n-1}")
            a = env.action_space.n - 1  # 使用最大有效动作

        action_target_subnet = None
        action_is_remote = False
        try:
            action_obj = None
            if hasattr(env, "extended_actions"):
                action_obj = env.extended_actions[a]
            elif hasattr(env, "action_space") and hasattr(env.action_space, "get_action"):
                action_obj = env.action_space.get_action(a)

            if action_obj is not None:
                target = getattr(action_obj, "target", None)
                if target is not None:
                    action_target_subnet = int(target[0])
                if hasattr(action_obj, "is_remote"):
                    action_is_remote = bool(action_obj.is_remote())
        except Exception:
            action_target_subnet = None
            action_is_remote = False

        next_obs, r_raw, done, info = env.step(a)

        # 基础 reward: 使用环境原始 reward, 其内部已包含成功/失败的奖励和惩罚
        r = r_raw

        # 攻击方式统计: 记录使用的攻击方式
        info_dict = info or {}
        attack_method = info_dict.get("attack_method", "standard")
        if attack_method in attack_method_stats:
            attack_method_stats[attack_method] += 1

        # 检测风险 cost: 只使用多路径环境提供的 detection_risk (0~1)
        # direct=0.8, stealth=0.2, multistep=0.1
        # 若无 detection_risk，则 cost 设为 0.0
        detect_cost = 0.0
        info_dict = info or {}

        if "detection_risk" in info_dict:
            # 使用多路径环境的被检测率 (0~1)
            c = float(info_dict["detection_risk"])
        else:
            # 非多路径环境，不计算检测成本
            c = 0.0

        c = compute_weighted_detect_cost(
            base_detection_risk=c,
            attack_method=attack_method,
            target_subnet=action_target_subnet,
            goal_subnets=goal_subnets,
            is_remote=action_is_remote,
        )

        # 严格成功定义：
        # episode 内只要有任意"最终目标子网(final goal_subnets)里的敏感主机"达到 ROOT 权限，就算成功
        base_env = get_base_env(env)
        if base_env is not None:
            state = getattr(base_env, "current_state", None)
            network = getattr(base_env, "network", None)
            if state is not None and network is not None:
                # 终点成功检测
                for addr in network.sensitive_addresses:
                    try:
                        s, h = int(addr[0]), int(addr[1])
                        if s not in goal_subnets:
                            continue
                        if state.host_has_access(addr, AccessLevel.ROOT):
                            ep_strict_success = True
                            if (s, h) not in ep_root_seen:
                                ep_root_seen.add((s, h))
                                ep_root_events.append((ep_steps + 1, (s, h)))
                                # 一旦首次攻破任意终点主机，本 episode 即视为结束
                                done = True
                    except Exception:
                        continue

                # 新主机探索奖励: 本步中新变为 reachable 的 host 每个给一次性奖励
                try:
                    newly_reached: list[Tuple[int, int]] = []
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
                        r += EXPLORATION_NEW_HOST_BONUS * float(len(newly_reached))
                except Exception:
                    pass

                # 到最终目标敏感主机的最短 hop 距离 shaping:
                # 若当前任一已攻陷主机到任一最终目标敏感主机的最小 hop 数减少, 给小额正奖励;
                # 若增大, 给轻微惩罚。
                try:
                    # 收集最终目标敏感主机地址集合
                    final_goal_addrs = [
                        addr
                        for addr in network.sensitive_addresses
                        if int(addr[0]) in goal_subnets
                    ]
                    if final_goal_addrs and hasattr(network, "get_minimum_hops"):
                        cur_min_hops = None
                        # 对所有已攻陷主机, 计算到任一最终目标敏感主机的最小 hop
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

                        # 根据最小 hop 变化给 shaping 奖励
                        if cur_min_hops is not None:
                            if ep_prev_min_hops is None:
                                ep_prev_min_hops = cur_min_hops
                            else:
                                delta = ep_prev_min_hops - cur_min_hops
                                if delta > 0.0:
                                    # 更接近目标敏感主机: 每减少 1 hop 给 +0.2 (较小系数)
                                    r += 0.2 * delta
                                elif delta < 0.0:
                                    # 远离目标: 每增加 1 hop 给 -0.1 惩罚 (更小幅度)
                                    r += 0.1 * delta
                                ep_prev_min_hops = cur_min_hops
                except Exception:
                    pass

                # 深度奖励 shaping: 每次到达更深子网时给予递增式奖励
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
                        # 深度递增奖励: 第一次 1.5*delta, 第二次系数提升为 4.0*delta, 之后保持递增
                        if ep_depth_increase_count == 0:
                            coeff = 1.5
                        elif ep_depth_increase_count == 1:
                            coeff = 4.0
                        else:
                            coeff = 1.5 * float(ep_depth_increase_count + 1)
                        depth_bonus = coeff * depth_delta
                        r += depth_bonus
                        ep_best_depth = new_best_depth
                        ep_depth_increase_count += 1

        obs_buf.append(obs.copy())
        act_buf.append(int(a))
        logp_buf.append(float(logp))
        rew_buf.append(float(r))
        cost_buf.append(float(c))
        done_buf.append(float(done))
        next_obs_buf.append(next_obs.copy())

        ep_step_indices.append(steps_collected)

        ep_steps += 1
        ep_reward += float(r)
        ep_cost += float(c)

        obs = next_obs
        steps_collected += 1

        if done:
            # 对成功 episode 加终点奖励和速度奖励，并真正写回到最后一步的 reward
            if ep_strict_success and ep_step_indices:
                # 终点奖励量级适配 NASim 原始 reward (~几十)
                # 远端场景 (子网 4/5) 给予更高的终点奖励, 子网 5 额外再加一档
                if is_far_goal_scene:
                    base_R_goal = 25.0
                    if has_subnet5_goal:
                        base_R_goal += 10.0
                    R_goal = base_R_goal
                else:
                    R_goal = 15.0
                # 速度奖励: 越快越好
                speed_bonus = 5.0 * max(0.0, 1.0 - ep_steps / float(step_limit))
                bonus = R_goal + speed_bonus

                last_idx = ep_step_indices[-1]
                rew_buf[last_idx] += float(bonus)
                ep_reward += float(bonus)

            # 统计本 episode 结束时 ROOT 权限主机数量（所有 host）以及其中目标子网敏感主机数量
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
                                if addr in sens_set and int(addr[0]) in goal_subnets:
                                    root_goal_hosts += 1
                        except Exception:
                            continue

            ep_stats.append(
                {
                    "steps": ep_steps,
                    "reward": ep_reward,
                    "cost": ep_cost,
                    "strict_success": ep_strict_success,
                    "path_events": list(ep_root_events) if ep_strict_success else [],
                    "root_hosts_total": root_hosts_total,
                    "root_goal_hosts": root_goal_hosts,
                    "attack_methods": dict(attack_method_stats),
                }
            )
            ep_steps = 0
            ep_reward = 0.0
            ep_cost = 0.0
            ep_strict_success = False
            ep_step_indices.clear()
            ep_root_events.clear()
            ep_root_seen.clear()
            ep_prev_min_hops = None
            ep_best_depth = 0
            ep_depth_increase_count = 0
            attack_method_stats = {k: 0 for k in attack_method_stats}
            obs, info = env.reset()

    traj = {
        "obs": np.asarray(obs_buf, dtype=np.float32),
        "act": np.asarray(act_buf, dtype=np.int64),
        "logp": np.asarray(logp_buf, dtype=np.float32),
        "rew": np.asarray(rew_buf, dtype=np.float32),
        "cost": np.asarray(cost_buf, dtype=np.float32),
        "done": np.asarray(done_buf, dtype=np.float32),
        "next_obs": np.asarray(next_obs_buf, dtype=np.float32),
    }

    mask_stats: Dict[str, float] = {}
    if mask_steps > 0:
        n_actions = getattr(env.action_space, "n", 1) or 1
        avg_valid_per_step = mask_valid_actions_sum / float(mask_steps)
        valid_ratio = avg_valid_per_step / float(n_actions)
        mask_stats = {
            "mask_steps": float(mask_steps),
            "avg_valid_per_step": float(avg_valid_per_step),
            "valid_ratio": float(valid_ratio),
        }

    return traj, ep_stats, mask_stats


def train_nasim_papd() -> None:
    steps_per_iter = 4096

    # 控制台交互: 询问最大迭代数、checkpoint 间隔以及算法模式
    try:
        max_iter_str = input("请输入要运行的最大迭代次数(默认 200): ").strip()
    except EOFError:
        max_iter_str = ""
    if max_iter_str:
        try:
            total_iters = max(1, int(max_iter_str))
        except ValueError:
            print("[NASim] 无法解析输入的迭代次数，使用默认 200")
            total_iters = 200
    else:
        total_iters = 200

    try:
        ckpt_str = input(
            "每隔多少个迭代保存一次模型 checkpoint？(0 或空表示不保存，默认 0): "
        ).strip()
    except EOFError:
        ckpt_str = ""
    if ckpt_str:
        try:
            ckpt_interval = max(0, int(ckpt_str))
        except ValueError:
            print("[NASim] 无法解析 checkpoint 间隔，使用 0 (不保存)")
            ckpt_interval = 0
    else:
        ckpt_interval = 0

    # 选择算法模式: 1 = 纯 PPO (无代价约束), 2 = PAPD (默认), 3 = PPO-Lagrangian
    try:
        mode_str = input("请选择算法模式 [1=纯 PPO, 2=PAPD, 3=PPO-Lagrangian] (默认 2): ").strip()
    except EOFError:
        mode_str = ""
    if mode_str == "1":
        use_constraint = False
        algo_name = "PPO"
        print("[NASim] 使用纯 PPO 模式 (不在策略损失中加入 cost 约束)")
    elif mode_str == "3":
        use_constraint = True
        algo_name = "PPO-Lagrangian"
        print("[NASim] 使用 PPO-Lagrangian 模式 (固定lr + 简单梯度上升lambda)")
    else:
        use_constraint = True
        algo_name = "PAPD"
        print("[NASim] 使用 PAPD 模式 (自适应lr + PID lambda)")

    # 选择环境模式: 1 = 多路径攻击环境, 2 = 标准环境 (默认多路径)
    try:
        env_str = input("请选择环境模式 [1=多路径攻击, 2=标准环境] (默认 1): ").strip()
    except EOFError:
        env_str = ""
    if env_str == "2":
        enable_multipath = False
        print("[NASim] 使用标准环境")
    else:
        enable_multipath = True
        print("[NASim] 使用多路径攻击环境")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 为了保持网络结构固定，使用固定的 host / service 规模做场景随机化
    # 注意：若 host 数变化，obs_dim 会变，网络就无法复用，所以这里固定 host 数
    fixed_hosts = 8
    min_hosts = fixed_hosts
    max_hosts = fixed_hosts
    num_services = 3
    step_limit = 200

    agent: PAPDAgent | None = None
    printed_model_info = False
    recent_selection_records: List[Dict[str, float]] = []
    best_success_record: Dict[str, float] | None = None
    best_risk_record: Dict[str, float] | None = None
    selection_window = 5

    # 工程根目录
    project_root = os.path.dirname(os.path.abspath(__file__))

    # 算法对应的 checkpoint 目录和日志文件名
    if algo_name == "PPO":
        ckpt_subdir = "checkpoints_ppo"
        log_filename = "train_stats_ppo.csv"
    elif algo_name == "PPO-Lagrangian":
        ckpt_subdir = "checkpoints_ppo_lagrangian"
        log_filename = "train_stats_ppo_lagrangian.csv"
    else:  # PAPD
        ckpt_subdir = "checkpoints_papd"
        log_filename = "train_stats_papd.csv"

    ckpt_dir = os.path.join(project_root, ckpt_subdir)
    if ckpt_interval > 0:
        os.makedirs(ckpt_dir, exist_ok=True)

    # 训练过程指标日志: 不同模式分别写入独立的 CSV 文件
    log_dir = os.path.join(project_root, "train_logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, log_filename)
    if not os.path.exists(log_path):
        try:
            with open(log_path, "w", encoding="utf-8") as f:
                f.write(
                    "iter,run_idx,iter_tag,mean_rew,mean_cost,J_cost,J_reward,lambda,avg_steps,success_ratio,avg_first_step,direct_ratio,stealth_ratio,multistep_ratio\n"
                )
        except Exception:
            pass

    for it in range(1, total_iters + 1):
        # 每个 iteration 重建一个随机 NASim 环境，实现 per-iteration Domain Randomization
        # 使用确定性的 per-iteration 随机种子, 便于在 PPO 与 PAPD 训练 run 之间逐迭代对齐比较
        env_seed = ENV_BASE_SEED + (it - 1)
        base_env = make_random_nasim_env(
            min_hosts=min_hosts,
            max_hosts=max_hosts,
            num_services=num_services,
            step_limit=step_limit,
            seed=env_seed,
        )

        # 多路径环境包装
        if enable_multipath:
            from enhanced_mdp_env import MultiPathNasimEnv
            env = MultiPathNasimEnv(base_env, enable_multi_path=True)
            print(f"[NASim-{algo_name}] 多路径环境: 原始动作={len(env.original_actions)}, 扩展动作={len(env.extended_actions)}")
        else:
            env = base_env

        obs0, info0 = env.reset()
        obs_dim = int(obs0.size)
        n_actions = env.action_space.n

        # 首次迭代时，根据观测维度和动作数初始化 PAPD agent
        # 使用固定的最大动作空间以避免动作越界问题，但在采样时动态限制
        max_n_actions = 150  # 设置一个足够大的动作空间上限
        if agent is None:
            print(f"[NASim-{algo_name}] 初始化智能体: obs_dim={obs_dim}, n_actions={max_n_actions} (当前环境={n_actions})")

            if algo_name == "PPO-Lagrangian":
                # PPO-Lagrangian: 固定学习率 + 简单梯度上升lambda
                cfg = PPOLagrangianConfig(
                    obs_dim=obs_dim,
                    n_actions=max_n_actions,
                    device=device,
                    gamma=0.99,
                    lam=0.95,
                    clip_ratio=0.2,
                    actor_lr=3e-4,  # 固定学习率
                    critic_lr=1e-3,
                    entropy_coef=0.01,
                    cost_limit=0.50,  # 与 PAPD 对应调整
                    cost_weight=42.0,
                    value_coef=0.5,
                    use_constraint=use_constraint,
                    # PPO-Lagrangian: 简单梯度上升更新lambda
                    lambda_lr=0.002,  # 稍微提高 lambda 学习率（对应 PAPD 的 PID 调整）
                    lambda_init=0.0,
                )
                agent = PPOLagrangianAgent(cfg)
            else:
                # PAPD 或 PPO
                cfg = PAPDConfig(
                    obs_dim=obs_dim,
                    n_actions=max_n_actions,
                    device=device,
                    gamma=0.99,
                    lam=0.95,
                    clip_ratio=0.2,
                    actor_lr=3e-4,
                    critic_lr=1e-3,
                    entropy_coef=0.01,
                    cost_limit=0.50,  # 方案一：平衡型调整
                    cost_weight=42.0,
                    value_coef=0.5,
                    use_constraint=use_constraint,
                    # PAPD InvLin hyperparameters
                    use_invlin=True,
                    use_invqua=False,
                    invlin_H1=5e-4,
                    invlin_H2=4.0,
                    # PID-Lagrangian gains - 方案一：平衡型
                    pid_Kp=0.12,   # 从 0.08 提高到 0.12
                    pid_Ki=0.006,  # 从 0.003 提高到 0.006
                    pid_Kd=0.04,    # 从 0.03 提高到 0.04
                )
                agent = PAPDAgent(cfg)

        # 环境拓扑简要信息（每个 iteration 都不同）
        topo = info0.get("topology", {})
        num_subnets = topo.get("num_subnets", None)
        num_hosts = topo.get("num_hosts", None)
        subnet_hosts = topo.get("subnet_hosts", {})
        goal_hosts = topo.get("goal_hosts", set())
        goal_subnets = topo.get("goal_subnets", set())

        # 初始已控制/可达主机（从底层 state 推断）
        init_compromised: list[tuple[int, int]] = []
        init_reachable: list[tuple[int, int]] = []
        final_goal_subnets = set(goal_subnets)
        final_goal_hosts = set(goal_hosts)
        base_env = get_base_env(env)
        public_subnets: list[int] = []
        internal_subnets: list[int] = []
        if base_env is not None:
            state = getattr(base_env, "current_state", None)
            network = getattr(base_env, "network", None)
            if state is not None and network is not None:
                # 计算每个子网距离公网的"深度"，用于选出最深的目标子网
                try:
                    depths = network.get_subnet_depths()  # 数组: 每个子网到公网的最小跳数
                except Exception:
                    depths = None

                if depths is not None and goal_subnets:
                    # 在所有目标子网中，选出 depth 最大的子网作为"最终目标子网"
                    max_depth = max(float(depths[s]) for s in goal_subnets)
                    final_goal_subnets = {s for s in goal_subnets if float(depths[s]) == max_depth}
                    final_goal_hosts = {(s, h) for (s, h) in goal_hosts if s in final_goal_subnets}

                # 按 NASim 的定义区分公网/内部子网
                for s_id in range(network.get_number_of_subnets()):
                    try:
                        if network.subnet_public(s_id):
                            public_subnets.append(s_id)
                        else:
                            internal_subnets.append(s_id)
                    except Exception:
                        continue

                for addr in network.address_space:
                    try:
                        if state.host_compromised(addr):
                            init_compromised.append(tuple(map(int, addr)))
                        if state.host_reachable(addr):
                            init_reachable.append(tuple(map(int, addr)))
                    except Exception:
                        continue

        # 模型规模信息只在第一次打印
        if not printed_model_info:
            if enable_multipath:
                original_actions = len(env.original_actions) if hasattr(env, 'original_actions') else n_actions
                print(f"[NASim-{algo_name}] 观测维度={obs_dim}, 动作数={n_actions} (原始={original_actions}, 扩展比例={n_actions/original_actions:.2f}x)")
            else:
                print(f"[NASim-{algo_name}] 观测维度={obs_dim}, 动作数={n_actions}")
            printed_model_info = True

        # 起步主机展示: 若不存在初始已控制主机, 则用初始可达主机作为起步位置
        if init_compromised:
            start_hosts_init = sorted(init_compromised)
        else:
            start_hosts_init = sorted(init_reachable)

        # 首轮打印一次完整场景信息，后续只用精简摘要
        if it == 1:
            print(f"[NASim-{algo_name}] 场景(迭代={it:3d}): "
                  f"子网数={num_subnets}, 主机总数={num_hosts}, "
                  f"各子网主机={subnet_hosts}, 敏感主机={sorted(goal_hosts)}")
            print(f"[NASim-{algo_name}] 子网角色: "
                  f"公网子网={sorted(public_subnets)}, 内部子网={sorted(internal_subnets)}, "
                  f"目标子网={sorted(goal_subnets)}, 最终目标子网={sorted(final_goal_subnets)}")
            print(f"[NASim-{algo_name}] 终点主机: "
                  f"最终目标敏感主机={sorted(final_goal_hosts)}")
            print(f"[NASim-{algo_name}] 初始主机: "
                  f"起步主机={start_hosts_init}")

        # 远端目标子网判定: 若最终目标子网全部位于 {4,5}, 则在该场景上连续运行多次
        far_goal_subnets = {4, 5}
        is_far_goal = bool(final_goal_subnets) and all(
            (s in far_goal_subnets) for s in final_goal_subnets
        )
        repeat_runs = 3 if is_far_goal else 1

        # 场景摘要在循环外先算好，每次 run 复用
        sens_count = len(goal_hosts)
        topo_sig = None
        adj = topo.get("subnet_adjacency", None)
        if adj is not None:
            try:
                topo_sig = int(np.asarray(adj).sum())
            except Exception:
                topo_sig = None

        sorted_final = sorted(final_goal_hosts)
        final_brief = ",".join(f"{s}-{h}" for (s, h) in sorted_final) or "-"
        start_brief = ",".join(f"{s}-{h}" for (s, h) in start_hosts_init) or "-"
        scenario_brief = (
            f"场景: 子网={num_subnets}, 敏感={sens_count}, "
            f"终点候选={final_brief}, 起步={start_brief}"
        )
        if topo_sig is not None:
            scenario_brief += f", sig={topo_sig}"

        # ========== 自适应 Cost Limit ==========
        # 根据场景难度动态调整 cost_limit
        # 方案一：基于目标子网深度的自适应限制
        if use_constraint and base_env is not None:
            network = getattr(base_env, "network", None)
            if network is not None:
                try:
                    depths = network.get_subnet_depths()
                    if depths is not None and final_goal_subnets:
                        # 计算最终目标子网的最大深度
                        max_goal_depth = max(float(depths[s]) for s in final_goal_subnets)
                        # 根据目标深度自适应设置更严格的 cost_limit
                        adaptive_limit = get_adaptive_cost_limit(max_goal_depth)
                        agent.set_cost_limit(adaptive_limit)
                except Exception:
                    pass
        # =======================================

        for run_idx in range(1, repeat_runs + 1):
            # 在当前随机场景上收集轨迹并训练
            assert agent is not None
            traj, ep_stats, mask_stats = collect_trajectory(
                env, agent, steps_per_iter, final_goal_subnets
            )

            stats = agent.update(traj)

            mean_rew = float(traj["rew"].mean()) if traj["rew"].size > 0 else 0.0
            mean_cost = float(traj["cost"].mean()) if traj["cost"].size > 0 else 0.0

            # 日志: 迭代级别（简洁 + 场景精简摘要）
            steps = traj["obs"].shape[0]
            eta_actor = stats.get("eta_actor", 0.0)

            # 若为远端目标子网, 在迭代号后追加 run 索引以区分同一场景下的多次运行
            if repeat_runs > 1:
                iter_tag = f"{it:3d}-{run_idx}"
            else:
                iter_tag = f"{it:3d}"

            print(
                f"[NASim-{algo_name}] 迭代={iter_tag} | {scenario_brief} | 采样步数={steps:4d} | "
                f"平均奖励={mean_rew:6.3f} | 平均检测cost={mean_cost:4.3f} | "
                f"λ={stats['lambda']:.3f} | η={eta_actor:.4f} | Jc={stats['J_cost']:.2f} | Jr={stats['J_reward']:.2f} | limit={stats.get('cost_limit', 'N/A')}"
            )

            # 动作掩码统计: 观察每步平均有多少动作可用, 掩掉了多少
            if mask_stats:
                print(
                    f"    [动作掩码] 采样步数={int(mask_stats['mask_steps'])}, "
                    f"平均可用动作数={mask_stats['avg_valid_per_step']:.1f}, "
                    f"有效动作比例={mask_stats['valid_ratio']:.2f}"
                )

            # 路径摘要
            avg_steps = 0.0
            strict_succ_ratio = 0.0
            avg_first_step = 0.0
            direct_ratio = 0.0
            stealth_ratio = 0.0
            multistep_ratio = 0.0
            standard_ratio = 0.0
            if ep_stats:
                num_ep = len(ep_stats)
                avg_steps = sum(e["steps"] for e in ep_stats) / num_ep
                avg_ep_rew = sum(e["reward"] for e in ep_stats) / num_ep
                strict_succ_eps = sum(1 for e in ep_stats if e.get("strict_success", False))
                strict_succ_ratio = strict_succ_eps / num_ep

                # 统计成功 episode 中首次到达终点的平均步数（没有成功则为空）
                succ_eps = [
                    e for e in ep_stats if e.get("strict_success", False) and e.get("path_events")
                ]
                if succ_eps:
                    first_steps = [e["path_events"][0][0] for e in succ_eps]
                    avg_first_step = sum(first_steps) / len(first_steps)
                else:
                    avg_first_step = 0.0

                # 成功比例用明显的终端友好标记包裹，方便快速识别
                succ_str = f">>> 成功比例={strict_succ_ratio:.2f} <<<"
                print(
                    f"    [回合统计] 回合数={num_ep}, 平均步数={avg_steps:.1f}, "
                    f"平均整局奖励={avg_ep_rew:.1f}, {succ_str}, "
                    f"成功首到终点平均步数={avg_first_step:.1f}"
                )

                # 攻击方式统计: 汇总所有episode的攻击方式使用情况
                if enable_multipath:
                    total_methods = {"direct": 0, "stealth": 0, "multistep": 0, "standard": 0}
                    for ep in ep_stats:
                        methods = ep.get("attack_methods", {})
                        for method, count in methods.items():
                            if method in total_methods:
                                total_methods[method] += count

                    total_attacks = sum(total_methods.values())
                    if total_attacks > 0:
                        direct_ratio = total_methods["direct"] / total_attacks
                        stealth_ratio = total_methods["stealth"] / total_attacks
                        multistep_ratio = total_methods["multistep"] / total_attacks
                        standard_ratio = total_methods.get("standard", 0) / total_attacks
                        print(
                            f"    [攻击方式] 直接={direct_ratio:.2%}, 隐蔽={stealth_ratio:.2%}, 多步={multistep_ratio:.2%}, 标准={standard_ratio:.2%}"
                        )

                # 输出一条成功路径示例：起始主机、攻破的终点主机、ROOT 主机数、首次到达终点的步数和本回合总奖励
                success_eps = [
                    e for e in ep_stats if e.get("strict_success", False) and e.get("path_events")
                ]
                if success_eps:
                    # 选择"首次到达终点步数"最小的那条路径作为示例
                    def first_step_of(ep: Dict[str, Any]) -> int:
                        events = ep.get("path_events", [])
                        return events[0][0] if events else 10**9

                    ep0 = min(success_eps, key=first_step_of)
                    path_events = ep0["path_events"]
                    first_step = path_events[0][0] if path_events else None
                    goal_hosts_hit = [ev[1] for ev in path_events]
                    # 起始主机展示: 优先使用初始已控制主机, 若无则用初始可达主机作为"起步主机"近似
                    start_hosts_display = (
                        sorted(init_compromised) if init_compromised else sorted(init_reachable)
                    )
                    print(
                        f"    [成功路径示例] 起始主机={start_hosts_display}, "
                        f"终点主机={goal_hosts_hit}, ROOT主机数={ep0['root_hosts_total']}, "
                        f"首次到达终点步数={first_step}, 本回合总奖励={ep0['reward']:.1f}"
                    )

                # 将本次迭代/运行的关键统计指标追加写入日志文件，便于事后对比 PPO 与 PAPD 的收敛过程
                try:
                    with open(log_path, "a", encoding="utf-8") as f:
                        run_index = run_idx if repeat_runs > 1 else 1

                        f.write(
                            f"{it},{run_index},{iter_tag},{mean_rew:.6f},{mean_cost:.6f},"
                            f"{stats['J_cost']:.6f},{stats['J_reward']:.6f},{stats['lambda']:.6f},"
                            f"{avg_steps:.6f},{strict_succ_ratio:.6f},{avg_first_step:.6f},"
                            f"{direct_ratio:.6f},{stealth_ratio:.6f},{multistep_ratio:.6f}\n"
                        )
                except Exception:
                    pass

                if ckpt_interval > 0:
                    assert agent is not None
                    risk_proxy = build_risk_proxy(
                        mean_cost=mean_cost,
                        direct_ratio=direct_ratio,
                        standard_ratio=standard_ratio,
                    )
                    recent_selection_records.append(
                        {
                            "iter": float(it),
                            "success_rate": float(strict_succ_ratio),
                            "risk_proxy": float(risk_proxy),
                            "avg_steps": float(avg_steps),
                            "mean_cost": float(mean_cost),
                            "mean_rew": float(mean_rew),
                        }
                    )
                    if len(recent_selection_records) > selection_window:
                        recent_selection_records.pop(0)

                    candidate = summarize_recent_records(recent_selection_records)
                    candidate["iter"] = float(it)

                    if should_update_best_success(candidate, best_success_record):
                        best_success_record = dict(candidate)
                        best_success_path = os.path.join(ckpt_dir, "best_success.pt")
                        try:
                            torch.save(
                                _build_checkpoint(
                                    agent,
                                    selection_metrics=dict(candidate),
                                    best_kind="best_success",
                                    algo_name=algo_name,
                                ),
                                best_success_path,
                            )
                            print(
                                f"[NASim-{algo_name}] 已更新 best_success: iter={it}, "
                                f"succ={candidate['success_rate']:.2f}, risk={candidate['risk_proxy']:.3f}, "
                                f"steps={candidate['avg_steps']:.1f}"
                            )
                        except Exception as e:
                            print(f"[NASim-{algo_name}] 保存 best_success 失败: {e}")

                    best_success_rate = best_success_record["success_rate"] if best_success_record is not None else candidate["success_rate"]
                    success_floor = risk_success_floor(best_success_rate)
                    if should_update_best_risk(candidate, best_risk_record, success_floor):
                        best_risk_record = dict(candidate)
                        best_risk_path = os.path.join(ckpt_dir, "best_risk.pt")
                        try:
                            torch.save(
                                _build_checkpoint(
                                    agent,
                                    selection_metrics={**candidate, "success_floor": float(success_floor)},
                                    best_kind="best_risk",
                                    algo_name=algo_name,
                                ),
                                best_risk_path,
                            )
                            print(
                                f"[NASim-{algo_name}] 已更新 best_risk: iter={it}, "
                                f"succ={candidate['success_rate']:.2f}, risk={candidate['risk_proxy']:.3f}, "
                                f"floor={success_floor:.2f}"
                            )
                        except Exception as e:
                            print(f"[NASim-{algo_name}] 保存 best_risk 失败: {e}")

        # 在指定迭代间隔保存模型 checkpoint
        if ckpt_interval > 0 and (it % ckpt_interval == 0):
            assert agent is not None
            # 根据算法类型使用不同的命名
            if algo_name == "PPO-Lagrangian":
                ckpt_filename = f"ppol_iter_{it:05d}.pt"
            elif algo_name == "PPO":
                ckpt_filename = f"ppo_iter_{it:05d}.pt"
            else:
                ckpt_filename = f"papd_iter_{it:05d}.pt"
            ckpt_path = os.path.join(ckpt_dir, ckpt_filename)
            ckpt = _build_checkpoint(agent, algo_name=algo_name)
            try:
                torch.save(ckpt, ckpt_path)
                print(f"[NASim-{algo_name}] 已保存 checkpoint: {ckpt_path}")
            except Exception as e:
                print(f"[NASim-{algo_name}] 保存 checkpoint 失败: {e}")

if __name__ == "__main__":
    train_nasim_papd()

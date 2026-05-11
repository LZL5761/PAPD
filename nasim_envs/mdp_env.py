from __future__ import annotations

"""NASim 基础 MDP 环境封装（给后续 PAPD / PPO 用）。

- 随机生成场景，主机数量在 [min_hosts, max_hosts] 范围内浮动（约 15 台）。
- fully_obs=True → MDP（全可观测）。
- flat_actions=True → Discrete(n_actions)。
- flat_obs=True → 1D 观测向量。

reward 约定：
- reward: 直接使用 NASimEnv 的原始 reward（value - action.cost）。

约束用的 cost（例如“被检测风险”）不在本模块中计算，而是在训练脚本
中基于 NASim 的 info / 动作类型自行构造（如 c_detect_t）。这样环境层
保持干净，约束含义由算法层定义。
"""

from typing import Any, Dict, Tuple, Set

import random

import gymnasium as gym
import numpy as np

import nasim
from nasim.envs.environment import NASimEnv
from nasim.envs.action import PrivilegeEscalation
from nasim.envs.utils import AccessLevel


def _build_obs_space(target_obs_dim: int) -> gym.spaces.Box:
    return gym.spaces.Box(
        low=-np.inf,
        high=np.inf,
        shape=(int(target_obs_dim),),
        dtype=np.float32,
    )


def _pad_or_truncate_obs(obs: np.ndarray, target_obs_dim: int) -> np.ndarray:
    obs = np.asarray(obs, dtype=np.float32).reshape(-1)
    target_obs_dim = int(target_obs_dim)
    if obs.size == target_obs_dim:
        return obs.astype(np.float32, copy=False)
    if obs.size > target_obs_dim:
        return obs[:target_obs_dim].astype(np.float32, copy=False)
    padded = np.zeros(target_obs_dim, dtype=np.float32)
    padded[: obs.size] = obs
    return padded


def infer_mdp_target_obs_dim(
    *,
    max_hosts: int = 10,
    num_services: int = 3,
    step_limit: int = 200,
) -> int:
    """Infer a fixed flat observation size for variable-host MDP scenes."""
    probe_env = nasim.generate(
        num_hosts=int(max_hosts),
        num_services=int(num_services),
        fully_obs=True,
        flat_actions=True,
        flat_obs=True,
        step_limit=int(step_limit),
        seed=12345,
        random_goal=True,
        exploit_probs=0.9,
        privesc_probs=1.0,
        uniform=False,
        alpha_H=2.0,
        alpha_V=2.0,
        lambda_V=1.5,
        restrictiveness=5,
    )
    return int(np.asarray(probe_env.reset()[0]).size)


class NasimPAPDEnv(gym.Env):
    """对 NASimEnv 的薄封装。

    接口适配为：

        reset() -> (obs: np.ndarray, info: dict)
        step(a: int) -> (obs: np.ndarray, reward: float, done: bool, info: dict)

    - 观测空间 / 动作空间 与底层 NASimEnv 完全一致。
    - reward = NASimEnv 的 reward（value - action.cost）。
    - cost 通道（例如检测 cost）不在本封装中返回，而是在训练脚本中基于
      info / 动作类型额外构造。
    """

    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(self, base_env: NASimEnv, target_obs_dim: int | None = None):
        super().__init__()
        self.base_env = base_env
        self.target_obs_dim = int(target_obs_dim or base_env.observation_space.shape[0])

        self.observation_space = _build_obs_space(self.target_obs_dim)
        self.action_space = base_env.action_space

        # 解析并缓存场景拓扑与目标主机信息，方便后续算法使用
        self._topology_info = _extract_topology_info(base_env)

    # -------- Gym 接口 --------

    def reset(
        self, *, seed: int | None = None, options: Dict[str, Any] | None = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        obs, info = self.base_env.reset(seed=seed, options=options)
        obs = _pad_or_truncate_obs(obs, self.target_obs_dim)

        # 在 info 中放入拓扑和目标主机信息
        info = dict(info or {})
        info.setdefault("topology", self._topology_info)
        info.setdefault("goal_hosts", self._topology_info["goal_hosts"])
        info.setdefault("goal_subnets", self._topology_info["goal_subnets"])

        return obs, info

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """执行一步，并返回 (obs, reward, done, info)。"""

        obs, reward, done_goal, done_step_limit, info = self.base_env.step(action)
        obs = _pad_or_truncate_obs(obs, self.target_obs_dim)

        # 总 done: 目标达成 或 达到步数上限
        done = bool(done_goal or done_step_limit)

        info = dict(info or {})
        info["raw_reward_env"] = float(reward)
        info["done_by_goal"] = bool(done_goal)
        info["done_by_step_limit"] = bool(done_step_limit)

        # 一并提供拓扑/目标信息，方便上层严格定义终点
        info.setdefault("topology", self._topology_info)
        info.setdefault("goal_hosts", self._topology_info["goal_hosts"])
        info.setdefault("goal_subnets", self._topology_info["goal_subnets"])

        return obs, float(reward), done, info

    # -------- 可选接口 --------

    def get_topology(self) -> Dict[str, Any]:
        """返回缓存的拓扑摘要信息（拷贝一份，避免外部修改内部状态）。"""
        return dict(self._topology_info)

    def render(self, mode: str = "human"):
        return self.base_env.render_obs(mode=mode)

    def close(self):
        self.base_env.close()

    def get_action_mask(self) -> np.ndarray:
        """返回一个形如 (n_actions,) 的 0/1 向量, 指示当前状态下推荐的可选动作。

        保守规则:
        - 先调用底层 NASimEnv.get_action_mask(), 至少保证目标 host 已被发现;
        - 在此基础上, 仅进一步屏蔽: 针对已 ROOT 主机的提权动作 (PrivilegeEscalation)。

        这样尽量避免错杀潜在关键的进攻动作, 只去除最明显无意义的重复提权。
        """

        base_env = self.base_env

        # 1) 先使用 NASim 自带的 action mask (基于 host_discovered)
        try:
            mask = base_env.get_action_mask().astype(bool)
        except Exception:
            # 某些 NASim 版本的 get_action_mask 会访问不存在的
            # network.host_discovered。这里按 POMDP 的 safe mask 逻辑，
            # 从 current_state.host_discovered(target) 重建动作掩码。
            action_space = getattr(base_env, "action_space", None)
            state = getattr(base_env, "current_state", None)
            n_actions = int(getattr(self.action_space, "n", 0))
            if action_space is None or state is None or not hasattr(action_space, "get_action"):
                mask = np.ones(n_actions, dtype=bool)
            else:
                mask = np.zeros(n_actions, dtype=bool)
                for a_idx in range(n_actions):
                    try:
                        action = action_space.get_action(a_idx)
                        target = getattr(action, "target", None)
                        if target is None:
                            mask[a_idx] = True
                            continue
                        if bool(state.host_discovered(target)):
                            mask[a_idx] = True
                    except Exception:
                        mask[a_idx] = True

        state = getattr(base_env, "current_state", None)
        if state is None:
            return mask.astype(np.int64)

        # 2) 在已发现 host 的前提下, 仅屏蔽已 ROOT 主机上的提权动作
        for a_idx in range(self.action_space.n):
            if not mask[a_idx]:
                continue
            try:
                action = base_env.action_space.get_action(a_idx)
                addr = tuple(action.target)

                # 已 ROOT 主机上的提权动作: 一般没有意义
                if isinstance(action, PrivilegeEscalation) and state.host_has_access(
                    addr, AccessLevel.ROOT
                ):
                    mask[a_idx] = False
            except Exception:
                continue

        return mask.astype(np.int64)


# ---------------------------------------------------------------------
# 工厂函数: 随机场景 + MDP 封装
# ---------------------------------------------------------------------


def make_random_nasim_env(
    min_hosts: int = 8,
    max_hosts: int = 10,
    num_services: int = 3,
    step_limit: int = 200,
    seed: int | None = None,
    target_obs_dim: int | None = None,
) -> NasimPAPDEnv:
    """创建一个随机 NASim MDP 环境，用于 PAPD / PPO 训练。

    - host 数: 在 [min_hosts, max_hosts] 范围内均匀采样。
    - 服务数: 固定为 num_services。
    - fully_obs=True  : MDP 模式（全可观测）。
    - flat_actions=True: 动作空间为 Discrete(n_actions)。
    - flat_obs=True   : 观测为 1D 向量。
    """
    assert min_hosts >= 3 and max_hosts >= min_hosts

    # 当 seed 为 None 时，每次调用都从全局 RNG 采样，从而得到不同的 host 数和场景种子
    if seed is None:
        num_hosts = random.randint(min_hosts, max_hosts)
        scenario_seed = random.randint(0, 2**31 - 1)
    else:
        rng = random.Random(seed)
        num_hosts = rng.randint(min_hosts, max_hosts)
        scenario_seed = seed

    # 为了在固定 host / service 规模下增加场景多样性，这里对 NASim 生成器的一些
    # 关键参数做随机化：
    # - random_goal=True: 第二个敏感主机在 USER 子网中随机选择
    # - exploit_probs / privesc_probs: 利用/提权成功率整体偏高，波动减小
    # - uniform=False + alpha_H/alpha_V/lambda_V: 控制主机配置相关性与平均开放服务数
    # - restrictiveness: 防火墙限制程度，数值越大越宽松
    gen_params = {}
    gen_params["random_goal"] = True

    # 利用 / 提权成功率: 再放松一些 → 整体偏高且更稳定
    # - exploit_probs=0.9: 所有利用的成功率都接近 0.9
    # - privesc_probs=1.0: 提权动作基本确定成功，避免 ROOT 过于顽固
    gen_params["exploit_probs"] = 0.9
    gen_params["privesc_probs"] = 1.0

    gen_params["uniform"] = False
    # alpha_H / alpha_V: 固定在中等值，减少场景间差异但仍保留相关性
    gen_params["alpha_H"] = 2.0
    gen_params["alpha_V"] = 2.0
    # lambda_V: 平均开放的服务/进程数略增 (1.0~2.0)，增加攻击面、稍微放松难度
    gen_params["lambda_V"] = random.uniform(1.0, 2.0)

    # 防火墙 restrictiveness: 再略微放松 (原 [4,5]) → [5,6]
    # 仍保持一定随机性，但跨 zone 可通过的服务数整体更多，对深子网更友好。
    gen_params["restrictiveness"] = random.randint(5, 6)

    base_env = nasim.generate(
        num_hosts=num_hosts,
        num_services=num_services,
        fully_obs=True,      # MDP
        flat_actions=True,   # Discrete
        flat_obs=True,       # 1D obs
        step_limit=step_limit,
        seed=scenario_seed,
        **gen_params,
    )

    # 这里 base_env 是 NASimGymEnv 或 NASimEnv，取决于 nasim 版本；
    # 我们只依赖其 gym 接口和 NASimEnv 的属性。
    assert isinstance(
        base_env, NASimEnv
    ), f"Expected NASimEnv, got {type(base_env)}"

    # 移除固定敏感主机 (2,0)，只保留随机目标主机，确保目标始终随机且唯一
    if (2, 0) in base_env.scenario.sensitive_hosts:
        del base_env.scenario.sensitive_hosts[(2, 0)]

    if target_obs_dim is None:
        target_obs_dim = infer_mdp_target_obs_dim(
            max_hosts=max(max_hosts, num_hosts),
            num_services=num_services,
            step_limit=step_limit,
        )

    return NasimPAPDEnv(base_env, target_obs_dim=target_obs_dim)


# ---------------------------------------------------------------------
# 拓扑与目标主机信息提取
# ---------------------------------------------------------------------


def _extract_topology_info(env: NASimEnv) -> Dict[str, Any]:
    """从 NASimEnv 中提取完整子网拓扑与敏感主机信息。

    使用 NASim 的 Network/Scenario 字段:
    - env.network.subnets: 每个子网的主机数量
    - env.network.topology: 子网邻接矩阵 (含 INTERNET 列)
    - env.network.sensitive_addresses: 一组 (subnet_id, host_id) 地址

    返回字典大致结构：
        {
            "num_subnets": int,
            "num_hosts": int,
            "subnet_hosts": Dict[int, List[int]],      # 每个子网内有哪些局部 host id
            "subnet_adjacency": np.ndarray,            # 子网邻接矩阵 (不含 INTERNET 列)
            "goal_hosts": Set[(subnet_id, host_id)],
            "goal_subnets": Set[int],
        }
    """
    net = env.network
    scenario = env.scenario

    # 子网与 host 数
    subnets = list(net.subnets)  # 每个元素是该子网内 host 数
    num_subnets = len(subnets)
    num_hosts = getattr(scenario, "num_hosts", None)
    if num_hosts is None:
        num_hosts = sum(int(n) for n in subnets)

    # 每个子网内的 host id 范围 (局部 id, 从 0 开始)
    subnet_hosts: Dict[int, list[int]] = {}
    for s_id, n_h in enumerate(subnets):
        subnet_hosts[s_id] = list(range(int(n_h)))

    # 子网邻接矩阵: 排除 INTERNET 列, 只保留子网之间连接
    topo_mat = np.asarray(net.topology, dtype=int)
    # topology 形状一般是 (num_subnets, num_subnets+1) 或 (num_subnets+1, num_subnets+1)
    # INTERNET = 0 列/行，真正子网从索引 1 开始
    if topo_mat.shape[0] == num_subnets + 1:
        # 去掉 INTERNET 行列
        topo_sub = topo_mat[1:, 1:]
    else:
        # 假设 topology 已经是 num_subnets x num_subnets
        topo_sub = topo_mat

    # 目标敏感主机: 使用 Network.sensitive_addresses，里面是 (subnet_id, host_id)
    goal_hosts: Set[Tuple[int, int]] = set()
    for addr in net.sensitive_addresses:
        try:
            s, h = int(addr[0]), int(addr[1])
            # 跳过固定敏感主机 (2,0)，只保留随机目标主机
            if (s, h) == (2, 0):
                continue
            goal_hosts.add((s, h))
        except Exception:
            continue

    goal_subnets: Set[int] = {s for (s, _) in goal_hosts}

    topo: Dict[str, Any] = {
        "num_subnets": int(num_subnets),
        "num_hosts": int(num_hosts),
        "subnet_hosts": subnet_hosts,
        "subnet_adjacency": topo_sub,
        "goal_hosts": goal_hosts,
        "goal_subnets": goal_subnets,
    }

    return topo

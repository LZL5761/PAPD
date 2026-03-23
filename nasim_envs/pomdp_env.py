from __future__ import annotations

"""POMDP 环境封装 - 支持信念状态估计。

Key ideas:
- 内部维护观测历史缓冲区
- 提供 get_belief() 接口
- 支持与信念估计器联动

注意：NASim 原生支持 fully_obs=False，即部分可观测模式。
本模块在基础上增加信念历史管理功能。
"""

from collections import deque
from typing import Any, Deque, Dict, Tuple

import random

import gymnasium as gym
import numpy as np

import nasim
from nasim.envs.environment import NASimEnv


class POMDPNasimEnv(gym.Env):
    """POMDP 封装的 NASim 环境。

    与 NasimPAPDEnv (MDP) 的区别：
    - fully_obs=False: 只观测到与动作直接相关的host信息
    - 维护观测历史缓冲区，供信念估计器使用
    - 提供 get_belief() 接口（需要配合信念估计器）

    接口：
        reset() -> (obs, info)
        step(a) -> (obs, reward, done, info)
        get_obs_history(window_size) -> np.ndarray
    """

    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(
        self,
        base_env: NASimEnv,
        history_window: int = 16,
    ):
        super().__init__()
        self.base_env = base_env
        self.history_window = history_window

        # 观测历史缓冲区：存储 (obs, action, reward, done)
        self.obs_history: Deque[np.ndarray] = deque(maxlen=history_window)
        self.action_history: Deque[int] = deque(maxlen=history_window)
        self.reward_history: Deque[float] = deque(maxlen=history_window)

        self.observation_space = base_env.observation_space
        self.action_space = base_env.action_space

        # 拓扑信息
        self._topology_info = _extract_topology_info(base_env)

        # 步数计数
        self._step_count = 0

        print(
            f"[POMDPNasimEnv] initialized:"
            f" history_window={history_window},"
            f" obs_shape={self.observation_space.shape}"
        )

    def _zero_obs(self) -> np.ndarray:
        return np.zeros(self.observation_space.shape, dtype=np.float32)

    def reset(
        self, *, seed: int | None = None, options: Dict[str, Any] | None = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """重置环境，清空历史缓冲区."""
        obs, info = self.base_env.reset(seed=seed, options=options)
        obs = np.asarray(obs, dtype=np.float32)

        # 清空历史
        self.obs_history.clear()
        self.action_history.clear()
        self.reward_history.clear()
        self._step_count = 0

        # 填充初始观测（用零填充历史）
        for _ in range(self.history_window):
            self.obs_history.append(self._zero_obs())

        info = dict(info or {})
        info.setdefault("topology", self._topology_info)
        info.setdefault("goal_hosts", self._topology_info["goal_hosts"])
        info.setdefault("goal_subnets", self._topology_info["goal_subnets"])

        return obs, info

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """执行一步，记录历史."""
        obs, reward, done_goal, done_step_limit, info = self.base_env.step(action)
        obs = np.asarray(obs, dtype=np.float32)

        done = bool(done_goal or done_step_limit)
        self._step_count += 1

        # 记录历史（去掉最旧的）
        # 当前 obs 入队前，先把当前 obs 加上（用于信念更新）
        if len(self.obs_history) >= self.history_window:
            self.obs_history.popleft()
        self.obs_history.append(obs)

        if len(self.action_history) >= self.history_window:
            self.action_history.popleft()
        self.action_history.append(action)

        if len(self.reward_history) >= self.history_window:
            self.reward_history.popleft()
        self.reward_history.append(reward)

        info = dict(info or {})
        info["raw_reward_env"] = float(reward)
        info["done_by_goal"] = bool(done_goal)
        info["done_by_step_limit"] = bool(done_step_limit)
        info["step_count"] = self._step_count

        info.setdefault("topology", self._topology_info)
        info.setdefault("goal_hosts", self._topology_info["goal_hosts"])
        info.setdefault("goal_subnets", self._topology_info["goal_subnets"])

        return obs, float(reward), done, info

    def get_obs_history(self, window_size: int | None = None) -> np.ndarray:
        """获取观测历史.

        Args:
            window_size: 返回的历史窗口大小。None 时返回全部历史。

        Returns:
            np.ndarray: shape = (window_size, obs_dim)
        """
        if window_size is None:
            window_size = self.history_window

        # 取最近的 window_size 个观测
        obs_list = list(self.obs_history)
        if len(obs_list) < window_size:
            # 前面用零填充
            padding = [self._zero_obs() for _ in range(window_size - len(obs_list))]
            obs_list = padding + obs_list

        return np.array(obs_list[-window_size:], dtype=np.float32)

    def get_action_history(self, window_size: int | None = None) -> np.ndarray:
        """获取动作历史."""
        if window_size is None:
            window_size = self.history_window

        action_list = list(self.action_history)
        if len(action_list) < window_size:
            padding = [0] * (window_size - len(action_list))
            action_list = padding + action_list

        return np.array(action_list[-window_size:], dtype=np.int64)

    def get_full_history(self, window_size: int | None = None) -> Dict[str, np.ndarray]:
        """获取完整历史（观测+动作+奖励）供信念估计器使用."""
        if window_size is None:
            window_size = self.history_window

        return {
            "obs": self.get_obs_history(window_size),
            "actions": self.get_action_history(window_size),
            "rewards": self._pad_rewards(window_size),
        }

    def _pad_rewards(self, window_size: int) -> np.ndarray:
        """填充奖励历史."""
        reward_list = list(self.reward_history)
        if len(reward_list) < window_size:
            padding = [0.0] * (window_size - len(reward_list))
            reward_list = padding + reward_list
        return np.array(reward_list[-window_size:], dtype=np.float32)

    def get_topology(self) -> Dict[str, Any]:
        """返回拓扑信息."""
        return dict(self._topology_info)

    def render(self, mode: str = "human"):
        return self.base_env.render_obs(mode=mode)

    def close(self):
        self.base_env.close()

    def get_action_mask(self) -> np.ndarray:
        """返回动作掩码."""
        try:
            mask = self.base_env.get_action_mask().astype(bool)
        except Exception:
            mask = np.ones(self.action_space.n, dtype=bool)
        return mask.astype(np.int64)


def make_random_nasim_pomdp_env(
    min_hosts: int = 6,
    max_hosts: int = 10,
    num_hosts: int | None = None,  # 新增：固定主机数参数
    num_services: int = 3,
    step_limit: int = 200,
    history_window: int = 16,
    seed: int | None = None,
) -> POMDPNasimEnv:
    """创建一个随机 NASim POMDP 环境.

    与 make_random_nasim_env 的区别：
    - fully_obs=False: 部分可观测
    - 返回 POMDPNasimEnv 而非 NasimPAPDEnv

    Args:
        min_hosts: 最小主机数
        max_hosts: 最大主机数
        num_hosts: 固定主机数（优先级高于min/max）
        num_services: 服务数量
        step_limit: 最大步数
        history_window: 观测历史窗口大小
        seed: 随机种子

    Returns:
        POMDPNasimEnv 实例
    """
    assert min_hosts >= 3 and max_hosts >= min_hosts

    if seed is None:
        if num_hosts is not None:
            actual_hosts = num_hosts
        else:
            actual_hosts = random.randint(min_hosts, max_hosts)
        scenario_seed = random.randint(0, 2**31 - 1)
    else:
        rng = random.Random(seed)
        if num_hosts is not None:
            actual_hosts = num_hosts
        else:
            actual_hosts = rng.randint(min_hosts, max_hosts)
        scenario_seed = seed

    gen_params = {}
    gen_params["random_goal"] = True
    gen_params["exploit_probs"] = 0.9
    gen_params["privesc_probs"] = 1.0

    gen_params["uniform"] = False
    gen_params["alpha_H"] = 2.0
    gen_params["alpha_V"] = 2.0
    gen_params["lambda_V"] = random.uniform(1.0, 2.0) if seed is None else rng.uniform(1.0, 2.0)
    gen_params["restrictiveness"] = random.randint(5, 6) if seed is None else rng.randint(5, 6)

    # 关键区别：fully_obs=False -> POMDP
    base_env = nasim.generate(
        num_hosts=actual_hosts,
        num_services=num_services,
        fully_obs=False,  # POMDP 模式
        flat_actions=True,
        flat_obs=True,
        step_limit=step_limit,
        seed=scenario_seed,
        **gen_params,
    )

    assert isinstance(
        base_env, NASimEnv
    ), f"Expected NASimEnv, got {type(base_env)}"

    # 移除固定敏感主机 (2,0)，只保留随机目标主机，确保目标始终随机且唯一
    if (2, 0) in base_env.scenario.sensitive_hosts:
        del base_env.scenario.sensitive_hosts[(2, 0)]

    return POMDPNasimEnv(base_env, history_window=history_window)


def _extract_topology_info(env: NASimEnv) -> Dict[str, Any]:
    """从 NASimEnv 提取拓扑信息（与 mdp_env.py 相同）."""
    net = env.network
    scenario = env.scenario

    subnets = list(net.subnets)
    num_subnets = len(subnets)
    num_hosts = getattr(scenario, "num_hosts", None)
    if num_hosts is None:
        num_hosts = sum(int(n) for n in subnets)

    subnet_hosts: Dict[int, list[int]] = {}
    for s_id, n_h in enumerate(subnets):
        subnet_hosts[s_id] = list(range(int(n_h)))

    topo_mat = np.asarray(net.topology, dtype=int)
    if topo_mat.shape[0] == num_subnets + 1:
        topo_sub = topo_mat[1:, 1:]
    else:
        topo_sub = topo_mat

    goal_hosts: set = set()
    for addr in net.sensitive_addresses:
        try:
            s, h = int(addr[0]), int(addr[1])
            # 跳过固定敏感主机 (2,0)，只保留随机目标主机
            if (s, h) == (2, 0):
                continue
            goal_hosts.add((s, h))
        except Exception:
            continue

    goal_subnets: set = {s for (s, _) in goal_hosts}

    topo: Dict[str, Any] = {
        "num_subnets": int(num_subnets),
        "num_hosts": int(num_hosts),
        "subnet_hosts": subnet_hosts,
        "subnet_adjacency": topo_sub,
        "goal_hosts": goal_hosts,
        "goal_subnets": goal_subnets,
    }

    return topo

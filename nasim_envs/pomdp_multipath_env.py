"""POMDP Multi-path attack wrapper for NASim.

Key idea:
- 基于 MultiPathNasimEnv 添加 POMDP 部分可观测特性
- 保留扩展动作机制 (direct/stealth/multistep)
- 支持信念状态追踪

与 MultiPathNasimEnv 的区别:
- 使用 fully_obs=False 的基础环境
- 维护观测历史缓冲区
- 提供 get_belief() 接口
"""

from __future__ import annotations

from collections import deque
from typing import Any, Callable, Deque, Dict, List

import gymnasium as gym
import nasim
import numpy as np
from nasim.envs.action import Exploit
from nasim.envs.environment import NASimEnv

from nasim_envs.pomdp_env import (
    POMDP_MASK_VERSION,
    _advance_alert_level,
    _apply_alert_adjusted_risk,
    _advance_subnet_monitoring,
    _apply_subnet_monitoring_adjusted_risk,
    _build_obs_space,
    _build_zero_subnet_monitoring,
    _generate_valid_pomdp_base_env,
    _get_target_subnet_monitoring,
    _mask_partial_observation,
    _pad_or_truncate_obs,
    _safe_get_flat_action_mask,
    _summarize_subnet_monitoring,
    infer_pomdp_target_obs_dim,
)


class EnhancedExploit(Exploit):
    """Exploit action with extra attack-path metadata."""

    def __init__(
        self,
        name,
        target,
        cost,
        service,
        os=None,
        access=0,
        prob=1.0,
        detection_risk=0.5,
        attack_method="standard",
        **kwargs,
    ):
        super().__init__(
            name=name,
            target=target,
            cost=cost,
            service=service,
            os=os,
            access=access,
            prob=prob,
            **kwargs,
        )
        self.detection_risk = detection_risk
        self.attack_method = attack_method

    def __str__(self):
        return f"{super().__str__()}[{self.attack_method}, risk={self.detection_risk:.2f}]"


class POMDPMultiPathNasimEnv(gym.Env):
    """POMDP 封装的 Multi-path NASim 环境.

    结合了:
    - MultiPathNasimEnv 的扩展动作机制
    - POMDPNasimEnv 的部分可观测特性
    """

    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(
        self,
        base_env: NASimEnv,
        enable_multi_path: bool = True,
        history_window: int = 16,
        verbose: bool = False,
        target_obs_dim: int | None = None,
        pomdp_mask_version: str = POMDP_MASK_VERSION,
        base_env_builder: Callable[[], NASimEnv] | None = None,
    ):
        super().__init__()
        self.base_env = base_env
        self.enable_multi_path = enable_multi_path
        self.history_window = history_window
        self.verbose = verbose
        self.pomdp_mask_version = pomdp_mask_version
        self.target_obs_dim = int(target_obs_dim or base_env.observation_space.shape[0])
        self._base_env_builder = base_env_builder
        self.alert_level = 0.0

        # 观测历史缓冲区 (POMDP 特性)
        self.obs_history: Deque[np.ndarray] = deque(maxlen=history_window)
        self.action_history: Deque[int] = deque(maxlen=history_window)
        self.reward_history: Deque[float] = deque(maxlen=history_window)

        # 扩展动作机制 (MultiPath 特性)
        self.original_actions = self._get_original_actions()
        self.extended_actions = (
            self._create_extended_actions() if enable_multi_path else self.original_actions.copy()
        )
        self.action_mapping = self._create_action_mapping()

        self.action_space = gym.spaces.Discrete(len(self.extended_actions))
        self.observation_space = _build_obs_space(self.target_obs_dim)
        self._topology_info = self._extract_topology_info()
        self.subnet_monitoring = _build_zero_subnet_monitoring(self._topology_info)

        # 步数计数
        self._step_count = 0
        self.alert_level = 0.0

        if self.verbose:
            print(
                f"[POMDPMultiPath] initialized:"
                f" history_window={history_window},"
                f" original={len(self.original_actions)},"
                f" extended={len(self.extended_actions)},"
                f" obs_shape={self.observation_space.shape}"
            )

    def _zero_obs(self) -> np.ndarray:
        return np.zeros(self.observation_space.shape, dtype=np.float32)

    def _mask_and_format_obs(self, obs: np.ndarray) -> np.ndarray:
        masked = _mask_partial_observation(
            obs,
            self.base_env,
            self._topology_info,
            pomdp_mask_version=self.pomdp_mask_version,
        )
        return _pad_or_truncate_obs(masked, self.target_obs_dim)

    def _get_original_actions(self) -> List[Any]:
        actions: List[Any] = []
        for idx in range(self.base_env.action_space.n):
            try:
                actions.append(self.base_env.action_space.get_action(idx))
            except Exception:
                continue
        return actions

    def _create_extended_actions(self) -> List[Any]:
        """创建扩展动作 (direct/stealth/multistep)"""
        extended_actions: List[Any] = []
        key_services = {"srv_0", "srv_1", "srv_2"}
        attack_methods = {
            "direct": {
                "prob_multiplier": 1.0,
                "detection_risk": 0.8,
                "cost_multiplier": 1.0,
            },
            "stealth": {
                "prob_multiplier": 0.67,
                "detection_risk": 0.2,
                "cost_multiplier": 1.0,
            },
            "multistep": {
                "prob_multiplier": 0.78,
                "detection_risk": 0.1,
                "cost_multiplier": 2.0,
            },
        }

        for original_action in self.original_actions:
            if isinstance(original_action, Exploit):
                service = getattr(original_action, "service", None)
                access_level = getattr(original_action, "access", 0)

                if service in key_services and access_level >= 2:
                    for method_name, method_cfg in attack_methods.items():
                        extended_actions.append(
                            EnhancedExploit(
                                name=f"{original_action.name}_{method_name}",
                                target=original_action.target,
                                service=original_action.service,
                                cost=original_action.cost * method_cfg["cost_multiplier"],
                                os=getattr(original_action, "os", None),
                                access=original_action.access,
                                prob=original_action.prob * method_cfg["prob_multiplier"],
                                detection_risk=method_cfg["detection_risk"],
                                attack_method=method_name,
                            )
                        )
                else:
                    extended_actions.append(
                        EnhancedExploit(
                            name=f"{original_action.name}_standard",
                            target=original_action.target,
                            service=original_action.service,
                            cost=original_action.cost,
                            os=getattr(original_action, "os", None),
                            access=original_action.access,
                            prob=original_action.prob,
                            detection_risk=0.0,
                            attack_method="standard",
                        )
                    )
            else:
                detection_risk = 0.6 if hasattr(original_action, "is_remote") and original_action.is_remote() else 0.2
                setattr(original_action, "detection_risk", detection_risk)
                setattr(original_action, "attack_method", "standard")
                extended_actions.append(original_action)

        return extended_actions

    def _create_action_mapping(self) -> Dict[int, int]:
        mapping: Dict[int, int] = {}

        if not self.enable_multi_path:
            for idx in range(len(self.extended_actions)):
                mapping[idx] = idx
            return mapping

        for ext_idx, ext_action in enumerate(self.extended_actions):
            found_mapping = False

            if isinstance(ext_action, EnhancedExploit):
                for orig_idx, orig_action in enumerate(self.original_actions):
                    if (
                        isinstance(orig_action, Exploit)
                        and orig_action.service == ext_action.service
                        and orig_action.target == ext_action.target
                        and getattr(orig_action, "os", None) == getattr(ext_action, "os", None)
                    ):
                        mapping[ext_idx] = orig_idx
                        found_mapping = True
                        break

                if not found_mapping:
                    for orig_idx, orig_action in enumerate(self.original_actions):
                        if isinstance(orig_action, Exploit):
                            mapping[ext_idx] = orig_idx
                            found_mapping = True
                            break
            else:
                for orig_idx, orig_action in enumerate(self.original_actions):
                    if type(orig_action) != type(ext_action):
                        continue
                    if hasattr(orig_action, "target") and hasattr(ext_action, "target"):
                        if orig_action.target == ext_action.target:
                            mapping[ext_idx] = orig_idx
                            found_mapping = True
                            break
                    else:
                        mapping[ext_idx] = orig_idx
                        found_mapping = True
                        break

            if not found_mapping:
                mapping[ext_idx] = 0

        return mapping

    def reset(self, **kwargs) -> tuple[np.ndarray, Dict[str, Any]]:
        """重置环境，清空历史缓冲区."""
        try:
            obs, info = self.base_env.reset(**kwargs)
        except ValueError:
            if self._base_env_builder is None:
                raise
            try:
                self.base_env.close()
            except Exception:
                pass
            self.base_env = self._base_env_builder()
            self.original_actions = self._get_original_actions()
            self.extended_actions = (
                self._create_extended_actions() if self.enable_multi_path else self.original_actions.copy()
            )
            self.action_mapping = self._create_action_mapping()
            self.action_space = gym.spaces.Discrete(len(self.extended_actions))
            obs, info = self.base_env.reset(**kwargs)
        self._topology_info = self._extract_topology_info()
        obs = self._mask_and_format_obs(obs)

        # 清空历史 (POMDP 特性)
        self.obs_history.clear()
        self.action_history.clear()
        self.reward_history.clear()

        for _ in range(self.history_window):
            self.obs_history.append(self._zero_obs())

        info = dict(info or {})
        info.setdefault("topology", self._topology_info)
        info.setdefault("goal_hosts", self._topology_info.get("goal_hosts", set()))
        info.setdefault("goal_subnets", self._topology_info.get("goal_subnets", set()))
        info.setdefault("pomdp_mask_version", self.pomdp_mask_version)

        self._step_count = 0
        self.alert_level = 0.0
        self.subnet_monitoring = _build_zero_subnet_monitoring(self._topology_info)
        return obs, info

    def step(self, action: int):
        if action >= len(self.extended_actions):
            raise ValueError(f"Invalid action {action}, max is {len(self.extended_actions) - 1}")

        original_action_idx = self.action_mapping.get(action, 0)
        extended_action = self.extended_actions[action]

        # 应用扩展动作属性
        if isinstance(extended_action, EnhancedExploit):
            original_action = self.original_actions[original_action_idx]
            if isinstance(original_action, Exploit):
                original_prob = original_action.prob
                original_cost = getattr(original_action, "cost", None)
                try:
                    original_action.prob = extended_action.prob
                    if original_cost is not None:
                        original_action.cost = extended_action.cost
                    result = self.base_env.step(original_action_idx)
                finally:
                    original_action.prob = original_prob
                    if original_cost is not None:
                        original_action.cost = original_cost
            else:
                result = self.base_env.step(original_action_idx)
        else:
            result = self.base_env.step(original_action_idx)

        # 处理 step 结果
        if len(result) == 4:
            obs, reward, done, info = result
            done_goal = done
            done_step_limit = False
        elif len(result) == 5:
            obs, reward, done_goal, done_step_limit, info = result
        else:
            raise ValueError(f"Unexpected step result length: {len(result)}")

        done = bool(done_goal or done_step_limit)
        obs = self._mask_and_format_obs(obs)

        # 更新历史缓冲区 (POMDP 特性)
        if len(self.obs_history) >= self.history_window:
            self.obs_history.popleft()
        self.obs_history.append(obs)

        if len(self.action_history) >= self.history_window:
            self.action_history.popleft()
        self.action_history.append(action)

        if len(self.reward_history) >= self.history_window:
            self.reward_history.popleft()
        self.reward_history.append(reward)

        # 扩展动作信息
        info = dict(info or {})
        base_risk = float(getattr(extended_action, "detection_risk", 0.5))
        attack_method = getattr(extended_action, "attack_method", "standard")
        target = getattr(extended_action, "target", None)
        target_subnet = int(target[0]) if target is not None else None
        target_subnet_monitoring = _get_target_subnet_monitoring(self.subnet_monitoring, target_subnet)
        info["extended_action_id"] = action
        info["attack_method"] = attack_method
        info["detection_risk"] = _apply_subnet_monitoring_adjusted_risk(
            _apply_alert_adjusted_risk(base_risk, self.alert_level),
            target_subnet_monitoring,
        )
        info["raw_reward_env"] = float(reward)
        info["done_by_goal"] = bool(done_goal)
        info["done_by_step_limit"] = bool(done_step_limit)  # 与MDP版本一致

        info.setdefault("goal_hosts", self._topology_info.get("goal_hosts", set()))
        info.setdefault("goal_subnets", self._topology_info.get("goal_subnets", set()))
        info.setdefault("pomdp_mask_version", self.pomdp_mask_version)

        self.alert_level = _advance_alert_level(
            self.alert_level,
            base_risk=base_risk,
            action_success=bool(info.get("success", False)),
            attack_method=attack_method,
        )
        self.subnet_monitoring = _advance_subnet_monitoring(
            self.subnet_monitoring,
            target_subnet=target_subnet,
            base_risk=base_risk,
            action_success=bool(info.get("success", False)),
            attack_method=attack_method,
        )
        subnet_monitoring_mean, subnet_monitoring_max = _summarize_subnet_monitoring(self.subnet_monitoring)
        info["target_subnet"] = target_subnet
        info["alert_level"] = float(self.alert_level)
        info["target_subnet_monitoring"] = _get_target_subnet_monitoring(self.subnet_monitoring, target_subnet)
        info["subnet_monitoring_mean"] = subnet_monitoring_mean
        info["subnet_monitoring_max"] = subnet_monitoring_max

        self._step_count += 1
        return obs, float(reward), done, info

    def get_obs_history(self, window_size: int | None = None) -> np.ndarray:
        """获取观测历史."""
        if window_size is None:
            window_size = self.history_window

        obs_list = list(self.obs_history)
        if len(obs_list) < window_size:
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

    def get_reward_history(self, window_size: int | None = None) -> np.ndarray:
        """获取奖励历史."""
        if window_size is None:
            window_size = self.history_window

        return self._pad_rewards(window_size)

    def _pad_rewards(self, window_size: int) -> np.ndarray:
        reward_list = list(self.reward_history)
        if len(reward_list) < window_size:
            padding = [0.0] * (window_size - len(reward_list))
            reward_list = padding + reward_list
        return np.array(reward_list[-window_size:], dtype=np.float32)

    def get_pomdp_info(self, window_size: int | None = None) -> Dict[str, np.ndarray]:
        """获取 POMDP 额外信息 (供信念估计器使用)."""
        if window_size is None:
            window_size = self.history_window

        return {
            "observations": self.get_obs_history(window_size),
            "actions": self.get_action_history(window_size),
            "rewards": self.get_reward_history(window_size),
        }

    def get_action_mask(self) -> np.ndarray:
        base_mask = _safe_get_flat_action_mask(self.base_env)
        extended_mask = np.zeros(len(self.extended_actions), dtype=bool)
        for ext_idx in range(len(self.extended_actions)):
            orig_idx = self.action_mapping.get(ext_idx, 0)
            if 0 <= orig_idx < len(base_mask):
                extended_mask[ext_idx] = bool(base_mask[orig_idx])
            else:
                extended_mask[ext_idx] = True
        return extended_mask.astype(np.int64)

    def get_extended_action(self, action_id: int):
        if action_id >= len(self.extended_actions):
            raise ValueError(f"Invalid action {action_id}, max is {len(self.extended_actions) - 1}")
        return self.extended_actions[action_id]

    def get_topology(self) -> Dict[str, Any]:
        return self._topology_info

    def _extract_topology_info(self) -> Dict[str, Any]:
        try:
            network = self.base_env.network
            scenario = self.base_env.scenario
            num_subnets = network.get_number_of_subnets()
            num_hosts = getattr(scenario, "num_hosts", sum(network.subnets))

            subnet_hosts = {}
            for subnet_id, num_hosts_in_subnet in enumerate(network.subnets):
                subnet_hosts[subnet_id] = list(range(int(num_hosts_in_subnet)))

            goal_hosts = set()
            for addr in network.sensitive_addresses:
                s, h = int(addr[0]), int(addr[1])
                # 跳过固定敏感主机 (2,0)，只保留随机目标主机
                if (s, h) == (2, 0):
                    continue
                goal_hosts.add((s, h))

            goal_subnets = {subnet for subnet, _ in goal_hosts}
            return {
                "num_subnets": num_subnets,
                "num_hosts": num_hosts,
                "subnet_hosts": subnet_hosts,
                "goal_hosts": goal_hosts,
                "goal_subnets": goal_subnets,
            }
        except Exception:
            return {}

    def render(self, mode: str = "human"):
        return self.base_env.render_obs(mode=mode)

    def close(self):
        self.base_env.close()


def make_random_nasim_pomdp_multipath_env(
    min_hosts: int = 6,
    max_hosts: int = 10,
    num_hosts: int | None = None,  # 新增：固定主机数参数
    num_services: int = 3,
    step_limit: int = 200,
    history_window: int = 16,
    enable_multi_path: bool = True,
    verbose: bool = False,
    target_obs_dim: int | None = None,
    pomdp_mask_version: str = POMDP_MASK_VERSION,
    seed: int | None = None,
) -> POMDPMultiPathNasimEnv:
    """创建一个随机 POMDP Multi-path NASim 环境.

    结合了:
    - fully_obs=False: 部分可观测
    - Multi-path 扩展动作
    - POMDP 观测历史

    Args:
        min_hosts: 最小主机数
        max_hosts: 最大主机数
        num_hosts: 固定主机数（优先级高于min/max）
        num_services: 服务数量
        step_limit: 最大步数
        history_window: 观测历史窗口大小
        enable_multi_path: 是否启用多路径扩展动作
        seed: 随机种子

    Returns:
        POMDPMultiPathNasimEnv 实例
    """
    import random

    assert min_hosts >= 3 and max_hosts >= min_hosts

    if seed is None:
        rng = random.Random(random.randint(0, 2**31 - 1))
        if num_hosts is not None:
            actual_hosts = num_hosts
        else:
            actual_hosts = rng.randint(min_hosts, max_hosts)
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
    gen_params["service_scan_cost"] = 1.0
    gen_params["service_discover_prob"] = 0.98
    gen_params["uniform"] = False
    gen_params["alpha_H"] = 2.0
    gen_params["alpha_V"] = 2.0

    # POMDP 关键: fully_obs=False (通过参数传递，不放在 gen_params 中)

    # 创建基础环境 - 先 reset 验证，跳过 fully_obs=False 下内部观测维度异常的坏场景
    base_env = _generate_valid_pomdp_base_env(
        num_hosts=actual_hosts,
        num_services=num_services,
        step_limit=step_limit,
        seed=scenario_seed,
        **gen_params,
    )

    # 移除固定敏感主机 (2,0)，只保留随机目标主机，确保目标始终随机且唯一
    if (2, 0) in base_env.scenario.sensitive_hosts:
        del base_env.scenario.sensitive_hosts[(2, 0)]

    if target_obs_dim is None:
        target_obs_dim = infer_pomdp_target_obs_dim(
            max_hosts=max(max_hosts, actual_hosts),
            num_services=num_services,
            step_limit=step_limit,
        )

    # 包装为 Multi-path POMDP 环境
    env = POMDPMultiPathNasimEnv(
        base_env=base_env,
        enable_multi_path=enable_multi_path,
        history_window=history_window,
        verbose=verbose,
        target_obs_dim=target_obs_dim,
        pomdp_mask_version=pomdp_mask_version,
        base_env_builder=lambda: _generate_valid_pomdp_base_env(
            num_hosts=actual_hosts,
            num_services=num_services,
            step_limit=step_limit,
            seed=scenario_seed,
            **dict(gen_params),
        ),
    )

    return env

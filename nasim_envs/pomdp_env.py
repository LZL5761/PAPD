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
from functools import lru_cache
from typing import Any, Callable, Deque, Dict, Tuple

import random

import gymnasium as gym
import numpy as np

import nasim
from nasim.envs.environment import NASimEnv


POMDP_MASK_VERSION = "state_hidden_v4"
POMDP_STATE_HIDDEN_SUMMARY_DIM = 4
POMDP_ALERT_DECAY = 0.85
POMDP_ALERT_RISK_SCALE = 0.40
POMDP_ALERT_SUCCESS_BONUS = 0.04
POMDP_ALERT_FAILURE_BONUS = 0.01
POMDP_ALERT_METHOD_MULTIPLIERS = {
    "standard": 0.14,
    "direct": 0.25,
    "stealth": 0.06,
    "multistep": 0.04,
}
POMDP_SUBNET_MONITORING_DECAY = 0.88
POMDP_SUBNET_MONITORING_RISK_SCALE = 0.25
POMDP_SUBNET_MONITORING_SUCCESS_BONUS = 0.02
POMDP_SUBNET_MONITORING_FAILURE_BONUS = 0.005
POMDP_SUBNET_MONITORING_METHOD_MULTIPLIERS = {
    "standard": 0.10,
    "direct": 0.16,
    "stealth": 0.04,
    "multistep": 0.03,
}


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
        return obs
    if obs.size > target_obs_dim:
        return obs[:target_obs_dim].astype(np.float32, copy=False)
    padded = np.zeros(target_obs_dim, dtype=np.float32)
    padded[: obs.size] = obs
    return padded


def _infer_base_detection_risk(base_env: NASimEnv, action_idx: int) -> tuple[float, str]:
    action_space = getattr(base_env, "action_space", None)
    if action_space is None or not hasattr(action_space, "get_action"):
        return 0.2, "standard"

    try:
        action = action_space.get_action(int(action_idx))
    except Exception:
        return 0.2, "standard"

    attack_method = getattr(action, "attack_method", "standard")
    explicit_risk = getattr(action, "detection_risk", None)
    if explicit_risk is not None:
        return float(explicit_risk), str(attack_method)

    try:
        is_remote = bool(action.is_remote())
    except Exception:
        is_remote = False
    return (0.6 if is_remote else 0.2), str(attack_method)


def _apply_alert_adjusted_risk(base_risk: float, alert_level: float) -> float:
    adjusted = float(base_risk) * (1.0 + POMDP_ALERT_RISK_SCALE * float(alert_level))
    return float(np.clip(adjusted, 0.0, 1.0))


def _apply_subnet_monitoring_adjusted_risk(base_risk: float, subnet_monitoring: float) -> float:
    adjusted = float(base_risk) * (1.0 + POMDP_SUBNET_MONITORING_RISK_SCALE * float(subnet_monitoring))
    return float(np.clip(adjusted, 0.0, 1.0))


def _advance_alert_level(
    current_alert_level: float,
    *,
    base_risk: float,
    action_success: bool,
    attack_method: str,
) -> float:
    method_multiplier = POMDP_ALERT_METHOD_MULTIPLIERS.get(str(attack_method), POMDP_ALERT_METHOD_MULTIPLIERS["standard"])
    success_bonus = POMDP_ALERT_SUCCESS_BONUS if action_success else POMDP_ALERT_FAILURE_BONUS
    updated = float(current_alert_level) * POMDP_ALERT_DECAY
    updated += method_multiplier * float(base_risk)
    updated += success_bonus
    return float(np.clip(updated, 0.0, 1.0))


def _build_zero_subnet_monitoring(topology_info: Dict[str, Any]) -> Dict[int, float]:
    subnet_hosts = topology_info.get("subnet_hosts", {}) or {}
    return {int(subnet_id): 0.0 for subnet_id in subnet_hosts.keys()}


def _infer_action_target_subnet(base_env: NASimEnv, action_idx: int) -> int | None:
    action_space = getattr(base_env, "action_space", None)
    if action_space is None or not hasattr(action_space, "get_action"):
        return None

    try:
        action = action_space.get_action(int(action_idx))
    except Exception:
        return None

    target = getattr(action, "target", None)
    if target is None:
        return None
    try:
        return int(target[0])
    except Exception:
        return None


def _advance_subnet_monitoring(
    current_monitoring: Dict[int, float],
    *,
    target_subnet: int | None,
    base_risk: float,
    action_success: bool,
    attack_method: str,
) -> Dict[int, float]:
    updated = {
        int(subnet_id): float(value) * POMDP_SUBNET_MONITORING_DECAY
        for subnet_id, value in (current_monitoring or {}).items()
    }
    if target_subnet is None:
        return updated

    target_subnet = int(target_subnet)
    if target_subnet not in updated:
        updated[target_subnet] = 0.0

    method_multiplier = POMDP_SUBNET_MONITORING_METHOD_MULTIPLIERS.get(
        str(attack_method),
        POMDP_SUBNET_MONITORING_METHOD_MULTIPLIERS["standard"],
    )
    success_bonus = (
        POMDP_SUBNET_MONITORING_SUCCESS_BONUS
        if action_success
        else POMDP_SUBNET_MONITORING_FAILURE_BONUS
    )
    updated[target_subnet] += method_multiplier * float(base_risk)
    updated[target_subnet] += success_bonus

    for subnet_id in list(updated.keys()):
        updated[subnet_id] = float(np.clip(updated[subnet_id], 0.0, 1.0))
    return updated


def _get_target_subnet_monitoring(current_monitoring: Dict[int, float], target_subnet: int | None) -> float:
    if target_subnet is None:
        return 0.0
    return float((current_monitoring or {}).get(int(target_subnet), 0.0))


def _summarize_subnet_monitoring(current_monitoring: Dict[int, float]) -> tuple[float, float]:
    if not current_monitoring:
        return 0.0, 0.0
    values = [float(v) for v in current_monitoring.values()]
    return float(np.mean(values)), float(np.max(values))


def _build_random_generator(seed: int | None) -> tuple[random.Random, int]:
    if seed is None:
        scenario_seed = random.randint(0, 2**31 - 1)
        return random.Random(scenario_seed), scenario_seed
    return random.Random(seed), int(seed)


def _generate_valid_pomdp_base_env(
    *,
    num_hosts: int,
    num_services: int,
    step_limit: int,
    seed: int | None,
    max_attempts: int = 12,
    **gen_params: Any,
) -> NASimEnv:
    """Generate a fully_obs=False NASim env and reject scenarios with broken obs layout."""
    last_error: Exception | None = None
    base_rng, base_seed = _build_random_generator(seed)
    for attempt in range(max_attempts):
        scenario_seed = base_seed + attempt
        try:
            env = nasim.generate(
                num_hosts=int(num_hosts),
                num_services=int(num_services),
                fully_obs=False,
                flat_actions=True,
                flat_obs=True,
                step_limit=int(step_limit),
                seed=scenario_seed,
                **gen_params,
            )
            assert isinstance(env, NASimEnv), f"Expected NASimEnv, got {type(env)}"
            env.reset()
            return env
        except Exception as exc:
            last_error = exc
            try:
                env.close()
            except Exception:
                pass
            # Re-sample a few stochastic generation knobs to avoid repeating a bad scenario family.
            if "lambda_V" in gen_params:
                gen_params["lambda_V"] = base_rng.uniform(1.0, 2.0)
            if "restrictiveness" in gen_params:
                gen_params["restrictiveness"] = base_rng.randint(5, 6)
    raise RuntimeError(
        f"Failed to build a valid POMDP NASim env after {max_attempts} attempts"
    ) from last_error


def _infer_host_feature_layout(obs_dim: int, host_count: int) -> Tuple[int, int]:
    obs_dim = int(obs_dim)
    host_count = int(max(1, host_count))
    for extra_rows in (1, 0):
        rows = host_count + extra_rows
        if rows > 0 and obs_dim % rows == 0:
            return rows, obs_dim // rows
    return host_count, max(1, obs_dim // host_count)


def build_semantic_host_knowledge(*, address_space, state) -> Dict[str, Any]:
    """Build host-level knowledge from currently observable state queries."""
    ordered_addresses = list(address_space or [])
    host_records: Dict[Any, Dict[str, float]] = {}
    discovered_hosts = set()

    discovered_count = 0.0
    reachable_count = 0.0
    compromised_count = 0.0
    root_count = 0.0

    for addr in ordered_addresses:
        try:
            discovered = float(state.host_discovered(addr))
            reachable = float(state.host_reachable(addr))
            compromised = float(state.host_compromised(addr))
            root_access = float(state.host_has_access(addr, 2))
        except Exception:
            discovered = 0.0
            reachable = 0.0
            compromised = 0.0
            root_access = 0.0

        if discovered > 0.0:
            discovered_hosts.add(addr)

        host_records[addr] = {
            "discovered": discovered,
            "reachable": reachable,
            "compromised": compromised,
            "root_access": root_access,
        }
        discovered_count += discovered
        reachable_count += reachable
        compromised_count += compromised
        root_count += root_access

    denom = float(max(1, len(ordered_addresses)))
    return {
        "host_count": len(ordered_addresses),
        "discovered_hosts": discovered_hosts,
        "host_records": host_records,
        "discovered_ratio": discovered_count / denom,
        "reachable_ratio": reachable_count / denom,
        "compromised_ratio": compromised_count / denom,
        "root_ratio": root_count / denom,
    }


def format_semantic_observation(
    *,
    knowledge: Dict[str, Any],
    rows: int,
    feat_dim: int,
    target_obs_dim: int,
    mask_version: str,
    ordered_addresses,
) -> np.ndarray:
    """Format semantic host knowledge into a fixed-size flat observation."""
    rows = int(max(1, rows))
    feat_dim = int(max(1, feat_dim))
    matrix = np.zeros((rows, feat_dim), dtype=np.float32)

    host_records = knowledge.get("host_records", {})
    ordered_addresses = list(ordered_addresses or [])
    host_count = int(knowledge.get("host_count", len(ordered_addresses)))
    per_host_dims = min(4, feat_dim)
    mask_version = str(mask_version or POMDP_MASK_VERSION)

    for row_idx, addr in enumerate(ordered_addresses):
        if row_idx >= rows:
            break
        record = host_records.get(addr, {})
        if float(record.get("discovered", 0.0)) <= 0.0:
            continue
        discovered = float(record.get("discovered", 0.0))
        reachable = float(record.get("reachable", 0.0))
        compromised = float(record.get("compromised", 0.0))
        root_access = float(record.get("root_access", 0.0))
        if mask_version == "state_hidden_v4":
            access_hint = max(compromised, root_access)
            confidence = float(np.clip(0.35 + 0.25 * reachable + 0.20 * access_hint, 0.0, 0.85))
            values = [discovered, reachable, access_hint, confidence]
        else:
            values = [discovered, reachable, compromised, root_access]
        for idx, value in enumerate(values[:per_host_dims]):
            matrix[row_idx, idx] = float(value)

    if rows > host_count:
        summary_row = rows - 1
        discovered_ratio = float(knowledge.get("discovered_ratio", 0.0))
        if mask_version == "state_hidden_v4":
            access_ratio = max(
                float(knowledge.get("compromised_ratio", 0.0)),
                float(knowledge.get("root_ratio", 0.0)),
            )
            summary_values = [
                discovered_ratio,
                float(knowledge.get("reachable_ratio", 0.0)),
                access_ratio,
                float(np.clip(1.0 - discovered_ratio, 0.0, 1.0)),
            ]
        else:
            summary_values = [
                discovered_ratio,
                float(knowledge.get("reachable_ratio", 0.0)),
                float(knowledge.get("compromised_ratio", 0.0)),
                float(knowledge.get("root_ratio", 0.0)),
            ]
        for idx, value in enumerate(summary_values[:feat_dim]):
            matrix[summary_row, idx] = value

    return _pad_or_truncate_obs(matrix.reshape(-1), target_obs_dim)


def _mask_partial_observation(
    obs: np.ndarray,
    base_env: NASimEnv,
    topology_info: Dict[str, Any],
    pomdp_mask_version: str = POMDP_MASK_VERSION,
) -> np.ndarray:
    """Hide defense-side truth while preserving a stable flat observation size."""
    obs = np.asarray(obs, dtype=np.float32).reshape(-1)
    network = getattr(base_env, "network", None)
    state = getattr(base_env, "current_state", None)
    if network is None or state is None:
        return obs.astype(np.float32, copy=False)

    address_space = list(getattr(network, "address_space", []))
    host_count = len(address_space)
    if host_count <= 0 or obs.size <= 0:
        return obs.astype(np.float32, copy=False)

    rows, feat_dim = _infer_host_feature_layout(obs.size, host_count)
    if rows * feat_dim != obs.size or rows <= 0 or feat_dim <= 0:
        return obs.astype(np.float32, copy=False)
    knowledge = build_semantic_host_knowledge(
        address_space=address_space,
        state=state,
    )
    return format_semantic_observation(
        knowledge=knowledge,
        rows=rows,
        feat_dim=feat_dim,
        target_obs_dim=obs.size,
        mask_version=str(pomdp_mask_version or POMDP_MASK_VERSION),
        ordered_addresses=address_space,
    )


def _safe_get_flat_action_mask(base_env: NASimEnv) -> np.ndarray:
    """Best-effort flat action mask that mirrors NASim's intended behavior.

    Upstream NASim's `get_action_mask()` currently dereferences
    `network.host_discovered(...)`, which does not exist on the network object in
    this environment build. We recover the intended semantics from current state:
    an action is valid when its target host has been discovered.
    """
    try:
        return base_env.get_action_mask().astype(np.int64)
    except Exception:
        pass

    action_space = getattr(base_env, "action_space", None)
    current_state = getattr(base_env, "current_state", None)
    if action_space is None or current_state is None or not hasattr(action_space, "get_action"):
        return np.ones(int(getattr(action_space, "n", 1)), dtype=np.int64)

    n_actions = int(getattr(action_space, "n", 0))
    mask = np.zeros(n_actions, dtype=np.int64)
    for a_idx in range(n_actions):
        try:
            action = action_space.get_action(a_idx)
            target = getattr(action, "target", None)
            if target is None:
                mask[a_idx] = 1
                continue
            if bool(current_state.host_discovered(target)):
                mask[a_idx] = 1
        except Exception:
            mask[a_idx] = 1
    return mask


@lru_cache(maxsize=8)
def infer_pomdp_target_obs_dim(
    max_hosts: int = 10,
    num_services: int = 3,
    step_limit: int = 200,
) -> int:
    ref_env = nasim.generate(
        num_hosts=int(max_hosts),
        num_services=int(num_services),
        fully_obs=False,
        flat_actions=True,
        flat_obs=True,
        step_limit=int(step_limit),
        seed=0,
        random_goal=True,
        exploit_probs=0.9,
        privesc_probs=1.0,
        uniform=False,
        alpha_H=2.0,
        alpha_V=2.0,
        lambda_V=1.5,
        restrictiveness=5,
    )
    try:
        obs, _ = ref_env.reset()
        return int(np.asarray(obs, dtype=np.float32).size)
    finally:
        ref_env.close()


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
        target_obs_dim: int | None = None,
        pomdp_mask_version: str = POMDP_MASK_VERSION,
        base_env_builder: Callable[[], NASimEnv] | None = None,
    ):
        super().__init__()
        self.base_env = base_env
        self.history_window = history_window
        self.pomdp_mask_version = pomdp_mask_version
        self.target_obs_dim = int(target_obs_dim or base_env.observation_space.shape[0])
        self._base_env_builder = base_env_builder
        self.alert_level = 0.0

        # 观测历史缓冲区：存储 (obs, action, reward, done)
        self.obs_history: Deque[np.ndarray] = deque(maxlen=history_window)
        self.action_history: Deque[int] = deque(maxlen=history_window)
        self.reward_history: Deque[float] = deque(maxlen=history_window)

        self.observation_space = _build_obs_space(self.target_obs_dim)
        self.action_space = base_env.action_space

        # 拓扑信息
        self._topology_info = _extract_topology_info(base_env)

        # 步数计数
        self._step_count = 0
        self.alert_level = 0.0
        self.subnet_monitoring = _build_zero_subnet_monitoring(self._topology_info)

        print(
            f"[POMDPNasimEnv] initialized:"
            f" history_window={history_window},"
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

    def reset(
        self, *, seed: int | None = None, options: Dict[str, Any] | None = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """重置环境，清空历史缓冲区."""
        try:
            obs, info = self.base_env.reset(seed=seed, options=options)
        except ValueError:
            if self._base_env_builder is None:
                raise
            try:
                self.base_env.close()
            except Exception:
                pass
            self.base_env = self._base_env_builder()
            self._topology_info = _extract_topology_info(self.base_env)
            obs, info = self.base_env.reset(seed=seed, options=options)
        obs = self._mask_and_format_obs(obs)

        # 清空历史
        self.obs_history.clear()
        self.action_history.clear()
        self.reward_history.clear()
        self._step_count = 0
        self.alert_level = 0.0
        self.subnet_monitoring = _build_zero_subnet_monitoring(self._topology_info)

        # 填充初始观测（用零填充历史）
        for _ in range(self.history_window):
            self.obs_history.append(self._zero_obs())

        info = dict(info or {})
        info.setdefault("topology", self._topology_info)
        info.setdefault("goal_hosts", self._topology_info["goal_hosts"])
        info.setdefault("goal_subnets", self._topology_info["goal_subnets"])
        info.setdefault("pomdp_mask_version", self.pomdp_mask_version)

        return obs, info

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """执行一步，记录历史."""
        obs, reward, done_goal, done_step_limit, info = self.base_env.step(action)
        obs = self._mask_and_format_obs(obs)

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
        base_risk, attack_method = _infer_base_detection_risk(self.base_env, action)
        target_subnet = _infer_action_target_subnet(self.base_env, action)
        target_subnet_monitoring = _get_target_subnet_monitoring(self.subnet_monitoring, target_subnet)
        info["attack_method"] = attack_method
        info["detection_risk"] = _apply_subnet_monitoring_adjusted_risk(
            _apply_alert_adjusted_risk(base_risk, self.alert_level),
            target_subnet_monitoring,
        )
        info["raw_reward_env"] = float(reward)
        info["done_by_goal"] = bool(done_goal)
        info["done_by_step_limit"] = bool(done_step_limit)
        info["step_count"] = self._step_count
        info["extended_action_id"] = int(action)

        info.setdefault("topology", self._topology_info)
        info.setdefault("goal_hosts", self._topology_info["goal_hosts"])
        info.setdefault("goal_subnets", self._topology_info["goal_subnets"])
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
        mask = _safe_get_flat_action_mask(self.base_env)
        if len(mask) != self.action_space.n:
            fixed = np.ones(self.action_space.n, dtype=np.int64)
            fixed[: min(len(mask), self.action_space.n)] = mask[: min(len(mask), self.action_space.n)]
            return fixed
        return mask.astype(np.int64, copy=False)


def make_random_nasim_pomdp_env(
    min_hosts: int = 8,
    max_hosts: int = 10,
    num_hosts: int | None = None,  # 新增：固定主机数参数
    num_services: int = 3,
    step_limit: int = 200,
    history_window: int = 16,
    target_obs_dim: int | None = None,
    pomdp_mask_version: str = POMDP_MASK_VERSION,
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

    gen_params["uniform"] = False
    gen_params["alpha_H"] = 2.0
    gen_params["alpha_V"] = 2.0
    gen_params["lambda_V"] = random.uniform(1.0, 2.0) if seed is None else rng.uniform(1.0, 2.0)
    gen_params["restrictiveness"] = random.randint(5, 6) if seed is None else rng.randint(5, 6)

    # 关键区别：fully_obs=False -> POMDP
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

    return POMDPNasimEnv(
        base_env,
        history_window=history_window,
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

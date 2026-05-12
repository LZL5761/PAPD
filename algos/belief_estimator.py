from __future__ import annotations

"""LSTM 信念估计器 - 用于 POMDP 环境下推断隐藏状态。

从历史 [obs_t-k, ..., obs_t, action_t-k, ..., action_t] 推断：
- detection_risk: 检测风险 [0,1]
- honeypot_risk: 蜜罐风险 [0,1]
- uncertainty: 信念不确定性

训练方式：
- 监督学习：用带标签的历史数据训练
- 在线学习：在主训练过程中联合优化
"""

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn


class BeliefEstimator(nn.Module):
    """LSTM 信念状态估计器 - 支持在线学习的 POMDP 信念推断。

    从历史 [obs_t-k, ..., obs_t, action_t-k, ..., action_t] 推断：
    - detection_risk: 检测风险 [0,1]
    - honeypot_risk: 蜜罐风险 [0,1]
    - uncertainty: 信念不确定性
    - obs_stability: 观测稳定性
    - reward_volatility: 奖励波动率

    支持两种使用模式：
    - 在线模式：单步更新，适合实时推理
    - 批量模式：批量处理历史数据训练
    """

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        belief_dim: int = 16,
        hidden_size: int = 64,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.belief_dim = belief_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # 观测编码器
        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
        )

        # 动作编码器
        self.action_encoder = nn.Embedding(n_actions, hidden_size)

        # GRU 处理序列 (比 LSTM 更轻量，适合在线学习)
        self.rnn = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
        )

        # 信念输出头
        self.belief_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, belief_dim),
            nn.Sigmoid(),
        )

        # 隐藏状态
        self._hidden = None

    def forward(
        self,
        obs_history: torch.Tensor,
        action_history: torch.Tensor | None = None,
        hidden: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """前向传播。

        Args:
            obs_history: 历史观测 (batch, seq_len, obs_dim)
            action_history: 历史动作 (batch, seq_len) 或 None
            hidden: 初始隐藏状态 或 None

        Returns:
            (belief_state, hidden_state): 信念状态和隐藏状态
        """
        batch_size, seq_len, _ = obs_history.shape

        # 编码观测
        obs_encoded = self.obs_encoder(obs_history)

        # 如果有动作历史，拼接
        if action_history is not None:
            if action_history.dim() == 2:
                action_encoded = self.action_encoder(action_history.long())
            else:
                action_encoded = action_history
            rnn_input = obs_encoded + action_encoded
        else:
            rnn_input = obs_encoded

        # RNN 处理
        if hidden is not None:
            rnn_out, new_hidden = self.rnn(rnn_input, hidden)
        else:
            rnn_out, new_hidden = self.rnn(rnn_input)

        # 取最后一个隐状态
        last_hidden = rnn_out[:, -1, :]

        # 信念输出
        belief = self.belief_head(last_hidden)

        return belief, new_hidden

    def get_initial_hidden(self, batch_size: int = 1) -> torch.Tensor:
        """获取初始隐藏状态。"""
        return torch.zeros(self.num_layers, batch_size, self.hidden_size)

    def reset_hidden(self):
        """重置隐藏状态。"""
        self._hidden = None

    def get_belief_dim(self) -> int:
        """返回信念状态维度."""
        return self.belief_dim


class BeliefEstimatorOnline(nn.Module):
    """简化版信念估计器 - 专门用于在线学习。

    与 BeliefEstimator 的区别：
    - 单层 GRU，更轻量
    - 直接从 (obs, action) 对预测信念，无需批量历史
    - 适合与 BeliefTracker 结合使用
    """

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        belief_dim: int = 16,
        hidden_size: int = 32,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.belief_dim = belief_dim
        self.hidden_size = hidden_size

        self.obs_encoder = nn.Linear(obs_dim, hidden_size)
        self.action_encoder = nn.Embedding(n_actions, hidden_size)
        self.rnn_cell = nn.GRUCell(hidden_size, hidden_size)

        self.belief_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, belief_dim),
            nn.Sigmoid(),
        )

        self._hidden = None

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """单步前向传播。

        Args:
            obs: 当前观测 (batch, obs_dim)
            action: 当前动作 (batch,) 或 (batch, 1)

        Returns:
            (belief, hidden): 信念状态和隐藏状态
        """
        if action.dim() > 1:
            action = action.squeeze(-1)

        obs_enc = torch.relu(self.obs_encoder(obs))
        act_enc = self.action_encoder(action.long())

        rnn_input = obs_enc + act_enc

        if self._hidden is None:
            batch_size = obs.shape[0]
            self._hidden = torch.zeros(batch_size, self.hidden_size, device=obs.device)

        self._hidden = self.rnn_cell(rnn_input, self._hidden)
        belief = self.belief_head(self._hidden)

        return belief, self._hidden.detach()

    def reset(self):
        """重置隐藏状态。"""
        self._hidden = None

    def get_hidden(self) -> torch.Tensor | None:
        """获取当前隐藏状态。"""
        return self._hidden


class BeliefConfig:
    """信念估计器配置."""

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        belief_dim: int = 16,
        hidden_size: int = 64,
        num_layers: int = 2,
        lr: float = 1e-3,
    ):
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.belief_dim = belief_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lr = lr


class BeliefTracker:
    """信念状态追踪器 - 利用观测历史推断信念状态。

    与 BeliefEstimator 的区别：
    - BeliefEstimator: 神经网络模型，需要训练
    - BeliefTracker: 基于观测历史统计的时间序列分析，不涉及学习

    本类利用：
    - 观测变化率：检测环境状态是否稳定
    - 历史奖励模式：识别检测风险和蜜罐风险
    - 步数信息：基础不确定性估计
    """

    def __init__(
        self,
        belief_dim: int = 16,
        momentum: float = 0.9,
        obs_history_window: int = 16,
    ):
        self.belief_dim = belief_dim
        self.momentum = momentum
        self.obs_history_window = obs_history_window
        self.belief_state = np.zeros(belief_dim, dtype=np.float32)
        self.step_count = 0
        self._prev_obs = None
        self._obs_variance_history: list = []
        self._reward_history: list = []
        self._risk_history: list = []
        self._action_history: list = []
        self._detection_risk = 0.0
        self._honeypot_risk = 0.0

    def update(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        done: bool,
        obs_history: np.ndarray | None = None,
        step_info: Dict[str, float] | None = None,
    ) -> np.ndarray:
        """基于当前经验和观测历史更新信念。

        利用观测历史计算：
        - belief[0] = detection_risk: 基于奖励波动和负奖励频率
        - belief[1] = honeypot_risk: 基于持续低奖励和重复动作
        - belief[2] = uncertainty: 基于观测变化率 + 步数
        - belief[3] = obs_stability: 观测变化的稳定性
        - belief[4] = reward_volatility: 奖励波动率

        Args:
            obs: 当前观测
            action: 执行的动作
            reward: 获得的奖励
            done: 是否结束
            obs_history: 观测历史 (window, obs_dim)，可选

        Returns:
            更新后的信念状态 (belief_dim,)
        """
        self.step_count += 1

        # 记录历史
        self._action_history.append(action)
        self._reward_history.append(reward)
        if isinstance(step_info, dict) and "detection_risk" in step_info:
            try:
                detection_risk = float(step_info["detection_risk"])
            except (TypeError, ValueError):
                detection_risk = None
            if detection_risk is not None:
                self._risk_history.append(float(np.clip(detection_risk, 0.0, 1.0)))

        # 保持历史长度
        max_history = self.obs_history_window
        if len(self._reward_history) > max_history:
            self._reward_history = self._reward_history[-max_history:]
        if len(self._risk_history) > max_history:
            self._risk_history = self._risk_history[-max_history:]
        if len(self._action_history) > max_history:
            self._action_history = self._action_history[-max_history:]

        # 计算检测风险 (belief[0])
        self._update_detection_risk(reward)

        # 计算蜜罐风险 (belief[1])
        self._update_honeypot_risk()

        # 计算不确定性 (belief[2])
        uncertainty = self._compute_uncertainty(obs, obs_history)

        # 计算观测稳定性 (belief[3])
        obs_stability = self._compute_obs_stability(obs, obs_history)

        # 计算奖励波动率 (belief[4])
        reward_volatility = self._compute_reward_volatility()

        # 更新信念状态
        self.belief_state[0] = self.momentum * self.belief_state[0] + (1 - self.momentum) * self._detection_risk
        self.belief_state[1] = self.momentum * self.belief_state[1] + (1 - self.momentum) * self._honeypot_risk
        self.belief_state[2] = uncertainty
        self.belief_state[3] = obs_stability
        self.belief_state[4] = reward_volatility

        # 剩余维度用小的衰减
        hidden_proxies = [
            self._info_value(step_info, "alert_level", 0.0),
            self._info_value(step_info, "subnet_monitoring_mean", 0.0),
            self._info_value(step_info, "target_subnet_monitoring", 0.0),
            self._compute_obs_novelty(obs, obs_history),
            self._compute_ambiguity(uncertainty, obs_stability, step_info),
        ]
        for offset, value in enumerate(hidden_proxies, start=5):
            if offset >= self.belief_dim:
                break
            self.belief_state[offset] = (
                self.momentum * self.belief_state[offset]
                + (1 - self.momentum) * float(np.clip(value, 0.0, 1.0))
            )

        for i in range(10, self.belief_dim):
            self.belief_state[i] *= self.momentum

        self._prev_obs = obs.copy() if obs is not None else None
        return self.belief_state.copy()

    def _info_value(self, step_info: Dict[str, float] | None, key: str, default: float) -> float:
        if not isinstance(step_info, dict):
            return float(default)
        try:
            return float(np.clip(float(step_info.get(key, default)), 0.0, 1.0))
        except (TypeError, ValueError):
            return float(default)

    def _update_detection_risk(self, reward: float) -> None:
        """基于奖励模式更新检测风险估计。"""
        recent_risks = self._risk_history[-10:]
        if recent_risks:
            self._detection_risk = float(np.clip(np.mean(recent_risks), 0.0, 1.0))
            return
        recent_neg_rewards = sum(1 for r in self._reward_history[-10:] if r < 0)
        neg_ratio = recent_neg_rewards / max(1, len(self._reward_history[-10:]))
        self._detection_risk = float(np.clip(neg_ratio * 2.0, 0.0, 1.0))

    def _update_honeypot_risk(self) -> None:
        """基于持续低奖励更新蜜罐风险估计。"""
        if len(self._reward_history) < 5:
            self._honeypot_risk = 0.0
            return

        recent_rewards = self._reward_history[-5:]
        low_reward_count = sum(1 for r in recent_rewards if r < -0.5)
        self._honeypot_risk = np.clip(low_reward_count / 5.0, 0.0, 1.0)

    def _compute_uncertainty(self, obs: np.ndarray, obs_history: np.ndarray | None) -> float:
        """基于观测变化率和步数计算不确定性。"""
        # 基础不确定性：随步数增加
        base_uncertainty = min(1.0, self.step_count / 200.0)

        # 如果有历史观测，计算观测变化的不确定性
        if obs_history is not None and len(obs_history) > 1:
            obs_history = np.array(obs_history)
            if obs_history.ndim == 2:
                obs_history = obs_history[-min(8, len(obs_history)):]
                obs_diff = np.diff(obs_history, axis=0)
                mean_diff_norm = np.mean(np.linalg.norm(obs_diff, axis=1))
                # 变化大 -> 高不确定性
                change_uncertainty = np.clip(mean_diff_norm / 10.0, 0.0, 1.0)
                uncertainty = 0.7 * base_uncertainty + 0.3 * change_uncertainty
            else:
                uncertainty = base_uncertainty
        else:
            uncertainty = base_uncertainty

        return float(np.clip(uncertainty, 0.0, 1.0))

    def _compute_obs_stability(self, obs: np.ndarray, obs_history: np.ndarray | None) -> float:
        """计算观测稳定性。稳定 = 低风险。"""
        if obs_history is None or len(obs_history) < 2:
            return 0.5

        obs_history = np.array(obs_history)
        if obs_history.ndim != 2:
            return 0.5

        recent_obs = obs_history[-min(5, len(obs_history)):]
        obs_mean = np.mean(recent_obs, axis=0)
        obs_std = np.std(recent_obs, axis=0)
        mean_std = np.mean(obs_std)

        stability = 1.0 - np.clip(mean_std / 5.0, 0.0, 1.0)
        return float(stability)

    def _compute_reward_volatility(self) -> float:
        """计算奖励波动率。"""
        if len(self._reward_history) < 3:
            return 0.0

        recent = np.array(self._reward_history[-10:])
        volatility = np.std(recent) / (np.abs(np.mean(recent)) + 1.0)
        return float(np.clip(volatility, 0.0, 1.0))

    def reset(self):
        """重置信念状态."""
        self.belief_state = np.zeros(self.belief_dim, dtype=np.float32)
        self.step_count = 0
        self._prev_obs = None
        self._obs_variance_history.clear()
        self._reward_history.clear()
        self._risk_history.clear()
        self._action_history.clear()
        self._detection_risk = 0.0
        self._honeypot_risk = 0.0

    def _compute_obs_novelty(self, obs: np.ndarray, obs_history: np.ndarray | None) -> float:
        """Estimate how surprising the current partial observation is."""
        if obs is None:
            return 0.0
        obs = np.asarray(obs, dtype=np.float32).reshape(-1)
        if self._prev_obs is not None:
            prev = np.asarray(self._prev_obs, dtype=np.float32).reshape(-1)
            size = min(obs.size, prev.size)
            if size > 0:
                return float(np.clip(np.linalg.norm(obs[:size] - prev[:size]) / 10.0, 0.0, 1.0))
        if obs_history is None:
            return 0.0
        hist = np.asarray(obs_history, dtype=np.float32)
        if hist.ndim != 2 or len(hist) < 2:
            return 0.0
        recent = hist[-min(4, len(hist)) :]
        diff = np.diff(recent, axis=0)
        if diff.size == 0:
            return 0.0
        return float(np.clip(np.mean(np.linalg.norm(diff, axis=1)) / 10.0, 0.0, 1.0))

    def _compute_ambiguity(
        self,
        uncertainty: float,
        obs_stability: float,
        step_info: Dict[str, float] | None,
    ) -> float:
        alert = self._info_value(step_info, "alert_level", 0.0)
        target_pressure = self._info_value(step_info, "target_subnet_monitoring", 0.0)
        ambiguity = 0.45 * float(uncertainty) + 0.25 * (1.0 - float(obs_stability))
        ambiguity += 0.15 * alert + 0.15 * target_pressure
        return float(np.clip(ambiguity, 0.0, 1.0))

    def get_belief(self) -> np.ndarray:
        """获取当前信念状态."""
        return self.belief_state.copy()


def create_belief_estimator(
    obs_dim: int,
    n_actions: int,
    device: str = "cpu",
    **kwargs,
) -> Tuple[BeliefEstimator, torch.optim.Optimizer]:
    """工厂函数：创建信念估计器及其优化器."""
    belief_dim = kwargs.get("belief_dim", 16)
    hidden_size = kwargs.get("hidden_size", 64)
    num_layers = kwargs.get("num_layers", 2)
    lr = kwargs.get("lr", 1e-3)

    estimator = BeliefEstimator(
        obs_dim=obs_dim,
        n_actions=n_actions,
        belief_dim=belief_dim,
        hidden_size=hidden_size,
        num_layers=num_layers,
    ).to(device)

    optimizer = torch.optim.Adam(estimator.parameters(), lr=lr)

    return estimator, optimizer

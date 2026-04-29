from __future__ import annotations

"""PAPD agent for POMDP environments with belief state support.

This extends the base PAPD agent to work with POMDP by:
1. Accepting belief state as additional input
2. Concatenating belief with observation for actor/critic
3. Supporting both neural belief estimator and simple tracker
4. Using observation history for better belief inference

Key difference from PAPD:
- Input to actor/critic is [obs, belief] instead of just obs
- Supports neural belief estimator with online learning
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from algos.belief_estimator import BeliefEstimator, BeliefEstimatorOnline, BeliefTracker


class ActorWithBelief(nn.Module):
    """Actor that takes [obs, belief] as input."""

    def __init__(self, obs_dim: int, belief_dim: int, n_actions: int, hidden_sizes=(256, 256)) -> None:
        super().__init__()
        combined_dim = obs_dim + belief_dim
        layers = []
        last_dim = combined_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(last_dim, h))
            layers.append(nn.ReLU())
            last_dim = h
        self.body = nn.Sequential(*layers)
        self.logits_head = nn.Linear(last_dim, n_actions)

    def forward(self, obs: torch.Tensor, belief: torch.Tensor) -> torch.Tensor:
        # 拼接观测和信念
        combined = torch.cat([obs, belief], dim=-1)
        x = self.body(combined)
        logits = self.logits_head(x)
        return logits


class CriticWithBelief(nn.Module):
    """Critic that takes [obs, belief] as input."""

    def __init__(self, obs_dim: int, belief_dim: int, hidden_sizes=(256, 256)) -> None:
        super().__init__()
        combined_dim = obs_dim + belief_dim
        layers = []
        last_dim = combined_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(last_dim, h))
            layers.append(nn.ReLU())
            last_dim = h
        self.body = nn.Sequential(*layers)
        self.vr_head = nn.Linear(last_dim, 1)
        self.vc_head = nn.Linear(last_dim, 1)

    def forward(self, obs: torch.Tensor, belief: torch.Tensor):
        combined = torch.cat([obs, belief], dim=-1)
        x = self.body(combined)
        v_r = self.vr_head(x).squeeze(-1)
        v_c = self.vc_head(x).squeeze(-1)
        return v_r, v_c


@dataclass
class POMDPConfig:
    """Configuration for POMDP-aware PAPD."""

    obs_dim: int
    n_actions: int
    belief_dim: int = 16
    use_neural_belief: bool = False  # True: LSTM, False: simple tracker
    device: str = "cpu"

    # PPO hyperparameters
    gamma: float = 0.99
    lam: float = 0.95
    clip_ratio: float = 0.2
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    train_pi_iters: int = 80
    train_v_iters: int = 80
    target_kl: float = 0.01
    entropy_coef: float = 0.01

    # Constraint hyperparameters
    cost_limit: float = 0.35
    cost_weight: float = 50.0
    value_coef: float = 0.5
    use_constraint: bool = True
    lambda_init: float = 0.0
    shield_lambda_beta: float = 0.39

    # PAPD adaptive LR hyperparameters
    use_invlin: bool = True
    use_invqua: bool = False
    invlin_H1: float = 1e-3
    invlin_H2: float = 3.0
    invqua_H1: float = 1.5e-2
    invqua_H2: float = 6.0

    # PID-Lagrangian gains
    pid_Kp: float = 0.05
    pid_Ki: float = 0.0005
    pid_Kd: float = 0.10


class POMDPAgent:
    """PAPD agent with belief state support for POMDP environments.

    支持两种信念估计模式：
    1. use_neural_belief=True: 使用神经网络估计器 (BeliefEstimatorOnline)
       - 单步在线更新，适合实时推理
       - 与 BeliefTracker 结合使用
    2. use_neural_belief=False: 只使用 BeliefTracker
       - 纯启发式，基于观测历史的统计分析
    """

    def __init__(self, cfg: POMDPConfig) -> None:
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.obs_dim = cfg.obs_dim
        self.belief_dim = cfg.belief_dim

        # 创建网络
        self.actor = ActorWithBelief(cfg.obs_dim, cfg.belief_dim, cfg.n_actions).to(self.device)
        self.critic = CriticWithBelief(cfg.obs_dim, cfg.belief_dim).to(self.device)

        self.pi_optimizer = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.v_optimizer = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)

        # 信念估计器
        if cfg.use_neural_belief:
            # 使用神经网络估计器 (轻量级在线版本)
            self.belief_estimator = BeliefEstimatorOnline(
                obs_dim=cfg.obs_dim,
                n_actions=cfg.n_actions,
                belief_dim=cfg.belief_dim,
                hidden_size=32,
            ).to(self.device)
            self.belief_optimizer = torch.optim.Adam(self.belief_estimator.parameters(), lr=1e-3)
        else:
            self.belief_estimator = None

        # 简单的信念追踪器 (始终使用，提供基础统计信念)
        self.belief_tracker = BeliefTracker(
            belief_dim=cfg.belief_dim,
            obs_history_window=16,
        )

        # 当前信念状态
        self.current_belief = np.zeros(cfg.belief_dim, dtype=np.float32)

        # 拉格朗日参数
        self.lambda_param = torch.tensor(cfg.lambda_init, device=self.device)
        self._lambda_int = torch.tensor(0.0, device=self.device)
        self._prev_Jc = torch.tensor(0.0, device=self.device)

        # 训练统计
        self._belief_loss_accum = 0.0
        self._belief_update_count = 0

    def update_belief(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        done: bool,
        obs_history: np.ndarray | None = None,
        step_info: Dict[str, Any] | None = None,
    ) -> np.ndarray:
        """更新信念状态。

        结合神经网络估计器和 BeliefTracker 的输出：
        - 神经网络提供基于观测序列的隐状态推断
        - BeliefTracker 提供基于统计的启发式信念

        Args:
            obs: 当前观测
            action: 执行的动作
            reward: 获得的奖励
            done: 是否结束
            obs_history: 观测历史 (window, obs_dim)，可选

        Returns:
            综合信念状态
        """
        # 使用 BeliefTracker 更新统计信念
        tracker_belief = self.belief_tracker.update(
            obs,
            action,
            reward,
            done,
            obs_history,
            step_info=step_info,
        )

        if self.cfg.use_neural_belief and self.belief_estimator is not None:
            # 神经网络信念估计
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            action_t = torch.as_tensor([action], dtype=torch.long, device=self.device)

            with torch.no_grad():
                neural_belief, _ = self.belief_estimator(obs_t, action_t)
                neural_belief = neural_belief.squeeze(0).cpu().numpy()

            # 融合：70% 神经网络 + 30% 统计信念
            self.current_belief = 0.7 * neural_belief + 0.3 * tracker_belief
        else:
            self.current_belief = tracker_belief

        return self.current_belief

    def train_belief_estimator(
        self,
        obs_history: np.ndarray,
        action_history: np.ndarray,
        target_belief: np.ndarray,
    ) -> float:
        """训练信念估计器 (如果启用)。

        使用 BeliefTracker 的输出作为伪标签训练神经网络。

        Args:
            obs_history: 历史观测 (seq, obs_dim)
            action_history: 历史动作 (seq,)
            target_belief: 目标信念 (belief_dim,)

        Returns:
            训练损失
        """
        if self.belief_estimator is None:
            return 0.0

        obs_t = torch.as_tensor(obs_history, dtype=torch.float32, device=self.device)
        action_t = torch.as_tensor(action_history, dtype=torch.long, device=self.device)
        target_t = torch.as_tensor(target_belief, dtype=torch.float32, device=self.device).view(1, -1)

        if obs_t.ndim != 2:
            raise ValueError(f"obs_history must have shape (seq, obs_dim), got {tuple(obs_t.shape)}")
        if action_t.ndim != 1:
            action_t = action_t.view(-1)
        if obs_t.shape[0] != action_t.shape[0]:
            raise ValueError(
                f"obs_history and action_history length mismatch: {obs_t.shape[0]} vs {action_t.shape[0]}"
            )
        if obs_t.shape[0] == 0:
            return 0.0

        self.belief_estimator.reset()
        pred_belief = None
        for step_obs, step_action in zip(obs_t, action_t):
            pred_belief, _ = self.belief_estimator(step_obs.unsqueeze(0), step_action.view(1))

        if pred_belief is None:
            return 0.0

        loss = nn.MSELoss()(pred_belief, target_t)

        self.belief_optimizer.zero_grad()
        loss.backward()
        self.belief_optimizer.step()

        self._belief_loss_accum += float(loss.item())
        self._belief_update_count += 1

        return float(loss.item())

    def get_belief_stats(self) -> dict:
        """获取信念估计统计信息。"""
        if self._belief_update_count > 0:
            avg_loss = self._belief_loss_accum / self._belief_update_count
        else:
            avg_loss = 0.0

        return {
            "belief_loss": avg_loss,
            "update_count": self._belief_update_count,
            "detection_risk": float(self.current_belief[0]) if len(self.current_belief) > 0 else 0.0,
            "honeypot_risk": float(self.current_belief[1]) if len(self.current_belief) > 1 else 0.0,
            "uncertainty": float(self.current_belief[2]) if len(self.current_belief) > 2 else 0.0,
        }

    def set_belief(self, belief: np.ndarray):
        """手动设置信念状态（用于从环境获取）。"""
        self.current_belief = belief.astype(np.float32)

    def reset_belief(self):
        """重置信念状态。"""
        self.belief_tracker.reset()
        if self.belief_estimator is not None:
            self.belief_estimator.reset()
        self.current_belief = np.zeros(self.belief_dim, dtype=np.float32)

    def select_action(
        self,
        obs: np.ndarray,
        action_mask: Optional[np.ndarray] = None,
        max_actions: Optional[int] = None,
        belief: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Sample an action from the current policy."""
        # 使用提供的信念或当前信念
        if belief is None:
            belief = self.current_belief

        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        belief_t = torch.as_tensor(belief, dtype=torch.float32, device=self.device).unsqueeze(0)

        with torch.no_grad():
            logits = self.actor(obs_t, belief_t)

            if max_actions is not None and max_actions < logits.shape[1]:
                logits = logits[:, :max_actions]
            elif max_actions is not None and max_actions > logits.shape[1]:
                padding = torch.full(
                    (logits.shape[0], max_actions - logits.shape[1]),
                    -1e9,
                    device=self.device,
                )
                logits = torch.cat([logits, padding], dim=1)

            if action_mask is not None:
                if max_actions is not None and len(action_mask) > max_actions:
                    action_mask = action_mask[:max_actions]
                elif max_actions is not None and len(action_mask) < max_actions:
                    padding_mask = np.zeros(max_actions - len(action_mask), dtype=bool)
                    action_mask = np.concatenate([action_mask, padding_mask])

                mask_t = torch.as_tensor(action_mask, dtype=torch.bool, device=self.device).view(1, -1)
                if mask_t.shape[1] == logits.shape[1]:
                    logits = logits.clone()
                    logits[~mask_t] = -1e9

            dist = Categorical(logits=logits)
            action = dist.sample()
            if max_actions is not None:
                action = torch.clamp(action, 0, max_actions - 1)

            logp = dist.log_prob(action)
            v_r, v_c = self.critic(obs_t, belief_t)

        return {
            "action": int(action.item()),
            "logp": float(logp.item()),
            "v_r": float(v_r.item()),
            "v_c": float(v_c.item()),
            "belief": belief.copy(),
        }

    @staticmethod
    def _compute_scene_aggregate_gap(
        cost: torch.Tensor,
        traj: Dict[str, np.ndarray],
        scene_limits: Dict[int, float] | None,
        default_limit: float,
    ) -> tuple[torch.Tensor, float]:
        if not scene_limits or "scene_id" not in traj:
            return cost.mean() - default_limit, float(default_limit)

        scene_ids_np = np.asarray(traj["scene_id"], dtype=np.int64)
        if scene_ids_np.size == 0:
            return cost.mean() - default_limit, float(default_limit)

        scene_ids = torch.as_tensor(scene_ids_np, dtype=torch.int64, device=cost.device)
        gaps: list[torch.Tensor] = []
        limits_used: list[float] = []

        for scene_id, limit in scene_limits.items():
            mask = scene_ids == int(scene_id)
            if not torch.any(mask):
                continue
            scene_cost = cost[mask].mean()
            limit_val = float(limit)
            gaps.append(scene_cost - limit_val)
            limits_used.append(limit_val)

        if not gaps:
            return cost.mean() - default_limit, float(default_limit)

        return torch.stack(gaps).mean(), float(np.mean(limits_used))

    def update(self, traj: Dict[str, np.ndarray], scene_limits: Dict[int, float] | None = None) -> Dict[str, float]:
        """Update agent from trajectory."""
        cfg = self.cfg

        obs = torch.as_tensor(traj["obs"], dtype=torch.float32, device=self.device)
        act = torch.as_tensor(traj["act"], dtype=torch.int64, device=self.device)
        logp_old = torch.as_tensor(traj["logp"], dtype=torch.float32, device=self.device)
        rew = torch.as_tensor(traj["rew"], dtype=torch.float32, device=self.device)
        cost = torch.as_tensor(traj["cost"], dtype=torch.float32, device=self.device)
        done = torch.as_tensor(traj["done"], dtype=torch.float32, device=self.device)
        next_obs = torch.as_tensor(traj["next_obs"], dtype=torch.float32, device=self.device)

        # 信念
        belief = torch.as_tensor(traj["belief"], dtype=torch.float32, device=self.device)
        next_belief = torch.as_tensor(traj["next_belief"], dtype=torch.float32, device=self.device)

        # 安全检查：替换 NaN/Inf 值
        obs = torch.where(torch.isfinite(obs), obs, torch.zeros_like(obs))
        next_obs = torch.where(torch.isfinite(next_obs), next_obs, torch.zeros_like(next_obs))
        belief = torch.where(torch.isfinite(belief), belief, torch.zeros_like(belief))
        next_belief = torch.where(torch.isfinite(next_belief), next_belief, torch.zeros_like(next_belief))
        rew = torch.where(torch.isfinite(rew), rew, torch.zeros_like(rew))
        cost = torch.where(torch.isfinite(cost), cost, torch.zeros_like(cost))

        self._ensure_finite("observations", obs)
        self._ensure_finite("next observations", next_obs)
        self._ensure_finite("rewards", rew)
        self._ensure_finite("costs", cost)
        self._ensure_finite("dones", done)
        self._ensure_finite("old log-probs", logp_old)
        self._ensure_finite("beliefs", belief)

        with torch.no_grad():
            v_r, v_c = self.critic(obs, belief)
            v_r_next, v_c_next = self.critic(next_obs, next_belief)
            
            # 替换 NaN/Inf 值（与 MDP 版本统一）
            v_r = torch.where(torch.isfinite(v_r), v_r, torch.zeros_like(v_r))
            v_c = torch.where(torch.isfinite(v_c), v_c, torch.zeros_like(v_c))
            v_r_next = torch.where(torch.isfinite(v_r_next), v_r_next, torch.zeros_like(v_r_next))
            v_c_next = torch.where(torch.isfinite(v_c_next), v_c_next, torch.zeros_like(v_c_next))

        adv_r, ret_r = self._gae(rew, done, v_r, v_r_next, cfg.gamma, cfg.lam)
        adv_c, ret_c = self._gae(cost, done, v_c, v_c_next, cfg.gamma, cfg.lam)

        # Advantage 归一化安全检查（与 MDP 版本统一）
        std_r = adv_r.std(unbiased=False)
        std_c = adv_c.std(unbiased=False)
        adv_r = (adv_r - adv_r.mean()) / (std_r if std_r > 1e-6 else 1.0)
        adv_c = (adv_c - adv_c.mean()) / (std_c if std_c > 1e-6 else 1.0)
        self._ensure_finite("normalized reward advantages", adv_r)
        self._ensure_finite("normalized cost advantages", adv_c)

        with torch.no_grad():
            lam_val = float(self.lambda_param.item())
            # 公平性修复：PPO 模式（无约束）使用固定学习率
            if cfg.use_constraint and cfg.use_invlin:
                eta = cfg.invlin_H1 / (lam_val + cfg.invlin_H2)
            elif cfg.use_constraint and cfg.use_invqua:
                eta = cfg.invqua_H1 / (lam_val + cfg.invqua_H2) ** 2
            else:
                eta = cfg.actor_lr  # PPO 模式使用固定学习率

        for pg in self.pi_optimizer.param_groups:
            pg["lr"] = eta

        for _ in range(cfg.train_pi_iters):
            logits = self.actor(obs, belief)
            max_action_in_batch = int(act.max().item()) + 1
            if max_action_in_batch < logits.shape[1]:
                logits = logits[:, :max_action_in_batch]

            dist = Categorical(logits=logits)
            logp = dist.log_prob(act)
            entropy = dist.entropy().mean()

            ratio = torch.exp(logp - logp_old)

            if cfg.use_constraint:
                lagrange_weight = self.lambda_param.detach() * cfg.cost_weight
                combined_adv = adv_r - lagrange_weight * adv_c
            else:
                combined_adv = adv_r

            clipped_ratio = torch.clamp(ratio, 1.0 - cfg.clip_ratio, 1.0 + cfg.clip_ratio)
            surrogate = torch.min(ratio * combined_adv, clipped_ratio * combined_adv)
            loss_pi_total = -surrogate.mean() - cfg.entropy_coef * entropy

            self.pi_optimizer.zero_grad()
            loss_pi_total.backward()
            self.pi_optimizer.step()

            with torch.no_grad():
                approx_kl = (logp_old - logp).mean().item()
            if approx_kl > 1.5 * cfg.target_kl:
                break

        for _ in range(cfg.train_v_iters):
            v_r_pred, v_c_pred = self.critic(obs, belief)
            loss_v_r = 0.5 * (ret_r - v_r_pred).pow(2).mean()
            loss_v_c = 0.5 * (ret_c - v_c_pred).pow(2).mean()
            loss_v = loss_v_r + loss_v_c * cfg.value_coef

            self.v_optimizer.zero_grad()
            loss_v.backward()
            
            # 梯度裁剪（与 MDP 版本统一）
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=0.5)
            
            self.v_optimizer.step()

        with torch.no_grad():
            J_c = cost.mean()
            constraint_gap, effective_limit = self._compute_scene_aggregate_gap(
                cost=cost,
                traj=traj,
                scene_limits=scene_limits,
                default_limit=cfg.cost_limit,
            )
            shield_pressure_mean = 0.0
            shield_aux_gap = 0.0
            if "shield_pressure" in traj and len(traj["shield_pressure"]) > 0:
                shield_pressure = torch.as_tensor(traj["shield_pressure"], dtype=torch.float32, device=self.device)
                shield_pressure = torch.where(torch.isfinite(shield_pressure), shield_pressure, torch.zeros_like(shield_pressure))
                shield_pressure_mean = float(shield_pressure.mean().item())
                shield_aux_gap = float(cfg.shield_lambda_beta * shield_pressure_mean)
            lambda_gap = constraint_gap + shield_aux_gap
            if cfg.use_constraint:
                g_k = lambda_gap
                self._lambda_int = torch.clamp(self._lambda_int + g_k, min=0.0)

                g_prev = self._prev_Jc
                deriv = g_k - g_prev

                lambda_new = (
                    cfg.pid_Kp * g_k
                    + cfg.pid_Ki * self._lambda_int
                    + cfg.pid_Kd * deriv
                )
                self.lambda_param = torch.clamp(lambda_new, min=0.0)
                self._prev_Jc = g_k.clone()

        return {
            "lambda": float(self.lambda_param.item()),
            "J_cost": float(J_c.item()),
            "J_reward": float(ret_r.mean().item()),
            "eta_actor": float(eta),
            "cost_limit": effective_limit,
            "constraint_gap": float(constraint_gap.item()),
            "lambda_gap": float(lambda_gap.item()),
            "shield_pressure_mean": float(shield_pressure_mean),
            "shield_aux_gap": float(shield_aux_gap),
        }

    def set_cost_limit(self, new_limit: float) -> None:
        self.cfg.cost_limit = float(new_limit)

    def get_cost_limit(self) -> float:
        return self.cfg.cost_limit

    @staticmethod
    def _gae(
        reward: torch.Tensor,
        done: torch.Tensor,
        value: torch.Tensor,
        value_next: torch.Tensor,
        gamma: float,
        lam: float,
    ):
        """Generalized Advantage Estimation."""
        horizon = reward.shape[0]
        adv = torch.zeros(horizon, device=reward.device)
        last_gae = 0.0
        for t in reversed(range(horizon)):
            nonterminal = 1.0 - done[t]
            delta = reward[t] + gamma * value_next[t] * nonterminal - value[t]
            last_gae = delta + gamma * lam * nonterminal * last_gae
            adv[t] = last_gae
        ret = adv + value
        return adv, ret

    @staticmethod
    def _ensure_finite(name: str, tensor: torch.Tensor) -> None:
        if tensor.numel() == 0:
            raise RuntimeError(f"{name} is empty (shape={tensor.shape})")
        
        if torch.isfinite(tensor).all():
            return

        bad_mask = ~torch.isfinite(tensor)
        bad_count = int(bad_mask.sum().item())
        sample = tensor[bad_mask][:5].detach().cpu().tolist()
        raise RuntimeError(
            f"{name} contain non-finite values "
            f"(count={bad_count}, sample={sample})"
        )

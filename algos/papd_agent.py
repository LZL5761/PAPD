from __future__ import annotations

"""PAPD agent for NASim.

This implementation keeps the original project structure while fixing two
important issues:

1. Cost now affects the actor update through a sample-wise constrained PPO
   objective instead of only changing lambda/lr.
2. The practical PAPD pieces from the paper remain in place:
   - adaptive actor LR (InvLin / InvQua)
   - PID-style Lagrange multiplier update
"""

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
import torch
import torch.optim as optim
from torch.distributions import Categorical

from algos.networks import ActorMLP, CriticMLP


@dataclass
class PAPDConfig:
    obs_dim: int
    n_actions: int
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


class PAPDAgent:
    def __init__(self, cfg: PAPDConfig) -> None:
        self.cfg = cfg
        self.device = torch.device(cfg.device)

        self.actor = ActorMLP(cfg.obs_dim, cfg.n_actions).to(self.device)
        self.critic = CriticMLP(cfg.obs_dim).to(self.device)

        self.pi_optimizer = optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.v_optimizer = optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)

        self.lambda_param = torch.tensor(cfg.lambda_init, device=self.device)
        self._lambda_int = torch.tensor(0.0, device=self.device)
        self._prev_Jc = torch.tensor(0.0, device=self.device)

    def select_action(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray | None = None,
        max_actions: int | None = None,
    ) -> Dict[str, Any]:
        """Sample an action from the current policy."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits = self.actor(obs_t)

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
            v_r, v_c = self.critic(obs_t)

        return {
            "action": int(action.item()),
            "logp": float(logp.item()),
            "v_r": float(v_r.item()),
            "v_c": float(v_c.item()),
        }

    def _compute_constraint_signal(
        self,
        cost: torch.Tensor,
        traj: Dict[str, np.ndarray],
        scene_limits: Dict[int, float] | None,
    ) -> tuple[torch.Tensor, float, str]:
        if not scene_limits or "scene_id" not in traj:
            J_c = cost.mean()
            return J_c, float(self.cfg.cost_limit), "global_mean"

        scene_ids_np = np.asarray(traj["scene_id"], dtype=np.int64)
        scene_ids = torch.as_tensor(scene_ids_np, dtype=torch.int64, device=self.device)
        unique_scene_ids = sorted(int(x) for x in np.unique(scene_ids_np))

        gaps: list[torch.Tensor] = []
        scene_cost_means: list[torch.Tensor] = []
        scene_limit_values: list[float] = []
        for scene_id in unique_scene_ids:
            if scene_id not in scene_limits:
                continue
            mask = scene_ids == scene_id
            if not torch.any(mask):
                continue
            scene_cost = cost[mask].mean()
            scene_limit = float(scene_limits[scene_id])
            gaps.append(scene_cost - scene_limit)
            scene_cost_means.append(scene_cost)
            scene_limit_values.append(scene_limit)

        if not gaps:
            J_c = cost.mean()
            return J_c, float(self.cfg.cost_limit), "global_mean"

        aggregated_gap = torch.stack(gaps).mean()
        aggregated_limit = float(sum(scene_limit_values) / len(scene_limit_values))
        aggregated_cost = torch.stack(scene_cost_means).mean()
        J_c = aggregated_gap + aggregated_limit
        return J_c, aggregated_limit, "per_scene_aggregate"

    def update(
        self,
        traj: Dict[str, np.ndarray],
        scene_limits: Dict[int, float] | None = None,
    ) -> Dict[str, float]:
        cfg = self.cfg

        obs = torch.as_tensor(traj["obs"], dtype=torch.float32, device=self.device)
        act = torch.as_tensor(traj["act"], dtype=torch.int64, device=self.device)
        logp_old = torch.as_tensor(traj["logp"], dtype=torch.float32, device=self.device)
        rew = torch.as_tensor(traj["rew"], dtype=torch.float32, device=self.device)
        cost = torch.as_tensor(traj["cost"], dtype=torch.float32, device=self.device)
        done = torch.as_tensor(traj["done"], dtype=torch.float32, device=self.device)
        next_obs = torch.as_tensor(traj["next_obs"], dtype=torch.float32, device=self.device)
        self._ensure_finite("trajectory observations", obs)
        self._ensure_finite("trajectory next observations", next_obs)
        self._ensure_finite("trajectory rewards", rew)
        self._ensure_finite("trajectory costs", cost)
        self._ensure_finite("trajectory dones", done)
        self._ensure_finite("trajectory old log-probs", logp_old)

        with torch.no_grad():
            v_r, v_c = self.critic(obs)
            v_r_next, v_c_next = self.critic(next_obs)
            self._ensure_finite("critic value predictions", v_r)
            self._ensure_finite("critic cost predictions", v_c)
            self._ensure_finite("critic next value predictions", v_r_next)
            self._ensure_finite("critic next cost predictions", v_c_next)

        adv_r, ret_r = self._gae(rew, done, v_r, v_r_next, cfg.gamma, cfg.lam)
        adv_c, ret_c = self._gae(cost, done, v_c, v_c_next, cfg.gamma, cfg.lam)
        self._ensure_finite("reward advantages", adv_r)
        self._ensure_finite("reward returns", ret_r)
        self._ensure_finite("cost advantages", adv_c)
        self._ensure_finite("cost returns", ret_c)

        # Keep reward/cost on comparable scales inside the PPO surrogate.
        adv_r = (adv_r - adv_r.mean()) / (adv_r.std(unbiased=False) + 1e-8)
        adv_c = (adv_c - adv_c.mean()) / (adv_c.std(unbiased=False) + 1e-8)
        self._ensure_finite("normalized reward advantages", adv_r)
        self._ensure_finite("normalized cost advantages", adv_c)

        with torch.no_grad():
            lam_val = float(self.lambda_param.item())
            if cfg.use_invlin:
                eta = cfg.invlin_H1 / (lam_val + cfg.invlin_H2)
            elif cfg.use_invqua:
                eta = cfg.invqua_H1 / (lam_val + cfg.invqua_H2) ** 2
            else:
                eta = cfg.actor_lr

        for pg in self.pi_optimizer.param_groups:
            pg["lr"] = eta

        for _ in range(cfg.train_pi_iters):
            logits = self.actor(obs)
            max_action_in_batch = int(act.max().item()) + 1
            if max_action_in_batch < logits.shape[1]:
                logits = logits[:, :max_action_in_batch]
            self._ensure_finite("actor logits", logits)

            dist = Categorical(logits=logits)
            logp = dist.log_prob(act)
            entropy = dist.entropy().mean()
            self._ensure_finite("actor log-probs", logp)
            self._ensure_finite("actor entropy", entropy)

            ratio = torch.exp(logp - logp_old)
            self._ensure_finite("importance-sampling ratio", ratio)
            if cfg.use_constraint:
                lagrange_weight = self.lambda_param.detach() * cfg.cost_weight
                combined_adv = adv_r - lagrange_weight * adv_c
            else:
                combined_adv = adv_r
            self._ensure_finite("combined policy advantages", combined_adv)

            clipped_ratio = torch.clamp(ratio, 1.0 - cfg.clip_ratio, 1.0 + cfg.clip_ratio)
            surrogate = torch.min(ratio * combined_adv, clipped_ratio * combined_adv)
            loss_pi_total = -surrogate.mean() - cfg.entropy_coef * entropy
            self._ensure_finite("policy loss", loss_pi_total)

            self.pi_optimizer.zero_grad()
            loss_pi_total.backward()
            self.pi_optimizer.step()

            with torch.no_grad():
                approx_kl = (logp_old - logp).mean().item()
            if approx_kl > 1.5 * cfg.target_kl:
                break

        for _ in range(cfg.train_v_iters):
            v_r_pred, v_c_pred = self.critic(obs)
            self._ensure_finite("critic reward predictions during update", v_r_pred)
            self._ensure_finite("critic cost predictions during update", v_c_pred)
            loss_v_r = 0.5 * (ret_r - v_r_pred).pow(2).mean()
            loss_v_c = 0.5 * (ret_c - v_c_pred).pow(2).mean()
            loss_v = loss_v_r + loss_v_c * cfg.value_coef
            self._ensure_finite("value loss", loss_v)

            self.v_optimizer.zero_grad()
            loss_v.backward()
            self.v_optimizer.step()

        with torch.no_grad():
            J_c, effective_cost_limit, constraint_mode = self._compute_constraint_signal(
                cost, traj, scene_limits
            )
            shield_pressure_mean = 0.0
            shield_aux_gap = 0.0
            if "shield_pressure" in traj and len(traj["shield_pressure"]) > 0:
                shield_pressure = torch.as_tensor(
                    traj["shield_pressure"], dtype=torch.float32, device=self.device
                )
                shield_pressure = torch.where(
                    torch.isfinite(shield_pressure),
                    shield_pressure,
                    torch.zeros_like(shield_pressure),
                )
                shield_pressure_mean = float(shield_pressure.mean().item())
                shield_aux_gap = float(cfg.shield_lambda_beta * shield_pressure_mean)
            if cfg.use_constraint:
                g_k = (J_c - effective_cost_limit) + shield_aux_gap
                self._lambda_int = torch.clamp(self._lambda_int + g_k, min=0.0)

                g_prev = self._prev_Jc - effective_cost_limit
                deriv = g_k - g_prev

                lambda_new = (
                    cfg.pid_Kp * g_k
                    + cfg.pid_Ki * self._lambda_int
                    + cfg.pid_Kd * deriv
                )
                self.lambda_param = torch.clamp(lambda_new, min=0.0)
                self._prev_Jc = J_c.clone()

        return {
            "lambda": float(self.lambda_param.item()),
            "J_cost": float(J_c.item()),
            "J_reward": float(ret_r.mean().item()),
            "eta_actor": float(eta),
            "cost_limit": effective_cost_limit,
            "constraint_mode": constraint_mode,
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generalized Advantage Estimation for a flattened trajectory."""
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
        if torch.isfinite(tensor).all():
            return

        bad_mask = ~torch.isfinite(tensor)
        bad_count = int(bad_mask.sum().item())
        sample = tensor[bad_mask][:5].detach().cpu().tolist()
        raise RuntimeError(
            f"{name} contain non-finite values "
            f"(count={bad_count}, sample={sample})"
        )

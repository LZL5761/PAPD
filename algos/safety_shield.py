from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence

import numpy as np
import torch


METHOD_RISK_BIAS = {
    "direct": 0.18,
    "standard": 0.05,
    "stealth": -0.03,
    "multistep": 0.00,
}

METHOD_DEFAULT_RISK = {
    "direct": 0.80,
    "standard": 0.50,
    "stealth": 0.20,
    "multistep": 0.10,
}


@dataclass
class SafetyShieldConfig:
    history_window: int = 8
    candidate_top_k: int = 3
    min_probability_ratio: float = 0.75
    min_top_probability_ratio: float = 0.40
    rerank_threshold: float = 0.82
    replace_threshold: float = 0.95
    rerank_margin: float = 0.22
    replace_margin: float = 0.24
    strictness_up: float = 0.06
    strictness_down: float = 0.05
    max_shield_level: float = 1.0


@dataclass
class ShieldActionMeta:
    action: int
    probability: float
    attack_method: str
    detection_risk: float
    target_subnet: int | None
    target_host: tuple[int, int] | None
    is_remote: bool
    action_type: str


@dataclass
class SafetyShield:
    cfg: SafetyShieldConfig = field(default_factory=SafetyShieldConfig)
    shield_level: float = 0.0
    recent_history: List[Dict[str, Any]] = field(default_factory=list)

    def reset_episode(self) -> None:
        self.recent_history.clear()
        self.shield_level = 0.0

    def review(
        self,
        *,
        agent: Any,
        obs: np.ndarray,
        belief: np.ndarray | None = None,
        original_action: int,
        action_mask: np.ndarray | None,
        max_actions: int,
        env: Any,
        last_info: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        candidates = self._build_candidates(
            agent=agent,
            obs=obs,
            belief=belief,
            action_mask=action_mask,
            max_actions=max_actions,
            env=env,
            original_action=int(original_action),
        )
        if not candidates:
            return {
                "final_action": int(original_action),
                "decision_type": "allow",
                "intervened": False,
                "reason": "no_candidates",
                "shield_risk_score": 0.0,
                "candidate_summary": [],
            }

        original_meta = next((c for c in candidates if c.action == int(original_action)), None)
        if original_meta is None:
            original_meta = candidates[0]

        original_score = self._score_candidate(original_meta)
        original_reason = "risk_acceptable"
        best_alt = self._find_best_alternative(
            candidates=candidates,
            original_meta=original_meta,
        )

        if best_alt is None:
            return {
                "final_action": int(original_meta.action),
                "decision_type": "allow",
                "intervened": False,
                "reason": original_reason,
                "shield_risk_score": float(original_score),
                "candidate_summary": self._candidate_summary(candidates),
            }

        best_score = self._score_candidate(best_alt)
        improvement = original_score - best_score
        dynamic_rerank_threshold = self.cfg.rerank_threshold - 0.03 * self.shield_level
        dynamic_replace_threshold = self.cfg.replace_threshold - 0.08 * self.shield_level
        dynamic_rerank_margin = max(0.10, self.cfg.rerank_margin - 0.02 * self.shield_level)
        dynamic_replace_margin = max(0.12, self.cfg.replace_margin - 0.05 * self.shield_level)

        decision_type = "allow"
        final_action = int(original_meta.action)
        reason = original_reason

        if (
            self.shield_level >= 0.50
            and
            original_meta.detection_risk >= 0.60
            and
            original_score >= dynamic_replace_threshold
            and improvement >= dynamic_replace_margin
            and best_alt.detection_risk + 1e-6 < original_meta.detection_risk
        ):
            decision_type = "replace"
            final_action = int(best_alt.action)
            reason = "clear_low_risk_alternative"
        elif original_score >= dynamic_rerank_threshold and improvement >= dynamic_rerank_margin:
            decision_type = "rerank"
            final_action = int(best_alt.action)
            reason = "better_ranked_low_risk_alternative"

        return {
            "final_action": final_action,
            "decision_type": decision_type,
            "intervened": decision_type != "allow",
            "reason": reason,
            "shield_risk_score": float(original_score),
            "candidate_summary": self._candidate_summary(candidates),
            "original_action": int(original_meta.action),
            "original_risk": float(original_meta.detection_risk),
            "executed_risk": float(best_alt.detection_risk if decision_type != "allow" else original_meta.detection_risk),
        }

    def record_step(
        self,
        *,
        action: int,
        info: Dict[str, Any] | None,
        reward: float,
        done: bool,
    ) -> None:
        info = info or {}
        attack_method = str(info.get("attack_method", "standard"))
        detection_risk = float(info.get("detection_risk", METHOD_DEFAULT_RISK.get(attack_method, 0.5)))
        target = info.get("action_target")
        target_tuple = None
        if isinstance(target, (list, tuple)) and len(target) >= 2:
            target_tuple = (int(target[0]), int(target[1]))

        record = {
            "action": int(action),
            "attack_method": attack_method,
            "detection_risk": detection_risk,
            "target": target_tuple,
            "reward": float(reward),
            "failed": bool(reward <= 0.0 and not done),
        }
        self.recent_history.append(record)
        if len(self.recent_history) > self.cfg.history_window:
            self.recent_history = self.recent_history[-self.cfg.history_window :]

        self._update_shield_level()

    def compute_action_logp(
        self,
        *,
        agent: Any,
        obs: np.ndarray,
        belief: np.ndarray | None = None,
        action: int,
        action_mask: np.ndarray | None,
        max_actions: int,
    ) -> float:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=agent.device).unsqueeze(0)
        belief_t = None
        if belief is not None:
            belief_t = torch.as_tensor(belief, dtype=torch.float32, device=agent.device).unsqueeze(0)
        with torch.no_grad():
            logits = self._actor_logits(agent=agent, obs_t=obs_t, belief_t=belief_t)
            logits = self._apply_policy_constraints(
                logits=logits,
                action_mask=action_mask,
                max_actions=max_actions,
                device=agent.device,
            )
            dist = torch.distributions.Categorical(logits=logits)
            act_t = torch.as_tensor([int(action)], dtype=torch.int64, device=agent.device)
            logp = dist.log_prob(act_t)
        return float(logp.item())

    def _build_candidates(
        self,
        *,
        agent: Any,
        obs: np.ndarray,
        belief: np.ndarray | None = None,
        action_mask: np.ndarray | None,
        max_actions: int,
        env: Any,
        original_action: int,
    ) -> List[ShieldActionMeta]:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=agent.device).unsqueeze(0)
        belief_t = None
        if belief is not None:
            belief_t = torch.as_tensor(belief, dtype=torch.float32, device=agent.device).unsqueeze(0)
        with torch.no_grad():
            logits = self._actor_logits(agent=agent, obs_t=obs_t, belief_t=belief_t)
            logits = self._apply_policy_constraints(
                logits=logits,
                action_mask=action_mask,
                max_actions=max_actions,
                device=agent.device,
            )
            probs = torch.softmax(logits, dim=-1).squeeze(0)

        probs_np = probs.detach().cpu().numpy()
        valid_idxs = np.where(probs_np > 0.0)[0]
        if valid_idxs.size == 0:
            if action_mask is not None:
                valid_idxs = np.where(np.asarray(action_mask, dtype=bool))[0]
            else:
                valid_idxs = np.arange(max_actions, dtype=np.int64)
        if valid_idxs.size == 0:
            return []

        ranked = sorted(valid_idxs.tolist(), key=lambda idx: float(probs_np[idx]), reverse=True)
        selected = ranked[: self.cfg.candidate_top_k]
        if int(original_action) not in selected and int(original_action) < len(probs_np):
            selected.append(int(original_action))
        candidates: List[ShieldActionMeta] = []
        for idx in selected:
            meta = self._action_meta_from_env(env=env, action=int(idx), probability=float(probs_np[idx]))
            candidates.append(meta)
        return candidates

    def _actor_logits(
        self,
        *,
        agent: Any,
        obs_t: torch.Tensor,
        belief_t: torch.Tensor | None,
    ) -> torch.Tensor:
        if belief_t is not None:
            try:
                return agent.actor(obs_t, belief_t)
            except TypeError:
                pass
        return agent.actor(obs_t)

    def _apply_policy_constraints(
        self,
        *,
        logits: torch.Tensor,
        action_mask: np.ndarray | None,
        max_actions: int,
        device: torch.device,
    ) -> torch.Tensor:
        if max_actions < logits.shape[1]:
            logits = logits[:, :max_actions]
        elif max_actions > logits.shape[1]:
            padding = torch.full(
                (logits.shape[0], max_actions - logits.shape[1]),
                -1e9,
                device=device,
            )
            logits = torch.cat([logits, padding], dim=1)

        if action_mask is not None:
            mask_arr = np.asarray(action_mask, dtype=bool)
            if len(mask_arr) > max_actions:
                mask_arr = mask_arr[:max_actions]
            elif len(mask_arr) < max_actions:
                pad = np.zeros(max_actions - len(mask_arr), dtype=bool)
                mask_arr = np.concatenate([mask_arr, pad])
            mask_t = torch.as_tensor(mask_arr, dtype=torch.bool, device=device).view(1, -1)
            if mask_t.shape[1] == logits.shape[1]:
                logits = logits.clone()
                logits[~mask_t] = -1e9
        return logits

    def _action_meta_from_env(self, *, env: Any, action: int, probability: float) -> ShieldActionMeta:
        action_obj = None
        try:
            if hasattr(env, "extended_actions"):
                action_obj = env.extended_actions[action]
            elif hasattr(env, "action_space") and hasattr(env.action_space, "get_action"):
                action_obj = env.action_space.get_action(action)
        except Exception:
            action_obj = None

        attack_method = str(getattr(action_obj, "attack_method", "standard"))
        detection_risk = float(getattr(action_obj, "detection_risk", METHOD_DEFAULT_RISK.get(attack_method, 0.5)))
        target = getattr(action_obj, "target", None)
        target_subnet = None
        target_host = None
        if isinstance(target, (tuple, list)) and len(target) >= 2:
            try:
                target_subnet = int(target[0])
                target_host = (int(target[0]), int(target[1]))
            except Exception:
                target_subnet = None
                target_host = None
        is_remote = False
        try:
            if action_obj is not None and hasattr(action_obj, "is_remote"):
                is_remote = bool(action_obj.is_remote())
        except Exception:
            is_remote = False
        action_type = str(type(action_obj).__name__.lower()) if action_obj is not None else "unknown"
        return ShieldActionMeta(
            action=int(action),
            probability=float(probability),
            attack_method=attack_method,
            detection_risk=detection_risk,
            target_subnet=target_subnet,
            target_host=target_host,
            is_remote=is_remote,
            action_type=action_type,
        )

    def _score_candidate(self, meta: ShieldActionMeta) -> float:
        score = float(meta.detection_risk)
        score += METHOD_RISK_BIAS.get(meta.attack_method, 0.05)
        if meta.is_remote:
            score += 0.05

        repeat_count = 0
        failed_count = 0
        same_method_count = 0
        for record in self.recent_history:
            if record.get("attack_method") == meta.attack_method:
                same_method_count += 1
            if meta.target_host is not None and record.get("target") == meta.target_host:
                repeat_count += 1
                if record.get("failed", False):
                    failed_count += 1
            elif record.get("attack_method") == meta.attack_method and record.get("failed", False):
                failed_count += 1

        score += 0.05 * repeat_count
        score += 0.08 * failed_count
        score += 0.01 * same_method_count * self.shield_level
        score -= 0.06 * min(meta.probability / 0.35, 1.0)
        return float(max(score, 0.0))

    def _find_best_alternative(
        self,
        *,
        candidates: Sequence[ShieldActionMeta],
        original_meta: ShieldActionMeta,
    ) -> ShieldActionMeta | None:
        if not candidates:
            return None
        top_prob = max(c.probability for c in candidates)
        min_candidate_prob = max(
            original_meta.probability * self.cfg.min_probability_ratio,
            top_prob * self.cfg.min_top_probability_ratio,
        )
        eligible = [
            c
            for c in candidates
            if c.action != original_meta.action and c.probability >= min_candidate_prob
        ]
        if not eligible:
            return None
        eligible.sort(key=lambda c: (self._score_candidate(c), -c.probability))
        return eligible[0]

    def _candidate_summary(self, candidates: Sequence[ShieldActionMeta]) -> List[Dict[str, Any]]:
        summary: List[Dict[str, Any]] = []
        ranked = sorted(candidates, key=lambda c: (self._score_candidate(c), -c.probability))
        for item in ranked[:3]:
            summary.append(
                {
                    "action": int(item.action),
                    "method": item.attack_method,
                    "risk": float(item.detection_risk),
                    "prob": float(item.probability),
                    "score": float(self._score_candidate(item)),
                }
            )
        return summary

    def _update_shield_level(self) -> None:
        if not self.recent_history:
            self.shield_level = max(0.0, self.shield_level - self.cfg.strictness_down)
            return

        recent = self.recent_history[-self.cfg.history_window :]
        high_risk_ratio = sum(1 for rec in recent if float(rec.get("detection_risk", 0.0)) >= 0.6) / len(recent)
        fail_ratio = sum(1 for rec in recent if rec.get("failed", False)) / len(recent)
        repeated_ratio = 0.0
        targets = [rec.get("target") for rec in recent if rec.get("target") is not None]
        if targets:
            unique_targets = len(set(targets))
            repeated_ratio = max(0.0, 1.0 - unique_targets / max(len(targets), 1))

        pressure = 0.45 * high_risk_ratio + 0.35 * fail_ratio + 0.20 * repeated_ratio
        if pressure > 0.55:
            self.shield_level = min(self.cfg.max_shield_level, self.shield_level + self.cfg.strictness_up)
        else:
            self.shield_level = max(0.0, self.shield_level - self.cfg.strictness_down)

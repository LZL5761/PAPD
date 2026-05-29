from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Sequence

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


@dataclass(frozen=True)
class ShieldModeProfile:
    candidate_top_k: int
    min_probability_ratio: float
    min_top_probability_ratio: float
    rerank_threshold: float
    rerank_margin: float
    replace_enabled: bool = False
    replace_threshold: float = 0.95
    replace_margin: float = 0.24


@dataclass
class SafetyShieldConfig:
    history_window: int = 8
    min_mode_dwell_steps: int = 4
    high_risk_cutoff: float = 0.65
    relaxed_to_normal_pressure: float = 0.32
    normal_to_guarded_pressure: float = 0.70
    normal_to_relaxed_pressure: float = 0.26
    guarded_to_normal_pressure: float = 0.54
    relaxed_to_normal_spike: float = 0.55
    normal_to_guarded_spike: float = 0.80
    normal_to_relaxed_spike: float = 0.48
    guarded_to_normal_spike: float = 0.62
    belief_score_enabled: bool = False
    belief_detection_score_weight: float = 0.0
    belief_uncertainty_score_weight: float = 0.0
    belief_alert_score_weight: float = 0.0
    belief_target_pressure_score_weight: float = 0.0
    belief_ambiguity_score_weight: float = 0.0
    mode_profiles: Dict[str, ShieldModeProfile] = field(
        default_factory=lambda: {
            "relaxed": ShieldModeProfile(
                candidate_top_k=2,
                min_probability_ratio=0.88,
                min_top_probability_ratio=0.56,
                rerank_threshold=0.94,
                rerank_margin=0.32,
                replace_enabled=False,
            ),
            "normal": ShieldModeProfile(
                candidate_top_k=3,
                min_probability_ratio=0.86,
                min_top_probability_ratio=0.54,
                rerank_threshold=0.91,
                rerank_margin=0.28,
                replace_enabled=False,
            ),
            "guarded": ShieldModeProfile(
                candidate_top_k=3,
                min_probability_ratio=0.78,
                min_top_probability_ratio=0.46,
                rerank_threshold=0.84,
                rerank_margin=0.24,
                replace_enabled=True,
                replace_threshold=0.95,
                replace_margin=0.30,
            ),
        }
    )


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
    recent_history: List[Dict[str, Any]] = field(default_factory=list)
    mode: str = "normal"
    steps_since_switch: int = 0
    mode_step_counts: Dict[str, int] = field(
        default_factory=lambda: {"relaxed": 0, "normal": 0, "guarded": 0}
    )
    mode_switches: int = 0
    guarded_replace_count: int = 0

    def reset_episode(self) -> None:
        self.recent_history.clear()
        self.mode = "normal"
        self.steps_since_switch = 0
        self.mode_step_counts = {"relaxed": 0, "normal": 0, "guarded": 0}
        self.mode_switches = 0
        self.guarded_replace_count = 0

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
        profile = self._current_profile()
        candidates = self._build_candidates(
            agent=agent,
            obs=obs,
            belief=belief,
            action_mask=action_mask,
            max_actions=max_actions,
            env=env,
            original_action=int(original_action),
            candidate_top_k=profile.candidate_top_k,
        )
        if not candidates:
            return {
                "final_action": int(original_action),
                "decision_type": "allow",
                "intervened": False,
                "reason": "no_candidates",
                "shield_risk_score": 0.0,
                "candidate_summary": [],
                "mode": self.mode,
            }

        original_meta = next((c for c in candidates if c.action == int(original_action)), None)
        if original_meta is None:
            original_meta = candidates[0]

        original_score = self._score_candidate(original_meta, belief=belief)
        original_reason = "risk_acceptable"
        best_alt = self._find_best_alternative(
            candidates=candidates,
            original_meta=original_meta,
            min_probability_ratio=profile.min_probability_ratio,
            min_top_probability_ratio=profile.min_top_probability_ratio,
            belief=belief,
        )

        if best_alt is None:
            return {
                "final_action": int(original_meta.action),
                "decision_type": "allow",
                "intervened": False,
                "reason": original_reason,
                "shield_risk_score": float(original_score),
                "candidate_summary": self._candidate_summary(candidates, belief=belief),
                "original_action": int(original_meta.action),
                "original_risk": float(original_meta.detection_risk),
                "executed_risk": float(original_meta.detection_risk),
                "mode": self.mode,
            }

        best_score = self._score_candidate(best_alt, belief=belief)
        improvement = original_score - best_score

        decision_type = "allow"
        final_action = int(original_meta.action)
        reason = original_reason

        if (
            profile.replace_enabled
            and original_meta.detection_risk >= self.cfg.high_risk_cutoff
            and original_score >= profile.replace_threshold
            and improvement >= profile.replace_margin
            and best_alt.detection_risk + 1e-6 < original_meta.detection_risk
        ):
            decision_type = "replace"
            final_action = int(best_alt.action)
            reason = "guarded_clear_low_risk_alternative"
            if self.mode == "guarded":
                self.guarded_replace_count += 1
        elif original_score >= profile.rerank_threshold and improvement >= profile.rerank_margin:
            decision_type = "rerank"
            final_action = int(best_alt.action)
            reason = "better_ranked_low_risk_alternative"

        return {
            "final_action": final_action,
            "decision_type": decision_type,
            "intervened": decision_type != "allow",
            "reason": reason,
            "shield_risk_score": float(original_score),
            "candidate_summary": self._candidate_summary(candidates, belief=belief),
            "original_action": int(original_meta.action),
            "original_risk": float(original_meta.detection_risk),
            "executed_risk": float(best_alt.detection_risk if decision_type != "allow" else original_meta.detection_risk),
            "mode": self.mode,
        }

    def record_step(
        self,
        *,
        action: int,
        info: Dict[str, Any] | None,
        reward: float,
        done: bool,
        belief: np.ndarray | None = None,
        decision_type: str = "allow",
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
            "intervened": decision_type != "allow",
            "decision_type": str(decision_type),
            "belief_detection": float(belief[0]) if belief is not None and len(belief) >= 1 else 0.0,
            "belief_honeypot": float(belief[1]) if belief is not None and len(belief) >= 2 else 0.0,
            "belief_uncertainty": float(belief[2]) if belief is not None and len(belief) >= 3 else 0.0,
            "belief_alert_proxy": float(belief[5]) if belief is not None and len(belief) >= 6 else 0.0,
            "belief_target_pressure": float(belief[7]) if belief is not None and len(belief) >= 8 else 0.0,
            "belief_ambiguity": float(belief[9]) if belief is not None and len(belief) >= 10 else 0.0,
        }
        self.recent_history.append(record)
        if len(self.recent_history) > self.cfg.history_window:
            self.recent_history = self.recent_history[-self.cfg.history_window :]

        self.mode_step_counts[self.mode] = self.mode_step_counts.get(self.mode, 0) + 1
        self.steps_since_switch += 1
        self._update_mode()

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

    def get_runtime_stats(self) -> Dict[str, float]:
        total_steps = max(1, sum(self.mode_step_counts.values()))
        guarded_steps = max(1, self.mode_step_counts.get("guarded", 0))
        return {
            "shield_mode_relaxed_rate": float(self.mode_step_counts.get("relaxed", 0) / total_steps),
            "shield_mode_normal_rate": float(self.mode_step_counts.get("normal", 0) / total_steps),
            "shield_mode_guarded_rate": float(self.mode_step_counts.get("guarded", 0) / total_steps),
            "shield_mode_switches": float(self.mode_switches),
            "shield_replace_rate_guarded_only": float(self.guarded_replace_count / guarded_steps),
        }

    def _current_profile(self) -> ShieldModeProfile:
        return self.cfg.mode_profiles[self.mode]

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
        candidate_top_k: int,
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
        selected = ranked[:candidate_top_k]
        if int(original_action) not in selected and int(original_action) < len(probs_np):
            selected.append(int(original_action))

        candidates: List[ShieldActionMeta] = []
        for idx in selected:
            candidates.append(self._action_meta_from_env(env=env, action=int(idx), probability=float(probs_np[idx])))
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
            padding = torch.full((logits.shape[0], max_actions - logits.shape[1]), -1e9, device=device)
            logits = torch.cat([logits, padding], dim=1)

        if action_mask is not None:
            mask_arr = np.asarray(action_mask, dtype=bool)
            if len(mask_arr) > max_actions:
                mask_arr = mask_arr[:max_actions]
            elif len(mask_arr) < max_actions:
                mask_arr = np.concatenate([mask_arr, np.zeros(max_actions - len(mask_arr), dtype=bool)])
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

    def _score_candidate(self, meta: ShieldActionMeta, belief: np.ndarray | None = None) -> float:
        score = float(meta.detection_risk)
        score += METHOD_RISK_BIAS.get(meta.attack_method, 0.05)
        if meta.is_remote:
            score += 0.05
        score += self._belief_score_adjustment(belief)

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
        score += 0.01 * same_method_count
        score -= 0.06 * min(meta.probability / 0.35, 1.0)
        return float(max(score, 0.0))

    def _belief_score_adjustment(self, belief: np.ndarray | None) -> float:
        if not self.cfg.belief_score_enabled or belief is None:
            return 0.0
        return float(
            self.cfg.belief_detection_score_weight * self._belief_component(belief, 0)
            + self.cfg.belief_uncertainty_score_weight * self._belief_component(belief, 2)
            + self.cfg.belief_alert_score_weight * self._belief_component(belief, 5)
            + self.cfg.belief_target_pressure_score_weight * self._belief_component(belief, 7)
            + self.cfg.belief_ambiguity_score_weight * self._belief_component(belief, 9)
        )

    @staticmethod
    def _belief_component(belief: np.ndarray, idx: int) -> float:
        arr = np.asarray(belief, dtype=np.float32).reshape(-1)
        if idx >= arr.size:
            return 0.0
        return float(np.clip(arr[idx], 0.0, 1.0))

    def _find_best_alternative(
        self,
        *,
        candidates: Sequence[ShieldActionMeta],
        original_meta: ShieldActionMeta,
        min_probability_ratio: float,
        min_top_probability_ratio: float,
        belief: np.ndarray | None = None,
    ) -> ShieldActionMeta | None:
        if not candidates:
            return None
        top_prob = max(c.probability for c in candidates)
        min_candidate_prob = max(
            original_meta.probability * min_probability_ratio,
            top_prob * min_top_probability_ratio,
        )
        eligible = [
            c
            for c in candidates
            if c.action != original_meta.action and c.probability >= min_candidate_prob
        ]
        if not eligible:
            return None
        eligible.sort(key=lambda c: (self._score_candidate(c, belief=belief), -c.probability))
        return eligible[0]

    def _candidate_summary(
        self,
        candidates: Sequence[ShieldActionMeta],
        belief: np.ndarray | None = None,
    ) -> List[Dict[str, Any]]:
        summary: List[Dict[str, Any]] = []
        ranked = sorted(candidates, key=lambda c: (self._score_candidate(c, belief=belief), -c.probability))
        for item in ranked[:3]:
            summary.append(
                {
                    "action": int(item.action),
                    "method": item.attack_method,
                    "risk": float(item.detection_risk),
                    "prob": float(item.probability),
                    "score": float(self._score_candidate(item, belief=belief)),
                }
            )
        return summary

    def _update_mode(self) -> None:
        if not self.recent_history or self.steps_since_switch < self.cfg.min_mode_dwell_steps:
            return

        recent = self.recent_history[-self.cfg.history_window :]
        high_risk_ratio = sum(
            1 for rec in recent if float(rec.get("detection_risk", 0.0)) >= self.cfg.high_risk_cutoff
        ) / len(recent)
        fail_ratio = sum(1 for rec in recent if rec.get("failed", False)) / len(recent)

        repeat_ratio = 0.0
        targets = [rec.get("target") for rec in recent if rec.get("target") is not None]
        if targets:
            repeat_ratio = max(0.0, 1.0 - len(set(targets)) / max(len(targets), 1))

        belief_pressure = 0.0
        uncertainty_pressure = 0.0
        intervention_ratio = 0.0
        if recent:
            belief_pressure = sum(
                max(float(rec.get("belief_detection", 0.0)), float(rec.get("belief_honeypot", 0.0)))
                for rec in recent
            ) / len(recent)
            uncertainty_pressure = sum(float(rec.get("belief_uncertainty", 0.0)) for rec in recent) / len(recent)
            intervention_ratio = sum(1 for rec in recent if rec.get("intervened", False)) / len(recent)

        # 先看稳定压力均值，再看局部尖峰。POMDP 下很多“需要切档”的时刻
        # 不是长期高压，而是短窗口内突然出现高 uncertainty / 高 belief risk /
        # 高频干预，因此只看均值会塌成单一 normal 档。
        pressure_mean = (
            0.22 * high_risk_ratio
            + 0.16 * fail_ratio
            + 0.10 * repeat_ratio
            + 0.24 * belief_pressure
            + 0.18 * uncertainty_pressure
            + 0.10 * intervention_ratio
        )
        pressure_mean = float(np.clip(pressure_mean, 0.0, 1.0))

        per_step_pressure: list[float] = []
        for rec in recent:
            local_belief = max(
                float(rec.get("belief_detection", 0.0)),
                float(rec.get("belief_honeypot", 0.0)),
            )
            local_uncertainty = float(rec.get("belief_uncertainty", 0.0))
            local_intervened = 1.0 if rec.get("intervened", False) else 0.0
            local_failed = 1.0 if rec.get("failed", False) else 0.0
            local_high_risk = 1.0 if float(rec.get("detection_risk", 0.0)) >= self.cfg.high_risk_cutoff else 0.0
            local_repeat = 1.0 if rec.get("target") in targets and len(targets) > 1 else 0.0
            local_pressure = (
                0.26 * local_high_risk
                + 0.18 * local_failed
                + 0.08 * local_repeat
                + 0.24 * local_belief
                + 0.14 * local_uncertainty
                + 0.10 * local_intervened
            )
            per_step_pressure.append(float(np.clip(local_pressure, 0.0, 1.0)))

        pressure_spike = max(per_step_pressure) if per_step_pressure else pressure_mean

        next_mode = self.mode
        if self.mode == "relaxed":
            if pressure_mean >= self.cfg.relaxed_to_normal_pressure or pressure_spike >= self.cfg.relaxed_to_normal_spike:
                next_mode = "normal"
        elif self.mode == "normal":
            if pressure_mean >= self.cfg.normal_to_guarded_pressure or pressure_spike >= self.cfg.normal_to_guarded_spike:
                next_mode = "guarded"
            elif pressure_mean <= self.cfg.normal_to_relaxed_pressure and pressure_spike <= self.cfg.normal_to_relaxed_spike:
                next_mode = "relaxed"
        elif self.mode == "guarded":
            if pressure_mean <= self.cfg.guarded_to_normal_pressure and pressure_spike <= self.cfg.guarded_to_normal_spike:
                next_mode = "normal"

        if next_mode != self.mode:
            self.mode = next_mode
            self.mode_switches += 1
            self.steps_since_switch = 0

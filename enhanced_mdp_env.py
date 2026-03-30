"""Multi-path attack wrapper for NASim.

Key idea:
- keep the original NASim action semantics
- expand selected high-value exploit actions into multiple attack styles
- expose per-action detection risk to the training loop

This version also fixes a gap in the previous implementation: when an extended
exploit changes the action cost (for example `multistep`), the temporary cost is
now applied to the underlying NASim action during execution, not just stored in
metadata.
"""

from __future__ import annotations

from typing import Any, Dict, List

import gymnasium as gym
import numpy as np
from nasim.envs.action import Exploit
from nasim.envs.environment import NASimEnv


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


class MultiPathNasimEnv(gym.Env):
    """Expose multiple attack styles for selected NASim exploits."""

    def __init__(self, base_env: NASimEnv, enable_multi_path: bool = True, verbose: bool = True):
        super().__init__()
        self.base_env = base_env
        self.enable_multi_path = enable_multi_path
        self.verbose = verbose

        self.original_actions = self._get_original_actions()
        self.extended_actions = (
            self._create_extended_actions() if enable_multi_path else self.original_actions.copy()
        )
        self.action_mapping = self._create_action_mapping()

        self.action_space = gym.spaces.Discrete(len(self.extended_actions))
        self.observation_space = base_env.observation_space
        self._topology_info = self._extract_topology_info()

        if self.verbose:
            print(
                "[MultiPath] initialized:"
                f" original={len(self.original_actions)},"
                f" extended={len(self.extended_actions)},"
                f" mapped={len(self.action_mapping)}"
            )

    def _get_original_actions(self) -> List[Any]:
        actions: List[Any] = []
        for idx in range(self.base_env.action_space.n):
            try:
                actions.append(self.base_env.action_space.get_action(idx))
            except Exception:
                continue
        return actions

    def _create_extended_actions(self) -> List[Any]:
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

    def reset(self, **kwargs):
        obs, info = self.base_env.reset(**kwargs)
        info = dict(info or {})
        info.setdefault("topology", self._topology_info)
        return obs, info

    def step(self, action: int):
        if action >= len(self.extended_actions):
            raise ValueError(f"Invalid action {action}, max is {len(self.extended_actions) - 1}")

        original_action_idx = self.action_mapping.get(action, 0)
        extended_action = self.extended_actions[action]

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

        if len(result) == 4:
            obs, reward, done, info = result
            done_goal = done
            done_step_limit = False
        elif len(result) == 5:
            obs, reward, done_goal, done_step_limit, info = result
        else:
            raise ValueError(f"Unexpected step result length: {len(result)}")

        done = bool(done_goal or done_step_limit)
        info = dict(info or {})
        info["extended_action_id"] = action
        info["attack_method"] = getattr(extended_action, "attack_method", "standard")
        info["detection_risk"] = getattr(extended_action, "detection_risk", 0.5)

        return obs, reward, done, info

    def get_action_mask(self) -> np.ndarray:
        if hasattr(self.base_env, "get_action_mask"):
            base_mask = self.base_env.get_action_mask()
            extended_mask = np.zeros(len(self.extended_actions), dtype=bool)
            for ext_idx in range(len(self.extended_actions)):
                orig_idx = self.action_mapping.get(ext_idx, 0)
                if orig_idx < len(base_mask):
                    extended_mask[ext_idx] = base_mask[orig_idx]
                else:
                    extended_mask[ext_idx] = True
            return extended_mask.astype(np.int64)
        return np.ones(len(self.extended_actions), dtype=np.int64)

    def get_extended_action(self, action_id: int):
        if action_id >= len(self.extended_actions):
            raise ValueError(f"Invalid action {action_id}, max is {len(self.extended_actions) - 1}")
        return self.extended_actions[action_id]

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

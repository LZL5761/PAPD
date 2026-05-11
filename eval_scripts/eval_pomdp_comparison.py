"""
POMDP 鐜涓嬬殑 PPO vs PAPD 瀵规瘮璇勪及鑴氭湰

鍙傝€?MDP 鐗堟湰璁捐锛岄拡瀵?POMDP 鐜澧炲姞浜嗭細
1. 淇″康鐘舵€佽瘎浼帮紙detection, honeypot, uncertainty, stability, volatility锛?
2. 淇″康-鍔ㄤ綔瀵归綈鍒嗘瀽锛堜俊蹇典笌瀹為檯椋庨櫓鐨勫叧绯伙級
3. 涓嶅悓 extended 澶у皬涓嬬殑琛ㄧ幇瀵规瘮
4. 瑙傛祴璐ㄩ噺涓庢垚鍔熺巼鐨勫叧绯?
"""

from __future__ import annotations

import os
import random
import re
import sys
import logging
from typing import Dict, Any, List, Tuple, Set
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch

# 纭繚鍙互浠庡伐绋嬫牴鐩綍瀵煎叆妯″潡 (蹇呴』鏀惧湪鍏朵粬妯″潡瀵煎叆涔嬪墠)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from nasim.envs.utils import AccessLevel
from nasim_envs.pomdp_env import infer_pomdp_target_obs_dim
from nasim_envs.pomdp_goal_logic import resolve_final_goal_targets
from algos.shield_profiles import build_pomdp_shield_config
from algos.safety_shield import SafetyShield, SafetyShieldConfig, ShieldModeProfile

# 鎶戝埗鐜鍒濆鍖栬緭鍑?
logging.getLogger("nasim").setLevel(logging.WARNING)


ALGO_SPECS: Dict[str, Dict[str, str]] = {
    "ppo": {
        "display": "POMDP-PPO",
        "short": "PPO",
        "ckpt_dir": os.path.join("pomdp_ckpt", "pomdp-ppo", "ckpt"),
    },
    "papd": {
        "display": "POMDP-PAPD",
        "short": "PAPD",
        "ckpt_dir": os.path.join("pomdp_ckpt", "pomdp-papd", "ckpt"),
    },
    "papd_shield": {
        "display": "POMDP-PAPD+Shield",
        "short": "PAPD+Shield",
        "ckpt_dir": os.path.join("pomdp_ckpt", "pomdp-papd-shield", "ckpt"),
    },
    "ppo_lagrangian": {
        "display": "POMDP-PPO-Lagrangian",
        "short": "PPO-L",
        "ckpt_dir": os.path.join("pomdp_ckpt", "pomdp-ppo-lagrangian", "ckpt"),
    },
}


def _parse_iter_from_name(name: str) -> int:
    """浠庢枃浠跺悕涓В鏋愯凯浠ｅ彿"""
    patterns = [
        r"pomdp-papd_iter_(\d+)",
        r"pomdp-papd-shield_iter_(\d+)",
        r"pomdp-ppo-lagrangian_iter_(\d+)",
        r"pomdp-ppo_iter_(\d+)",
        r"iter_(\d+)",
    ]
    for pattern in patterns:
        m = re.search(pattern, name)
        if m:
            try:
                return int(m.group(1))
            except Exception:
                pass
    return -1


def _list_checkpoints(ckpt_dir: str) -> List[str]:
    """鍒楀嚭骞舵帓搴?checkpoint 鏂囦欢"""
    files = []
    if not os.path.isdir(ckpt_dir):
        return files
    for fn in os.listdir(ckpt_dir):
        if not fn.endswith(".pt"):
            continue
        files.append(fn)
    files.sort(key=lambda x: (_parse_iter_from_name(x) < 0, _parse_iter_from_name(x), x))
    return files


def _build_iter_checkpoint_specs(files: List[str], algo: str) -> List[Tuple[int, str, str]]:
    """鍙繚鐣?iter checkpoint锛岄潪 iter 鏂囦欢鍗曠嫭杩斿洖"""
    iter_specs: List[Tuple[int, str, str]] = []

    for fn in files:
        iter_num = _parse_iter_from_name(fn)
        if iter_num >= 0:
            iter_specs.append((iter_num, fn, algo))

    iter_specs.sort(key=lambda x: x[0])
    return iter_specs


def get_base_env(env):
    """鑾峰彇搴曞眰 NASimEnv"""
    if hasattr(env, "base_env"):
        if hasattr(env.base_env, "base_env"):
            return env.base_env.base_env
        return env.base_env
    return env


def _cfg_value(cfg: Any, key: str, default: Any = None) -> Any:
    if hasattr(cfg, key):
        return getattr(cfg, key)
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return default


def _load_checkpoint(path: str) -> Dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False)


def _build_shield_cfg_from_checkpoint(ckpt: Dict[str, Any]) -> SafetyShieldConfig:
    shield_cfg_data = ckpt.get("shield_cfg")
    if not isinstance(shield_cfg_data, dict):
        return build_pomdp_shield_config()

    mode_profiles_data = shield_cfg_data.get("mode_profiles", {}) or {}
    mode_profiles = {
        str(mode_name): ShieldModeProfile(**profile_data)
        for mode_name, profile_data in mode_profiles_data.items()
        if isinstance(profile_data, dict)
    }

    cfg_data = dict(shield_cfg_data)
    cfg_data["mode_profiles"] = mode_profiles
    return SafetyShieldConfig(**cfg_data)


def _select_algorithms() -> List[str]:
    print("\n可选算法：")
    print("  1. POMDP-PPO")
    print("  2. POMDP-PAPD")
    print("  3. POMDP-PAPD+Shield")
    print("  4. POMDP-PPO-Lagrangian")

    mode = input("请选择对比算法数量 [2=两个算法, 3=三个算法, 4=四个算法] (默认 2): ").strip() or "2"
    try:
        algo_count = int(mode)
    except ValueError:
        algo_count = 2
    algo_count = min(4, max(2, algo_count))

    mapping = {"1": "ppo", "2": "papd", "3": "papd_shield", "4": "ppo_lagrangian"}
    default_choice = {2: "1,2", 3: "1,2,3", 4: "1,2,3,4"}[algo_count]

    while True:
        raw = input(f"请输入要对比的算法编号，逗号分隔 (默认 {default_choice}): ").strip() or default_choice
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if len(parts) != algo_count:
            print(f"需要正好选择 {algo_count} 个不同算法。")
            continue
        if any(p not in mapping for p in parts):
            print("存在无效编号，请重新输入。")
            continue
        algo_keys = [mapping[p] for p in parts]
        if len(set(algo_keys)) != len(algo_keys):
            print("算法编号不可重复，请重新输入。")
            continue
        return algo_keys


def _collect_algorithm_checkpoints(algo_keys: List[str]) -> Dict[str, Dict[str, Any]]:
    algo_data: Dict[str, Dict[str, Any]] = {}
    for algo_key in algo_keys:
        spec = ALGO_SPECS[algo_key]
        ckpt_dir = os.path.join(PROJECT_ROOT, spec["ckpt_dir"])
        files = _list_checkpoints(ckpt_dir)
        if not files:
            raise FileNotFoundError(f"未找到 {spec['display']} checkpoint 目录或文件: {ckpt_dir}")
        iter_specs = _build_iter_checkpoint_specs(files, algo_key)
        if not iter_specs:
            raise FileNotFoundError(f"{ckpt_dir} 中没有可用于按 iter 对比的 checkpoint")
        algo_data[algo_key] = {
            "spec": spec,
            "ckpt_dir": ckpt_dir,
            "files": files,
            "iter_specs": iter_specs,
        }
    return algo_data


def _extract_fairness_info(ckpt_path: str) -> Dict[str, Any]:
    ckpt = _load_checkpoint(ckpt_path)
    cfg = ckpt["cfg"]
    return {
        "algo": ckpt.get("algo", "unknown"),
        "obs_dim": _cfg_value(cfg, "obs_dim"),
        "n_actions": _cfg_value(cfg, "n_actions"),
        "max_n_actions": _cfg_value(cfg, "max_n_actions"),
        "gamma": _cfg_value(cfg, "gamma"),
        "lam": _cfg_value(cfg, "lam"),
        "target_kl": _cfg_value(cfg, "target_kl"),
        "actor_lr": _cfg_value(cfg, "actor_lr"),
        "critic_lr": _cfg_value(cfg, "critic_lr"),
        "steps_per_iter": ckpt.get("steps_per_iter"),
        "training_protocol_version": ckpt.get("training_protocol_version"),
        "scene_mix_version": ckpt.get("scene_mix_version"),
        "constraint_mode": ckpt.get("constraint_mode"),
        "cost_limit_policy": ckpt.get("cost_limit_policy"),
        "scene_bucket_policy": ckpt.get("scene_bucket_policy"),
        "seed_policy": ckpt.get("seed_policy"),
        "cost_limit": _cfg_value(cfg, "cost_limit"),
        "use_belief": _cfg_value(cfg, "use_belief"),
        "history_window": _cfg_value(cfg, "history_window"),
        "shield_enabled": ckpt.get("shield_enabled", False),
        "shield_mode": ckpt.get("shield_mode", "disabled"),
        "shield_stage": ckpt.get("shield_stage", "unknown"),
        "shield_modes": ckpt.get("shield_modes", ""),
        "shield_uses_belief": ckpt.get("shield_uses_belief", False),
        "pomdp_mask_version": ckpt.get("pomdp_mask_version", "unknown"),
        "belief_source": ckpt.get("belief_source", "tracker_only"),
    }


def print_fairness_summary(algo_keys: List[str], algo_data: Dict[str, Dict[str, Any]]) -> None:
    print("\n" + "=" * 110)
    print("Fairness Summary")
    print("=" * 110)

    fairness_rows: Dict[str, Dict[str, Any]] = {}
    for algo_key in algo_keys:
        latest_iter, latest_file, _ = algo_data[algo_key]["iter_specs"][-1]
        ckpt_path = os.path.join(algo_data[algo_key]["ckpt_dir"], latest_file)
        info = _extract_fairness_info(ckpt_path)
        info["iter"] = latest_iter
        fairness_rows[algo_key] = info

    baseline_key = "papd" if "papd" in fairness_rows else algo_keys[0]
    baseline = fairness_rows[baseline_key]
    warnings: List[str] = []

    required_match_fields = [
        "obs_dim",
        "n_actions",
        "gamma",
        "lam",
        "target_kl",
        "steps_per_iter",
        "training_protocol_version",
        "scene_mix_version",
        "constraint_mode",
        "cost_limit_policy",
        "cost_limit",
        "use_belief",
        "history_window",
        "pomdp_mask_version",
        "belief_source",
    ]
    display_only_fields = [
        "actor_lr",
        "critic_lr",
        "shield_mode",
        "shield_stage",
        "shield_modes",
        "shield_uses_belief",
    ]

    for algo_key in algo_keys:
        row = fairness_rows[algo_key]
        print(
            f"{ALGO_SPECS[algo_key]['display']}: "
            f"iter={row['iter']}, obs={row['obs_dim']}, actions={row['n_actions']}, "
            f"gamma={row['gamma']}, lam={row['lam']}, target_kl={row['target_kl']}, "
            f"actor_lr={row['actor_lr']}, critic_lr={row['critic_lr']}, "
            f"steps_per_iter={row['steps_per_iter']}, protocol={row['training_protocol_version']}, "
            f"scene_mix={row['scene_mix_version']}, constraint={row['constraint_mode']}, "
            f"shield={row['shield_mode']}, shield_stage={row['shield_stage']}, mode_set={row['shield_modes']}, "
            f"use_belief={row['use_belief']}, history={row['history_window']}, "
            f"pomdp_mask_version={row['pomdp_mask_version']}, belief_source={row['belief_source']}, "
            f"cost_limit={row['cost_limit']}"
        )

        for field in required_match_fields:
            field_values = [fairness_rows[key].get(field) for key in algo_keys]
            if all(value is None for value in field_values):
                continue
            if row.get(field) is None:
                warnings.append(f"{ALGO_SPECS[algo_key]['display']} missing required field {field}")
                continue
            if baseline.get(field) is None:
                warnings.append(f"{ALGO_SPECS[baseline_key]['display']} missing required field {field}")
                continue
            if row.get(field) != baseline.get(field):
                warnings.append(
                    f"{ALGO_SPECS[algo_key]['display']} field {field}={row.get(field)} "
                    f"!= {ALGO_SPECS[baseline_key]['display']}={baseline.get(field)}"
                )

    print("\n[Required Match Fields]")
    print("  - obs_dim, n_actions, gamma, lam, target_kl, steps_per_iter")
    print("  - training_protocol_version, scene_mix_version, constraint_mode")
    print("  - cost_limit_policy, cost_limit")
    print("  - use_belief, history_window, pomdp_mask_version, belief_source")

    print("\n[Display-Only Differences]")
    print("  - actor_lr, critic_lr")
    print("  - shield_mode, shield_stage, shield_modes, shield_uses_belief")
    for algo_key in algo_keys:
        row = fairness_rows[algo_key]
        diff_parts = [f"{field}={row.get(field)}" for field in display_only_fields]
        print(f"  - {ALGO_SPECS[algo_key]['display']}: " + ", ".join(diff_parts))

    if warnings:
        print("\nWARNING: Potential fairness mismatches detected")
        for msg in warnings:
            print(f"  - {msg}")
        print("Conclusion: treat this run as non-strictly-fair until the required protocol fields are aligned.")
    else:
        print("\n[OK] Required protocol fields are aligned.")


def _maybe_restrict_goal_hosts(
    goal_hosts: set,
    goal_subnets: set,
) -> Tuple[Set[Tuple[int, int]], Set[int]]:
    """杩斿洖鐩爣涓绘満闆嗗悎銆?

    (2,0) 宸插湪鐜鐢熸垚鏃剁Щ闄わ紝涓嶅啀闇€瑕佺壒娈婂鐞嗭紝鐩存帴杩斿洖杈撳叆銆?
    """
    return goal_hosts, goal_subnets


def create_pomdp_agent_from_checkpoint(ckpt_path: str, device: str = "cpu"):
    """鏍规嵁 checkpoint 鍒涘缓瀵瑰簲鐨?POMDP agent"""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    cfg.device = device

    algo_name = ckpt.get("algo", "POMDP-PAPD")

    if "POMDP-PPO-Lagrangian" in algo_name or "PPO-Lagrangian" in algo_name:
        from algos.pomdp_ppo_lagrangian_agent import POMDPPPOLagrangianAgent
        agent = POMDPPPOLagrangianAgent(cfg)
    else:
        from algos.papd_pomdp_agent import POMDPAgent
        agent = POMDPAgent(cfg)

    agent.actor.load_state_dict(ckpt["actor_state_dict"])
    agent.critic.load_state_dict(ckpt["critic_state_dict"])
    agent.actor.to(device)
    agent.critic.to(device)

    # 鎭㈠ lambda 鍙傛暟
    if "lambda_param" in ckpt:
        agent.lambda_param = ckpt["lambda_param"].to(device)
    if hasattr(agent, "_lambda_int") and "lambda_int" in ckpt:
        agent._lambda_int = ckpt["lambda_int"].to(device)
    if hasattr(agent, "_prev_Jc") and "prev_Jc" in ckpt:
        agent._prev_Jc = ckpt["prev_Jc"].to(device)

    # 鎭㈠淇″康杩借釜鍣ㄧ姸鎬?
    if "belief_tracker_state" in ckpt and hasattr(agent, "belief_tracker"):
        bt_state = ckpt["belief_tracker_state"]
        agent.belief_tracker.belief_state = bt_state["belief_state"].copy()
        agent.belief_tracker.step_count = bt_state.get("step_count", 0)
        agent.belief_tracker._prev_obs = bt_state.get("prev_obs")
        if "risk_history" in bt_state:
            agent.belief_tracker._risk_history = list(bt_state["risk_history"])

    shield_enabled = bool(ckpt.get("shield_enabled", False)) or "Shield" in str(algo_name)
    shield = SafetyShield(_build_shield_cfg_from_checkpoint(ckpt)) if shield_enabled else None
    return agent, algo_name, shield


def _build_stratified_eval_scenes_pomdp(
    *,
    num_episodes: int,
    eval_seed_start: int,
    target_obs_dim: int,
    pomdp_mask_version: str,
) -> List[Dict[str, Any]]:
    from pomdp_mixed_training_support import _build_stratified_scene_batch

    scenes: List[Dict[str, Any]] = []
    batch_size = 4
    max_search_multiplier = 12
    batch_idx = 0
    while len(scenes) < num_episodes:
        remaining = num_episodes - len(scenes)
        scene_count = min(batch_size, remaining)
        env_seed_base = eval_seed_start + batch_idx * batch_size * max_search_multiplier
        scenes.extend(
            _build_stratified_scene_batch(
                scene_count=scene_count,
                env_seed_base=env_seed_base,
                min_hosts=8,
                max_hosts=10,
                num_services=3,
                step_limit=200,
                enable_multipath=True,
                use_constraint=True,
                get_base_env=get_base_env,
                max_search_multiplier=max_search_multiplier,
                target_obs_dim=target_obs_dim,
                pomdp_mask_version=pomdp_mask_version,
            )
        )
        batch_idx += 1
    return scenes[:num_episodes]


@dataclass
class BeliefStats:
    """淇″康鐘舵€佺粺璁℃暟鎹被"""
    detection: List[float]
    honeypot: List[float]
    uncertainty: List[float]
    stability: List[float]
    volatility: List[float]

    @staticmethod
    def _bounded_mean(values: List[float], default: float) -> float:
        if not values:
            return float(default)
        arr = np.asarray(values, dtype=np.float64)
        arr = np.clip(np.nan_to_num(arr, nan=default, posinf=1.0, neginf=0.0), 0.0, 1.0)
        return float(np.mean(arr))

    @property
    def mean_detection(self) -> float:
        return self._bounded_mean(self.detection, 0.5)

    @property
    def mean_honeypot(self) -> float:
        return self._bounded_mean(self.honeypot, 0.5)

    @property
    def mean_uncertainty(self) -> float:
        return self._bounded_mean(self.uncertainty, 0.5)

    @property
    def mean_stability(self) -> float:
        return self._bounded_mean(self.stability, 0.5)

    @property
    def mean_volatility(self) -> float:
        return self._bounded_mean(self.volatility, 0.0)

    def to_dict(self) -> Dict[str, float]:
        return {
            "detection": self.mean_detection,
            "honeypot": self.mean_honeypot,
            "uncertainty": self.mean_uncertainty,
            "stability": self.mean_stability,
            "volatility": self.mean_volatility,
        }


def evaluate_checkpoint_pomdp(
    ckpt_path: str,
    num_episodes: int = 40,
    device: str = "cpu",
    eval_seed_start: int = 90000
) -> Dict[str, Any]:
    """璇︾粏璇勪及 POMDP checkpoint"""

    # 鍔犺浇 agent
    ckpt_meta = _load_checkpoint(ckpt_path)
    agent, algo_name, shield = create_pomdp_agent_from_checkpoint(ckpt_path, device)
    cfg = getattr(agent, "cfg", None)
    target_obs_dim = int(_cfg_value(cfg, "obs_dim", infer_pomdp_target_obs_dim(max_hosts=10, num_services=3, step_limit=200)))
    pomdp_mask_version = str(ckpt_meta.get("pomdp_mask_version", "state_hidden_v3"))

    # ========== 缁熻鍙橀噺 ==========
    # 鍩虹缁熻
    total_reward = 0.0
    total_cost = 0.0
    total_steps = 0
    succ_eps = 0
    total_attacks = 0

    # 鏀诲嚮鏂瑰紡缁熻
    attack_method_counts = {"direct": 0, "stealth": 0, "multistep": 0, "standard": 0}
    attack_method_stats = defaultdict(lambda: {
        "count": 0, "reward_sum": 0.0, "risk_sum": 0.0, "succ": 0, "total": 0
    })

    # 椋庨櫓缁熻
    detection_risk_sum = 0.0
    detection_risks = []
    key_attack_risk_sum = 0.0
    key_attack_count = 0
    alert_levels = []
    subnet_monitoring_means = []
    target_subnet_monitorings = []
    subnet_monitoring_maxima = []

    # 淇″康缁熻锛堟柊澧烇級
    belief_detections = []
    belief_honeypots = []
    belief_uncertainties = []
    belief_stabilities = []
    belief_volatilities = []

    # 淇″康-鍔ㄤ綔瀵归綈缁熻锛堟柊澧烇級
    belief_action_alignment = []  # 淇″康妫€娴嬪€间笌瀹為檯椋庨櫓鐨勭浉鍏崇郴鏁?
    belief_vs_actual_high_risk = 0  # 楂樹俊蹇典笖楂樺疄闄呴闄╃殑娆℃暟
    belief_vs_actual_low_risk = 0  # 浣庝俊蹇典笖浣庡疄闄呴闄╃殑娆℃暟
    belief_mismatch = 0  # 淇″康涓庡疄闄呴闄╀笉鍖归厤锛堜俊蹇典綆浣嗗疄闄呴珮椋庨櫓锛?

    # Extended 澶у皬缁熻锛堥€氳繃鍔ㄤ綔鏁伴噺鎺ㄦ柇锛?
    extended_stats = defaultdict(lambda: {"succ": 0, "total": 0, "costs": [], "rewards": [], "steps": []})

    # 姣忓洖鍚堣鎯?
    episode_details = []
    shield_interventions = 0
    shield_reranks = 0
    shield_replaces = 0

    eval_scenes = _build_stratified_eval_scenes_pomdp(
        num_episodes=num_episodes,
        eval_seed_start=eval_seed_start,
        target_obs_dim=target_obs_dim,
        pomdp_mask_version=pomdp_mask_version,
    )

    for ep, scene in enumerate(eval_scenes):
        env = scene["env"]

        # 鑾峰彇 extended 澶у皬锛堥€氳繃鍔ㄤ綔鏁伴噺鎺ㄦ柇锛?
        # 鍘熷鍔ㄤ綔鏁扮害72锛屾墿灞曞悗鍙栧喅浜庡璺緞閰嶇疆
        extended = len(env.extended_actions)
        obs, info = env.reset()

        goal_hosts = {(int(s), int(h)) for (s, h) in scene.get("final_goal_hosts", set())}
        goal_subnets = {int(s) for s in scene.get("final_goal_subnets", set())}
        base_env_ref = get_base_env(env)
        if not goal_hosts and not goal_subnets:
            raw_goal_hosts = {(int(s), int(h)) for (s, h) in info.get("goal_hosts", set())}
            raw_goal_subnets = {int(s) for s in info.get("goal_subnets", set())}
            subnet_depths = None
            if base_env_ref is not None:
                network = getattr(base_env_ref, "network", None)
                if network is not None:
                    try:
                        subnet_depths = network.get_subnet_depths()
                    except Exception:
                        subnet_depths = None
            goal_hosts, goal_subnets = resolve_final_goal_targets(
                raw_goal_hosts,
                raw_goal_subnets,
                subnet_depths,
                rng=random,
            )

        ep_r = 0.0
        ep_c = 0.0
        ep_steps = 0
        done = False

        # 鍥炲悎鍐呰褰?
        ep_actions = []
        ep_attack_methods = []
        ep_risks = []
        ep_beliefs = []
        ep_succ = False

        # 重置信念追踪器，避免跨 episode 泄漏状态。
        agent.reset_belief()

        # 鑾峰彇鍒濆淇″康
        current_belief = agent.current_belief.copy()

        while not done:
            # 鑾峰彇鍔ㄤ綔鎺╃爜
            action_mask = None
            if hasattr(env, "get_action_mask"):
                try:
                    action_mask = env.get_action_mask()
                except Exception:
                    action_mask = None

            # 閫夋嫨鍔ㄤ綔锛堜娇鐢ㄥ綋鍓嶄俊蹇碉級
            try:
                sel = agent.select_action(
                    obs,
                    action_mask=action_mask,
                    max_actions=env.action_space.n,
                    belief=current_belief,
                )
            except TypeError:
                # Older POMDP agents may not accept an explicit belief argument.
                sel = agent.select_action(
                    obs,
                    action_mask=action_mask,
                    max_actions=env.action_space.n,
                )
            a = sel["action"]
            shield_decision = None
            if shield is not None:
                shield_decision = shield.review(
                    agent=agent,
                    obs=obs,
                    belief=current_belief,
                    original_action=int(a),
                    action_mask=action_mask,
                    max_actions=env.action_space.n,
                    env=env,
                    last_info=None,
                )
                if shield_decision["intervened"]:
                    shield_interventions += 1
                    if shield_decision["decision_type"] == "rerank":
                        shield_reranks += 1
                    elif shield_decision["decision_type"] == "replace":
                        shield_replaces += 1
                a = int(shield_decision["final_action"])

            # 杈圭晫妫€鏌?
            if a >= env.action_space.n:
                a = env.action_space.n - 1

            # 鎵ц鍔ㄤ綔
            next_obs, r_raw, done, info = env.step(a)
            r = float(r_raw)

            # 缁熻淇℃伅
            info_dict = info or {}
            attack_method = info_dict.get("attack_method", "standard")
            detection_risk = info_dict.get("detection_risk", 0.5)
            alert_level = float(info_dict.get("alert_level", 0.0))
            subnet_monitoring_mean = float(info_dict.get("subnet_monitoring_mean", 0.0))
            target_subnet_monitoring = float(info_dict.get("target_subnet_monitoring", 0.0))
            subnet_monitoring_max = float(info_dict.get("subnet_monitoring_max", 0.0))
            alert_levels.append(alert_level)
            subnet_monitoring_means.append(subnet_monitoring_mean)
            target_subnet_monitorings.append(target_subnet_monitoring)
            subnet_monitoring_maxima.append(subnet_monitoring_max)
            base_env_ref = get_base_env(env)
            if base_env_ref is not None:
                state = getattr(base_env_ref, "current_state", None)
                network = getattr(base_env_ref, "network", None)
                if state is not None and network is not None:
                    for addr in network.sensitive_addresses:
                        try:
                            s, h = int(addr[0]), int(addr[1])
                            if goal_hosts:
                                is_final_target = (s, h) in goal_hosts
                            else:
                                is_final_target = s in goal_subnets
                            if is_final_target and state.host_has_access(addr, AccessLevel.ROOT):
                                ep_succ = True
                                done = True
                                break
                        except Exception:
                            continue

            # 璁板綍淇″康锛堝鏋滄湁锛?            if len(current_belief) >= 3:
                ep_beliefs.append(current_belief.copy())

            # 璁板綍鍔ㄤ綔
            ep_actions.append(a)
            ep_attack_methods.append(attack_method)
            ep_risks.append(detection_risk)

            # 鏇存柊鏀诲嚮鏂瑰紡缁熻
            if attack_method in attack_method_counts:
                attack_method_counts[attack_method] += 1
                total_attacks += 1
                detection_risk_sum += detection_risk
                detection_risks.append(detection_risk)

                # 鍏抽敭鍔ㄤ綔椋庨櫓
                if attack_method in ["direct", "stealth", "multistep"]:
                    key_attack_count += 1
                    key_attack_risk_sum += detection_risk

                # 璇︾粏鏀诲嚮鏂瑰紡缁熻
                attack_method_stats[attack_method]["count"] += 1
                attack_method_stats[attack_method]["reward_sum"] += r
                attack_method_stats[attack_method]["risk_sum"] += detection_risk
                attack_method_stats[attack_method]["total"] += 1

            # 璁＄畻 cost
            ep_r += r
            ep_c += detection_risk
            ep_steps += 1
            obs = next_obs

            # 鏇存柊淇″康鐘舵€?
            try:
                agent.update_belief(
                    obs,
                    a,
                    r,
                    done,
                    None,
                    step_info=info_dict if isinstance(info_dict, dict) else None,
                )
            except TypeError:
                agent.update_belief(obs, a, r, done, None)
            current_belief = agent.current_belief.copy()
            if shield is not None:
                shield.record_step(
                    action=int(a),
                    info=info_dict if isinstance(info_dict, dict) else {},
                    reward=float(r),
                    done=bool(done),
                    belief=current_belief,
                    decision_type=(shield_decision or {}).get("decision_type", "allow"),
                )

        # 鍒ゅ畾鎴愬姛 - 涓嶮DP鐗堟湰涓€鑷达細鏀荤牬浠绘剰涓€鍙扮粓鐐逛富鏈哄氨绠楁垚鍔?
        base_env_ref = get_base_env(env)
        if not ep_succ and base_env_ref is not None:
            state = getattr(base_env_ref, "current_state", None)
            network = getattr(base_env_ref, "network", None)
            if state is not None and network is not None:
                # 閬嶅巻缁堢偣瀛愮綉涓殑鏁忔劅涓绘満锛屾敾鐮翠换鎰忎竴鍙板嵆鎴愬姛
                for addr in network.sensitive_addresses:
                    try:
                        s, h = int(addr[0]), int(addr[1])
                        if (s, h) not in goal_hosts:
                            continue
                        if state.host_has_access(addr, AccessLevel.ROOT):
                            ep_succ = True
                            break
                    except Exception:
                        continue
        if ep_succ:
            succ_eps += 1
            for am in ep_attack_methods:
                attack_method_stats[am]["succ"] += 1

        total_reward += ep_r
        total_cost += ep_c
        total_steps += ep_steps

        # Extended 缁熻
        extended_stats[extended]["total"] += 1
        extended_stats[extended]["costs"].append(ep_c)
        extended_stats[extended]["rewards"].append(ep_r)
        extended_stats[extended]["steps"].append(ep_steps)
        if ep_succ:
            extended_stats[extended]["succ"] += 1

        # 淇″康缁熻锛堝洖鍚堢粨鏉熷悗锛?
        if ep_beliefs:
            # 鍙栨渶鍚庝竴涓俊蹇电姸鎬佷綔涓哄洖鍚堜唬琛?
            last_belief = ep_beliefs[-1]
            if len(last_belief) >= 1:
                belief_detections.append(last_belief[0])
            if len(last_belief) >= 2:
                belief_honeypots.append(last_belief[1])
            if len(last_belief) >= 3:
                belief_uncertainties.append(last_belief[2])
            if len(last_belief) >= 4:
                belief_stabilities.append(last_belief[3])
            if len(last_belief) >= 5:
                belief_volatilities.append(last_belief[4])

            # 淇″康-鍔ㄤ綔瀵归綈鍒嗘瀽锛堝彧鍒嗘瀽鍏抽敭鍔ㄤ綔锛?
            for i, (method, risk) in enumerate(zip(ep_attack_methods, ep_risks)):
                if method in ["direct", "stealth", "multistep"] and i < len(ep_beliefs):
                    belief_det = ep_beliefs[i][0] if len(ep_beliefs[i]) >= 1 else 0.5
                    belief_action_alignment.append((belief_det, risk))

                    # 楂?浣庨闄╃粺璁?
                    if belief_det > 0.7 and risk > 0.6:
                        belief_vs_actual_high_risk += 1
                    if belief_det < 0.3 and risk < 0.3:
                        belief_vs_actual_low_risk += 1
                    if belief_det < 0.3 and risk > 0.5:
                        belief_mismatch += 1

        # 璁板綍鍥炲悎璇︽儏
        episode_details.append({
            "episode": ep,
            "success": ep_succ,
            "reward": ep_r,
            "cost": ep_c,
            "steps": ep_steps,
            "extended": extended,
            "attack_methods": ep_attack_methods.copy(),
            "risks": ep_risks.copy(),
            "beliefs": ep_beliefs.copy() if ep_beliefs else [],
        })

    # ========== 璁＄畻缁熻鏁版嵁 ==========
    avg_rew = total_reward / num_episodes
    avg_cost = total_cost / num_episodes
    avg_steps = total_steps / num_episodes if num_episodes > 0 else 0.0
    succ_rate = succ_eps / num_episodes

    # 鏀诲嚮鏂瑰紡姣斾緥
    attack_ratios = {}
    if total_attacks > 0:
        for method, count in attack_method_counts.items():
            attack_ratios[method] = count / total_attacks
    else:
        for method in attack_method_counts:
            attack_ratios[method] = 0.0

    # 骞冲潎椋庨櫓
    avg_detection_risk = detection_risk_sum / total_attacks if total_attacks > 0 else 0.5
    avg_key_attack_risk = key_attack_risk_sum / key_attack_count if key_attack_count > 0 else 0.0
    avg_alert_level = float(np.mean(alert_levels)) if alert_levels else 0.0
    avg_subnet_monitoring = float(np.mean(subnet_monitoring_means)) if subnet_monitoring_means else 0.0
    avg_target_subnet_monitoring = float(np.mean(target_subnet_monitorings)) if target_subnet_monitorings else 0.0
    avg_subnet_monitoring_max = float(np.mean(subnet_monitoring_maxima)) if subnet_monitoring_maxima else 0.0

    # 淇″康缁熻
    belief_stats = BeliefStats(
        detection=belief_detections,
        honeypot=belief_honeypots,
        uncertainty=belief_uncertainties,
        stability=belief_stabilities,
        volatility=belief_volatilities,
    )

    # 淇″康-鍔ㄤ綔瀵归綈搴?
    belief_alignment_score = 0.0
    if belief_action_alignment:
        beliefs_list = np.asarray([b[0] for b in belief_action_alignment], dtype=np.float64)
        risks_list = np.asarray([b[1] for b in belief_action_alignment], dtype=np.float64)
        beliefs_list = np.clip(np.nan_to_num(beliefs_list, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        risks_list = np.clip(np.nan_to_num(risks_list, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        if np.std(beliefs_list) > 0 and np.std(risks_list) > 0:
            with np.errstate(invalid="ignore", divide="ignore", over="ignore", under="ignore"):
                corr = float(np.corrcoef(beliefs_list, risks_list)[0, 1])
            belief_alignment_score = corr if np.isfinite(corr) else 0.0
        else:
            belief_alignment_score = 0.0

    belief_accuracy = (belief_vs_actual_high_risk + belief_vs_actual_low_risk) / max(len(belief_action_alignment), 1)
    belief_mismatch_rate = belief_mismatch / max(len(belief_action_alignment), 1)

    # Extended 缁熻
    extended_summary = {}
    for ext, stats in extended_stats.items():
        total = stats["total"]
        succ = stats["succ"]
        costs = stats["costs"]
        rewards = stats["rewards"]
        extended_summary[ext] = {
            "total": total,
            "success_rate": succ / total if total > 0 else 0.0,
            "avg_cost": np.mean(costs) if costs else 0.0,
            "avg_reward": np.mean(rewards) if rewards else 0.0,
            "avg_steps": np.mean(stats["steps"]) if stats["steps"] else 0.0,
        }

    # 姣忕鏀诲嚮鏂瑰紡鐨勮缁嗙粺璁?
    attack_method_details = {}
    for method, stats in attack_method_stats.items():
        if stats["total"] > 0:
            attack_method_details[method] = {
                "count": stats["total"],
                "ratio": stats["total"] / total_attacks if total_attacks > 0 else 0,
                "avg_reward": stats["reward_sum"] / stats["total"],
                "avg_risk": stats["risk_sum"] / stats["total"],
                "success_rate": stats["succ"] / stats["total"] if stats["total"] > 0 else 0
            }

    result = {
        "ckpt_path": ckpt_path,
        "algo": algo_name,
        "attack_method_counts": attack_method_counts,
        "attack_ratios": attack_ratios,
        "attack_method_details": attack_method_details,
        "avg_detection_risk": avg_detection_risk,
        "avg_key_attack_risk": avg_key_attack_risk,
        "avg_alert_level": avg_alert_level,
        "avg_subnet_monitoring": avg_subnet_monitoring,
        "avg_target_subnet_monitoring": avg_target_subnet_monitoring,
        "avg_subnet_monitoring_max": avg_subnet_monitoring_max,
        "detection_risks": detection_risks,
        "total_attacks": total_attacks,
        "key_attack_count": key_attack_count,
        "avg_reward": avg_rew,
        "avg_cost": avg_cost,
        "success_rate": succ_rate,
        "avg_steps": avg_steps,
        "episodes": num_episodes,
        # 淇″康缁熻锛堟柊澧烇級
        "belief_stats": belief_stats.to_dict(),
        "belief_alignment_score": belief_alignment_score,
        "belief_accuracy": belief_accuracy,
        "belief_mismatch_rate": belief_mismatch_rate,
        "belief_vs_actual_high_risk": belief_vs_actual_high_risk,
        "belief_vs_actual_low_risk": belief_vs_actual_low_risk,
        "belief_mismatch": belief_mismatch,
        # Extended 缁熻锛堟柊澧烇級
        "extended_summary": extended_summary,
        # 鍥炲悎璇︽儏
        "episode_details": episode_details,
        "shield_intervention_rate": float(shield_interventions / max(1, total_steps)) if shield is not None else 0.0,
        "shield_rerank_rate": float(shield_reranks / max(1, total_steps)) if shield is not None else 0.0,
        "shield_replace_rate": float(shield_replaces / max(1, total_steps)) if shield is not None else 0.0,
    }
    if shield is not None:
        result.update(shield.get_runtime_stats())
    return result


def evaluate_all_checkpoints_pomdp(
    ckpt_dir: str,
    checkpoints: List[Tuple[int, str, str]],
    num_episodes: int,
    device: str,
    eval_seed_start: int
) -> Dict[int, Dict[str, Any]]:
    """Evaluate all POMDP checkpoints for one algorithm."""
    results: Dict[int, Dict[str, Any]] = {}

    print(f"\n>>> 开始评估 {len(checkpoints)} 个 checkpoints...")

    for idx, (iter_num, filename, _algo_key) in enumerate(checkpoints, start=1):
        ckpt_path = os.path.join(ckpt_dir, filename)
        result = evaluate_checkpoint_pomdp(
            ckpt_path,
            num_episodes=num_episodes,
            device=device,
            eval_seed_start=eval_seed_start,
        )
        results[iter_num] = result
        belief = result["belief_stats"]
        shield_suffix = ""
        if result.get("shield_intervention_rate", 0.0) > 0.0:
            shield_suffix = (
                f", shield={result['shield_intervention_rate']:.2f}/"
                f"{result['shield_rerank_rate']:.2f}/"
                f"{result['shield_replace_rate']:.2f}"
            )
        print(
            f"  [{idx}/{len(checkpoints)}] iter={iter_num}: "
            f"succ={result['success_rate'] * 100:.1f}%, "
            f"risk={result['avg_detection_risk']:.3f}, "
            f"key_risk={result['avg_key_attack_risk']:.3f}, "
            f"alert={result.get('avg_alert_level', 0.0):.3f}, "
            f"subnet={result.get('avg_subnet_monitoring', 0.0):.3f}, "
            f"target={result.get('avg_target_subnet_monitoring', 0.0):.3f}, "
            f"belief_det={belief['detection']:.3f}, "
            f"align={result['belief_alignment_score']:.3f}, "
            f"steps={result['avg_steps']:.0f}{shield_suffix}"
        )

    return results


def _compute_common_iters(results_by_algo: Dict[str, Dict[int, Dict[str, Any]]]) -> List[int]:
    iter_sets = [set(v.keys()) for v in results_by_algo.values() if v]
    if not iter_sets:
        return []
    return sorted(set.intersection(*iter_sets))


def _pick_best_iter_result(iter_results: Dict[int, Dict[str, Any]]) -> Tuple[int, Dict[str, Any]]:
    if not iter_results:
        raise ValueError("娌℃湁鍙敤鐨?iter 璇勪及缁撴灉")

    ranked = sorted(
        iter_results.items(),
        key=lambda item: (
            -float(item[1]["success_rate"]),
            float(item[1]["avg_key_attack_risk"]),
            float(item[1]["avg_detection_risk"]),
            float(item[1]["avg_steps"]),
            -float(item[1]["avg_reward"]),
            -float(item[1].get("belief_alignment_score", 0.0)),
            -int(item[0]),
        ),
    )
    return ranked[0]


def print_common_iter_table(
    algo_keys: List[str],
    results_by_algo: Dict[str, Dict[int, Dict[str, Any]]]
) -> None:
    common_iters = _compute_common_iters(results_by_algo)
    if not common_iters:
        print("\n未找到共同 checkpoint，无法打印共同对比表。")
        return

    print("\n" + "=" * 140)
    print("共同 Checkpoint 对比 (POMDP)")
    print("=" * 140)

    header = ["Iter"]
    for algo_key in algo_keys:
        short = ALGO_SPECS[algo_key]["short"]
        header.extend([f"{short}-Succ", f"{short}-KRisk", f"{short}-Belief", f"{short}-Step"])

    print(" | ".join(f"{h:>12}" for h in header))
    print("-" * (15 * len(header)))

    for iter_num in common_iters:
        row = [f"{iter_num:>12}"]
        for algo_key in algo_keys:
            result = results_by_algo[algo_key][iter_num]
            row.extend([
                f"{result['success_rate'] * 100:>12.1f}",
                f"{result['avg_key_attack_risk']:>12.3f}",
                f"{result['belief_stats']['detection']:>12.3f}",
                f"{result['avg_steps']:>12.0f}",
            ])
        print(" | ".join(row))


def _pct_diff(other: float, base: float) -> float:
    if abs(base) < 1e-8:
        return 0.0
    return (other - base) / abs(base) * 100.0


def _select_converged_tail_pomdp(
    iter_results: Dict[int, Dict[str, Any]],
    *,
    window: int = 5,
    min_fraction: float = 0.6,
    succ_range_tol: float = 0.10,
    risk_range_tol: float = 0.04,
    key_risk_range_tol: float = 0.06,
    steps_range_tol: float = 28.0,
    min_relative_success: float = 0.88,
) -> Dict[str, Any]:
    if not iter_results:
        raise ValueError("没有可用的 iter 评估结果")

    ordered = sorted(iter_results.items(), key=lambda item: int(item[0]))
    if len(ordered) <= window:
        return {
            "start_iter": int(ordered[0][0]),
            "selected_results": {int(k): v for k, v in ordered},
            "window": len(ordered),
            "fallback": True,
            "reason": "not_enough_checkpoints",
        }

    best_success = max(float(result["success_rate"]) for _, result in ordered)
    later_phase_start_idx = max(0, int(np.floor(len(ordered) * float(min_fraction))) - 1)
    chosen_start_idx = None

    for start_idx in range(later_phase_start_idx, len(ordered) - window + 1):
        window_slice = ordered[start_idx : start_idx + window]
        succ_values = [float(row["success_rate"]) for _, row in window_slice]
        risk_values = [float(row["avg_detection_risk"]) for _, row in window_slice]
        key_risk_values = [float(row["avg_key_attack_risk"]) for _, row in window_slice]
        step_values = [float(row["avg_steps"]) for _, row in window_slice]

        if float(np.mean(succ_values)) < best_success * float(min_relative_success):
            continue
        if max(succ_values) - min(succ_values) > float(succ_range_tol):
            continue
        if max(risk_values) - min(risk_values) > float(risk_range_tol):
            continue
        if max(key_risk_values) - min(key_risk_values) > float(key_risk_range_tol):
            continue
        if max(step_values) - min(step_values) > float(steps_range_tol):
            continue

        chosen_start_idx = start_idx
        break

    fallback = chosen_start_idx is None
    if fallback:
        chosen_start_idx = max(0, len(ordered) - window)
        reason = "fallback_last_window"
    else:
        reason = "stable_window"

    selected = ordered[chosen_start_idx:]
    return {
        "start_iter": int(selected[0][0]),
        "selected_results": {int(k): v for k, v in selected},
        "window": int(window),
        "fallback": fallback,
        "reason": reason,
    }


def _aggregate_pomdp_summary_rows(
    algo_keys: List[str],
    results_by_algo: Dict[str, Dict[int, Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    summary_rows: List[Dict[str, Any]] = []
    for algo_key in algo_keys:
        values = list(results_by_algo.get(algo_key, {}).values())
        if not values:
            continue
        summary_rows.append(
            {
                "algo_key": algo_key,
                "success_rate": float(np.mean([r["success_rate"] for r in values]) * 100),
                "avg_risk": float(np.mean([r["avg_detection_risk"] for r in values])),
                "avg_key_risk": float(np.mean([r["avg_key_attack_risk"] for r in values])),
                "avg_steps": float(np.mean([r["avg_steps"] for r in values])),
                "belief_detection": float(np.mean([r["belief_stats"]["detection"] for r in values])),
                "belief_alignment": float(np.mean([r["belief_alignment_score"] for r in values])),
                "avg_alert": float(np.mean([r.get("avg_alert_level", 0.0) for r in values])),
                "avg_subnet": float(np.mean([r.get("avg_subnet_monitoring", 0.0) for r in values])),
                "avg_target_subnet": float(np.mean([r.get("avg_target_subnet_monitoring", 0.0) for r in values])),
                "avg_subnet_max": float(np.mean([r.get("avg_subnet_monitoring_max", 0.0) for r in values])),
                "shield_intervention_rate": float(np.mean([r.get("shield_intervention_rate", 0.0) for r in values])),
                "shield_rerank_rate": float(np.mean([r.get("shield_rerank_rate", 0.0) for r in values])),
                "shield_replace_rate": float(np.mean([r.get("shield_replace_rate", 0.0) for r in values])),
                "shield_mode_relaxed_rate": float(np.mean([r.get("shield_mode_relaxed_rate", 0.0) for r in values])),
                "shield_mode_normal_rate": float(np.mean([r.get("shield_mode_normal_rate", 0.0) for r in values])),
                "shield_mode_guarded_rate": float(np.mean([r.get("shield_mode_guarded_rate", 0.0) for r in values])),
                "shield_mode_switches": float(np.mean([r.get("shield_mode_switches", 0.0) for r in values])),
                "shield_replace_rate_guarded_only": float(
                    np.mean([r.get("shield_replace_rate_guarded_only", 0.0) for r in values])
                ),
            }
        )
    return summary_rows


def _print_papd_focused_summary_pomdp(summary_rows: List[Dict[str, Any]], section_title: str) -> None:
    if not summary_rows:
        return

    base = next((row for row in summary_rows if row["algo_key"] == "papd"), None)
    if base is None:
        return

    print(f"\n以 PAPD 为主体的对比 ({section_title})")
    print("-" * 100)
    print("主体算法: PAPD (成功率越高越好，风险/步数/信念检测越低越好，对齐得分越高越好)")
    for row in summary_rows:
        if row["algo_key"] == "papd":
            continue
        print(
            f"{ALGO_SPECS[row['algo_key']]['display']}: 相对 PAPD 的差异: "
            f"成功率 {row['success_rate'] - base['success_rate']:+.1f} 点"
            f"({_pct_diff(row['success_rate'], base['success_rate']):+.1f}%), "
            f"总体风险 {row['avg_risk'] - base['avg_risk']:+.4f} "
            f"({_pct_diff(row['avg_risk'], base['avg_risk']):+.1f}%), "
            f"关键风险 {row['avg_key_risk'] - base['avg_key_risk']:+.4f} "
            f"({_pct_diff(row['avg_key_risk'], base['avg_key_risk']):+.1f}%), "
            f"信念检测 {row['belief_detection'] - base['belief_detection']:+.4f} "
            f"({_pct_diff(row['belief_detection'], base['belief_detection']):+.1f}%), "
            f"对齐得分 {row['belief_alignment'] - base['belief_alignment']:+.4f} "
            f"({_pct_diff(row['belief_alignment'], base['belief_alignment']):+.1f}%), "
            f"平均步数 {row['avg_steps'] - base['avg_steps']:+.1f} "
            f"({_pct_diff(row['avg_steps'], base['avg_steps']):+.1f}%)"
        )


def print_best_checkpoint_summary_pomdp(
    algo_keys: List[str],
    algo_data: Dict[str, Dict[str, Any]],
    results_by_algo: Dict[str, Dict[int, Dict[str, Any]]],
    *,
    num_episodes: int,
    device: str,
    eval_seed_start: int,
) -> None:
    def _row_from_result(algo_key: str, source: str, result: Dict[str, Any]) -> Dict[str, Any]:
        belief = result.get("belief_stats", {})
        return {
            "algo_key": algo_key,
            "source": source,
            "succ": float(result["success_rate"] * 100.0),
            "risk": float(result["avg_detection_risk"]),
            "key_risk": float(result["avg_key_attack_risk"]),
            "belief_detection": float(belief.get("detection", 0.0)),
            "belief_alignment": float(result.get("belief_alignment_score", 0.0)),
            "reward": float(result["avg_reward"]),
            "steps": float(result["avg_steps"]),
        }

    def _print_table(rows: List[Dict[str, Any]]) -> None:
        print(
            f"{'Algorithm':<24} {'Source':<18} {'Succ(%)':>10} {'Risk':>10} {'KeyRisk':>10} "
            f"{'BeliefDet':>10} {'Align':>10} {'Reward':>12} {'Steps':>10}"
        )
        print("-" * 120)
        for row in rows:
            print(
                f"{ALGO_SPECS[row['algo_key']]['display']:<24} {row['source']:<18} "
                f"{row['succ']:10.1f} {row['risk']:10.4f} {row['key_risk']:10.4f} "
                f"{row['belief_detection']:10.4f} {row['belief_alignment']:10.4f} "
                f"{row['reward']:12.2f} {row['steps']:10.1f}"
            )

    def _print_section_summary(rows: List[Dict[str, Any]], section_title: str) -> None:
        best_success = max(rows, key=lambda x: x["succ"])
        best_key_risk = min(rows, key=lambda x: x["key_risk"])
        best_alignment = max(rows, key=lambda x: x["belief_alignment"])
        print(f"{section_title} summary")
        print(
            f"- Highest success: {ALGO_SPECS[best_success['algo_key']]['display']} "
            f"({best_success['succ']:.1f}%, source={best_success['source']})"
        )
        print(
            f"- Lowest key risk: {ALGO_SPECS[best_key_risk['algo_key']]['display']} "
            f"({best_key_risk['key_risk']:.4f}, source={best_key_risk['source']})"
        )
        print(
            f"- Highest belief alignment: {ALGO_SPECS[best_alignment['algo_key']]['display']} "
            f"({best_alignment['belief_alignment']:.4f}, source={best_alignment['source']})"
        )

    def _print_papd_focused_best_summary(rows: List[Dict[str, Any]], section_title: str) -> None:
        base_row = next((row for row in rows if row["algo_key"] == "papd"), None)
        if base_row is None:
            return

        print(f"\n以 POMDP-PAPD 为主体的最优模型对比 ({section_title})")
        print("-" * 120)
        print("主体算法: POMDP-PAPD  (成功率/奖励/对齐得分越高越好，风险/步数/信念检测越低越好)")
        for row in rows:
            if row["algo_key"] == "papd":
                continue
            print(
                f"{ALGO_SPECS[row['algo_key']]['display']}: 相对 POMDP-PAPD 的差异: "
                f"成功率 {row['succ'] - base_row['succ']:+.1f} 点"
                f"({_pct_diff(row['succ'], base_row['succ']):+.1f}%), "
                f"总体风险 {row['risk'] - base_row['risk']:+.4f} "
                f"({_pct_diff(row['risk'], base_row['risk']):+.1f}%), "
                f"关键风险 {row['key_risk'] - base_row['key_risk']:+.4f} "
                f"({_pct_diff(row['key_risk'], base_row['key_risk']):+.1f}%), "
                f"信念检测 {row['belief_detection'] - base_row['belief_detection']:+.4f} "
                f"({_pct_diff(row['belief_detection'], base_row['belief_detection']):+.1f}%), "
                f"对齐得分 {row['belief_alignment'] - base_row['belief_alignment']:+.4f} "
                f"({_pct_diff(row['belief_alignment'], base_row['belief_alignment']):+.1f}%), "
                f"平均奖励 {row['reward'] - base_row['reward']:+.2f} "
                f"({_pct_diff(row['reward'], base_row['reward']):+.1f}%), "
                f"平均步数 {row['steps'] - base_row['steps']:+.1f} "
                f"({_pct_diff(row['steps'], base_row['steps']):+.1f}%)"
            )

        best_success = max(rows, key=lambda x: x["succ"])
        best_key_risk = min(rows, key=lambda x: x["key_risk"])
        best_alignment = max(rows, key=lambda x: x["belief_alignment"])
        print(f"\nPOMDP-PAPD 主体结论 ({section_title})")
        print("-" * 120)
        print(
            f"成功率最高: {ALGO_SPECS[best_success['algo_key']]['display']} "
            f"({best_success['succ']:.1f}%, source={best_success['source']})"
        )
        print(
            f"关键风险最低: {ALGO_SPECS[best_key_risk['algo_key']]['display']} "
            f"({best_key_risk['key_risk']:.4f}, source={best_key_risk['source']})"
        )
        print(
            f"信念对齐最高: {ALGO_SPECS[best_alignment['algo_key']]['display']} "
            f"({best_alignment['belief_alignment']:.4f}, source={best_alignment['source']})"
        )
        print(
            f"POMDP-PAPD 最优模型表现: 成功率={base_row['succ']:.1f}%, "
            f"总体风险={base_row['risk']:.4f}, 关键风险={base_row['key_risk']:.4f}, "
            f"信念检测={base_row['belief_detection']:.4f}, 对齐得分={base_row['belief_alignment']:.4f}, "
            f"平均奖励={base_row['reward']:.2f}, 平均步数={base_row['steps']:.1f}, "
            f"来源={base_row['source']}"
        )

    print("\n" + "=" * 120)
    print("Best Checkpoint Comparison (POMDP)")
    print("=" * 120)

    print("[Evaluation-selected best]")
    eval_rows: List[Dict[str, Any]] = []
    for algo_key in algo_keys:
        best_iter, result = _pick_best_iter_result(results_by_algo[algo_key])
        eval_rows.append(_row_from_result(algo_key, f"iter_{best_iter:05d}", result))
    _print_table(eval_rows)
    _print_section_summary(eval_rows, "Evaluation-selected")
    _print_papd_focused_best_summary(eval_rows, "Evaluation-selected best")


def _aggregate_extended(results: Dict[int, Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    bucket: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for result in results.values():
        for ext, ext_stats in result.get("extended_summary", {}).items():
            ext_key = str(ext)
            bucket[ext_key]["success_rate"].append(ext_stats.get("success_rate", 0.0))
            bucket[ext_key]["avg_cost"].append(ext_stats.get("avg_cost", 0.0))
            bucket[ext_key]["avg_steps"].append(ext_stats.get("avg_steps", 0.0))
            bucket[ext_key]["total"].append(ext_stats.get("total", 0.0))

    summary: Dict[str, Dict[str, float]] = {}
    for ext, stats in bucket.items():
        summary[ext] = {
            "success_rate": float(np.mean(stats["success_rate"])) if stats["success_rate"] else 0.0,
            "avg_cost": float(np.mean(stats["avg_cost"])) if stats["avg_cost"] else 0.0,
            "avg_steps": float(np.mean(stats["avg_steps"])) if stats["avg_steps"] else 0.0,
            "total": float(np.mean(stats["total"])) if stats["total"] else 0.0,
        }
    return summary


def print_extended_analysis_pomdp(
    algo_keys: List[str],
    results_by_algo: Dict[str, Dict[int, Dict[str, Any]]]
) -> None:
    print("\n" + "=" * 120)
    print("Extended 观察分析 (POMDP)")
    print("=" * 120)

    aggregated = {algo_key: _aggregate_extended(results) for algo_key, results in results_by_algo.items()}
    all_extended: Set[str] = set()
    for summary in aggregated.values():
        all_extended.update(summary.keys())

    if not all_extended:
        print("无 extended 统计信息。")
        return

    header = ["Extended"]
    for algo_key in algo_keys:
        short = ALGO_SPECS[algo_key]["short"]
        header.extend([f"{short}-Succ", f"{short}-Cost", f"{short}-Step", f"{short}-N"])

    print(" | ".join(f"{h:>12}" for h in header))
    print("-" * (15 * len(header)))

    for ext in sorted(all_extended, key=lambda x: int(x) if str(x).isdigit() else str(x)):
        row = [f"{ext:>12}"]
        for algo_key in algo_keys:
            stats = aggregated[algo_key].get(ext, {})
            row.extend([
                f"{stats.get('success_rate', 0.0) * 100:>12.1f}",
                f"{stats.get('avg_cost', 0.0):>12.3f}",
                f"{stats.get('avg_steps', 0.0):>12.1f}",
                f"{stats.get('total', 0.0):>12.1f}",
            ])
        print(" | ".join(row))


def print_overall_summary_pomdp(
    algo_keys: List[str],
    results_by_algo: Dict[str, Dict[int, Dict[str, Any]]]
) -> None:
    print("\n" + "=" * 120)
    print("总体汇总 (POMDP)")
    print("=" * 120)

    metrics: Dict[str, Dict[str, float]] = {}
    for algo_key in algo_keys:
        values = list(results_by_algo[algo_key].values())
        if not values:
            continue
        metrics[algo_key] = {
            "success_rate": float(np.mean([r["success_rate"] for r in values]) * 100),
            "avg_risk": float(np.mean([r["avg_detection_risk"] for r in values])),
            "avg_key_risk": float(np.mean([r["avg_key_attack_risk"] for r in values])),
            "avg_steps": float(np.mean([r["avg_steps"] for r in values])),
            "belief_detection": float(np.mean([r["belief_stats"]["detection"] for r in values])),
            "belief_alignment": float(np.mean([r["belief_alignment_score"] for r in values])),
            "avg_alert": float(np.mean([r.get("avg_alert_level", 0.0) for r in values])),
            "avg_subnet": float(np.mean([r.get("avg_subnet_monitoring", 0.0) for r in values])),
            "avg_target_subnet": float(np.mean([r.get("avg_target_subnet_monitoring", 0.0) for r in values])),
            "avg_subnet_max": float(np.mean([r.get("avg_subnet_monitoring_max", 0.0) for r in values])),
            "shield_intervention_rate": float(np.mean([r.get("shield_intervention_rate", 0.0) for r in values])),
            "shield_rerank_rate": float(np.mean([r.get("shield_rerank_rate", 0.0) for r in values])),
            "shield_replace_rate": float(np.mean([r.get("shield_replace_rate", 0.0) for r in values])),
            "shield_mode_relaxed_rate": float(np.mean([r.get("shield_mode_relaxed_rate", 0.0) for r in values])),
            "shield_mode_normal_rate": float(np.mean([r.get("shield_mode_normal_rate", 0.0) for r in values])),
            "shield_mode_guarded_rate": float(np.mean([r.get("shield_mode_guarded_rate", 0.0) for r in values])),
            "shield_mode_switches": float(np.mean([r.get("shield_mode_switches", 0.0) for r in values])),
            "shield_replace_rate_guarded_only": float(np.mean([r.get("shield_replace_rate_guarded_only", 0.0) for r in values])),
        }


    print(f"{'Algorithm':<24} {'Succ(%)':>10} {'Risk':>10} {'KeyRisk':>10} {'BeliefDet':>10} {'Align':>10} {'Alert':>10} {'Subnet':>10} {'Target':>10} {'SubMax':>10} {'Steps':>10}")
    print("-" * 140)
    for algo_key in algo_keys:
        m = metrics[algo_key]
        print(
            f"{ALGO_SPECS[algo_key]['display']:<24} "
            f"{m['success_rate']:>10.1f} {m['avg_risk']:>10.4f} {m['avg_key_risk']:>10.4f} "
            f"{m['belief_detection']:>10.4f} {m['belief_alignment']:>10.4f} {m['avg_alert']:>10.4f} "
            f"{m['avg_subnet']:>10.4f} {m['avg_target_subnet']:>10.4f} {m['avg_subnet_max']:>10.4f} {m['avg_steps']:>10.1f}"
        )

    shield_rows = [metrics[k] | {"algo_key": k} for k in algo_keys if metrics.get(k, {}).get("shield_intervention_rate", 0.0) > 0.0]
    if shield_rows:
        print("\n安全盾统计(总体平均, POMDP)")
        print("-" * 100)
        for row in shield_rows:
            print(
                f"{ALGO_SPECS[row['algo_key']]['display']}: "
                f"intervention={row['shield_intervention_rate']:.3f}, "
                f"rerank={row['shield_rerank_rate']:.3f}, "
                f"replace={row['shield_replace_rate']:.3f}"
            )
            print(
                f"{ALGO_SPECS[row['algo_key']]['display']}: "
                f"relaxed={row['shield_mode_relaxed_rate']:.3f}, "
                f"normal={row['shield_mode_normal_rate']:.3f}, "
                f"guarded={row['shield_mode_guarded_rate']:.3f}, "
                f"switches={row['shield_mode_switches']:.3f}, "
                f"guarded_replace={row['shield_replace_rate_guarded_only']:.3f}"
            )

    if "papd" in metrics:
        base = metrics["papd"]
        print("\n以 PAPD 为主体的对比")
        print("-" * 100)
        print("主体算法: PAPD (成功率越高越好，风险/步数/信念检测越低越好，对齐得分越高越好)")
        for algo_key in algo_keys:
            if algo_key == "papd":
                continue
            other = metrics[algo_key]
            print(
                f"{ALGO_SPECS[algo_key]['display']}: 相对 PAPD 的差异: "
                f"成功率 {other['success_rate'] - base['success_rate']:+.1f} 点"
                f"({_pct_diff(other['success_rate'], base['success_rate']):+.1f}%), "
                f"总体风险 {other['avg_risk'] - base['avg_risk']:+.4f} "
                f"({_pct_diff(other['avg_risk'], base['avg_risk']):+.1f}%), "
                f"关键风险 {other['avg_key_risk'] - base['avg_key_risk']:+.4f} "
                f"({_pct_diff(other['avg_key_risk'], base['avg_key_risk']):+.1f}%), "
                f"信念检测 {other['belief_detection'] - base['belief_detection']:+.4f} "
                f"({_pct_diff(other['belief_detection'], base['belief_detection']):+.1f}%), "
                f"对齐得分 {other['belief_alignment'] - base['belief_alignment']:+.4f} "
                f"({_pct_diff(other['belief_alignment'], base['belief_alignment']):+.1f}%), "
                f"平均步数 {other['avg_steps'] - base['avg_steps']:+.1f} "
                f"({_pct_diff(other['avg_steps'], base['avg_steps']):+.1f}%)"
            )


def print_converged_summary_pomdp(
    algo_keys: List[str],
    results_by_algo: Dict[str, Dict[int, Dict[str, Any]]],
) -> None:
    print("\n" + "=" * 120)
    print("窗口汇总 (POMDP)")
    print("=" * 120)
    print("说明: 基于当前已评估 checkpoints 的后段稳定窗口自动提取收敛区间，再对该区间做单独汇总。")
    print("默认规则: 从后 40% 训练阶段开始搜索，窗口=5；要求成功率、风险、关键风险、步数波动落在稳定阈值内。")

    window_results_by_algo: Dict[str, Dict[int, Dict[str, Any]]] = {}
    window_meta: Dict[str, Dict[str, Any]] = {}
    for algo_key in algo_keys:
        selection = _select_converged_tail_pomdp(results_by_algo[algo_key])
        window_results_by_algo[algo_key] = selection["selected_results"]
        window_meta[algo_key] = selection

    print(
        f"\n{'Algorithm':<24} {'Start':>8} {'Ckpts':>7} {'Succ(%)':>10} {'Risk':>10} "
        f"{'KeyRisk':>10} {'BeliefDet':>10} {'Align':>10} {'Alert':>10} {'Subnet':>10} "
        f"{'Target':>10} {'SubMax':>10} {'Steps':>10}"
    )
    print("-" * 152)
    summary_rows = _aggregate_pomdp_summary_rows(algo_keys, window_results_by_algo)
    for row in summary_rows:
        meta = window_meta[row["algo_key"]]
        print(
            f"{ALGO_SPECS[row['algo_key']]['display']:<24} {meta['start_iter']:>8d} "
            f"{len(window_results_by_algo[row['algo_key']]):>7d} "
            f"{row['success_rate']:>10.1f} {row['avg_risk']:>10.4f} {row['avg_key_risk']:>10.4f} "
            f"{row['belief_detection']:>10.4f} {row['belief_alignment']:>10.4f} "
            f"{row['avg_alert']:>10.4f} {row['avg_subnet']:>10.4f} "
            f"{row['avg_target_subnet']:>10.4f} {row['avg_subnet_max']:>10.4f} "
            f"{row['avg_steps']:>10.1f}"
        )

    print("\n窗口提取说明")
    print("-" * 100)
    for algo_key in algo_keys:
        meta = window_meta[algo_key]
        mode = "fallback" if meta["fallback"] else "stable"
        print(
            f"{ALGO_SPECS[algo_key]['display']}: start_iter={meta['start_iter']}, "
            f"used_ckpts={len(window_results_by_algo[algo_key])}, mode={mode}, reason={meta['reason']}"
        )

    shield_rows = [row for row in summary_rows if row.get("shield_intervention_rate", 0.0) > 0.0]
    if shield_rows:
        print("\n安全盾统计(窗口平均, POMDP)")
        print("-" * 100)
        for row in shield_rows:
            print(
                f"{ALGO_SPECS[row['algo_key']]['display']}: "
                f"intervention={row['shield_intervention_rate']:.3f}, "
                f"rerank={row['shield_rerank_rate']:.3f}, "
                f"replace={row['shield_replace_rate']:.3f}"
            )
            print(
                f"{ALGO_SPECS[row['algo_key']]['display']}: "
                f"relaxed={row['shield_mode_relaxed_rate']:.3f}, "
                f"normal={row['shield_mode_normal_rate']:.3f}, "
                f"guarded={row['shield_mode_guarded_rate']:.3f}, "
                f"switches={row['shield_mode_switches']:.3f}, "
                f"guarded_replace={row['shield_replace_rate_guarded_only']:.3f}"
            )

    _print_papd_focused_summary_pomdp(summary_rows, "窗口平均")


def main() -> None:
    print("=" * 110)
    print("统一 POMDP 算法对比评估")
    print("=" * 110)

    algo_keys = _select_algorithms()
    algo_data = _collect_algorithm_checkpoints(algo_keys)

    print("\n已选择算法：")
    for algo_key in algo_keys:
        spec = algo_data[algo_key]
        print(f"  - {ALGO_SPECS[algo_key]['display']}: {len(spec['iter_specs'])} 个 checkpoint")

    num_episodes = input("请输入每个 checkpoint 的评估回合数 (默认 40): ").strip()
    num_episodes = int(num_episodes) if num_episodes.isdigit() else 40

    eval_seed = input("请输入评估随机种子起始值 (默认 90000): ").strip()
    eval_seed_start = int(eval_seed) if eval_seed.isdigit() else 90000

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[OK] 设备: {device}")
    print(f"[OK] 每个 checkpoint 评估回合数: {num_episodes}")
    print(f"[OK] 评估随机种子起始值: {eval_seed_start}")

    print_fairness_summary(algo_keys, algo_data)

    results_by_algo: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for algo_key in algo_keys:
        print("\n" + "=" * 110)
        print(f"开始评估 {ALGO_SPECS[algo_key]['display']} Checkpoints")
        print("=" * 110)
        results_by_algo[algo_key] = evaluate_all_checkpoints_pomdp(
            algo_data[algo_key]["ckpt_dir"],
            algo_data[algo_key]["iter_specs"],
            num_episodes,
            device,
            eval_seed_start,
        )

    print_common_iter_table(algo_keys, results_by_algo)
    print_extended_analysis_pomdp(algo_keys, results_by_algo)
    print_overall_summary_pomdp(algo_keys, results_by_algo)
    print_best_checkpoint_summary_pomdp(
        algo_keys,
        algo_data,
        results_by_algo,
        num_episodes=num_episodes,
        device=device,
        eval_seed_start=eval_seed_start,
    )

    print("\n" + "=" * 110)
    print("评估完成")
    print("=" * 110)


if __name__ == "__main__":
    main()

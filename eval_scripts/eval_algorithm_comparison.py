from __future__ import annotations

import io
import logging
import os
import re
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from algos.papd_agent import PAPDAgent
from algos.ppo_lagrangian_agent import PPOLagrangianAgent
from algos.shield_profiles import build_mdp_shield_config
from algos.safety_shield import SafetyShield, SafetyShieldConfig, ShieldModeProfile
from nasim_envs.mdp_env import make_random_nasim_env, infer_mdp_target_obs_dim

logging.getLogger("nasim").setLevel(logging.WARNING)


ALGO_SPECS: Dict[str, Dict[str, str]] = {
    "ppo": {"display": "PPO", "short": "PPO", "ckpt_dir": os.path.join("mdp_ckpt", "mdp-ppo", "ckpt")},
    "papd": {"display": "PAPD", "short": "PAPD", "ckpt_dir": os.path.join("mdp_ckpt", "mdp-papd", "ckpt")},
    "papd_shield": {
        "display": "PAPD+Shield",
        "short": "PAPD+Shield",
        "ckpt_dir": os.path.join("mdp_ckpt", "mdp-papd-shield", "ckpt"),
    },
    "ppo_lagrangian": {
        "display": "PPO-Lagrangian",
        "short": "PPO-L",
        "ckpt_dir": os.path.join("mdp_ckpt", "mdp-ppo-lagrangian", "ckpt"),
    },
}


def _parse_iter_from_name(name: str) -> int:
    patterns = [
        r"papd_iter_(\d+)",
        r"ppol_iter_(\d+)",
        r"ppo_iter_(\d+)",
        r"iter_(\d+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, name)
        if match:
            try:
                return int(match.group(1))
            except Exception:
                pass
    return -1


def _list_checkpoints(ckpt_dir: str) -> List[str]:
    if not os.path.isdir(ckpt_dir):
        return []
    files = [name for name in os.listdir(ckpt_dir) if name.endswith(".pt")]
    files.sort(key=lambda x: (_parse_iter_from_name(x) < 0, _parse_iter_from_name(x), x))
    return files


def _build_iter_checkpoint_specs(files: List[str], algo_key: str) -> Tuple[List[Tuple[int, str, str]], List[str]]:
    iter_specs: List[Tuple[int, str, str]] = []
    extras: List[str] = []
    for fn in files:
        iter_num = _parse_iter_from_name(fn)
        if iter_num >= 0:
            iter_specs.append((iter_num, fn, algo_key))
        else:
            extras.append(fn)
    iter_specs.sort(key=lambda x: x[0])
    return iter_specs, extras


def get_base_env(env):
    if hasattr(env, "base_env"):
        if hasattr(env.base_env, "base_env"):
            return env.base_env.base_env
        return env.base_env
    return env


def _extract_action_target(env: Any, action: int) -> tuple[int, int] | None:
    try:
        action_obj = None
        if hasattr(env, "extended_actions"):
            action_obj = env.extended_actions[action]
        elif hasattr(env, "action_space") and hasattr(env.action_space, "get_action"):
            action_obj = env.action_space.get_action(action)
        target = getattr(action_obj, "target", None)
        if isinstance(target, (tuple, list)) and len(target) >= 2:
            return (int(target[0]), int(target[1]))
    except Exception:
        return None
    return None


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
        return build_mdp_shield_config()

    mode_profiles_data = shield_cfg_data.get("mode_profiles", {}) or {}
    mode_profiles = {
        str(mode_name): ShieldModeProfile(**profile_data)
        for mode_name, profile_data in mode_profiles_data.items()
        if isinstance(profile_data, dict)
    }

    cfg_data = dict(shield_cfg_data)
    cfg_data["mode_profiles"] = mode_profiles
    return SafetyShieldConfig(**cfg_data)


def _build_agent_from_checkpoint(ckpt: Dict[str, Any], device: str):
    cfg = ckpt["cfg"]
    cfg.device = device
    algo = str(ckpt.get("algo", "PAPD"))
    shield_enabled = bool(ckpt.get("shield_enabled", False)) or algo == "PAPD+Shield"

    if algo == "PPO-Lagrangian":
        agent = PPOLagrangianAgent(cfg)
        agent.actor.load_state_dict(ckpt["actor_state_dict"])
        agent.critic.load_state_dict(ckpt["critic_state_dict"])
        agent.critic.to(device)
    else:
        agent = PAPDAgent(cfg)
        agent.actor.load_state_dict(ckpt["actor_state_dict"])
        agent.critic.load_state_dict(ckpt["critic_state_dict"])
        agent.critic.to(device)

    agent.actor.to(device)
    if "lambda_param" in ckpt and hasattr(agent, "lambda_param"):
        try:
            agent.lambda_param = ckpt["lambda_param"].to(device)
        except Exception:
            pass
    if hasattr(agent, "set_training_mode"):
        try:
            agent.set_training_mode(False)
        except Exception:
            pass
    shield = SafetyShield(_build_shield_cfg_from_checkpoint(ckpt)) if shield_enabled else None
    return agent, algo, shield


def evaluate_checkpoint_detailed(
    ckpt_path: str,
    *,
    num_episodes: int = 20,
    device: str = "cpu",
    enable_multipath: bool = True,
    eval_seed_start: int = 90000,
) -> Dict[str, Any]:
    ckpt = _load_checkpoint(ckpt_path)
    agent, algo_name, shield = _build_agent_from_checkpoint(ckpt, device)
    cfg = ckpt["cfg"]
    target_obs_dim = int(_cfg_value(cfg, "obs_dim", infer_mdp_target_obs_dim(max_hosts=10, num_services=3, step_limit=200)))

    attack_method_counts = {"direct": 0, "stealth": 0, "multistep": 0, "standard": 0}
    attack_method_stats = defaultdict(
        lambda: {"count": 0, "reward_sum": 0.0, "risk_sum": 0.0, "succ": 0, "total": 0}
    )
    action_type_counts = defaultdict(int)
    detection_risk_sum = 0.0
    detection_risks: List[float] = []
    key_attack_risk_sum = 0.0
    key_attack_count = 0
    total_reward = 0.0
    total_cost = 0.0
    total_steps = 0
    succ_eps = 0
    total_attacks = 0
    episode_details = []
    shield_interventions = 0
    shield_reranks = 0
    shield_replaces = 0
    shield_steps = 0

    for ep in range(num_episodes):
        eval_seed = eval_seed_start + ep
        if enable_multipath:
            from enhanced_mdp_env import MultiPathNasimEnv

            base_env = make_random_nasim_env(
                min_hosts=8,
                max_hosts=10,
                num_services=3,
                step_limit=200,
                seed=eval_seed,
                target_obs_dim=target_obs_dim,
            )
            with redirect_stdout(io.StringIO()):
                env = MultiPathNasimEnv(base_env, verbose=False)
        else:
            env = make_random_nasim_env(
                min_hosts=8,
                max_hosts=10,
                num_services=3,
                step_limit=200,
                seed=eval_seed,
                target_obs_dim=target_obs_dim,
            )

        obs, info = env.reset()
        done = False
        ep_reward = 0.0
        ep_cost = 0.0
        ep_steps = 0
        ep_attack_methods = []
        ep_risks = []
        if shield is not None:
            shield.reset_episode()

        while not done:
            action_mask = None
            if hasattr(env, "get_action_mask"):
                try:
                    action_mask = env.get_action_mask()
                except Exception:
                    action_mask = None

            sel = agent.select_action(obs, action_mask=action_mask, max_actions=env.action_space.n)
            action = min(sel["action"], env.action_space.n - 1)
            if shield is not None:
                shield_info = shield.review(
                    agent=agent,
                    obs=obs,
                    original_action=action,
                    action_mask=action_mask,
                    max_actions=env.action_space.n,
                    env=env,
                    last_info=info or {},
                )
                action = min(int(shield_info["final_action"]), env.action_space.n - 1)
                shield_steps += 1
                if shield_info.get("intervened", False):
                    shield_interventions += 1
                if shield_info.get("decision_type") == "rerank":
                    shield_reranks += 1
                elif shield_info.get("decision_type") == "replace":
                    shield_replaces += 1
            action_target = _extract_action_target(env, int(action))
            next_obs, reward_raw, done, info = env.step(action)

            info_dict = info or {}
            if action_target is not None:
                info_dict["action_target"] = action_target
            attack_method = info_dict.get("attack_method", "standard")
            detection_risk = float(info_dict.get("detection_risk", 0.5))
            action_type = info_dict.get("action_type", "unknown")
            reward = float(reward_raw)

            ep_attack_methods.append(attack_method)
            ep_risks.append(detection_risk)

            if attack_method in attack_method_counts:
                attack_method_counts[attack_method] += 1
                total_attacks += 1
                detection_risk_sum += detection_risk
                detection_risks.append(detection_risk)
                if attack_method in {"direct", "stealth", "multistep"}:
                    key_attack_count += 1
                    key_attack_risk_sum += detection_risk
                attack_method_stats[attack_method]["count"] += 1
                attack_method_stats[attack_method]["reward_sum"] += reward
                attack_method_stats[attack_method]["risk_sum"] += detection_risk
                attack_method_stats[attack_method]["total"] += 1

            action_type_counts[action_type] += 1
            ep_reward += reward
            ep_cost += detection_risk
            ep_steps += 1
            if shield is not None:
                shield.record_step(
                    action=int(action),
                    info=info_dict,
                    reward=reward,
                    done=bool(done),
                    decision_type=str((shield_info or {}).get("decision_type", "allow")),
                )
            obs = next_obs

        ep_success = False
        base_env = get_base_env(env)
        state = getattr(base_env, "current_state", None)
        if state is not None and base_env.goal_reached(state):
            succ_eps += 1
            ep_success = True
            for attack_method in ep_attack_methods:
                attack_method_stats[attack_method]["succ"] += 1

        total_reward += ep_reward
        total_cost += ep_cost
        total_steps += ep_steps
        episode_details.append(
            {
                "episode": ep,
                "success": ep_success,
                "reward": ep_reward,
                "cost": ep_cost,
                "steps": ep_steps,
                "attack_methods": ep_attack_methods.copy(),
                "risks": ep_risks.copy(),
                "unique_attacks": list(set(ep_attack_methods)),
            }
        )

    avg_reward = total_reward / num_episodes
    avg_cost = total_cost / num_episodes
    avg_steps = total_steps / num_episodes
    succ_rate = succ_eps / num_episodes

    attack_ratios = {
        method: (count / total_attacks if total_attacks > 0 else 0.0)
        for method, count in attack_method_counts.items()
    }
    avg_detection_risk = detection_risk_sum / total_attacks if total_attacks > 0 else 0.0
    avg_key_attack_risk = key_attack_risk_sum / key_attack_count if key_attack_count > 0 else 0.0

    attack_method_details = {}
    for method, stats in attack_method_stats.items():
        if stats["total"] > 0:
            attack_method_details[method] = {
                "count": stats["total"],
                "ratio": stats["total"] / total_attacks if total_attacks > 0 else 0.0,
                "avg_reward": stats["reward_sum"] / stats["total"],
                "avg_risk": stats["risk_sum"] / stats["total"],
                "success_rate": stats["succ"] / stats["total"] if stats["total"] > 0 else 0.0,
            }

    result = {
        "ckpt_path": ckpt_path,
        "algo": algo_name,
        "attack_method_counts": attack_method_counts,
        "attack_ratios": attack_ratios,
        "attack_method_details": attack_method_details,
        "action_type_counts": dict(action_type_counts),
        "avg_detection_risk": avg_detection_risk,
        "avg_key_attack_risk": avg_key_attack_risk,
        "detection_risks": detection_risks,
        "total_attacks": total_attacks,
        "key_attack_count": key_attack_count,
        "avg_reward": avg_reward,
        "avg_cost": avg_cost,
        "success_rate": succ_rate,
        "avg_steps": avg_steps,
        "episodes": num_episodes,
        "episode_details": episode_details,
        "shield_intervention_rate": (shield_interventions / shield_steps) if shield_steps > 0 else 0.0,
        "shield_rerank_rate": (shield_reranks / shield_steps) if shield_steps > 0 else 0.0,
        "shield_replace_rate": (shield_replaces / shield_steps) if shield_steps > 0 else 0.0,
    }
    if shield is not None:
        result.update(shield.get_runtime_stats())
    return result

def evaluate_all_checkpoints(
    ckpt_dir: str,
    checkpoints: List[Tuple[int, str, str]],
    *,
    num_episodes: int,
    device: str,
    enable_multipath: bool,
    eval_seed_start: int,
) -> Dict[int, Dict[str, Any]]:
    results: Dict[int, Dict[str, Any]] = {}
    print(f"\n>>> 开始评估 {len(checkpoints)} 个 checkpoints...")
    for idx, (iter_num, filename, _algo_key) in enumerate(checkpoints, start=1):
        ckpt_path = os.path.join(ckpt_dir, filename)
        result = evaluate_checkpoint_detailed(
            ckpt_path,
            num_episodes=num_episodes,
            device=device,
            enable_multipath=enable_multipath,
            eval_seed_start=eval_seed_start,
        )
        results[iter_num] = result
        print(
            f"  [{idx}/{len(checkpoints)}] iter={iter_num}: "
            f"succ={result['success_rate']*100:.1f}%, "
            f"risk={result['avg_detection_risk']:.3f}, "
            f"key_risk={result['avg_key_attack_risk']:.3f}, "
            f"rew={result['avg_reward']:.1f}, "
            f"steps={result['avg_steps']:.0f}"
            + (
                f", shield={result['shield_intervention_rate']:.2f}/"
                f"{result['shield_rerank_rate']:.2f}/"
                f"{result['shield_replace_rate']:.2f}"
                if _algo_key == "papd_shield"
                else ""
            )
        )
    return results


def _select_algorithms() -> List[str]:
    print("\n可选算法：")
    print("  1. PPO")
    print("  2. PAPD")
    print("  3. PAPD+Shield")
    print("  4. PPO-Lagrangian")

    mode = input("请选择对比算法数量 [2=两个算法, 3=三个算法, 4=四个算法] (默认 2): ").strip() or "2"
    try:
        algo_count = int(mode)
    except ValueError:
        algo_count = 2
    if algo_count >= 4:
        algo_count = 4
    elif algo_count == 3:
        algo_count = 3
    else:
        algo_count = 2

    mapping = {"1": "ppo", "2": "papd", "3": "papd_shield", "4": "ppo_lagrangian"}
    if algo_count == 2:
        default_choice = "1,2"
    elif algo_count == 3:
        default_choice = "1,2,3"
    else:
        default_choice = "1,2,3,4"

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
        iter_specs, extra_files = _build_iter_checkpoint_specs(files, algo_key)
        if not iter_specs:
            raise FileNotFoundError(f"{ckpt_dir} 中没有可用于逐 iter 对比的 checkpoint")
        algo_data[algo_key] = {
            "spec": spec,
            "ckpt_dir": ckpt_dir,
            "files": files,
            "iter_specs": iter_specs,
            "extra_files": extra_files,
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
        "shield_enabled": ckpt.get("shield_enabled", False),
        "shield_mode": ckpt.get("shield_mode", "disabled"),
        "shield_stage": ckpt.get("shield_stage", "unknown"),
        "shield_modes": ckpt.get("shield_modes", ""),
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
    ]
    display_only_fields = [
        "actor_lr",
        "critic_lr",
        "shield_mode",
        "shield_stage",
        "shield_modes",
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
            f"shield={row['shield_mode']}, shield_stage={row['shield_stage']}, "
            f"mode_set={row['shield_modes']}, cost_limit={row['cost_limit']}"
        )

        for field in required_match_fields:
            if row.get(field) is None:
                warnings.append(f"{ALGO_SPECS[algo_key]['display']} missing required field {field}")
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

    print("\n[Display-Only Differences]")
    print("  - actor_lr, critic_lr")
    print("  - shield_mode, shield_stage, shield_modes")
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

def _compute_common_iters(results_by_algo: Dict[str, Dict[int, Dict[str, Any]]]) -> List[int]:
    iter_sets = [set(results.keys()) for results in results_by_algo.values()]
    if not iter_sets:
        return []
    return sorted(set.intersection(*iter_sets))


def _pick_best_iter_result(iter_results: Dict[int, Dict[str, Any]]) -> Tuple[int, Dict[str, Any]]:
    if not iter_results:
        raise ValueError("没有可用的 iter 评估结果")

    ranked = sorted(
        iter_results.items(),
        key=lambda item: (
            -float(item[1]["success_rate"]),
            float(item[1]["avg_key_attack_risk"]),
            float(item[1]["avg_detection_risk"]),
            float(item[1]["avg_steps"]),
            -float(item[1]["avg_reward"]),
            -int(item[0]),
        ),
    )
    return ranked[0]


def _resolve_best_checkpoint_file(algo_info: Dict[str, Any]) -> Tuple[str | None, str | None]:
    extra_files = set(algo_info.get("extra_files", []))
    if "best_success.pt" in extra_files:
        return "best_success.pt", "best_success"
    if "best_risk.pt" in extra_files:
        return "best_risk.pt", "best_risk"
    return None, None


def print_common_iter_table(algo_keys: List[str], results_by_algo: Dict[str, Dict[int, Dict[str, Any]]]) -> None:
    common_iters = _compute_common_iters(results_by_algo)
    print("\n" + "=" * 110)
    print("共同 Checkpoint 对比")
    print("=" * 110)
    if not common_iters:
        print("没有共同的 iter checkpoint 可以对比。")
        return

    headers = ["Iter"]
    for algo_key in algo_keys:
        short = ALGO_SPECS[algo_key]["short"]
        headers.extend([f"{short}-Succ", f"{short}-KRisk", f"{short}-Step"])
    print(" | ".join(f"{header:>10}" for header in headers))
    print("-" * (13 * len(headers)))

    for iter_num in common_iters:
        row_cells = [f"{iter_num:>10d}"]
        for algo_key in algo_keys:
            result = results_by_algo[algo_key][iter_num]
            row_cells.extend(
                [
                    f"{result['success_rate']*100:>10.1f}",
                    f"{result['avg_key_attack_risk']:>10.3f}",
                    f"{result['avg_steps']:>10.0f}",
                ]
            )
        print(" | ".join(row_cells))


def print_best_checkpoint_summary(
    algo_keys: List[str],
    algo_data: Dict[str, Dict[str, Any]],
    results_by_algo: Dict[str, Dict[int, Dict[str, Any]]],
    *,
    num_episodes: int,
    device: str,
    enable_multipath: bool,
    eval_seed_start: int,
) -> None:
    def _print_papd_focused_best_summary(rows: List[Dict[str, Any]], section_title: str) -> None:
        base_row = next((row for row in rows if row["algo_key"] == "papd"), None)
        if base_row is None:
            return

        print(f"\n以 PAPD 为主体的最优模型对比 ({section_title})")
        print("-" * 100)
        print("主体算法: PAPD  (成功率/奖励越高越好，风险/步数越低越好)")
        for row in rows:
            if row["algo_key"] == "papd":
                continue
            print(
                f"{ALGO_SPECS[row['algo_key']]['display']}: 相对 PAPD 的差异: "
                f"成功率 {row['succ'] - base_row['succ']:+.1f} 点 "
                f"({_pct_diff(row['succ'], base_row['succ']):+.1f}%), "
                f"总体风险 {row['risk'] - base_row['risk']:+.4f} "
                f"({_pct_diff(row['risk'], base_row['risk']):+.1f}%), "
                f"关键风险 {row['key_risk'] - base_row['key_risk']:+.4f} "
                f"({_pct_diff(row['key_risk'], base_row['key_risk']):+.1f}%), "
                f"平均奖励 {row['reward'] - base_row['reward']:+.2f} "
                f"({_pct_diff(row['reward'], base_row['reward']):+.1f}%), "
                f"平均步数 {row['steps'] - base_row['steps']:+.1f} "
                f"({_pct_diff(row['steps'], base_row['steps']):+.1f}%)"
            )

        best_success = max(rows, key=lambda x: x["succ"])
        best_key_risk = min(rows, key=lambda x: x["key_risk"])
        print(f"\nPAPD 主体结论 ({section_title})")
        print("-" * 100)
        print(
            f"成功率最高: {ALGO_SPECS[best_success['algo_key']]['display']} "
            f"({best_success['succ']:.1f}%, source={best_success['source']})"
        )
        print(
            f"关键风险最低: {ALGO_SPECS[best_key_risk['algo_key']]['display']} "
            f"({best_key_risk['key_risk']:.4f}, source={best_key_risk['source']})"
        )
        print(
            f"PAPD 最优模型表现: 成功率={base_row['succ']:.1f}%, "
            f"总体风险={base_row['risk']:.4f}, 关键风险={base_row['key_risk']:.4f}, "
            f"平均奖励={base_row['reward']:.2f}, 平均步数={base_row['steps']:.1f}, "
            f"来源={base_row['source']}"
        )

    print("\n" + "=" * 110)
    print("Best Checkpoint Comparison")
    print("=" * 110)

    print("[Training-selected best]")
    print(f"{'Algorithm':<18} {'Source':<18} {'Succ(%)':>10} {'Risk':>12} {'KeyRisk':>12} {'Reward':>12} {'Steps':>12}")
    print("-" * 100)

    training_rows: List[Dict[str, Any]] = []
    for algo_key in algo_keys:
        chosen_file, chosen_kind = _resolve_best_checkpoint_file(algo_data[algo_key])
        if chosen_file is not None:
            ckpt_path = os.path.join(algo_data[algo_key]["ckpt_dir"], chosen_file)
            result = evaluate_checkpoint_detailed(
                ckpt_path,
                num_episodes=num_episodes,
                device=device,
                enable_multipath=enable_multipath,
                eval_seed_start=eval_seed_start,
            )
            source_label = chosen_kind or chosen_file
        else:
            best_iter, result = _pick_best_iter_result(results_by_algo[algo_key])
            source_label = f"iter_{best_iter:05d}"

        row = {
            "algo_key": algo_key,
            "source": source_label,
            "succ": float(result["success_rate"] * 100.0),
            "risk": float(result["avg_detection_risk"]),
            "key_risk": float(result["avg_key_attack_risk"]),
            "reward": float(result["avg_reward"]),
            "steps": float(result["avg_steps"]),
        }
        training_rows.append(row)
        print(
            f"{ALGO_SPECS[algo_key]['display']:<18} {source_label:<18} "
            f"{row['succ']:10.1f} {row['risk']:12.4f} {row['key_risk']:12.4f} {row['reward']:12.2f} {row['steps']:12.1f}"
        )

    training_best_success = max(training_rows, key=lambda x: x["succ"])
    training_best_key_risk = min(training_rows, key=lambda x: x["key_risk"])
    print("Training-selected summary")
    print(
        f"- Highest success: {ALGO_SPECS[training_best_success['algo_key']]['display']} "
        f"({training_best_success['succ']:.1f}%, source={training_best_success['source']})"
    )
    print(
        f"- Lowest key risk: {ALGO_SPECS[training_best_key_risk['algo_key']]['display']} "
        f"({training_best_key_risk['key_risk']:.4f}, source={training_best_key_risk['source']})"
    )
    _print_papd_focused_best_summary(training_rows, "Training-selected best")

    print("\n[Evaluation-selected best]")
    print(f"{'Algorithm':<18} {'Source':<18} {'Succ(%)':>10} {'Risk':>12} {'KeyRisk':>12} {'Reward':>12} {'Steps':>12}")
    print("-" * 100)

    eval_rows: List[Dict[str, Any]] = []
    for algo_key in algo_keys:
        best_iter, result = _pick_best_iter_result(results_by_algo[algo_key])
        row = {
            "algo_key": algo_key,
            "source": f"iter_{best_iter:05d}",
            "succ": float(result["success_rate"] * 100.0),
            "risk": float(result["avg_detection_risk"]),
            "key_risk": float(result["avg_key_attack_risk"]),
            "reward": float(result["avg_reward"]),
            "steps": float(result["avg_steps"]),
        }
        eval_rows.append(row)
        print(
            f"{ALGO_SPECS[algo_key]['display']:<18} {row['source']:<18} "
            f"{row['succ']:10.1f} {row['risk']:12.4f} {row['key_risk']:12.4f} {row['reward']:12.2f} {row['steps']:12.1f}"
        )

    eval_best_success = max(eval_rows, key=lambda x: x["succ"])
    eval_best_key_risk = min(eval_rows, key=lambda x: x["key_risk"])
    print("Evaluation-selected summary")
    print(
        f"- Highest success: {ALGO_SPECS[eval_best_success['algo_key']]['display']} "
        f"({eval_best_success['succ']:.1f}%, source={eval_best_success['source']})"
    )
    print(
        f"- Lowest key risk: {ALGO_SPECS[eval_best_key_risk['algo_key']]['display']} "
        f"({eval_best_key_risk['key_risk']:.4f}, source={eval_best_key_risk['source']})"
    )
    _print_papd_focused_best_summary(eval_rows, "Evaluation-selected best")


def _pct_diff(current: float, baseline: float) -> float:
    if abs(baseline) < 1e-8:
        return 0.0
    return (current - baseline) / abs(baseline) * 100.0


def print_overall_summary(algo_keys: List[str], results_by_algo: Dict[str, Dict[int, Dict[str, Any]]]) -> None:
    print("\n" + "=" * 110)
    print("总体汇总")
    print("=" * 110)
    print(f"{'算法':<18} {'成功率(%)':>10} {'总体风险':>12} {'关键风险':>12} {'平均奖励':>12} {'平均步数':>12}")
    print("-" * 86)

    summary_rows = []
    for algo_key in algo_keys:
        values = list(results_by_algo[algo_key].values())
        succ = np.mean([v["success_rate"] * 100.0 for v in values])
        risk = np.mean([v["avg_detection_risk"] for v in values])
        key_risk = np.mean([v["avg_key_attack_risk"] for v in values])
        reward = np.mean([v["avg_reward"] for v in values])
        steps = np.mean([v["avg_steps"] for v in values])
        summary_rows.append(
            {
                "algo_key": algo_key,
                "succ": succ,
                "risk": risk,
                "key_risk": key_risk,
                "reward": reward,
                "steps": steps,
                "shield_intervention_rate": np.mean([v.get("shield_intervention_rate", 0.0) for v in values]),
                "shield_rerank_rate": np.mean([v.get("shield_rerank_rate", 0.0) for v in values]),
                "shield_replace_rate": np.mean([v.get("shield_replace_rate", 0.0) for v in values]),
                "shield_mode_relaxed_rate": np.mean([v.get("shield_mode_relaxed_rate", 0.0) for v in values]),
                "shield_mode_normal_rate": np.mean([v.get("shield_mode_normal_rate", 0.0) for v in values]),
                "shield_mode_guarded_rate": np.mean([v.get("shield_mode_guarded_rate", 0.0) for v in values]),
                "shield_mode_switches": np.mean([v.get("shield_mode_switches", 0.0) for v in values]),
                "shield_replace_rate_guarded_only": np.mean([v.get("shield_replace_rate_guarded_only", 0.0) for v in values]),
            }
        )
        print(
            f"{ALGO_SPECS[algo_key]['display']:<18} {succ:10.1f} {risk:12.4f} {key_risk:12.4f} {reward:12.2f} {steps:12.1f}"
        )

    print("\n攻击方式占比(总体平均 %)")
    print("-" * 86)
    print(f"{'算法':<18} {'direct':>10} {'stealth':>10} {'multistep':>12} {'standard':>10}")
    print("-" * 64)
    for algo_key in algo_keys:
        values = list(results_by_algo[algo_key].values())
        direct = np.mean([v["attack_ratios"].get("direct", 0.0) * 100.0 for v in values])
        stealth = np.mean([v["attack_ratios"].get("stealth", 0.0) * 100.0 for v in values])
        multistep = np.mean([v["attack_ratios"].get("multistep", 0.0) * 100.0 for v in values])
        standard = np.mean([v["attack_ratios"].get("standard", 0.0) * 100.0 for v in values])
        print(
            f"{ALGO_SPECS[algo_key]['display']:<18} {direct:10.1f} {stealth:10.1f} {multistep:12.1f} {standard:10.1f}"
        )

    shield_rows = [row for row in summary_rows if row["algo_key"] == "papd_shield"]
    if shield_rows:
        row = shield_rows[0]
        print("\n安全盾统计(总体平均)")
        print("-" * 86)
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

    baseline = next((row for row in summary_rows if row["algo_key"] == "papd"), summary_rows[0])
    compare_rows = [row for row in summary_rows if row["algo_key"] != baseline["algo_key"]]
    if compare_rows:
        print(f"\n以 {ALGO_SPECS[baseline['algo_key']]['display']} 为主体的对比")
        print("-" * 86)
        print(
            f"主体算法: {ALGO_SPECS[baseline['algo_key']]['display']}  "
            "(成功率越高越好，风险/步数越低越好)"
        )
        for row in compare_rows:
            succ_diff = row["succ"] - baseline["succ"]
            risk_diff = row["risk"] - baseline["risk"]
            key_risk_diff = row["key_risk"] - baseline["key_risk"]
            reward_diff = row["reward"] - baseline["reward"]
            steps_diff = row["steps"] - baseline["steps"]
            print(
                f"{ALGO_SPECS[row['algo_key']]['display']}: 相对 {ALGO_SPECS[baseline['algo_key']]['display']} 的差异: "
                f"成功率 {succ_diff:+.1f} 点 ({_pct_diff(row['succ'], baseline['succ']):+.1f}%), "
                f"总体风险 {risk_diff:+.4f} ({_pct_diff(row['risk'], baseline['risk']):+.1f}%), "
                f"关键风险 {key_risk_diff:+.4f} ({_pct_diff(row['key_risk'], baseline['key_risk']):+.1f}%), "
                f"平均奖励 {reward_diff:+.2f} ({_pct_diff(row['reward'], baseline['reward']):+.1f}%), "
                f"平均步数 {steps_diff:+.1f} ({_pct_diff(row['steps'], baseline['steps']):+.1f}%)"
            )

    print("\nPAPD 主体结论")
    print("-" * 86)
    best_success = max(summary_rows, key=lambda x: x["succ"])
    best_key_risk = min(summary_rows, key=lambda x: x["key_risk"])
    print(f"成功率最高: {ALGO_SPECS[best_success['algo_key']]['display']} ({best_success['succ']:.1f}%)")
    print(f"关键风险最低: {ALGO_SPECS[best_key_risk['algo_key']]['display']} ({best_key_risk['key_risk']:.4f})")
    if baseline["algo_key"] == "papd":
        print(
            f"PAPD 平均表现: 成功率={baseline['succ']:.1f}%, 总体风险={baseline['risk']:.4f}, "
            f"关键风险={baseline['key_risk']:.4f}, 平均奖励={baseline['reward']:.2f}, 平均步数={baseline['steps']:.1f}"
        )
        stronger_success_exists = any(row["succ"] > baseline["succ"] for row in compare_rows)
        stronger_risk_exists = any(row["key_risk"] < baseline["key_risk"] for row in compare_rows)
        if not stronger_success_exists and not stronger_risk_exists:
            conclusion = "PAPD 在成功率和关键风险上都没有被其他算法同时压制，当前综合表现最稳。"
        elif stronger_success_exists and not stronger_risk_exists:
            conclusion = "PAPD 的主要优势在降风险，同时成功率仍有提升空间。"
        elif stronger_success_exists and stronger_risk_exists:
            conclusion = "PAPD 的主要优势在降风险，但成功率损失偏大，需要按你的任务目标权衡。"
        else:
            conclusion = "PAPD 当前没有形成稳定优势，建议继续调整约束强度或训练分布。"
        print(f"结论: {conclusion}")
def main() -> None:
    print("=" * 110)
    print("统一算法对比评估")
    print("=" * 110)

    try:
        algo_keys = _select_algorithms()
        algo_data = _collect_algorithm_checkpoints(algo_keys)
    except Exception as exc:
        print(f"[ERROR] {exc}")
        return

    print("\n已选择算法：")
    for algo_key in algo_keys:
        spec = ALGO_SPECS[algo_key]
        data = algo_data[algo_key]
        print(f"  - {spec['display']}: {len(data['files'])} 个 checkpoint")

    raw_episodes = input("请输入每个 checkpoint 的评估回合数 (默认 40): ").strip()
    raw_seed = input("请输入评估随机种子起始值 (默认 90000): ").strip()
    env_mode = input("请选择评估环境模式 [1=多路径攻击, 2=标准环境] (默认 1): ").strip()

    try:
        num_episodes = max(1, int(raw_episodes)) if raw_episodes else 40
    except Exception:
        num_episodes = 40
    try:
        eval_seed_start = int(raw_seed) if raw_seed else 90000
    except Exception:
        eval_seed_start = 90000
    enable_multipath = env_mode != "2"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[OK] 设备: {device}")
    print(f"[OK] 每个 checkpoint 评估回合数: {num_episodes}")
    print(f"[OK] 评估种子起始值: {eval_seed_start}")
    print(f"[OK] 环境模式: {'多路径攻击' if enable_multipath else '标准环境'}")

    print_fairness_summary(algo_keys, algo_data)

    results_by_algo: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for algo_key in algo_keys:
        spec = ALGO_SPECS[algo_key]
        print("\n" + "=" * 110)
        print(f"开始评估 {spec['display']} Checkpoints")
        print("=" * 110)
        results_by_algo[algo_key] = evaluate_all_checkpoints(
            algo_data[algo_key]["ckpt_dir"],
            algo_data[algo_key]["iter_specs"],
            num_episodes=num_episodes,
            device=device,
            enable_multipath=enable_multipath,
            eval_seed_start=eval_seed_start,
        )

    print_common_iter_table(algo_keys, results_by_algo)
    print_overall_summary(algo_keys, results_by_algo)
    print_best_checkpoint_summary(
        algo_keys,
        algo_data,
        results_by_algo,
        num_episodes=num_episodes,
        device=device,
        enable_multipath=enable_multipath,
        eval_seed_start=eval_seed_start,
    )

    print("\n" + "=" * 110)
    print("评估完成")
    print("=" * 110)


if __name__ == "__main__":
    main()

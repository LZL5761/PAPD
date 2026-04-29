from __future__ import annotations

import csv
import json
import os
import shutil
from dataclasses import asdict, replace
from typing import Any, Dict, List, Sequence

import torch

from algos.safety_shield import SafetyShieldConfig, ShieldModeProfile
from algos.shield_profiles import build_pomdp_shield_config
from pomdp_mixed_training_support import run_pomdp_mixed_training
from train_nasim_pomdp import (
    CONSTRAINT_MODE,
    COST_LIMIT_POLICY,
    MIXED_SCENE_MAX_SEARCH_MULTIPLIER,
    MIXED_SCENES_PER_UPDATE,
    POMDP_MASK_VERSION,
    POMDP_MAX_HOSTS,
    POMDP_MIN_HOSTS,
    SCENE_MIX_VERSION,
    SEED_POLICY,
    TRAINING_PROTOCOL_VERSION,
    _build_checkpoint,
    collect_trajectory,
    get_base_env,
)


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RUN_ROOT = os.path.join(PROJECT_ROOT, "tuning_runs", "pomdp_param_family")

STAGE1_ITERS = 60
STAGE2_ITERS = 100
FINAL_ITERS = 200
KEEP_STAGE1 = 4
KEEP_STAGE2 = 2

CKPT_INTERVAL = 10
STEPS_PER_ITER = 4096
MIN_HOSTS = POMDP_MIN_HOSTS
MAX_HOSTS = POMDP_MAX_HOSTS
NUM_SERVICES = 3
STEP_LIMIT = 200


PARAMETER_DESIGN_NOTES = {
    "ppo": (
        "Eight groups span actor LR and entropy only. PPO has no safety constraint, "
        "so selection is based on success, reward, and step efficiency."
    ),
    "ppo_lagrangian": (
        "Eight groups mirror the MDP PPO-Lagrangian family: actor LR, lambda LR, and cost_weight. "
        "The candidates include success-leaning, conservative-safe, and balanced variants."
    ),
    "papd": (
        "Eight groups mirror the MDP PAPD family: actor LR, InvLin scale, PID gains, and cost_weight. "
        "The goal is to find the best PAPD tradeoff without using a shield."
    ),
    "papd_shield": (
        "Eight groups combine PAPD candidates with POMDP shield pressure thresholds, rerank thresholds, "
        "high-risk cutoff, and weak-coupling bonuses. PAPD+Shield is tuned as PAPD plus a shield, "
        "not as a separately hand-ordered baseline."
    ),
}


def _profile_dict(profile: ShieldModeProfile) -> Dict[str, Any]:
    return asdict(profile)


def _build_shield_variant(
    *,
    pressure: Dict[str, float],
    relaxed: Dict[str, Any],
    normal: Dict[str, Any],
    guarded: Dict[str, Any],
    high_risk_cutoff: float | None = None,
) -> SafetyShieldConfig:
    base = build_pomdp_shield_config()
    mode_profiles = {
        "relaxed": replace(base.mode_profiles["relaxed"], **relaxed),
        "normal": replace(base.mode_profiles["normal"], **normal),
        "guarded": replace(base.mode_profiles["guarded"], **guarded),
    }
    kwargs = {
        "relaxed_to_normal_pressure": pressure.get(
            "relaxed_to_normal_pressure", base.relaxed_to_normal_pressure
        ),
        "normal_to_guarded_pressure": pressure.get(
            "normal_to_guarded_pressure", base.normal_to_guarded_pressure
        ),
        "normal_to_relaxed_pressure": pressure.get(
            "normal_to_relaxed_pressure", base.normal_to_relaxed_pressure
        ),
        "guarded_to_normal_pressure": pressure.get(
            "guarded_to_normal_pressure", base.guarded_to_normal_pressure
        ),
        "mode_profiles": mode_profiles,
    }
    if high_risk_cutoff is not None:
        kwargs["high_risk_cutoff"] = high_risk_cutoff
    return replace(base, **kwargs)


PPO_GROUPS: List[Dict[str, Any]] = [
    {
        "tag": "po_a_mdp_base",
        "rationale": "MDP-compatible PPO baseline.",
        "ppo": {"actor_lr": 1.0e-4, "entropy_coef": 0.010},
    },
    {
        "tag": "po_b_fast",
        "rationale": "Faster actor update for POMDP exploration.",
        "ppo": {"actor_lr": 2.0e-4, "entropy_coef": 0.010},
    },
    {
        "tag": "po_c_original_fast",
        "rationale": "Original POMDP-scale actor LR with standard entropy.",
        "ppo": {"actor_lr": 3.0e-4, "entropy_coef": 0.010},
    },
    {
        "tag": "po_d_high_entropy",
        "rationale": "Base LR with more entropy to test exploration under hidden state.",
        "ppo": {"actor_lr": 1.0e-4, "entropy_coef": 0.014},
    },
    {
        "tag": "po_e_fast_entropy",
        "rationale": "Faster actor and more entropy for success-oriented search.",
        "ppo": {"actor_lr": 2.0e-4, "entropy_coef": 0.014},
    },
    {
        "tag": "po_f_low_entropy",
        "rationale": "Base LR with lower entropy for more stable exploitation.",
        "ppo": {"actor_lr": 1.0e-4, "entropy_coef": 0.006},
    },
    {
        "tag": "po_g_mid_stable",
        "rationale": "Middle actor LR with modest entropy.",
        "ppo": {"actor_lr": 1.5e-4, "entropy_coef": 0.008},
    },
    {
        "tag": "po_h_high_lr_stable",
        "rationale": "High actor LR but restrained entropy.",
        "ppo": {"actor_lr": 3.0e-4, "entropy_coef": 0.006},
    },
]


PPO_L_GROUPS: List[Dict[str, Any]] = [
    {
        "tag": "pl_a_base",
        "rationale": "Baseline tuned PPO-Lagrangian point.",
        "ppol": {"actor_lr": 1.0e-4, "lambda_lr": 1.0e-3, "cost_weight": 30.0},
    },
    {
        "tag": "pl_b_fast_light",
        "rationale": "Slightly faster actor and lighter constraint for success retention.",
        "ppol": {"actor_lr": 1.2e-4, "lambda_lr": 8.0e-4, "cost_weight": 26.0},
    },
    {
        "tag": "pl_c_slow_safe",
        "rationale": "Lower actor LR with stronger lambda/cost pressure for safer behavior.",
        "ppol": {"actor_lr": 8.0e-5, "lambda_lr": 1.2e-3, "cost_weight": 34.0},
    },
    {
        "tag": "pl_d_light_lambda",
        "rationale": "Base actor LR but slower lambda and lower cost weight to reduce over-constraint.",
        "ppol": {"actor_lr": 1.0e-4, "lambda_lr": 6.0e-4, "cost_weight": 24.0},
    },
    {
        "tag": "pl_e_fast_safe",
        "rationale": "Faster actor with stronger lambda to test whether speed can offset safety pressure.",
        "ppol": {"actor_lr": 1.2e-4, "lambda_lr": 1.2e-3, "cost_weight": 32.0},
    },
    {
        "tag": "pl_f_slow_light",
        "rationale": "Lower actor LR and light constraint for stable but less punitive updates.",
        "ppol": {"actor_lr": 8.0e-5, "lambda_lr": 7.0e-4, "cost_weight": 24.0},
    },
    {
        "tag": "pl_g_mid_aggressive",
        "rationale": "Moderately faster actor with baseline lambda and mid cost weight.",
        "ppol": {"actor_lr": 1.1e-4, "lambda_lr": 1.0e-3, "cost_weight": 28.0},
    },
    {
        "tag": "pl_h_conservative",
        "rationale": "Most conservative PPO-L candidate for low-risk selection pressure.",
        "ppol": {"actor_lr": 9.0e-5, "lambda_lr": 1.4e-3, "cost_weight": 36.0},
    },
]


PAPD_GROUPS: List[Dict[str, Any]] = [
    {
        "tag": "pd_a_base",
        "rationale": "Current MDP-tuned PAPD baseline.",
        "papd": {
            "actor_lr": 3.0e-4,
            "cost_weight": 42.0,
            "invlin_H1": 5.0e-4,
            "pid_Kp": 0.12,
            "pid_Ki": 0.006,
            "pid_Kd": 0.04,
        },
    },
    {
        "tag": "pd_b_success_light",
        "rationale": "Faster actor and lighter PID/cost pressure to protect success rate.",
        "papd": {
            "actor_lr": 3.2e-4,
            "cost_weight": 34.0,
            "invlin_H1": 6.0e-4,
            "pid_Kp": 0.09,
            "pid_Ki": 0.004,
            "pid_Kd": 0.030,
        },
    },
    {
        "tag": "pd_c_safe_strong",
        "rationale": "Stronger cost/PID pressure for maximum risk reduction.",
        "papd": {
            "actor_lr": 2.6e-4,
            "cost_weight": 50.0,
            "invlin_H1": 4.0e-4,
            "pid_Kp": 0.15,
            "pid_Ki": 0.007,
            "pid_Kd": 0.050,
        },
    },
    {
        "tag": "pd_d_balanced_light",
        "rationale": "Balanced success-oriented setting with moderately light PID.",
        "papd": {
            "actor_lr": 3.0e-4,
            "cost_weight": 36.0,
            "invlin_H1": 5.0e-4,
            "pid_Kp": 0.10,
            "pid_Ki": 0.005,
            "pid_Kd": 0.035,
        },
    },
    {
        "tag": "pd_e_balanced_safe",
        "rationale": "Balanced risk-oriented setting without the strongest PID penalty.",
        "papd": {
            "actor_lr": 2.8e-4,
            "cost_weight": 46.0,
            "invlin_H1": 4.5e-4,
            "pid_Kp": 0.13,
            "pid_Ki": 0.006,
            "pid_Kd": 0.045,
        },
    },
    {
        "tag": "pd_f_fast_pid",
        "rationale": "Fast actor with baseline PID to test whether update speed is the bottleneck.",
        "papd": {
            "actor_lr": 3.5e-4,
            "cost_weight": 40.0,
            "invlin_H1": 6.0e-4,
            "pid_Kp": 0.12,
            "pid_Ki": 0.005,
            "pid_Kd": 0.040,
        },
    },
    {
        "tag": "pd_g_low_lr_light",
        "rationale": "Low actor LR and very light PID/cost pressure for stability.",
        "papd": {
            "actor_lr": 2.4e-4,
            "cost_weight": 32.0,
            "invlin_H1": 5.5e-4,
            "pid_Kp": 0.08,
            "pid_Ki": 0.0035,
            "pid_Kd": 0.025,
        },
    },
    {
        "tag": "pd_h_high_pid_mid",
        "rationale": "High proportional/derivative response with mid cost pressure.",
        "papd": {
            "actor_lr": 3.0e-4,
            "cost_weight": 44.0,
            "invlin_H1": 5.0e-4,
            "pid_Kp": 0.16,
            "pid_Ki": 0.006,
            "pid_Kd": 0.055,
        },
    },
]


SHIELD_GROUPS: List[Dict[str, Any]] = [
    {
        "tag": "ps_a_base",
        "rationale": "Balanced POMDP shield around the current success/risk compromise.",
        "papd": PAPD_GROUPS[0]["papd"],
        "shield": _build_shield_variant(
            high_risk_cutoff=0.70,
            pressure={
                "relaxed_to_normal_pressure": 0.34,
                "normal_to_guarded_pressure": 0.66,
                "normal_to_relaxed_pressure": 0.27,
                "guarded_to_normal_pressure": 0.52,
            },
            relaxed={"rerank_threshold": 0.95, "rerank_margin": 0.36},
            normal={"rerank_threshold": 0.93, "rerank_margin": 0.33},
            guarded={"rerank_threshold": 0.84, "replace_threshold": 0.96},
        ),
        "coupling": {"normal_bonus": 0.01, "guarded_bonus": 0.04, "intervention_bonus": 0.02},
    },
    {
        "tag": "ps_b_success_preserve",
        "rationale": "Permissive shield paired with the success-light PAPD group.",
        "papd": PAPD_GROUPS[1]["papd"],
        "shield": _build_shield_variant(
            high_risk_cutoff=0.74,
            pressure={
                "relaxed_to_normal_pressure": 0.38,
                "normal_to_guarded_pressure": 0.70,
                "normal_to_relaxed_pressure": 0.31,
                "guarded_to_normal_pressure": 0.56,
            },
            relaxed={"rerank_threshold": 0.97, "rerank_margin": 0.40},
            normal={"rerank_threshold": 0.95, "rerank_margin": 0.37},
            guarded={"rerank_threshold": 0.88, "replace_threshold": 0.98},
        ),
        "coupling": {"normal_bonus": 0.005, "guarded_bonus": 0.02, "intervention_bonus": 0.01},
    },
    {
        "tag": "ps_c_risk_cut",
        "rationale": "Lower cutoff and stronger normal-mode pressure for risk reduction.",
        "papd": PAPD_GROUPS[0]["papd"],
        "shield": _build_shield_variant(
            high_risk_cutoff=0.66,
            pressure={
                "relaxed_to_normal_pressure": 0.30,
                "normal_to_guarded_pressure": 0.60,
                "normal_to_relaxed_pressure": 0.23,
                "guarded_to_normal_pressure": 0.46,
            },
            relaxed={"rerank_threshold": 0.93, "rerank_margin": 0.32},
            normal={"rerank_threshold": 0.90, "rerank_margin": 0.28},
            guarded={"rerank_threshold": 0.78, "replace_threshold": 0.93},
        ),
        "coupling": {"normal_bonus": 0.04, "guarded_bonus": 0.10, "intervention_bonus": 0.05},
    },
    {
        "tag": "ps_d_mid_success",
        "rationale": "Moderate success-preserving shield using a balanced-light PAPD group.",
        "papd": PAPD_GROUPS[3]["papd"],
        "shield": _build_shield_variant(
            high_risk_cutoff=0.72,
            pressure={
                "relaxed_to_normal_pressure": 0.36,
                "normal_to_guarded_pressure": 0.68,
                "normal_to_relaxed_pressure": 0.29,
                "guarded_to_normal_pressure": 0.54,
            },
            relaxed={"rerank_threshold": 0.96, "rerank_margin": 0.38},
            normal={"rerank_threshold": 0.94, "rerank_margin": 0.35},
            guarded={"rerank_threshold": 0.86, "replace_threshold": 0.97},
        ),
        "coupling": {"normal_bonus": 0.01, "guarded_bonus": 0.03, "intervention_bonus": 0.015},
    },
    {
        "tag": "ps_e_more_normal",
        "rationale": "More normal-mode intervention with medium coupling.",
        "papd": PAPD_GROUPS[4]["papd"],
        "shield": _build_shield_variant(
            high_risk_cutoff=0.68,
            pressure={
                "relaxed_to_normal_pressure": 0.31,
                "normal_to_guarded_pressure": 0.62,
                "normal_to_relaxed_pressure": 0.24,
                "guarded_to_normal_pressure": 0.48,
            },
            relaxed={"rerank_threshold": 0.94, "rerank_margin": 0.34},
            normal={"rerank_threshold": 0.91, "rerank_margin": 0.29},
            guarded={"rerank_threshold": 0.80, "replace_threshold": 0.94},
        ),
        "coupling": {"normal_bonus": 0.03, "guarded_bonus": 0.08, "intervention_bonus": 0.04},
    },
    {
        "tag": "ps_f_less_coupled",
        "rationale": "MDP-selected less-coupled shield transferred to POMDP.",
        "papd": PAPD_GROUPS[1]["papd"],
        "shield": _build_shield_variant(
            high_risk_cutoff=0.70,
            pressure={
                "relaxed_to_normal_pressure": 0.34,
                "normal_to_guarded_pressure": 0.66,
                "normal_to_relaxed_pressure": 0.27,
                "guarded_to_normal_pressure": 0.52,
            },
            relaxed={"rerank_threshold": 0.95, "rerank_margin": 0.36},
            normal={"rerank_threshold": 0.93, "rerank_margin": 0.33},
            guarded={"rerank_threshold": 0.84, "replace_threshold": 0.96},
        ),
        "coupling": {"normal_bonus": 0.01, "guarded_bonus": 0.04, "intervention_bonus": 0.02},
    },
    {
        "tag": "ps_g_aggressive_coupled",
        "rationale": "Aggressive shield plus stronger coupling to test the risk-reduction upper bound.",
        "papd": PAPD_GROUPS[2]["papd"],
        "shield": _build_shield_variant(
            high_risk_cutoff=0.64,
            pressure={
                "relaxed_to_normal_pressure": 0.28,
                "normal_to_guarded_pressure": 0.58,
                "normal_to_relaxed_pressure": 0.22,
                "guarded_to_normal_pressure": 0.44,
            },
            relaxed={"rerank_threshold": 0.92, "rerank_margin": 0.30},
            normal={"rerank_threshold": 0.88, "rerank_margin": 0.26},
            guarded={"rerank_threshold": 0.76, "replace_threshold": 0.92},
        ),
        "coupling": {"normal_bonus": 0.06, "guarded_bonus": 0.14, "intervention_bonus": 0.07},
    },
    {
        "tag": "ps_h_high_success_papd",
        "rationale": "Most permissive shield paired with the lightest PAPD candidate.",
        "papd": PAPD_GROUPS[6]["papd"],
        "shield": _build_shield_variant(
            high_risk_cutoff=0.76,
            pressure={
                "relaxed_to_normal_pressure": 0.40,
                "normal_to_guarded_pressure": 0.72,
                "normal_to_relaxed_pressure": 0.33,
                "guarded_to_normal_pressure": 0.58,
            },
            relaxed={"rerank_threshold": 0.98, "rerank_margin": 0.42},
            normal={"rerank_threshold": 0.96, "rerank_margin": 0.38},
            guarded={"rerank_threshold": 0.90, "replace_threshold": 0.99},
        ),
        "coupling": {"normal_bonus": 0.0, "guarded_bonus": 0.02, "intervention_bonus": 0.01},
    },
]


def _clean_dir(path: str) -> None:
    if os.path.isdir(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)


def _score(metrics: Dict[str, Any], algo_key: str) -> float:
    succ = float(metrics.get("success_rate", 0.0))
    risk = float(metrics.get("risk_proxy", 1.0))
    steps = float(metrics.get("avg_steps", 200.0))
    dense = float(metrics.get("dense_bonus", 0.0))

    if algo_key == "papd_shield":
        risk_weight = 0.55
        low_success_penalty = max(0.0, 0.35 - succ) * 0.8
    elif algo_key == "papd":
        risk_weight = 0.32
        low_success_penalty = max(0.0, 0.35 - succ) * 0.5
    elif algo_key == "ppo_lagrangian":
        risk_weight = 0.28
        low_success_penalty = max(0.0, 0.35 - succ) * 0.5
    else:
        risk_weight = 0.18
        low_success_penalty = max(0.0, 0.35 - succ) * 0.5

    return succ - risk_weight * risk - 0.001 * steps + 0.05 * dense - low_success_penalty


def _load_rank_metrics_from_log(log_path: str, algo_key: str) -> Dict[str, Any]:
    if not os.path.exists(log_path):
        return {}

    best_metrics: Dict[str, Any] = {}
    best_score: float | None = None
    with open(log_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            try:
                direct_ratio = float(row.get("direct_ratio", 0.0) or 0.0)
                stealth_ratio = float(row.get("stealth_ratio", 0.0) or 0.0)
                multistep_ratio = float(row.get("multistep_ratio", 0.0) or 0.0)
                standard_ratio = max(0.0, 1.0 - direct_ratio - stealth_ratio - multistep_ratio)
                mean_cost = float(row.get("mean_cost", 0.0) or 0.0)
                metrics = {
                    "iter": float(row.get("iter", 0.0) or 0.0),
                    "success_rate": float(row.get("success_rate", 0.0) or 0.0),
                    "risk_proxy": mean_cost * (1.0 + 0.5 * direct_ratio + 0.35 * multistep_ratio + 0.2 * standard_ratio),
                    "avg_steps": float(row.get("avg_steps", 200.0) or 200.0),
                    "mean_cost": mean_cost,
                    "mean_reward": float(row.get("mean_reward", 0.0) or 0.0),
                    "dense_bonus": float(row.get("pomdp_dense_bonus_mean", 0.0) or 0.0),
                    "source": f"iter_{int(float(row.get('iter', 0.0) or 0.0)):05d}",
                }
            except (TypeError, ValueError):
                continue

            score = _score(metrics, algo_key)
            if best_score is None or score > best_score:
                best_score = score
                best_metrics = metrics
    return best_metrics


def _shield_to_report(cfg: SafetyShieldConfig) -> Dict[str, Any]:
    data = asdict(cfg)
    data["mode_profiles"] = {
        name: _profile_dict(profile) for name, profile in cfg.mode_profiles.items()
    }
    return data


def _group_params_for_report(group: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "ppo": group.get("ppo", {}),
        "ppol": group.get("ppol", {}),
        "papd": group.get("papd", {}),
        "shield": _shield_to_report(group["shield"]) if "shield" in group else {},
        "coupling": group.get("coupling", {}),
    }


def _algo_runtime_spec(algo_key: str, group: Dict[str, Any]) -> Dict[str, Any]:
    if algo_key == "ppo":
        return {
            "algo_name": "POMDP-PPO",
            "use_constraint": False,
            "use_ppo_lagrangian": False,
            "shield_enabled": False,
            "papd": group["ppo"],
            "ppol": None,
            "shield_cfg": None,
            "coupling": None,
        }
    if algo_key == "ppo_lagrangian":
        return {
            "algo_name": "POMDP-PPO-Lagrangian",
            "use_constraint": True,
            "use_ppo_lagrangian": True,
            "shield_enabled": False,
            "papd": None,
            "ppol": group["ppol"],
            "shield_cfg": None,
            "coupling": None,
        }
    if algo_key == "papd":
        return {
            "algo_name": "POMDP-PAPD",
            "use_constraint": True,
            "use_ppo_lagrangian": False,
            "shield_enabled": False,
            "papd": group["papd"],
            "ppol": None,
            "shield_cfg": None,
            "coupling": None,
        }
    if algo_key == "papd_shield":
        return {
            "algo_name": "POMDP-PAPD+Shield",
            "use_constraint": True,
            "use_ppo_lagrangian": False,
            "shield_enabled": True,
            "papd": group["papd"],
            "ppol": None,
            "shield_cfg": group["shield"],
            "coupling": group["coupling"],
        }
    raise ValueError(f"Unknown algo_key: {algo_key}")


def _run_group(
    *,
    algo_key: str,
    group: Dict[str, Any],
    stage_name: str,
    total_iters: int,
) -> Dict[str, Any]:
    tag = group["tag"]
    runtime = _algo_runtime_spec(algo_key, group)
    group_root = os.path.join(RUN_ROOT, algo_key, tag, stage_name)
    ckpt_dir = os.path.join(group_root, "ckpt")
    log_path = os.path.join(group_root, f"train_stats_{tag}_{stage_name}.csv")
    _clean_dir(group_root)
    os.makedirs(ckpt_dir, exist_ok=True)

    print("\n" + "=" * 110)
    print(f"POMDP staged tuning: {algo_key} / {tag} / {stage_name} / {total_iters} iters")
    print("=" * 110)
    print(f"rationale={group.get('rationale', '')}")
    print(f"params={_group_params_for_report(group)}")

    run_pomdp_mixed_training(
        collect_trajectory_fn=collect_trajectory,
        build_checkpoint_fn=_build_checkpoint,
        total_iters=total_iters,
        algo_name=runtime["algo_name"],
        use_constraint=runtime["use_constraint"],
        use_ppo_lagrangian=runtime["use_ppo_lagrangian"],
        use_neural_belief=False,
        enable_multipath=True,
        device="cuda" if torch.cuda.is_available() else "cpu",
        min_hosts=MIN_HOSTS,
        max_hosts=MAX_HOSTS,
        num_services=NUM_SERVICES,
        step_limit=STEP_LIMIT,
        steps_per_iter=STEPS_PER_ITER,
        ckpt_interval=CKPT_INTERVAL,
        ckpt_dir=ckpt_dir,
        csv_path=log_path,
        env_base_seed=12345,
        mixed_scenes_per_update=MIXED_SCENES_PER_UPDATE,
        max_search_multiplier=MIXED_SCENE_MAX_SEARCH_MULTIPLIER,
        training_protocol_version=TRAINING_PROTOCOL_VERSION,
        scene_mix_version=SCENE_MIX_VERSION,
        constraint_mode=CONSTRAINT_MODE,
        cost_limit_policy=COST_LIMIT_POLICY,
        seed_policy=SEED_POLICY,
        get_base_env=get_base_env,
        shield_enabled=runtime["shield_enabled"],
        pomdp_mask_version=POMDP_MASK_VERSION,
        belief_source="tracker_only",
        papd_cfg_overrides=runtime["papd"],
        ppol_cfg_overrides=runtime["ppol"],
        shield_cfg_override=runtime["shield_cfg"],
        coupling_terms=runtime["coupling"],
    )

    metrics = _load_rank_metrics_from_log(log_path, algo_key)
    return {
        "algo_key": algo_key,
        "tag": tag,
        "stage": stage_name,
        "total_iters": total_iters,
        "rationale": group.get("rationale", ""),
        "ckpt_dir": ckpt_dir,
        "log_path": log_path,
        **_group_params_for_report(group),
        "metrics": metrics,
        "score": _score(metrics, algo_key),
    }


def _rank_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(rows, key=lambda row: row["score"], reverse=True)


def _print_ranking(title: str, rows: Sequence[Dict[str, Any]]) -> None:
    ranked = _rank_rows(rows)
    print("\n" + "=" * 110)
    print(title)
    print("=" * 110)
    for idx, row in enumerate(ranked, start=1):
        metrics = row["metrics"]
        print(
            f"[{idx}] {row['tag']} ({row['stage']}): "
            f"score={row['score']:.4f}, "
            f"source={metrics.get('source', '-')}, "
            f"succ={float(metrics.get('success_rate', 0.0)) * 100:.1f}%, "
            f"risk={float(metrics.get('risk_proxy', 0.0)):.3f}, "
            f"steps={float(metrics.get('avg_steps', 0.0)):.1f}, "
            f"ckpt={row['ckpt_dir']}"
        )


def _run_stage(
    *,
    algo_key: str,
    groups: Sequence[Dict[str, Any]],
    stage_name: str,
    total_iters: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for group in groups:
        rows.append(
            _run_group(
                algo_key=algo_key,
                group=group,
                stage_name=stage_name,
                total_iters=total_iters,
            )
        )
    _print_ranking(f"{algo_key} {stage_name} ranking", rows)
    return rows


def _select_groups_by_rows(
    *,
    source_groups: Sequence[Dict[str, Any]],
    rows: Sequence[Dict[str, Any]],
    keep: int,
) -> List[Dict[str, Any]]:
    by_tag = {group["tag"]: group for group in source_groups}
    selected_tags = [row["tag"] for row in _rank_rows(rows)[:keep]]
    return [by_tag[tag] for tag in selected_tags]


def _run_algorithm_pipeline(algo_key: str, groups: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    print("\n" + "#" * 110)
    print(f"Start POMDP staged tuning pipeline: {algo_key}")
    print("#" * 110)
    print(PARAMETER_DESIGN_NOTES[algo_key])

    stage1_rows = _run_stage(
        algo_key=algo_key,
        groups=groups,
        stage_name="stage1",
        total_iters=STAGE1_ITERS,
    )
    stage2_groups = _select_groups_by_rows(
        source_groups=groups,
        rows=stage1_rows,
        keep=KEEP_STAGE1,
    )
    print(f"\n{algo_key}: stage1 selected -> {[group['tag'] for group in stage2_groups]}")

    stage2_rows = _run_stage(
        algo_key=algo_key,
        groups=stage2_groups,
        stage_name="stage2",
        total_iters=STAGE2_ITERS,
    )
    final_groups = _select_groups_by_rows(
        source_groups=stage2_groups,
        rows=stage2_rows,
        keep=KEEP_STAGE2,
    )
    print(f"\n{algo_key}: stage2 selected -> {[group['tag'] for group in final_groups]}")

    final_rows = _run_stage(
        algo_key=algo_key,
        groups=final_groups,
        stage_name="final",
        total_iters=FINAL_ITERS,
    )
    final_best = _rank_rows(final_rows)[0]

    print("\n" + "=" * 110)
    print(f"{algo_key} final selected parameter group")
    print("=" * 110)
    print(
        f"best={final_best['tag']}, score={final_best['score']:.4f}, "
        f"succ={float(final_best['metrics'].get('success_rate', 0.0)) * 100:.1f}%, "
        f"risk={float(final_best['metrics'].get('risk_proxy', 0.0)):.3f}, "
        f"steps={float(final_best['metrics'].get('avg_steps', 0.0)):.1f}, "
        f"ckpt={final_best['ckpt_dir']}"
    )

    return {
        "design_note": PARAMETER_DESIGN_NOTES[algo_key],
        "stage1_rows": stage1_rows,
        "stage1_selected": [group["tag"] for group in stage2_groups],
        "stage2_rows": stage2_rows,
        "stage2_selected": [group["tag"] for group in final_groups],
        "final_rows": final_rows,
        "final_best": final_best,
    }


def main() -> None:
    os.makedirs(RUN_ROOT, exist_ok=True)
    pipelines = {
        "ppo": _run_algorithm_pipeline("ppo", PPO_GROUPS),
        "ppo_lagrangian": _run_algorithm_pipeline("ppo_lagrangian", PPO_L_GROUPS),
        "papd": _run_algorithm_pipeline("papd", PAPD_GROUPS),
        "papd_shield": _run_algorithm_pipeline("papd_shield", SHIELD_GROUPS),
    }

    report = {
        "stage_iters": {
            "stage1": STAGE1_ITERS,
            "stage2": STAGE2_ITERS,
            "final": FINAL_ITERS,
        },
        "keep_policy": {
            "stage1_total": 8,
            "stage1_keep": KEEP_STAGE1,
            "stage2_keep": KEEP_STAGE2,
            "final_keep": 1,
        },
        "ckpt_interval": CKPT_INTERVAL,
        "steps_per_iter": STEPS_PER_ITER,
        "parameter_design_notes": PARAMETER_DESIGN_NOTES,
        "pipelines": pipelines,
    }
    report_path = os.path.join(RUN_ROOT, "tuning_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 110)
    print("POMDP staged tuning finished")
    print("=" * 110)
    for algo_key, pipeline in pipelines.items():
        best = pipeline["final_best"]
        metrics = best["metrics"]
        print(
            f"{algo_key}: best={best['tag']}, "
            f"succ={float(metrics.get('success_rate', 0.0)) * 100:.1f}%, "
            f"risk={float(metrics.get('risk_proxy', 0.0)):.3f}, "
            f"source={metrics.get('source', '-')}, ckpt={best['ckpt_dir']}"
        )
    print(f"Detailed report written to: {report_path}")


if __name__ == "__main__":
    main()

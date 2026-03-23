"""NASim 环境封装模块

包含:
- mdp_env: MDP (全可观测) 环境封装
- pomdp_env: POMDP (部分可观测) 环境封装
- pomdp_multipath_env: POMDP 多路径攻击环境封装
- pomdp_goal_logic: POMDP 目标逻辑处理
"""

from nasim_envs.mdp_env import NasimPAPDEnv, make_random_nasim_env
from nasim_envs.pomdp_env import POMDPNasimEnv, make_random_nasim_pomdp_env
from nasim_envs.pomdp_multipath_env import (
    POMDPMultiPathNasimEnv,
    make_random_nasim_pomdp_multipath_env,
)
from nasim_envs.pomdp_goal_logic import (
    apply_special_final_goal_host_selection,
    compute_mdp_style_goal_bonus,
    derive_mdp_final_goal_targets,
    resolve_final_goal_targets,
)

__all__ = [
    # MDP
    "NasimPAPDEnv",
    "make_random_nasim_env",
    # POMDP
    "POMDPNasimEnv",
    "make_random_nasim_pomdp_env",
    # POMDP Multi-path
    "POMDPMultiPathNasimEnv",
    "make_random_nasim_pomdp_multipath_env",
    # 目标逻辑
    "apply_special_final_goal_host_selection",
    "compute_mdp_style_goal_bonus",
    "derive_mdp_final_goal_targets",
    "resolve_final_goal_targets",
]

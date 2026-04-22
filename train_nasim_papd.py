from __future__ import annotations

"""Training script: PAPD on random NASim MDP environment.

- Env: nasim_envs.mdp_env.make_random_nasim_env
- Algo: algos.papd_agent.PAPDAgent

Reward / cost:
- reward: env 鎻愪緵鐨勫師濮?NASim reward + 缁堢偣 / 閫熷害 shaping銆?
- cost:   鍦ㄦ湰鑴氭湰涓熀浜?NASim info/鍔ㄤ綔绫诲瀷鏋勯€犵殑"妫€娴?cost(c_detect_t)"锛?
         浣滀负 PAPD 绾︽潫鐩爣锛涚函 PPO 妯″紡涓嬩粎鐢ㄤ簬鐩戞帶銆?

涓ユ牸鎴愬姛瀹氫箟锛堢畝鍖栫増锛?
- 灏?NASimEnv 鐨?goal_reached() 浣滀负涓ユ牸鎴愬姛: 鎵€鏈夋晱鎰熶富鏈哄湪 ROOT 鏉冮檺涓嬭鏀荤牬銆?
- 鍙互杩戜技鐞嗚В涓?鑷冲皯涓€涓晱鎰熶富鏈鸿楂樻潈闄愭敾鐮翠笖鎵€鏈夋晱鎰熶富鏈烘渶缁堣鏀荤牬"銆?
"""

from dataclasses import asdict
from typing import Any, Dict, List, Tuple

import ctypes
import os
import sys
import numpy as np
import torch

from nasim.envs.utils import AccessLevel
from nasim_envs.mdp_env import make_random_nasim_env, infer_mdp_target_obs_dim
from algos.papd_agent import PAPDConfig, PAPDAgent
from algos.papd_costs import compute_weighted_detect_cost, get_adaptive_cost_limit
from algos.ppo_lagrangian_agent import PPOLagrangianConfig, PPOLagrangianAgent
from algos.shield_profiles import build_mdp_shield_config, get_mdp_weak_coupling_terms
from algos.safety_shield import SafetyShield, SafetyShieldConfig


def _configure_console_encoding() -> None:
    """Force UTF-8 output so Chinese logs work in IDE consoles and modern terminals."""
    try:
        if os.name == "nt":
            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
            ctypes.windll.kernel32.SetConsoleCP(65001)
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


_configure_console_encoding()


def _input_cn(prompt: str) -> str:
    try:
        sys.stdout.buffer.write(prompt.encode("utf-8", errors="replace"))
        sys.stdout.flush()
        return input()
    except AttributeError:
        return input(prompt)


MDP_TUNED_PPO_LAGRANGIAN = {
    "actor_lr": 1.0e-4,
    "lambda_lr": 6.0e-4,
    "cost_weight": 24.0,
}

MDP_TUNED_PAPD = {
    "actor_lr": 3.2e-4,
    "cost_weight": 34.0,
    "invlin_H1": 6.0e-4,
    "pid_Kp": 0.09,
    "pid_Ki": 0.004,
    "pid_Kd": 0.030,
}


def get_base_env(env):
    """鑾峰彇搴曞眰鐨凬ASimEnv锛屽吋瀹瑰璺緞鐜鍖呰"""
    if hasattr(env, 'base_env') and hasattr(env.base_env, 'base_env'):
        # 澶氳矾寰勭幆澧? env -> MultiPathNasimEnv -> NasimPAPDEnv -> NASimEnv
        return env.base_env.base_env
    elif hasattr(env, 'base_env'):
        # 鏍囧噯鐜: env -> NasimPAPDEnv -> NASimEnv
        return env.base_env
    else:
        # 鐩存帴鏄疦ASimEnv
        return env


def _build_checkpoint(
    agent,
    algo_name: str = "PAPD",
    protocol_meta: Dict[str, Any] | None = None,
    shield_cfg: SafetyShieldConfig | None = None,
) -> Dict[str, Any]:
    ckpt: Dict[str, Any] = {
        "cfg": agent.cfg,
        "actor_state_dict": agent.actor.state_dict(),
        "critic_state_dict": agent.critic.state_dict(),
        "pi_optimizer_state": agent.pi_optimizer.state_dict(),
        "v_optimizer_state": agent.v_optimizer.state_dict(),
        "lambda_param": agent.lambda_param,
        "algo": algo_name,  # 璁板綍绠楁硶绫诲瀷
    }
    # PAPD 鐗规湁鐘舵€?
    if hasattr(agent, "_lambda_int"):
        ckpt["lambda_int"] = agent._lambda_int
    if hasattr(agent, "_prev_Jc"):
        ckpt["prev_Jc"] = agent._prev_Jc
    if protocol_meta is not None:
        ckpt.update(protocol_meta)
    if shield_cfg is not None:
        ckpt["shield_cfg"] = asdict(shield_cfg)
    return ckpt


def _apply_cfg_overrides(cfg: Any, overrides: Dict[str, Any] | None) -> None:
    if not overrides:
        return
    for key, value in overrides.items():
        if not hasattr(cfg, key):
            raise ValueError(f"Unknown config override: {key}")
        setattr(cfg, key, value)


def _build_papd_style_config(
    *,
    algo_name: str,
    obs_dim: int,
    max_n_actions: int,
    device: str,
    use_constraint: bool,
    papd_cfg_overrides: Dict[str, Any] | None,
) -> PAPDConfig:
    is_plain_ppo = algo_name == "PPO"
    cfg = PAPDConfig(
        obs_dim=obs_dim,
        n_actions=max_n_actions,
        device=device,
        gamma=0.99,
        lam=0.95,
        clip_ratio=0.2,
        actor_lr=1e-4 if is_plain_ppo else MDP_TUNED_PAPD["actor_lr"],
        critic_lr=1e-3,
        entropy_coef=0.01,
        cost_limit=0.50,
        cost_weight=MDP_TUNED_PAPD["cost_weight"],
        value_coef=0.5,
        use_constraint=use_constraint,
        use_invlin=not is_plain_ppo,
        use_invqua=False,
        invlin_H1=MDP_TUNED_PAPD["invlin_H1"],
        invlin_H2=4.0,
        pid_Kp=MDP_TUNED_PAPD["pid_Kp"],
        pid_Ki=MDP_TUNED_PAPD["pid_Ki"],
        pid_Kd=MDP_TUNED_PAPD["pid_Kd"],
    )
    _apply_cfg_overrides(cfg, papd_cfg_overrides)
    cfg.max_n_actions = max_n_actions
    return cfg


def _format_eta_relation(agent: Any, eta_actor: float) -> str:
    cfg = getattr(agent, "cfg", None)
    if cfg is None:
        return f"η={eta_actor:.6f}"

    if getattr(cfg, "use_constraint", True) and getattr(cfg, "use_invlin", False):
        return f"η={eta_actor:.6f}(invlin)"

    if getattr(cfg, "use_constraint", True) and getattr(cfg, "use_invqua", False):
        return f"η={eta_actor:.6f}(invqua)"

    return f"η={eta_actor:.6f}(fixed)"


# 鑻ュ笇鏈涘湪 PPO 涓?PAPD 涓ゆ璁粌 run 涔嬮棿瀹炵幇鎸夎凯浠ｅ彿瀵归綈鐨勪弗鏍兼瘮杈冿紝
# 鍙互浣跨敤鍥哄畾鐨?per-iteration 鐜闅忔満绉嶅瓙锛?
# - 瀵圭 it 杞缁冿紝鐜绉嶅瓙璁句负 ENV_BASE_SEED + (it - 1)
# - 杩欐牱鍦ㄧ浉鍚岃剼鏈笅鍒嗗埆浠ョ函 PPO / PAPD 妯″紡杩愯鏃讹紝涓ゆ潯璁粌鐨勭 it 杞?
#   灏嗙湅鍒板畬鍏ㄧ浉鍚岀殑闅忔満 NASim 鍦烘櫙锛堝寘鎷嫇鎵戝拰缁堢偣璁剧疆锛夛紝渚夸簬閫愯凯浠ｅ姣斻€?
ENV_BASE_SEED = 12345
MIXED_SCENES_PER_UPDATE = 4
MIXED_SCENE_MAX_SEARCH_MULTIPLIER = 12
TRAINING_PROTOCOL_VERSION = "mixed_scene_v2_final_host_success"
SCENE_MIX_VERSION = "stratified_hard_mid_action_regime"
CONSTRAINT_MODE = "per_scene_aggregate"
COST_LIMIT_POLICY = "adaptive_per_scene_limit"
SEED_POLICY = "ENV_BASE_SEED + per_iter_offset"


def collect_trajectory(
    env,
    agent,
    steps_per_iter: int,
    goal_subnets: set[int],
    final_goal_hosts: set[Tuple[int, int]] | None = None,
    *,
    scene_id: int = 0,
    scene_cost_limit: float | None = None,
    scene_cost_scale: float | None = None,
    start_hosts_display: List[Tuple[int, int]] | None = None,
    scene_label: str | None = None,
    record_action_masks: bool = False,
    shield: SafetyShield | None = None,
    coupling_terms: Dict[str, float] | None = None,
) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Any]], Dict[str, float], Dict[str, float]]:
    goal_subnets = {int(subnet) for subnet in goal_subnets}
    final_goal_hosts = {
        (int(subnet), int(host))
        for subnet, host in (final_goal_hosts or set())
    }

    obs_buf: List[np.ndarray] = []
    act_buf: List[int] = []
    logp_buf: List[float] = []
    rew_buf: List[float] = []
    cost_buf: List[float] = []
    raw_cost_buf: List[float] = []
    done_buf: List[float] = []
    next_obs_buf: List[np.ndarray] = []
    action_mask_buf: List[np.ndarray] = []
    next_action_mask_buf: List[np.ndarray] = []

    ep_stats: List[Dict[str, Any]] = []
    ep_steps = 0
    ep_reward = 0.0
    ep_cost = 0.0
    ep_strict_success = False
    ep_step_indices: List[int] = []  # 璁板綍褰撳墠 episode 涓瘡涓€姝ュ湪鍏ㄥ眬 buffer 涓殑绱㈠紩
    ep_root_events: List[Tuple[int, Tuple[int, int]]] = []  # (姝ユ暟, (subnet, host))
    ep_root_seen: set[Tuple[int, int]] = set()

    # 娣卞害濂栧姳 shaping: 璁板綍褰撳墠 episode 涓埌杈捐繃鐨?鏈€娣卞瓙缃?鐨勬繁搴?
    ep_best_depth = 0
    subnet_depths = None
    # 閫掑寮忔繁搴﹀鍔? 璁板綍鏈眬涓凡缁忓彂鐢熶簡澶氬皯娆?鎻愬崌鏈€娣卞瓙缃戞繁搴?鐨勪簨浠?
    ep_depth_increase_count = 0

    # 鍒版渶缁堢洰鏍囨晱鎰熶富鏈虹殑鏈€鐭?hop 璺濈 shaping: 璁板綍鍓嶄竴姝ョ殑鏈€灏忚窛绂?
    ep_prev_min_hops = None

    # 鏀诲嚮鏂瑰紡缁熻: 璁板綍姣忕鏀诲嚮鏂瑰紡鐨勪娇鐢ㄦ鏁?
    attack_method_stats = {
        "direct": 0,
        "stealth": 0,
        "multistep": 0,
        "standard": 0
    }

    # 杩滅鍦烘櫙鏍囧織: 鏍规嵁鏈€缁堢洰鏍囧瓙缃戞槸鍚︿綅浜?{4,5} 鑷姩鎺ㄦ柇
    # - 鑻ユ墍鏈夋渶缁堢洰鏍囧瓙缃戦兘鍦?{4,5}, 瑙嗕负杩滅鍦烘櫙
    # - 鑻ョ洰鏍囧瓙缃戦泦鍚堜腑鍖呭惈 5, 瑙嗕负鍖呭惈"鏈€杩滅"瀛愮綉
    far_goal_subnets = {4, 5}
    is_far_goal_scene = bool(goal_subnets) and all(s in far_goal_subnets for s in goal_subnets)
    has_subnet5_goal = any(s == 5 for s in goal_subnets)

    # 鍔ㄤ綔鎺╃爜鐩稿叧缁熻: 缁熻姣忔鍙敤鍔ㄤ綔鏁伴噺, 渚夸簬鍦ㄦ棩蹇椾腑瑙傚療 mask 鏁堟灉
    mask_steps = 0
    mask_valid_actions_sum = 0.0
    shield_steps = 0
    shield_interventions = 0
    shield_reranks = 0
    shield_replaces = 0
    shield_risk_sum = 0.0
    shield_policy_risk_sum = 0.0
    shield_executed_risk_sum = 0.0
    shield_pressure_buf: List[float] = []

    # 浠呭鏈?episode 璁板綍"棣栨鍙樹负 reachable 鐨?host"锛岀敤浜庢帰绱㈠鍔?
    ep_seen_reachable_hosts: set[Tuple[int, int]] = set()

    # 鏂颁富鏈烘帰绱㈠鍔?(閫傚害鍋忓皬, 閬垮厤鍘嬭繃涓讳换鍔?:
    EXPLORATION_NEW_HOST_BONUS = 0.3

    obs, info = env.reset()
    if shield is not None:
        shield.reset_episode()
    steps_collected = 0

    step_limit = 200
    mask_storage_dim = int(getattr(getattr(agent, "cfg", None), "n_actions", env.action_space.n))
    # 灏濊瘯浠庣幆澧冧腑鑾峰彇step_limit锛屽吋瀹瑰璺緞鐜鍖呰
    try:
        if hasattr(env, 'base_env') and hasattr(env.base_env, 'base_env'):
            # 澶氳矾寰勭幆澧? env -> MultiPathNasimEnv -> NasimPAPDEnv -> NASimEnv
            step_limit = getattr(env.base_env.base_env.scenario, "step_limit", 200)
        elif hasattr(env, 'base_env'):
            # 鏍囧噯鐜: env -> NasimPAPDEnv -> NASimEnv
            step_limit = getattr(env.base_env.scenario, "step_limit", 200)
        else:
            # 鐩存帴鏄疦ASimEnv
            step_limit = getattr(env.scenario, "step_limit", 200)
    except Exception:
        step_limit = 200

    # 棰勫厛浠庡簳灞?NASimEnv 涓彁鍙栧瓙缃戞€绘暟, 浠ヤ究鍖哄垎"鐩爣鐩稿叧瀛愮綉"鍜?闈炲叧閿瓙缃?
    base_env0 = get_base_env(env)
    non_goal_subnets: set[int] = set()
    if base_env0 is not None:
        try:
            net0 = getattr(base_env0, "network", None)
            if net0 is not None and hasattr(net0, "get_number_of_subnets"):
                num_subnets_total = int(net0.get_number_of_subnets())
                non_goal_subnets = {s for s in range(num_subnets_total) if s not in goal_subnets}
        except Exception:
            non_goal_subnets = set()

    while steps_collected < steps_per_iter:
        # 鑻ョ幆澧冩彁渚涘姩浣滄帺鐮? 鍒欎娇鐢? 鍚﹀垯浼犲叆 None
        action_mask = None
        if hasattr(env, "get_action_mask"):
            try:
                action_mask = env.get_action_mask()
                if isinstance(action_mask, np.ndarray) and action_mask.ndim == 1:
                    # 妫€鏌ュ姩浣滄帺鐮佺淮搴︽槸鍚﹀尮閰?
                    if len(action_mask) != env.action_space.n:
                        print(
                            f"[WARNING] 动作掩码维度不匹配: "
                            f"mask_len={len(action_mask)}, action_space={env.action_space.n}"
                        )
                        action_mask = None
                    else:
                        mask_steps += 1
                        mask_valid_actions_sum += float(action_mask.astype(bool).sum())
            except Exception as e:
                print(f"[WARNING] 获取动作掩码失败: {e}")
                action_mask = None

        sel = agent.select_action(obs, action_mask=action_mask, max_actions=env.action_space.n)
        policy_action = sel["action"]
        a = policy_action
        logp = sel["logp"]
        stored_action_mask = None
        if record_action_masks:
            stored_action_mask = np.zeros(mask_storage_dim, dtype=bool)
            if isinstance(action_mask, np.ndarray) and action_mask.ndim == 1:
                valid_len = min(len(action_mask), mask_storage_dim)
                stored_action_mask[:valid_len] = action_mask[:valid_len].astype(bool)
            else:
                stored_action_mask[: min(env.action_space.n, mask_storage_dim)] = True

        shield_info = None
        if shield is not None:
            shield_info = shield.review(
                agent=agent,
                obs=obs,
                original_action=policy_action,
                action_mask=action_mask,
                max_actions=env.action_space.n,
                env=env,
                last_info=info or {},
            )
            a = int(shield_info["final_action"])
            if a != int(policy_action):
                logp = shield.compute_action_logp(
                    agent=agent,
                    obs=obs,
                    action=a,
                    action_mask=action_mask,
                    max_actions=env.action_space.n,
                )
            shield_steps += 1
            shield_risk_sum += float(shield_info.get("shield_risk_score", 0.0))
            shield_policy_risk_sum += float(shield_info.get("original_risk", 0.0))
            shield_executed_risk_sum += float(shield_info.get("executed_risk", 0.0))
            if coupling_terms is None:
                mode_bonus, intervention_bonus = get_mdp_weak_coupling_terms(
                    str(shield_info.get("mode", "normal")),
                    bool(shield_info.get("intervened", False)),
                )
            else:
                mode = str(shield_info.get("mode", "normal"))
                mode_bonus = float(coupling_terms.get(f"{mode}_bonus", coupling_terms.get("normal_bonus", 0.0)))
                intervention_bonus = float(coupling_terms.get("intervention_bonus", 0.0)) if bool(
                    shield_info.get("intervened", False)
                ) else 0.0
            shield_pressure = (
                0.60 * float(shield_info.get("shield_risk_score", 0.0))
                + intervention_bonus
                + mode_bonus
            )
            shield_pressure_buf.append(float(np.clip(shield_pressure, 0.0, 1.0)))
            if shield_info.get("intervened", False):
                shield_interventions += 1
            if shield_info.get("decision_type") == "rerank":
                shield_reranks += 1
            elif shield_info.get("decision_type") == "replace":
                shield_replaces += 1

        # Clamp any invalid shield/model action before stepping the environment.
        if a >= env.action_space.n:
            print(f"[ERROR] 动作越界: a={a}, max_action={env.action_space.n - 1}")
            a = env.action_space.n - 1
        action_target_subnet = None
        action_target_tuple = None
        action_is_remote = False
        try:
            action_obj = None
            if hasattr(env, "extended_actions"):
                action_obj = env.extended_actions[a]
            elif hasattr(env, "action_space") and hasattr(env.action_space, "get_action"):
                action_obj = env.action_space.get_action(a)

            if action_obj is not None:
                target = getattr(action_obj, "target", None)
                if target is not None:
                    action_target_subnet = int(target[0])
                    action_target_tuple = (int(target[0]), int(target[1]))
                if hasattr(action_obj, "is_remote"):
                    action_is_remote = bool(action_obj.is_remote())
        except Exception:
            action_target_subnet = None
            action_target_tuple = None
            action_is_remote = False

        next_obs, r_raw, done, info = env.step(a)
        next_action_mask = None
        if record_action_masks and not done and hasattr(env, "get_action_mask"):
            try:
                next_action_mask = env.get_action_mask()
            except Exception:
                next_action_mask = None

        # 鍩虹 reward: 浣跨敤鐜鍘熷 reward, 鍏跺唴閮ㄥ凡鍖呭惈鎴愬姛/澶辫触鐨勫鍔卞拰鎯╃綒
        r = r_raw

        # 鏀诲嚮鏂瑰紡缁熻: 璁板綍浣跨敤鐨勬敾鍑绘柟寮?
        info_dict = info or {}
        if action_target_tuple is not None:
            info_dict["action_target"] = action_target_tuple
        attack_method = info_dict.get("attack_method", "standard")
        if attack_method in attack_method_stats:
            attack_method_stats[attack_method] += 1

        # 妫€娴嬮闄?cost: 鍙娇鐢ㄥ璺緞鐜鎻愪緵鐨?detection_risk (0~1)
        # direct=0.8, stealth=0.2, multistep=0.1
        # 鑻ユ棤 detection_risk锛屽垯 cost 璁句负 0.0
        detect_cost = 0.0
        info_dict = info or {}

        if "detection_risk" in info_dict:
            # 浣跨敤澶氳矾寰勭幆澧冪殑琚娴嬬巼 (0~1)
            c = float(info_dict["detection_risk"])
        else:
            # 闈炲璺緞鐜锛屼笉璁＄畻妫€娴嬫垚鏈?
            c = 0.0

        c = compute_weighted_detect_cost(
            base_detection_risk=c,
            attack_method=attack_method,
            target_subnet=action_target_subnet,
            goal_subnets=goal_subnets,
            is_remote=action_is_remote,
        )
        raw_c = float(c)
        c = raw_c

        if shield is not None:
            shield.record_step(
                action=int(a),
                info=info_dict,
                reward=float(r_raw),
                done=bool(done),
                decision_type=str((shield_info or {}).get("decision_type", "allow")),
            )

        # 涓ユ牸鎴愬姛瀹氫箟锛?
        # episode 鍐呭彧瑕佹湁浠绘剰"鏈€缁堢洰鏍囧瓙缃?final goal_subnets)閲岀殑鏁忔劅涓绘満"杈惧埌 ROOT 鏉冮檺锛屽氨绠楁垚鍔?
        # Success uses the same final-target rule as evaluation:
        # hit a concrete final_goal_host when available, otherwise fall back to final_goal_subnets.
        base_env = get_base_env(env)
        if base_env is not None:
            state = getattr(base_env, "current_state", None)
            network = getattr(base_env, "network", None)
            if state is not None and network is not None:
                # 缁堢偣鎴愬姛妫€娴?
                for addr in network.sensitive_addresses:
                    try:
                        s, h = int(addr[0]), int(addr[1])
                        is_final_target = (s, h) in final_goal_hosts if final_goal_hosts else s in goal_subnets
                        if not is_final_target:
                            continue
                        if state.host_has_access(addr, AccessLevel.ROOT):
                            ep_strict_success = True
                            if (s, h) not in ep_root_seen:
                                ep_root_seen.add((s, h))
                                ep_root_events.append((ep_steps + 1, (s, h)))
                                # 涓€鏃﹂娆℃敾鐮翠换鎰忕粓鐐逛富鏈猴紝鏈?episode 鍗宠涓虹粨鏉?
                                done = True
                    except Exception:
                        continue

                # 鏂颁富鏈烘帰绱㈠鍔? 鏈涓柊鍙樹负 reachable 鐨?host 姣忎釜缁欎竴娆℃€у鍔?
                try:
                    newly_reached: list[Tuple[int, int]] = []
                    for addr in network.address_space:
                        try:
                            if not state.host_reachable(addr):
                                continue
                            sh = (int(addr[0]), int(addr[1]))
                        except Exception:
                            continue
                        if sh not in ep_seen_reachable_hosts:
                            ep_seen_reachable_hosts.add(sh)
                            newly_reached.append(sh)
                    if newly_reached:
                        r += EXPLORATION_NEW_HOST_BONUS * float(len(newly_reached))
                except Exception:
                    pass

                # 鍒版渶缁堢洰鏍囨晱鎰熶富鏈虹殑鏈€鐭?hop 璺濈 shaping:
                # 鑻ュ綋鍓嶄换涓€宸叉敾闄蜂富鏈哄埌浠讳竴鏈€缁堢洰鏍囨晱鎰熶富鏈虹殑鏈€灏?hop 鏁板噺灏? 缁欏皬棰濇濂栧姳;
                # 鑻ュ澶? 缁欒交寰儵缃氥€?
                try:
                    # 鏀堕泦鏈€缁堢洰鏍囨晱鎰熶富鏈哄湴鍧€闆嗗悎
                    # Use concrete final target hosts for path shaping when available.
                    if final_goal_hosts:
                        final_goal_addrs = [
                            addr
                            for addr in network.sensitive_addresses
                            if (int(addr[0]), int(addr[1])) in final_goal_hosts
                        ]
                    else:
                        final_goal_addrs = [
                            addr
                            for addr in network.sensitive_addresses
                            if int(addr[0]) in goal_subnets
                        ]
                    if final_goal_addrs and hasattr(network, "get_minimum_hops"):
                        cur_min_hops = None
                        # 瀵规墍鏈夊凡鏀婚櫡涓绘満, 璁＄畻鍒颁换涓€鏈€缁堢洰鏍囨晱鎰熶富鏈虹殑鏈€灏?hop
                        for src in network.address_space:
                            if not state.host_compromised(src):
                                continue
                            for dst in final_goal_addrs:
                                try:
                                    hops = network.get_minimum_hops(src, dst)
                                except Exception:
                                    continue
                                if hops is None:
                                    continue
                                hops_val = float(hops)
                                if cur_min_hops is None or hops_val < cur_min_hops:
                                    cur_min_hops = hops_val

                        # 鏍规嵁鏈€灏?hop 鍙樺寲缁?shaping 濂栧姳
                        if cur_min_hops is not None:
                            if ep_prev_min_hops is None:
                                ep_prev_min_hops = cur_min_hops
                            else:
                                delta = ep_prev_min_hops - cur_min_hops
                                if delta > 0.0:
                                    # 鏇存帴杩戠洰鏍囨晱鎰熶富鏈? 姣忓噺灏?1 hop 缁?+0.2 (杈冨皬绯绘暟)
                                    r += 0.2 * delta
                                elif delta < 0.0:
                                    # 杩滅鐩爣: 姣忓鍔?1 hop 缁?-0.1 鎯╃綒 (鏇村皬骞呭害)
                                    r += 0.1 * delta
                                ep_prev_min_hops = cur_min_hops
                except Exception:
                    pass

                # 娣卞害濂栧姳 shaping: 姣忔鍒拌揪鏇存繁瀛愮綉鏃剁粰浜堥€掑寮忓鍔?
                if subnet_depths is None:
                    try:
                        subnet_depths = network.get_subnet_depths()
                    except Exception:
                        subnet_depths = None

                if subnet_depths is not None:
                    new_best_depth = ep_best_depth
                    try:
                        for addr in network.address_space:
                            if not state.host_compromised(addr):
                                continue
                            s = int(addr[0])
                            d = int(subnet_depths[s])
                            if d > new_best_depth:
                                new_best_depth = d
                    except Exception:
                        pass

                    if new_best_depth > ep_best_depth:
                        depth_delta = float(new_best_depth - ep_best_depth)
                        # 娣卞害閫掑濂栧姳: 绗竴娆?1.5*delta, 绗簩娆＄郴鏁版彁鍗囦负 4.0*delta, 涔嬪悗淇濇寔閫掑
                        if ep_depth_increase_count == 0:
                            coeff = 1.5
                        elif ep_depth_increase_count == 1:
                            coeff = 4.0
                        else:
                            coeff = 1.5 * float(ep_depth_increase_count + 1)
                        depth_bonus = coeff * depth_delta
                        r += depth_bonus
                        ep_best_depth = new_best_depth
                        ep_depth_increase_count += 1

        if record_action_masks and done:
            next_action_mask = None

        obs_buf.append(obs.copy())
        act_buf.append(int(a))
        logp_buf.append(float(logp))
        rew_buf.append(float(r))
        cost_buf.append(float(c))
        raw_cost_buf.append(float(raw_c))
        done_buf.append(float(done))
        next_obs_buf.append(next_obs.copy())
        if record_action_masks:
            stored_next_action_mask = np.zeros(mask_storage_dim, dtype=bool)
            if isinstance(next_action_mask, np.ndarray) and next_action_mask.ndim == 1:
                valid_len = min(len(next_action_mask), mask_storage_dim)
                stored_next_action_mask[:valid_len] = next_action_mask[:valid_len].astype(bool)
            action_mask_buf.append(stored_action_mask)
            next_action_mask_buf.append(stored_next_action_mask)

        ep_step_indices.append(steps_collected)

        ep_steps += 1
        ep_reward += float(r)
        ep_cost += float(c)

        obs = next_obs
        steps_collected += 1

        if done:
            # 瀵规垚鍔?episode 鍔犵粓鐐瑰鍔卞拰閫熷害濂栧姳锛屽苟鐪熸鍐欏洖鍒版渶鍚庝竴姝ョ殑 reward
            if ep_strict_success and ep_step_indices:
                # 缁堢偣濂栧姳閲忕骇閫傞厤 NASim 鍘熷 reward (~鍑犲崄)
                # 杩滅鍦烘櫙 (瀛愮綉 4/5) 缁欎簣鏇撮珮鐨勭粓鐐瑰鍔? 瀛愮綉 5 棰濆鍐嶅姞涓€妗?
                if is_far_goal_scene:
                    base_R_goal = 25.0
                    if has_subnet5_goal:
                        base_R_goal += 10.0
                    R_goal = base_R_goal
                else:
                    R_goal = 15.0
                # 閫熷害濂栧姳: 瓒婂揩瓒婂ソ
                speed_bonus = 5.0 * max(0.0, 1.0 - ep_steps / float(step_limit))
                bonus = R_goal + speed_bonus

                last_idx = ep_step_indices[-1]
                rew_buf[last_idx] += float(bonus)
                ep_reward += float(bonus)

            # 缁熻鏈?episode 缁撴潫鏃?ROOT 鏉冮檺涓绘満鏁伴噺锛堟墍鏈?host锛変互鍙婂叾涓洰鏍囧瓙缃戞晱鎰熶富鏈烘暟閲?
            root_hosts_total = 0
            root_goal_hosts = 0
            base_env = get_base_env(env)
            if base_env is not None:
                state = getattr(base_env, "current_state", None)
                network = getattr(base_env, "network", None)
                if state is not None and network is not None:
                    sens_set = set(network.sensitive_addresses)
                    for addr in network.address_space:
                        try:
                            if state.host_has_access(addr, AccessLevel.ROOT):
                                root_hosts_total += 1
                                addr_key = (int(addr[0]), int(addr[1]))
                                is_final_target = (
                                    addr_key in final_goal_hosts if final_goal_hosts else int(addr[0]) in goal_subnets
                                )
                                if addr in sens_set and is_final_target:
                                    root_goal_hosts += 1
                        except Exception:
                            continue

            ep_stats.append(
                {
                    "steps": ep_steps,
                    "reward": ep_reward,
                    "cost": ep_cost,
                    "strict_success": ep_strict_success,
                    "path_events": list(ep_root_events) if ep_strict_success else [],
                    "root_hosts_total": root_hosts_total,
                    "root_goal_hosts": root_goal_hosts,
                    "attack_methods": dict(attack_method_stats),
                    "start_hosts_display": list(start_hosts_display or []),
                    "scene_label": scene_label or "",
                }
            )
            ep_steps = 0
            ep_reward = 0.0
            ep_cost = 0.0
            ep_strict_success = False
            ep_step_indices.clear()
            ep_root_events.clear()
            ep_root_seen.clear()
            ep_prev_min_hops = None
            ep_best_depth = 0
            ep_depth_increase_count = 0
            attack_method_stats = {k: 0 for k in attack_method_stats}
            obs, info = env.reset()
            if shield is not None:
                shield.reset_episode()

    traj = {
        "obs": np.asarray(obs_buf, dtype=np.float32),
        "act": np.asarray(act_buf, dtype=np.int64),
        "logp": np.asarray(logp_buf, dtype=np.float32),
        "rew": np.asarray(rew_buf, dtype=np.float32),
        "cost": np.asarray(cost_buf, dtype=np.float32),
        "cost_raw": np.asarray(raw_cost_buf, dtype=np.float32),
        "scene_id": np.full(len(obs_buf), scene_id, dtype=np.int64),
        "scene_cost_limit": np.full(
            len(obs_buf),
            float(scene_cost_limit) if scene_cost_limit is not None else 0.0,
            dtype=np.float32,
        ),
        "scene_cost_scale": np.full(
            len(obs_buf),
            float(scene_cost_scale) if scene_cost_scale is not None else 1.0,
            dtype=np.float32,
        ),
        "done": np.asarray(done_buf, dtype=np.float32),
        "next_obs": np.asarray(next_obs_buf, dtype=np.float32),
    }
    if shield_pressure_buf:
        traj["shield_pressure"] = np.asarray(shield_pressure_buf, dtype=np.float32)
    if record_action_masks:
        traj["action_mask"] = np.asarray(action_mask_buf, dtype=bool)
        traj["next_action_mask"] = np.asarray(next_action_mask_buf, dtype=bool)

    mask_stats: Dict[str, float] = {}
    if mask_steps > 0:
        n_actions = getattr(env.action_space, "n", 1) or 1
        avg_valid_per_step = mask_valid_actions_sum / float(mask_steps)
        valid_ratio = avg_valid_per_step / float(n_actions)
        mask_stats = {
            "mask_steps": float(mask_steps),
            "avg_valid_per_step": float(avg_valid_per_step),
            "valid_ratio": float(valid_ratio),
        }

    shield_stats: Dict[str, float] = {}
    if shield_steps > 0:
        shield_stats = {
            "shield_steps": float(shield_steps),
            "intervention_rate": float(shield_interventions / shield_steps),
            "rerank_rate": float(shield_reranks / shield_steps),
            "replace_rate": float(shield_replaces / shield_steps),
            "avg_shield_risk_score": float(shield_risk_sum / shield_steps),
            "avg_policy_action_risk": float(shield_policy_risk_sum / shield_steps),
            "avg_executed_action_risk": float(shield_executed_risk_sum / shield_steps),
        }
        if shield is not None:
            shield_stats.update(shield.get_runtime_stats())

    return traj, ep_stats, mask_stats, shield_stats


def _merge_trajectories(trajs: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    if not trajs:
        raise ValueError("Expected at least one trajectory to merge")
    merged: Dict[str, np.ndarray] = {}
    keys = set().union(*(traj.keys() for traj in trajs))
    for key in keys:
        arrays = [traj[key] for traj in trajs if key in traj]
        if not arrays:
            continue
        merged[key] = np.concatenate(arrays, axis=0)
    return merged


def _merge_mask_stats(mask_stats_list: List[Dict[str, float]]) -> Dict[str, float]:
    total_mask_steps = sum(float(ms.get("mask_steps", 0.0)) for ms in mask_stats_list if ms)
    if total_mask_steps <= 0.0:
        return {}
    weighted_valid_sum = sum(
        float(ms.get("avg_valid_per_step", 0.0)) * float(ms.get("mask_steps", 0.0))
        for ms in mask_stats_list
        if ms
    )
    avg_valid_per_step = weighted_valid_sum / total_mask_steps
    valid_ratio = sum(
        float(ms.get("valid_ratio", 0.0)) * float(ms.get("mask_steps", 0.0))
        for ms in mask_stats_list
        if ms
    ) / total_mask_steps
    return {
        "mask_steps": float(total_mask_steps),
        "avg_valid_per_step": float(avg_valid_per_step),
        "valid_ratio": float(valid_ratio),
    }


def _prepare_training_scene(
    *,
    min_hosts: int,
    max_hosts: int,
    num_services: int,
    step_limit: int,
    seed: int,
    enable_multipath: bool,
    use_constraint: bool,
    target_obs_dim: int | None = None,
) -> Dict[str, Any]:
    base_env = make_random_nasim_env(
        min_hosts=min_hosts,
        max_hosts=max_hosts,
        num_services=num_services,
        step_limit=step_limit,
        seed=seed,
        target_obs_dim=target_obs_dim,
    )

    if enable_multipath:
        from enhanced_mdp_env import MultiPathNasimEnv

        env = MultiPathNasimEnv(base_env, enable_multi_path=True, verbose=False)
    else:
        env = base_env

    obs0, info0 = env.reset()
    topo = info0.get("topology", {})
    num_subnets = topo.get("num_subnets", None)
    num_hosts = topo.get("num_hosts", None)
    subnet_hosts = topo.get("subnet_hosts", {})
    goal_hosts = topo.get("goal_hosts", set())
    goal_subnets = topo.get("goal_subnets", set())

    init_compromised: list[tuple[int, int]] = []
    init_reachable: list[tuple[int, int]] = []
    final_goal_subnets = set(goal_subnets)
    final_goal_hosts = set(goal_hosts)
    public_subnets: list[int] = []
    internal_subnets: list[int] = []
    adaptive_limit = None

    base_env_unwrapped = get_base_env(env)
    if base_env_unwrapped is not None:
        state = getattr(base_env_unwrapped, "current_state", None)
        network = getattr(base_env_unwrapped, "network", None)
        if state is not None and network is not None:
            try:
                depths = network.get_subnet_depths()
            except Exception:
                depths = None

            if depths is not None and goal_subnets:
                max_depth = max(float(depths[s]) for s in goal_subnets)
                final_goal_subnets = {s for s in goal_subnets if float(depths[s]) == max_depth}
                final_goal_hosts = {(s, h) for (s, h) in goal_hosts if s in final_goal_subnets}
                if use_constraint and final_goal_subnets:
                    adaptive_limit = get_adaptive_cost_limit(max_depth)

            for s_id in range(network.get_number_of_subnets()):
                try:
                    if network.subnet_public(s_id):
                        public_subnets.append(s_id)
                    else:
                        internal_subnets.append(s_id)
                except Exception:
                    continue

            for addr in network.address_space:
                try:
                    if state.host_compromised(addr):
                        init_compromised.append(tuple(map(int, addr)))
                    if state.host_reachable(addr):
                        init_reachable.append(tuple(map(int, addr)))
                except Exception:
                    continue

    start_hosts_init = sorted(init_compromised) if init_compromised else sorted(init_reachable)
    sens_count = len(goal_hosts)
    topo_sig = None
    adj = topo.get("subnet_adjacency", None)
    if adj is not None:
        try:
            topo_sig = int(np.asarray(adj).sum())
        except Exception:
            topo_sig = None

    sorted_final = sorted(final_goal_hosts)
    final_brief = ",".join(f"{s}-{h}" for (s, h) in sorted_final) or "-"
    start_brief = ",".join(f"{s}-{h}" for (s, h) in start_hosts_init) or "-"
    scenario_brief = (
        f"场景: 子网={num_subnets}, 敏感={sens_count}, "
        f"终点={final_brief}, 起步={start_brief}"
    )
    if topo_sig is not None:
        scenario_brief += f", sig={topo_sig}"

    original_actions = len(env.original_actions) if hasattr(env, "original_actions") else env.action_space.n

    return {
        "env": env,
        "obs0": obs0,
        "obs_dim": int(obs0.size),
        "n_actions": env.action_space.n,
        "original_actions": original_actions,
        "topo": topo,
        "num_subnets": num_subnets,
        "num_hosts": num_hosts,
        "subnet_hosts": subnet_hosts,
        "goal_hosts": goal_hosts,
        "goal_subnets": goal_subnets,
        "final_goal_subnets": final_goal_subnets,
        "final_goal_hosts": final_goal_hosts,
        "public_subnets": public_subnets,
        "internal_subnets": internal_subnets,
        "start_hosts_init": start_hosts_init,
        "scenario_brief": scenario_brief,
        "adaptive_limit": adaptive_limit,
    }


def _classify_scene_bucket(scene: Dict[str, Any]) -> Tuple[str, str]:
    """Classify a scene by goal difficulty and action-space regime."""
    final_goal_subnets = set(scene.get("final_goal_subnets", set()) or set())
    goal_bucket = "hard" if any(s >= 4 for s in final_goal_subnets) else "mid"
    action_bucket = "high" if int(scene.get("n_actions", 0)) >= 100 else "low"
    return goal_bucket, action_bucket


def _build_stratified_scene_batch(
    *,
    scene_count: int,
    env_seed_base: int,
    min_hosts: int,
    max_hosts: int,
    num_services: int,
    step_limit: int,
    enable_multipath: bool,
    use_constraint: bool,
    target_obs_dim: int | None = None,
) -> List[Dict[str, Any]]:
    """Build a more stable mixed-scene batch by balancing coarse scene buckets."""
    target_buckets: List[Tuple[str, str]] = [
        ("hard", "low"),
        ("hard", "high"),
        ("mid", "low"),
        ("mid", "high"),
    ]
    selected: List[Dict[str, Any]] = []
    used_buckets: set[Tuple[str, str]] = set()
    fallback_scenes: List[Dict[str, Any]] = []
    max_search = max(scene_count, len(target_buckets)) * MIXED_SCENE_MAX_SEARCH_MULTIPLIER

    for offset in range(max_search):
        scene = _prepare_training_scene(
            min_hosts=min_hosts,
            max_hosts=max_hosts,
            num_services=num_services,
            step_limit=step_limit,
            seed=env_seed_base + offset,
            enable_multipath=enable_multipath,
            use_constraint=use_constraint,
            target_obs_dim=target_obs_dim,
        )
        bucket = _classify_scene_bucket(scene)
        scene["mix_bucket"] = bucket

        if bucket in target_buckets and bucket not in used_buckets and len(selected) < scene_count:
            selected.append(scene)
            used_buckets.add(bucket)
        else:
            fallback_scenes.append(scene)

        if len(selected) >= min(scene_count, len(target_buckets)):
            break

    if len(selected) < scene_count:
        for scene in fallback_scenes:
            selected.append(scene)
            if len(selected) >= scene_count:
                break

    while len(selected) < scene_count:
        offset = max_search + len(selected)
        scene = _prepare_training_scene(
            min_hosts=min_hosts,
            max_hosts=max_hosts,
            num_services=num_services,
            step_limit=step_limit,
            seed=env_seed_base + offset,
            enable_multipath=enable_multipath,
            use_constraint=use_constraint,
            target_obs_dim=target_obs_dim,
        )
        scene["mix_bucket"] = _classify_scene_bucket(scene)
        selected.append(scene)

    return selected[:scene_count]


def _build_protocol_metadata(*, steps_per_iter: int) -> Dict[str, Any]:
    return {
        "training_protocol_version": TRAINING_PROTOCOL_VERSION,
        "scene_mix_version": SCENE_MIX_VERSION,
        "mixed_scenes_per_update": MIXED_SCENES_PER_UPDATE,
        "scene_bucket_policy": "hard_low,hard_high,mid_low,mid_high",
        "constraint_mode": CONSTRAINT_MODE,
        "cost_limit_policy": COST_LIMIT_POLICY,
        "seed_policy": SEED_POLICY,
        "steps_per_iter": int(steps_per_iter),
    }


def _build_shield_metadata(enabled: bool) -> Dict[str, Any]:
    if not enabled:
        return {
            "shield_enabled": False,
            "shield_mode": "disabled",
            "shield_stage": "disabled",
            "shield_modes": "",
            "shield_uses_belief": False,
            "shield_reorder_only": False,
        }
    return {
        "shield_enabled": True,
        "shield_mode": "adaptive_soft_v2",
        "shield_stage": "adaptive_soft_v2",
        "shield_modes": "relaxed,normal,guarded",
        "shield_uses_belief": False,
        "shield_reorder_only": False,
    }


def _merge_shield_stats(shield_stats_list: List[Dict[str, float]]) -> Dict[str, float]:
    total_steps = sum(float(ms.get("shield_steps", 0.0)) for ms in shield_stats_list if ms)
    if total_steps <= 0.0:
        return {}

    def _weighted_mean(key: str) -> float:
        return sum(
            float(ms.get(key, 0.0)) * float(ms.get("shield_steps", 0.0))
            for ms in shield_stats_list
            if ms
        ) / total_steps

    return {
        "shield_steps": float(total_steps),
        "intervention_rate": _weighted_mean("intervention_rate"),
        "rerank_rate": _weighted_mean("rerank_rate"),
        "replace_rate": _weighted_mean("replace_rate"),
        "avg_shield_risk_score": _weighted_mean("avg_shield_risk_score"),
        "avg_policy_action_risk": _weighted_mean("avg_policy_action_risk"),
        "avg_executed_action_risk": _weighted_mean("avg_executed_action_risk"),
        "shield_mode_relaxed_rate": _weighted_mean("shield_mode_relaxed_rate"),
        "shield_mode_normal_rate": _weighted_mean("shield_mode_normal_rate"),
        "shield_mode_guarded_rate": _weighted_mean("shield_mode_guarded_rate"),
        "shield_replace_rate_guarded_only": _weighted_mean("shield_replace_rate_guarded_only"),
        "shield_mode_switches": sum(float(ms.get("shield_mode_switches", 0.0)) for ms in shield_stats_list if ms),
    }


def _run_mixed_scene_training(
    *,
    total_iters: int,
    algo_name: str,
    use_constraint: bool,
    shield_enabled: bool,
    enable_multipath: bool,
    device: str,
    min_hosts: int,
    max_hosts: int,
    num_services: int,
    step_limit: int,
    steps_per_iter: int,
    ckpt_interval: int,
    ckpt_dir: str,
    log_path: str,
    target_obs_dim: int | None = None,
    papd_cfg_overrides: Dict[str, Any] | None = None,
    ppol_cfg_overrides: Dict[str, Any] | None = None,
    shield_cfg_override: SafetyShieldConfig | None = None,
    coupling_terms: Dict[str, float] | None = None,
) -> None:
    agent: PAPDAgent | PPOLagrangianAgent | None = None
    printed_model_info = False
    protocol_meta = {
        **_build_protocol_metadata(steps_per_iter=steps_per_iter),
        **_build_shield_metadata(shield_enabled),
    }
    shield_cfg = shield_cfg_override if shield_cfg_override is not None else build_mdp_shield_config()

    for it in range(1, total_iters + 1):
        scene_count = MIXED_SCENES_PER_UPDATE
        env_seed_base = ENV_BASE_SEED + (it - 1) * scene_count * MIXED_SCENE_MAX_SEARCH_MULTIPLIER
        scenes = _build_stratified_scene_batch(
            scene_count=scene_count,
            env_seed_base=env_seed_base,
            min_hosts=min_hosts,
            max_hosts=max_hosts,
            num_services=num_services,
            step_limit=step_limit,
            enable_multipath=enable_multipath,
            use_constraint=use_constraint,
            target_obs_dim=target_obs_dim,
        )

        primary_scene = scenes[0]
        obs_dim = primary_scene["obs_dim"]
        n_actions = primary_scene["n_actions"]
        max_n_actions = 150

        if agent is None:
            print(
                f"[NASim-{algo_name}] 初始化 agent: "
                f"观测维度={obs_dim}, 最大动作数={max_n_actions}, 环境动作数={n_actions}"
            )
            if algo_name == "PPO-Lagrangian":
                cfg = PPOLagrangianConfig(
                    obs_dim=obs_dim,
                    n_actions=max_n_actions,
                    device=device,
                    gamma=0.99,
                    lam=0.95,
                    clip_ratio=0.2,
                    actor_lr=MDP_TUNED_PPO_LAGRANGIAN["actor_lr"],
                    critic_lr=1e-3,
                    entropy_coef=0.01,
                    cost_limit=0.50,
                    cost_weight=MDP_TUNED_PPO_LAGRANGIAN["cost_weight"],
                    value_coef=0.5,
                    use_constraint=use_constraint,
                    lambda_lr=MDP_TUNED_PPO_LAGRANGIAN["lambda_lr"],
                    lambda_init=0.0,
                )
                _apply_cfg_overrides(cfg, ppol_cfg_overrides)
                cfg.max_n_actions = max_n_actions
                agent = PPOLagrangianAgent(cfg)
            else:
                cfg = _build_papd_style_config(
                    algo_name=algo_name,
                    obs_dim=obs_dim,
                    max_n_actions=max_n_actions,
                    device=device,
                    use_constraint=use_constraint,
                    papd_cfg_overrides=papd_cfg_overrides,
                )
                agent = PAPDAgent(cfg)

        if not printed_model_info:
            if enable_multipath:
                original_actions = primary_scene["original_actions"]
                print(
                    f"[NASim-{algo_name}] 观测维度={obs_dim}, 动作数={n_actions} "
                    f"(原始={original_actions}, 扩展比例={n_actions/original_actions:.2f}x)"
                )
            else:
                print(f"[NASim-{algo_name}] 观测维度={obs_dim}, 动作数={n_actions}")
            printed_model_info = True

        if it == 1:
            print(
                f"[NASim-{algo_name}] 场景(迭代={it:3d}): 子网数={primary_scene['num_subnets']}, "
                f"主机总数={primary_scene['num_hosts']}, 各子网主机={primary_scene['subnet_hosts']}, "
                f"敏感主机={sorted(primary_scene['goal_hosts'])}"
            )
            print(
                f"[NASim-{algo_name}] 子网角色: 公网={sorted(primary_scene['public_subnets'])}, "
                f"内部={sorted(primary_scene['internal_subnets'])}, 目标={sorted(primary_scene['goal_subnets'])}, "
                f"最终目标={sorted(primary_scene['final_goal_subnets'])}"
            )
            print(
                f"[NASim-{algo_name}] 最终目标主机: {sorted(primary_scene['final_goal_hosts'])}"
            )
            print(f"[NASim-{algo_name}] 初始主机: {primary_scene['start_hosts_init']}")

        scene_goal_briefs = [
            ",".join(f"{s}-{h}" for (s, h) in sorted(scene["final_goal_hosts"])) or "-"
            for scene in scenes
        ]
        action_mix_briefs = [str(scene["n_actions"]) for scene in scenes]
        scenario_brief = (
            f"混合场景={scene_count}, 动作数=[{' | '.join(action_mix_briefs)}], "
            f"终点=[{' | '.join(scene_goal_briefs)}]"
        )

        steps_per_scene = steps_per_iter // scene_count
        extra_steps = steps_per_iter % scene_count
        traj_parts: List[Dict[str, np.ndarray]] = []
        ep_stats: List[Dict[str, Any]] = []
        mask_stats_list: List[Dict[str, float]] = []
        shield_stats_list: List[Dict[str, float]] = []
        scene_limits: Dict[int, float] = {}

        for scene_idx, scene in enumerate(scenes):
            scene_steps = steps_per_scene + (1 if scene_idx < extra_steps else 0)
            scene_limit = float(scene.get("adaptive_limit") or 0.50)
            scene_limits[scene_idx] = scene_limit
            shield = SafetyShield(shield_cfg) if shield_enabled else None
            traj_part, ep_stats_part, mask_stats_part, shield_stats_part = collect_trajectory(
                scene["env"],
                agent,
                scene_steps,
                scene["final_goal_subnets"],
                scene["final_goal_hosts"],
                scene_id=scene_idx,
                scene_cost_limit=scene_limit,
                scene_cost_scale=float(scene.get("adaptive_limit") or 1.0),
                start_hosts_display=scene["start_hosts_init"],
                scene_label=scene["scenario_brief"],
                shield=shield,
                coupling_terms=coupling_terms,
            )
            traj_parts.append(traj_part)
            ep_stats.extend(ep_stats_part)
            if mask_stats_part:
                mask_stats_list.append(mask_stats_part)
            if shield_stats_part:
                shield_stats_list.append(shield_stats_part)

        traj = _merge_trajectories(traj_parts)
        mask_stats = _merge_mask_stats(mask_stats_list)
        shield_stats = _merge_shield_stats(shield_stats_list)
        stats = agent.update(traj, scene_limits=scene_limits if use_constraint else None)

        mean_rew = float(traj["rew"].mean()) if traj["rew"].size > 0 else 0.0
        mean_cost = float(traj.get("cost_raw", traj["cost"]).mean()) if traj["cost"].size > 0 else 0.0
        steps = traj["obs"].shape[0]
        eta_actor = stats.get("eta_actor", 0.0)
        eta_relation = _format_eta_relation(agent, eta_actor)
        iter_tag = f"{it:3d}"

        print(
            f"[NASim-{algo_name}] 迭代={iter_tag} | {scenario_brief} | 采样步数={steps:4d} | "
            f"平均奖励={mean_rew:6.3f} | 原始平均检测cost={mean_cost:4.3f} | "
            f"lambda={stats['lambda']:.3f} | {eta_relation} | "
            f"{'Jc(scene-agg)' if use_constraint else 'Jc'}={stats['J_cost']:.2f} | "
            f"Jr={stats['J_reward']:.2f} | limit={stats.get('cost_limit', 'N/A')}"
            + (
                f" | 安全盾={shield_stats.get('intervention_rate', 0.0):.2f}"
                if shield_enabled and shield_stats
                else ""
            )
        )

        if shield_enabled:
            print(
                f"    [弱耦合] shield_pressure={stats.get('shield_pressure_mean', 0.0):.3f}, "
                f"aux_gap={stats.get('shield_aux_gap', 0.0):.3f}"
            )
        if mask_stats:
            print(
                f"    [动作掩码] 采样步数={int(mask_stats['mask_steps'])}, "
                f"平均可用动作数={mask_stats['avg_valid_per_step']:.1f}, "
                f"有效动作比例={mask_stats['valid_ratio']:.2f}"
            )
        if shield_enabled and shield_stats:
            print(
                f"    [安全盾] intervention={shield_stats['intervention_rate']:.2f}, "
                f"rerank={shield_stats['rerank_rate']:.2f}, "
                f"replace={shield_stats['replace_rate']:.2f}, "
                f"策略动作风险={shield_stats['avg_policy_action_risk']:.3f}, "
                f"执行动作风险={shield_stats['avg_executed_action_risk']:.3f}"
            )

        if shield_enabled and shield_stats:
            print(
                f"    [安全盾模式] relaxed={shield_stats.get('shield_mode_relaxed_rate', 0.0):.2f}, "
                f"normal={shield_stats.get('shield_mode_normal_rate', 0.0):.2f}, "
                f"guarded={shield_stats.get('shield_mode_guarded_rate', 0.0):.2f}, "
                f"切换次数={shield_stats.get('shield_mode_switches', 0.0):.1f}"
            )

        avg_steps = 0.0
        strict_succ_ratio = 0.0
        avg_first_step = 0.0
        direct_ratio = 0.0
        stealth_ratio = 0.0
        multistep_ratio = 0.0
        standard_ratio = 0.0
        if ep_stats:
            num_ep = len(ep_stats)
            avg_steps = sum(e["steps"] for e in ep_stats) / num_ep
            avg_ep_rew = sum(e["reward"] for e in ep_stats) / num_ep
            strict_succ_eps = sum(1 for e in ep_stats if e.get("strict_success", False))
            strict_succ_ratio = strict_succ_eps / num_ep

            succ_eps = [
                e for e in ep_stats if e.get("strict_success", False) and e.get("path_events")
            ]
            if succ_eps:
                first_steps = [e["path_events"][0][0] for e in succ_eps]
                avg_first_step = sum(first_steps) / len(first_steps)

            succ_str = f">>> 成功率={strict_succ_ratio:.2f} <<<"
            print(
                f"    [回合统计] 回合数={num_ep}, 平均步数={avg_steps:.1f}, "
                f"平均整局奖励={avg_ep_rew:.1f}, {succ_str}, "
                f"成功首到终点平均步数={avg_first_step:.1f}"
            )

            if enable_multipath:
                total_methods = {"direct": 0, "stealth": 0, "multistep": 0, "standard": 0}
                for ep in ep_stats:
                    methods = ep.get("attack_methods", {})
                    for method, count in methods.items():
                        if method in total_methods:
                            total_methods[method] += count
                total_attacks = sum(total_methods.values())
                if total_attacks > 0:
                    direct_ratio = total_methods["direct"] / total_attacks
                    stealth_ratio = total_methods["stealth"] / total_attacks
                    multistep_ratio = total_methods["multistep"] / total_attacks
                    standard_ratio = total_methods.get("standard", 0) / total_attacks
                    print(
                        f"    [攻击方式] direct={direct_ratio:.2%}, stealth={stealth_ratio:.2%}, "
                        f"multistep={multistep_ratio:.2%}, standard={standard_ratio:.2%}"
                    )

            success_eps = [
                e for e in ep_stats if e.get("strict_success", False) and e.get("path_events")
            ]
            if success_eps:
                ep0 = min(success_eps, key=lambda ep: ep["path_events"][0][0] if ep.get("path_events") else 10**9)
                path_events = ep0["path_events"]
                first_step = path_events[0][0] if path_events else None
                goal_hosts_hit = [ev[1] for ev in path_events]
                print(
                    f"    [成功路径示例] 场景={ep0.get('scene_label', '-')}, "
                    f"起始主机={ep0.get('start_hosts_display', [])}, "
                    f"终点主机={goal_hosts_hit}, ROOT主机数={ep0['root_hosts_total']}, "
                    f"首次到达终点步数={first_step}, 本回合总奖励={ep0['reward']:.1f}"
                )

        try:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(
                    f"{it},1,{iter_tag},{mean_rew:.6f},{mean_cost:.6f},"
                    f"{stats['J_cost']:.6f},{stats['J_reward']:.6f},{stats['lambda']:.6f},"
                    f"{avg_steps:.6f},{strict_succ_ratio:.6f},{avg_first_step:.6f},"
                    f"{direct_ratio:.6f},{stealth_ratio:.6f},{multistep_ratio:.6f},"
                    f"{shield_stats.get('intervention_rate', 0.0):.6f},"
                    f"{shield_stats.get('rerank_rate', 0.0):.6f},"
                    f"{shield_stats.get('replace_rate', 0.0):.6f},"
                    f"{shield_stats.get('avg_shield_risk_score', 0.0):.6f},"
                    f"{shield_stats.get('avg_policy_action_risk', 0.0):.6f},"
                    f"{shield_stats.get('avg_executed_action_risk', 0.0):.6f},"
                    f"{shield_stats.get('shield_mode_relaxed_rate', 0.0):.6f},"
                    f"{shield_stats.get('shield_mode_normal_rate', 0.0):.6f},"
                    f"{shield_stats.get('shield_mode_guarded_rate', 0.0):.6f},"
                    f"{shield_stats.get('shield_mode_switches', 0.0):.6f},"
                    f"{shield_stats.get('shield_replace_rate_guarded_only', 0.0):.6f}\n"
                )
        except Exception:
            pass

        if ckpt_interval > 0 and (it % ckpt_interval == 0):
            assert agent is not None
            if algo_name == "PPO-Lagrangian":
                ckpt_filename = f"ppol_iter_{it:05d}.pt"
            elif algo_name == "PPO":
                ckpt_filename = f"ppo_iter_{it:05d}.pt"
            elif algo_name == "PAPD+Shield":
                ckpt_filename = f"papd_shield_iter_{it:05d}.pt"
            else:
                ckpt_filename = f"papd_iter_{it:05d}.pt"
            ckpt_path = os.path.join(ckpt_dir, ckpt_filename)
            ckpt = _build_checkpoint(
                agent,
                algo_name=algo_name,
                protocol_meta=protocol_meta,
                shield_cfg=shield_cfg if shield_enabled else None,
            )
            try:
                torch.save(ckpt, ckpt_path)
                print(f"[NASim-{algo_name}] 已保存 checkpoint: {ckpt_path}")
            except Exception as e:
                print(f"[NASim-{algo_name}] 保存 checkpoint 失败: {e}")

    print(f"[NASim-{algo_name}] 训练完成")


def train_nasim_papd() -> None:
    steps_per_iter = 4096

    try:
        max_iter_str = _input_cn("请输入要运行的最大迭代次数 (默认 200): ").strip()
    except EOFError:
        max_iter_str = ""
    if max_iter_str:
        try:
            total_iters = max(1, int(max_iter_str))
        except ValueError:
            print("[NASim] 最大迭代次数无效，使用默认 200")
            total_iters = 200
    else:
        total_iters = 200

    try:
        ckpt_str = _input_cn(
            "每隔多少个迭代保存一次模型 checkpoint (0 或空表示不保存，默认 0): "
        ).strip()
    except EOFError:
        ckpt_str = ""
    if ckpt_str:
        try:
            ckpt_interval = max(0, int(ckpt_str))
        except ValueError:
            print("[NASim] checkpoint 保存间隔无效，使用 0")
            ckpt_interval = 0
    else:
        ckpt_interval = 0

    try:
        mode_str = _input_cn("请选择算法模式 [1=纯 PPO, 2=PAPD, 3=PPO-Lagrangian, 4=PAPD+Shield] (默认 2): ").strip()
    except EOFError:
        mode_str = ""
    shield_enabled = False
    if mode_str == "1":
        use_constraint = False
        algo_name = "PPO"
        print("[NASim] 使用 PPO 模式")
    elif mode_str == "3":
        use_constraint = True
        algo_name = "PPO-Lagrangian"
        print("[NASim] 使用 PPO-Lagrangian 模式")
    elif mode_str == "4":
        use_constraint = True
        algo_name = "PAPD+Shield"
        shield_enabled = True
        print("[NASim] 使用 PAPD+Shield 模式")
    else:
        use_constraint = True
        algo_name = "PAPD"
        print("[NASim] 使用 PAPD 模式")

    # Environment mode: 1 = multipath attack, 2 = standard environment.
    try:
        env_str = _input_cn("请选择环境模式 [1=多路径攻击, 2=标准环境] (默认 1): ").strip()
    except EOFError:
        env_str = ""
    if env_str == "2":
        enable_multipath = False
        print("[NASim] 使用标准环境")
    else:
        enable_multipath = True
        print("[NASim] 使用多路径攻击环境")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Keep MDP/POMDP host scale aligned at 8-10 hosts.
    # MDP uses a fixed target_obs_dim to support mixed host counts.
    min_hosts = 8
    max_hosts = 10
    num_services = 3
    step_limit = 200
    target_obs_dim = infer_mdp_target_obs_dim(
        max_hosts=max_hosts,
        num_services=num_services,
        step_limit=step_limit,
    )

    # 宸ョ▼鏍圭洰褰?
    project_root = os.path.dirname(os.path.abspath(__file__))

    # Save directories are split by algorithm and aligned with POMDP layout.
    if algo_name == "PPO":
        algo_dir = os.path.join(project_root, "mdp_ckpt", "mdp-ppo")
        log_filename = "train_stats_mdp-ppo.csv"
    elif algo_name == "PPO-Lagrangian":
        algo_dir = os.path.join(project_root, "mdp_ckpt", "mdp-ppo-lagrangian")
        log_filename = "train_stats_mdp-ppo-lagrangian.csv"
    elif algo_name == "PAPD+Shield":
        algo_dir = os.path.join(project_root, "mdp_ckpt", "mdp-papd-shield")
        log_filename = "train_stats_mdp-papd-shield.csv"
    else:  # PAPD
        algo_dir = os.path.join(project_root, "mdp_ckpt", "mdp-papd")
        log_filename = "train_stats_mdp-papd.csv"

    os.makedirs(algo_dir, exist_ok=True)
    ckpt_dir = os.path.join(algo_dir, "ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)

    # 璁粌杩囩▼鎸囨爣鏃ュ織: 鍜岀畻娉曠洰褰曟斁鍦ㄤ竴璧凤紝渚夸簬鏁翠綋绠＄悊
    log_path = os.path.join(algo_dir, log_filename)
    if not os.path.exists(log_path):
        try:
            with open(log_path, "w", encoding="utf-8") as f:
                f.write(
                    "iter,run_idx,iter_tag,mean_rew,mean_cost,J_cost,J_reward,lambda,avg_steps,success_ratio,avg_first_step,"
                    "direct_ratio,stealth_ratio,multistep_ratio,shield_intervention_rate,shield_rerank_rate,"
                    "shield_replace_rate,avg_shield_risk_score,avg_policy_action_risk,avg_executed_action_risk,"
                    "shield_mode_relaxed_rate,shield_mode_normal_rate,shield_mode_guarded_rate,shield_mode_switches,"
                    "shield_replace_rate_guarded_only\n"
                )
        except Exception:
            pass

    _run_mixed_scene_training(
        total_iters=total_iters,
        algo_name=algo_name,
        use_constraint=use_constraint,
        shield_enabled=shield_enabled,
        enable_multipath=enable_multipath,
        device=device,
        min_hosts=min_hosts,
        max_hosts=max_hosts,
        num_services=num_services,
        step_limit=step_limit,
        steps_per_iter=steps_per_iter,
        ckpt_interval=ckpt_interval,
        ckpt_dir=ckpt_dir,
        log_path=log_path,
        target_obs_dim=target_obs_dim,
    )
    return

if __name__ == "__main__":
    train_nasim_papd()

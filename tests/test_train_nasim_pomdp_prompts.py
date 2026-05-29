from pathlib import Path

import numpy as np

import train_nasim_pomdp


def test_train_nasim_pomdp_contains_readable_chinese_prompts():
    source = Path("train_nasim_pomdp.py").read_text(encoding="utf-8")
    user_visible_lines = [
        line for line in source.splitlines() if "input(" in line or "print(" in line
    ]
    visible_source = "\n".join(user_visible_lines)

    expected_snippets = [
        "请输入要运行的最大迭代次数 (默认 200): ",
        "是否使用神经网络信念估计? [y/N] (默认 N，使用改进的统计信念追踪): ",
        "是否从 checkpoint 恢复训练? [y/N] (默认 N): ",
        "  可用的 checkpoint 文件:",
        "请选择要加载的 checkpoint 编号 (或直接输入路径): ",
        "  [信息] 没有找到可用的 checkpoint 文件",
    ]

    for snippet in expected_snippets:
        assert snippet in visible_source

    unexpected_snippets = [
        "璇疯緭鍏",
        "榛樿",
        "鏄惁",
        "鍙敤鐨",
        "淇℃伅",
    ]

    for snippet in unexpected_snippets:
        assert snippet not in visible_source


def test_uncertainty_aware_cost_adds_bounded_pomdp_pressure():
    cost_fn = getattr(train_nasim_pomdp, "_compute_uncertainty_aware_cost", None)
    assert callable(cost_fn)

    low = cost_fn(
        base_cost=0.2,
        belief=np.array([0.1, 0.0, 0.1, 0.0, 0.0, 0.1, 0.0, 0.1], dtype=np.float32),
    )
    high = cost_fn(
        base_cost=0.2,
        belief=np.array([0.1, 0.0, 0.9, 0.0, 0.0, 0.8, 0.0, 0.7], dtype=np.float32),
    )

    assert high > low
    assert high <= 1.0


def test_pomdp_adaptation_metadata_records_v4_cost_and_belief_dims():
    metadata_fn = getattr(train_nasim_pomdp, "_build_pomdp_adaptation_metadata", None)
    assert callable(metadata_fn)

    metadata = metadata_fn()

    assert metadata["uncertainty_cost_scale"] == train_nasim_pomdp.POMDP_UNCERTAINTY_COST_SCALE
    assert metadata["alert_cost_scale"] == train_nasim_pomdp.POMDP_ALERT_COST_SCALE
    assert metadata["target_pressure_cost_scale"] == train_nasim_pomdp.POMDP_TARGET_PRESSURE_COST_SCALE
    assert metadata["pomdp_mask_version"] == "state_hidden_v4"
    assert "5:alert_proxy" in metadata["pomdp_belief_dims"]
    assert "9:ambiguity" in metadata["pomdp_belief_dims"]

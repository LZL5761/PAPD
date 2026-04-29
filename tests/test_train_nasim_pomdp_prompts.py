from pathlib import Path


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

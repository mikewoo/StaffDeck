from __future__ import annotations

import pytest

from app.git_diff import (
    PRIORITY_CODE,
    PRIORITY_CONFIG,
    PRIORITY_DOC,
    PRIORITY_TEST,
    clip_diff,
    diff_file_priority,
)


def _file_diff(path: str, lines: int, word: str = "line") -> str:
    body = "".join(f"+{word} {path} {i}\n" for i in range(lines))
    return (
        f"diff --git a/{path} b/{path}\n"
        "new file mode 100644\n"
        "index 0000000..1111111\n"
        "--- /dev/null\n"
        f"+++ b/{path}\n"
        f"@@ -0,0 +1,{lines} @@\n"
        f"{body}"
    )


def _shown_files(text: str) -> list[str]:
    return [line.split(" b/")[-1] for line in text.splitlines() if line.startswith("diff --git ")]


@pytest.mark.parametrize(
    ("path", "priority"),
    [
        ("app/service.py", PRIORITY_CODE),
        ("src/index.ts", PRIORITY_CODE),
        ("tests/test_api.py", PRIORITY_TEST),
        ("pkg/conftest.py", PRIORITY_TEST),
        ("web/button.spec.ts", PRIORITY_TEST),
        ("pytest.ini", PRIORITY_CONFIG),
        (".gitignore", PRIORITY_CONFIG),
        ("Dockerfile", PRIORITY_CONFIG),
        ("README.md", PRIORITY_DOC),
        ("docs/design.py", PRIORITY_DOC),
    ],
)
def test_diff_file_priority(path: str, priority: int) -> None:
    assert diff_file_priority(path) == priority


def test_short_diff_is_returned_unchanged() -> None:
    diff = _file_diff("app/a.py", 3)
    assert clip_diff(diff, 10_000) == (diff, False)


def test_non_positive_limit_returns_empty() -> None:
    assert clip_diff("x", 0) == ("", True)
    assert clip_diff("", 0) == ("", False)


def test_plain_text_falls_back_to_prefix() -> None:
    text = "not a diff\n" * 100
    clipped, truncated = clip_diff(text, 50)
    assert truncated is True
    assert clipped == text[:50]


def test_code_and_tests_come_before_large_docs() -> None:
    # Docs sort first by path, which is exactly the case a plain prefix gets wrong
    diff = (
        _file_diff("docs/design.md", 400)
        + _file_diff("app/core.py", 20)
        + _file_diff("tests/test_core.py", 20)
    )
    clipped, truncated = clip_diff(diff, 3_000)
    assert truncated is True
    assert len(clipped) <= 3_000
    files = _shown_files(clipped)
    assert files[:2] == ["app/core.py", "tests/test_core.py"]
    assert "+line app/core.py 19\n" in clipped
    assert "+line tests/test_core.py 19\n" in clipped


def test_large_files_are_clipped_with_a_note() -> None:
    diff = _file_diff("app/a.py", 300) + _file_diff("app/b.py", 300)
    clipped, _ = clip_diff(diff, 4_000)
    assert len(clipped) <= 4_000
    assert _shown_files(clipped) == ["app/a.py", "app/b.py"]
    assert clipped.count("本文件 diff 已截断") == 2


def test_duplicate_content_is_collapsed() -> None:
    first = _file_diff("docs/a.md", 200, word="same")
    second = first.replace("docs/a.md", "docs/b.md")
    # Paths differ inside the body lines, so make them identical
    second = second.replace("+same docs/b.md", "+same docs/a.md")
    diff = first + second + _file_diff("app/x.py", 5)
    clipped, _ = clip_diff(diff, 3_000)
    assert "(内容与 docs/a.md 相同,已省略)" in clipped


def test_omitted_files_are_listed_and_survive_reclipping() -> None:
    diff = (
        _file_diff("app/core.py", 200)
        + _file_diff("pytest.ini", 50)
        + _file_diff("docs/one.md", 200)
        + _file_diff("docs/two.md", 200)
    )
    first, _ = clip_diff(diff, 1_200)
    assert len(first) <= 1_200
    omit = [line for line in first.splitlines() if line.startswith("# 未展示的文件")]
    assert omit, first
    assert "docs/two.md" in omit[0]

    second, _ = clip_diff(first, 900)
    assert len(second) <= 900
    omit2 = [line for line in second.splitlines() if line.startswith("# 未展示的文件")]
    assert omit2 and "docs/two.md" in omit2[0]
    assert second.count("# diff 超出") == 1


def test_clipping_is_stable() -> None:
    diff = "".join(_file_diff(f"app/m{i}.py", 80) for i in range(6)) + _file_diff("docs/x.md", 300)
    stored, _ = clip_diff(diff, 20_000)
    client, _ = clip_diff(stored, 6_000)
    lead, _ = clip_diff(client, 4_000)
    assert len(stored) <= 20_000 and len(client) <= 6_000 and len(lead) <= 4_000
    assert clip_diff(lead, 4_000) == (lead, False)
    assert _shown_files(lead)[:6] == [f"app/m{i}.py" for i in range(6)]
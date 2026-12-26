"""按文件分配预算截断 git diff。

直接取前缀时,按路径排在前面的大文件(例如从前置阶段复制进来的文档)会吃掉全部预算,
审阅方一行代码都看不到。这里把 diff 按文件切开:源码和测试优先,配置其次,文档最后;
内容完全相同的文件只保留一份;同一档内按"注水"方式平分预算,小文件完整保留,大文件截断。
"""

from __future__ import annotations

import hashlib
import re

_FILE_SPLIT_RE = re.compile(r"(?m)^(?=diff --git )")
_HEADER_RE = re.compile(r"^diff --git a/(?P<a>.+?) b/(?P<b>.+)$")
_TEST_NAME_RE = re.compile(r"[._-](test|spec)\.[a-z0-9]+$")
_NOTE_PREFIX = "# diff 超出"
_CLIP_NOTE = "… (本文件 diff 已截断,省略 {n} 字符)\n"
_CLIP_NOTE_RESERVE = 48
_OMIT_PREFIX = "# 未展示的文件"
_OMIT_LIST_MAX = 30

_DOC_SUFFIXES = (".md", ".markdown", ".rst", ".adoc", ".txt")
_DOC_DIRS = {"docs", "doc"}
_TEST_DIRS = {"tests", "test", "__tests__", "spec"}
_CONFIG_SUFFIXES = (".ini", ".toml", ".cfg", ".conf", ".yaml", ".yml", ".json", ".lock", ".xml")
_CONFIG_NAMES = {"makefile", "dockerfile"}

PRIORITY_CODE = 0
PRIORITY_TEST = 1
PRIORITY_CONFIG = 2
PRIORITY_DOC = 3


def diff_file_priority(path: str) -> int:
    """文件在截断时的展示优先级,数值越小越靠前。"""
    parts = path.strip().lower().split("/")
    name, dirs = parts[-1], set(parts[:-1])
    if name.endswith(_DOC_SUFFIXES) or dirs & _DOC_DIRS:
        return PRIORITY_DOC
    if dirs & _TEST_DIRS or name.startswith("test_") or name == "conftest.py":
        return PRIORITY_TEST
    if _TEST_NAME_RE.search(name):
        return PRIORITY_TEST
    if name.startswith(".") or name.endswith(_CONFIG_SUFFIXES) or name in _CONFIG_NAMES:
        return PRIORITY_CONFIG
    return PRIORITY_CODE


def _chunk_path(chunk: str) -> str:
    match = _HEADER_RE.match(chunk.split("\n", 1)[0])
    return match.group("b") if match else ""


def _content_key(chunk: str) -> str | None:
    body = [
        line
        for line in chunk.split("\n")
        if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))
    ]
    if not body:
        return None
    return hashlib.sha1("\n".join(body).encode("utf-8")).hexdigest()


def _water_fill(sizes: list[int], budget: int) -> tuple[list[int], int]:
    """从小到大平分预算:放得下的文件完整保留,剩余预算继续分给更大的文件。"""
    alloc = [0] * len(sizes)
    remaining = max(budget, 0)
    order = sorted(range(len(sizes)), key=sizes.__getitem__)
    for rank, index in enumerate(order):
        share = remaining // (len(order) - rank)
        alloc[index] = min(sizes[index], share)
        remaining -= alloc[index]
    return alloc, remaining


def _clip_chunk(chunk: str, allowance: int) -> str:
    if allowance >= len(chunk):
        return chunk
    kept = chunk[:allowance]
    cut = kept.rfind("\n")
    if cut < 0:
        return ""  # 连文件头都放不下,交给 diffstat 和改动文件列表体现
    kept = kept[: cut + 1]
    return kept + _CLIP_NOTE.format(n=len(chunk) - len(kept))


def _allocate(entries: list[tuple[int, int, str]], budget: int) -> dict[int, int]:
    allowances: dict[int, int] = {}
    remaining = budget
    # 源码和测试同一档分预算,配置、文档依次分剩下的
    for tier in sorted({max(entry[0], PRIORITY_TEST) for entry in entries}):
        members = [entry for entry in entries if max(entry[0], PRIORITY_TEST) == tier]
        alloc, remaining = _water_fill([len(entry[2]) for entry in members], remaining)
        for entry, allowance in zip(members, alloc):
            allowances[entry[1]] = allowance
    return allowances


def _omit_line(paths: list[str], extra: int) -> str:
    """列出完全没有展示内容的文件,审阅方至少知道它们改了。"""
    total = len(paths) + extra
    if total <= 0:
        return ""
    shown = paths[:_OMIT_LIST_MAX]
    more = " 等" if total > len(shown) else ""
    return f"{_OMIT_PREFIX} {total} 个:{', '.join(shown)}{more}\n"


def _parse_omit_line(line: str) -> tuple[list[str], int]:
    rest = line[len(_OMIT_PREFIX):].strip()
    count, _, listing = rest.partition("个:")
    listing = listing.strip()
    if listing.endswith(" 等"):
        listing = listing[: -len(" 等")]
    paths = [path.strip() for path in listing.split(", ") if path.strip()]
    try:
        total = int(count.strip())
    except ValueError:
        total = len(paths)
    return paths, max(total - len(paths), 0)


def clip_diff(diff: str, limit: int) -> tuple[str, bool]:
    """把 diff 压到 limit 字符以内,返回 (文本, 是否截断)。

    不是 `diff --git` 格式的文本退化为直接取前缀。对已截断过的 diff 再次调用也安全。
    """
    if limit <= 0:
        return "", bool(diff)
    if len(diff) <= limit:
        return diff, False
    body = diff
    if body.startswith(_NOTE_PREFIX):
        body = body.split("\n", 1)[1] if "\n" in body else ""
    prior_omitted: list[str] = []
    prior_extra = 0
    if body.startswith(_OMIT_PREFIX):
        first, _, body = body.partition("\n")
        prior_omitted, prior_extra = _parse_omit_line(first)
    chunks = [chunk for chunk in _FILE_SPLIT_RE.split(body) if chunk]
    if not any(chunk.startswith("diff --git ") for chunk in chunks):
        return diff[:limit], True

    seen: dict[str, str] = {}
    entries: list[tuple[int, int, str]] = []
    for index, chunk in enumerate(chunks):
        path = _chunk_path(chunk)
        key = _content_key(chunk)
        if key and key in seen:
            header = chunk.split("\n", 1)[0]
            chunk = f"{header}\n(内容与 {seen[key]} 相同,已省略)\n"
        elif key:
            seen[key] = path or "前一个文件"
        priority = diff_file_priority(path) if path else PRIORITY_CONFIG
        entries.append((priority, index, chunk))
    entries.sort(key=lambda entry: (entry[0], entry[1]))

    note = f"{_NOTE_PREFIX} {limit} 字符:按源码、测试、配置、文档排序,逐文件分配预算截断\n"
    budget = limit - len(note) - min(_CLIP_NOTE_RESERVE * len(entries), limit // 4)
    omit = ""
    parts: list[str] = []
    # 未展示文件的清单也占预算:先按无清单分配,再扣掉清单长度重分一次
    for _ in range(2):
        allowances = _allocate(entries, budget - len(omit))
        parts = [_clip_chunk(chunk, allowances[index]) for _, index, chunk in entries]
        omitted = prior_omitted + [
            _chunk_path(chunk) or "(未知文件)"
            for (_, _, chunk), part in zip(entries, parts)
            if not part
        ]
        omit = _omit_line(omitted, prior_extra)

    text = note + omit + "".join(parts)
    if len(text) > limit:
        text = text[:limit]
        cut = text.rfind("\n")
        if cut > 0:
            text = text[: cut + 1]
    return text, True
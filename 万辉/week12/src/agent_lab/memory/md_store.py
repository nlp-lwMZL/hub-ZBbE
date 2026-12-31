"""Markdown 记忆日志：唯一真相源，追加式，只写不改。

条目头格式 `## 时间 | 类型 | key`，元信息为 `- 字段: 值` 行，正文是其余内容。
数据库（memory.db）是重放本文件得到的派生视图，可随时 rebuild。
"""

from __future__ import annotations

import re
from pathlib import Path

from .schemas import MemoryEntry, now_iso

HEADER = (
    "<!-- 记忆日志：追加式，只写不改。当前有效状态由程序重放本文件得到。 -->\n"
    "<!-- 每条以 `## 时间 | 类型 | key` 开头，便于人和程序同时读。 -->\n\n"
)

_HEAD = re.compile(r"^## (\S+) \| (\S+) \| (\S+)\s*$")
_META = re.compile(r"^- (\w+):\s*(.*)$")


def ensure_file(path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(HEADER, encoding="utf-8")


def append(path: Path, entry: MemoryEntry) -> None:
    path = Path(path)
    ensure_file(path)
    block = [
        f"## {entry.created_at} | {entry.kind} | {entry.key}",
        f"- scope: {entry.scope}",
        f"- source: {entry.source}",
        f"- confidence: {entry.confidence:.2f}",
        f"- valid_from: {entry.valid_from}",
        f"- supersedes: {entry.supersedes}",
        "",
        entry.text.strip(),
        "",
    ]
    with path.open("a", encoding="utf-8") as f:
        f.write("\n".join(block) + "\n")
        f.flush()


def load(path: Path) -> list[MemoryEntry]:
    """按写入顺序读出全部条目；解析失败的段落跳过，不抛异常。"""
    path = Path(path)
    if not path.exists():
        return []

    entries: list[MemoryEntry] = []
    cur: dict | None = None
    body: list[str] = []

    def flush() -> None:
        if not cur:
            return
        text = "\n".join(body).strip()
        if text:
            entries.append(MemoryEntry(
                kind=cur["kind"],
                key=cur["key"],
                text=text,
                scope=cur.get("scope", "global"),
                source=cur.get("source", ""),
                confidence=float(cur.get("confidence") or 0.0),
                created_at=cur["created_at"],
                valid_from=cur.get("valid_from") or cur["created_at"],
                supersedes=cur.get("supersedes", ""),
                id="",
            ))

    for line in path.read_text(encoding="utf-8").splitlines():
        m = _HEAD.match(line)
        if m:
            flush()
            cur = {"created_at": m.group(1), "kind": m.group(2), "key": m.group(3)}
            body = []
            continue
        if cur is None:
            continue
        meta = _META.match(line)
        if meta and not body:
            cur[meta.group(1)] = meta.group(2).strip()
            continue
        body.append(line)

    flush()
    return entries


def reset(path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER, encoding="utf-8")


def stamp() -> str:
    return now_iso()

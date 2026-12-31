"""
Markdown 记忆日志：**唯一真相源**，追加式，只写不改。

为什么用 md 当真相源，而不是直接信数据库：
  1. 人要能看、能改。记忆是给用户看的东西，「这 AI 记了我什么」必须能一眼读完；
  2. 能 diff、能进 git。改了什么、谁改的，留痕；
  3. **数据库是可重建的派生视图**。md 里按时间顺序记流水账，SQLite 重放一遍就得到
     「当前哪条有效」。这样即使库坏了、换了 embedding、加了新字段，也不会丢记忆。

为什么是追加而不是覆盖：
  覆盖会让「原来记的是什么」永久消失。记忆治理（冲突、更正、追责）全靠历史，
  所以这里只 append，旧条目由重放逻辑标成 superseded，而不是从文件里删掉。
"""

from __future__ import annotations

import re
from pathlib import Path

from memory.schemas import MemoryEntry, now_iso

HEADER = (
    "<!-- 记忆日志：追加式，只写不改。当前有效状态由程序重放本文件得到。 -->\n"
    "<!-- 每条以 `## 时间 | 类型 | key` 开头，便于人和程序同时读。 -->\n\n"
)

# 条目头的格式：## 2026-11-30T17:20:11 | preference | pref.unit
_HEAD = re.compile(r"^## (\S+) \| (\S+) \| (\S+)\s*$")
_META = re.compile(r"^- (\w+):\s*(.*)$")


def ensure_file(path: Path) -> None:
    """第一次用时建文件并写表头；已存在则什么都不做（不能覆盖历史）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(HEADER, encoding="utf-8")


def append(path: Path, entry: MemoryEntry) -> None:
    """追加一条。写完立刻 flush，避免进程中途退出丢最后一条。"""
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
    """按写入顺序读出全部条目。

    解析失败**不抛异常**，而是跳过并返回已解析的部分：
    这个文件允许人手改，手改出错时整个记忆系统不该挂掉。
    """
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
                # id 不进文件：它是数据库的主键，重放时重新生成。
                # 这也是「以文件为准」的代价，写进 ARCHITECTURE 时要说明。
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


def path_for(root: Path) -> Path:
    """日志位置固定为 outputs/memory/entries.md，便于课上直接打开看。"""
    return Path(root) / "outputs" / "memory" / "entries.md"


def reset(path: Path) -> None:
    """把日志清回只剩表头。

    清空记忆必须**先清文件**：md 是真相源，只删库不删文件的话，下一次 rebuild()
    会把条目全部重放回来——「我明明清空了」却复活，是最难解释的一种 bug。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER, encoding="utf-8")


def stamp() -> str:
    return now_iso()

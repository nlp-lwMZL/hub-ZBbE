"""跨会话长期记忆：存储层。

文件布局（一个 agent 下每个用户一份）：
    output/memory/<agent_id>/m_<user_id>.jsonl

记忆是「用户级」数据，不是「agent 级」：同一个 fund agent 服务多个用户时，
各自的偏好必须互不可见。所以目录按 agent 分、文件名按用户分：
同目录一眼能数出这个 agent 服务过几个用户，单个用户的数据又都在一个文件里。

每行一条独立 JSON：
    {"id": "9f3c1a7b", "created_at": "2026-12-22T10:00:00", "updated_at": "...",
     "kind": "preference" | "note", "text": "..."}

为什么是 jsonl 不是 json 数组：追加一条只需 append 一行，不用把整份读出来改完再写回；
坏掉一行也只影响那一行（读的时候跳过并计数），不会让整份文件失效。

id 语义：uuid4 的前 8 位十六进制（4e9 空间），全局唯一、与文件和历史无关。
id 只用于「定位」（update/delete），召回不走 id，走 text 的 BM25 匹配（见 memory/retrieve.py）。
用 uuid 而不是自增整数，是为了不用维护「已用到几号」的水位：自增方案里删掉最后一条后
新记忆会复用那个 id，旧对话里记着的 [id] 就指到另一条记忆上，得再挂一个 .seq 文件兜住。
8 位是刻意选的：单用户记忆按千条算，碰撞概率可以忽略，而模型在 tool_call 里抄
8 个字符比抄 36 位完整 uuid 靠谱得多（小模型抄错整条记忆就定位不到）。
要换成完整 uuid：改 _new_id 一行即可。

user_id 必须由上层显式给（BaseAgent(user_id=...) / CLI --user-id）；
没有 user_id 却要读写记忆，说明调用链缺了身份，这里直接报错而不是落到某个默认文件，
否则所有匿名调用会悄悄共享同一份记忆。

并发：单进程单 agent 顺序读改写，没有加文件锁。如果将来出现多进程同写，
这里是唯一需要改的地方（store 是这层唯一的门面，换 sqlite 也只动这个文件）。
"""
from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

# 默认落在项目根的 output/memory/ 下（代码在 memory/，数据在 output/，两者分开）；
# ContextManager 与工具都通过参数覆盖它
DEFAULT_MEMORY_ROOT = Path(__file__).resolve().parents[1] / "output" / "memory"

KIND_PREFERENCE = "preference"
KIND_NOTE = "note"
KINDS = (KIND_PREFERENCE, KIND_NOTE)


class MemoryStoreError(ValueError):
    """记忆读写的参数/状态错误（继承 ValueError → registry 归类为 parameter_error）。"""


@dataclass(frozen=True)
class Entry:
    id: str
    created_at: str
    updated_at: str
    kind: str
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Entry":
        kind = str(data.get("kind") or KIND_NOTE).strip()
        if kind not in KINDS:
            kind = KIND_NOTE
        created = str(data.get("created_at") or "")
        return cls(
            id=str(data.get("id") or "").strip(),
            created_at=created,
            updated_at=str(data.get("updated_at") or created),
            kind=kind,
            text=str(data.get("text") or ""),
        )


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _new_id() -> str:
    """短 uuid：8 位十六进制。想用完整 uuid 就把它换成 str(uuid.uuid4())。"""
    return uuid.uuid4().hex[:8]


def normalize_kind(kind: str | None) -> str:
    value = (kind or "").strip().lower() or KIND_NOTE
    if value not in KINDS:
        raise MemoryStoreError(
            f"kind 只能是 {list(KINDS)} 之一，收到 {kind!r}"
            "（preference=长期偏好，每次都注入；note=一般记录，按问题召回）"
        )
    return value


def _check_name(value: str | None, field: str) -> str:
    """agent_id / user_id 都会拼进路径：挡掉空值、路径分隔符和 .. 这类越界写法。"""
    key = (value or "").strip()
    if not key:
        raise MemoryStoreError(
            f"缺少 {field}：记忆按「agent + 用户」隔离，"
            f"调用链必须显式提供（BaseAgent({field}=...) / CLI 参数），不能落到默认值"
        )
    if key.startswith(".") or any(c in key for c in "/\\:*?\"<>|"):
        raise MemoryStoreError(f"非法的 {field}：{value!r}")
    return key


def memory_root(root: str | Path | None = None) -> Path:
    return Path(root) if root else DEFAULT_MEMORY_ROOT


def store_path(
    agent_id: str,
    user_id: str,
    root: str | Path | None = None,
) -> Path:
    """output/memory/<agent_id>/m_<user_id>.jsonl"""
    agent = _check_name(agent_id, "agent_id")
    user = _check_name(user_id, "user_id")
    return memory_root(root) / agent / f"m_{user}.jsonl"


# ---------------------------------------------------------------------------
# 读
# ---------------------------------------------------------------------------

def load_entries(
    agent_id: str,
    user_id: str,
    root: str | Path | None = None,
    stats: dict[str, int] | None = None,
) -> list[Entry]:
    """读出该 (agent, 用户) 的全部记忆，按文件顺序（即写入顺序）。

    坏行跳过（不抛异常）：一条手写坏的记忆不该让整个用户失去全部记忆。
    stats 可选，回填 {"lines": 总行数, "bad": 跳过行数}，供轨迹排查。
    """
    path = store_path(agent_id, user_id, root)
    entries: list[Entry] = []
    lines = bad = 0
    if not path.exists():
        if stats is not None:
            stats.update({"lines": 0, "bad": 0})
        return entries

    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            lines += 1
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError("不是 JSON 对象")
                entry = Entry.from_dict(obj)
                if not entry.id or not entry.text:
                    raise ValueError("id/text 缺失")
            except (json.JSONDecodeError, ValueError, TypeError):
                bad += 1
                continue
            entries.append(entry)

    if stats is not None:
        stats.update({"lines": lines, "bad": bad})
    return entries


# ---------------------------------------------------------------------------
# 写
# ---------------------------------------------------------------------------

def _write_all(path: Path, entries: Sequence[Entry]) -> None:
    """整份重写（update/delete 用）：先写临时文件再 os.replace，中途失败不留半份文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for entry in entries:
            f.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append_entry(
    agent_id: str,
    user_id: str,
    text: str,
    kind: str = KIND_NOTE,
    root: str | Path | None = None,
) -> Entry:
    """追加一条记忆（新 id 为短 uuid，与历史无关，删掉也不会被复用）。"""
    body = (text or "").strip()
    if not body:
        raise MemoryStoreError("text 不能为空：没有内容的记忆取不回来也用不上")
    path = store_path(agent_id, user_id, root)
    now = _now()
    entry = Entry(id=_new_id(), created_at=now, updated_at=now,
                  kind=normalize_kind(kind), text=body)

    path.parent.mkdir(parents=True, exist_ok=True)
    prefix = ""
    if path.exists() and path.stat().st_size > 0:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                prefix = "\n"  # 手工编辑留下的残缺末行先补换行，别把新记忆拼到上一行尾巴
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(prefix + json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
    return entry


def update_entry(
    agent_id: str,
    user_id: str,
    entry_id: str,
    text: str | None = None,
    kind: str | None = None,
    root: str | Path | None = None,
) -> Entry:
    """按 id 就地更新：created_at 保持不变，updated_at 刷新。"""
    entries = load_entries(agent_id, user_id, root)
    target = _find(entries, entry_id, agent_id, user_id)
    body = (text or "").strip()
    new_text = body or target.text
    new_kind = normalize_kind(kind) if kind else target.kind
    if new_text == target.text and new_kind == target.kind:
        return target  # 没有实质修改，别把 updated_at 无意义地往后推

    updated = Entry(id=target.id, created_at=target.created_at, updated_at=_now(),
                    kind=new_kind, text=new_text)
    _write_all(store_path(agent_id, user_id, root),
               [updated if e.id == target.id else e for e in entries])
    return updated


def delete_entry(
    agent_id: str,
    user_id: str,
    entry_id: str,
    root: str | Path | None = None,
) -> Entry:
    """按 id 物理删除一行，返回被删掉的那条（调用方好回显删了什么）。"""
    entries = load_entries(agent_id, user_id, root)
    target = _find(entries, entry_id, agent_id, user_id)
    _write_all(store_path(agent_id, user_id, root),
               [e for e in entries if e.id != target.id])
    return target


def _find(entries: Sequence[Entry], entry_id: str, agent_id: str, user_id: str) -> Entry:
    wanted = str(entry_id or "").strip()
    if not wanted:
        raise MemoryStoreError("id 不能为空")
    for entry in entries:
        if entry.id == wanted:
            return entry
    known = [e.id for e in entries] or "（该用户还没有任何记忆）"
    raise MemoryStoreError(
        f"agent '{agent_id}' 的用户 '{user_id}' 没有 id={wanted!r} 的记忆；现有 id：{known}"
    )

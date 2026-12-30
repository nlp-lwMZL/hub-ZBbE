"""会话历史：存储层（sqlite，只追加，不修改）。

文件：output/memory/sessions.db，单库一张表。为什么不按 agent/用户拆文件：
会话要按「时间 + 相关性」跨会话查，sqlite 的 WHERE + 索引比在多个 jsonl 里
逐个扫更省事；会话是只追加的流水，也不需要 jsonl 那种「改一行不动全份」的特性。

粒度：一轮 = 一次 `agent.run()` 的「用户 query + 最终回答」，不存工具轨迹。
工具返回常常比答案大一个量级（财报查询一次几万字符），存下来检索时噪声极大。

字段：
    id          自增主键（只用于稳定排序，对外用 session_id + turn_index 定位）
    session_id  会话 id，uuid4 前 12 位；同一次连续对话共用一个
    turn_index  会话内第几轮，从 1 开始；UNIQUE(agent_id, user_id, session_id, turn_index) 兜并发
    user_id     用户身份（会话按用户隔离）
    agent_id    归属 agent（默认召回只查本 agent 的历史，与记忆一致）
    created_at  ISO 秒
    query       用户当轮输入
    answer      最终回答（完整保存；注入时再截断）
    status      ok / error / exhausted —— 失败轮也落库，但召回只取 ok，
                否则「上次 LLM 调用失败」会被当成历史结论喂回模型

身份：user_id 缺失时调用方应当跳过（会话是旁路记录，不该让无身份调用崩），
本层仍然严格校验——真的调用到这里却缺身份，说明调用链写错了。

并发：WAL + 写事务里 BEGIN IMMEDIATE，保证同一 owner 同一 session 的 turn_index
不撞号；跨进程同时写同一轮由 UNIQUE(agent_id, user_id, session_id, turn_index) 兜住，
报错而不是悄悄写出重复轮次。

归属：不同用户（或不同 agent）的会话一定是不同的会话。append_turn 会先查这个
session_id 的既有 owner，发现是别人就报错——id 撞了说明生成/传递出了问题，
不能把两个人的轮次编进同一个会话域。
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

# 默认落在项目根的 output/memory/ 下（和记忆同目录，但不再往 <agent> 子目录里放）：
# 会话库是一张跨 agent / 跨用户的表，靠 WHERE 过滤，放在 agent 子目录下反而会让
# 「同一个库」的概念碎掉。代码在 session/，数据在 output/memory/。
DEFAULT_SESSION_DB = Path(__file__).resolve().parents[1] / "output" / "memory" / "sessions.db"

STATUS_OK = "ok"
STATUS_ERROR = "error"
STATUS_EXHAUSTED = "exhausted"
STATUSES = (STATUS_OK, STATUS_ERROR, STATUS_EXHAUSTED)

TURN_KIND_USER = "user"
TURN_KIND_SUBAGENT_RESULT = "subagent_result"
TURN_KINDS = (TURN_KIND_USER, TURN_KIND_SUBAGENT_RESULT)

# 召回时只信「正常结束」的轮次
RECALLABLE_STATUSES = (STATUS_OK,)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS session_turns (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    turn_index  INTEGER NOT NULL,
    user_id     TEXT NOT NULL,
    agent_id    TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    query       TEXT NOT NULL,
    answer      TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'ok',
    tool_calls_json TEXT NOT NULL DEFAULT '[]',
    turn_kind   TEXT NOT NULL DEFAULT 'user',
    source_task_ids_json TEXT NOT NULL DEFAULT '[]',
    UNIQUE(agent_id, user_id, session_id, turn_index)
);
CREATE INDEX IF NOT EXISTS idx_turns_owner
    ON session_turns(user_id, agent_id, created_at);
CREATE INDEX IF NOT EXISTS idx_turns_session
    ON session_turns(agent_id, user_id, session_id, turn_index);
"""


class SessionStoreError(ValueError):
    """会话读写的参数/状态错误（继承 ValueError → registry 归类为 parameter_error）。"""


@dataclass(frozen=True)
class Turn:
    id: int
    session_id: str
    turn_index: int
    user_id: str
    agent_id: str
    created_at: str
    query: str
    answer: str
    status: str = STATUS_OK
    # 本轮的「工具调用档案」：调了什么工具、收到什么参数、成败。
    # 只存调用本身，不含工具返回正文（返回通常是几万字符，存了既撑库也没法检索）。
    # 用处是上下文压缩 L2 用它重建历史轮，让模型知道「上一轮查过什么」。
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    # 主运行类型：user（用户运行）/ subagent_result（子任务结果统一汇总运行）
    turn_kind: str = TURN_KIND_USER
    # 汇总轮次消费的子任务 task_id 列表；用户轮为空
    source_task_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def owner(self) -> str:
        return f"{self.session_id}#{self.turn_index}"


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _check_name(value: str | None, field: str) -> str:
    """agent_id / user_id 都要参与过滤，空值等于「谁的都能查」，必须挡住。

    与 memory/store._check_name 有意重复：会话层不依赖记忆层，任何一边将来
    换成数据库/服务都能单独动。
    """
    key = (value or "").strip()
    if not key:
        raise SessionStoreError(
            f"缺少 {field}：会话按「agent + 用户」隔离，调用链必须显式提供"
        )
    return key


def _check_session_id(value: str | None) -> str:
    sid = (value or "").strip()
    if not sid:
        raise SessionStoreError("缺少 session_id：一轮会话必须归属某个会话")
    if len(sid) > 64 or any(c in sid for c in "\r\n\t"):
        raise SessionStoreError(f"非法的 session_id：{value!r}")
    return sid


def session_db_path(path: str | Path | None = None) -> Path:
    return Path(path) if path else DEFAULT_SESSION_DB


def _connect(path: str | Path | None = None) -> sqlite3.Connection:
    db = session_db_path(path)
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db), timeout=5.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(_SCHEMA)
    _ensure_columns(conn)
    return conn


def _ensure_columns(conn: sqlite3.Connection) -> None:
    """向后兼容迁移：旧库补 turn_kind / source_task_ids_json 两列。"""
    cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(session_turns)").fetchall()}
    if "turn_kind" not in cols:
        conn.execute(
            "ALTER TABLE session_turns ADD COLUMN turn_kind TEXT NOT NULL DEFAULT 'user'"
        )
    if "source_task_ids_json" not in cols:
        conn.execute(
            "ALTER TABLE session_turns ADD COLUMN source_task_ids_json TEXT NOT NULL DEFAULT '[]'"
        )


def _row_to_turn(row: sqlite3.Row) -> Turn:
    try:
        tool_calls = json.loads(row["tool_calls_json"] or "[]")
    except (json.JSONDecodeError, KeyError):
        tool_calls = []
    if not isinstance(tool_calls, list):
        tool_calls = []
    try:
        task_ids = json.loads(row["source_task_ids_json"] or "[]")
    except (json.JSONDecodeError, KeyError, IndexError):
        task_ids = []
    if not isinstance(task_ids, list):
        task_ids = []
    try:
        turn_kind = str(row["turn_kind"] or TURN_KIND_USER)
    except (KeyError, IndexError):
        turn_kind = TURN_KIND_USER
    if turn_kind not in TURN_KINDS:
        turn_kind = TURN_KIND_USER
    return Turn(
        id=int(row["id"]),
        session_id=str(row["session_id"]),
        turn_index=int(row["turn_index"]),
        user_id=str(row["user_id"]),
        agent_id=str(row["agent_id"]),
        created_at=str(row["created_at"]),
        query=str(row["query"]),
        answer=str(row["answer"]),
        status=str(row["status"]),
        tool_calls=tool_calls,
        turn_kind=turn_kind,
        source_task_ids=[str(x) for x in task_ids if str(x).strip()],
    )


# 只保留这些键：参数完整保存，但**绝不**存工具返回正文（content / raw_envelope），
# 也不存 error_type（模型只需要知道成败，不需要错误分类）。
_TOOL_CALL_KEYS = ("step", "step_id", "name", "args", "call_id", "status")


def _sanitize_tool_calls(tool_calls: Sequence[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """把运行期账本整理成「可入库的调用档案」：白名单字段 + 完整 args，不截断。"""
    out: list[dict[str, Any]] = []
    for item in tool_calls or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        entry: dict[str, Any] = {}
        step = item.get("step", item.get("step_id"))
        entry["step"] = int(step) if isinstance(step, (int, float, str)) and str(step).isdigit() else step
        entry["name"] = name
        entry["args"] = item.get("args") if isinstance(item.get("args"), dict) else {}
        entry["call_id"] = str(item.get("call_id") or "")
        entry["status"] = str(item.get("status") or "Unknown")
        out.append(entry)
    try:
        json.dumps(out, ensure_ascii=False)   # 参数里有不可序列化对象就当场暴露
    except (TypeError, ValueError) as exc:
        raise SessionStoreError(f"工具调用档案无法序列化：{exc}") from exc
    return out


# ---------------------------------------------------------------------------
# 写（只追加）
# ---------------------------------------------------------------------------

def append_turn(
    agent_id: str,
    user_id: str,
    session_id: str,
    query: str,
    answer: str,
    status: str = STATUS_OK,
    tool_calls: Sequence[dict[str, Any]] | None = None,
    db: str | Path | None = None,
    turn_kind: str = TURN_KIND_USER,
    source_task_ids: Sequence[str] | None = None,
) -> Turn:
    """追加一轮会话，返回落库后的完整记录（含 turn_index）。"""
    agent = _check_name(agent_id, "agent_id")
    user = _check_name(user_id, "user_id")
    sid = _check_session_id(session_id)
    q = (query or "").strip()
    if not q:
        raise SessionStoreError("query 不能为空：没有提问的轮次没有召回价值")
    a = (answer or "").strip()
    state = (status or STATUS_OK).strip().lower()
    if state not in STATUSES:
        raise SessionStoreError(f"status 只能是 {list(STATUSES)} 之一，收到 {status!r}")
    kind = (turn_kind or TURN_KIND_USER).strip()
    if kind not in TURN_KINDS:
        raise SessionStoreError(f"turn_kind 只能是 {list(TURN_KINDS)} 之一，收到 {turn_kind!r}")
    source_ids = [str(x).strip() for x in (source_task_ids or []) if str(x).strip()]
    if kind == TURN_KIND_USER:
        source_ids = []
    calls = _sanitize_tool_calls(tool_calls)
    calls_json = json.dumps(calls, ensure_ascii=False)
    source_json = json.dumps(source_ids, ensure_ascii=False)

    created = _now()
    conn = _connect(db)
    try:
        conn.execute("BEGIN IMMEDIATE")   # 写锁先拿到，MAX(turn_index) 才可信
        # 会话归属校验：不同用户（或不同 agent）的会话一定是不同的会话。
        # 同一个 session_id 被第二个 owner 命中，说明 id 生成/传递出了问题，
        # 直接报错，不接管、不接续编号——否则两个人的轮次会被编进同一个会话域。
        owners = conn.execute(
            "SELECT DISTINCT agent_id, user_id FROM session_turns WHERE session_id = ?",
            (sid,),
        ).fetchall()
        others = [(str(r[0]), str(r[1])) for r in owners if (str(r[0]), str(r[1])) != (agent, user)]
        if others:
            raise SessionStoreError(
                f"会话 '{sid}' 已属于 {others}，不能写给 agent={agent!r} user={user!r}："
                "不同用户/agent 的会话 id 必须不同，请换一个新的 session_id"
            )
        row = conn.execute(
            "SELECT COALESCE(MAX(turn_index), 0) FROM session_turns"
            " WHERE agent_id = ? AND user_id = ? AND session_id = ?",
            (agent, user, sid),
        ).fetchone()
        turn_index = int(row[0]) + 1
        cur = conn.execute(
            "INSERT INTO session_turns"
            " (session_id, turn_index, user_id, agent_id, created_at, query, answer,"
            "  status, tool_calls_json, turn_kind, source_task_ids_json)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (sid, turn_index, user, agent, created, q, a, state, calls_json,
             kind, source_json),
        )
        new_id = int(cur.lastrowid or 0)
        conn.execute("COMMIT")
    except sqlite3.IntegrityError as exc:
        conn.execute("ROLLBACK")
        raise SessionStoreError(
            f"会话 '{sid}' 第 {turn_index} 轮已存在（并发写同一轮）：{exc}"
        ) from None
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()

    return Turn(id=new_id, session_id=sid, turn_index=turn_index, user_id=user,
                agent_id=agent, created_at=created, query=q, answer=a, status=state,
                tool_calls=calls, turn_kind=kind, source_task_ids=source_ids)


def get_latest_turn_index(
    agent_id: str,
    user_id: str,
    session_id: str,
    db: str | Path | None = None,
) -> int:
    """返回该会话已落库的最大 turn_index（无记录返回 0）。

    用于服务重启后把内存中的 parent_turn_index 计数器对齐 DB，避免 UI 的
    `t<turn>-d<seq>` 标签与持久化轮次从 1 重新计起而发散。
    """
    agent = _check_name(agent_id, "agent_id")
    user = _check_name(user_id, "user_id")
    sid = _check_session_id(session_id)
    conn = _connect(db)
    try:
        row = conn.execute(
            "SELECT COALESCE(MAX(turn_index), 0) FROM session_turns"
            " WHERE agent_id = ? AND user_id = ? AND session_id = ?",
            (agent, user, sid),
        ).fetchone()
        return int(row[0] or 0)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 读
# ---------------------------------------------------------------------------

def load_turns(
    agent_id: str,
    user_id: str,
    session_id: str | None = None,
    statuses: Sequence[str] | None = None,
    limit: int | None = None,
    days: int | None = None,
    db: str | Path | None = None,
) -> list[Turn]:
    """按 (agent, user) 读会话，按 id 升序（= 时间顺序）返回。

    limit 给的是「最近 N 轮」：内部按 id 倒序取前 N 条再翻正序，
    保证召回窗口永远贴着最近的对话，不会因为会话太久远而先取到开头。
    """
    agent = _check_name(agent_id, "agent_id")
    user = _check_name(user_id, "user_id")

    where = ["agent_id = ?", "user_id = ?"]
    params: list[Any] = [agent, user]
    if session_id:
        where.append("session_id = ?")
        params.append(_check_session_id(session_id))
    if statuses:
        marks = ",".join("?" for _ in statuses)
        where.append(f"status IN ({marks})")
        params.extend(str(s).strip().lower() for s in statuses)
    if days is not None:
        if int(days) <= 0:
            raise SessionStoreError(f"days 必须为正整数，收到 {days!r}")
        cutoff = datetime.fromtimestamp(
            datetime.now().timestamp() - int(days) * 86400
        ).isoformat(timespec="seconds")
        where.append("created_at >= ?")
        params.append(cutoff)

    clause = " AND ".join(where)
    if limit is not None:
        if int(limit) <= 0:
            raise SessionStoreError(f"limit 必须为正整数，收到 {limit!r}")
        sql = (f"SELECT * FROM (SELECT * FROM session_turns WHERE {clause}"
               f" ORDER BY id DESC LIMIT ?) ORDER BY id ASC")
        params.append(int(limit))
    else:
        sql = f"SELECT * FROM session_turns WHERE {clause} ORDER BY id ASC"

    conn = _connect(db)
    try:
        rows = conn.execute(sql, params).fetchall()
    finally:
        conn.close()
    return [_row_to_turn(r) for r in rows]


def count_turns(
    agent_id: str,
    user_id: str,
    statuses: Sequence[str] | None = None,
    session_id: str | None = None,
    db: str | Path | None = None,
) -> int:
    """该 (agent, user) 的轮次总数（可按状态、会话过滤）。

    传 session_id 时只数该会话——工具返回里的 total 必须和检索范围一致，
    否则「只在某个会话里搜」却报全库轮数，会让模型以为漏了结果。
    """
    agent = _check_name(agent_id, "agent_id")
    user = _check_name(user_id, "user_id")
    where = ["agent_id = ?", "user_id = ?"]
    params: list[Any] = [agent, user]
    sid = (session_id or "").strip()
    if sid:
        where.append("session_id = ?")
        params.append(sid)
    if statuses:
        marks = ",".join("?" for _ in statuses)
        where.append(f"status IN ({marks})")
        params.extend(str(s).strip().lower() for s in statuses)

    conn = _connect(db)
    try:
        row = conn.execute(
            f"SELECT COUNT(*) FROM session_turns WHERE {' AND '.join(where)}", params
        ).fetchone()
    finally:
        conn.close()
    return int(row[0])


def list_sessions(
    agent_id: str,
    user_id: str,
    limit: int = 20,
    db: str | Path | None = None,
) -> list[dict[str, Any]]:
    """列出该用户的会话摘要（最近的在前）：session_id / 轮数 / 首末时间。

    给 CLI 做「我最近聊过什么」用，不参与模型上下文。
    """
    agent = _check_name(agent_id, "agent_id")
    user = _check_name(user_id, "user_id")
    if int(limit) <= 0:
        raise SessionStoreError(f"limit 必须为正整数，收到 {limit!r}")

    conn = _connect(db)
    try:
        rows = conn.execute(
            "SELECT session_id, COUNT(*) AS turns, MIN(created_at) AS first_at,"
            " MAX(created_at) AS last_at, MAX(id) AS last_id FROM session_turns"
            " WHERE agent_id = ? AND user_id = ?"
            # last_at 只到秒，同一秒内的两个会话会打平；用 MAX(id) 做次序兜底
            " GROUP BY session_id ORDER BY last_id DESC LIMIT ?",
            (agent, user, int(limit)),
        ).fetchall()
    finally:
        conn.close()
    return [
        {
            "session_id": str(r["session_id"]),
            "turns": int(r["turns"]),
            "first_at": str(r["first_at"]),
            "last_at": str(r["last_at"]),
        }
        for r in rows
    ]

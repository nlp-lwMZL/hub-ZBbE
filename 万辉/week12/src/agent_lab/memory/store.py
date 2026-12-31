"""记忆数据库：会话、消息、条目的派生视图（SQLite）。

- `outputs/memory/entries.md` 是条目的真相源（追加式日志）；
- 这里的 entries 表是重放它得到的物化视图，带 active / superseded 状态与检索能力；
- sessions / messages 表是每轮对话的原文落盘，供 session_search 翻旧账。

检索用 LIKE + Python 打分，不上 FTS5：trigram 要求查询 ≥3 字（「万元」这种两字词
直接 0 命中），unicode61 不切中文。条目量级是几十到几百条，全表扫足够快。
"""

from __future__ import annotations

import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from . import md_store
from .schemas import (
    STATUS_ACTIVE,
    STATUS_EXPIRED,
    STATUS_SUPERSEDED,
    MemoryEntry,
    now_iso,
)

KIND_WEIGHT = {"preference": 1.0, "decision": 0.9, "fact": 0.8, "task": 0.7}

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at  TEXT NOT NULL,
    ended_at    TEXT,
    title       TEXT DEFAULT '',
    flushed     INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  INTEGER NOT NULL,
    role        TEXT NOT NULL,
    content     TEXT NOT NULL,
    tokens      INTEGER DEFAULT 0,
    tool_name   TEXT DEFAULT '',
    tool_calls  TEXT DEFAULT '',
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS entries (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    kind        TEXT NOT NULL,
    key         TEXT NOT NULL,
    text        TEXT NOT NULL,
    scope       TEXT DEFAULT 'global',
    source      TEXT DEFAULT '',
    confidence  REAL DEFAULT 0,
    created_at  TEXT NOT NULL,
    valid_from  TEXT,
    supersedes  TEXT DEFAULT '',
    status      TEXT DEFAULT 'active'
);
CREATE INDEX IF NOT EXISTS idx_entries_key    ON entries(key);
CREATE INDEX IF NOT EXISTS idx_entries_status ON entries(status);
CREATE INDEX IF NOT EXISTS idx_msg_session    ON messages(session_id);
"""


def default_dir() -> Path:
    raw = os.getenv("AGENT_LAB_MEMORY_DIR", "").strip()
    if raw:
        return Path(raw)
    return Path(__file__).resolve().parents[3] / "outputs" / "memory"


class MemoryStore:
    def __init__(self, db_path: Path | None = None, md_path: Path | None = None):
        base = default_dir()
        self.db_path = Path(db_path) if db_path else base / "memory.db"
        self.md_path = Path(md_path) if md_path else base / "entries.md"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        md_store.ensure_file(self.md_path)
        self._init_db()

    # ── 连接与建表 ──────────────────────────────────────────────────────────
    @contextmanager
    def _connect(self):
        # 每次用完即关：sqlite3 的 `with conn:` 只提交/回滚，不关连接，Windows 上会锁住库文件
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA)
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(messages)")}
            if "tool_name" not in cols:
                conn.execute("ALTER TABLE messages ADD COLUMN tool_name TEXT DEFAULT ''")
            if "tool_calls" not in cols:
                conn.execute("ALTER TABLE messages ADD COLUMN tool_calls TEXT DEFAULT ''")

    # ── 会话与消息（短期历史的落盘）────────────────────────────────────────
    def new_session(self, title: str = "") -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO sessions (started_at, title) VALUES (?, ?)",
                (now_iso(), title),
            )
            return int(cur.lastrowid)

    def close_session(self, session_id: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET ended_at=? WHERE id=?", (now_iso(), session_id)
            )

    def mark_flushed(self, session_id: int) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE sessions SET flushed=1 WHERE id=?", (session_id,))

    def add_message(self, session_id: int, role: str, content: str, tokens: int = 0,
                    tool_name: str = "", tool_calls: str = "") -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO messages (session_id, role, content, tokens, tool_name,"
                " tool_calls, created_at) VALUES (?,?,?,?,?,?,?)",
                (session_id, role, content, tokens, tool_name, tool_calls, now_iso()),
            )
            return int(cur.lastrowid)

    def get_messages(self, session_id: int) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, role, content, tokens, tool_name, tool_calls, created_at"
                " FROM messages WHERE session_id=? ORDER BY id",
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_sessions(self, limit: int = 20) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT s.id, s.started_at, s.ended_at, s.title, s.flushed,"
                "       COUNT(m.id) AS msg_count,"
                "       COALESCE(SUM(length(m.content)), 0) AS chars"
                " FROM sessions s LEFT JOIN messages m ON m.session_id = s.id"
                " GROUP BY s.id ORDER BY s.id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def session_stats(self) -> dict:
        with self._connect() as conn:
            sess = conn.execute("SELECT COUNT(*) AS n FROM sessions").fetchone()["n"]
            msg = conn.execute("SELECT COUNT(*) AS n FROM messages").fetchone()["n"]
            chars = conn.execute(
                "SELECT COALESCE(SUM(length(content)), 0) AS n FROM messages"
            ).fetchone()["n"]
        return {"sessions": int(sess), "messages": int(msg), "chars": int(chars)}

    def search_messages(self, query: str, limit: int = 10,
                        session_id: int | None = None) -> list[dict]:
        """在历史消息里按词匹配：中文切相邻二字组合，SQL LIKE + Python 打分。"""
        q = (query or "").strip()
        if not q:
            return []
        terms = _search_terms(q)
        if not terms:
            return []

        where = " OR ".join(["(m.content LIKE ?)"] * len(terms))
        sql = (
            "SELECT m.id, m.session_id, m.role, m.tool_name, m.content, m.created_at,"
            "       s.title AS session_title, s.started_at"
            " FROM messages m JOIN sessions s ON s.id = m.session_id"
            f" WHERE {where}"
        )
        args: list = [f"%{t}%" for t in terms]
        if session_id is not None:
            sql += " AND m.session_id=?"
            args.append(session_id)
        sql += " ORDER BY m.id DESC LIMIT 400"

        with self._connect() as conn:
            rows = [dict(r) for r in conn.execute(sql, args).fetchall()]

        min_hits = 2 if len(terms) >= 3 else 1
        scored = []
        for r in rows:
            content = r["content"] or ""
            hits = sum(1 for t in terms if t in content)
            if hits < min_hits:
                continue
            weight = 1.0 if r["role"] != "tool" else 0.85
            scored.append((hits * weight, r))
        scored.sort(key=lambda x: (-x[0], -x[1]["id"]))
        return [r for _, r in scored[:limit]]

    def clear_sessions(self) -> dict:
        with self._connect() as conn:
            msg = conn.execute("SELECT COUNT(*) AS n FROM messages").fetchone()["n"]
            sess = conn.execute("SELECT COUNT(*) AS n FROM sessions").fetchone()["n"]
            conn.execute("DELETE FROM messages")
            conn.execute("DELETE FROM sessions")
            conn.execute("DELETE FROM sqlite_sequence WHERE name IN ('messages','sessions')")
        return {"sessions": int(sess), "messages": int(msg)}

    # ── 条目写入（md 先落，库后跟）─────────────────────────────────────────
    def add_entry(self, e: MemoryEntry) -> MemoryEntry:
        with self._connect() as conn:
            old = conn.execute(
                "SELECT id FROM entries WHERE key=? AND status=? ORDER BY id DESC",
                (e.key, STATUS_ACTIVE),
            ).fetchall()
        if old and not e.supersedes:
            e.supersedes = f"m{int(old[0]['id']):04d}"

        md_store.append(self.md_path, e)

        with self._connect() as conn:
            if old:
                conn.executemany(
                    "UPDATE entries SET status=? WHERE id=?",
                    [(STATUS_SUPERSEDED, int(r["id"])) for r in old],
                )
            cur = conn.execute(
                "INSERT INTO entries (kind, key, text, scope, source, confidence,"
                " created_at, valid_from, supersedes, status)"
                " VALUES (?,?,?,?,?,?,?,?,?,?)",
                (e.kind, e.key, e.text, e.scope, e.source, e.confidence,
                 e.created_at, e.valid_from or e.created_at, e.supersedes, STATUS_ACTIVE),
            )
            e.id = f"m{int(cur.lastrowid):04d}"
        return e

    def forget(self, key: str) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE entries SET status=? WHERE key=? AND status=?",
                (STATUS_EXPIRED, key, STATUS_ACTIVE),
            )
            return cur.rowcount

    def clear(self) -> int:
        """清空全部条目（连同真相源 md）。"""
        with self._connect() as conn:
            n = conn.execute("SELECT COUNT(*) AS c FROM entries").fetchone()["c"]
            conn.execute("DELETE FROM entries")
        md_store.reset(self.md_path)
        return int(n)

    # ── 读取 ────────────────────────────────────────────────────────────────
    def active_entries(self, scope: str | None = None) -> list[MemoryEntry]:
        sql = "SELECT * FROM entries WHERE status=?"
        args: list = [STATUS_ACTIVE]
        if scope:
            sql += " AND (scope='global' OR scope LIKE ?)"
            args.append(f"{scope}%")
        with self._connect() as conn:
            rows = conn.execute(sql + " ORDER BY id", args).fetchall()
        return [self._row_to_entry(r) for r in rows]

    def search(self, query: str, scope: str | None = None,
               limit: int = 8) -> list[tuple[MemoryEntry, float]]:
        """关键词召回 + 打分 = 命中分 × 时效衰减 × 类型权重。"""
        q = (query or "").strip()
        terms = _search_terms(q, max_terms=24)
        cands = self.active_entries(scope)
        scored: list[tuple[MemoryEntry, float]] = []
        for e in cands:
            hit = 0.0
            for t in terms:
                if t in e.text:
                    hit += 1.0
                if t in e.key:
                    hit += 0.5
            if not hit:
                continue
            recency = _recency_factor(e.created_at)
            scored.append((e, hit * recency * KIND_WEIGHT.get(e.kind, 0.5)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:limit]

    def stats(self) -> dict:
        with self._connect() as conn:
            by_status = {r["status"]: r["n"] for r in conn.execute(
                "SELECT status, COUNT(*) AS n FROM entries GROUP BY status")}
            by_kind = {r["kind"]: r["n"] for r in conn.execute(
                "SELECT kind, COUNT(*) AS n FROM entries GROUP BY kind")}
        return {"by_status": by_status, "by_kind": by_kind, "total": sum(by_status.values())}

    # ── 重建 ────────────────────────────────────────────────────────────────
    def rebuild(self) -> int:
        """从 md 日志重放：按文件顺序，同 key 的后者把前者置 superseded。"""
        entries = md_store.load(self.md_path)
        with self._connect() as conn:
            conn.execute("DELETE FROM entries")
            seen: dict[str, int] = {}
            for e in entries:
                status = STATUS_ACTIVE
                if e.key in seen:
                    conn.execute("UPDATE entries SET status=? WHERE id=?",
                                 (STATUS_SUPERSEDED, seen[e.key]))
                    e.supersedes = f"m{seen[e.key]:04d}"
                cur = conn.execute(
                    "INSERT INTO entries (kind, key, text, scope, source, confidence,"
                    " created_at, valid_from, supersedes, status) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (e.kind, e.key, e.text, e.scope, e.source, e.confidence,
                     e.created_at, e.valid_from, e.supersedes, status),
                )
                seen[e.key] = int(cur.lastrowid)
        return len(entries)

    @staticmethod
    def _row_to_entry(r: sqlite3.Row) -> MemoryEntry:
        return MemoryEntry(
            id=f"m{int(r['id']):04d}",
            kind=r["kind"], key=r["key"], text=r["text"], scope=r["scope"],
            source=r["source"], confidence=r["confidence"],
            created_at=r["created_at"], valid_from=r["valid_from"] or r["created_at"],
            supersedes=r["supersedes"] or "", status=r["status"],
        )


def _split_terms(q: str) -> list[str]:
    raw = q.replace("？", " ").replace("，", " ").replace("。", " ").replace("?", " ")
    parts = [p for p in raw.split() if len(p) >= 2]
    return parts or ([q] if len(q) >= 2 else [])


_STOP_BIGRAMS = {"的是", "了很", "我们", "你们", "他们", "一下", "这个", "那个"}
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")


def _search_terms(q: str, max_terms: int = 12) -> list[str]:
    """把查询切成可 LIKE 的词：整段留一份，中文段再补相邻二字组合。"""
    terms: list[str] = []
    for part in _split_terms(q):
        p = part.strip()
        if not p:
            continue
        terms.append(p)
        for run in _CJK_RUN.findall(p):
            if len(run) <= 2:
                continue
            for i in range(len(run) - 1):
                bg = run[i:i + 2]
                if bg not in _STOP_BIGRAMS:
                    terms.append(bg)
    seen: set[str] = set()
    out: list[str] = []
    for t in terms:
        if t not in seen:
            seen.add(t)
            out.append(t)
        if len(out) >= max_terms:
            break
    return out


def _recency_factor(created_at: str, half_life_days: float = 30.0) -> float:
    try:
        born = datetime.fromisoformat(created_at)
    except ValueError:
        return 1.0
    days = max((datetime.now() - born).total_seconds() / 86400.0, 0.0)
    return 0.5 ** (days / half_life_days)

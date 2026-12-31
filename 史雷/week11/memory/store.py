"""
记忆数据库：会话、消息、条目的**派生视图**。

分工先说清楚，避免和 md_store 打架：
  - `outputs/memory/entries.md` 是真相源（追加式流水账）；
  - 这个 SQLite 是重放它得到的物化视图，多了状态（active/superseded）与检索能力。
  所以 `rebuild()` 随时能把库整个推平重建，不会丢任何记忆。

为什么全文检索用 LIKE + Python 打分，而不是 FTS5（实测踩过）：
  · FTS5 的 trigram 分词器要求**查询至少 3 个字**，「万元」「太极」这种两字词直接搜不到；
  · unicode61 不切中文，整段中文会变成一个 token，等于搜不了；
  · 真要上 FTS5 得先接 jieba 分词，多一个依赖、多一层错。
  条目量级是几十到几百条，LIKE 全表扫 + Python 打分又快又准——**先看规模，再选技术**，
  和「不上向量库」是同一个判断。
"""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime
from pathlib import Path

from memory import md_store
from memory.schemas import (
    STATUS_ACTIVE,
    STATUS_EXPIRED,
    STATUS_SUPERSEDED,
    MemoryEntry,
    now_iso,
)

# 类型权重：注入预算有限时，先带「必须遵守」的偏好，再带决定，最后才是事实与任务。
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


class MemoryStore:
    def __init__(self, db_path: Path | None = None, md_path: Path | None = None):
        root = Path(__file__).resolve().parent.parent
        self.db_path = Path(db_path) if db_path else root / "outputs" / "memory" / "memory.db"
        self.md_path = Path(md_path) if md_path else md_store.path_for(root)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        md_store.ensure_file(self.md_path)
        self._init_db()

    # ── 连接与建表 ──────────────────────────────────────────────────────────
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA)
            # 老库补列：schema 会演进，但库已经落盘了。`CREATE TABLE IF NOT EXISTS`
            # 对已存在的表什么都不做，新加的列不会自己出现，所以这里显式补。
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(messages)")}
            if "tool_name" not in cols:
                conn.execute("ALTER TABLE messages ADD COLUMN tool_name TEXT DEFAULT ''")
            if "tool_calls" not in cols:
                # 工具调用**参数**单独一列：function calling 里 assistant 的正文通常是空的，
                # 参数全在 tool_calls 里。只存正文的话，历史里就只剩「调了哪个工具」，
                # 看不到「传了什么参数」——那不是完整轨迹。
                conn.execute("ALTER TABLE messages ADD COLUMN tool_calls TEXT DEFAULT ''")

    # ── 会话与消息（短期记忆的落盘）────────────────────────────────────────
    def new_session(self, title: str = "") -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO sessions (started_at, title) VALUES (?, ?)",
                (now_iso(), title),
            )
            return int(cur.lastrowid)

    def close_session(self, session_id: int) -> None:
        """记下会话的结束时间。开新会话时由服务调用——
        不记的话，「会话」列表里每一段的结束时间永远是空的。"""
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET ended_at=? WHERE id=?", (now_iso(), session_id)
            )

    def mark_flushed(self, session_id: int) -> None:
        """记下这个会话的对话已经提炼过长期记忆（同一段对话不必提炼第二次）。"""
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
                "SELECT id, role, content, tokens, tool_name, tool_calls, created_at FROM messages"
                " WHERE session_id=? ORDER BY id",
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
                "SELECT COALESCE(SUM(length(content)), 0) AS n FROM messages").fetchone()["n"]
        return {"sessions": int(sess), "messages": int(msg), "chars": int(chars)}

    def search_messages(self, query: str, limit: int = 10,
                        session_id: int | None = None) -> list[dict]:
        """在历史消息里按词匹配（LIKE + Python 打分），不走向量、不建 FTS。

        为什么不用 FTS5：和 read.py 里同一个理由——`trigram` 要求查询 ≥3 字，
        「万元」「太极」这种两字词直接 0 命中；`unicode61` 不切中文。条目量级下
        LIKE 全表扫 + 打分又快又准。

        为什么不用整句子串匹配：中文自然问句没有空格，整句当一个词去 LIKE 几乎永不命中
        （这条在记忆检索上已经踩过）。所以这里把长中文串切成**相邻二字组合**再匹配，
        仍然是最简单的 SQL LIKE，不引分词库。
        """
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

        # 打分：命中的**不同词数**越多越相关。必须是「命中几个」而不是「命中全部」——
        # 切了二字组合之后，要求全部命中等于要求整句原文照抄，一条也搜不到。
        # 词多时要求至少 2 个：单个二字组合（「科技」）会把半个库都捞上来。
        min_hits = 2 if len(terms) >= 3 else 1
        scored = []
        for r in rows:
            content = r["content"] or ""
            hits = sum(1 for t in terms if t in content)
            if hits < min_hits:
                continue
            # 工具原文动辄上万字，天然更容易撞词，轻微降权免得它总排第一
            weight = 1.0 if r["role"] != "tool" else 0.85
            scored.append((hits * weight, r))
        scored.sort(key=lambda x: (-x[0], -x[1]["id"]))
        return [r for _, r in scored[:limit]]

    def clear_sessions(self) -> dict:
        """清空会话与消息，**不动记忆条目**。

        两个抽屉各清各的是有意的：会话是可重建的「原始历史」（删了就是不想让 agent 再翻），
        记忆条目是策展过的结论。把两者合成一个「清空」按钮，按一次就全没了，课上演示分不清。
        """
        with self._connect() as conn:
            msg = conn.execute("SELECT COUNT(*) AS n FROM messages").fetchone()["n"]
            sess = conn.execute("SELECT COUNT(*) AS n FROM sessions").fetchone()["n"]
            conn.execute("DELETE FROM messages")
            conn.execute("DELETE FROM sessions")
            conn.execute("DELETE FROM sqlite_sequence WHERE name IN ('messages','sessions')")
        return {"sessions": int(sess), "messages": int(msg)}

    # ── 条目写入（md 先落，库后跟）─────────────────────────────────────────
    def add_entry(self, e: MemoryEntry) -> MemoryEntry:
        """写一条记忆：先算冲突 → 追加 md → 落库并置旧条目 superseded。

        顺序不能反：md 是真相源，先写它；库写失败还能靠 rebuild() 补回来。
        反过来的话，进程在两步之间挂掉，库里就有一条 md 里没有的记忆——不可重建。

        `supersedes` 必须在写 md **之前**算好，否则文件里留下一条「不知道取代了谁」的记录，
        重放时就还原不出这条链。
        """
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
        """显式遗忘：不删行，置 expired。删了就没法回答「它为什么记过这个」。"""
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE entries SET status=? WHERE key=? AND status=?",
                (STATUS_EXPIRED, key, STATUS_ACTIVE),
            )
            return cur.rowcount

    def clear(self) -> int:
        """清空**全部**条目（连同真相源）。返回清掉多少行。

        和 forget 的区别要说清：forget 是「这条不算数了」，行还在、能追历史；
        clear 是「这台机器上的记忆归零」，md 与库一起清。演示前重置、或用户要求
        「把我的记忆全删掉」时才用——这是不可撤销的动作，界面上必须二次确认。
        """
        with self._connect() as conn:
            n = conn.execute("SELECT COUNT(*) AS c FROM entries").fetchone()["c"]
            conn.execute("DELETE FROM entries")
        # 顺序不能反：先清库再清 md 也能恢复一致（rebuild 会从 md 重放成空），
        # 但中间那一瞬库里是空的、文件里还有，任何并发读都会看到不一致。
        md_store.reset(self.md_path)
        return int(n)

    # ── 读取 ────────────────────────────────────────────────────────────────
    def active_entries(self, scope: str | None = None) -> list[MemoryEntry]:
        sql = "SELECT * FROM entries WHERE status=?"
        args: list = [STATUS_ACTIVE]
        if scope:
            # scope 命中规则：global 永远带；公司级条目在公司查询时带；年份级更窄
            sql += " AND (scope='global' OR scope LIKE ?)"
            args.append(f"{scope}%")
        with self._connect() as conn:
            rows = conn.execute(sql + " ORDER BY id", args).fetchall()
        return [self._row_to_entry(r) for r in rows]

    def search(self, query: str, scope: str | None = None, limit: int = 8) -> list[tuple[MemoryEntry, float]]:
        """关键词召回 + 打分。分数 = 命中分 × 时效衰减 × 类型权重。

        为什么时效要乘而不是加：一条三年前的偏好，再相关也可能已经变了；
        乘一个衰减因子能让它在排序里自然下沉，而不是被硬性排除——排除会漏，下沉只是靠后。
        """
        q = (query or "").strip()
        # 用与 session_search 同一套切词（_search_terms）：先把中文长句切成相邻二字组合。
        # 之前这里用的是 _split_terms（只按空格和标点切），结果是「萤石网络2024年营业收入
        # 是多少」整句当成一个词，在任何条目里都找不到 → 命中条目永远是 0，注入块里
        # 只剩无条件带的偏好。这是同一个坑踩了第二次：**中文自然问句没有空格**。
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
        """从 md 日志重放，重建整张表。返回条目数。

        重放规则只有一条：**按文件顺序，同 key 的后者把前者置 superseded**。
        这样「当前有效」完全由日志决定，库只是算出来的结果。
        """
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

    # ── 工具 ────────────────────────────────────────────────────────────────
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
    """把查询切成关键词：先按空白与标点切，再把连续英文数字单独留一份。

    不做真正的分词（那要 jieba）：投研问题里「太极」「万元」这类两字词直接做子串匹配
    就已经够准，切太细反而把「毛利率」切成「毛利」「利率」两个噪音。
    """
    raw = q.replace("？", " ").replace("，", " ").replace("。", " ").replace("?", " ")
    parts = [p for p in raw.split() if len(p) >= 2]
    return parts or ([q] if len(q) >= 2 else [])


# 中文串切二字组合时，这些高频虚词组合没有区分度，反而会把整库都匹配出来
_STOP_BIGRAMS = {"的是", "了很", "我们", "你们", "他们", "一下", "这个", "那个"}

# 把一段文字里的连续中文切出来单独处理：中英数字混写的问句
# （「萤石网络2024年营业收入」）以前会整段跳过、不切二字组合，导致一条都命中不了。
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")


def _search_terms(q: str, max_terms: int = 12) -> list[str]:
    """把查询切成可 LIKE 的词：整段留一份，中文再补相邻二字组合。

    整句直接 LIKE 是行不通的——中文自然问句没有空格，整句就是一个词，
    几乎不可能出现在原文里。切二字组合仍然只是字符串匹配，不需要分词库，
    代价是召回变宽，靠打分（命中的不同词数）把噪音压下去。

    **中文与数字混写也要切**（「萤石网络2024年营业收入」）：早期版本遇到含数字的
    片段就整段保留、不切二字组合，结果这类最典型的投研问句一条都命中不了——
    中文片段里真正有区分度的「萤石」「网络」全被吞掉。所以这里按中英文分段处理：
    整段保留一份，中文段（>2 字）切相邻二字组合，英文数字段整段保留。
    """
    terms: list[str] = []
    for part in _split_terms(q):
        p = part.strip()
        if not p:
            continue
        terms.append(p)                                     # 整段也留一份，命中它说明非常相关
        for run in _CJK_RUN.findall(p):
            if len(run) <= 2:                               # 两字词本身就是一个词，别再拆
                continue
            for i in range(len(run) - 1):
                bg = run[i:i + 2]
                if bg not in _STOP_BIGRAMS:
                    terms.append(bg)
    # 去重保序，并限制个数：LIKE 的个数直接决定 SQL 长度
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
    """半衰期 30 天的时效衰减：越旧的条目排序越靠后，但不会被直接丢弃。"""
    try:
        born = datetime.fromisoformat(created_at)
    except ValueError:
        return 1.0
    days = max((datetime.now() - born).total_seconds() / 86400.0, 0.0)
    return 0.5 ** (days / half_life_days)

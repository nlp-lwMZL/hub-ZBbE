"""
Web 服务：**上下文窗口观察台**。

这一版的主题换了：不再展示检索的中间结果（改写/召回/RRF/图谱边都是工具背后的事），
整页只回答一个问题——**这一轮到底把什么放进了窗口，占了多少，什么时候被压掉。**

  页面与会话
    GET  /                        演示页面（单文件，离线可用）
    GET  /health                  就绪状态：计数口径、会话数、记忆条数
    GET  /meta                    工具清单与各自 token、技能索引 token、示例问题、默认参数
    POST /session                 开一个会话（预算、压缩策略、记忆/技能开关）
    POST /session/config          改会话参数，下一轮生效
    POST /session/close           结束会话：把这段对话完整写入（可同时提炼成长期记忆），再清掉它的上下文
    POST /turn                    提一个问题，SSE 推每次组装、工具调用、最终回答
    POST /recall                  按句柄取回外置的工具原文（页面上点句柄时调用）
  记忆（跨会话）
    GET  /memory                  当前有效的条目 + 写入记录
    POST /memory/clear            清空全部记忆（不可撤销）
    POST /memory/seed             播种示例条目
    POST /flush                   把当前会话提炼成记忆条目
  技能与历史会话
    GET  /skills                  技能索引与正文的 token 账（渐进式披露的两种付钱方式）
    GET  /sessions                历史会话列表与统计
    GET  /sessions/{id}/messages  某个会话的逐条消息
    POST /sessions/search         检索历史消息
    POST /sessions/clear          清空历史会话（不动记忆条目）

为什么会话要存在服务端：
  跨轮的历史里有 tool_calls / tool_call_id，缺了这两个字段下一次请求会被判 400。
  所以历史必须原样留在进程里（Session.turns），不能靠前端来回传。

启动：
  uvicorn service.app:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from common.paths import load_tokenizer, tokenizer_dir
from harness.context import STRATEGIES, ContextManager, ResultStore, TokenCounter
from memory import seed_demo
from memory.read import recall as mem_recall
from memory.store import MemoryStore
from skills import registry as skill_registry
from tools import registry
from tools import recall_tools

STATIC_DIR = Path(__file__).parent / "static"
ROOT = Path(__file__).resolve().parent.parent

# tokenizer 优先用真的：页面上的数字要能和文档、评测里的一致。
# 怎么找到它见 common/paths.py（会逐级向上找 pretrain_models/）；拿不到就退回字数估算，
# 并在 /meta 里标明 exact=False——宁可说"这是估算"，也不要把两种口径混着讲。
TOKENIZER_DIR = tokenizer_dir()

DEFAULT_BUDGET = 64_000
DEFAULT_STRATEGY = "none"
# 压缩的起始水位 = (预算 - RESERVE) × THRESHOLD。页面上的阈值线必须按同一个式子画，
# 所以这两个数通过 /meta 交给前端——前后端各写一份，迟早会漂。
RESERVE = 4_000
THRESHOLD = 0.80


def _load_counter() -> TokenCounter:
    return TokenCounter(load_tokenizer())


def _summarizer(text: str) -> str:
    """摘要策略用的压缩器。

    只在选定「摘要」时才接上：它每压一次要多一次模型调用，既慢又花钱，
    而另外几种策略一次都不调。摘要失败不抛异常——压缩本身不该把整轮对话带崩，
    摘出来是空串时，harness/context.py 的摘要分支会用「（摘要为空）」占位。
    """
    from common import llm_client
    msg, _ = llm_client.chat([
        {"role": "system", "content": "把下面的对话压缩成 300 字以内的任务进度摘要，"
                                      "保留已查到的关键数字与结论，不要评论，不要补充。"},
        {"role": "user", "content": text[:20000]},
    ])
    return (msg.content or "").strip() or "（摘要为空）"


COUNTER = _load_counter()

# 记忆库只有一份：它是跨会话的，不属于某个会话。
MEMORY_STORE = MemoryStore()

# 「用户清空过」的标记：清空之后重启服务不该自己把示例条目长回来。
# 想恢复演示数据就点「播种示例条目」（它会把标记删掉）。
CLEARED_MARK = MEMORY_STORE.db_path.parent / ".cleared"

_seeded = 0
if not CLEARED_MARK.exists():
    _seeded = seed_demo.ensure_demo_entries(MEMORY_STORE)
if _seeded:
    print(f"记忆库为空，已播种 {_seeded} 条示例条目")


def _check_memory_store() -> None:
    """md 是真相源、库是派生视图：两者条数不一致就提示。

    只删了其中一个文件时最容易踩：md 没了、库还在，`rebuild()` 会把库清空，
    反过来库没了、md 还在，则要跑一次 rebuild 才恢复。提示一句比事后对账便宜。
    """
    try:
        from memory import md_store
        md_n = len(md_store.load(MEMORY_STORE.md_path))
        db_n = MEMORY_STORE.stats()["total"]
        if md_n != db_n:
            print(f"[warn] 记忆日志 {md_n} 条 / 库 {db_n} 条不一致："
                  f"md 是真相源，可用 MemoryStore.rebuild() 重建视图")
    except Exception as e:                       # 自检失败不该挡住服务启动
        print(f"[warn] 记忆库自检失败：{type(e).__name__}: {e}")


_check_memory_store()


# ---------------------------------------------------------------- 会话

@dataclass
class Session:
    """一次会话：历史 + 外置结果的存放处 + 本轮参数。

    `results` 必须跟着会话走：外置句柄只在同一次会话里有效，
    换会话就取不回来——这一点课上要说清，否则学生会以为句柄是全局的。
    """

    id: str
    turns: list = field(default_factory=list)      # list[Turn]，带 tool_calls 的原消息
    results: ResultStore = field(default_factory=ResultStore)
    budget: int = DEFAULT_BUDGET
    strategy: str = DEFAULT_STRATEGY
    memory: bool = True
    skills: bool = True
    skills_body: bool = False
    turns_done: int = 0
    busy: bool = False
    # turns 里已经写进会话记录的前缀长度。每轮结束写一次，结束会话时再补一次，
    # 两处都从 persisted 往后写，就不会把同一条消息写两遍。
    persisted: int = 0
    # 落盘用的会话 id（memory.db 的 sessions 表）。和 HTTP 的 `id` 不是一回事：
    # 前者要给 session_search 按时间顺序查，后者只是这次页面的句柄。
    db_session_id: int | None = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


SESSIONS: dict[str, Session] = {}
SESSIONS_LOCK = threading.Lock()


def _get_session(sid: str) -> Session:
    sess = SESSIONS.get(sid)
    if sess is None:
        raise HTTPException(status_code=404, detail=f"会话 {sid} 不存在或已过期")
    return sess


# ---------------------------------------------------------------- 应用

app = FastAPI(title="八斗投研工作台 · 上下文窗口观察台")


class SessionReq(BaseModel):
    budget: int = DEFAULT_BUDGET
    strategy: str = DEFAULT_STRATEGY
    memory: bool = True
    skills: bool = True
    skills_body: bool = False


class TurnReq(BaseModel):
    session_id: str
    question: str
    max_steps: int = 8


class RecallReq(BaseModel):
    session_id: str
    handle: str


class FlushReq(BaseModel):
    session_id: str


class ConfigReq(BaseModel):
    session_id: str
    budget: int | None = None
    strategy: str | None = None
    memory: bool | None = None
    skills: bool | None = None
    skills_body: bool | None = None


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {
        "ok": True,
        "exact_counter": COUNTER.exact,
        "sessions": len(SESSIONS),
        "memory_entries": len(MEMORY_STORE.active_entries()),
    }


@app.get("/meta")
def meta():
    tools = []
    for t in registry.get_specs():
        props = t["params"] or {}
        tools.append({
            "name": t["name"],
            "description": t["description"],
            # 参数也带上：页面上要能看出「工具描述写到什么粒度」，
            # 只看总数看不出「哪个参数在替模型做路由」。
            "params": [
                {
                    "name": name,
                    "type": spec.get("type", ""),
                    "enum": spec.get("enum") or [],
                    "description": spec.get("description", ""),
                }
                for name, spec in props.items()
            ],
            "required": t["required"],
            "tokens": COUNTER.count_json({"name": t["name"], "description": t["description"],
                                          "parameters": {"properties": props,
                                                         "required": t["required"]}}),
        })
    return {
        "tools": tools,
        "tool_schema_tokens": COUNTER.count_json(registry.get_python_schema()),
        "tool_schema_tokens_lean": COUNTER.count_json(registry.get_specs()),
        "skills_index_tokens": COUNTER.count(skill_registry.index_block()),
        "defaults": {"budget": DEFAULT_BUDGET, "strategy": DEFAULT_STRATEGY,
                     "reserve": RESERVE, "threshold": THRESHOLD},
        "strategies": list(STRATEGIES),
        "exact_counter": COUNTER.exact,
        "tokenizer": _rel(TOKENIZER_DIR) if COUNTER.exact else "",
        "examples": [
            {"q": "把中电科系这五家（太极股份、海康威视、国睿科技、四创电子、萤石网络）"
                  "2024 年报的「管理层讨论与分析」各读一遍，每家提炼两条经营主线",
             "note": "5 次整节通读，一条就 6~8k tokens"},
            {"q": "再把五家 2024 年报的「重要事项」各读一遍，重点看担保、诉讼和关联交易",
             "note": "接上一轮，窗口在这一轮撞线"},
            {"q": "再用两列表格对比这五家 2024 年的营业收入，金额用万元",
             "note": "偏好类记忆在这题生效：万元 / 两列表格"},
            {"q": "这五家里谁的研发投入占营收比例最高？",
             "note": "轻量单点题：只走检索，窗口不涨"},
        ],
    }


@app.post("/session")
def new_session(req: SessionReq):
    if req.strategy not in STRATEGIES:
        raise HTTPException(status_code=400, detail=f"未知策略 {req.strategy}")
    if req.budget < 2_000:
        raise HTTPException(status_code=400, detail="预算太小，至少要 2000")
    sess = Session(
        id=uuid.uuid4().hex[:8],
        budget=req.budget,
        strategy=req.strategy,
        memory=req.memory,
        skills=req.skills,
        skills_body=req.skills_body,
    )
    with SESSIONS_LOCK:
        SESSIONS[sess.id] = sess
    return {"session_id": sess.id, "budget": sess.budget, "strategy": sess.strategy,
            "memory": sess.memory, "skills": sess.skills, "skills_body": sess.skills_body}


@app.post("/session/config")
def update_session_config(req: ConfigReq):
    """改会话参数（预算 / 策略 / 记忆 / 技能），**下一轮就生效，不丢历史**。

    为什么需要它：预算与策略是每轮组装时读的（`worker` 里现建 `ContextManager`），
    所以不必重建会话。以前只有「新会话」能改，而新会话会把页面上的轨迹清掉——
    于是「我只想换 32k 看看」变成「把刚才那轮弄丢了」，这是不合理的。
    """
    sess = _get_session(req.session_id)
    if req.budget is not None:
        if req.budget < 2_000:
            raise HTTPException(status_code=400, detail="预算太小，至少要 2000")
        sess.budget = int(req.budget)
    if req.strategy is not None:
        if req.strategy not in STRATEGIES:
            raise HTTPException(status_code=400, detail=f"未知策略 {req.strategy}")
        sess.strategy = req.strategy
    if req.memory is not None:
        sess.memory = bool(req.memory)
    if req.skills is not None:
        sess.skills = bool(req.skills)
    if req.skills_body is not None:
        sess.skills_body = bool(req.skills_body)
    return {"session_id": sess.id, "budget": sess.budget, "strategy": sess.strategy,
            "memory": sess.memory, "skills": sess.skills, "skills_body": sess.skills_body,
            "applies_to": "下一轮"}


@app.get("/memory")
def memory_panel():
    """记忆库：当前有效的条目 + 最近的写入记录。

    只列 active：superseded 的旧值不是「参考信息」，是陷阱——页面上一旦把新旧值并排摆，
    看的人就会以为两个都可以用。旧值只在审计日志里出现。
    """
    entries = [
        {
            "id": e.id, "kind": e.kind, "key": e.key, "text": e.text,
            "scope": e.scope, "source": e.source, "confidence": e.confidence,
            "created_at": e.created_at, "status": e.status,
            "brief_tokens": COUNTER.count("- " + e.brief()),
        }
        for e in MEMORY_STORE.active_entries()
    ]
    return {
        "entries": entries,
        "stats": MEMORY_STORE.stats(),
        "tokens_total": sum(e["brief_tokens"] for e in entries),
        "budget": 800,
        "audit": _read_audit(limit=40),
        "md_path": _rel(MEMORY_STORE.md_path),
    }


@app.post("/memory/clear")
def memory_clear():
    """清空全部记忆（md 与库一起清），审计日志也清。

    这是不可撤销的动作：界面上必须二次确认。它和「同 key 取代旧条目」不同——
    取代只是「旧的那条不算数了」（行还在，能追历史），clear 是「这台机器的记忆归零」。
    清完 `entries.md` 只剩表头，所以 rebuild() 也不会把条目重放回来。
    """
    n = MEMORY_STORE.clear()
    audit = MEMORY_STORE.db_path.parent / "audit.jsonl"
    if audit.exists():
        audit.write_text("", encoding="utf-8")
    # 记下「用户清空过」：否则重启服务时示例条目会自己长回来，看起来像没清干净
    CLEARED_MARK.write_text(datetime.now().isoformat(timespec="seconds"), encoding="utf-8")
    return {"ok": True, "cleared": n, "entries": len(MEMORY_STORE.active_entries())}


@app.post("/memory/seed")
def memory_seed():
    """把示例条目重新播回去（库非空时不重复播）。清空之后想恢复演示数据就点它。"""
    n = seed_demo.ensure_demo_entries(MEMORY_STORE)
    CLEARED_MARK.unlink(missing_ok=True)        # 用户主动要回示例数据，标记撤销
    return {"ok": True, "seeded": n, "entries": len(MEMORY_STORE.active_entries())}


def _read_audit(limit: int = 40) -> list[dict]:
    """读审计日志的最后 N 行。被拒的条目只在这里出现——没有它，
    「记忆里没有」就分不清是「没提取到」还是「被哪道闸拦了」。"""
    path = MEMORY_STORE.db_path.parent / "audit.jsonl"
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()[-limit:]
    out = []
    for line in reversed(lines):                # 新的在前
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


@app.post("/flush")
def flush_memory(req: FlushReq):
    """会话结束的提炼：LLM 从这段对话里提候选 → 四道闸 → 落库 / 审计。

    这是「写」这条路上唯一真调模型的环节，也是最容易出教学素材的地方：
    模型经常把 source 写成数据来源（tool:年报）而不是哪一次调用（tool:search_report），
    于是一整批候选被来源闸拦下——这正好演示「闸是活的」。
    """
    return _run_flush(_get_session(req.session_id))


def _run_flush(sess: Session) -> dict:
    """把一段对话提炼成长期记忆。页面上的「提炼记忆」按钮和结束会话时的自动提炼共用这一段。"""
    if not sess.turns:
        raise HTTPException(status_code=400, detail="这个会话还没有对话，没有可提炼的内容")

    from common import llm_client
    from memory.write import MemoryWriter

    writer = MemoryWriter(MEMORY_STORE)

    def llm_call(prompt: str) -> str:
        # 提炼是「附带动作」，必须设上限：网关抖一下就卡住整页是最糟的体验。
        msg, _ = llm_client.chat([{"role": "user", "content": prompt}], timeout=90)
        return (msg.content or "").strip()

    msgs = [{"role": t.role, "content": t.content} for t in sess.turns]
    cands = writer.extract(msgs, llm_call)

    # extract 内部吞掉模型异常（为了不让记忆环节拖垮对话），所以这里回读审计确认
    # 那次调用到底成没成：失败时返回 504，而不是「提取到 0 条」这种看不出原因的结果。
    last = _read_audit(limit=1)
    if last and last[0].get("gate") == "extract":
        raise HTTPException(status_code=504,
                            detail="提炼调用失败：" + str(last[0].get("reason", "")))

    results = writer.write(cands)

    accepted = sum(1 for r in results if r.verdict in ("accepted", "superseded"))
    if accepted and sess.db_session_id is not None:
        MEMORY_STORE.mark_flushed(sess.db_session_id)
    return {
        "candidates": len(cands),
        "results": [
            {
                "verdict": r.verdict, "gate": r.gate, "reason": r.reason,
                "kind": r.candidate.kind, "key": r.candidate.key,
                "text": r.candidate.text[:200], "source": r.candidate.source,
                "confidence": round(r.candidate.confidence, 2),
            }
            for r in results
        ],
        "accepted": accepted,
        "rejected": sum(1 for r in results if r.verdict == "rejected"),
        "entries": len(MEMORY_STORE.active_entries()),
    }


class CloseReq(BaseModel):
    session_id: str
    flush: bool = False
    wait_seconds: int = 900


@app.post("/session/close")
def close_session(req: CloseReq):
    """结束一个会话：把这段对话完整写入，然后清掉它的上下文。页面上的「写入并开新会话」调用它。

    顺序是刻意的：
      1. 等这一轮跑完——对话写到一半就结束，会话记录里就缺最后一轮；
      2. 补写还没写进会话记录的消息，并记下这个会话的结束时间；
      3. 需要的话，把整段对话提炼成长期记忆（一次模型调用，过四道闸）；
      4. 从内存里移除这个会话：它的历史、外置句柄都随之清空，上下文真正归零。

    提炼失败不影响结束会话：会话记录已经写好，新对话照常可以开始，失败原因会返回给页面。
    """
    sess = _get_session(req.session_id)
    deadline = time.time() + max(0, req.wait_seconds)
    while sess.busy and time.time() < deadline:
        time.sleep(0.2)
    if sess.busy:
        raise HTTPException(status_code=409, detail="上一轮还没跑完，请等它结束再开新会话")

    written = _persist_new(sess)
    if sess.db_session_id is not None:
        MEMORY_STORE.close_session(sess.db_session_id)

    flush, flush_error = None, ""
    if req.flush and sess.turns:
        try:
            flush = _run_flush(sess)
        except HTTPException as e:
            flush_error = str(e.detail)

    with SESSIONS_LOCK:
        SESSIONS.pop(sess.id, None)
    return {"ok": True, "session_id": sess.id, "messages": len(sess.turns),
            "written": written, "flush": flush, "flush_error": flush_error}


@app.get("/skills")
def skills_panel():
    """技能面板：索引常驻要多少钱、正文按需要多少钱，并排给出来。"""
    items = []
    for s in skill_registry.list_skills():
        items.append({
            "name": s["name"],
            "description": s["description"],
            "when_to_use": s["when_to_use"],
            "triggers": s["triggers"],
            "index_tokens": COUNTER.count(f"- {s['name']}：{s['description']}｜何时用：{s['when_to_use']}"),
            "body_tokens": COUNTER.count(s["body"]),
        })
    index = skill_registry.index_block()
    return {
        "index": index,
        "index_tokens": COUNTER.count(index),
        "items": items,
        "full_tokens": sum(i["body_tokens"] for i in items),
    }


@app.post("/recall")
def recall(req: RecallReq):
    """按句柄取回外置的原文。句柄只在开它的那次会话里有效。"""
    sess = _get_session(req.session_id)
    hit = sess.results.get(req.handle)
    if hit is None:
        return {"ok": False, "content": f"句柄 {req.handle} 不在本次会话里（换会话就取不回来）"}
    return {"ok": True, "tool": hit.get("tool", ""), "content": hit.get("content", ""),
            "tokens": COUNTER.count(hit.get("content", ""))}


def _rel(p) -> str:
    """给界面显示的路径：**相对项目根**，不写绝对路径。

    两个理由：① 交付件会被拷到 `八斗课程/weekN/` 或别人的机器上，写死 `D:\\...` 立刻失效；
    ② 页面上出现一串盘符路径，对学生也没有信息量——他们要看的是「文件在项目里的哪个位置」。
    不在项目内的（比如模型目录配到了外面）只给最后一段名字，不暴露别人机器的目录结构。
    """
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except (ValueError, OSError):
        return Path(p).name


def _write_turns(db_session_id: int, turns: list) -> int:
    """把一段消息写进 memory.db 的 messages 表，供 `session_search` 以后翻。返回写入的条数。

    存原文、不存摘要：会话历史的价值就在「当时到底怎么说的」，摘要过一遍就不可核了。
    system 跳过——那是每轮都重拼的脚手架（技能索引、记忆块），存进去只会污染检索结果，
    而且它每轮都不一样，存 N 份等于把同一段话复制 N 遍。

    一个容易漏的点（实际核对 DB 时发现的）：**assistant 的 `tool_calls` 要单独存**。
       function calling 里模型决定调工具时，
       正文往往是空的，参数全在 `tool_calls` 里。只存正文就只剩「调了哪个工具」，
       看不到「传了什么参数」——那不是完整轨迹。

    最终回答也在消息序列里：主循环收尾时会把它写进历史，所以这里不需要单独补。
    """
    n = 0
    for t in turns:
        role = getattr(t, "role", "") or ""
        if role == "system":
            continue
        content = getattr(t, "content", "") or ""
        calls = getattr(t, "tool_calls", None) or []
        if not content.strip() and not calls:
            continue
        n += 1
        MEMORY_STORE.add_message(
            db_session_id, role, content,
            tokens=COUNTER.count(content),
            tool_name=getattr(t, "tool_name", "") or "",
            # 只留 name + arguments：id 是一次性的，存了没有意义还占地方
            tool_calls=json.dumps(
                [{"name": (c.get("function") or {}).get("name", ""),
                  "arguments": (c.get("function") or {}).get("arguments", "")}
                 for c in calls], ensure_ascii=False) if calls else "",
        )
    return n



def _persist_new(sess: Session, note: str = "") -> int:
    """把会话里还没写进会话记录的消息补写进去，返回这次写入的条数。

    每轮结束时调一次；结束会话时再调一次——两处配合，才能保证
    「这段对话已经完整写入」：某一轮跑到一半出错时，已经产生的消息也不会丢。

    会话记录等有内容可写时才建：没配 Key 就点「跑一轮」时，这一轮只有一句问题、
    没有任何模型回复，不该在「会话」抽屉里留下一条空会话。
    note：这一轮如果中途停了，用它说明停在哪里。只写进会话记录，不进模型的上下文。
    """
    new = sess.turns[sess.persisted:]
    if not new:
        return 0
    if sess.db_session_id is None:
        sess.db_session_id = MEMORY_STORE.new_session(title=new[0].content[:60])
    n = _write_turns(sess.db_session_id, new)
    if note:
        MEMORY_STORE.add_message(sess.db_session_id, "assistant", note, tokens=COUNTER.count(note))
    sess.persisted = len(sess.turns)
    return n


@app.get("/sessions")
def sessions_panel(limit: int = 30):
    """会话抽屉：会话列表 + 库内统计。注意这和「记忆条目」是两份数据。"""
    return {
        "stats": MEMORY_STORE.session_stats(),
        "sessions": MEMORY_STORE.list_sessions(limit=limit),
        "db_path": _rel(MEMORY_STORE.db_path),
    }


@app.get("/sessions/{session_id}/messages")
def session_messages(session_id: int):
    return {"session_id": session_id, "messages": MEMORY_STORE.get_messages(session_id)}


class SessionSearchReq(BaseModel):
    query: str
    limit: int = 8
    session_id: int | None = None


@app.post("/sessions/search")
def sessions_search(req: SessionSearchReq):
    """页面上手动跑一次 session_search 的底层查询（和模型调工具走同一套匹配）。"""
    q = (req.query or "").strip()
    if not q:
        return {"ok": False, "reason": "query 不能为空", "hits": []}
    from memory.store import _search_terms
    from tools.session_tools import _snippet
    terms = _search_terms(q)
    hits = MEMORY_STORE.search_messages(q, limit=max(1, min(req.limit, 30)),
                                        session_id=req.session_id)
    return {
        "ok": True,
        "terms": terms,
        "stats": MEMORY_STORE.session_stats(),
        "hits": [
            {
                "session_id": h["session_id"], "session_title": h["session_title"],
                "role": h["role"], "tool_name": h["tool_name"],
                "created_at": h["created_at"],
                "content": _snippet(h["content"] or "", terms),
                "chars": len(h["content"] or ""),
            }
            for h in hits
        ],
    }


@app.post("/sessions/clear")
def sessions_clear():
    """清空会话与消息（不动记忆条目）。不可撤销，界面二次确认。"""
    return {"ok": True, **MEMORY_STORE.clear_sessions()}


@app.post("/turn")
async def turn(req: TurnReq):
    """跑一轮问答，SSE 把「每次组装 → 窗口快照 → 工具调用 → 回答」推给前端。"""
    sess = _get_session(req.session_id)
    question = (req.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="问题不能为空")
    if sess.busy:
        raise HTTPException(status_code=409, detail="这个会话上一轮还没跑完")

    from harness.react import run_agent
    from modes.function_call.runner import FunctionCallProvider

    sess.busy = True
    turn_no = sess.turns_done + 1
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def push(ev: dict) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, ev)

    def emit(ev: dict) -> None:
        """把 react 的事件转一层：补轮次号，并把 final 瘦身。

        react 的 final 里带着整条 trajectory（每条工具的完整输出），几百 KB；
        页面上只要 answer 与 usage，所以在这里截掉，别让它占着 SSE。
        """
        kind = ev.get("type")
        if kind == "final":
            traj = ev.get("trajectory") or {}
            push({"type": "final", "turn": turn_no,
                  "answer": traj.get("final_answer", ""),
                  "usage": traj.get("total_tokens", {}),
                  "steps": traj.get("step_count", 0),
                  "ms": traj.get("total_ms", 0)})
            return
        if kind == "step":
            # 工具返回的 token 数不在 Step 结构里（它只存原文），但轨迹上每个工具轮
            # 都要标「它往窗口里塞了多少」，所以在这里补一次计数。
            st = ev.get("step") or {}
            ev["obs_tokens"] = COUNTER.count(st.get("observation") or "")
        ev["turn"] = turn_no
        push(ev)

    def worker() -> None:
        started = time.perf_counter()
        try:
            cm = ContextManager(budget=sess.budget, strategy=sess.strategy,
                                reserve=RESERVE, threshold=THRESHOLD,
                                counter=COUNTER, results=sess.results,
                                summarizer=_summarizer if sess.strategy == "summary" else None)

            mem_block = ""
            mem_entries: list = []
            if sess.memory:
                # 一次召回拿两份东西：条目本身（界面上要列「这一轮注入了哪几条」）
                # 和渲染好的注入块（拼进 system 的那段文字）。
                mem_entries, mem_block = mem_recall(
                    MEMORY_STORE, question, budget=800, counter=COUNTER)

            sk_index = ""
            if sess.skills:
                sk_index = skill_registry.index_block()
                if sess.skills_body:
                    # 命中后才把正文也放进去：索引常驻、正文按需，这就是渐进式披露
                    hits = skill_registry.match(question)
                    if hits:
                        bodies = [f"【技能正文：{n}】\n{skill_registry.load(n)}" for n in hits]
                        sk_index += "\n\n" + "\n\n".join(bodies)

            push({"type": "prep", "turn": turn_no,
                  "memory_block": mem_block, "skills_index": sk_index,
                  "memory_entries": [
                       {"id": e.id, "kind": e.kind, "key": e.key, "text": e.text,
                        "source": e.source, "confidence": e.confidence,
                        "created_at": e.created_at[:10]}
                      for e in mem_entries
                  ],
                  "memory_tokens": COUNTER.count(mem_block),
                  "skills_tokens": COUNTER.count(sk_index),
                  "memory_on": sess.memory, "skills_on": sess.skills,
                  "budget": sess.budget, "strategy": sess.strategy,
                  "tools": [t["name"] for t in registry.get_specs()]})

            # 记忆工具要能拿到「这一轮是谁、问题落在第几条」：source 由环境注入，
            # 不让模型自己填——它最常见的写法是把数据来源（tool:年报）当来源，
            # 会被四道闸的第一道直接拦下。
            # 取回工具要能拿到这一轮的外置结果。两者都是「跑之前绑、跑完解绑」：
            # 不解绑，复用这个线程的下一轮就可能读到别的会话的数据。
            from tools import memory_tools
            memory_tools.bind_session(MEMORY_STORE, session_id=sess.id,
                                      turn_no=turn_no, msg_index=len(sess.turns))
            recall_tools.bind_results(sess.results)

            before = len(sess.turns)
            try:
                traj = asyncio.run(run_agent(
                    question, FunctionCallProvider(), max_steps=req.max_steps,
                    emit=emit, history=sess.turns, context=cm,
                    memory_block=mem_block, skills_index=sk_index,
                ))
            finally:
                memory_tools.unbind_session()
                recall_tools.unbind_results()

            with SESSIONS_LOCK:
                sess.turns = traj.raw_turns
            # 只写还没写过的那一段（_persist_new 按 persisted 往后写）：
            # 整段重写会把上一轮的工具结果再插一遍，session_search 里就会出现同一句话的多个副本。
            _persist_new(sess)
            sess.turns_done = turn_no
            push({"type": "summary", "turn": turn_no,
                  "steps": traj.step_count, "ms": traj.total_ms,
                  "usage": traj.total_tokens,
                  "elapsed_ms": int((time.perf_counter() - started) * 1000)})
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            if "API Key" in msg or "LLMConfigError" in msg:
                msg = "模型没配置：请先设 LLM_API_KEY（详见 USAGE_GUIDE）。页面其余部分仍可离线使用。"
            # 这一轮中途失败：模型已经产生的消息（问题之后的工具调用与返回）是真实发生过的，
            # 也要写进会话记录，并说明停在哪里。只有一句问题、没有任何回复的失败不写——
            # 那会在「会话」抽屉里留下一条空会话。
            partial = getattr(e, "partial_turns", None)
            if partial is not None and len(partial) - before > 1:
                sess.turns = list(partial)
                _persist_new(sess, note=f"【本轮未完成】{msg}")
            push({"type": "error", "turn": turn_no, "message": msg})
        finally:
            sess.busy = False
            push({"type": "end", "turn": turn_no})

    threading.Thread(target=worker, daemon=True).start()

    async def gen():
        while True:
            ev = await queue.get()
            yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
            if ev.get("type") == "end":
                break

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

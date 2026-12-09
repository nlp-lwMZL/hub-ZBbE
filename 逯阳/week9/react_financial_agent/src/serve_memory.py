"""
带会话记忆的 ReAct Agent HTTP 服务（多轮对话）

与 serve.py 的关系：
  **不动 serve.py**。那个是无状态的一问一答服务，本文件是它的多轮版本。
  两者可以同时跑（换端口即可），互不影响。

核心差异：多了「会话」这一层。
  serve.py      每次请求都从空 messages 开始，问题之间毫无关联。
  本文件         用 session_id 索引一个 ChatSession，历史累积在服务端，
                浏览器只需要拿着 session_id 反复提问。

接口：
  GET    /                        前端页面（index_memory.html）
  POST   /api/session             新建会话 -> {session_id, ...}
  GET    /api/session/{sid}       取会话历史（刷新页面后恢复用）
  POST   /api/session/{sid}/reset 清空历史，保留会话
  DELETE /api/session/{sid}       删除会话
  GET    /api/sessions            列出当前所有会话
  POST   /api/chat                SSE 流式问答
  GET    /health                  健康检查

启动：
  cd src
  python -m uvicorn serve_memory:app --host 127.0.0.1 --port 8001
  # 然后打开 http://127.0.0.1:8001

并发与生命周期（这几点 serve.py 里没有，是新增的复杂度）：
  1. ChatSession.ask() 是同步阻塞的，放线程池跑。**同一个会话不能被两个请求
     同时 ask**，否则 messages 会被两个线程同时改，历史直接错乱。
     所以每个会话配一把 asyncio.Lock，请求进来先拿锁。
  2. 会话存在进程内存里，重启即丢。超过 ttl_hours 没活动的会话会被回收，
     避免长期运行时字典无限增长。
  3. on_step 回调是在**工作线程**里触发的，往 asyncio.Queue 投递必须走
     loop.call_soon_threadsafe —— 直接 put_nowait 不是线程安全的。
"""

import os
import sys
import json
import time
import uuid
import logging
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path(__file__).parent))

# 和 react_fc_memory 一样：项目没有 .env，缺 key 时从同级项目借
if not os.getenv("DEEPSEEK_API_KEY"):
    _SHARED_ENV = r"D:\project\序列标注项目\.env"
    if os.path.exists(_SHARED_ENV):
        try:
            from dotenv import load_dotenv
            load_dotenv(_SHARED_ENV)
        except ImportError:
            pass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

HTML_PATH = Path(__file__).parent.parent / "index_memory.html"

# ── 会话仓库 ──────────────────────────────────────────────────────────────────
# {sid: {"session": ChatSession, "lock": asyncio.Lock, "created": ts, "last": ts}}
_SESSIONS: dict[str, dict] = {}

TTL_HOURS = 2.0
MAX_SESSIONS = 200


def _gc_sessions() -> None:
    """回收长期无活动的会话，并兜住会话数量上限。"""
    now = time.time()
    dead = [sid for sid, e in _SESSIONS.items()
            if now - e["last"] > TTL_HOURS * 3600]
    for sid in dead:
        _SESSIONS.pop(sid, None)
    if dead:
        logger.info("回收 %d 个过期会话", len(dead))

    # 还超限就按最后活动时间淘汰最旧的
    if len(_SESSIONS) > MAX_SESSIONS:
        ordered = sorted(_SESSIONS.items(), key=lambda kv: kv[1]["last"])
        for sid, _ in ordered[: len(_SESSIONS) - MAX_SESSIONS]:
            _SESSIONS.pop(sid, None)


def _get_entry(sid: str) -> dict:
    entry = _SESSIONS.get(sid)
    if entry is None:
        raise HTTPException(status_code=404,
                            detail=f"会话 {sid} 不存在（服务重启或已过期，请新建会话）")
    entry["last"] = time.time()
    return entry


# ── 启动预加载 ────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("预加载 FAISS 索引和本地 bge 模型...")
    from tools import _load_rag, _get_embed_model
    await asyncio.to_thread(_load_rag)
    await asyncio.to_thread(_get_embed_model)   # 约 20 秒，否则首个请求会卡住
    logger.info("预加载完成，服务就绪")
    yield
    _SESSIONS.clear()


app = FastAPI(title="ReAct Financial Agent · 多轮记忆版", lifespan=lifespan)


# ── 请求模型 ──────────────────────────────────────────────────────────────────
class NewSessionRequest(BaseModel):
    memory: str = Field(default="summary", description="full / summary / answer")
    obs_max_chars: int = Field(default=400, ge=100, le=20000)
    max_history_turns: int = Field(default=8, ge=1, le=50)
    max_steps: int = Field(default=10, ge=1, le=20)


class ChatRequest(BaseModel):
    session_id: str
    question: str


# ── SSE ───────────────────────────────────────────────────────────────────────
def _sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def _turn_payload(rec: dict, session) -> dict:
    """把一轮结果精简后发给前端（完整 steps 里有超长 observation，不发）。"""
    return {
        "turn":      rec["turn"],
        "question":  rec["question"],
        "answer":    rec["answer"],
        "rounds":    rec["rounds"],
        "tool_calls": [
            {"name": tc["name"], "args": tc["args"],
             "observation": tc["observation"][:600],
             "elapsed_s": tc["elapsed_s"]}
            for tc in rec["tool_calls"]
        ],
        "usage":     rec["usage"],
        "elapsed_s": rec["elapsed_s"],
        "context_chars": session.context_chars(),
        "total_usage":   session.total_usage,
        "n_messages":    len(session.messages),
    }


async def _stream_chat(sid: str, question: str):
    entry = _get_entry(sid)
    session = entry["session"]

    queue: asyncio.Queue = asyncio.Queue()
    _SENTINEL = object()
    loop = asyncio.get_running_loop()

    def _put(item) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, item)

    def _on_step(step: dict) -> None:
        # 在工作线程里被调用，只能通过 call_soon_threadsafe 交给事件循环
        _put(step)

    def _worker() -> None:
        try:
            rec = session.ask(question, on_step=_on_step)
            _put({"type": "result", "data": _turn_payload(rec, session)})
        except Exception as e:                       # noqa: BLE001 — 要报给前端
            logger.exception("ask 失败")
            _put({"type": "error", "error": f"{type(e).__name__}: {e}"})
        finally:
            _put(_SENTINEL)

    yield _sse({"type": "start", "session_id": sid, "question": question,
                "turn": len(session.turns) + 1})

    # 同一会话串行化：拿不到锁说明上一条还在跑
    lock: asyncio.Lock = entry["lock"]
    if lock.locked():
        yield _sse({"type": "error",
                    "error": "该会话上一条提问还在处理中，请等它结束再问"})
        yield _sse({"type": "done"})
        return

    async with lock:
        task = loop.run_in_executor(None, _worker)
        while True:
            item = await queue.get()
            if item is _SENTINEL:
                break
            yield _sse(item)
        try:
            await task
        except Exception as e:                       # noqa: BLE001
            yield _sse({"type": "error", "error": f"{type(e).__name__}: {e}"})

    yield _sse({"type": "done"})


# ── 路由 ──────────────────────────────────────────────────────────────────────
@app.post("/api/session")
async def create_session(req: NewSessionRequest):
    from react_fc_memory import ChatSession

    _gc_sessions()

    if req.memory not in ("full", "summary", "answer"):
        raise HTTPException(status_code=400, detail="memory 只能是 full / summary / answer")

    sid = uuid.uuid4().hex[:12]
    now = time.time()
    _SESSIONS[sid] = {
        "session": ChatSession(
            memory=req.memory,
            obs_max_chars=req.obs_max_chars,
            max_history_turns=req.max_history_turns,
            max_steps=req.max_steps,
        ),
        "lock": asyncio.Lock(),
        "created": now,
        "last": now,
    }
    logger.info("新建会话 %s (memory=%s)", sid, req.memory)
    return {
        "session_id": sid,
        "memory": req.memory,
        "obs_max_chars": req.obs_max_chars,
        "max_history_turns": req.max_history_turns,
    }


@app.get("/api/session/{sid}")
async def get_session(sid: str):
    entry = _get_entry(sid)
    s = entry["session"]
    return {
        "session_id": sid,
        "memory": s.memory,
        "turns": [
            {
                "turn": r["turn"], "question": r["question"], "answer": r["answer"],
                "rounds": r["rounds"],
                "tool_calls": [{"name": tc["name"], "args": tc["args"],
                                "observation": tc["observation"][:600]}
                               for tc in r["tool_calls"]],
                "usage": r["usage"], "elapsed_s": r["elapsed_s"],
                "time": r["time"],
            }
            for r in s.turns
        ],
        "n_messages": len(s.messages),
        "context_chars": s.context_chars(),
        "total_usage": s.total_usage,
    }


@app.post("/api/session/{sid}/reset")
async def reset_session(sid: str):
    entry = _get_entry(sid)
    if entry["lock"].locked():
        raise HTTPException(status_code=409, detail="该会话正在处理提问，稍后再重置")
    entry["session"].reset()
    return {"ok": True, "session_id": sid}


@app.delete("/api/session/{sid}")
async def delete_session(sid: str):
    _get_entry(sid)
    _SESSIONS.pop(sid, None)
    return {"ok": True}


@app.get("/api/sessions")
async def list_sessions():
    _gc_sessions()
    return {
        "count": len(_SESSIONS),
        "sessions": [
            {
                "session_id": sid,
                "memory": e["session"].memory,
                "turns": len(e["session"].turns),
                "context_chars": e["session"].context_chars(),
                "idle_s": round(time.time() - e["last"], 1),
            }
            for sid, e in _SESSIONS.items()
        ],
    }


@app.post("/api/chat")
async def chat(req: ChatRequest):
    _get_entry(req.session_id)          # 先校验，不存在直接 404 而不是流里报错
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")
    return StreamingResponse(
        _stream_chat(req.session_id, req.question),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/health")
async def health():
    from llm_client import MODEL
    return {"status": "ok", "model": MODEL, "sessions": len(_SESSIONS)}


@app.get("/")
async def root():
    if HTML_PATH.exists():
        return HTMLResponse(HTML_PATH.read_text(encoding="utf-8"))
    return HTMLResponse("<h2>index_memory.html not found</h2>", status_code=500)

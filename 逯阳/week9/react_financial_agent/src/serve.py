"""
FastAPI HTTP 服务，提供流式 SSE 接口给 Web UI

接口：
  POST /query/manual  - 手写版 ReAct，流式返回每步
  POST /query/fc      - Function Calling 版，流式返回每步
  GET  /health        - 健康检查

使用方式：
  uvicorn serve:app --host 0.0.0.0 --port 8000
"""

import os
import sys
import json
import logging
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path(__file__).parent))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ── 预加载 FAISS（启动时执行一次）────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("预加载 FAISS 索引和 Embedding 模型...")
    from tools import _load_rag, _get_embed_model
    await asyncio.to_thread(_load_rag)
    # 模型加载约 20 秒（首次调用才加载的话，第一个请求会卡这么久）
    await asyncio.to_thread(_get_embed_model)
    logger.info("预加载完成，服务就绪")
    yield


app = FastAPI(title="ReAct Financial Agent", lifespan=lifespan)


# ── 请求/响应模型 ─────────────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    question:  str
    max_steps: int = 10


# ── SSE 流式生成器 ────────────────────────────────────────────────────────────
def _sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _stream_react(question: str, max_steps: int, mode: str):
    """
    同步生成器（react_run）在独立线程中逐步执行，
    每产出一步通过 asyncio.Queue 传递给异步 SSE 生成器，
    实现真正的边思考边推送。

    两个容易踩的点：
      1. asyncio.Queue 不是线程安全的，不能在工作线程里直接 put_nowait。
         必须用 loop.call_soon_threadsafe 把投递动作交回事件循环线程。
      2. run_in_executor 返回的 Future 必须保留并 await。原先是直接丢弃，
         工作线程里的异常被存在 Future 里没人取，前端只会看到流莫名结束
         （或者刷一条 "Future exception was never retrieved" 警告）。
    """
    if mode == "manual":
        from react_manual import run as react_run
    else:
        from react_function_calling import run as react_run

    queue: asyncio.Queue = asyncio.Queue()
    _SENTINEL = object()

    yield _sse({"type": "start", "question": question, "mode": mode})

    loop = asyncio.get_running_loop()

    def _put(item) -> None:
        """从工作线程安全地把一条消息交给事件循环。"""
        loop.call_soon_threadsafe(queue.put_nowait, item)

    def _worker() -> None:
        try:
            for step_data in react_run(question, max_steps=max_steps):
                _put(step_data)
        except Exception as e:                      # noqa: BLE001 — 要报给前端，不能吞
            _put({"type": "error", "error": f"{type(e).__name__}: {e}"})
        finally:
            _put(_SENTINEL)

    task = loop.run_in_executor(None, _worker)

    while True:
        step_data = await queue.get()
        if step_data is _SENTINEL:
            break
        yield _sse(step_data)

    try:
        await task
    except Exception as e:                          # noqa: BLE001
        # _worker 内部已经捕获过异常，这里只是兜底
        yield _sse({"type": "error", "error": f"{type(e).__name__}: {e}"})

    yield _sse({"type": "done"})


# ── 路由 ──────────────────────────────────────────────────────────────────────
@app.post("/query/manual")
async def query_manual(req: QueryRequest):
    return StreamingResponse(
        _stream_react(req.question, req.max_steps, "manual"),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/query/fc")
async def query_fc(req: QueryRequest):
    return StreamingResponse(
        _stream_react(req.question, req.max_steps, "fc"),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/health")
async def health():
    from llm_client import MODEL
    return {"status": "ok", "model": MODEL}


# ── 托管 index.html ──────────────────────────────────────────────────────────
HTML_PATH = Path(__file__).parent.parent / "index.html"

@app.get("/")
async def root():
    if HTML_PATH.exists():
        return HTMLResponse(HTML_PATH.read_text(encoding="utf-8"))
    return HTMLResponse("<h2>index.html not found</h2>")

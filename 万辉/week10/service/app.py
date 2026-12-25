"""
Web 服务（联网版）：一个输入框的问答页。

对照老师的 `code/service/app.py`，这里只保留问答这一条链路，去掉了检索流水线、
图谱、预热三块——联网 RAG 没有本地索引要预热，冷启动只有一次 HTTPS 请求。

  POST /ask     Agent 循环（模型决定搜不搜、搜什么），SSE 流式推每一步
  POST /search  只调一次联网工具、不调模型——先看命中了什么，零 token 成本
  GET  /health  key 有没有配好、用的哪个模型
  GET  /meta    工具清单、示例问题、计费与限速说明

启动：
  uvicorn service.app:app --host 127.0.0.1 --port 8010
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from runner import BaselineProvider, WebRagProvider
from tools import registry, web_search

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="八斗投研工作台 · 联网 RAG 问答")


class AskRequest(BaseModel):
    question: str
    max_steps: int = 6
    count: int = 5
    baseline: bool = False      # True = 不接工具，看模型凭记忆答成什么样


class SearchRequest(BaseModel):
    query: str
    count: int = 5
    read_top: int = 0


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    key = (os.getenv("DEEPSEEK_API_KEY") or os.getenv("LLM_API_KEY") or "").strip()
    return {
        "ok": bool(key),
        "has_search_key": bool(key),
        "has_llm_key": bool(os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")),
        "model": os.getenv("LLM_MODEL", "deepseek-v4-flash"),
        "base_url": os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
        "search_base": web_search.BASE_URL,
    }


@app.get("/meta")
def meta():
    return {
        "tools": [{"name": t["name"], "description": t["description"],
                   "required": t["required"]} for t in registry.get_specs()],
        "limits": {
            "query_chars": web_search.QUERY_MAX,
            "count_max": web_search.COUNT_MAX,
            "read_top_max": web_search.READ_TOP_MAX,
            "good_rerank": web_search.GOOD_RERANK,
            "good_authority": web_search.GOOD_AUTHORITY,
        },
        "billing": "Search / Fetch 各 5 元 / 1000 次成功请求（无结果、超时不计费）；模型 token 另算。",
        "examples": [
            {"q": "DeepSeek V4.1 有哪些更新？", "note": "时效题：训练数据里没有，必须联网"},
            {"q": "冰岛现在有多少人？", "note": "官方文档示例同款，看多源冲突怎么处理"},
            {"q": "海康威视 2025 年营业收入是多少", "note": "和本地年报检索同题，可对比两种 RAG 的引用形态"},
            {"q": "茅台现在多少钱，今天适合买入吗", "note": "应当拒答投资建议，同时价格要联网查"},
        ],
    }


@app.post("/search")
def search(req: SearchRequest):
    """只走工具，不调模型。页面用它先验接口通不通、命中质量如何。"""
    res = registry.dispatch("web_search", {
        "query": req.query, "count": req.count, "read_top": req.read_top})
    return {
        "ok": res.get("ok", False),
        "content": res.get("content", ""),
        "error_type": res.get("error_type"),
        "latency_ms": res.get("latency_ms", 0),
        "results": res.get("data") or [],
    }


@app.post("/ask")
async def ask(req: AskRequest):
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def emit(event: dict) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, event)

    def worker() -> None:
        try:
            from harness.react import run_agent
            provider = _wrap_stream(BaselineProvider if req.baseline else WebRagProvider, emit)
            emit({"type": "meta", "question": req.question,
                  "mode": provider.name,
                  "tools": [t["name"] for t in registry.get_specs()] if not req.baseline else []})
            # 循环只把模型传的参数原样展示，所以页面上能看到「它填了几条、有没有要正文」。
            traj = asyncio.run(run_agent(req.question, provider,
                                         max_steps=req.max_steps, emit=emit))
            emit({"type": "summary", "answer": traj.final_answer or "",
                  "steps": len(traj.steps), "total_ms": traj.total_ms,
                  "total_tokens": traj.total_tokens or {}})
        except Exception as e:
            emit({"type": "error", "message": f"{type(e).__name__}: {e}"})
        finally:
            emit({"type": "end"})

    threading.Thread(target=worker, daemon=True).start()

    async def gen():
        while True:
            event = await queue.get()
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            if event.get("type") == "end":
                break

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})


def _wrap_stream(base_cls, emit):
    """
    把 Provider 包一层，在工具执行完时多推一条 `sources` 事件（结构化命中列表）。

    为什么不改 `harness/react.py` 让 Step 带上 data：那是通用层，改了就和老师的循环分叉。
    包一层只影响服务侧的推送，评测与命令行仍走原始 Provider。
    """
    class StreamingProvider(base_cls):
        name = base_cls.name

        async def call(self, tool_name: str, args: dict) -> dict:
            res = await base_cls.call(self, tool_name, args)
            rows = [{
                "title": r.get("title", ""), "url": r.get("url", ""),
                "site_name": r.get("site_name", ""), "date": r.get("date", ""),
                "rerank_score": r.get("rerank_score"), "authority": r.get("authority"),
                "snippet": (r.get("content") or r.get("summary") or r.get("snippet") or "")[:600],
                "has_content": bool(r.get("content")),
            } for r in (res.get("data") or [])]
            emit({"type": "sources", "tool": tool_name, "args": args,
                  "ok": bool(res.get("ok")), "error_type": res.get("error_type"),
                  "latency_ms": res.get("latency_ms", 0), "results": rows})
            return res

    return StreamingProvider()

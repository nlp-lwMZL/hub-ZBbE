"""
Dota2 问答 Subagent HTTP 服务（FastAPI + SSE 流式）。

启动：
  python -m uvicorn serve:app --host 127.0.0.1 --port 8003     # 在 src/ 下
  浏览器开 http://localhost:8003

和参考项目 market_research_subagents 的三处差别，都是它踩过的坑：

1. **error 事件必须能被前端看见**。参考项目后端会推 {"type":"error"}，
   但前端 5 个分支里没有 error，于是出错时页面永远停在「调研中…」。
   这里前端有 error 分支，并且后端额外把错误写进 main_trace 的最后一格，
   让「失败」在过程流里也留痕，而不是只弹一个 toast。

2. **observation 用 textContent 而不是 innerHTML**。observation 里可能含
   OpenDota 返回的玩家昵称/英雄名，属于外部数据；拼进 innerHTML 就是 XSS。
   参考项目 index.html:239 是 innerHTML 拼的。

3. **客户端断开要能停下**。SSE 的生成器被关闭时把 cancelled 置真，
   push() 直接丢弃——否则用户关页面后后台线程还在打 OpenDota，
   白白消耗 60 次/分的限速额度。
"""
import json
import logging
import os
import queue
import sys
import threading
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(Path(__file__).parent))

# 服务启动就加载 .env。llm_client 是懒 import 的，靠它触发加载太晚，
# /health 会在第一次 /query 之前误报 key 缺失（参考项目踩过）。
from env_load import load_env

load_env()

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Dota2 QA Subagents")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# 预热状态：/health 会把结果带出去，方便判断「服务在跑但数据还没就绪」
_warm: dict = {"state": "pending"}


def _warmup_bg():
    """后台预热版本数据。链路抖动大，不能让启动阻塞在这里等它。"""
    try:
        import opendota as od
        _warm["detail"] = od.warmup()
        _warm["state"] = "done"
    except Exception as e:                      # 预热失败不该影响服务可用性
        _warm["state"] = "failed"
        _warm["error"] = f"{type(e).__name__}: {str(e)[:120]}"
        logger.warning(f"预热失败：{_warm['error']}")


@app.on_event("startup")
def _on_startup():
    threading.Thread(target=_warmup_bg, daemon=True).start()


class QueryRequest(BaseModel):
    question: str
    serial: bool = False          # 串行基线（对照实验用，正常不用）


@app.get("/health")
def health():
    """前端在页面加载时探一次，key 缺失能立刻提示，不用等用户点了才报错。"""
    return {
        "status": "ok",
        "llm": bool(os.getenv("DEEPSEEK_API_KEY")),
        "opendota": "api.opendota.com",
        "warmup": _warm.get("state"),
        "warmup_detail": _warm.get("detail"),
    }


@app.get("/examples")
def examples():
    """示例问题放后端，前端不用硬编码，改文案只改一处。"""
    return {"examples": [
        {"label": "推荐英雄（打分+派发）", "q": "帮我看看 account_id 70388657 适合玩什么英雄，推荐几个"},
        {"label": "常玩英雄统计", "q": "account_id 70388657 最常玩的 10 个英雄胜率怎么样"},
        {"label": "单事实·近期战绩", "q": "account_id 70388657 最近 10 场打得怎么样"},
        {"label": "版本胜率榜", "q": "现在版本胜率最高的 8 个英雄是谁"},
        {"label": "对位克制", "q": "Anti-Mage 最怕哪几个英雄，又最克谁"},
        {"label": "昵称查询", "q": "Miracle- 这个玩家的段位和常玩英雄"},
    ]}


@app.post("/query")
def query(req: QueryRequest):
    """SSE 流式：主 agent + 各 subagent 的 ReAct 步骤逐事件推。"""
    import agents

    def event_stream():
        q: queue.Queue = queue.Queue()
        SENTINEL = object()
        cancelled = threading.Event()

        def push(ev):
            # 客户端已经走了就别再往队列里堆了（后台线程无法强杀，但可以不再消费）
            if not cancelled.is_set():
                q.put(ev)

        def on_main_step(step):
            push({"type": "main_step", **step})

        def on_dispatch(info):
            push({"type": "dispatch", **info})

        def on_subagent_step(sid, step):
            push({"type": "subagent_step", "subagent_id": sid, **step})

        def on_subagent_done(sid, duration, topic):
            push({"type": "subagent_done", "subagent_id": sid,
                  "duration": duration, "subtopic": topic})

        def run():
            try:
                r = agents.run_research(
                    req.question,
                    on_main_step=on_main_step,
                    on_dispatch=on_dispatch,
                    on_subagent_step=on_subagent_step,
                    on_subagent_done=on_subagent_done,
                    serial=req.serial,
                )
                push({"type": "final",
                      "answer": r["final_answer"],
                      "parallel_stats": r["parallel_stats"],
                      "main_trace_len": len(r["main_trace"]),
                      "subagent_count": len(r["subagents"]),
                      "truncated": r.get("truncated", False)})
            except Exception as e:
                logger.exception("调研失败")
                msg = f"{type(e).__name__}: {str(e)[:200]}"
                # 除了给前端一个 error 事件，也留一条 step，让失败出现在过程流里
                push({"type": "main_step", "idx": -1, "agent": "main",
                      "thought": "执行出错", "action": "error",
                      "action_input": "", "observation": msg, "final": True})
                push({"type": "error", "message": msg})
            finally:
                push(SENTINEL)

        threading.Thread(target=run, daemon=True).start()

        try:
            yield "data: " + json.dumps(
                {"type": "start", "question": req.question}, ensure_ascii=False) + "\n\n"
            while True:
                ev = q.get()
                if ev is SENTINEL:
                    yield "data: " + json.dumps({"type": "done"}, ensure_ascii=False) + "\n\n"
                    break
                yield "data: " + json.dumps(ev, ensure_ascii=False) + "\n\n"
        finally:
            # 生成器被关闭 = 浏览器断开 / 用户点了停止
            cancelled.set()

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("serve:app", host="127.0.0.1", port=8003, reload=False)

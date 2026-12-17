"""
Web 服务：一套前端，三种接入模式。

为什么前端只有一套：
  三种模式产出的轨迹结构完全一致（见 common/trajectory.py），所以前端不认识
  「Function Call / CLI / MCP」这些概念，它只认识「一步」长什么样。
  接入方式的差异被收敛在服务端的一个分支里，前端一行 if 都不用写。

启动：
  uvicorn service.app:app --host 127.0.0.1 --port 8000
"""

import asyncio
import json
import threading
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

load_dotenv()

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="八斗投研工作台 · Agent 演示")


class RunRequest(BaseModel):
    question: str
    mode: str = "function_call"
    max_steps: int = 8
    mock: bool = False


def _run_mode(mode: str, question: str, emit, max_steps: int):
    """
    按模式分派。三种 runner 的签名不同（MCP 内部自己管事件循环），
    差异只在这一处，前端与轨迹格式完全共用。
    """
    if mode == "mcp":
        from modes.mcp.runner import run as run_mcp
        return run_mcp(question, emit=emit, max_steps=max_steps)

    from modes.cli.runner import run as run_cli
    from modes.function_call.runner import run as run_fc

    target = run_cli if mode == "cli" else run_fc
    return asyncio.run(target(question, emit=emit, max_steps=max_steps))


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/run")
async def run(req: RunRequest):
    """
    SSE 流式返回每一步。

    工具在独立线程里跑（它们都是同步阻塞的网络调用），通过 asyncio 队列
    把事件送回事件循环。这样前端能边跑边看，而不是等十几秒后一次性弹出结果——
    现场演示时「看它一步步想」和「等一个 JSON」是完全不同的观感。
    """
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def emit(event: dict) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, event)

    def worker() -> None:
        # mock 开关走环境变量，在这里按请求设置。
        # 单用户演示场景够用；多人并发时要改成把开关显式传进 dispatch，
        # 否则两个请求会互相改写全局状态。
        import os
        if req.mock:
            os.environ["TOOLS_MOCK"] = "1"
        else:
            os.environ.pop("TOOLS_MOCK", None)

        emit({"type": "meta", "mock": req.mock})
        try:
            _run_mode(req.mode, req.question, emit, req.max_steps)
        except Exception as e:  # 任何未捕获异常都要推给前端，否则页面会一直转圈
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

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

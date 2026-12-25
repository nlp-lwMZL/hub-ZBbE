"""本机 FastAPI 入口。每个 WebSocket 独立管理模型与对话记忆。"""

import asyncio
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .config import Settings
from .loop import run_agent
from .memory import Memory
from .model import ChatModel
from .runtime import build_registry
from .tools.bash import execute

app = FastAPI(title="Agent Lab")
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
)


class Session:
    def __init__(self, socket: WebSocket):
        self.socket = socket
        self.memory = Memory()
        self.approval = None
        self.token = None

    async def approve_bash(self, command: str):
        # 只接受当前命令对应的一次性确认，超时自动拒绝。
        self.token = uuid4().hex
        self.approval = asyncio.get_running_loop().create_future()
        try:
            await self.socket.send_json(
                {"type": "approve", "command": command, "token": self.token}
            )
            if await asyncio.wait_for(self.approval, 60):
                return await execute(command)
            return "用户拒绝执行命令"
        except TimeoutError:
            return "工具错误 命令确认或执行超时"
        finally:
            self.approval = None

    async def run(self, key, question, model, registry, limit):
        start = perf_counter()
        try:
            answer = await run_agent(
                question,
                model,
                registry,
                limit,
                memory=self.memory,
                chat_key=key,
                emit=self.socket.send_json,
            )
            await self.socket.send_json(
                {
                    "type": "done",
                    "notes": self.memory.notes(),
                    "answer": answer,
                    "ms": round((perf_counter() - start) * 1000),
                }
            )
        except Exception as exc:  # noqa: BLE001 - 限制错误信息，避免密钥进入浏览器
            await self.socket.send_json(
                {
                    "type": "error",
                    "message": f"{type(exc).__name__}，请检查模型配置、网络或轮次上限。",
                }
            )

    async def listen(self, model, registry, limit):
        task = None
        try:
            while True:
                data = await self.socket.receive_json()
                action = data.get("type")
                if action == "approve":
                    if (
                        self.approval
                        and not self.approval.done()
                        and data.get("token") == self.token
                    ):
                        self.approval.set_result(data.get("allow") is True)
                elif task and not task.done():
                    if action == "stop":
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                        if task.cancelled():
                            await self.socket.send_json(
                                {"type": "error", "message": "已停止，本轮未加入记忆。"}
                            )
                elif action == "delete":
                    self.memory.delete(data["key"])
                elif action == "forget":
                    if isinstance(data.get("id"), int):
                        self.memory.forget(data["id"])
                    await self.socket.send_json(
                        {"type": "notes", "notes": self.memory.notes()}
                    )
                elif action == "ask":
                    question = data["question"].strip()
                    if not question or len(question) > 8000:
                        await self.socket.send_json(
                            {"type": "error", "message": "请输入 1 至 8000 个字符"}
                        )
                        continue
                    task = asyncio.create_task(
                        self.run(data["key"], question, model, registry, limit)
                    )
        except WebSocketDisconnect:
            pass
        finally:
            if task:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


@app.websocket("/api/chat")
async def chat(socket: WebSocket):
    # 本地工具具有用户权限，禁止其他站点从浏览器跨域发起调用。
    if socket.headers.get("origin") != f"http://{socket.headers['host']}":
        await socket.close()
        return
    await socket.accept()
    session = Session(socket)
    try:
        settings = Settings.load()
    except ValueError as exc:
        await socket.send_json({"type": "config_error", "message": str(exc)})
        await socket.close()
        return
    model, limit = ChatModel(settings), settings.max_rounds
    async with model.client:
        registry = build_registry(
            settings.enable_bash,
            session.approve_bash,
            deepseek_api_key=settings.deepseek_api_key,
        )
        await socket.send_json(
            {
                "type": "ready",
                "chats": session.memory.chats(),
                "notes": session.memory.notes(),
                "deepseek": bool(settings.deepseek_api_key),
                "model": model.model,
                "limit": limit,
                "tools": [spec["function"] for spec in registry.schemas()],
            }
        )
        await session.listen(model, registry, limit)


if Path("web/dist").exists():
    app.mount("/", StaticFiles(directory="web/dist", html=True), name="web")

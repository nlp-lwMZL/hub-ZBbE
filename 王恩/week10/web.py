"""本地 Web 聊天服务，每完成一个步骤就发送一行 JSON。"""

import json
import logging
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from openai import APIError
from pydantic import BaseModel, Field

from main import agent_events, api_key, model_client, model_name, tool_events
from search_tools import COMPANIES, YEARS


app = FastAPI()


class Turn(BaseModel):
    question: str = Field(max_length=2000)
    answer: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    mode: Literal["agent", "web", "report"]
    question: str = Field(min_length=1, max_length=2000)
    company: str = Field(default="", max_length=30)
    year: int = 2024
    history: list[Turn] = Field(default_factory=list, max_length=4)


@app.get("/api/config")
def config():
    return {"model": model_name() if api_key() else None, "companies": COMPANIES, "years": YEARS}


def events(chat: ChatRequest):
    question = chat.question.strip()
    if not question:
        raise ValueError("请输入问题或关键词。")
    if chat.mode == "agent":
        if not api_key():
            raise RuntimeError("请先配置模型密钥，或选择联网搜索、年报查询。")
        history = []
        for turn in chat.history:
            history.append({"role": "user", "content": turn.question})
            history.append({"role": "assistant", "content": turn.answer})
        with model_client() as client:
            yield from agent_events(client, model_name(), question, history)
    else:
        if chat.mode == "web":
            name, args = "web_search", {"query": question}
        else:
            name = "search_report"
            args = {"company": chat.company, "year": chat.year, "keyword": question}
        result = yield from tool_events(name, json.dumps(args, ensure_ascii=False), {})
        yield {"type": "final", "answer": "", "count": len(result.get("results", []))}


def stream(chat: ChatRequest):
    try:
        for event in events(chat):
            yield json.dumps(event, ensure_ascii=False) + "\n"
        return
    except APIError:
        error = "模型请求失败，请检查服务地址、密钥和模型名称。"
    except (ValueError, RuntimeError) as exc:
        error = str(exc)
    except Exception:
        logging.exception("问答失败")
        error = "服务出现错误，请稍后再试。"
    yield json.dumps({"type": "error", "error": error}, ensure_ascii=False) + "\n"


@app.post("/api/chat")
def chat(request: ChatRequest):
    return StreamingResponse(stream(request), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


app.mount("/", StaticFiles(directory=Path(__file__).with_name("static"), html=True))


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8010)

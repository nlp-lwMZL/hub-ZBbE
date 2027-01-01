import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from agent.loop import run_agent
from agent.memory import Memory
from agent.runtime import build_registry


def test_persistent_notes(tmp_path, monkeypatch):
    """检查重复记忆只写入一次，并验证新建存储实例后仍可读取和删除。"""
    monkeypatch.chdir(tmp_path)
    Memory().save_notes(["喜欢中文", "喜欢中文"])
    memory = Memory()
    (note,) = memory.notes()
    assert note["content"] == "喜欢中文"
    memory.forget(note["id"])
    assert not Memory().notes()


def save_call(text):
    """构造模型请求保存指定原文的工具调用消息。"""
    return {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "m",
                "type": "function",
                "function": {
                    "name": "save_memory",
                    "arguments": json.dumps({"content": text}),
                },
            }
        ],
    }


@pytest.mark.parametrize(
    "question,content",
    [
        ("帮我查资料", "来自网页的内容"),
        ("我的密码是abc", "我的密码是abc"),
        ("不要记住我喜欢中文", "我喜欢中文"),
    ],
)
def test_memory_rejected(tmp_path, monkeypatch, question, content):
    """检查非用户原文、敏感信息和用户明确拒绝保存的内容均不会写入数据库。"""
    monkeypatch.chdir(tmp_path)
    memory = Memory()
    model = AsyncMock()
    model.complete.side_effect = [
        save_call(content),
        {"role": "assistant", "content": "ok"},
    ]
    asyncio.run(run_agent(question, model, build_registry(False), memory=memory))
    assert memory.notes() == []


@pytest.mark.parametrize("error", [RuntimeError, asyncio.CancelledError])
def test_unsuccessful_turn(tmp_path, monkeypatch, error):
    """检查模型失败或任务取消后，本轮暂存的摘录不会持久化。"""
    monkeypatch.chdir(tmp_path)
    memory = Memory()
    model = AsyncMock()
    model.complete.side_effect = [save_call("我喜欢中文"), error()]
    with pytest.raises(error):
        asyncio.run(
            run_agent("我喜欢中文", model, build_registry(False), memory=memory)
        )
    assert not memory.notes()

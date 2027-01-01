import asyncio
import json
from unittest.mock import patch

import httpx
import pytest

from agent.__main__ import build_registry
from agent.config import Settings
from agent.loop import run_agent
from agent.model import ChatModel


@pytest.mark.parametrize(
    "url", ["https://example.invalid/v1", "https://api.deepseek.com"]
)
def test_chat_protocol(url):
    """用本地 HTTP 响应验证 SDK 序列化、调用 ID 和多轮消息结构。"""

    async def respond(client, request, **kwargs):
        """拦截 SDK 请求，先返回计算器调用，再核对工具结果并返回最终答案。"""
        data = json.loads(request.content)
        if url == "https://api.deepseek.com":
            assert data["thinking"] == {"type": "disabled"}
            assert str(request.url) == url + "/chat/completions"
        else:
            assert "thinking" not in data
        assert data["model"] == "test-model"
        assert data["tools"][0]["function"]["name"] == "calculator"
        last = data["messages"][-1]
        if last["role"] == "user":
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "calc",
                        "function": {
                            "name": "calculator",
                            "arguments": '{"expression":"3*4"}',
                        },
                    }
                ],
            }
            reason = "tool_calls"
        else:
            assert last == {"role": "tool", "content": "12", "tool_call_id": "calc"}
            message = {"role": "assistant", "content": "答案是 12"}
            reason = "stop"
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "demo",
                "created": 0,
                "object": "chat.completion",
                "model": "test-model",
                "choices": [{"index": 0, "message": message, "finish_reason": reason}],
            },
        )

    async def exercise():
        """使用测试地址执行完整的两轮模型交互，退出时关闭客户端。"""
        model = ChatModel(Settings("fake", url, "test-model", 3, False))
        async with model.client:
            assert await run_agent("3*4", model, build_registry(False)) == "答案是 12"

    with patch.object(httpx.AsyncClient, "send", respond):
        asyncio.run(exercise())

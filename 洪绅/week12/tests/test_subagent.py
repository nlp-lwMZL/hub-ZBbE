import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest

from agent.loop import run_agent
from agent.runtime import build_registry


def call(name, **kwargs):
    """将工具名和关键字参数封装成模拟的模型工具请求。"""
    return {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "id",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(kwargs)},
            }
        ],
    }


def answer(text):
    """构造不含工具调用的助手文本消息。"""
    return {"role": "assistant", "content": text}


def test_parallel_children_and_isolation():
    """通过事件同步和日志验证并发、权限隔离、单项失败处理及按输入顺序汇总。"""
    ready = asyncio.Event()
    logs = []
    memory = Mock()
    memory.notes.return_value = [{"content": "private"}]
    history = [answer("previous")]
    bash = AsyncMock()
    registry = build_registry(True, bash)
    registry.add_text("mcp_demo", "demo", "query", bash)
    requests = []

    async def complete(messages, tools):
        """模拟主代理分派和三个子任务，让首项等待第二项启动，并让第三项抛出异常。"""
        if any(t["function"]["name"] == "subagent" for t in tools):
            if messages[-1]["role"] == "tool":
                return answer(messages[-1]["content"])
            return call("subagent", tasks=["first", "second", "third"])
        requests.append((messages, tools))
        if messages[1]["content"] == "third":
            raise ValueError("secret")
        if messages[-1]["role"] == "tool":
            return answer(messages[-1]["content"])
        if messages[1]["content"] == "first":
            await asyncio.wait_for(ready.wait(), timeout=2)
            return call("calculator", expression="6*7")
        ready.set()
        return call("bash", command="pwd")

    model = Mock(complete=complete)
    result = asyncio.run(
        run_agent(
            "parent", model, registry, history=history, memory=memory, trace=logs.append
        )
    )
    assert result.startswith("子任务 1：42\n\n子任务 2：工具错误 KeyError")
    assert "子任务 3：工具错误" in result and "secret" not in result
    assert len(requests) == 5
    for messages, tools in requests:
        assert {t["function"]["name"] for t in tools} == {
            "calculator",
            "web_search",
            "rag_search",
        }
        assert all(x not in str(messages) for x in ("previous", "private", "parent"))
    bash.assert_not_called()
    memory.save_notes.assert_called_once_with([])
    assert len(history) == 5 and "6*7" not in str(history)
    assert history[-2]["tool_call_id"] == "id"
    assert "[子代理 1] [最终回答] 42" in logs
    assert any(line.startswith("[子代理 3] 工具错误") for line in logs)
    assert logs.index("[子代理 2] [最终回答] 工具错误 KeyError 'bash'") < logs.index(
        "[子代理 1] [最终回答] 42"
    )


def test_limits_and_validation():
    """验证空白任务被拒绝、单个任务有轮数上限、同轮多次分派共享额度。"""
    model = AsyncMock()
    model.complete.side_effect = [
        call("subagent", tasks=[" "]),
        call("subagent", tasks=["loop"]),
        *[call("calculator", expression="2") for _ in range(4)],
        call("subagent", tasks=["a", "b", "c"]),
        answer("done"),
    ]
    history = []
    asyncio.run(run_agent("parent", model, build_registry(False), history=history))
    errors = [m["content"] for m in history if m["role"] == "tool"]
    assert "ValidationError" in errors[0]
    assert "RuntimeError" in errors[1]
    assert "剩余子任务额度 2" in errors[2]


def test_stop_cancels_children():
    """验证取消主任务会终止所有运行中的子任务，且不写入本轮历史。"""

    async def exercise():
        """等待两个子任务启动后取消主任务，检查两个清理分支都已执行。"""
        started = asyncio.Event()
        stopped = []

        async def complete(messages, tools):
            """让主代理分派两个任务，子代理持续等待并在取消时记录退出情况。"""
            task = messages[-1]["content"]
            if task == "parent":
                return call("subagent", tasks=["a", "b"])
            if task == "b":
                started.set()
            try:
                await asyncio.Future()
            finally:
                stopped.append(task)

        history = []
        run = asyncio.create_task(
            run_agent(
                "parent",
                Mock(complete=complete),
                build_registry(False),
                history=history,
            )
        )
        await asyncio.wait_for(started.wait(), timeout=2)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
        assert sorted(stopped) == ["a", "b"]
        assert not history

    asyncio.run(exercise())

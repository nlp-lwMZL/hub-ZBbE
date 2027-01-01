import asyncio
from unittest.mock import AsyncMock, patch

from agent.__main__ import build_registry
from agent.cli import interact


def test_interactive_memory_and_trace(capsys, tmp_path, monkeypatch):
    """验证多轮对话保留工具调用记录，失败提问不进入历史，清空后从新上下文开始。"""
    monkeypatch.chdir(tmp_path)
    model = AsyncMock()
    model.model = "demo"
    model.complete.side_effect = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "t1",
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "arguments": '{"expression":"3*4"}',
                    },
                }
            ],
        },
        {"role": "assistant", "content": "答案是12"},
        RuntimeError("模拟断线"),
        {"role": "assistant", "content": "上次算出了12"},
        {"role": "assistant", "content": "新会话"},
    ]
    with patch(
        "builtins.input",
        side_effect=[
            "",
            "3乘4",
            "/history",
            "失败请求",
            "刚才结果呢",
            "/clear",
            "你好",
            "/exit",
        ],
    ):
        asyncio.run(interact(model, build_registry(False), 8))
    requests = [call.args[0] for call in model.complete.call_args_list]
    assert [len(req) for req in requests] == [2, 4, 6, 6, 2]
    assert requests[3][:-1] == requests[2][:-1]
    assert requests[3][3] == {"role": "tool", "tool_call_id": "t1", "content": "12"}
    assert requests[3][4]["content"] == "答案是12"
    output = capsys.readouterr().out
    for label in [
        "[模型调用 1/8]",
        '[工具调用 calculator · t1] {"expression":"3*4"}',
        "[工具结果 calculator · t1] 12",
        "[模型调用 2/8]",
        "[最终回答] 答案是12",
        '"tool_call_id": "t1"',
        "模拟断线",
        "已清空",
    ]:
        assert label in output


def test_eof(tmp_path, monkeypatch):
    """验证终端输入结束时直接退出，不向模型发送请求。"""
    monkeypatch.chdir(tmp_path)
    model = AsyncMock()
    model.model = "demo"
    with patch("builtins.input", side_effect=EOFError):
        asyncio.run(interact(model, build_registry(False), 8))
    model.complete.assert_not_called()


def test_single_question_with_subagent(tmp_path, monkeypatch, capsys):
    """模拟单次命令行提问，检查子代理日志和主代理最终汇总均输出到终端。"""
    from agent.__main__ import main

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_API_KEY", "demo")
    monkeypatch.setenv("LLM_MODEL", "demo")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setattr("sys.argv", ["agent", "分派任务"])
    with patch("agent.model.ChatModel.complete", new_callable=AsyncMock) as complete:
        complete.side_effect = [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "s",
                        "function": {
                            "name": "subagent",
                            "arguments": '{"tasks":["计算"]}',
                        },
                    }
                ],
            },
            {"role": "assistant", "content": "子任务完成"},
            {"role": "assistant", "content": "已汇总"},
        ]
        asyncio.run(main())
    output = capsys.readouterr().out
    assert "[子代理 1] [最终回答] 子任务完成" in output
    assert output.rstrip().endswith("[最终回答] 已汇总")

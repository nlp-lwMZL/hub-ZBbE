import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from agent.__main__ import build_registry
from agent.loop import run_agent
from agent.mcp_client import connect_servers
from agent.retrieval.index import KnowledgeBase
from agent.tools.bash import bash
from agent.tools.calculator import calculate
from agent.tools.search import web_search


def test_calculator():
    """检查括号、乘方和除法的运算顺序及字符串结果。"""
    assert asyncio.run(calculate("(2 + 3) ** 2 / 5")) == "5.0"


@pytest.mark.parametrize(
    "expression", ["open('x')", "2 ** 1000000", "True", "(-1)**0.5", "1 / 0"]
)
def test_rejected(expression):
    """检查不允许的语法、超大指数、非实数和除零运算均被拒绝。"""
    with pytest.raises((ValueError, ZeroDivisionError)):
        asyncio.run(calculate(expression))


def test_rag(tmp_path):
    """验证空目录提示、跨片段检索、来源偏移和没有匹配项时的反馈。"""
    assert "空" in asyncio.run(KnowledgeBase(tmp_path).search("课程"))
    (tmp_path / "docs.md").write_text("甲" * 480 + "青松楼302教室" * 5)
    kb = KnowledgeBase(tmp_path)
    assert "docs.md@420" in asyncio.run(kb.search("青松楼"))
    assert "无匹配" in asyncio.run(kb.search("xyz"))


def test_search():
    """模拟搜索接口，验证请求参数、链接筛选、去重和错误消息中的密钥保护。"""
    request = httpx.Request("POST", "https://api.deepseek.com/v1/tools/search")
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as post:
        post.return_value = httpx.Response(
            200,
            request=request,
            json={
                "results": [
                    {"url": "/go/v1/foo"},
                    {"title": "demo", "url": "https://example.org", "summary": "摘要"},
                    {"url": "https://example.org"},
                ]
            },
        )
        registry = build_registry(False, deepseek_api_key="private")
        result = asyncio.run(registry.invoke("web_search", '{"query":"test"}'))
        assert json.loads(result) == [
            {"title": "demo", "url": "https://example.org", "snippet": "摘要"}
        ]
        assert post.call_args.args[0] == str(request.url)
        assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer private"
        assert post.call_args.kwargs["json"] == {"query": "test", "count": 5}
        assert "private" not in str(registry.schemas())
        post.return_value = httpx.Response(401, request=request, text="private")
        error = asyncio.run(web_search("test", api_key="private"))
        assert "401" in error and "private" not in error
        assert "DEEPSEEK_API_KEY" in asyncio.run(web_search("test"))


def test_pdf_reload(tmp_path):
    """验证 PDF 页码标注、损坏文件隔离以及文件增删和内容修改后的索引刷新。"""
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    kb = KnowledgeBase(tmp_path)
    assert "空" in asyncio.run(kb.search("Alpha"))
    folder = tmp_path / "nested"
    folder.mkdir()
    pdf = folder / "demo.PDF"
    writer = PdfWriter()
    page = writer.add_blank_page(300, 300)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
    )
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 20 100 Td (Alpha) Tj ET")
    page.replace_contents(stream)
    writer.write(pdf)
    (folder / "bad.pdf").write_bytes(b"bad")
    result = asyncio.run(kb.search("Alpha"))
    assert (
        "nested/demo.PDF#page=1@0" in result
        and "Alpha" in result
        and "bad.pdf" in result
    )
    pdf.unlink()
    assert "Alpha" not in asyncio.run(kb.search("Alpha"))
    doc = folder / "a.txt"
    doc.write_text("旧资料")
    assert "旧资料" in asyncio.run(kb.search("资料"))
    doc.write_text("更新的资料")
    assert "更新的资料" in asyncio.run(kb.search("资料"))


def test_bash():
    """检查默认关闭、用户拒绝和明确授权后执行三种路径。"""
    assert "bash" not in [
        s["function"]["name"] for s in build_registry(False).schemas()
    ]
    with (
        patch("sys.stdin.isatty", return_value=True),
        patch("builtins.input", side_effect=["no", "yes"]),
    ):
        assert "未执行" in asyncio.run(bash("printf hello"))
        assert asyncio.run(bash("printf hello")) == "退出码 0\nhello"


def test_loop(tmp_path, monkeypatch):
    """模拟一次返回多个工具调用，检查每个结果和错误都与原始调用编号对应。"""
    monkeypatch.chdir(tmp_path)
    Path("docs").mkdir()
    Path("docs/course.txt").write_text("课程安排在青松楼")
    calls = [
        {
            "id": str(i),
            "type": "function",
            "function": {"name": name, "arguments": args},
        }
        for i, (name, args) in enumerate(
            [
                ("calculator", '{"expression":"6*7"}'),
                ("calculator", "{"),
                ("rag_search", '{"query":"课程安排"}'),
                ("bash", "{}"),
            ]
        )
    ]
    model = AsyncMock()
    model.complete.side_effect = [
        {"role": "assistant", "tool_calls": calls, "content": None},
        {"role": "assistant", "content": "完成"},
    ]
    assert asyncio.run(run_agent("test", model, build_registry(False))) == "完成"
    messages = model.complete.call_args.args[0]
    results = {m["tool_call_id"]: m["content"] for m in messages if m["role"] == "tool"}
    assert results["0"] == "42" and "青松楼" in results["2"]
    assert all("错误" in results[k] for k in ("1", "3"))


def test_round_limit():
    """模拟模型持续请求工具，确认达到调用上限时停止并报错。"""
    model = AsyncMock()
    model.complete.return_value = {
        "role": "assistant",
        "tool_calls": [
            {"id": "x", "function": {"name": "calculator", "arguments": "{}"}}
        ],
    }
    with pytest.raises(RuntimeError, match="上限"):
        asyncio.run(run_agent("test", model, build_registry(False), 2))
    assert model.complete.call_count == 2


def test_mcp():
    """通过真实的本地示例进程验证 MCP 工具发现与调用。"""

    async def exercise():
        """在 MCP 会话有效期间调用问候工具并检查返回文本。"""
        registry = build_registry(False)
        async with connect_servers(registry, Path("mcp.example.json")):
            result = await registry.invoke("mcp_demo_greet", '{"name":"小明"}')
            assert "你好，小明！" in result

    asyncio.run(exercise())

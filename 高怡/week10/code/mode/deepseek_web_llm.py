"""内置联网搜索（服务端工具 deepseek_web_search）的 DeepSeek 封装。

为什么放在 mode/ 而不是 webagent/：它是 LLM 适配层，工具实现（tools/web_*）和
Agent（webagent/）都要用，放在 mode/ 可以避免 tools → webagent → tools 的循环 import。

关键背景（均已实测确认）：

1. 服务端工具在 API 侧执行，客户端不参与工具循环。一次请求进来，模型自己发
   query、自己读 snippet、自己写完答案，返回时 ``tool_calls`` 为空。
2. ``bind_tools`` 不能用：langchain 把 ``{"type": "deepseek_web_search"}`` 当函数
   schema 校验，直接 ValueError。只能通过 ``extra_body`` 注入请求体。
3. langchain 默认丢弃 ``server_tool_calls`` / ``server_tool_use``，用子类重写
   ``_create_chat_result`` 捞回来。
4. 关思考（thinking=disabled）时服务端只做一轮 search、不 open_page，
   每条 source 只有 url / title / snippet，没有正文。
5. 关思考时同一个请求里不能再声明客户端函数工具（HTTP 400：
   client tools can only be used together with deepseek_web_search in thinking mode）。
   所以这里的调用永远只带服务端工具。
"""
from __future__ import annotations

import os
from typing import Any

from langchain_core.messages import AIMessage
from langchain_deepseek import ChatDeepSeek

DEFAULT_MODEL = "deepseek-flash"
DEFAULT_BASE_URL = "https://api.deepseek.com/v1"


class ChatDeepSeekWeb(ChatDeepSeek):
    """在 AIMessage.additional_kwargs 里保留服务端检索证据的 ChatDeepSeek。"""

    def _create_chat_result(self, response, generation_info=None, **kwargs):  # type: ignore[override]
        result = super()._create_chat_result(response, generation_info, **kwargs)
        raw = response.model_dump() if hasattr(response, "model_dump") else response
        try:
            message = raw["choices"][0]["message"]
            usage = raw.get("usage") or {}
        except (KeyError, IndexError, TypeError):
            return result

        server_tool_calls = message.get("server_tool_calls")
        server_tool_use = usage.get("server_tool_use")
        for generation in result.generations:
            if server_tool_calls:
                generation.message.additional_kwargs["server_tool_calls"] = server_tool_calls
            if server_tool_use is not None:
                generation.message.additional_kwargs["server_tool_use"] = server_tool_use
        return result


def build_web_llm(
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
    api_key: str | None = None,
    temperature: float = 0.1,
    thinking: str = "disabled",
    web_search: bool = True,
    **kwargs: Any,
) -> ChatDeepSeekWeb:
    """构造带内置联网搜索能力的模型。"""
    key = api_key or os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise ValueError("未提供 DEEPSEEK_API_KEY，请设置环境变量或在构造时传入 api_key。")

    extra_body: dict[str, Any] = {"thinking": {"type": thinking}}
    if web_search:
        extra_body["tools"] = [{"type": "deepseek_web_search"}]

    return ChatDeepSeekWeb(
        model=model,
        base_url=base_url,
        api_key=key,
        temperature=temperature,
        extra_body=extra_body,
        **kwargs,
    )


def extract_web_evidence(ai_msg: AIMessage) -> dict[str, Any]:
    """从 AIMessage 里抽出这一次调用发生的检索过程与来源。"""
    blocks = ai_msg.additional_kwargs.get("server_tool_calls") or []
    queries: list[str] = []
    sources: list[dict[str, Any]] = []
    actions: list[str] = []

    for block in blocks:
        for call in block.get("calls", []) or []:
            action = call.get("action") or {}
            actions.append(action.get("type") or call.get("kind") or "")
            queries.extend(action.get("queries") or [])
            for source in call.get("sources") or []:
                sources.append({
                    "url": source.get("url", ""),
                    "title": source.get("title", ""),
                    "snippet": source.get("snippet", ""),
                    "site_name": source.get("site_name", ""),
                    "published_at": source.get("published_at", ""),
                })

    seen: set[str] = set()
    unique_sources = []
    for source in sources:
        if source["url"] in seen:
            continue
        seen.add(source["url"])
        unique_sources.append(source)

    return {
        "queries": queries,
        "actions": actions,
        "sources": unique_sources,
        "server_tool_use": ai_msg.additional_kwargs.get("server_tool_use") or {},
    }

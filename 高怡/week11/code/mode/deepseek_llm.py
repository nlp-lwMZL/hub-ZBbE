"""在线 DeepSeek 模型封装（OpenAI 兼容接口）。

注意：base_url 传 https://api.deepseek.com 或 https://api.deepseek.com/v1 都可，
langchain-openai 会自动补全 /chat/completions 路径。
"""
from __future__ import annotations

import os
from typing import Any
from collections.abc import Sequence

from langchain_core.messages import AIMessage, BaseMessage
from langchain_openai import ChatOpenAI

from .base import BaseLLM


class DeepSeekLLM(BaseLLM):
    def __init__(self, model: str = "deepseek-flash", base_url: str = "https://api.deepseek.com/v1",
                 api_key: str | None = None, temperature: float = 0.1, **kwargs: Any) -> None:
        self._name = f"deepseek/{model}"
        self._model_name = model
        self._base_url = base_url

        key = api_key or os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            raise ValueError(
                "未提供 DEEPSEEK_API_KEY。请设置环境变量 DEEPSEEK_API_KEY=你的密钥，"
                "或在构造 DeepSeekLLM 时传入 api_key 参数。"
            )

        self._llm = ChatOpenAI(
            model=model,
            base_url=base_url,
            api_key=key,
            temperature=temperature,
            **kwargs,
        )
        self._tools_bound: list[dict] = []

    @property
    def name(self) -> str:
        return self._name

    def bind_tools(self, tools: Sequence[dict]) -> "DeepSeekLLM":
        self._tools_bound = list(tools)
        self._llm = self._llm.bind_tools(list(tools))
        return self

    def invoke(self, messages: Sequence[BaseMessage], **kwargs: Any) -> AIMessage:
        return self._llm.invoke(list(messages), **kwargs)

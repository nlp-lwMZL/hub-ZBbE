"""本地 Ollama 模型（qwen3:4b）封装。"""
from __future__ import annotations

from typing import Any, Sequence

from langchain_core.messages import AIMessage, BaseMessage
from langchain_ollama import ChatOllama

from .base import BaseLLM


class OllamaLLM(BaseLLM):
    def __init__(self, model: str = "qwen3:4b", base_url: str = "http://127.0.0.1:11434",
                 temperature: float = 0.1, **kwargs: Any) -> None:
        self._name = f"ollama/{model}"
        self._model_name = model
        self._base_url = base_url
        self._llm = ChatOllama(
            model=model,
            base_url=base_url,
            temperature=temperature,
            **kwargs,
        )
        self._tools_bound: list[dict] = []

    @property
    def name(self) -> str:
        return self._name

    def bind_tools(self, tools: Sequence[dict]) -> "OllamaLLM":
        self._tools_bound = list(tools)
        # ChatOllama 支持 bind_tools（Pydantic 类或 dict schema 都可以）
        self._llm = self._llm.bind_tools(list(tools))
        return self

    def invoke(self, messages: Sequence[BaseMessage], **kwargs: Any) -> AIMessage:
        return self._llm.invoke(list(messages), **kwargs)

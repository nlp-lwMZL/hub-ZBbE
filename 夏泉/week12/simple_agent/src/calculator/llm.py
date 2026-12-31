"""OpenAI 策略：用官方 ``openai`` SDK 调用 DeepSeek，做 tool calling 决策。

* 用官方 SDK：``OpenAI(api_key=..., base_url=...)`` + ``client.chat.completions.create()``；
* 默认连 DeepSeek（``base_url`` 换掉就能指向任何 OpenAI 兼容服务）；
* 协议就是 OpenAI 的 function calling，``registry.catalog()`` 直接放进 ``tools``；
* 状态机、工具、CLI 都不用改——它只是 :class:`~simple_agent.agent.Policy` 的另一种实现。

接口参考：https://api-docs.deepseek.com/zh-cn/guides/tool_calls/
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol

from .agent import Context, Decision, Observation, ToolCall
from .tools import ToolRegistry

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "ChatClient",
    "LLMError",
    "OpenAIConfig",
    "OpenAIPolicy",
    "build_client",
]

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"

class LLMError(RuntimeError):
    """调用大模型失败（缺依赖、网络、鉴权、响应格式等）。"""


class ChatClient(Protocol):
    """只要求「长得像 ``openai.OpenAI``」：有 ``chat.completions.create(**kwargs)``。

    这样测试里可以注入假客户端，不用联网、也不用真的装 SDK。
    """

    chat: Any


# --------------------------------------------------------------------------- 配置
@dataclass(frozen=True)
class OpenAIConfig:
    """一次模型调用的配置（默认走 DeepSeek）。"""

    api_key: str
    model: str = DEFAULT_MODEL
    base_url: str = DEFAULT_BASE_URL
    temperature: float = 0.0
    timeout: float = 60.0
    max_tokens: int | None = None
    organization: str | None = None
    #: SDK 内部重试次数，默认 0（失败就立刻报错，交给状态机处理）
    max_retries: int = 0
    #: 额外塞进请求体的字段，给兼容服务用（例如 DeepSeek 的 ``{"thinking": {...}}``）
    extra_body: Mapping[str, Any] | None = field(default=None)

    @property
    def endpoint(self) -> str:
        """拼出 /chat/completions 的完整地址（只用于展示）。"""
        base = self.base_url.strip().rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    @classmethod
    def from_env(cls, **overrides: Any) -> OpenAIConfig:
        """从环境变量读配置，显式参数优先。

        支持 ``DEEPSEEK_API_KEY`` / ``DEEPSEEK_MODEL`` / ``DEEPSEEK_BASE_URL``。
        """
        api_key = (overrides.pop("api_key", None) or os.environ.get("DEEPSEEK_API_KEY") or "").strip()
        if not api_key:
            raise LLMError(
                "没有找到 DeepSeek API Key。请先设置环境变量 DEEPSEEK_API_KEY，"
                "或用 --api-key 传入（https://platform.deepseek.com/api_keys）"
            )
        model = overrides.pop("model", None) or os.environ.get("DEEPSEEK_MODEL") or DEFAULT_MODEL
        base_url = (
            overrides.pop("base_url", None)
            or os.environ.get("DEEPSEEK_BASE_URL")
            or DEFAULT_BASE_URL
        )
        return cls(api_key=api_key, model=model, base_url=base_url, **overrides)


# --------------------------------------------------------------------------- 客户端
def build_client(config: OpenAIConfig) -> Any:
    """按配置创建官方 ``openai.OpenAI`` 客户端（缺依赖时给出安装提示）。"""
    try:
        from openai import OpenAI
    except ImportError:  # pragma: no cover - 取决于本地是否装了 SDK
        raise LLMError(
            "没有安装 openai SDK。请先执行：pip install -r requirements.txt"
            "（或 pip install openai）"
        ) from None

    kwargs: dict[str, Any] = {
        "api_key": config.api_key,
        "base_url": config.base_url,
        "timeout": config.timeout,
        "max_retries": config.max_retries,
    }
    if config.organization:
        kwargs["organization"] = config.organization
    return OpenAI(**kwargs)


# --------------------------------------------------------------------------- 错误
def _error_message(exc: BaseException) -> str:
    """从 SDK 异常里抽出一句人类可读的话。"""
    message = getattr(exc, "message", None)
    if isinstance(message, str) and message.strip():
        return message.strip()
    body = getattr(exc, "body", None)
    if isinstance(body, Mapping):
        error = body.get("error")
        if isinstance(error, Mapping) and isinstance(error.get("message"), str):
            return error["message"]
    return str(exc).strip()[:300] or "（无错误信息）"


def _to_llm_error(exc: BaseException) -> LLMError:
    """把 openai SDK 的异常翻译成 :class:`LLMError`（没装 SDK 时退化成通用信息）。"""
    if isinstance(exc, LLMError):
        return exc

    try:
        import openai
    except ImportError:  # pragma: no cover - 取决于本地是否装了 SDK
        return LLMError(f"调用模型失败：{type(exc).__name__}: {exc}")

    detail = _error_message(exc)
    if isinstance(exc, openai.AuthenticationError):
        return LLMError(f"鉴权失败（401，API Key 无效或已过期）：{detail}")
    if isinstance(exc, openai.PermissionDeniedError):
        return LLMError(f"接口拒绝访问（403）：{detail}")
    if isinstance(exc, openai.NotFoundError):
        return LLMError(f"接口或模型不存在（404）：{detail}")
    if isinstance(exc, openai.RateLimitError):
        return LLMError(f"触发限流（429），请稍后重试：{detail}")
    if isinstance(exc, openai.APIStatusError):
        status = getattr(exc, "status_code", "?")
        hint = "（账户余额不足）" if status == 402 else ""
        return LLMError(f"接口返回 HTTP {status}{hint}：{detail}")
    if isinstance(exc, openai.APITimeoutError):
        return LLMError(f"请求模型接口超时：{detail}")
    if isinstance(exc, openai.APIConnectionError):
        return LLMError(f"无法连接模型接口：{detail}")
    return LLMError(f"调用模型失败：{type(exc).__name__}: {detail}")


# --------------------------------------------------------------------------- 响应取值
def _field(obj: Any, name: str, default: Any = None) -> Any:
    """兼容两种响应：SDK 的 pydantic 对象（属性）和测试里的 dict。"""
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _first_message(completion: Any) -> Any:
    """从 ``ChatCompletion`` 里取出 ``choices[0].message``。"""
    choices = _field(completion, "choices") or []
    if not choices:
        raise LLMError(f"模型响应缺少 choices：{str(completion)[:300]}")
    message = _field(choices[0], "message")
    if message is None:
        raise LLMError(f"模型响应的 message 格式不对：{str(choices[0])[:300]}")
    return message


# --------------------------------------------------------------------------- 策略
class OpenAIPolicy:
    """让模型决定「调用哪个工具 / 直接回答」。

    每次 ``decide()`` 都会把「问题 + 已有观察」重建成完整的对话历史再请求，
    因此这个策略是无状态的，同一个 Agent 可以反复使用，也不会串轮次。
    """

    SYSTEM_PROMPT = (
        "你是一个会使用工具的中文助手。"
        "涉及计算时，必须调用 calculator 工具，不要自己心算；"
        "需要最新资讯、实时信息或无法确认的事实时，调用 web_search 联网搜索，"
        "并基于搜索结果回答，必要时附上来源链接。"
        "拿到工具结果后，用简短的中文回答。"
        "一次只调用一个工具。"
    )
    #: 只有注册表里真的有 subagent 工具时才追加，避免子代理被提示去调用不存在的工具。
    SUBAGENT_PROMPT = (
        "遇到需要多步搜索/计算、且可以独立完成的子任务时，可以调用 subagent 派发给子代理；"
        "因为子代理看不到当前对话，交给它的 task 必须写清楚目标、已知信息和期望输出。"
    )

    def __init__(
        self,
        config: OpenAIConfig,
        registry: ToolRegistry,
        *,
        client: ChatClient | None = None,
        system_prompt: str | None = None,
    ) -> None:
        self.config = config
        self.registry = registry
        self._client = client
        if system_prompt is None:
            system_prompt = self.SYSTEM_PROMPT
            if "subagent" in registry:
                system_prompt += self.SUBAGENT_PROMPT
        self.system_prompt = system_prompt

    # ------------------------------------------------------------------ 客户端
    @property
    def client(self) -> ChatClient:
        """惰性创建 SDK 客户端：不调用模型就不会 import openai。"""
        if self._client is None:
            self._client = build_client(self.config)
        return self._client

    # ------------------------------------------------------------------ 对外
    def decide(self, context: Context) -> Decision:
        completion = self._create(context)
        message = _first_message(completion)

        tool_calls = _field(message, "tool_calls") or []
        if tool_calls:
            return Decision(tool_calls=tuple(self._to_tool_call(call) for call in tool_calls))

        content = (_field(message, "content") or "").strip()
        return Decision.finish(content or "（模型没有返回内容）")

    # ------------------------------------------------------------------ 请求
    def _create(self, context: Context) -> Any:
        params = self._params(context)
        try:
            return self.client.chat.completions.create(**params)
        except Exception as exc:  # noqa: BLE001 - 统一翻译成 LLMError
            raise _to_llm_error(exc) from None

    def _params(self, context: Context) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self.config.model,
            "messages": self._messages(context),
            "temperature": self.config.temperature,
            "stream": False,
        }
        catalog = self.registry.catalog()
        if catalog:
            params["tools"] = catalog
        if self.config.max_tokens:
            params["max_tokens"] = self.config.max_tokens
        if self.config.extra_body:
            params["extra_body"] = dict(self.config.extra_body)
        return params

    def _messages(self, context: Context) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
        ]
        
        # 1. 注入多轮对话的历史记录 (user / assistant)
        if context.chat_history:
            messages.extend(context.chat_history)

        # 2. 注入当前这一轮的提问
        messages.append({"role": "user", "content": context.question})
        
        # 3. 把「当前这一轮已经发生过的工具调用」按 OpenAI 协议重建成历史，保证 id 一一对应。
        for index, observation in enumerate(context.observations):
            call_id = f"call_{index}"
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    # 修复：修复 DeepSeek 思考模式下缺少该字段导致的 HTTP 400 报错
                    "reasoning_content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": observation.tool,
                                "arguments": json.dumps(observation.arguments, ensure_ascii=False),
                            },
                        }
                    ],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": _observation_content(observation),
                }
            )
        return messages

    # ------------------------------------------------------------------ 解析
    @staticmethod
    def _to_tool_call(call: Any) -> ToolCall:
        function = _field(call, "function") or {}
        name = _field(function, "name")
        if not isinstance(name, str) or not name:
            raise LLMError(f"工具调用缺少 name：{str(call)[:200]}")

        raw = _field(function, "arguments")
        if isinstance(raw, Mapping):
            arguments = dict(raw)
        elif isinstance(raw, str):
            try:
                arguments = json.loads(raw or "{}")
            except json.JSONDecodeError:
                raise LLMError(f"工具参数不是合法 JSON：{raw!r}") from None
        elif raw is None:
            arguments = {}
        else:
            raise LLMError(f"工具参数类型不对：{type(raw).__name__}")

        if not isinstance(arguments, dict):
            raise LLMError(f"工具参数必须是 JSON 对象：{arguments!r}")
        return ToolCall(tool=name, arguments=arguments)


def _observation_content(observation: Observation) -> str:
    """把观察结果序列化成 tool 消息内容。"""
    if observation.ok:
        try:
            return json.dumps(observation.value, ensure_ascii=False)
        except (TypeError, ValueError):
            return str(observation.value)
    return f"工具执行失败：{observation.error}"
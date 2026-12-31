"""模型调用的韧性层：重试 → 降级 → 抛 LLMCallError。

对 agent 完全透明：agent 只看到 BaseLLM 的四个成员（invoke / bind_tools / name /
context_window），换模型、加降级链只改 config/llm.json（或这里的实现），
不需要动 harness/agent.py。

失败口径（分层原则）：
- 可重试（连接中断、超时、408/429/5xx）：退避后重试**同一个模型**；
- 不可重试（400 参数错、401 认证、403、404 模型名错）：不浪费调用，直接试下一个模型；
- 整条链都失败：抛 LLMCallError（带逐次尝试明细），由 harness 决定怎么对用户交代。

为什么重试安全：模型调用本身无副作用，且上一次即使「实际成功但响应丢了」，
重试拿到的也只是新的建议，工具还一条都没执行，不会重复扣数据。
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable
from collections.abc import Sequence

from langchain_core.messages import AIMessage, BaseMessage

from .base import BaseLLM

# 可重试的 HTTP 状态码：408 超时、409 冲突、429 限流、5xx 服务端
_RETRYABLE_STATUS = {408, 409, 429}
# 状态码拿不到时退回字符串判断（不同 SDK 抛的异常类型不统一）
_RETRYABLE_HINTS = (
    "timeout", "timed out", "connection", "connect", "reset by peer",
    "broken pipe", "temporarily", "unavailable", "eof", "overloaded",
    " 429", " 500", " 502", " 503", " 504",
)


def _status_code(exc: BaseException) -> int | None:
    """尽量从异常里挖出 HTTP 状态码（httpx / openai / requests 各有各的挂法）。"""
    code = getattr(exc, "status_code", None)
    if isinstance(code, int):
        return code
    resp = getattr(exc, "response", None)
    code = getattr(resp, "status_code", None)
    if isinstance(code, int):
        return code
    return None


def is_retryable(exc: BaseException) -> bool:
    """这个异常重试同一个模型有没有意义。"""
    code = _status_code(exc)
    if code is not None:
        return code in _RETRYABLE_STATUS or code >= 500
    if isinstance(exc, (TimeoutError, ConnectionError, BrokenPipeError, EOFError)):
        return True
    name = type(exc).__name__.lower()
    if "timeout" in name or "connect" in name:
        return True
    msg = f" {str(exc).lower()}"
    return any(h in msg for h in _RETRYABLE_HINTS)


@dataclass
class RetryPolicy:
    """每个模型最多尝试 attempts 次，第 n 次失败后等 base_delay * factor^(n-1) 秒。"""

    attempts: int = 2
    base_delay: float = 0.8
    factor: float = 2.0

    def delay(self, failed_times: int) -> float:
        if self.base_delay <= 0:
            return 0.0
        return self.base_delay * (self.factor ** max(0, failed_times - 1))


class LLMCallError(RuntimeError):
    """整条模型链都失败。attempts 是逐次尝试的明细，供 trace / 告警使用。"""

    def __init__(self, attempts: list[dict[str, Any]], message: str = ""):
        self.attempts = attempts
        models = sorted({a.get("model", "") for a in attempts if a.get("model")})
        super().__init__(message or f"模型调用失败（尝试过 {', '.join(models) or '未知模型'}）")

    @property
    def retryable(self) -> bool:
        """最后一次失败是否属于「服务暂时不可用」类（决定给用户哪档话术）。"""
        return bool(self.attempts) and bool(self.attempts[-1].get("retryable"))

    @property
    def models(self) -> list[str]:
        seen: list[str] = []
        for a in self.attempts:
            m = a.get("model", "")
            if m and m not in seen:
                seen.append(m)
        return seen


class ResilientLLM(BaseLLM):
    """把「主模型 + 若干降级模型 + 重试策略」包装成一个 BaseLLM。

    name 返回**本次实际生效**的模型（降级了就返回降级模型名），
    这样 trace、usage 记账、上下文窗口判定都不会被主模型名骗到。
    """

    def __init__(
        self,
        primary: BaseLLM,
        fallbacks: Sequence[BaseLLM] = (),
        policy: RetryPolicy | None = None,
        context_window: int | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._chain: list[BaseLLM] = [primary, *list(fallbacks or ())]
        self._policy = policy or RetryPolicy()
        self._window = int(context_window) if context_window else None
        self._on_event = on_event
        self._active_name = primary.name

    # ---- BaseLLM 接口 ----

    @property
    def name(self) -> str:
        return self._active_name

    @property
    def context_window(self) -> int | None:
        return self._window

    @property
    def chain_names(self) -> list[str]:
        return [m.name for m in self._chain]

    def bind_tools(self, tools: Sequence[dict]) -> "ResilientLLM":
        # 必须广播：降级模型拿不到 schema 就完全不会产生 tool_calls，降级等于失去工具能力
        for m in self._chain:
            m.bind_tools(tools)
        return self

    def invoke(self, messages: Sequence[BaseMessage], **kwargs: Any) -> AIMessage:
        attempts: list[dict[str, Any]] = []

        for idx, model in enumerate(self._chain):
            for attempt in range(1, self._policy.attempts + 1):
                started = time.perf_counter()
                try:
                    msg = model.invoke(messages, **kwargs)
                except Exception as exc:  # noqa: BLE001 —— 这里就要吃掉，统一记明细
                    retryable = is_retryable(exc)
                    record = {
                        "model": model.name,
                        "phase": "primary" if idx == 0 else f"fallback{idx}",
                        "attempt": attempt,
                        "exception_type": type(exc).__name__,
                        "message": str(exc)[:500],
                        "elapsed_ms": int((time.perf_counter() - started) * 1000),
                        "retryable": retryable,
                    }
                    attempts.append(record)
                    self._emit({"kind": "attempt", **record})
                    # 不可重试 = 换模型才有意义；还留在这个模型上只是浪费调用
                    if not retryable:
                        break
                    if attempt < self._policy.attempts:
                        wait = self._policy.delay(attempt)
                        self._emit({"kind": "backoff", "model": model.name, "seconds": wait})
                        time.sleep(wait)
                    continue

                # 成功：把「实际是谁答的」写进 response_metadata，让上层的记账和 trace 有据可查
                self._active_name = model.name
                if idx > 0:
                    self._emit({"kind": "degraded", "model": model.name})
                meta = dict(getattr(msg, "response_metadata", {}) or {})
                meta["llm_used"] = model.name
                meta["llm_chain_attempts"] = len(attempts) + 1
                meta["llm_degraded"] = idx > 0
                try:
                    msg.response_metadata = meta
                except Exception:  # noqa: BLE001 —— 个别实现只读，退回拷贝一份
                    msg = msg.model_copy(update={"response_metadata": meta})
                return msg

        raise LLMCallError(attempts)

    # ---- 内部 ----

    def _emit(self, event: dict[str, Any]) -> None:
        if self._on_event:
            try:
                self._on_event(event)
            except Exception:  # noqa: BLE001 —— 观测回调不许影响主流程
                pass

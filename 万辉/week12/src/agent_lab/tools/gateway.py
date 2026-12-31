"""工具网关：在真实 Provider 外面统一做校验、超时、截断、错误分类与审计。

职责边界：
- Provider 只负责「怎么把一次调用送到数据源并拿回文本」；
- Gateway 负责「模型能调哪些工具、参数是否合法、超时多久、返回多长、失败怎么归类」。

harness 只认 ToolProvider 协议（openai_tools + call），所以循环不需要知道
背后是 MCP、HTTP 还是回放；换 Provider 时只在构造网关时换入参。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
from typing import Any, Iterable

from pydantic import ValidationError

from . import catalog

log = logging.getLogger(__name__)


def _args_hash(args: Any) -> str:
    raw = json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _classify_exception(exc: Exception) -> str:
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return "timeout"
    text = str(exc).lower()
    if any(k in text for k in ("401", "403", "unauthorized", "forbidden", "permission", "scope")):
        return "auth"
    if any(k in text for k in ("404", "not found", "not_found")):
        return "not_found"
    if any(k in text for k in ("connection", "closed", "refused", "reset", "broken pipe", "transport")):
        return "transport"
    return "upstream"


class ToolGateway:
    """ToolProvider 的装饰器：把原始 provider 包装成可控、可观测的工具入口。"""

    def __init__(
        self,
        provider: Any,
        *,
        allowed_tools: Iterable[str] | None = None,
        extra_specs: Iterable[catalog.ToolSpec] | None = None,
        timeout_s: float | None = None,
        max_result_chars: int | None = None,
    ):
        self.provider = provider
        self.name = getattr(provider, "name", "tools")

        extra = list(extra_specs or ())
        known_order = list(catalog.all_specs()) + [
            spec for spec in extra if spec.name not in catalog.CATALOG
        ]
        known = {spec.name: spec for spec in known_order}

        names = list(allowed_tools) if allowed_tools is not None else None
        unknown = sorted(set(names or ()) - set(known))
        if unknown:
            raise ValueError(f"未知工具：{', '.join(unknown)}")
        if names is None:
            self._specs = known_order
        else:
            selected: list[catalog.ToolSpec] = []
            seen: set[str] = set()
            for n in names:
                if n in seen:
                    continue
                seen.add(n)
                selected.append(known[n])
            self._specs = selected
        self._spec_map = {spec.name: spec for spec in self._specs}
        self.allowed_tools = [spec.name for spec in self._specs]
        self.timeout_s = float(
            timeout_s if timeout_s is not None else os.getenv("TOOL_TIMEOUT_S", "30")
        )
        self.max_result_chars = int(
            max_result_chars
            if max_result_chars is not None
            else os.getenv("TOOL_RESULT_MAX_CHARS", "8000")
        )

    def openai_tools(self) -> list[dict[str, Any]]:
        # 只把目录中允许的只读工具交给模型，不把 MCP server 的全部工具裸暴露出去
        return [spec.openai_schema() for spec in self._specs]

    async def call(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()

        def elapsed() -> int:
            return int((time.perf_counter() - started) * 1000)

        spec = self._spec_map.get(tool_name)
        if spec is None or tool_name not in self.allowed_tools:
            return {
                "ok": False,
                "content": f"工具 {tool_name} 未在当前工具集合中开放。下一步：只调用工具清单中已提供的工具。",
                "error_type": "not_found",
                "latency_ms": 0,
            }

        try:
            normalized_args = spec.validate_args(args)
        except (ValidationError, ValueError) as exc:
            detail = str(exc)
            if isinstance(exc, ValidationError):
                detail = "；".join(
                    f"{'.'.join(str(x) for x in err['loc']) or 'args'}: {err['msg']}"
                    for err in exc.errors()
                )
            log.warning(
                "tool validation failed tool=%s args_hash=%s detail=%s",
                tool_name, _args_hash(args), detail,
            )
            return {
                "ok": False,
                "content": (
                    f"工具 {tool_name} 参数校验失败：{detail}。\n"
                    "下一步：按工具参数说明修正后重新调用，不要原样重发。\n"
                    "注意：这是参数问题，不代表数据不存在；不要据此编造结果。"
                ),
                "error_type": "validation",
                "latency_ms": elapsed(),
            }

        try:
            raw = await asyncio.wait_for(
                self.provider.call(tool_name, normalized_args),
                timeout=self.timeout_s,
            )
        except (asyncio.TimeoutError, TimeoutError):
            res = {
                "ok": False,
                "content": (
                    f"工具 {tool_name} 调用超时（超过 {self.timeout_s:g}s）。\n"
                    "下一步：不要原样重试；缩小查询范围或稍后再试。\n"
                    "注意：这是调用超时，不代表数据不存在；不要据此编造结果。"
                ),
                "error_type": "timeout",
                "latency_ms": elapsed(),
            }
            self._audit(tool_name, normalized_args, res)
            return res
        except Exception as exc:
            res = {
                "ok": False,
                "content": (
                    f"工具 {tool_name} 调用异常：{type(exc).__name__}: {exc}。\n"
                    "下一步：检查参数与数据源状态，必要时换一个工具。\n"
                    "注意：这是调用问题，不代表数据不存在；不要据此编造结果。"
                ),
                "error_type": _classify_exception(exc),
                "latency_ms": elapsed(),
            }
            self._audit(tool_name, normalized_args, res)
            return res

        if not isinstance(raw, dict):
            raw = {
                "ok": False,
                "content": f"工具 {tool_name} 返回格式异常：{type(raw).__name__}",
                "error_type": "upstream",
                "latency_ms": elapsed(),
            }

        ok = bool(raw.get("ok"))
        content = raw.get("content")
        if not isinstance(content, str):
            content = "" if content is None else json.dumps(content, ensure_ascii=False, default=str)
        original_len = len(content)
        if original_len > self.max_result_chars:
            content = (
                content[: self.max_result_chars]
                + f"\n…（结果已截断，原长 {original_len} 字符，仅保留前 {self.max_result_chars} 字符）"
            )
        if not content:
            content = "（工具返回空内容）" if ok else "（工具调用失败，未返回详情）"

        res = {
            "ok": ok,
            "content": content,
            "error_type": raw.get("error_type") if not ok else None,
            "latency_ms": elapsed(),
        }
        if not res["ok"] and not res["error_type"]:
            res["error_type"] = "upstream"
        if raw.get("artifact_id"):
            res["artifact_id"] = raw["artifact_id"]

        self._audit(tool_name, normalized_args, res)
        return res

    @staticmethod
    def _audit(tool_name: str, args: dict[str, Any], res: dict[str, Any]) -> None:
        # 审计只记参数哈希与结果摘要，不把完整参数/返回内容刷进日志
        log.info(
            "tool call name=%s args_hash=%s ok=%s error_type=%s latency_ms=%d",
            tool_name, _args_hash(args), bool(res.get("ok")),
            res.get("error_type"), int(res.get("latency_ms") or 0),
        )

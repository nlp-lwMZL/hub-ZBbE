"""
llm.py — OpenAI 兼容对话模型客户端（支持 Function Calling）。

环境变量（标准写法，换任何兼容服务都不用改代码）：
  LLM_API_KEY          模型 Key（也接受 DEEPSEEK_API_KEY）
  LLM_BASE_URL         默认 https://api.deepseek.com
  LLM_MODEL            默认 deepseek-v4-flash
  LLM_EXTRA_HEADERS    可选，JSON 字符串（部分网关需要额外请求头时用环境变量传，不写死在代码里）
  LLM_DISABLE_THINKING 设为 1 时通过 extra_body 关闭推理模型思考（思考 token 吃光 max_tokens 会返回空正文）
  LLM_TIMEOUT          单次请求超时秒数，默认 120
"""

from __future__ import annotations

import json
import os
import time
from functools import lru_cache

from openai import OpenAI


class LLMConfigError(RuntimeError):
    """启动或配置阶段就能发现的错误（如没配 Key），提前给出可读提示。"""


def _flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise LLMConfigError(
            "未配置模型 Key：请设置环境变量 LLM_API_KEY（或 DEEPSEEK_API_KEY）。\n"
            "  离线看效果：python main.py --mock --offline（不联网、不调用模型，演示完整技能流程）\n"
            "  只跑不花一分钱自检：python offline_selfcheck.py"
        )
    base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip() or "https://api.deepseek.com"
    headers: dict = {}
    raw = os.getenv("LLM_EXTRA_HEADERS", "").strip()
    if raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                headers = {str(k): str(v) for k, v in parsed.items()}
        except json.JSONDecodeError as e:
            raise LLMConfigError(f"LLM_EXTRA_HEADERS 不是合法 JSON：{e}") from e
    timeout = float(os.getenv("LLM_TIMEOUT", "120"))
    return OpenAI(api_key=api_key, base_url=base_url, default_headers=headers or None, timeout=timeout)


def get_model() -> str:
    return os.getenv("LLM_MODEL", "deepseek-v4-flash").strip() or "deepseek-v4-flash"


def chat(messages: list[dict], tools: list[dict] | None = None,
         *, temperature: float = 0.0, max_tokens: int = 4096) -> tuple[object, dict]:
    """调用一次 chat completions，返回 (message 对象, usage 统计)。

    容错要点：
      1. 推理模型（如 deepseek 系列推理版本）会先输出思考 token。max_tokens 给太小（比如 512）
         会被思考吃光，content 变成空串——这里默认给到 4096，并在空正文时给出明确错误提示。
      2. 对超时、限流、5xx 自动重试 2 次（指数退避）；401/402 这类鉴权/余额问题不重试，直接报错。
    """
    client = get_client()
    kwargs: dict = {
        "model": get_model(),
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    if _flag("LLM_DISABLE_THINKING"):
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

    last_err: Exception | None = None
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(**kwargs)
            if not getattr(resp, "choices", None):
                raise RuntimeError("模型接口返回 choices 为空（上游限流或服务抖动）")
            choice = resp.choices[0]
            msg = choice.message
            content = (getattr(msg, "content", None) or "").strip()
            tcs = getattr(msg, "tool_calls", None) or []
            if not content and not tcs:
                finish = getattr(choice, "finish_reason", "")
                raise RuntimeError(
                    f"模型返回空正文（finish_reason={finish}）。若是推理模型，思考可能吃光了 max_tokens："
                    "请把 max_tokens 调大或设置 LLM_DISABLE_THINKING=1 后重试。"
                )
            u = resp.usage
            details = getattr(u, "completion_tokens_details", None)
            reasoning_tok = (getattr(details, "reasoning_tokens", 0) or 0) if details is not None else 0
            # DeepSeek 官方接口会返回 prompt_cache_hit_tokens（命中上下文缓存的部分，计费低很多），
            # 其他 OpenAI 兼容服务若没这个字段就记 0，不影响主流程。
            usage = {
                "prompt": getattr(u, "prompt_tokens", 0) or 0,
                "completion": getattr(u, "completion_tokens", 0) or 0,
                "total": getattr(u, "total_tokens", 0) or 0,
                "cache_hit": getattr(u, "prompt_cache_hit_tokens", 0) or 0,
                "cache_miss": getattr(u, "prompt_cache_miss_tokens", 0) or 0,
                "reasoning": reasoning_tok,
            }
            return msg, usage
        except Exception as e:
            last_err = e
            status = getattr(e, "status_code", None)
            # 400 参数错误、401 鉴权失败、402 欠费：重试无意义，直接抛出由上层展示
            if status in (400, 401, 402, 403):
                hint = {
                    400: "请求参数不被服务端接受（可检查模型名是否支持 Function Calling，或设 LLM_DISABLE_THINKING=1）",
                    401: "API Key 无效或未设置，请检查 LLM_API_KEY / DEEPSEEK_API_KEY",
                    402: "账户余额不足",
                    403: "请求被服务端拒绝（权限或内容策略）",
                }[status]
                raise LLMConfigError(f"[HTTP {status}] {hint}\n原始错误：{e}") from e
            if attempt < 2:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise RuntimeError(
                f"模型调用重试 3 次仍失败（若是公司/学校网络 HTTPS 证书报错，请换直连网络或设置 REQUESTS_CA_BUNDLE）：{type(e).__name__}: {e}"
            ) from e

    raise RuntimeError(f"模型调用失败：{last_err}")

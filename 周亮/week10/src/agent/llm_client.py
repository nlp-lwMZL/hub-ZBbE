"""
统一的 LLM 客户端（移植自课程 common/llm_client.py，加了 LLM_FAKE 模式）。

设计原则：
  1. 只依赖 OpenAI 兼容接口，base_url / api_key / model 全走环境变量——
     换服务商不用改代码；
  2. **LLM_FAKE=1 时完全不发请求**，返回可预测的假响应。
     这是从 week9 reactagent 作业继承的思路：没有 key 也要能验证 Agent 循环、
     工具路由、轨迹记录是否正确。真机调用是最后一步，不是前置条件。
  3. temperature 默认 0：同一问题同一轨迹，演示和评测才稳定。

环境变量：
  LLM_API_KEY / DEEPSEEK_API_KEY    必填之一（FAKE 模式除外）
  LLM_BASE_URL                      默认 https://api.deepseek.com
  LLM_MODEL                         默认 deepseek-chat
  LLM_FAKE                          1 = 假模式，不发网络请求
  LLM_EXTRA_HEADERS                 可选 JSON，部分网关需要
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from types import SimpleNamespace

from openai import OpenAI


class LLMConfigError(RuntimeError):
    pass


def fake_mode() -> bool:
    return os.getenv("LLM_FAKE", "").strip().lower() in {"1", "true", "yes", "on"}


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise LLMConfigError(
            "未配置 API Key。设置 DEEPSEEK_API_KEY，或设 LLM_FAKE=1 走无网络验证模式。"
        )
    base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
    extra_headers = {}
    raw = os.getenv("LLM_EXTRA_HEADERS", "").strip()
    if raw:
        try:
            extra_headers = json.loads(raw)
        except json.JSONDecodeError as e:
            raise LLMConfigError(f"LLM_EXTRA_HEADERS 不是合法 JSON: {e}") from e
    return OpenAI(api_key=api_key, base_url=base_url, default_headers=extra_headers or None)


def get_model() -> str:
    return os.getenv("LLM_MODEL", "deepseek-chat")


def _fake_response(messages: list[dict], tools: list[dict] | None) -> SimpleNamespace:
    """无 key 时的可预测响应：按问题内容决定调哪个工具，跑完一轮后收尾。

    这不是"假装模型很聪明"，而是验证三件事：
      1. ReAct 循环能跑（调工具 → 回填观察 → 再问 → 收尾）
      2. 工具路由正确（精确编号走 lookup_cve，语义走 search_kb）
      3. 轨迹字段完整
    """
    user_q = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            user_q = m.get("content", "")
            break
    has_tool_result = any(m.get("role") == "tool" for m in messages)

    # 已经有工具观察了 → 收尾回答，不再调工具
    if has_tool_result:
        msg = SimpleNamespace(
            content="【FAKE 回答】已根据工具返回的证据整理答案。（LLM_FAKE=1，未调用真实模型）",
            tool_calls=None,
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)],
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=20))

    # 还没有工具观察 → 按关键词决定第一个工具
    import re
    if re.search(r"CVE-\d{4}-\d+|T\d{4}", user_q, re.I):
        name, args = "lookup_cve", {"identifier": (re.search(r"CVE-\d{4}-\d+|T\d{4}", user_q, re.I) or []).group(0)}
    elif any(k in user_q.lower() for k in ("最近", "最新", "上周", "今天")):
        name, args = "search_web", {"query": user_q}
    else:
        name, args = "search_kb", {"query": user_q, "top_k": 5}

    tc = SimpleNamespace(
        id="fake_call_1", type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(args, ensure_ascii=False)),
    )
    msg = SimpleNamespace(content="", tool_calls=[tc])
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)],
                           usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))


def chat(messages: list[dict], tools: list[dict] | None = None,
         temperature: float = 0.0) -> tuple[object, dict]:
    if fake_mode():
        resp = _fake_response(messages, tools)
        usage = {"prompt": 10, "completion": 20}
        return resp.choices[0].message, usage

    client = get_client()
    kwargs = {"model": get_model(), "messages": messages, "temperature": temperature}
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"

    resp = client.chat.completions.create(**kwargs)
    if not getattr(resp, "choices", None):
        reason = getattr(resp, "error", None) or "choices 为空（上游未返回候选）"
        raise RuntimeError(f"模型返回异常：{reason}")
    usage = {
        "prompt": getattr(resp.usage, "prompt_tokens", 0) or 0,
        "completion": getattr(resp.usage, "completion_tokens", 0) or 0,
    }
    return resp.choices[0].message, usage

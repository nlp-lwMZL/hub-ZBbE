"""
对话模型客户端（OpenAI 兼容）。

和上一份作业里的同名文件保持一套写法，原因只有一个：**换服务商不改代码**。
base_url / api_key / model 全部走环境变量，默认值就是 DeepSeek 官方地址。

环境变量：

    LLM_API_KEY        必填；也接受 DEEPSEEK_API_KEY
    LLM_BASE_URL       默认 https://api.deepseek.com
    LLM_MODEL          默认 deepseek-v4-flash
    LLM_EXTRA_HEADERS  可选，JSON 字符串。部分网关需要额外请求头，用环境变量传，
                       不要写进代码——交付物里出现内网地址是最常见的失误
    LLM_DISABLE_THINKING  设 1 时关掉推理模型的思考模式

两个默认值不是随手写的：

  temperature=0    这一讲要演示「同一个问题、同一条轨迹」，温度高了每跑一次结果都不同，
                   学生会以为是 Agent 不稳定。
  max_tokens=2048  推理模型先吐思考 token 再吐正文。额度给小了，思考吃完额度，
                   正文变成空字符串——不报错，只是答不出来，很难排查。
"""

from __future__ import annotations

import json
import os
from functools import lru_cache

from openai import OpenAI


class LLMConfigError(RuntimeError):
    """缺配置时在启动阶段就报错，而不是等到调用时变成一个看不懂的 401。"""


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise LLMConfigError(
            "没有配置对话模型的 Key。请设置 LLM_API_KEY（或 DEEPSEEK_API_KEY）后重试。\n"
            "  只想看示例题和检索计划：python agent.py --list-examples\n"
            "  想不花钱验证链路：python agent.py --example q_doc_billing --offline"
        )

    base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")

    extra_headers: dict = {}
    raw = os.getenv("LLM_EXTRA_HEADERS", "").strip()
    if raw:
        try:
            extra_headers = json.loads(raw)
        except json.JSONDecodeError as e:
            raise LLMConfigError(f"LLM_EXTRA_HEADERS 不是合法 JSON：{e}") from e

    return OpenAI(api_key=api_key, base_url=base_url,
                  default_headers=extra_headers or None)


def get_model() -> str:
    return os.getenv("LLM_MODEL", "deepseek-v4-flash")


def _extra_body() -> dict:
    """关思考模式的写法（vLLM / 部分网关认这个字段；不认的会忽略，不会报错）。"""
    if not _env_flag("LLM_DISABLE_THINKING"):
        return {}
    return {"chat_template_kwargs": {"enable_thinking": False}}


def chat(messages: list[dict], tools: list[dict] | None = None,
         temperature: float = 0.0, max_tokens: int = 2048):
    """
    一次对话调用，返回 (message, usage)。

    带 tools 时模型可能返回 `tool_calls`（这一步它「决定去搜」），
    也可能直接给正文（这一步它「决定直接答」）。两种都由调用方处理。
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

    extra = _extra_body()
    if extra:
        kwargs["extra_body"] = extra

    resp = client.chat.completions.create(**kwargs)

    if not getattr(resp, "choices", None):
        # 网关偶发返回 200 但 choices 为空（限流、内容审核、上游抖动）。
        # 在这里拦住，给出「返回体不对」，而不是让上层收到一个 NoneType 的 TypeError。
        raise RuntimeError("模型返回体异常：choices 为空（上游未返回候选）")

    message = resp.choices[0].message
    usage = {
        "prompt": getattr(resp.usage, "prompt_tokens", 0) or 0,
        "completion": getattr(resp.usage, "completion_tokens", 0) or 0,
    }
    return message, usage

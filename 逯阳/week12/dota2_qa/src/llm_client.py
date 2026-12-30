"""
LLM 客户端（DeepSeek，OpenAI 兼容接口）。

和 market_research 那版的关键差别：**返回 finish_reason**。

为什么必须返回：那一版只返回 content，模型被 max_tokens 截断时完全静默，
报告最后一段直接消失。实测过两次历史产物都断在句中（1,317 / 1,280 字符）。
这里把 finish_reason 交给上层，上层才能判断「是不是被截了、要不要续写」。
"""
import os
import time
import logging

from openai import OpenAI

from env_load import load_env

load_env()
logger = logging.getLogger(__name__)

DEEPSEEK_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"

_client = None


def get_client() -> OpenAI:
    global _client
    if _client is None:
        key = os.getenv("DEEPSEEK_API_KEY")
        if not key:
            raise EnvironmentError("请设置 DEEPSEEK_API_KEY（或在项目根 .env 里写）")
        _client = OpenAI(api_key=key, base_url=DEEPSEEK_URL)
    return _client


def llm_chat(system: str, user: str, *, temperature: float = 0.0,
             max_tokens: int = 1024, stop=None, retries: int = 3) -> dict:
    """
    单轮对话。返回 {content, finish_reason, usage}。
    stop 用于 ReAct 在 Observation 前截断，避免模型自己编造工具结果。
    """
    last = None
    for attempt in range(retries):
        try:
            resp = get_client().chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                temperature=temperature, max_tokens=max_tokens, stop=stop)
            ch = resp.choices[0]
            return {
                "content": ch.message.content or "",
                "finish_reason": ch.finish_reason,
                "usage": resp.usage.model_dump() if resp.usage else {},
            }
        except Exception as e:
            last = e
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
            logger.warning(f"LLM 重试({attempt + 1}): {str(e)[:80]}")
    raise last

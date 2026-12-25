"""token 计量：真实 usage 优先，估算只补「上次调用之后新增的那部分」。

为什么不自己精确分词：项目没有 tokenizer，为 qwen3 引 tiktoken 对中文并不准。
模型每次返回都带真实 usage（ollama 的 prompt_eval_count / OpenAI 兼容接口的
usage.prompt_tokens），这才是「这一次真的送进去多少 token」的唯一权威数字。
所以：
    - 有上一次调用的真实 usage → 用它 + 其后新增消息的估算增量（增量通常就是
      刚产生的那几条工具结果，估算误差不会累积）；
    - 没有任何真实 usage（本轮第一次调用）→ 整段估算，仅用于决定要不要先压一次。

窗口大小也不猜：ollama 走 /api/show 读模型自带的 context_length，deepseek 走
内置表；查不到才回退到保守值，并且把来源标签一起返回，便于轨迹排查。
"""
from __future__ import annotations

import json
import urllib.request
from typing import Any, Sequence

# 每条消息的协议开销（role、分隔符等），粗估即可
MESSAGE_OVERHEAD = 6

# 查不到模型信息时的保守窗口：宁可早压，也不要让服务端静默截断
OLLAMA_FALLBACK_WINDOW = 4096
DEEPSEEK_WINDOW = 128000

# ollama 里 num_ctx 会按窗口预分配 KV cache，过大在小显存机器上会 OOM；
# 默认给 8192 封顶，可用 CLI / 构造参数覆盖。
NUM_CTX_CAP = 8192

_window_cache: dict[str, int] = {}


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF        # 基本汉字
        or 0x3400 <= code <= 0x4DBF     # 扩展 A
        or 0x3000 <= code <= 0x303F     # 中文标点
        or 0xFF00 <= code <= 0xFFEF     # 全角字符
    )


def estimate_tokens(text: str) -> int:
    """字符估算：CJK 约 0.7 token/字，其余约 3.5 字符/token。

    单条消息的开销记在 MESSAGE_OVERHEAD；这里对非空文本至少算 1 token，
    免得极短内容被抹成 0、让「只压长结果」的阈值判断失真。
    """
    body = text or ""
    if not body:
        return 0
    cjk = sum(1 for ch in body if _is_cjk(ch))
    other = len(body) - cjk
    return max(1, int(cjk * 0.7 + other / 3.5))


def count_messages(messages: Sequence[Any], start: int = 0) -> int:
    """估算 messages[start:] 的 token 总量（含每条消息的固定开销）。"""
    total = 0
    for msg in list(messages)[start:]:
        total += MESSAGE_OVERHEAD
        total += estimate_tokens(_message_text(msg))
    return total


def _message_text(msg: Any) -> str:
    """把一条消息压成用于计量的纯文本（含 tool_calls 的参数）。"""
    parts: list[str] = []
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        parts.append(content)
    elif content:
        parts.append(str(content))
    for call in getattr(msg, "tool_calls", None) or []:
        parts.append(str(call.get("name") or ""))
        args = call.get("args")
        if args:
            parts.append(json.dumps(args, ensure_ascii=False))
    return "\n".join(p for p in parts if p)


def extract_prompt_tokens(ai_msg: Any) -> int | None:
    """从模型返回里取真实的输入 token 数；取不到返回 None。

    覆盖三种来源：
        LangChain 统一字段 usage_metadata['input_tokens']
        ollama 原始字段 response_metadata['prompt_eval_count']
        OpenAI 兼容字段 response_metadata['usage']['prompt_tokens']
    """
    usage = getattr(ai_msg, "usage_metadata", None) or {}
    value = usage.get("input_tokens") if isinstance(usage, dict) else None
    if value:
        return int(value)

    meta = getattr(ai_msg, "response_metadata", None) or {}
    if not isinstance(meta, dict):
        return None
    for key in ("prompt_eval_count", "prompt_tokens"):
        if meta.get(key):
            return int(meta[key])
    nested = meta.get("usage") or {}
    if isinstance(nested, dict) and nested.get("prompt_tokens"):
        return int(nested["prompt_tokens"])
    return None


def extract_usage(ai_msg: Any) -> dict[str, int]:
    """从模型返回里取本次调用的 token 用量，取不到的项记 0。

    只做归一化，不做估算：没有真实 usage 就记 0，避免把「猜出来的数」
    混进预算基线里。三者能凑出总数时才算总数。
    """
    usage = getattr(ai_msg, "usage_metadata", None) or {}
    meta = getattr(ai_msg, "response_metadata", None) or {}
    if not isinstance(meta, dict):
        meta = {}
    nested = meta.get("usage") if isinstance(meta.get("usage"), dict) else {}

    def pick(source: dict, *keys: str) -> int:
        for key in keys:
            try:
                value = int(source.get(key) or 0)
            except (TypeError, ValueError):
                continue
            if value:
                return value
        return 0

    input_tokens = pick(usage, "input_tokens") or extract_prompt_tokens(ai_msg) or 0
    output_tokens = (
        pick(usage, "output_tokens")
        or pick(meta, "eval_count", "completion_tokens")
        or pick(nested, "completion_tokens")
    )
    total_tokens = pick(usage, "total_tokens") or pick(meta, "total_tokens") or pick(nested, "total_tokens")
    if not total_tokens:
        total_tokens = input_tokens + output_tokens
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


def _ollama_context_length(base_url: str, model: str, timeout: float = 3.0) -> int | None:
    """GET /api/show 读 model_info 里的 *.context_length。"""
    key = f"{base_url}|{model}"
    if key in _window_cache:
        return _window_cache[key]

    url = base_url.rstrip("/") + "/api/show"
    payload = json.dumps({"model": model}).encode("utf-8")
    req = urllib.request.Request(url, data=payload,
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:  # noqa: BLE001 —— 服务没起/模型不存在都不该让 agent 构造失败
        return None

    info = data.get("model_info") or {}
    best = None
    for name, value in info.items():
        if name.endswith(".context_length") and isinstance(value, int) and value > 0:
            best = value if best is None else max(best, value)
    if best:
        _window_cache[key] = best
    return best


def resolve_context_window(
    model_mode: str,
    model_name: str = "",
    base_url: str | None = None,
) -> tuple[int, str]:
    """返回 (窗口 token 数, 来源)。来源用于轨迹：model / table / fallback。"""
    if model_mode == "ollama":
        window = _ollama_context_length(base_url or "http://127.0.0.1:11434", model_name or "")
        if window:
            return window, "model"
        return OLLAMA_FALLBACK_WINDOW, "fallback"
    if model_mode == "deepseek":
        return DEEPSEEK_WINDOW, "table"
    return OLLAMA_FALLBACK_WINDOW, "fallback"

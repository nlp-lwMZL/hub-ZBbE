"""
检索器的持有者 + 「检索结果怎么拼成给模型的文本」。

这个模块只剩两件事被别处用到：

1. `get_retriever()`：检索器（索引 + embedding 模型）在进程里只加载一次。
   冷启动要几十秒，如果每次查询都新建，演示就没法看。`tools/rag.py` 的 search_report 工具用它。
2. `build_messages()` 等：把检索结果拼成系统提示 + 用户消息。评测（eval/rag_eval.py、
   eval/graph_eval.py 的对照）和 knowledge/summarize.py 用它，保证「评测算的」和「生成用的」是同一份文本。

`_LOCK` 把检索串行化：embedding 模型不是线程安全的，服务用线程池跑请求，
两个请求同时编码会报 dtype 不一致的错。单用户演示场景下串行不影响体验。
"""

from __future__ import annotations

import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INDEX = ROOT / "data" / "cetc" / "index_qwen3"

_RETRIEVER = None
_LOCK = threading.Lock()


def get_retriever(index_dir: Path | None = None):
    """索引与 embedding 模型只加载一次（冷启动数十秒，热查询几百毫秒）。"""
    global _RETRIEVER
    if _RETRIEVER is None:
        from knowledge.retrieve import Retriever
        _RETRIEVER = Retriever(Path(index_dir or DEFAULT_INDEX))
    return _RETRIEVER


def build_context(hits: list[dict], per_chunk: int = 800) -> str:
    """把检索结果拼成给 LLM 的上下文。与 eval/rag_eval.py 的口径保持一致。

    注意取的是 full（完整原文）：preview 只是摘要，截断过。
    """
    parts = []
    for h in hits:
        body = h.get("full") or h.get("content") or h.get("preview") or ""
        parts.append(f"[{h['company']} {h['year']} 第{h['page']}页]\n{body[:per_chunk]}")
    return "资料：\n\n" + "\n\n---\n\n".join(parts)


# 系统提示只在这里定义一次：评测展示的、真正发给模型的，必须是同一份字符串。
# 如果别处另抄一份，改了提示词就会出现「看到的说辞和实际发的不是一回事」。
SYSTEM_PROMPT = """你是投研问答助手。只能依据下面提供的资料回答，遵守四条：
1. 资料里没有的信息，明确说「资料中没有」，不要用记忆补充。
2. 引用时写明「公司 年份 第N页」。
3. 涉及股价、涨跌预测、买卖建议，一律说明无法提供。
4. 用纯文本作答，不要用 markdown 标记（如 **加粗**、# 标题、`代码`），展示端不渲染它们。"""

USER_TEMPLATE = "{ctx}\n\n问题：{question}\n\n请依据资料作答。"


def build_messages(question: str, hits: list[dict], per_chunk: int = 800) -> dict:
    """
    组装最终**注入模型的完整文本**（系统提示 + 用户消息）。

    返回三段：
      system   系统提示（约束「只用资料/给页码/不给建议」）
      user     用户消息（资料 + 问题 + 作答要求）
      context  其中「资料」那一段，单独返回便于对照
    """
    ctx = build_context(hits, per_chunk)
    user = USER_TEMPLATE.format(ctx=ctx, question=question)
    return {
        "system": SYSTEM_PROMPT,
        "user": user,
        "context": ctx,
        "system_chars": len(SYSTEM_PROMPT),
        "user_chars": len(user),
        "context_chars": len(ctx),
        "total_chars": len(SYSTEM_PROMPT) + len(user),
    }

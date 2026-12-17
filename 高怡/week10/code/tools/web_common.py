"""联网检索工具的客户端与渲染。

目前只有一个检索工具 web_search（DeepSeek 内置 deepseek_web_search），
这里放它的实现细节与给模型读的紧凑渲染。
"""
from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage

from mode.deepseek_web_llm import DEFAULT_MODEL, build_web_llm, extract_web_evidence


class BuiltinSearch:
    """嵌套请求调 DeepSeek 内置联网检索（请求里不带客户端函数工具，避免 400）。"""

    def __init__(self, model: str = DEFAULT_MODEL, thinking: str = "disabled",
                 temperature: float = 0.1) -> None:
        self.model = model
        self.thinking = thinking
        self._llm = build_web_llm(model=model, thinking=thinking, temperature=temperature)

    def search(self, query: str, count: int = 12) -> dict[str, Any]:
        ai_msg = self._llm.invoke([HumanMessage(content=query)])
        evidence = extract_web_evidence(ai_msg)
        return {
            "backend": "builtin",
            "query": query,
            "queries": evidence["queries"],
            "sources": evidence["sources"][:count],
            "server_tool_use": evidence["server_tool_use"],
            "answer": ai_msg.content,
        }


# ============================================================================
# 渲染（给模型读的紧凑文本）
# ============================================================================

def render_search(raw: dict[str, Any]) -> str:
    sources = raw.get("sources") or []
    queries = raw.get("queries") or [raw.get("query", "")]
    lines = [
        f"检索后端：{raw.get('backend', '?')}",
        f"实际查询：{' | '.join(q for q in queries if q)}",
        f"结果条数：{len(sources)}",
        "",
    ]
    for index, source in enumerate(sources, 1):
        header = f"[{index}] {(source.get('title') or '').strip()[:80]}"
        meta = []
        if source.get("site_name"):
            meta.append(source["site_name"])
        if source.get("published_at"):
            meta.append(str(source["published_at"]))
        if meta:
            header += f"（{'，'.join(meta)}）"
        lines.append(header)
        lines.append(f"    URL: {source.get('url', '')}")
        snippet = (source.get("snippet") or "").replace("\n", " ").strip()
        if snippet:
            lines.append(f"    摘要: {snippet[:400]}")
        lines.append("")
    if not sources:
        lines.append("（没有检索到任何结果，请调整查询词后重试）")
    return "\n".join(lines)

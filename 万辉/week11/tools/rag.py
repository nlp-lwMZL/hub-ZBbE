"""
RAG 检索工具：在年报语料里按问题检索最相关的段落。

它和 query_graph 是知识层的两个查询工具。它把 knowledge/retrieve.py 的检索能力
包装成 Agent 可调用的形态，返回带页码的片段——这是「可核验」的前提。

为什么返回值要带页码、公司、年份：
  模型拿到片段后会引用。如果只给一段文字，它只能编一个来源；
  给了「公司 年份 第N页」，引用才可核验，溯源率才测得出来。

为什么每段都截到 400 字：
  返回的片段是直接进上下文的，每一段都要按 token 付钱。模型靠片段开头判断「是不是我要的」，
  需要整节原文时另有 read_report_section，所以这里不必把整段都带上。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_INDEX = ROOT / "data" / "cetc" / "index_qwen3"

# 索引加载一次就复用：每次查询都重建索引会慢到没法演示（实测冷启动 20 秒以上）
_RETRIEVER = None


def _get_retriever(index_dir: Path | None = None):
    """复用 knowledge.pipeline 的单例：它那边已经带了并发锁与「只加载一次」的语义。"""
    from knowledge.pipeline import get_retriever
    return get_retriever(index_dir)


def search_report(query: str, company: str = "", year: str = "", top_k: int = 5,
                  mode: str = "hybrid") -> dict:
    """
    在年报里检索。

    company / year 走的是 FAISS 前置过滤（不是先取再筛），
    否则会拿到别家公司的同名字段——数字看着对、来源是错的。
    """
    t0 = time.perf_counter()
    if not (query or "").strip():
        return {"ok": False, "content": "query 不能为空", "error_type": "bad_args",
                "latency_ms": 0, "data": None}

    top_k = max(1, min(int(top_k or 5), 10))
    mode = mode if mode in ("vector", "bm25", "hybrid") else "hybrid"

    # 公司名与年份不要写进 query：这两个参数会走元数据前置过滤，
    # 留在文本里反而把封面页（通篇都是公司名年份）顶到前面。
    # 工具描述里提示了这一点，但模型不一定照做，所以改写还会兜一层。
    try:
        # 检索要串行（embedding 模型线程不安全）：与 pipeline 共用同一把锁。
        # 并发进 encode 会报 "mat1 and mat2 same dtype, float != BFloat16"。
        from knowledge.pipeline import _LOCK
        r = _get_retriever()
        with _LOCK:
            hits = r.search(query, top_k=top_k, company=company or None,
                            year=str(year) if year else None, mode=mode)
    except FileNotFoundError as e:
        return {"ok": False, "content": f"索引不存在：{e}。先跑 knowledge/index.py",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
    except Exception as e:
        return {"ok": False, "content": f"检索失败：{type(e).__name__}: {e}",
                "error_type": "exec_error",
                "latency_ms": int((time.perf_counter() - t0) * 1000), "data": None}

    ms = int((time.perf_counter() - t0) * 1000)
    if not hits:
        # 「查不到」（empty）与「接口坏了」（exec_error）必须分开措辞：
        # 前者让模型如实说没有，后者让模型知道是工具的问题、可以重试或换路。
        # 混成一句「失败」，模型通常会去编一个答案。
        scope = "".join([f"（限定 {company}）" if company else "",
                         f"（限定 {year} 年）" if year else ""])
        return {"ok": True, "error_type": "empty", "latency_ms": ms,
                "content": f"在该语料中未检索到与「{query}」相关的段落{scope}。"
                           f"可能是语料里没有这份资料，或问题超出了年报范围。"
                           f"不要用记忆补充，如实说明查不到。",
                "data": {"hits": []}}

    # 返回的每一段都带「公司 年份 页码」：模型要靠它写引用，
    # 只给正文的话它只能编一个来源，溯源率就无从判起。
    lines = [f"检索到 {len(hits)} 段（mode={mode}）："]
    for h in hits:
        snippet = h["content"].replace("\n", " ")[:400]
        lines.append(f"[{h['rank']}] {h['company']} {h['year']} 第{h['page']}页  "
                     f"score={h['score']:.4f}\n{snippet}")
    lines.append("引用时必须写明「公司 年份 第N页」；只依据以上片段回答。")

    return {
        "ok": True, "error_type": None, "latency_ms": ms,
        "content": "\n\n".join(lines),
        "data": {"hits": hits, "mode": mode, "query": query},
    }

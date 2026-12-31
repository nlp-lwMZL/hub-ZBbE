"""
年报检索工具：按问题找段落。

返回的每一段都带「公司 年份 页码 章节」——这是「可核验」的前提：
   只给一段文字，模型只能编一个来源；给了页码，引用才查得回去。
"""

from __future__ import annotations

import time

from common import corpus
from .base import ok


def search_report(query: str, company: str = "", year: str = "", top_k: int = 5) -> dict:
    """
    在演示语料里按问题检索最相关的段落。

    company / year 是过滤条件，不要写进 query：
    留在文本里反而会把封面页（通篇公司名年份）顶到前面。
    """
    t0 = time.perf_counter()
    if not (query or "").strip():
        return err("query 不能为空", "bad_args", t0)
    hits = corpus.search(query, company=company, year=str(year or ""), top_k=top_k)
    if not hits:
        return ok(f"查不到与「{query}」相关的段落（company={company or '全部'}，year={year or '全部'}）。"
                  "请如实说明查不到，不要用记忆补充。", t0, data=[])
    lines = []
    for i, h in enumerate(hits, 1):
        lines.append(f"[{i}] {h['company']} {h['year']}年 第{h['page']}页 · {h['section']}\n    {h['text']}")
    return ok("\n".join(lines), t0, data=hits)

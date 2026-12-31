"""
图谱工具：查控股关系这类「要走图才能答」的问题。

和 search_report 的分工：
   search_report 答单点事实（某个数字在哪一页）；
   query_graph 答关系（谁控制谁、谁和谁同属一个集团）。
"""

from __future__ import annotations

import time

from common import corpus
from .base import err, ok


def query_graph(question: str, year: str = "") -> dict:
    t0 = time.perf_counter()
    if not (question or "").strip():
        return err("question 不能为空", "bad_args", t0)
    edges = corpus.query_graph(question, year=str(year or ""))
    if not edges:
        return ok("图谱里没有与问句中实体直接相连的边（实体没认出来，或该年份没有披露）。", t0, data=[])
    lines = []
    for e in edges:
        page = f"第{e['page']}页" if e["page"] else "页码未定位"
        y = e["year"] or "年份未标注"
        lines.append(f"{e['src']} -[{e['rel']}]-> {e['dst']}（{e['doc']} {y}，{page}）"
                     f"\n    证据：{e['evidence']}")
    return ok("\n".join(lines), t0, data=edges)

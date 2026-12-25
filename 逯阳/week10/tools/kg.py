"""
图谱工具：在控股关系与关联交易图上查询。

这周的两个工具之一（另一个是 search_report）。它回答的是检索结构上答不了的那类问题：
多跳穿透、聚合全集、时序变化、以及**否证**（「有没有这条关系」）。

为什么用一个工具 + op 参数，而不是拆成四个工具：
  四个工具会让模型在「间接控股股东是谁」和「一共几家」之间选错；
  而这些查询共享同一张图、同一套实体归一逻辑，差别只在「怎么走」。
  一个工具 + 明确的 op 枚举，把选择从「选工具」降级成「选参数」，错得更少。

为什么每条边都带 year 与 page：
  图题要判「路径对不对」，不给页码就没法核验；而且年报里的关系是按年披露的，
  没有 year 就无法回答「三年有没有变化」。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_GRAPH = ROOT / "data" / "cetc" / "graph"

_GRAPH = None


def _get_graph(graph_dir: Path | None = None):
    global _GRAPH
    if _GRAPH is None:
        from knowledge.graph_query import GraphQA
        _GRAPH = GraphQA(graph_dir or DEFAULT_GRAPH)
    return _GRAPH


def _short(g, name: str) -> str:
    """
    显示用短名：优先用节点的第一个别名（「萤石网络」），没有别名才用全称。

    为什么值得做：图里存的是工商全称（杭州萤石网络股份有限公司），
    但问句里人说的是「萤石网络」。总结里回全称会让每句话都长一截，
    而且看着不像在回答你问的那个人。
    """
    try:
        n = g.nodes.get(name) or {}
        al = [a for a in (n.get("aliases") or []) if a]
        if al:
            return al[0]
    except Exception:
        pass
    return name


def _fmt_edge(e: dict, g=None) -> str:
    """
    一条边的可读形式：源 -[关系]-> 目标（年份，第几页）。

    这里刻意区分三种情况，不把「没有」伪装成有：
      · page 是正数      → 「第 N 页」
      · page 是 0        → 「页码未定位」：这批边来自名单枚举或人工核对表，原文里没有单页出处
      · year 是空字符串  → 「年份未标注」：人工核对补的边，年报原文没有逐年披露
    课上讲图谱也要讲这个：109 条边里 84 条没有单页出处，
    所以「每条边都带 page」是目标而不是现状，这两个字段的覆盖率要单独报。
    """
    y = str(e.get("year") or "").strip() or "年份未标注"
    pg = e.get("page")
    if pg is None:
        pg = e.get("page_num")
    page_txt = f"第 {pg} 页" if isinstance(pg, int) and pg > 0 else "页码未定位"
    amt = e.get("amount_yuan")
    tail = f"，金额 {amt:,.2f} 元" if isinstance(amt, (int, float)) and amt else ""
    src = _short(g, e["src"]) if g is not None else e["src"]
    dst = _short(g, e["dst"]) if g is not None else e["dst"]
    return f"{src} -[{e['rel']}]-> {dst}（{y}，{page_txt}{tail}）"


def _coverage(edges: list[dict]) -> dict:
    """
    这批边的「可核验程度」。

    为什么要报这个：课上会讲「每条边必须带 year + page，否则引用无法核验」，
    但当前数据里 109 条边有 84 条 page=0（来自名单枚举与人工核对），
    3 条没有 year。把覆盖率报出来，才不至于让学生以为现状已经完美。
    """
    n = len(edges) or 1
    with_page = sum(1 for e in edges if isinstance(e.get("page"), int) and e["page"] > 0)
    with_year = sum(1 for e in edges if str(e.get("year") or "").strip())
    return {"total": len(edges), "with_page": with_page, "with_year": with_year,
            "page_rate": round(with_page / n, 3), "year_rate": round(with_year / n, 3)}


def _cypher(op: str, company: str = "", party: str = "",
            group: str = "中国电子科技集团有限公司", years: list | None = None) -> str:
    """
    给出这个 op 对应的 Cypher 语句——课上用来讲「图查询和检索的本质区别」。

    检索那边输入是**一句自然语言**，模型/编码器去猜「哪几段像答案」；
    图这边输入是**一条结构化的查询语句**，问什么就查什么，不问就不会返回。
    这也是为什么否证题只能用图：Cypher 能表达「不存在」，相似度检索不能。

    注意：当前实现查的是内存图（knowledge/graph_query.py），并不真的连 Neo4j；
    这段 Cypher 是等价的「如果入库了会怎么写」，用于教学对照，
    可直接粘到 Neo4j Browser（edge 表已带 src/rel/dst/year/page 属性）。
    """
    y = ""
    if years:
        ys = ",".join(f"'{x}'" for x in years)
        y = f" AND r.year IN [{ys}]"

    if op == "chain":
        return (
            f"// 往上追 {company or '<company>'} 的控股链，最多 5 跳\n"
            f"MATCH path = (c {{name: '{company or '<company>'}'}})"
            f"<-[:CONTROL|INDIRECT_CONTROL|ULTIMATE_CONTROL*1..5]-(up)\n"
            f"RETURN path, [r IN relationships(path) | r.year] AS years,\n"
            f"       [r IN relationships(path) | r.page] AS pages\n"
            f"ORDER BY length(path) DESC"
        )
    if op == "listed":
        return (
            f"// {group} 控制的上市公司名单，按年分组\n"
            f"MATCH (g {{name: '{group}'}})-[r:LISTED_UNDER]->(c)\n"
            f"RETURN r.year AS year, collect(c.name) AS listed, count(c) AS n\n"
            f"ORDER BY year"
        )
    if op == "related":
        who = " / ".join(x for x in (company, party) if x) or "<company> / <party>"
        return (
            f"// {who} 之间的关联交易（可按年过滤）\n"
            f"MATCH (a)-[r:RELATED_SALE|RELATED_PURCHASE|RELATED_LEASE]->(b)\n"
            f"WHERE (a.name = '{company or '<company>'}'"
            + (f" AND b.name = '{party}'" if party else "")
            + f"){y}\n"
            f"RETURN a.name AS src, type(r) AS rel, b.name AS dst,\n"
            f"       r.year AS year, r.page AS page, r.amount_yuan AS amount\n"
            f"ORDER BY year, amount DESC"
        )
    # exists：否证
    return (
        f"// 否证：{company or '<a>'} 与 {party or '<b>'} 之间有没有直接边\n"
        f"MATCH (a {{name: '{company or '<a>'}'}})-[r]-(b {{name: '{party or '<b>'}'}})\n"
        f"RETURN type(r) AS rel, r.year AS year, r.page AS page\n"
        f"// 返回空集 = 不存在这条关系（这是检索表达不了的）"
    )


OPS = ("chain", "listed", "related", "exists")


# ---------------------------------------------------------------- 问题 → 结构化查询
#
# 课上不手写 Text2Cypher，但「自然语言问题怎么变成 op + 参数」这件事必须讲。
# 这里用**规则路由**，不调 LLM：可复现、可解释、每次结果一样。
# 每条规则都把「命中了哪个词」记下来，页面上直接显示依据，避免变成黑盒。
#
# 规则的顺序很重要：「国睿和四创之间有没有关联交易」同时命中「有没有」与「关联交易」，
# 但用户问的是**存在性**，所以要判成 exists 而不是 related。
_OP_RULES = [
    # (op, 关键词列表, 说明)
    ("exists", ["有没有", "是否有", "是否", "存在", "直接关联", "有没有直接"], "在问「有没有这条关系」→ 否证"),
    ("listed", ["几家", "多少个", "哪些上市公司", "名单", "一共", "共计", "全部上市公司"], "在问「有哪些 / 一共几家」→ 聚合"),
    ("chain", ["间接控股", "最终实控", "实际控制人", "控股股东", "控制链", "穿透", "往上追", "上层"], "在问「谁控股 / 穿透到顶」→ 多跳"),
    ("related", ["关联交易", "关联销售", "关联采购", "租赁", "交易金额", "往来"], "在问「交易与金额」→ 时序"),
]


def _all_names(g) -> list[tuple[str, str]]:
    """
    把图里的「名字/别名」摊平成 (可匹配串, 正式名) 列表，按长度倒序。

    为什么要别名：问句里人说「中国电科」「海康威视」「太极股份」，
    而图里存的是「中国电子科技集团有限公司」这种全称。
    """
    out: list[tuple[str, str]] = []
    for nid, n in g.nodes.items():
        out.append((nid, nid))
        for a in (n.get("aliases") or []):
            if a:
                out.append((a, nid))
        if n.get("name") and n["name"] != nid:
            out.append((n["name"], nid))
    # 长的先匹配，避免「太极」把「太极计算机股份有限公司」吃掉
    return sorted(set(out), key=lambda x: -len(x[0]))


def route_question(question: str, graph_dir: Path | None = None) -> dict:
    """
    把一句自然语言问题路由成 {op, company, party, years}，并给出判断依据。

    返回里的 matched / reason 是给页面展示的：
    学生要能看到「为什么这句话被理解成 listed 而不是 chain」。
    """
    import re
    q = (question or "").strip()
    if not q:
        return {"ok": False, "error": "问题为空"}

    op, reason = "", ""
    for cand, kws, why in _OP_RULES:
        hit = next((k for k in kws if k in q), "")
        if hit:
            op, reason = cand, f"命中「{hit}」：{why}"
            break
    if not op:
        # 兜底：提到「控股/关系」当多跳，否则按聚合名单（最常见的一类）
        op = "chain" if ("控股" in q or "关系" in q) else "listed"
        reason = "没有命中明确关键词，按默认判断（可手动改上面的下拉框）"

    # 认公司：用图里的名字与别名
    companies: list[str] = []
    matched_words: list[str] = []
    try:
        g = _get_graph(graph_dir)
        for word, canonical in _all_names(g):
            if word and word in q and canonical not in companies:
                companies.append(canonical)
                matched_words.append(word)
    except Exception:
        pass

    # 年份：先认「2023到2025」「2023-2025」这种区间，再收单个年份。
    # 不展开区间的话，问「2023 到 2025 年的关联交易」只会查首尾两年，中间一年漏掉。
    years: list[str] = []
    for a, b in re.findall(r"(20\d{2})\s*(?:到|至|-|~|—)\s*(20\d{2})", q):
        lo, hi = sorted((int(a), int(b)))
        years.extend(str(y) for y in range(lo, hi + 1))
    years.extend(re.findall(r"20\d{2}", q))
    years = sorted(set(years))

    company = companies[0] if companies else ""
    party = companies[1] if len(companies) > 1 else ""
    # 只说了一个公司却在问「有没有关系」，把 group 当另一方没意义；
    # 这里保持 party 为空，工具会提示缺参数，页面据此提示用户补。
    return {
        "ok": True, "op": op, "company": company, "party": party,
        "years": years or None,
        "reason": reason, "matched_names": matched_words,
        "n_companies": len(companies),
    }


def query_graph(op: str, company: str = "", party: str = "",
                group: str = "中国电子科技集团有限公司", years: list | None = None) -> dict:
    """
    op 取值：
      chain   往上追控股链（company 必填）→ 多跳穿透题
      listed  某集团控制的上市公司名单（group 可选）→ 聚合全集题
      related 公司与某关联方之间的交易（company / party 可选）→ 时序题
      exists  两家公司之间有没有直接关系（company + party 必填）→ 否证题
    """
    t0 = time.perf_counter()
    op = (op or "").strip().lower()
    if op not in OPS:
        return {"ok": False, "error_type": "bad_args", "latency_ms": 0,
                "content": f"op 必须是 {'/'.join(OPS)} 之一，收到的是 {op!r}", "data": None}

    try:
        g = _get_graph()
    except Exception as e:
        return {"ok": False, "error_type": "exec_error", "latency_ms": 0,
                "content": f"图谱加载失败：{type(e).__name__}: {e}。"
                           f"先跑 knowledge/extract_graph.py 生成 data/cetc/graph/",
                "data": None}

    ms = lambda: int((time.perf_counter() - t0) * 1000)  # noqa: E731

    # 这次查询「问了什么」：结构化参数 + 等价的 Cypher 语句，页面要一起显示
    query_desc = {
        "op": op,
        "params": {k: v for k, v in
                    {"company": company, "party": party,
                     "group": group if op == "listed" else "",
                     "years": years}.items() if v},
        "cypher": _cypher(op, company, party, group, years),
    }

    try:
        if op == "chain":
            if not company:
                return {"ok": False, "error_type": "bad_args", "latency_ms": ms(),
                        "content": "chain 需要 company 参数", "data": None}
            paths = g.chain_to_ultimate(company)
            if not paths:
                return {"ok": True, "error_type": "empty", "latency_ms": ms(),
                        "content": f"图里没有查到「{_short(g, company)}」向上的控股关系。",
                        "data": {"paths": []}}
            # 最长的那条就是完整穿透链，课上用它讲「跳数」
            best = paths[0]
            lines = [f"「{_short(g, company)}」向上的控股链共 {len(paths)} 条走法，最长 {len(best)} 跳："]
            for i, e in enumerate(best, 1):
                lines.append(f"  {i}. {_fmt_edge(e, g)}")
            if len(paths) > 1:
                lines.append(f"另有多条更短的走法（ULTIMATE_CONTROL 会跳过中间层），"
                             f"说明同一条链可以直接连、也可以穿透连。")
            return {"ok": True, "error_type": None, "latency_ms": ms(),
                    "content": "\n".join(lines),
                    # edges 与 best 都给：前端画表用 edges，讲解用 best（最长链）
                    "data": {"paths": paths, "best": best, "edges": best,
                             "coverage": _coverage(best), "query": query_desc}}

        if op == "listed":
            edges = g.listed_under(group)
            if not edges:
                return {"ok": True, "error_type": "empty", "latency_ms": ms(),
                        "content": f"图里没有「{_short(g, group)}」控制的上市公司名单。",
                        "data": {"edges": []}}
            by_year: dict[str, set] = {}
            for e in edges:
                by_year.setdefault(str(e.get("year") or "?"), set()).add(e["dst"])
            yrs = sorted(by_year)
            lines = [f"「{_short(g, group)}」控制的上市公司名单（按年，共 {len(edges)} 条边）："]
            for y in yrs:
                names = sorted(by_year[y])
                lines.append(f"  {y} 年（{len(names)} 家）：" + "、".join(names))
            if len({len(v) for v in by_year.values()}) == 1 and len(yrs) > 1:
                lines.append(f"各年家数一致，名单三年没有变化。")
            else:
                lines.append("各年家数不同，名单有增减——回答这类问题必须按年比对，不能合并成一份。")
            lines.append("注意：这份名单抄自某一份年报的原文「实际控制人控制的**其他**上市公司共 18 家」，"
                         "「其他」排除的是**写这句话的那家公司自己**（当前语料里是太极股份），"
                         "同门的海康威视、萤石网络仍在这 18 家里。"
                         "把它当成 18+1 会多算一家。")
            return {"ok": True, "error_type": None, "latency_ms": ms(),
                    "content": "\n".join(lines),
                    "data": {"by_year": {k: sorted(v) for k, v in by_year.items()},
                             "edges": edges, "coverage": _coverage(edges), "query": query_desc}}

        if op == "related":
            rows = g.related_tx(company, party, years=years)
            if not rows:
                who = " / ".join(_short(g, x) for x in [company, party] if x)
                return {"ok": True, "error_type": "empty", "latency_ms": ms(),
                        "content": f"图里没有 {who or '该组合'} 之间的关联交易记录。"
                                   f"如果问题问的是「有没有」，这就是「没有」。",
                        "data": {"edges": []}}
            lines = [f"共 {len(rows)} 条关联交易："]
            for e in sorted(rows, key=lambda x: (str(x.get("year")), x["dst"])):
                lines.append("  " + _fmt_edge(e, g))
            return {"ok": True, "error_type": None, "latency_ms": ms(),
                    "content": "\n".join(lines),
                    "data": {"edges": rows, "coverage": _coverage(rows), "query": query_desc}}

        # op == "exists"：否证
        if not (company and party):
            return {"ok": False, "error_type": "bad_args", "latency_ms": ms(),
                    "content": "exists 需要 company 与 party 两个参数", "data": None}
        edges = g.has_direct_edge(company, party)
        if edges:
            lines = [f"有直接关系，共 {len(edges)} 条："] + ["  " + _fmt_edge(e, g) for e in edges]
            return {"ok": True, "error_type": None, "latency_ms": ms(),
                    "content": "\n".join(lines),
                    "data": {"exists": True, "edges": edges, "coverage": _coverage(edges), "query": query_desc}}
        return {"ok": True, "error_type": None, "latency_ms": ms(),
                "content": f"没有：图里「{_short(g, company)}」与「{_short(g, party)}」之间不存在直接边"
                           f"（不等于完全不相关，只是没有直接控股或关联交易关系）。"
                           f"这是结构化的「不存在」——检索回答不了这类问题，"
                           f"它永远只能返回最相似的几条。",
                "data": {"exists": False, "edges": [], "query": query_desc}}

    except Exception as e:
        return {"ok": False, "error_type": "exec_error", "latency_ms": ms(),
                "content": f"图查询异常：{type(e).__name__}: {e}", "data": None}

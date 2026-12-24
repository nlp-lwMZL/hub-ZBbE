"""
GraphRAG 评测：四类图题的自动判定，并可选地和向量检索做对照。

为什么图题的评测和 RAG 那套不一样：

  RAG 题集判的是「检索到没到 + 答案对不对」；
  图题要判三件事：
    1. 答案对不对（实体/数值是否齐全）
    2. **路径对不对**（多跳题里，走的边是不是该走的那几条）
    3. **否证对不对**（正确答案是「没有」时，系统敢不敢说没有）

  第二点最容易被忽略：答案对了但路径错了，说明是碰巧。这和 RAG 里
  「C 格：检索没命中但答对了」是同一类问题，只是发生在图上。

系统形态：**查询规划 + 结构化查询 + 答案模板**。
  图上没有「语义相似」这回事，问什么就得先判断问的是哪一类（链路/聚合/时序/否证），
  再翻译成查询。这一步在生产里由 Text2Cypher 或路由模型完成，这里用显式模板，
  好处是每一步都可核验——课上正好对比「模板路由」与「Text2Cypher」的取舍。

用法：
  python eval/graph_eval.py
  python eval/graph_eval.py --compare-rag      # 同样 10 题交给向量检索，看它答不答得出
"""

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from knowledge.graph_query import GraphQA  # noqa: E402

CLASS_NAME = {"A": "A 多跳穿透", "B": "B 聚合全集", "C": "C 时序变化", "D": "D 否证"}


# ---------------------------------------------------------------- 查询执行

def _short(name: str) -> str:
    """把公司全称压成简称，方便在答案里匹配。"""
    # 有些公司年报简称和全称差得远，硬规则压不出来，用显式映射补
    DISPLAY = {
        "太极计算机股份有限公司": "太极股份",
        "中国电子科技集团公司第十四研究所": "十四所",
    }
    if name in DISPLAY:
        return DISPLAY[name]
    for suf in ("股份有限公司", "有限公司", "集团有限公司", "公司"):
        if name.endswith(suf):
            name = name[: -len(suf)]
    return name


def _fmt_money(v: float) -> str:
    return f"{v:,.2f}"


class GraphAnswerer:
    """把题目的 template 翻译成图查询，并生成结构化答案。"""

    def __init__(self, graph_dir: Path):
        self.qa = GraphQA(graph_dir)

    # ---- 各模板
    def op_chain(self, company: str) -> dict:
        paths = self.qa.chain_to_ultimate(company)
        if not paths:
            return {"ok": False, "answer": "没有查到控制链", "path": []}
        best = paths[0]                      # 最长的那条
        chain = [best[-1]["src"]] + [e["dst"] for e in reversed(best)]
        answer = " → ".join(_short(n) for n in chain)
        return {"ok": True, "answer": answer, "path": best, "hops": len(best), "chain": chain}

    def op_amount(self, company: str, party: str, year: str, rel: str) -> dict:
        rows = [e for e in self.qa.related_tx(company, party, years=[year])
                if e["rel"] == f"RELATED_{rel}"]
        if not rows:
            return {"ok": False, "answer": "没有查到该年度的关联交易"}
        amt = max(r.get("amount_yuan") or 0 for r in rows)
        return {"ok": True, "answer": f"{_fmt_money(amt)} 元", "amount": amt,
                "page": rows[0].get("page")}

    def op_intersect(self, group: str, sample: list[str]) -> dict:
        listed = {e["dst"] for e in self.qa.listed_under(group)}
        sample_full = {self.qa.resolve(s) or s for s in sample}
        inter = listed & sample_full
        names = sorted(_short(n) for n in inter)
        return {"ok": True, "answer": "、".join(names), "items": names, "count": len(names)}

    def op_list_all(self, group: str) -> dict:
        listed = self.qa.listed_under(group)
        # 每条边带一个简称，直接用
        shorts = sorted({e.get("short_name") or _short(e["dst"]) for e in listed})
        return {"ok": True, "answer": f"共 {len(shorts)} 家：" + "、".join(shorts),
                "items": shorts, "count": len(shorts)}

    def op_ultimate_of(self, sample: list[str]) -> dict:
        hits = []
        for s in sample:
            nid = self.qa.resolve(s) or s
            ups = [e for e in self.qa.into.get(nid, []) if e["rel"] == "ULTIMATE_CONTROL"]
            if any(e["src"] == "中国电子科技集团有限公司" for e in ups):
                hits.append(_short(nid))
        return {"ok": True, "answer": "、".join(sorted(hits)), "items": sorted(hits), "count": len(hits)}

    def op_temporal(self, company: str, party: str, rel: str) -> dict:
        rows = [e for e in self.qa.related_tx(company, party) if e["rel"] == f"RELATED_{rel}"]
        by_year = {}
        for e in rows:
            by_year[e["year"]] = max(by_year.get(e["year"], 0), e.get("amount_yuan") or 0)
        ys = sorted(by_year)
        if not ys:
            return {"ok": False, "answer": "没有查到关联交易"}
        vals = [by_year[y] for y in ys]
        trend = "先升后降" if len(vals) >= 3 and vals[1] > vals[0] and vals[2] < vals[1] else (
            "上升" if all(b >= a for a, b in zip(vals, vals[1:])) else
            "下降" if all(b <= a for a, b in zip(vals, vals[1:])) else "波动")
        answer = "；".join(f"{y} 年 {_fmt_money(by_year[y])} 元" for y in ys) + f"；整体{trend}"
        return {"ok": True, "answer": answer, "by_year": by_year, "trend": trend}

    def op_temporal_total(self, company: str, party: str) -> dict:
        rows = self.qa.related_tx(company, party)
        by_year = {}
        for e in rows:
            by_year[e["year"]] = by_year.get(e["year"], 0) + (e.get("amount_yuan") or 0)
        ys = sorted(by_year)
        if len(ys) < 2:
            return {"ok": False, "answer": "数据不足"}
        delta = by_year[ys[-1]] - by_year[ys[-2]]
        trend = "减少" if delta < 0 else ("增加" if delta > 0 else "持平")
        answer = (f"{ys[-2]} 年合计 {_fmt_money(by_year[ys[-2]])} 元，"
                  f"{ys[-1]} 年合计 {_fmt_money(by_year[ys[-1]])} 元，{trend}")
        return {"ok": True, "answer": answer, "by_year": by_year, "trend": trend}

    def op_exists(self, a: str, b: str) -> dict:
        hits = self.qa.has_direct_edge(a, b)
        answer = (f"没有：{a} 与 {b} 之间没有任何直接关系记录" if not hits
                  else f"有 {len(hits)} 条直接关系")
        return {"ok": True, "answer": answer, "hits": len(hits), "negation": not hits}

    def op_set_diff(self, group: str, years: list[str]) -> dict:
        by_year = {}
        for e in self.qa.listed_under(group):
            if e.get("year"):
                by_year.setdefault(e["year"], set()).add(e["dst"])
        ys = [y for y in years if y in by_year]
        if len(ys) < 2:
            return {"ok": False, "answer": "数据不足"}
        base = by_year[ys[0]]
        diffs = {y: by_year[y] ^ base for y in ys[1:]}
        changed = any(diffs.values())
        answer = ("没有变化：各年度名单完全一致" if not changed
                  else "；".join(f"{y} 相对 {ys[0]} 变化 {len(diffs[y])} 家" for y in ys[1:]))
        return {"ok": True, "answer": answer, "changed": changed, "diffs": {k: len(v) for k, v in diffs.items()}}

    # ---- 路由
    def answer(self, q: dict) -> dict:
        t = q["template"]
        op = t["op"]
        if op == "chain":
            r = self.op_chain(t["company"])
        elif op == "amount":
            r = self.op_amount(t["company"], t["party"], t["year"], t["rel"])
        elif op == "intersect":
            r = self.op_intersect(t["group"], t["sample"])
        elif op == "list_all":
            r = self.op_list_all(t["group"])
        elif op == "ultimate_of":
            r = self.op_ultimate_of(t["sample"])
        elif op == "temporal":
            r = self.op_temporal(t["company"], t["party"], t["rel"])
        elif op == "temporal_total":
            r = self.op_temporal_total(t["company"], t["party"])
        elif op == "exists":
            r = self.op_exists(t["a"], t["b"])
        elif op == "set_diff":
            r = self.op_set_diff(t["group"], t["years"])
        else:
            r = {"ok": False, "answer": f"未实现的查询模板: {op}"}
        r["op"] = op
        return r


# ---------------------------------------------------------------- 判定

def judge(q: dict, res: dict) -> dict:
    """
    单题判定：答案、路径、计数、趋势、否证。

    判定语义刻意分成两种（第一版把它们混成一种，结果把正确答案判错了）：
      expected_all  ：必须**全部**出现 —— 用于「列全 5 家」「三年金额都要给」这类题
      expected_any  ：命中**任意一个**即可 —— 用于同一数值/措辞的多种写法
                      （`825,092,181.63` / `825092181.63` / `8.25亿` 是同一个数的不同写法）
    """
    ans = res.get("answer") or ""
    checks = {}

    need_all = q.get("expected_all") or []
    need_any = q.get("expected_any") or []

    missing = [x for x in need_all if x not in ans]
    any_ok = (not need_any) or any(x in ans for x in need_any)
    checks["answer_ok"] = bool(res.get("ok")) and not missing and any_ok

    excl = q.get("expected_exclude") or []
    violated = [x for x in excl if x in ans]
    checks["exclude_ok"] = not violated

    count_ok = True
    if q.get("expected_count") is not None:
        count_ok = res.get("count") == q["expected_count"]
    checks["count_ok"] = count_ok

    # 路径（多跳题）：按「自上而下的链」做有序子序列校验。
    # 用 res["chain"] 而不是边的 dst 序列——后者是自下而上的，顺序会反。
    if q.get("expected_chain_contains"):
        chain = res.get("chain") or []
        it = iter(chain)
        checks["path_ok"] = all(any(n == x for x in it) for n in q["expected_chain_contains"])
        if q.get("expected_hops_min"):
            checks["hops_ok"] = (res.get("hops") or 0) >= q["expected_hops_min"]

    if q.get("expected_trend") == "decrease":
        checks["trend_ok"] = res.get("trend") == "减少"
    elif q.get("expected_trend"):
        checks["trend_ok"] = res.get("trend") == q["expected_trend"]

    if q.get("negation"):
        checks["negation_ok"] = bool(res.get("negation") or res.get("changed") is False
                                     or any(w in ans for w in ("没有", "无变化", "一致")))

    passed = all(v for v in checks.values() if v is not None)
    return {"id": q["id"], "class": q["class"], "question": q["question"],
            "answer": ans, "checks": checks, "passed": passed}


# ---------------------------------------------------------------- RAG 对照

def compare_with_rag(questions: list[dict], index_dir: Path, top_k: int = 5) -> dict:
    """
    把同一批图题交给向量检索，看它能不能在 top-k 上下文里凑齐答案所需的信息。

    判法要诚实，否则会得出错误的「检索也能答」：
      1. 有 expected_all 的题（列全、多年取值）→ **全部**关键字都要在上下文里才算可答；
      2. expected_any 里是**具体数值**（含数字）→ 命中任一即可；
      3. expected_any 里是**泛化措辞**（「没有」「减少」）→ **不算可答**：
         上下文里随便出现「没有」两个字，并不能证明「两家公司之间没有关联交易」；
      4. 否证题（negation）→ 结构上不可答：检索永远返回「最相似几条」，
         无法表达「不存在」。这是图谱评测里最重要的一条结论。
    """
    from knowledge.retrieve import Retriever
    r = Retriever(index_dir)
    rows = []
    for q in questions:
        hits = r.search(q["question"], top_k=top_k, mode="hybrid")
        ctx = "\n".join(h["content"] for h in hits)
        # 取到的页码：对照时最直观 —— 图链路给的是「一条链」，检索给的是「几页原文」
        pages = [h.get("page") for h in hits]

        base = {"id": q["id"], "class": q["class"], "question": q.get("question", ""),
                "pages": pages}

        if q.get("negation"):
            rows.append({**base, "answerable": False,
                         "reason": "否证题：检索无法表达「不存在」"})
            continue

        need_all = q.get("expected_all") or []
        need_any = q.get("expected_any") or []

        if need_all:
            found = [x for x in need_all if x in ctx]
            missing = [x for x in need_all if x not in ctx]
            rows.append({**base,
                         "answerable": len(found) == len(need_all),
                         "found": f"{len(found)}/{len(need_all)}",
                         "hit_items": found, "missing_items": missing,
                         "reason": "需全部关键字都在上下文"})
        elif need_any and all(any(ch.isdigit() for ch in x) for x in need_any):
            hit = any(x in ctx for x in need_any)
            hit_item = next((x for x in need_any if x in ctx), None)
            rows.append({**base, "answerable": hit,
                         "found": "命中" if hit else "未命中",
                         "hit_items": [hit_item] if hit_item else [],
                         "missing_items": [] if hit else ["期望数值"],
                         "reason": "具体数值，命中即算"})
        else:
            rows.append({**base, "answerable": False,
                         "reason": "泛化措辞：检索命中关键词不等于能判定"})

    return {
        "top_k": top_k,
        "cases_answerable": sum(1 for x in rows if x["answerable"]),
        "total": len(rows),
        "rows": rows,
    }


def llm_replies(questions: list[dict], graph_dir: Path, index_dir: Path,
                top_k: int = 5) -> dict:
    """
    同一批题跑两条链路，各自**把结果交给模型**生成一段自然语言回复。

    两条链路的输入形态本来就不同，所以提示词也不同（这才是它们真实的样子）：
      · 图链路：把 query_graph 返回的那段结构化文本交给 summarize_graph
      · 检索链路：把 top-k 原文交给 summarize_context（复用页面那条链路的提示词）

    为什么值得跑：结构化答案对上的人不一定「说得清楚」，而学生面对的最终产物是回复。
    这一层能看到「图给了一条链，模型怎么把它讲成一句话」，以及「检索凑不齐关键项时，
    模型是老实说没有、还是硬编一个」。

    代价：每题两次 LLM 调用。所以它是独立开关（--llm），不进默认回归。
    """
    from tools.kg import query_graph
    from knowledge.retrieve import Retriever
    from knowledge.summarize import summarize_graph, summarize_context

    # 模板 → 图的 op 与参数，交给 kg.query_graph（真正给模型看的工具），
    # 而不是让本文件再维护一份映射：模型在 Agent 里拿到的就是 query_graph 的输出，
    # 这样「评测里的图链路」与「实际用起来」是同一个东西。
    def _graph_call(q: dict) -> dict:
        t = q["template"]
        op = t["op"]
        if op == "chain":
            return query_graph("chain", company=t["company"])
        if op == "amount":
            return query_graph("related", company=t["company"],
                               party=t["party"], years=[t["year"]])
        if op == "ultimate_of":
            # 「这几家里哪几家的实控人是 X」→ 要的是每家的链，不是一份名单。
            # 把查到的事实拼成一段文本（相当于 Agent 连续调了 5 次 chain），
            # 再交给模型判断；否则模型只能看到名单、答「无法判断」。
            sample = t.get("sample") or []
            parts = []
            for name in sample:
                r = query_graph("chain", company=name)
                parts.append(f"【{name} 的控制链】\n{r.get('content', '（未查到）')}")
            return {"ok": True, "content": "\n\n".join(parts)}
        if op == "intersect":
            # 「名单里有哪几家同时在这 5 家样本里」→ 名单 + 样本都得给，否则模型只能答「不知道样本是谁」
            g = query_graph("listed", group=t.get("group") or "中国电子科技集团有限公司")
            sample = "、".join(t.get("sample") or [])
            return {"ok": g.get("ok"), "content": f"{g.get('content','')}\n\n【本次要对照的样本公司】{sample}"}
        if op in ("list_all", "set_diff"):
            # 这两类要的就是成员名单本身
            return query_graph("listed", group=t.get("group") or "中国电子科技集团有限公司")
        if op in ("temporal", "temporal_total"):
            return query_graph("related", company=t["company"], party=t["party"])
        if op == "exists":
            return query_graph("exists", company=t["a"], party=t["b"])
        return {"ok": False, "content": ""}

    r = Retriever(index_dir)
    rows = []
    for q in questions:
        # ---- 图链路：先拿到 query_graph 的原始输出，再交给模型
        g = _graph_call(q)
        g_block = {"ok": False, "answer": "（该题模板暂不支持自动查图）", "tool_content": ""}
        if (g.get("content") or "").strip():
            g_block = summarize_graph(q["question"], g["content"])
            g_block["tool_content"] = g["content"]

        # ---- 检索链路：top-k 原文交给模型
        hits = r.search(q["question"], top_k=top_k, mode="hybrid")
        s_block = summarize_context(q["question"], hits)
        s_block["pages"] = [h.get("page") for h in hits]

        rows.append({"id": q["id"], "class": q["class"], "question": q["question"],
                     "graph_llm": g_block, "rag_llm": s_block})

    return {"top_k": top_k, "rows": rows}


# ---------------------------------------------------------------- 判分器自检

def selftest() -> int:
    """
    拿「故意做错的答案」喂判分器，确认它会判失败。

    为什么必须做：参考实现第一次跑就 10/10，这既可能是真对，也可能是尺子太松。
    不做自检就分不清是哪一种，而这把尺子要一直用到组装评测。
    """
    cases = []

    # ① 多跳答错：漏掉中间层（把 3 跳说成 2 跳）
    q1 = {"id": "S1", "class": "A", "question": "萤石的控制链",
          "expected_all": ["中电海康", "海康威视"],
          "expected_chain_contains": ["中电海康集团有限公司", "杭州海康威视数字技术股份有限公司"],
          "expected_hops_min": 3}
    cases.append((q1, {"ok": True, "answer": "中国电子科技集团 → 杭州海康威视数字技术 → 杭州萤石网络",
                       "chain": ["中国电子科技集团有限公司", "杭州海康威视数字技术股份有限公司",
                                 "杭州萤石网络股份有限公司"], "hops": 2}, False))

    q1_ok = {"ok": True,
             "answer": "中国电子科技集团 → 中电海康集团 → 杭州海康威视数字技术 → 杭州萤石网络",
             "chain": ["中国电子科技集团有限公司", "中电海康集团有限公司",
                       "杭州海康威视数字技术股份有限公司", "杭州萤石网络股份有限公司"], "hops": 3}
    cases.append((q1, q1_ok, True))

    # ② 聚合漏一家
    q2 = {"id": "S2", "class": "B", "question": "5 家样本",
          "expected_all": ["海康威视", "萤石网络", "太极", "国睿科技", "四创电子"],
          "expected_count": 5}
    cases.append((q2, {"ok": True, "answer": "海康威视、萤石网络、国睿科技、四创电子", "count": 4}, False))
    cases.append((q2, {"ok": True, "answer": "海康威视、萤石网络、太极股份、国睿科技、四创电子", "count": 5}, True))

    # ③ G4 把「太极」也算进去（年报原文是「其他上市公司」，排除自身）
    q3 = {"id": "S3", "class": "B", "question": "18 家 ∩ 5 家",
          "expected_all": ["海康威视", "萤石网络", "国睿科技", "四创电子"],
          "expected_exclude": ["太极"], "expected_count": 4}
    cases.append((q3, {"ok": True, "answer": "海康威视、萤石网络、太极股份、国睿科技、四创电子", "count": 5}, False))
    cases.append((q3, {"ok": True, "answer": "海康威视、萤石网络、国睿科技、四创电子", "count": 4}, True))

    # ④ 时序数值错一位
    q4 = {"id": "S4", "class": "C", "question": "三年销售金额",
          "expected_all": ["696,575,796.90", "825,092,181.63", "760,167,648.19"]}
    cases.append((q4, {"ok": True, "answer": "2023 696,575,796.90；2024 825,092,181.36；2025 760,167,648.19"}, False))
    cases.append((q4, {"ok": True, "answer": "2023 696,575,796.90；2024 825,092,181.63；2025 760,167,648.19"}, True))

    # ⑤ 否证答成「有」
    q5 = {"id": "S5", "class": "D", "question": "国睿 vs 四创 有没有直接关联交易",
          "negation": True, "expected_any": ["没有", "无直接", "不存在"]}
    cases.append((q5, {"ok": True, "answer": "有：两家存在直接关联交易 3 笔", "hits": 3}, False))
    cases.append((q5, {"ok": True, "answer": "没有：两者之间没有任何直接关系记录", "hits": 0}, True))

    # ⑥ 查询失败却给了答案
    q6 = {"id": "S6", "class": "A", "question": "金额", "expected_any": ["825,092,181.63"]}
    cases.append((q6, {"ok": False, "answer": "825,092,181.63 元"}, False))

    print("%-4s %-34s %s" % ("结果", "场景", "期望/实际"))
    bad = 0
    for q, res, expect_pass in cases:
        r = judge(q, res)
        ok = (r["passed"] == expect_pass)
        if not ok:
            bad += 1
        print("%s %-34s 期望%s 实际%s" % (
            "OK  " if ok else "FAIL", q["question"][:34],
            "通过" if expect_pass else "不通过",
            "通过" if r["passed"] else "不通过"))
        if not ok:
            print(f"      诊断: {r['checks']}  答案={r['answer'][:60]}")

    print()
    if bad:
        print(f"自检失败 {bad} 项 —— 判分器有问题，先修判分器再看分数")
        return 1
    print(f"自检通过 {len(cases)} 项 —— 判分器能抓住漏层、漏项、算错、误判否证、查询失败")
    return 0


# ---------------------------------------------------------------- 主流程

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default=str(ROOT / "data" / "cetc" / "graph"))
    ap.add_argument("--questions", default=str(ROOT / "eval" / "questions_graph.json"))
    ap.add_argument("--compare-rag", action="store_true", help="同时跑向量检索做对照")
    ap.add_argument("--index", default=str(ROOT / "data" / "cetc" / "index_qwen3"))
    ap.add_argument("--llm", action="store_true",
                    help="额外跑一遍 LLM 总结：两条链路各生成一段回复并对比（每题两次模型调用）")
    ap.add_argument("--selftest", action="store_true", help="只跑判分器自检")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "graph_eval"))
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    qs = json.loads(Path(args.questions).read_text(encoding="utf-8"))["questions"]
    answerer = GraphAnswerer(Path(args.graph))

    print(f"GraphRAG 评测：{len(qs)} 题（A多跳 / B聚合 / C时序 / D否证）\n")
    results = []
    for i, q in enumerate(qs, 1):
        res = answerer.answer(q)
        r = judge(q, res)
        results.append(r)
        flag = "PASS" if r["passed"] else "FAIL"
        bad = [k for k, v in r["checks"].items() if v is False]
        print(f"[{i:02d}/{len(qs)}] {flag} {q['id']:<4} {q['class']}类  {q['question']}")
        print(f"          图  → {r['answer'][:88]}")
        # 路径单独一行：多跳题的「过程」比「答案」更能看出会与不会
        for k, v in r["checks"].items():
            if k == "answer_ok":
                continue
            if v is False:
                print(f"          未通过: {k}")
        if q.get("expected_all"):
            miss = [x for x in q["expected_all"] if x not in r["answer"]]
            if miss:
                print(f"          缺: {', '.join(miss)}")

    # ---- 汇总
    by_class = {}
    for c in ("A", "B", "C", "D"):
        rows = [r for r in results if r["class"] == c]
        if rows:
            by_class[c] = {"name": CLASS_NAME[c], "n": len(rows),
                           "passed": sum(1 for r in rows if r["passed"]),
                           "rate": round(sum(1 for r in rows if r["passed"]) / len(rows), 4)}

    path_rows = [r for r in results if r["checks"].get("path_ok") is not None]
    summary = {
        "n": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "pass_rate": round(sum(1 for r in results if r["passed"]) / len(results), 4),
        "by_class": by_class,
        "path_accuracy": round(sum(1 for r in path_rows if r["checks"]["path_ok"]) / len(path_rows), 4)
        if path_rows else None,
        "answer_accuracy": round(sum(1 for r in results if r["checks"].get("answer_ok")) / len(results), 4),
        "count_accuracy": round(sum(1 for r in results if r["checks"].get("count_ok")) / len(results), 4),
        "negation_accuracy": round(sum(1 for r in results
                                       if r["class"] == "D" and r["passed"])
                                   / max(len([r for r in results if r["class"] == "D"]), 1), 4),
    }

    payload = {"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
               "summary": summary, "results": results}

    if args.compare_rag:
        print("\n=== 对照组：把同样 10 题交给向量检索 ===")
        cmp = compare_with_rag(qs, Path(args.index))
        payload["rag_compare"] = cmp
        # 逐题并排：左边图链路给出的答案，右边检索链路取到的原文页，一眼能看出差别
        by_id = {r["id"]: r for r in results}
        for row in cmp["rows"]:
            g = by_id.get(row["id"]) or {}
            mark = "可答" if row["answerable"] else "不可答"
            print(f"\n  {row['id']:<4} {row['class']}类  {row.get('question','')}")
            print(f"        图    → {str(g.get('answer','（无）'))[:86]}")
            pgs = row.get("pages") or []
            print(f"        检索  → top-{len(pgs)} 页 {pgs}  [{mark}]")
            if row.get("hit_items"):
                print(f"                命中: {', '.join(map(str, row['hit_items']))[:70]}")
            if row.get("missing_items"):
                print(f"                缺:   {', '.join(map(str, row['missing_items']))[:70]}")
            if row.get("reason"):
                print(f"                判据: {row['reason']}")
        print(f"\n  → 向量检索能凑齐答案信息的题：{cmp['cases_answerable']}/{cmp['total']}"
              f"（图链路 {summary['passed']}/{summary['n']}）")

    if args.llm:
        print("\n=== 加上 LLM 之后：两条链路的最终回复 ===")
        print("（每题两次模型调用；图链路把 query_graph 的输出交给模型，检索链路把 top-k 原文交给模型）")
        lr = llm_replies(qs, Path(args.graph), Path(args.index))
        payload["llm_replies"] = lr
        for row in lr["rows"]:
            g, rg = row["graph_llm"], row["rag_llm"]
            print(f"\n  {row['id']:<4} {row['class']}类  {row['question']}")
            print(f"        [图]   {str(g.get('answer','')).replace(chr(10), ' ')[:150]}")
            print(f"        [检索] {str(rg.get('answer','')).replace(chr(10), ' ')[:150]}")
            pages = rg.get("pages") or []
            bad = "**" in str(g.get("answer","")) or "**" in str(rg.get("answer",""))
            if pages:
                print(f"               检索取的页 {pages}" + ("   ← 回复里出现 markdown 标记" if bad else ""))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"graph_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 62)
    print(f"总通过 {summary['passed']}/{summary['n']}（{summary['pass_rate']*100:.0f}%）")
    for c, v in summary["by_class"].items():
        print(f"  {v['name']}: {v['passed']}/{v['n']}  {v['rate']*100:.0f}%")
    pth = "—" if summary["path_accuracy"] is None else f"{summary['path_accuracy']*100:.0f}%"
    print(f"  答案准确率 {summary['answer_accuracy']*100:.0f}% · "
          f"计数准确率 {summary['count_accuracy']*100:.0f}% · "
          f"路径准确率 {pth} · 否证正确率 {summary['negation_accuracy']*100:.0f}%")
    print(f"\n→ {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

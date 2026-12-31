"""
六个节点：规划 → 检索（两路并行）→ 分析 → 撰稿 → 审查。

每个节点是一个「状态 → 改动」的函数：
   输入是当前状态，返回的字典只写自己负责的字段。

四处刻意的设计（都是 multi-agent 的要点）：
   1. 检索节点只把「结论 + 出处」写进状态，不把原文整段塞进去——
      这就是子代理「只回结论」：主上下文不被原文撑爆；
   2. 数字不由模型写：模型只能从行项目菜单里挑名字，数字由分析节点从年报里取、
      由计算器算——模型碰不到数字本身；
   3. 审查节点是规则检查，不靠模型自觉：数字必须在证据里找得到，结论必须带出处；
   4. 答不了就拒答：规划阶段先看材料覆盖不覆盖（年份、公司、前瞻性判断），
      覆盖不了就不取数、不撰稿，直接给一句能看懂的「无法回答」。

问题可以是任意的。真模型模式下，规划、挑行项目、撰稿三处由模型决定；
   离线模式下这三处换成确定性的启发式（认公司与年份、按关键词挑行项目、套模板），
   检索、取数、计算、审查本来就是确定性的，所以整张图脱离外网也能跑。
"""

from __future__ import annotations

import json
import re

from common import corpus, llm_client
from tools import calc_tool, graph_tools, report_tools

MAX_LOOPS = 2          # 审查最多退回几次：防止撰稿与审查互相甩锅、无限循环
MAX_ITEMS = 5          # 一次最多取几个行项目：够回答一个问题，再多只是把状态撑大
MAX_EVIDENCE = 12      # 年报检索最多留几条

# 关键词 → 行项目名。离线模式靠它挑行项目；真模型模式下模型没给出可用清单时也用它兜底。
# 每项是 (命中词, 排除词)：出现排除词就不算命中（否则「净资产收益率」会把「净资产」也带进来）。
ITEM_KEYWORDS = {
    "营业收入": (("营业收入", "营收", "收入"), ()),
    "归母净利润": (("净利润", "盈利"), ()),        # 不写「归母」：否则问「归母净资产」会把它也带进来
    "扣非归母净利润": (("扣非",), ()),
    "总资产": (("总资产", "资产规模"), ()),
    "归母净资产": (("净资产",), ("净资产收益率",)),
    "经营活动现金流净额": (("现金流", "经营活动"), ()),
    "研发投入金额": (("研发投入", "研发"), ()),
    "研发投入占营业收入比例": (("研发", "占比", "比例"), ()),
    "研发投入资本化金额": (("资本化",), ()),
    "基本每股收益": (("每股收益", "EPS"), ()),
    "加权平均净资产收益率": (("净资产收益率", "ROE"), ()),
}

# 同一家公司同一年，两个行项目算一个比率：(说明, 分子, 分母, 单位)
RATIOS = [
    ("研发投入占营业收入比例（计算）", "研发投入金额", "营业收入", "%"),
    ("归母净利率（计算）", "归母净利润", "营业收入", "%"),
    ("研发投入资本化率（计算）", "研发投入资本化金额", "研发投入金额", "%"),
]

RELATION_HINTS = ("关系", "控股", "实际控制", "集团", "背景", "母公司", "股东", "谁控制")
COMPARE_HINTS = ("对比", "比较", "相比", "哪家", "谁")
GENERIC_COMPANY = ("公司", "两家", "各自", "它们", "双方", "哪家")
# 前瞻性表述：规划阶段据此拒答，审查阶段据此退回——材料里只有历史数据。
FORWARD_WORDS = ("预计", "预测", "明年", "未来", "将会", "有望")

# 稿子里要核验的数字：带小数点的数值（金额 7,836,223,365.82、每股收益 1.297、百分比 7.53%），含负号。
# 不写死两位小数，否则「1.297」会被截成「1.29」核对；带上负号，正负号写错也能被拦下。
_NUMBER = re.compile(r"-?\d[\d,]*\.\d+%?")

PLAN_PROMPT = """你是投研小组的规划者。材料只有这些公司 {companies} 的 {years} 年年报。
把用户的问题拆成 2 到 3 个子问题，并指出问题问的是哪些公司、哪些年份。
只输出 JSON，不要解释：
{{"companies": ["公司名"], "years": ["年份"], "subquestions": ["子问题1", "子问题2"]}}
公司名和年份只能来自上面的名单；问题没点名公司就填全部公司，没提年份就填最新一年。"""

ITEMS_PROMPT = """你是投研小组的分析师。回答问题需要哪些行项目，只能从下面的菜单里选：
{menu}
只输出 JSON，不要解释：{{"items": ["行项目名", ...]}}
名字必须原样输出；菜单里没有能回答问题的项时输出 {{"items": []}}；最多选 {max_items} 项。"""

WRITER_PROMPT = """你是投研小组的撰稿人。写一段结论，严格遵守：
1. 只用「数字」里给出的数值，原样写，不要换算单位（如亿元）、不要补充别的数字；
2. 每条结论单独一行，以「- 」开头，行尾用「（来源：…）」标注出处
   （公司 年份 年报第N页，或「图谱」，或「按上表数字计算」）；
3. 不写预计、预测、明年这类前瞻性判断；
4. 材料答不了时只输出一行「无法回答：<原因>」，不写任何数字。"""


# ---------------------------------------------------------------- 小工具

def _unit(value: str, label: str) -> str:
    """显示用的单位。百分号已经在数值里就不再加；其余按标签括号里的单位。"""
    if value.endswith("%"):
        return ""
    if "（元/股）" in label:
        return "元/股"
    return "元" if "（元）" in label else ""


def _fmt(value: str, unit: str) -> str:
    return f"{value}{unit}" if unit == "%" else (f"{value} {unit}" if unit else value)


def _num(value: str) -> str:
    """把「7,836,223,365.82」「7.53%」变成计算器能吃的数字串。"""
    return value.replace(",", "").rstrip("%")


def _parse_json(text: str | None) -> dict | None:
    """模型偶尔会在 JSON 前后加解释，取第一个 { 到最后一个 } 之间的部分再解析。"""
    if not text:
        return None
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _best_line(text: str, query: str) -> str:
    """
    从一段原文里挑出最能回答 query 的那一行。

    检索回来的片段是整张表的流水（几百字），直接塞进状态就失去了「只回结论」的意义。
    这里按行拆开、数每个词组命中几个，取命中最多的一行——所以证据是「结论 + 出处」，
    不是「原文 + 出处」。没有哪一行真的在回答这个子问题时返回空（命中少于 2 个词组，
    或覆盖不到问句词组的三成），宁可少给一条，也不给一句不相干的话。
    典型例子：子问题「两家公司是什么关系」在年报里只能命中「公司」「司是」这类词，
    会被丢掉——这个问题本来就该由图谱那一路回答。
    """
    q = {t for t in corpus.tokenize(query) if len(t) >= 2}
    lines = [l.strip() for part in text.split("\n")
             for l in re.split(r"(?<=[。；])", part) if l.strip()]
    best, hits = "", 0
    for l in lines:
        n = sum(1 for t in q if t in corpus.tokenize(l))
        if n > hits or (n == hits and n and len(l) < len(best)):
            best, hits = l, n
    if hits < 2 or hits / max(1, len(q)) < 0.3:
        return ""
    return best[:90] + ("…" if len(best) > 90 else "")


# ---------------------------------------------------------------- 规划

def _unsupported(question: str, detected: list[str]) -> list[str]:
    """问题要的东西，材料里没有的：年份、公司、前瞻性判断。返回给用户看的原因。"""
    out = []
    for y in re.findall(r"20\d{2}", question):
        if y not in corpus.years() and f"{y} 年" not in out:
            out.append(f"{y} 年")
    codes = {d["meta"]["stock_code"] for d in corpus.load_corpus()}
    for code in re.findall(r"(?<!\d)\d{6}(?!\d)", question):
        if code not in codes and f"{code}（材料里没有）" not in out:
            out.append(f"{code}（材料里没有）")
    if not detected and not any(w in question for w in GENERIC_COMPANY):
        out.append("问题没有点名材料里的公司")
    if any(w in question for w in FORWARD_WORDS):
        out.append("前瞻性判断（材料只有历史数据）")
    return out


def _detect_scope(question: str) -> dict:
    """从问题里认出公司与年份（确定性，不靠模型）。没提年份就按最新一年。"""
    companies = corpus.detect_companies(question)
    years = corpus.detect_years(question)
    return {
        "companies": companies or corpus.companies(),
        "years": years or [corpus.years()[-1]],
        "unsupported": _unsupported(question, companies),
    }


def _match_company(name: str) -> str | None:
    """把模型给的公司名对到语料里的公司：全名、股票代码、简称（「太极」对到「太极股份」）。"""
    if len(name) < 2:
        return None
    for doc in corpus.load_corpus():
        meta = doc["meta"]
        if name in (meta["company_name"], meta["stock_code"]) or meta["company_name"].startswith(name):
            return meta["company_name"]
    return None


def _merge_scope(scope: dict, data: dict) -> dict:
    """模型给的公司与年份先对齐到语料，对不上的算「材料覆盖不到」。"""
    unsupported = list(scope["unsupported"])
    companies = []
    for raw in data.get("companies") or []:
        name = str(raw).strip()
        hit = _match_company(name)
        if hit and hit not in companies:
            companies.append(hit)
        elif not hit and name:
            unsupported.append(f"{name}（材料里没有）")
    years = []
    for raw in data.get("years") or []:
        found = re.findall(r"20\d{2}", str(raw))
        y = found[0] if found else ""
        if y in corpus.years() and y not in years:
            years.append(y)
        elif y:
            unsupported.append(f"{y} 年")
    return {"companies": companies or scope["companies"], "years": sorted(years) or scope["years"],
            "unsupported": list(dict.fromkeys(unsupported))}


def _ask_model_plan(question: str) -> dict | None:
    msg, _ = llm_client.chat([
        {"role": "system", "content": PLAN_PROMPT.format(companies="、".join(corpus.companies()),
                                                         years="、".join(corpus.years()))},
        {"role": "user", "content": question},
    ])
    return _parse_json(msg.content)


def _wants_relation(question: str, scope: dict) -> bool:
    """问题想不想知道公司之间的关系（决定要不要拆一个关系子问题）。"""
    if any(w in question for w in RELATION_HINTS):
        return True
    return len(scope["companies"]) > 1 and any(w in question for w in COMPARE_HINTS)


def _menu(scope: dict) -> list[str]:
    """范围内能取到的行项目名（给模型看的菜单，顺序固定）。"""
    got = set()
    for company in scope["companies"]:
        for year in scope["years"]:
            got.update(corpus.available_items(company, year))
    return [n for n in corpus.LINE_ITEMS if n in got]


def _hit(question: str, words: tuple, exclude: tuple) -> bool:
    return any(w in question for w in words) and not any(w in question for w in exclude)


def _ask_model_items(question: str, menu: list[str]) -> dict | None:
    msg, _ = llm_client.chat([
        {"role": "system", "content": ITEMS_PROMPT.format(menu="、".join(menu), max_items=MAX_ITEMS)},
        {"role": "user", "content": question},
    ])
    return _parse_json(msg.content)


def _pick_items(question: str, scope: dict, offline: bool) -> tuple[list[str], str]:
    """挑要取的行项目。返回 (名字列表, 怎么挑的)。模型只能从菜单里挑，挑不到就空。"""
    menu = _menu(scope)
    if not offline:
        data = _ask_model_items(question, menu)
        if data is not None and isinstance(data.get("items"), list):
            by_label = {label: name for name, label in corpus.LINE_ITEMS.items()}
            names = [n if n in menu else by_label.get(n) for n in data["items"]]
            return list(dict.fromkeys(n for n in names if n in menu))[:MAX_ITEMS], "模型从菜单里挑行项目"
        # 模型没给出能解析的清单：退回关键词，别让整张图因为一句格式不对的话停下来。
    names = [n for n in corpus.LINE_ITEMS if n in menu and _hit(question, *ITEM_KEYWORDS[n])]
    return names[:MAX_ITEMS], "按关键词挑行项目"


def _heuristic_plan(question: str, scope: dict) -> list[str]:
    names = _pick_items(question, scope, offline=True)[0]
    plan = [f"各自的{n}是多少？" for n in names[:2]]
    if _wants_relation(question, scope):
        plan.append("这些公司之间是什么关系？")
    return plan


def make_planner(offline: bool):
    def planner(state: dict) -> dict:
        question = state["question"].strip()
        scope = _detect_scope(question)
        plan = None
        if not offline:
            data = _ask_model_plan(question)
            if data:
                scope = _merge_scope(scope, data)
                plan = [str(s).strip() for s in data.get("subquestions") or [] if str(s).strip()][:3]
        if not plan:
            plan = _heuristic_plan(question, scope)
        log = [f"规划：{'、'.join(scope['companies'])} {'、'.join(scope['years'])} 年，拆成 {len(plan)} 个子问题"]
        if scope["unsupported"]:
            log.append(f"规划：材料覆盖不到 {'、'.join(scope['unsupported'])}")
        return {"scope": scope, "plan": plan, "log": log}

    return planner


# ---------------------------------------------------------------- 检索（两路并行）

def retriever_rag(state: dict) -> dict:
    """一路检索：按子问题逐家公司、逐个年份查年报。"""
    scope = state["scope"]
    items, seen = [], set()
    for line in state["plan"]:
        for company in scope["companies"]:
            for year in scope["years"]:
                res = report_tools.search_report(query=line, company=company, year=year, top_k=3)
                for hit in res.get("data", [])[:2]:
                    text = _best_line(hit["text"], line)
                    key = (hit["company"], hit["year"], hit["page"], text)
                    if not text or key in seen:      # 不同子问题可能命中同一行，去重
                        continue
                    seen.add(key)
                    items.append({
                        "source": "rag", "company": hit["company"], "year": hit["year"],
                        "page": hit["page"], "section": hit["section"], "text": text,
                    })
    items = items[:MAX_EVIDENCE]
    return {"evidence": items, "log": [f"年报检索：拿到 {len(items)} 条片段（只留结论与出处）"]}


def retriever_kg(state: dict) -> dict:
    """另一路检索：查图谱里的控股关系。"""
    scope = state["scope"]
    # 问题可能只说「两家公司」：把范围里的公司名补进去，实体才认得出来。
    text = state["question"] + " " + " ".join(scope["companies"])
    items, seen = [], set()
    for year in scope["years"]:
        res = graph_tools.query_graph(question=text, year=year)
        for e in res.get("data", []):
            key = (e["src"], e["rel"], e["dst"], e["year"])
            if key in seen:
                continue
            seen.add(key)
            items.append({
                "source": "graph", "company": e["doc"], "year": e["year"], "page": e["page"],
                "section": e["rel"], "rel": e["rel"], "src": e["src"], "dst": e["dst"],
                "text": f"{e['src']} -[{e['rel']}]-> {e['dst']}；证据：{e['evidence'][:60]}",
            })
    items = items[:MAX_EVIDENCE]
    return {"evidence": items, "log": [f"图谱检索：拿到 {len(items)} 条关系边"]}


# ---------------------------------------------------------------- 分析

def _derived(items: list[dict], scope: dict) -> list[dict]:
    """用计算器算派生值：同公司同年的比率、跨公司的倍数与差值、跨年的同比。"""
    idx = {(i["company"], i["year"], i["name"]): i for i in items}
    names = list(dict.fromkeys(i["name"] for i in items))
    calcs = []

    def cite(*rows: dict) -> str:
        return "、".join(f"{r['company']} {r['year']} 年报第{r['page']}页" for r in rows)

    def add(desc: str, expr: str, unit: str, sources: str) -> None:
        res = calc_tool.calculate(expr)
        if res["ok"]:                     # 除数为 0 之类的就跳过，不硬凑一个数
            calcs.append({"desc": desc, "expr": expr, "value": f"{float(res['content']):.2f}",
                          "unit": unit, "sources": sources})

    # 1) 同一家公司同一年：固定组合算比率
    for (company, year, name), it in list(idx.items()):
        for desc, numerator, denominator, unit in RATIOS:
            den = idx.get((company, year, denominator))
            if name == numerator and den:
                add(f"{company} {year} 年{desc}", f"{_num(it['value'])} / {_num(den['value'])} * 100",
                    unit, cite(it, den))

    # 2) 两家公司同一年：金额算倍数，比例算差值（百分点）
    if len(scope["companies"]) > 1:
        a, b = scope["companies"][:2]
        for year in scope["years"]:
            for name in names:
                x, y = idx.get((a, year, name)), idx.get((b, year, name))
                if not (x and y):
                    continue
                if x["value"].endswith("%"):
                    add(f"{year} 年{name}：{b} 比 {a} 高", f"{_num(y['value'])} - {_num(x['value'])}",
                        "个百分点", cite(x, y))
                elif float(_num(x["value"])) and float(_num(y["value"])):
                    # 有一方是 0 时「倍数」没有意义（海康威视的资本化金额就是 0），不算
                    add(f"{year} 年{name}：{b} 约为 {a} 的倍数", f"{_num(y['value'])} / {_num(x['value'])}",
                        "倍", cite(x, y))

    # 3) 同一家公司跨年：金额算同比增减，比例算差值（百分点）
    for company in scope["companies"]:
        for name in names:
            got = [idx[(company, y, name)] for y in scope["years"] if (company, y, name) in idx]
            if len(got) < 2:
                continue
            prev, cur = got[0], got[-1]         # scope["years"] 是升序的
            if prev["value"].endswith("%"):
                add(f"{company} {cur['year']} 年{name}比 {prev['year']} 年",
                    f"{_num(cur['value'])} - {_num(prev['value'])}", "个百分点", cite(prev, cur))
            elif float(_num(prev["value"])) > 0 and float(_num(cur["value"])) > 0:
                # 有一年不是正数时同比没有意义（亏损或零），不算
                add(f"{company} {cur['year']} 年{name}同比",
                    f"({_num(cur['value'])} - {_num(prev['value'])}) / {_num(prev['value'])} * 100",
                    "%", cite(prev, cur))
    return calcs


def make_analyst(offline: bool):
    def analyst(state: dict) -> dict:
        """
        分析师：从菜单里挑行项目，按表头精确取数，再用计算器算派生值。

        取到的每个数字都带页码，并作为新证据写回状态——后面的审查要靠它核验。
        """
        scope = state["scope"]
        if scope["unsupported"]:
            return {"analysis": {"items": [], "how": "材料覆盖不到问题要的东西"},
                    "numbers": {"items": [], "calcs": []},
                    "log": ["分析：材料覆盖不到问题要的东西，跳过取数"]}

        names, how = _pick_items(state["question"], scope, offline)
        items, evidence, missing = [], [], []
        for name in names:
            for company in scope["companies"]:
                for year in scope["years"]:
                    found = corpus.lookup_item(company, year, name)
                    if not found:
                        missing.append(f"{company} {year} 年的{name}")
                        continue
                    items.append({
                        "company": company, "year": year, "name": name, "label": found["label"],
                        "value": found["value"], "unit": _unit(found["value"], found["label"]),
                        "page": found["page"],
                    })
                    evidence.append({
                        "source": "lookup", "company": company, "year": year, "page": found["page"],
                        "section": found["label"], "text": f"{found['label']}：{found['value']}",
                    })
        calcs = _derived(items, scope)
        log = (f"分析：{how}，取到 {len(items)} 个数字，算出 {len(calcs)} 个派生值" if names
               else "分析：菜单里没有能回答这个问题的行项目")
        if missing:
            log += f"；{len(missing)} 个行项目在语料里没取到"
        return {"analysis": {"items": names, "how": how, "missing": missing},
                "numbers": {"items": items, "calcs": calcs}, "evidence": evidence, "log": [log]}

    return analyst


# ---------------------------------------------------------------- 撰稿

def _refusal_reason(state: dict) -> str:
    """答不了就说明白为什么答不了。返回空串表示可以正常撰稿。"""
    scope = state["scope"]
    if scope["unsupported"]:
        return (f"演示材料只有 {'、'.join(corpus.companies())} 的 {'、'.join(corpus.years())} 年年报，"
                f"覆盖不到：{'、'.join(scope['unsupported'])}。")
    if not state["numbers"]["items"]:
        return f"材料里没有能回答这个问题的行项目（能取的只有：{'、'.join(_menu(scope))}）。"
    return ""


def _relation_line(evidence: list[dict], scope: dict) -> str:
    """从图谱那一路的证据里写出控股关系。"""
    edges = [e for e in evidence if e["source"] == "graph"]
    parts, ultimate = [], set()
    for company in scope["companies"]:
        for rel, word in (("CONTROL", "控股股东"), ("ULTIMATE_CONTROL", "实际控制人")):
            hit = next((e for e in edges if e["company"] == company and e["rel"] == rel), None)
            if hit:
                parts.append(f"{company}的{word}为{hit['src']}")
                if rel == "ULTIMATE_CONTROL":
                    ultimate.add(hit["src"])
    if not parts:
        return ""
    head = f"两家公司同属{ultimate.pop()}体系，" if len(ultimate) == 1 and len(scope["companies"]) > 1 else ""
    return f"- 关系：{head}{'，'.join(parts)}。（来源：图谱）"


def _offline_draft(state: dict) -> str:
    """
    离线撰稿：第一稿故意犯两个错（一条结论没出处、一个编造的数字），
    让审查节点有东西可退；第二稿补齐出处、删掉编造的数字，并加上关系与派生值。
    """
    scope, numbers = state["scope"], state["numbers"]
    title = f"# {'、'.join(scope['companies'])} {'、'.join(scope['years'])} 年报数据"
    item_lines = []
    for name in state["analysis"]["items"]:
        rows = [it for it in numbers["items"] if it["name"] == name]
        if not rows:
            continue
        body = "；".join(f"{r['company']} {r['year']} 年 {_fmt(r['value'], r['unit'])}" for r in rows)
        src = "；".join(f"{r['company']} {r['year']} 年报第{r['page']}页" for r in rows)
        item_lines.append(f"- {name}：{body}。（来源：{src}）")

    if state["loop_count"] == 0:
        made_up = "30.00%" + (" 与 25.00%" if len(scope["companies"]) > 1 else "")
        first = item_lines[0].split("（来源：")[0] + "。"          # 去掉出处
        return "\n".join([title, "", first, *item_lines[1:],
                          f"- 补充结论：{'、'.join(scope['companies'])}的毛利率为{made_up}。"])

    lines = []
    if _wants_relation(state["question"], scope):
        relation = _relation_line(state["evidence"], scope)
        if relation:
            lines.append(relation)
    lines += item_lines
    lines += [f"- {c['desc']}：{_fmt(c['value'], c['unit'])}。（来源：{c['sources']}）"
              for c in numbers["calcs"]]
    missing = state["analysis"].get("missing") or []
    if missing:
        # 取不到的就说取不到：宁可留一个缺口，也不要让读者以为这个数字不存在。
        lines.append(f"- 缺口：{'、'.join(missing)}在演示语料里没取到。（来源：演示语料）")
    return "\n".join([title, "", *lines])


def _model_draft(state: dict) -> str:
    evidence = "\n".join(f"- [{e['source']}] {e['company']} {e['year']} 第{e['page']}页：{e['text']}"
                         for e in state["evidence"])
    numbers = "\n".join(f"- {it['company']} {it['year']} {it['name']}：{_fmt(it['value'], it['unit'])}"
                        f"（{it['label']}，第{it['page']}页）" for it in state["numbers"]["items"])
    calcs = "\n".join(f"- {c['desc']}：{_fmt(c['value'], c['unit'])}（算式 {c['expr']}）"
                      for c in state["numbers"]["calcs"])
    issues = state.get("review", {}).get("issues") or []
    fix = ("\n上一稿被退回，必须逐条修正：\n" + "\n".join(f"- {i}" for i in issues)) if issues else ""
    missing = state["analysis"].get("missing") or []
    gap = ("\n下面这些行项目在材料里没取到，结论里要如实说明，不要补数字：\n"
           + "\n".join(f"- {m}" for m in missing)) if missing else ""
    msg, _ = llm_client.chat([
        {"role": "system", "content": WRITER_PROMPT},
        {"role": "user", "content": f"问题：{state['question']}\n\n证据：\n{evidence}\n\n"
                                    f"数字：\n{numbers}\n{calcs}{gap}{fix}"},
    ])
    return (msg.content or "").strip()


def make_writer(offline: bool):
    def writer(state: dict) -> dict:
        reason = _refusal_reason(state)
        if reason:
            return {"draft": f"无法回答：{reason}", "log": ["撰稿：材料答不了这个问题，按规则拒答"]}
        draft = _offline_draft(state) if offline else _model_draft(state)
        return {"draft": draft, "log": [f"撰稿：第 {state['loop_count'] + 1} 稿"]}

    return writer


# ---------------------------------------------------------------- 审查

def reviewer(state: dict) -> dict:
    """
    审查：四条规则，全是确定性的。
      1. 稿子里的每个金额 / 百分比，都能在证据或计算结果里找到；
      2. 每一条结论（以「- 」开头）都带「来源」；
      3. 范围内的公司都提到了（拒答稿除外）；
      4. 没有前瞻性表述。
    不通过就退回撰稿人重写；退回次数有上限，防止两个节点互相甩锅到天荒地老。
    """
    draft = state["draft"]
    refusal = draft.strip().startswith("无法回答")

    texts = [e["text"] for e in state["evidence"]]
    texts += [it["value"] for it in state["numbers"]["items"]]
    texts += [c["value"] + ("%" if c["unit"] == "%" else "") for c in state["numbers"]["calcs"]]
    known = set(_NUMBER.findall(" ".join(texts)))

    issues = [f"数字 {m.group(0)} 在证据里找不到" for m in _NUMBER.finditer(draft)
              if m.group(0) not in known]
    issues += [f"这条结论没有出处：{line.strip()[:24]}…" for line in draft.splitlines()
               if line.strip().startswith("- ") and "来源" not in line]
    if not refusal:
        covered = {it["company"] for it in state["numbers"]["items"]}
        issues += [f"没有提到 {c}" for c in state["scope"]["companies"] if c in covered and c not in draft]
    issues += [f"出现前瞻性表述「{w}」，材料里只有历史数据" for w in FORWARD_WORDS if w in draft]

    passed = not issues
    loop_count = state["loop_count"] + (0 if passed else 1)
    verdict = "通过" if passed else f"退回（{len(issues)} 条问题）"
    return {"review": {"passed": passed, "issues": issues}, "loop_count": loop_count,
            "log": [f"审查：{verdict}"]}


def route_after_review(state: dict) -> str:
    """条件边：审查通过或退回次数用完就结束，否则回到撰稿人。"""
    if state["review"]["passed"] or state["loop_count"] >= MAX_LOOPS:
        return "end"
    return "writer"

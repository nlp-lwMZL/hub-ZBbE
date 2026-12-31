"""
演示语料与本地图谱：加载、关键词检索、图谱查询。

为什么不直接用工作台的向量检索：
   工作台的 search_report 走 FAISS + 本地 embedding，冷启动 20 秒以上，
   还要装 torch。课堂演示要的是「打开就能跑、毫秒级返回、结果可复现」，
   所以这里用纯 Python 的关键词检索，语料也切到了 550 KB。

检索怎么打分（四步，顺序固定）：
   1. 原样命中：问句整串出现在块里（例：查「营业收入（元）」就找带这个表头的表）；
   2. 覆盖率：查询切出的词组有多少个在块里出现过——先保证「问的东西都在」；
   3. 稀有度：命中的词越少见分越高（idf）——「研发投入」比「公司」更能定位；
   4. 长度：前三步打平时，短的块优先——短的通常是结论表，长的常是附注流水。
   没有用 BM25：语料只有几百个块，四步排序足够好，而且每一步都能给学生讲明白。

切词：中文按相邻双字（bigram）切，英文数字按连续串切。
   不引入分词库：双字切对「研发投入金额」这种专有说法反而更稳。
"""

from __future__ import annotations

import json
import math
import re
from functools import lru_cache

from .paths import CORPUS, GRAPH

_ASCII = re.compile(r"[A-Za-z0-9.]+")
_CJK = re.compile(r"[\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    """中文取相邻双字，英文数字取连续串。返回的词可以重复（保留词频）。"""
    tokens: list[str] = []
    for m in _ASCII.finditer(text or ""):
        tokens.append(m.group(0).lower())
    chars = _CJK.findall(text or "")
    tokens.extend(chars)
    tokens.extend(a + b for a, b in zip(chars, chars[1:]))
    return tokens


@lru_cache(maxsize=1)
def load_corpus() -> list[dict]:
    """读 data/corpus/*.json。每份 = 一家公司一年的年报切片。"""
    docs = []
    for path in sorted(CORPUS.glob("*.json")):
        docs.append(json.loads(path.read_text(encoding="utf-8")))
    if not docs:
        raise FileNotFoundError(f"演示语料为空：{CORPUS}")
    return docs


def _match_company(meta: dict, company: str) -> bool:
    if not company:
        return True
    return company in (meta["company_name"], meta["stock_code"])


def _blocks(company: str = "", year: str = "") -> list[dict]:
    out = []
    for doc in load_corpus():
        meta = doc["meta"]
        if not _match_company(meta, company) or (year and meta["year"] != str(year)):
            continue
        for b in doc["blocks"]:
            out.append({
                "company": meta["company_name"],
                "year": meta["year"],
                "page": b["page_num"],
                "section": " / ".join(b.get("section_path") or [])[-60:],
                "block_type": b["block_type"],
                "content": b["content"],
                "source_url": meta["source_url"],
            })
    return out


@lru_cache(maxsize=4096)
def _tokens_of(content: str) -> frozenset[str]:
    return frozenset(tokenize(content))


def search(query: str, company: str = "", year: str = "", top_k: int = 5) -> list[dict]:
    """关键词检索。返回带「公司 年份 页码 章节」的片段。"""
    q_tokens = [t for t in dict.fromkeys(tokenize(query)) if len(t) >= 2 or t.isdigit()]
    if not q_tokens:
        return []
    blocks = _blocks(company, year)
    if not blocks:
        return []

    # idf：出现在多少个块里。越少见越能定位，所以权重越高。
    df = {t: sum(1 for b in blocks if t in _tokens_of(b["content"])) for t in q_tokens}
    idf = {t: math.log(1 + len(blocks) / (1 + df[t])) for t in q_tokens}

    scored = []
    for b in blocks:
        bt = _tokens_of(b["content"])
        hits = [t for t in q_tokens if t in bt]
        if not hits:
            continue
        coverage = len(hits) / len(q_tokens)
        rarity = sum(idf[t] for t in hits)
        literal = query.strip() in b["content"]
        scored.append((literal, round(coverage, 4), round(rarity, 4), -len(b["content"]), b))

    scored.sort(key=lambda x: x[:4], reverse=True)
    results = []
    for literal, coverage, rarity, _neg_len, b in scored[:max(1, min(int(top_k or 5), 10))]:
        text = re.sub(r"[ \t]+", " ", b["content"]).strip()
        results.append({
            "company": b["company"],
            "year": b["year"],
            "page": b["page"],
            "section": b["section"],
            "literal": literal,
            "score": round(coverage * rarity, 3),
            "text": text[:400] + ("…" if len(text) > 400 else ""),
        })
    return results


# ---------------------------------------------------------------- 图谱

@lru_cache(maxsize=1)
def load_graph() -> tuple[dict, list[dict]]:
    nodes = {}
    for line in (GRAPH / "nodes.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            n = json.loads(line)
            nodes[n["id"]] = n
    edges = []
    for line in (GRAPH / "edges.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            edges.append(json.loads(line))
    return nodes, edges


def query_graph(question: str, year: str = "") -> list[dict]:
    """
    在问句里认出实体（节点名或别名出现即可），返回与它们直接相连的边。

    只走一跳：演示题问的是「这两家是什么关系」，一跳就够。
    多跳（控股股东的控股股东）留给学生扩展。
    """
    nodes, edges = load_graph()
    hit_ids = {
        nid for nid, n in nodes.items()
        if n["name"] in question or any(a and a in question for a in n.get("aliases", []))
    }
    out = []
    for e in edges:
        if e["src"] not in hit_ids and e["dst"] not in hit_ids:
            continue
        if year and str(e.get("year") or "") not in ("", str(year)):
            continue
        out.append({
            "src": e["src"], "rel": e["rel"], "dst": e["dst"],
            "year": e.get("year", ""), "page": e.get("page", 0),
            "doc": e.get("doc", ""), "evidence": e.get("evidence", ""),
        })
    return out


# ---------------------------------------------------------------- 行项目（精确取数）

# 显示名 → 年报里的行标签。取数只认这张菜单：
#   模型（真模型模式）只能从菜单里挑名字，数字由这里从年报里取，模型碰不到数字。
LINE_ITEMS = {
    "营业收入": "营业收入（元）",
    "归母净利润": "归属于上市公司股东的净利润（元）",
    "扣非归母净利润": "归属于上市公司股东的扣除非经常性损益的净利润（元）",
    "总资产": "总资产（元）",
    "归母净资产": "归属于上市公司股东的净资产（元）",
    "经营活动现金流净额": "经营活动产生的现金流量净额（元）",
    "研发投入金额": "研发投入金额（元）",
    "研发投入占营业收入比例": "研发投入占营业收入比例",
    "研发投入资本化金额": "研发投入资本化的金额（元）",
    "基本每股收益": "基本每股收益（元/股）",
    "加权平均净资产收益率": "加权平均净资产收益率",
}

_FIRST_TOKEN = re.compile(r"[\s|]*(-?[\d,]+%?)(?:[\s|]*(\d*\.\d+%?))?")


def companies() -> list[str]:
    """语料里有的公司（按股票代码排序，去重：一家公司有几年的年报就出现几次）。"""
    names = [d["meta"]["company_name"] for d in sorted(load_corpus(), key=lambda d: d["meta"]["stock_code"])]
    return list(dict.fromkeys(names))


def years() -> list[str]:
    return sorted({d["meta"]["year"] for d in load_corpus()})


def detect_companies(text: str) -> list[str]:
    """在文本里认出公司：全名、股票代码，或两字简称（「太极」「海康」）。"""
    out = []
    for doc in sorted(load_corpus(), key=lambda d: d["meta"]["stock_code"]):
        meta = doc["meta"]
        name = meta["company_name"]
        if name in text or meta["stock_code"] in text or name[:2] in text:
            if name not in out:
                out.append(name)
    return out


def detect_years(text: str) -> list[str]:
    """在文本里认出四位年份，只保留语料里有的。"""
    seen = []
    for y in re.findall(r"(20\d{2})", text or ""):
        if y in years() and y not in seen:
            seen.append(y)
    return seen


def _label_pattern(label: str) -> re.Pattern:
    # 标签的每个字之间都允许有空白：PDF 解析常把一个标签拆成几段
    # （「归属于上市公 司股东的净利 润（元）」「营 | 业收入（元）」）。
    return re.compile(r"\s*".join(re.escape(ch) for ch in label))


@lru_cache(maxsize=64)
def _compiled(label: str) -> re.Pattern:
    return _label_pattern(label)


def _value_after(content: str, end: int) -> str | None:
    """
    标签之后取第一个数字。

    容忍 PDF 解析把一个数字拆成两段（「9,194,617,31 8.65」）：
    第一段没有小数点、第二段以小数点开头时，才把两段拼起来；
    第一段自带小数点就说明它是完整的，后面那个是新数字。
    只认带小数点或百分号的值——否则会把「2024 年」这种年份当成数字取走。
    """
    m = _FIRST_TOKEN.match(content[end:end + 120])
    if not m:
        return None
    value = m.group(1) + (m.group(2) or "")
    return value if ("." in value or value.endswith("%")) else None


def lookup_item(company: str, year: str, name: str) -> dict | None:
    """
    精确取一个行项目。返回 {"name", "label", "value", "page", "block_type"}，取不到返回 None。

    按页码顺序找第一次出现：主要会计数据表总在靠前的位置，
    后面附注里的同名行是明细或重述，不用它。
    """
    label = LINE_ITEMS.get(name)
    if not label:
        return None
    rx = _compiled(label)
    for b in sorted(_blocks(company, str(year)), key=lambda b: b["page"]):
        m = rx.search(b["content"])
        if not m:
            continue
        value = _value_after(b["content"], m.end())
        if value:
            return {"name": name, "label": label, "value": value,
                    "page": b["page"], "block_type": b["block_type"]}
    return None


@lru_cache(maxsize=32)
def available_items(company: str, year: str) -> tuple[str, ...]:
    """某公司某年能取到的行项目名（给模型看的菜单）。"""
    return tuple(n for n in LINE_ITEMS if lookup_item(company, year, n))

"""
图关系抽取：从解析产物里抽「控股链」与「关联交易」，输出统一的节点表与边表。

设计原则：**规则优先，不靠 LLM。**
  上一版项目用 LLM 做通用 OpenIE，抽出一千多条三元组，但真正想用的关系（控股股东、
  关联方与关联交易）一条都没抽到，还混进了大量噪声（把事业部名当成地区、同一家公司
  出现三种写法）。本次先定问题集，再只抽问题需要的关系，而且优先用规则：

    - 控股关系：年报释义表与「控股股东情况」里有**显式陈述**，正则足够；
    - 关联交易：是一张**结构规整的表**，按列位置解析即可，精确到分；
    - 同一实控人下的上市公司名单：年报里有现成的枚举，连股票代码都给了。

  规则抽不出来的部分（比如某些年报换个说法）再考虑 LLM 兜底，且要留日志。

为什么输出「边表」而不是直接写库：
  图数据与图数据库解耦。边表是纯文本，可 diff、可复现、可抽查；
  有没有 Neo4j 都能做后续分析（内存 networkx 或导入 Neo4j）。

用法：
  python knowledge/extract_graph.py --corpus data/cetc
"""

import argparse
import json
import logging
import re
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------- 实体归一
# 同一实体在年报里有全称、简称、带股票代码等多种写法。
# 不归一的话，多跳查询会在第一步就断（「海康威视」和「杭州海康威视数字技术股份有限公司」
# 在图里会是两个节点）。
ALIASES = {
    "中国电子科技集团有限公司": ["中国电子科技集团", "中国电科", "电科", "集团公司"],
    "中电海康集团有限公司": ["中电海康集团", "中电海康"],
    "中电太极（集团）有限公司": ["中电太极", "电科太极"],
    "中电博微电子科技有限公司": ["中电博微", "电科博微"],
    "中国电子科技集团公司第十四研究所": ["十四所", "电科国睿", "中电国睿集团有限公司"],
    "杭州海康威视数字技术股份有限公司": ["海康威视", "海康威视股份公司", "海康威视股份有限公司"],
    "杭州萤石网络股份有限公司": ["萤石网络", "萤石"],
    "太极计算机股份有限公司": ["太极股份", "太极计算机"],
    "国睿科技股份有限公司": ["国睿科技"],
    "四创电子股份有限公司": ["四创电子"],
}

TYPE_OF = {
    "中国电子科技集团有限公司": "Group",
    "中电海康集团有限公司": "Holding",
    "中电太极（集团）有限公司": "Holding",
    "中电博微电子科技有限公司": "Holding",
    "中国电子科技集团公司第十四研究所": "Institute",
    "杭州海康威视数字技术股份有限公司": "ListedCompany",
    "杭州萤石网络股份有限公司": "ListedCompany",
    "太极计算机股份有限公司": "ListedCompany",
    "国睿科技股份有限公司": "ListedCompany",
    "四创电子股份有限公司": "ListedCompany",
}


def build_alias_map() -> dict[str, str]:
    """别名 → 规范名。"""
    m = {}
    for canon, alts in ALIASES.items():
        m[canon] = canon
        for a in alts:
            m[a] = canon
    return m


ALIAS_MAP = build_alias_map()


def norm_entity(raw: str) -> str:
    """去掉空格与「及其下属企业」这类尾巴，再查别名表。"""
    if not raw:
        return ""
    s = re.sub(r"\s+", "", raw)
    s = re.sub(r"及其下属企业|及其子公司|及其下属公司|（以下简称.*?）|\(以下简称.*?\)", "", s)
    # 剥掉实体名后面挂的股票代码：「杭州海康威视数字技术股份有限公司（002415.SZ）」
    # 不剥的话它和图里的规范名是两个节点，多跳链在中途就断（实测出现过）。
    s = re.sub(r"[（(]\s*(?:证券代码|股票代码)?[:：]?\s*\d{6}(?:\.[A-Za-z]{2})?\s*[)）]", "", s)
    s = re.sub(r"^(分别为|分别为：|包括|其中)", "", s)
    s = s.strip("、，,。.；;：:")
    return ALIAS_MAP.get(s, s)


def norm_relation(raw: str) -> str:
    s = re.sub(r"\s+", "", raw or "")
    if "间接" in s and "控股" in s:
        return "INDIRECT_CONTROL"
    if "控股" in s:
        return "CONTROL"
    if "实际控制" in s:
        return "ULTIMATE_CONTROL"
    return "RELATED_OTHER"


def norm_tx_type(raw: str) -> str:
    s = re.sub(r"\s+", "", raw or "")
    if "租" in s:
        return "LEASE"
    if "销售" in s:
        return "SALE"
    if "购买" in s or "采购" in s:
        return "PURCHASE"
    return "OTHER"


def parse_money(raw: str) -> float | None:
    """金额解析：容忍逗号、空格与「-」占位。"""
    if not raw:
        return None
    s = re.sub(r"[\s,]", "", str(raw))
    if s in ("-", "", "/", "—"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


# ---------------------------------------------------------------- 抽控股关系

# 句尾边界。这里每一处放宽/收紧都是实测踩出来的：
#
# 1) 原来只认「，。；」或行尾 → 表格单元格里的写法全漏：
#    海康年报释义表是「中电海康集团有限公司，是本公司的控股股东 | | 萤石… | 指 |」，
#    「控股股东」后面紧跟 ` | `，于是 9 组关系一条都没抽到，只能靠人工核对表补，页码也丢了。
#    所以要把竖线也当边界。
#
# 2) 但空白不能单独当边界：萤石年报正文有「控股股东为中电海康集\n团有限公司」这种跨行，
#    换行被替换成空格后若空白算边界，就会抽出「中电海康集」这种半截名字（脏节点，实测出现过）。
#    所以空白只在「后面紧跟竖线/标点/行尾」时才算边界。
#
# 3) 「全资子公司」这类承接语境必须拒掉：
#    萤石释义表有「中电科投资控股有限公司，系本公司实际控制人 中国电子科技集团的全资子公司」，
#    「中电科投资」其实只是实控人的子公司。窗口原为 8 字符挡不住（中间隔 9 字），漏出过假边，放宽到 20。
#    `[^，,。；;|]` 遇竖线/标点即停，因此不会跨单元格误判。
_BOUNDARY = (r"(?=[，,。；;|]|$|\s+(?=\||[，,。；;]|$))"
             r"(?![^，,。；;|]{0,20}(?:全资子公司|的子公司|控股子公司))")

_REL_WORD = r"(控股股东|实际控制人|最终控制方)"

CTRL_PATTERNS = [
    # ① 「中电海康集团有限公司，是本公司的控股股东」
    #    「中电太极为公司控股股东」——有的公司不写「本」，所以 本 可选。
    re.compile(r"([\u4e00-\u9fa5A-Za-z0-9（）()．.]{2,40}?)[，,]\s*(?:系|是|为)(?:本公司|公司)的?(直接|间接)?" + _REL_WORD + _BOUNDARY),
    # ② 「本公司控股股东为中电海康集团有限公司」
    re.compile(r"本公司(?:的)?(直接|间接)?" + _REL_WORD + r"(?:系|是|为)([\u4e00-\u9fa5A-Za-z0-9（）()．.]{2,40}?)" + _BOUNDARY),
    # ③ 「控股股东为中国电子科技集团公司第十四研究所」「最终控制方是中国电子科技集团有限公司」
    re.compile(r"(?<!本公司)(直接|间接)?" + _REL_WORD + r"(?:系|是|为)([\u4e00-\u9fa5A-Za-z0-9（）()．.]{4,40}?)" + _BOUNDARY),
]

# ④ 「中国电科为公司实际控制人」：实体在前、句中无逗号。
#    太极股份年报用的是「1、中电太极为公司控股股东，中国电科为公司实际控制人。」
#    前三种句式都要求实体后面紧跟逗号或「本公司」，这里两样都没有，所以单独补一条。
#    注意仍带 _BOUNDARY：挡住「…为控股股东的全资子公司」这类承接。
CTRL_PATTERNS.append(
    re.compile(r"([\u4e00-\u9fa5A-Za-z0-9（）()．.]{2,40}?)(?:系|是|为)(?:本公司|公司)的?(直接|间接)?" + _REL_WORD + _BOUNDARY)
)

# 关系词 → 边类型：这几种写法都指向「最终实控人」那一层
_ULTIMATE_WORDS = ("实际控制人", "最终控制方")

# 人工核对表：规则抽不全时的兜底，每一条都能在年报里指到出处。
# 之所以允许这张表存在，是因为年报的表述方式各家不同（「是本公司的控股股东」
# 「为本公司控股股东」「控股股东为X」），纯正则覆盖不全会静默漏掉整家公司——
# 漏掉的后果比多一条人工数据更严重：多跳题会在第一步就断。
# 每条都标 source=curated，便于与规则抽取结果区分审计。
CURATED_CONTROL = [
    # (控股方, 关系, 被控股的上市公司)
    ("中电海康集团有限公司", "CONTROL", "杭州海康威视数字技术股份有限公司"),
    ("中国电子科技集团有限公司", "ULTIMATE_CONTROL", "杭州海康威视数字技术股份有限公司"),
    ("杭州海康威视数字技术股份有限公司", "CONTROL", "杭州萤石网络股份有限公司"),
    ("中电海康集团有限公司", "INDIRECT_CONTROL", "杭州萤石网络股份有限公司"),
    ("中电太极（集团）有限公司", "CONTROL", "太极计算机股份有限公司"),
    ("中国电子科技集团有限公司", "ULTIMATE_CONTROL", "太极计算机股份有限公司"),
    ("中国电子科技集团公司第十四研究所", "CONTROL", "国睿科技股份有限公司"),
    ("中国电子科技集团有限公司", "ULTIMATE_CONTROL", "国睿科技股份有限公司"),
    ("中电博微电子科技有限公司", "CONTROL", "四创电子股份有限公司"),
    ("中国电子科技集团有限公司", "ULTIMATE_CONTROL", "四创电子股份有限公司"),
    ("中国电子科技集团有限公司", "ULTIMATE_CONTROL", "杭州萤石网络股份有限公司"),
    # 集团这一层：中电海康集团是中国电科的全资子公司，这条边不在 5 家样本的年报里，
    # 但缺了它，「萤石 → 海康 → 中电海康 → 中国电科」这条多跳链就会在第二跳断掉。
    ("中国电子科技集团有限公司", "ULTIMATE_CONTROL", "中电海康集团有限公司"),
    ("中国电子科技集团有限公司", "ULTIMATE_CONTROL", "中电博微电子科技有限公司"),
    ("中国电子科技集团有限公司", "ULTIMATE_CONTROL", "中电太极（集团）有限公司"),
]


def extract_control(parsed: dict) -> list[dict]:
    """从释义表/正文里抽「谁是谁的控股股东」。"""
    edges = []
    meta = parsed.get("meta") or {}
    me = norm_entity(f"{meta.get('company_name', '')}")

    def add(holder_raw: str, mode: str, kind_source: str, page: int, evidence: str) -> None:
        holder = norm_entity(holder_raw)
        # 名称太短的丢掉，避免把「公司」「本公司」当成实体
        if not holder or len(holder) < 4 or holder in ("本公司", "公司", "控股股东"):
            return
        # 名字必须是完整的机构名。PDF 表格会在单元格边界把名字切开：
        #   「赋睿科技的控股股东为中电海康集 | 4 月 10」——「团」被切到了下一格。
        # 边界断言把竖线当合法结尾，于是抽出「中电海康集」这个半截名字（实测脏节点）。
        # 控股方一定是机构，用它做一道完整性校验；漏掉真名的代价是这条边靠人工表兜底，
        # 而留一个半截节点会让多跳链断在中间，后者更难发现。
        if not holder.endswith(("公司", "集团", "研究所", "院", "中心", "银行", "厂", "署", "局")):
            return
        if kind_source == "ULTIMATE":
            rel = "ULTIMATE_CONTROL"
        elif mode == "间接":
            rel = "INDIRECT_CONTROL"
        else:
            rel = "CONTROL"
        edges.append({
            "src": holder, "rel": rel, "dst": me,
            "year": meta.get("year", ""), "page": page,
            "doc": meta.get("company_name", ""), "evidence": evidence[:90],
        })

    for b in parsed.get("blocks") or []:
        text = (b.get("content") or "").replace("\n", " ")
        if not text:
            continue
        page = b.get("page_num", 0)

        # 释义表里公司名常被拆成一字一空格（PDF 两端对齐的产物）：
        #   「杭 州 海 康 威 视 数 字 技 术 股 份 有 限 公 司（002415.SZ），系本公司直接控股股东」
        # 正则按「连续汉字」匹配时只会拿到尾巴（实测抽出「SZ），系本公司直接控股股东」这种残片）。
        # 所以匹配前把「汉字 + 空格 + 汉字/字母/括号」之间的空格压掉；
        # 竖线两侧的空格不动，这样不会把两个单元格粘成一句。
        _NAME_CH = r"\u4e00-\u9fa5A-Za-z0-9（）()．.·"
        text = re.sub(rf"(?<=[{_NAME_CH}])\s+(?=[{_NAME_CH}])", "", text)

        # ── 释义表形态：「中电太极、控股股东 | 指 | 中电太极（集团）有限公司」
        # 关系词写在别名列里，名字在被解释的那一列。太极股份用这种写法。
        if b.get("block_type") == "table" and ("控股股东" in text or "实际控制人" in text):
            for row in _table_rows(text):
                cells = [c for c in row if c]
                if len(cells) < 2:
                    continue
                alias_cell = cells[0]
                val_cell = cells[-1]
                m_rel = re.search(r"(直接|间接)?(控股股东|实际控制人|最终控制方)", alias_cell)
                if m_rel and "指" in row:
                    kind = "ULTIMATE" if m_rel.group(2) in _ULTIMATE_WORDS else "CONTROL"
                    add(val_cell, m_rel.group(1) or "", kind, page, f"{alias_cell} | 指 | {val_cell}")

        # ── 正文三种句式
        for m in CTRL_PATTERNS[0].finditer(text):
            kind = "ULTIMATE" if m.group(3) in _ULTIMATE_WORDS else "CONTROL"
            add(m.group(1).split("、")[-1], m.group(2) or "", kind, page, m.group(0))
        for m in CTRL_PATTERNS[1].finditer(text):
            kind = "ULTIMATE" if m.group(2) in _ULTIMATE_WORDS else "CONTROL"
            add(m.group(3), m.group(1) or "", kind, page, m.group(0))
        for m in CTRL_PATTERNS[2].finditer(text):
            kind = "ULTIMATE" if m.group(2) in _ULTIMATE_WORDS else "CONTROL"
            add(m.group(3), m.group(1) or "", kind, page, m.group(0))
        for m in CTRL_PATTERNS[3].finditer(text):
            kind = "ULTIMATE" if m.group(3) in _ULTIMATE_WORDS else "CONTROL"
            add(m.group(1).split("、")[-1], m.group(2) or "", kind, page, m.group(0))

        # ── 「实际控制人情况」表格写法：没有句子，只有「名称 | 中国电子科技集团有限公司」
        #    国睿 2025 年报用这种结构（p55：实际控制人情况 → 法人 → 名称 中国电子科技集团有限公司），
        #    句式正则一条都抓不到，实测会导致 2025 年那条 ULTIMATE 边缺失。
        if "实际控制人情况" in text and "名称" in text:
            for cand, typ in TYPE_OF.items():
                if typ == "Group" and cand in text:
                    add(cand, "", "ULTIMATE", page, "实际控制人情况表：名称 " + cand)
                    break
    return edges


# ---------------------------------------------------------------- 抽关联交易

def _table_rows(content: str) -> list[list[str]]:
    """把 markdown 表格还原成二维数组。"""
    rows = []
    for line in content.split("\n"):
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if all(re.fullmatch(r"-{2,}", c or "-") for c in cells if c):
            continue
        rows.append(cells)
    return rows


def extract_related_tx(parsed: dict) -> list[dict]:
    """
    从「关联交易」表抽边：关联方 → 公司、金额、年度、页码。

    表头形如：关联交易方 | 关联关系 | 关联交易类型 | 交易内容 | 定价原则 | 价格 | 金额 | 占比 | ...
    按列位置取值，不猜语义。
    """
    edges = []
    meta = parsed.get("meta") or {}
    me = norm_entity(f"{meta.get('company_name', '')}")

    for b in parsed.get("blocks") or []:
        if b.get("block_type") != "table":
            continue
        content = b.get("content") or ""
        if "关联交易方" not in content or "关联交易金额" not in content:
            continue

        rows = _table_rows(content)
        if len(rows) < 2:
            continue

        header = rows[0]
        # 按表头名定位列，而不是写死下标——不同年份的表列顺序会变
        def col(names: list[str]) -> int | None:
            for i, h in enumerate(header):
                hh = re.sub(r"\s+", "", h)
                if any(n in hh for n in names):
                    return i
            return None

        i_party = col(["关联交易方"])
        i_rel = col(["关联关系"])
        i_type = col(["关联交易类型"])
        i_amt = col(["关联交易金额"])
        i_ratio = col(["占同类交易"])
        if i_party is None or i_amt is None:
            continue

        for r in rows[1:]:
            if not r or len(r) <= max(i_party, i_amt):
                continue
            party_raw = r[i_party]
            if not party_raw or party_raw in ("合计", "关联交易方"):
                continue
            party = norm_entity(party_raw)
            amount = parse_money(r[i_amt])
            if not party or amount is None:
                continue

            tx_type = norm_tx_type(r[i_type] if i_type is not None and i_type < len(r) else "")
            relation = norm_relation(r[i_rel] if i_rel is not None and i_rel < len(r) else "")
            ratio = None
            if i_ratio is not None and i_ratio < len(r):
                ratio = parse_money(r[i_ratio])

            edges.append({
                "src": me, "rel": f"RELATED_{tx_type}", "dst": party,
                "amount_yuan": amount, "ratio_pct": ratio,
                "party_relation": relation,
                "year": meta.get("year", ""), "page": b.get("page_num", 0),
                "doc": meta.get("company_name", ""),
                "evidence": f"{party_raw} | {tx_type} | {r[i_amt]}",
            })
    return edges


# ---------------------------------------------------------------- 抽兄弟公司名单

def extract_listed_under(parsed: dict) -> list[dict]:
    """
    从「实际控制人控制的其他上市公司」那段枚举里抽兄弟上市公司。

    太极股份年报把 18 家的简称与代码全列了出来，这是现成的「同一实控人」全集，
    拿来做交集题与聚合题最合适。
    """
    edges = []
    meta = parsed.get("meta") or {}
    text_all = "\n".join((b.get("content") or "") for b in parsed.get("blocks") or [])
    flat = re.sub(r"\s+", "", text_all)

    # 找到那一段
    m = re.search(r"实际控制人报告期内控制的其他(?:境内外)?上市公司的?股权情况(.{0,3000})", flat)
    if not m:
        return edges
    seg = m.group(1)

    # 形如「杭州海康威视数字技术股份有限公司（证券代码：002415.SZ，证券简称：海康威视）」
    # 名称要锚定在「公司/研究所/集团」结尾，并且字符类里排除括号，
    # 否则会把「分别为杭州海康威视…」这种前缀一起吞掉、或把结尾啃掉一个字。
    for mm in re.finditer(
        r"([\u4e00-\u9fa5A-Za-z]{2,40}?(?:公司|研究所|集团))（证券代码[：:]([0-9A-Za-z\./]+)[，,]?(?:证券简称[：:])?([\u4e00-\u9fa5A-Za-z0-9/]{2,14})",
        seg,
    ):
        full, code, short = mm.group(1), mm.group(2), mm.group(3)
        canon = norm_entity(full)
        edges.append({
            "src": "中国电子科技集团有限公司", "rel": "LISTED_UNDER", "dst": canon,
            "code": code, "short_name": short,
            "year": meta.get("year", ""), "page": 0,
            "doc": meta.get("company_name", ""),
            "evidence": mm.group(0)[:80],
        })
    return edges


# ---------------------------------------------------------------- 主流程

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", default="", help="默认 <corpus>/graph/")
    args = ap.parse_args()

    corpus = Path(args.corpus)
    parsed_dir = corpus / "parsed"
    out_dir = Path(args.out) if args.out else corpus / "graph"
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in parsed_dir.glob("*.json") if not p.name.startswith("_"))
    logger.info(f"从 {len(files)} 份解析产物抽关系（纯规则，不用 LLM）")

    all_edges: list[dict] = []
    for i, f in enumerate(files, 1):
        parsed = json.loads(f.read_text(encoding="utf-8"))
        e_ctrl = extract_control(parsed)
        e_tx = extract_related_tx(parsed)
        e_listed = extract_listed_under(parsed)
        all_edges.extend(e_ctrl + e_tx + e_listed)
        logger.info(f"[{i}/{len(files)}] {f.stem[:28]:28s} 控股{len(e_ctrl):3d} 关联交易{len(e_tx):3d} 兄弟公司{len(e_listed):3d}")

    # 去重：同一 (src, rel, dst, year) 只留一条，金额取最大（同一年多次披露时取合计口径）
    merged: dict[tuple, dict] = {}
    for e in all_edges:
        key = (e["src"], e["rel"], e["dst"], e["year"])
        e.setdefault("source", "rule")
        if key in merged:
            old = merged[key]
            if e.get("amount_yuan") and (not old.get("amount_yuan") or e["amount_yuan"] > old["amount_yuan"]):
                merged[key] = e
        else:
            merged[key] = e

    # 规则抽不到的控股链，用人工核对表补齐（每条都有年报出处，标记 source=curated）
    years = sorted({e["year"] for e in merged.values() if e.get("year")})
    # 按「年」判断是否已覆盖：原来只要某关系有任何一年被规则抽到就整条跳过，
    # 个别年份漏抽后就永远补不上（实测国睿 2025 那条 ULTIMATE 边因此缺失）。
    for holder, rel, sub in CURATED_CONTROL:
        targets = years if sub in {e["dst"] for e in merged.values()} else [""]
        for y in targets:
            if (holder, rel, sub, y) in merged:
                continue
            merged[(holder, rel, sub, y)] = {
                "src": holder, "rel": rel, "dst": sub, "year": y, "page": 0,
                "doc": sub, "evidence": "人工核对（年报「控股股东/实际控制人」章节）",
                "source": "curated",
            }

    edges = list(merged.values())

    # 节点表
    nodes: dict[str, dict] = {}
    for e in edges:
        for role in ("src", "dst"):
            name = e[role]
            if name not in nodes:
                nodes[name] = {"id": name, "name": name,
                               "type": TYPE_OF.get(name, "Entity"), "aliases": ALIASES.get(name, [])}
            # 兄弟公司带上代码
            if role == "dst" and e["rel"] == "LISTED_UNDER" and e.get("code"):
                nodes[name]["code"] = e["code"]

    (out_dir / "nodes.jsonl").write_text(
        "\n".join(json.dumps(n, ensure_ascii=False) for n in nodes.values()) + "\n", encoding="utf-8")
    (out_dir / "edges.jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in edges) + "\n", encoding="utf-8")

    # 统计
    from collections import Counter
    rel_cnt = Counter(e["rel"] for e in edges)
    logger.info(f"\n节点 {len(nodes)} 个，边 {len(edges)} 条（去重前 {len(all_edges)}）")
    for k, v in rel_cnt.most_common():
        logger.info(f"  {k:22s} {v}")
    logger.info(f"\n→ {out_dir / 'nodes.jsonl'}")
    logger.info(f"→ {out_dir / 'edges.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

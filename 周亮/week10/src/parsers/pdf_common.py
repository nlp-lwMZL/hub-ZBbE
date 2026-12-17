"""
PDF 解析公共逻辑：扫描页判定 / 噪声过滤 / 标题识别 / 表格独立成块 /
续表分段 / 缺表体检 / 数字修复。

三个 PDF parser（数字版 / 双栏 / 扫描版）共用这些函数，避免三份重复实现。
这些坑来自课程 PPT 第 6–11 页，每一条都是面试高频追问点。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterator

import pymupdf  # PyMuPDF 的新名字；旧的 import fitz 会告警

# ---------------------------------------------------------------- 噪声
# 注意：噪声规则只能靠样本观察得来，没有通用列表。换一批文档要重新看首页末页。
NOISE = [
    re.compile(r"^.{1,40}年度报告$"),
    re.compile(r"^\d+$"),              # 单独页码
    re.compile(r"^—\s*\d+\s*—$"),     # — 38 —
    re.compile(r"^www\..+$", re.I),
    re.compile(r"^[A-Z\s]{15,}$"),     # 全大写页眉
]

# 报告/表格类关键词，用于缺表体检
REPORT_KEYWORDS = re.compile(r"财务|会计|营业收入|净利润|资产|负债|金额|单位|万元|亿元|table|total", re.I)

# 数字 token：只动「本来就该是数字」的
NUM_TOKEN = re.compile(r"[0-9][0-9,.\s]*[0-9]|[0-9]")


def is_noise(line: str) -> bool:
    s = line.strip()
    return not s or any(p.match(s) for p in NOISE)


def is_scanned(page: pymupdf.Page, *, min_chars: int = 50) -> bool:
    """判扫描页：文字层字符数太少且有图片。

    判宽了：把只有一页图的正常页送 OCR，白花钱且识别更差。
    判窄了：扫描页当空白页，整页内容消失且不报错。
    两个方向都要有日志——见 parse 里的 decisions。
    """
    text = page.get_text()
    return len(text.strip()) < min_chars and bool(page.get_images())


def is_title(span: dict, line_text: str) -> bool:
    """标题三信号：字号 / 加粗且短 / 章节编号。宁可漏判，不要错判。"""
    size = span.get("size", 0)
    flags = span.get("flags", 0)
    is_bold = bool(flags & 2 ** 4)
    has_no = bool(re.match(r"^(第[一二三四五六七八九十\d]+[章节]|[一二三四五六七八九十]+、|\d+(\.\d+)*\s)", line_text))
    return size >= 14 or (is_bold and len(line_text) < 50) or has_no


def fix_broken_numbers(text: str) -> tuple[str, int]:
    """修 PDF 里跨行断掉的数字：「282,653,067.3 6」→「282,653,067.36」。

    保守：只处理含点或逗号的 token，否则「2024 年」会被粘成一坨。
    返回 (修复后文本, 修复次数)。必须留对照可抽查。
    """
    hits = 0

    def repl(m: re.Match) -> str:
        nonlocal hits
        tok = m.group(0)
        if " " not in tok or not re.search(r"[.,]", tok):
            return tok
        hits += 1
        return tok.replace(" ", "")

    return NUM_TOKEN.sub(repl, text), hits


def table_to_markdown(raw: list[list[str]]) -> str:
    """保留竖线结构——模型能看出这是张表，比扁平文本强。"""
    if not raw:
        return ""
    rows = []
    for r in raw:
        cells = [str(c).replace("|", "\\|").replace("\n", " ").strip() for c in r]
        rows.append("| " + " | ".join(cells) + " |")
    # 表头后加分隔行
    if len(rows) >= 2:
        ncol = len(raw[0])
        rows.insert(1, "| " + " | ".join(["---"] * ncol) + " |")
    return "\n".join(rows)


def split_long_table(header: list[str], body: list[list[str]], *, max_rows: int = 15) -> list[str]:
    """超长表格按行分段，不按字符截断。

    三段防线：数字不被切断 / 每段重复表头 / 标（续表 k/n）。
    """
    if len(body) <= max_rows:
        return [table_to_markdown([header] + body)]
    chunks = []
    total = (len(body) + max_rows - 1) // max_rows
    for k in range(total):
        seg = body[k * max_rows:(k + 1) * max_rows]
        prefix = f"（续表 {k + 1}/{total}）" if total > 1 else ""
        chunks.append(prefix + "\n" + table_to_markdown([header] + seg))
    return chunks


@dataclass
class PageStats:
    page: int
    decision: str  # scanned / digital
    chars: int
    images: int
    tables_found: int
    missing_table: bool


def missing_table_check(page: pymupdf.Page, stats: PageStats) -> bool:
    """缺表体检：提到财务/表格关键词却没抽出表格结构 = 缺表页。

    它衡量的是行列关系丢没丢，不是字有没有读到。
    不先量这个比例，就无法判断「检索不准」是索引问题还是数据问题。
    """
    text = page.get_text()
    if not REPORT_KEYWORDS.search(text):
        return False
    found = len(page.find_tables().tables)
    stats.tables_found = found
    return found == 0


def iter_title_stack(blocks: list[tuple[dict, str]]) -> Iterator[tuple[dict, str, str]]:
    """从 PyMuPDF 的 (span, text) 块产出 (span, text, section_path)。

    yield span 是为了让调用方自己决定怎么用标题信号（比如 flush 正文）；
    section_path 是维护好的标题栈。
    """
    stack: list[tuple[int, str]] = []
    for span, text in blocks:
        text = text.strip()
        if is_title(span, text):
            level = 1 if re.match(r"^第[一二三四五六七八九十\d]+章", text) else 2
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, text))
        yield span, text, " > ".join(t for _, t in stack)


def extract_blocks(page: pymupdf.Page) -> list[tuple[dict, str]]:
    """取页面文字块，带字号/加粗信息（纯文本提取会丢标题信号）。"""
    out: list[tuple[dict, str]] = []
    data = page.get_text("dict")
    for b in data.get("blocks", []):
        for line in b.get("lines", []):
            spans = line.get("spans", [])
            if not spans:
                continue
            text = "".join(s.get("text", "") for s in spans)
            out.append((spans[0], text))
    return out

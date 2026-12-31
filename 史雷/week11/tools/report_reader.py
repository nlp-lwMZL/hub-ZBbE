"""
读年报章节原文：把某一节整段调出来，而不是只给 top-k 片段。

为什么需要这个工具（而不是只靠检索）：
  检索擅长「找到相关的几段」，不擅长「把这一章读完」。真实投研里这两种动作都有：
  定位用检索，通读用整章。**而吃上下文的是后者**——一次读一章 ≈ 6~9k tokens，
  读五家就装不下了。
  这也正好是「上下文管理」这一讲需要的样本：膨胀来自长文本，不来自调用次数。

实现上刻意不依赖 embedding：直接读解析好的 JSON，按 `section_path` 过滤。
这样离线可用、可复现，也不会和检索链路的参数绑在一起。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data" / "cetc" / "parsed"

# 用户不会记得「第三节」这种编号，更可能说「管理层讨论」「经营情况」。
# 别名表是为了让工具能听懂人话，而不是逼用户背目录。
SECTION_ALIASES = {
    "管理层讨论": "管理层讨论与分析",
    "经营情况": "管理层讨论与分析",
    "经营讨论": "管理层讨论与分析",
    "重要事项": "重要事项",
    "公司治理": "公司治理",
    "财务报告": "财务报告",
    "财务报表": "财务报告",
    "股东": "股份变动及股东情况",
    "股权": "股份变动及股东情况",
    "环境": "环境和社会责任",
    "社会责任": "环境和社会责任",
    "债券": "债券相关情况",
    "优先股": "优先股相关情况",
    "公司简介": "公司简介和主要财务指标",
    "主要财务指标": "公司简介和主要财务指标",
}

# 章号兜底：不同公司（甚至同一批 PDF 的不同解析结果）section_path 粒度不一样。
# 太极、海康的解析结果里是「第三节 管理层讨论与分析」，国睿、四创、萤石只有「第三节」。
# 只按标题匹配会让一半公司读不到——这种「换个公司就失效」的问题在课上很致命，
# 因为它看起来像工具坏了，其实是数据形态不齐。
SECTION_NUM = {
    "公司简介和主要财务指标": "第二节",
    "管理层讨论与分析": "第三节",
    "公司治理": "第四节",
    "环境和社会责任": "第五节",
    "重要事项": "第六节",
    "股份变动及股东情况": "第七节",
    "优先股相关情况": "第八节",
    "债券相关情况": "第九节",
    "财务报告": "第十节",
}


def _match_section(section_path: list, want: str) -> bool:
    if len(section_path) < 2:
        return False
    head = section_path[1]
    if want in head:
        return True
    num = SECTION_NUM.get(want)
    return bool(num) and head.strip().startswith(num)


def _resolve(company: str, year: str) -> tuple[Path | None, str]:
    """按公司名或代码找解析文件，返回 (路径, 解析出的公司名)。"""
    if not DATA_DIR.exists():
        return None, ""
    key = (company or "").strip()
    candidates = sorted(DATA_DIR.glob(f"*_{year}_*.json"))
    for p in candidates:
        # 文件名形如 002368_2024_太极股份.json
        parts = p.stem.split("_")
        code = parts[0] if parts else ""
        name = parts[-1] if parts else ""
        if key and (key == code or key in name or name in key):
            return p, name
    return None, ""


def read_report_section(
    company: str,
    year: str,
    section: str,
    page_from: int | None = None,
    page_to: int | None = None,
    max_chars: int = 10_000,
) -> dict:
    path, name = _resolve(company, year)
    if path is None:
        return {
            "ok": False,
            "content": f"【年报章节·暂无数据】没有找到「{company}」{year} 年的解析版年报。"
                       f"当前可读的公司年限见 data/cetc/parsed/。",
            "error_type": "empty",
            "latency_ms": 0,
            "data": None,
        }

    doc = json.loads(path.read_text(encoding="utf-8"))
    blocks = doc.get("blocks") or []
    want = SECTION_ALIASES.get(section.strip(), section.strip())

    picked = []
    for b in blocks:
        if not _match_section(b.get("section_path") or [], want):
            continue
        page = int(b.get("page_num") or 0)
        if page_from and page < page_from:
            continue
        if page_to and page > page_to:
            continue
        text = (b.get("content") or "").strip()
        if text:
            picked.append((page, text))

    if not picked:
        return {
            "ok": False,
            "content": f"【年报章节·空】{name} {year} 年报里没有匹配「{section}」的章节。"
                       f"可读章节：管理层讨论 / 重要事项 / 公司治理 / 财务报告 / 股东情况。",
            "error_type": "empty",
            "latency_ms": 0,
            "data": None,
        }

    pages = [p for p, _ in picked]
    body_parts: list[str] = []
    total = 0
    last_page = None
    for page, text in picked:
        if page != last_page:
            body_parts.append(f"\n（第 {page} 页）")
            last_page = page
        body_parts.append(text)
        total += len(text)
        if total >= max_chars:
            break

    body = "\n".join(body_parts)
    truncated = total >= max_chars
    head = (
        f"【年报章节】{name} {year} 年年度报告 · {_title_of(blocks, want)}"
        f"\n页码范围：第 {min(pages)}–{max(pages)} 页，本次取 {len(picked)} 段"
        f"（{'已截断到' if truncated else '共'} {min(total, max_chars)} 字）"
        f"\n来源：{path.name}"
    )
    tail = "\n（本章还有后续内容，可用 page_from / page_to 分段继续读）" if truncated else ""
    return {
        "ok": True,
        "content": head + "\n" + body + tail,
        "error_type": None,
        "latency_ms": 0,
        "data": {"pages": [min(pages), max(pages)], "blocks": len(picked), "chars": total},
    }


def _title_of(blocks: list[dict], want: str) -> str:
    """找出这一节的可读标题；解析结果只有「第三节」时就退回章名。"""
    for b in blocks:
        if _match_section(b.get("section_path") or [], want):
            head = re.sub(r"\s+", " ", (b.get("section_path") or ["", want])[1]).strip()
            return head
    return want

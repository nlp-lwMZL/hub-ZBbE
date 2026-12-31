"""
从投研工作台的年报解析产物里切出演示语料（一次性脚本，产物已随项目提供）。

为什么要切：
   工作台的 data/cetc/parsed 每份年报约 2.5 MB，15 份共 28.5 MB，
   而且检索要走 FAISS + 本地 embedding（冷启动 20 秒以上）。
   课堂演示要的是「打开就能跑、毫秒级返回」，所以只保留和本演示相关的章节。

切什么：
   两家公司（太极股份、海康威视）× 两年（2023、2024），
   只留「主要会计数据 / 主要财务指标 / 主营业务分析 / 研发投入 /
   关联交易 / 关联方 / 控股股东 / 实际控制人」这些章节的块。

保留什么：
   每个块保留 block_type / content / page_num / section_path，
   文件头保留 meta（含 source_url），这样演示里的「出处」能一路追回巨潮的原始 PDF。

使用方式：
   python data/build_slice.py --src <工作台 data/cetc/parsed 的路径>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

# 只切这两家、这两年：演示题问的是「2024 年两家公司的对比」，2023 用来算同比。
TARGETS = [
    ("002368", "2023"), ("002368", "2024"),
    ("002415", "2023"), ("002415", "2024"),
]

# 章节名里含这些词的块才留。关键词按「学生会在演示里问到的内容」挑，
# 不是按「哪些章节重要」挑——语料越小，检索结果越干净，课堂上越不容易翻车。
SECTION_KEYWORDS = [
    "主要会计数据", "主要财务指标", "主营业务分析", "研发投入",
    "关联交易", "关联方", "控股股东", "实际控制人",
]

# 有些关键数字所在的块章节名不含上面的词（例如「分季度主要财务指标」），
# 所以再按内容兜一层：正文里出现这些字样的块一律保留。
CONTENT_KEYWORDS = ["营业收入（元）", "研发投入金额", "研发投入占营业收入比例"]


def keep(block: dict) -> bool:
    section = " / ".join(block.get("section_path") or [])
    if any(k in section for k in SECTION_KEYWORDS):
        return True
    content = block.get("content") or ""
    return any(k in content for k in CONTENT_KEYWORDS)


def main() -> None:
    parser = argparse.ArgumentParser(description="从工作台解析产物切出演示语料")
    parser.add_argument("--src", required=True, help="工作台 data/cetc/parsed 目录")
    args = parser.parse_args()
    src = Path(args.src).resolve()
    out_dir = HERE / "corpus"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((src.parent / "manifest.json").read_text(encoding="utf-8"))
    by_key = {(m["stock_code"], m["year"]): m for m in manifest}

    report = []
    for code, year in TARGETS:
        meta = by_key[(code, year)]
        raw = json.loads((src / f"{code}_{year}_{meta['company_name']}.json").read_text(encoding="utf-8"))
        blocks = raw["blocks"]
        kept = [
            {
                "block_type": b["block_type"],
                "content": b["content"],
                "page_num": b["page_num"],
                "section_path": b.get("section_path") or [],
            }
            for b in blocks if keep(b)
        ]
        doc = {
            "meta": {
                "stock_code": code,
                "company_name": meta["company_name"],
                "year": year,
                "title": meta["title"],
                "source_url": meta["source_url"],
                "sliced_from": f"data/cetc/parsed/{code}_{year}_{meta['company_name']}.json",
                "blocks_total": len(blocks),
                "blocks_kept": len(kept),
            },
            "blocks": kept,
        }
        path = out_dir / f"{code}_{year}_{meta['company_name']}.json"
        path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        chars = sum(len(b["content"]) for b in kept)
        report.append((path.name, len(blocks), len(kept), chars))

    print(f"{'文件':<34}{'原块数':>8}{'保留':>8}{'字符数':>10}")
    for name, total, kept_n, chars in report:
        print(f"{name:<34}{total:>8}{kept_n:>8}{chars:>10}")


if __name__ == "__main__":
    main()

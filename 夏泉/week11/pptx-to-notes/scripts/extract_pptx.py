#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 .pptx 的全部文字结构导出成可通读的 dump。

用法:
    python extract_pptx.py <deck.pptx> [dump.txt]

输出结构:
    SLIDE COUNT / SLIDE SIZE
    ===== SLIDE n (layout=...) =====
    --- shape: <name> | type=<type>
    <L0> 段落文本（<L0>/<L1> 表示段落缩进层级）
    | 表格 | 行 |（PPT 原生表格）
    [CHART] ...（图表类目与数值）
    --- NOTES:（讲者备注）

设计要点:
    * group（组合形状）递归进入，避免漏掉整块卡片文字
    * 表格单元格内的换行与竖线被清洗，保证结果可直接粘成 Markdown 表
    * 每个 shape 打印名称与类型，便于判断"图示页"该走哪种还原方式
"""

import sys
from pathlib import Path

# Windows 控制台默认 GBK，重配为 UTF-8，避免中文路径/输出乱码
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

try:
    from pptx import Presentation
except ImportError:
    sys.exit("缺少依赖: pip install python-pptx")


def clean_cell(text: str) -> str:
    """单元格清洗：换行 -> ' / '，竖线 -> ／，防止破坏 Markdown 表格。"""
    t = (text or "").replace("\r", "")
    t = " / ".join(part.strip() for part in t.split("\n") if part.strip())
    return t.replace("|", "／").strip()


def shape_type_name(sh) -> str:
    try:
        return str(sh.shape_type)
    except Exception:
        return "UNKNOWN"


def walk_shape(sh, depth, out):
    pad = "  " * depth

    # 1) 组合形状：递归
    if hasattr(sh, "shapes") and not getattr(sh, "has_text_frame", False):
        out.append(f"{pad}[GROUP] {sh.name}")
        for sub in sh.shapes:
            walk_shape(sub, depth + 1, out)
        return

    # 2) 原生表格
    if getattr(sh, "has_table", False):
        tbl = sh.table
        out.append(f"{pad}[TABLE] rows={len(tbl.rows)} cols={len(tbl.columns)}")
        for row in tbl.rows:
            cells = [clean_cell(c.text) for c in row.cells]
            out.append(f"{pad}| " + " | ".join(cells) + " |")
        return

    # 3) 图表
    if getattr(sh, "has_chart", False):
        out.append(f"{pad}[CHART] {sh.chart.chart_type}")
        try:
            cats = list(sh.chart.plots[0].categories)
            out.append(f"{pad}categories={cats}")
        except Exception:
            pass
        try:
            for series in sh.chart.series:
                out.append(f"{pad}series={series.name} values={list(series.values)}")
        except Exception:
            pass
        return

    # 4) 文本框：保留段落层级
    if getattr(sh, "has_text_frame", False):
        for para in sh.text_frame.paragraphs:
            text = "".join(r.text for r in para.runs).strip()
            if not text:
                continue
            out.append(f"{pad}<L{para.level}> {text}")


def extract(pptx_path: Path):
    prs = Presentation(str(pptx_path))
    out = [f"SLIDE COUNT: {len(prs.slides)}",
           f"SLIDE SIZE: {prs.slide_width} x {prs.slide_height}", ""]

    for idx, slide in enumerate(prs.slides, 1):
        try:
            layout = slide.slide_layout.name
        except Exception:
            layout = "?"
        out.append("=" * 70)
        out.append(f"### SLIDE {idx}  (layout={layout})")
        for sh in slide.shapes:
            out.append(f"--- shape: {sh.name} | type={shape_type_name(sh)}")
            walk_shape(sh, 0, out)
        if getattr(slide, "has_notes_slide", False):
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                out.append("--- NOTES:")
                out.append(notes)
        out.append("")
    return out


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    pptx_path = Path(sys.argv[1])
    if not pptx_path.exists():
        sys.exit(f"文件不存在: {pptx_path}")
    dump_path = Path(sys.argv[2]) if len(sys.argv) > 2 else pptx_path.with_suffix(".dump.txt")

    lines = extract(pptx_path)
    dump_path.parent.mkdir(parents=True, exist_ok=True)
    dump_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"OK  {len(lines)} lines -> {dump_path}")


if __name__ == "__main__":
    main()

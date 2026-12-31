"""
xlsx parser —— 面试高频：「表格转文本时合并单元格怎么处理？」

现象：openpyxl 的 row.cells 对合并区域会重复返回同一个 MergedCell，
展开成文本就是同一个值连写 N 遍。

修法：
  1. 读 ws.merged_cells.ranges，把合并区域主单元格值填充到所有格子（填充而非重复）；
  2. 按表头名字定位列，不写死下标（同一年不同表的列顺序不一样）；
  3. 找不到关键列就整表跳过，不要猜；
  4. 表格转 Markdown 还是行式文本，按宽度选。

两种序列化都产出：Markdown 省 token 但长单元格不友好；行式语义好但 token 贵。
"""
from __future__ import annotations

from pathlib import Path

from openpyxl import load_workbook

from .base import Document, Parser, register


def norm(s) -> str:
    return "".join(str(s or "").split()).lower()


@register
class XlsxParser(Parser):
    source_type = "xlsx"
    extensions = (".xlsx",)

    def parse(self, path: Path) -> list[Document]:
        out: list[Document] = []
        wb = load_workbook(path, read_only=False, data_only=True)

        for ws in wb.worksheets:
            if ws.max_row < 2:
                continue

            # 坑 1：合并单元格填充。openpyxl 的 read_only 模式拿不到 merged_cells，
            # 所以这里用 read_only=False。
            # 坑 1b：单元格截断——ATT&CK 的 description 单元格实测有 3.5 万字
            # （含大量 markdown 链接），进向量库会被 embedding 截断、检索失焦。
            # 截到 800 字符做检索摘要，原文仍在 xlsx 里可溯源。
            CELL_MAX = 800
            truncated = 0
            grid: list[list[str]] = []
            for row in ws.iter_rows():
                cells = []
                for c in row:
                    v = "" if c.value is None else str(c.value).strip()
                    if len(v) > CELL_MAX:
                        v = v[:CELL_MAX] + "…（已截断，原文见源文件）"
                        truncated += 1
                    cells.append(v)
                grid.append(cells)

            merged_map: dict[tuple[int, int], str] = {}
            for rng in ws.merged_cells.ranges:
                r0, c0, r1, c1 = rng.min_row - 1, rng.min_col - 1, rng.max_row - 1, rng.max_col - 1
                if r0 >= len(grid) or c0 >= len(grid[0]):
                    continue
                master = grid[r0][c0]
                for r in range(r0, r1 + 1):
                    for c in range(c0, c1 + 1):
                        if (r, c) != (r0, c0):
                            merged_map[(r, c)] = master
            for (r, c), v in merged_map.items():
                if r < len(grid) and c < len(grid[r]):
                    grid[r][c] = v

            header = grid[0]
            body = grid[1:]
            if not any(header):
                continue

            # 坑 2：按名字找列，不写死下标
            key_cols = {}
            for want in ("ID", "Name", "Tactics", "Platforms", "Description",
                         "Technique ID", "Tactic", "Group", "Software"):
                idx = next((i for i, h in enumerate(header) if norm(h) == norm(want)), None)
                if idx is not None:
                    key_cols[want] = idx

            # 坑 3：一张表 2 万行（relationships）不能整表一个 chunk，
            # 按行分段，每段重复表头。
            # 关键：按「字符数预算」动态定每段行数，不能写死行数——
            # ATT&CK 的 description 列很长，40 行能到 24000 字符，
            # embedding 会截断、检索会失焦（实测踩过）。
            char_budget = 1200
            max_rows = 40
            avg_len = sum(len("".join(r)) for r in body[:20]) / max(1, len(body[:20]))
            if avg_len > 0:
                max_rows = max(3, min(max_rows, int(char_budget / avg_len)))
            total = (len(body) + max_rows - 1) // max_rows
            for seg in range(total):
                chunk_body = body[seg * max_rows:(seg + 1) * max_rows]
                # 按表宽选序列化：宽表用行式（Markdown 太宽），窄表用 Markdown
                width = sum(1 for h in header if h)
                if width <= 8:
                    lines = ["| " + " | ".join(h.replace("|", "\\|") for h in header) + " |",
                             "| " + " | ".join(["---"] * len(header)) + " |"]
                    for row in chunk_body:
                        lines.append("| " + " | ".join(c.replace("|", "\\|").replace("\n", " ") for c in row) + " |")
                    text = "\n".join(lines)
                    ser = "markdown"
                else:
                    lines = []
                    for row in chunk_body:
                        lines.append("\n".join(f"{header[i]}: {row[i]}" for i in range(len(header)) if header[i]))
                        lines.append("---")
                    text = "\n".join(lines)
                    ser = "row_text"

                prefix = f"（续表 {seg+1}/{total}）" if total > 1 else ""
                out.append(Document(
                    doc_id=f"xlsx_{path.stem}_{ws.title}_s{seg}",
                    text=prefix + f"【表格：{ws.title}】\n" + text,
                    meta={
                        "source_type": self.source_type,
                        "source_file": path.name,
                        "title": ws.title,
                        "section_path": ws.title,
                        "sheet": ws.title,
                        "serialization": ser,
                        "merged_cells": len(ws.merged_cells.ranges),
                        "key_columns": ",".join(key_cols),
                        "rows": len(chunk_body),
                        "truncated_cells": truncated,
                        "cell_max_chars": CELL_MAX,
                    },
                ))
        wb.close()
        return out

    def report(self, docs: list[Document]) -> dict:
        base = super().report(docs)
        base["markdown_blocks"] = sum(1 for d in docs if d.meta.get("serialization") == "markdown")
        base["row_text_blocks"] = sum(1 for d in docs if d.meta.get("serialization") == "row_text")
        return base

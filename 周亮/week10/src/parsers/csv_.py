"""
CSV parser —— 基础解析，但承担一个教学任务：讲清「CSV 什么时候不该进向量库」。

CSV 是结构化数据：10 万行的资产清单、漏洞台账，问题本质是查询
（过滤/聚合/排序），不是语义相似。整表塞进向量库是错的。

这里的做法是：转成带列名前缀的行式文本进库（用于语义问答），
但在 meta 里标 structured=True，并在报告里打印告警——
提醒检索层对这类数据优先考虑精确查询通道，而不是向量。
"""
from __future__ import annotations

import csv
from pathlib import Path

from .base import Document, Parser, register


@register
class CsvParser(Parser):
    source_type = "csv"
    extensions = (".csv",)

    def parse(self, path: Path) -> list[Document]:
        out: list[Document] = []
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            header = reader.fieldnames or []
            for i, row in enumerate(reader):
                # 列名: 值 的行式文本——单独看一行也能解释自己
                lines = [f"{k}: {str(v).strip()}" for k, v in row.items()
                         if v is not None and str(v).strip()]
                if not lines:
                    continue
                out.append(Document(
                    doc_id=f"csv_{path.stem}_{i}",
                    text="\n".join(lines),
                    meta={
                        "source_type": self.source_type,
                        "source_file": path.name,
                        "title": path.stem,
                        "section_path": "",
                        "structured": True,  # ★ 检索层读到这个标记要走精确通道
                        "row_index": i,
                        "columns": ",".join(header),
                    },
                ))
        return out

    def report(self, docs: list[Document]) -> dict:
        base = super().report(docs)
        base["structured_rows"] = len(docs)
        base["warning"] = "CSV 是结构化数据：过滤/聚合/排序应走 SQL 或精确通道，不是向量相似度"
        return base

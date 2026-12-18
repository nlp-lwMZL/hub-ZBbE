"""
PDF 数字版 parser —— 坑最多的一个，面试追问密度最高。

深挖五个点（课程 PPT 第 6–11 页）：
  1. 扫描页判定（带逐页决策日志）
  2. 噪声过滤 + 标题识别（三信号）
  3. 表格独立成块 + 拼最近标题（块要能自己解释自己）
  4. 超长表格按行分段 + 续表 k/n + 缺表体检
  5. 数字跨行修复（保守规则 + 前后对照）

每个块都带页码 + 章节路径——引用能不能核验全靠这两个字段。
"""
from __future__ import annotations

import re
from pathlib import Path

import pymupdf

from .base import Document, Parser, register
from .pdf_common import (
    PageStats, extract_blocks, fix_broken_numbers, is_noise, is_scanned,
    is_title, iter_title_stack, missing_table_check, split_long_table,
    table_to_markdown,
)


@register
class PdfDigitalParser(Parser):
    source_type = "pdf_digital"
    extensions = (".pdf",)

    def __init__(self) -> None:
        self.decisions: list[PageStats] = []  # 逐页判定日志，parse 后可读
        self.number_fixes = 0

    def parse(self, path: Path) -> list[Document]:
        self.decisions = []
        self.number_fixes = 0
        docs: list[Document] = []
        doc = pymupdf.open(path)
        title = path.stem

        for pi, page in enumerate(doc):
            stats = PageStats(
                page=pi + 1, decision="", chars=0, images=0,
                tables_found=0, missing_table=False,
            )
            stats.chars = len(page.get_text().strip())
            stats.images = len(page.get_images())
            stats.decision = "scanned" if is_scanned(page) else "digital"
            stats.missing_table = missing_table_check(page, stats)
            self.decisions.append(stats)

            if stats.decision == "scanned":
                # 数字版里混进扫描页：不丢，走 OCR 降级（复用 pdf_scan 的逻辑）
                from .pdf_scan import ocr_page
                text = ocr_page(page)
                self._emit(docs, path, title, text, pi + 1, "", "ocr_fallback")
                continue

            # ---- 表格先抽出来，独立成块 ----
            # 关键：遇表格先 flush 正文，别让表头黏在上一段末尾。
            buf: list[str] = []
            section = ""
            for span, line, section_path in iter_title_stack(extract_blocks(page)):
                if is_noise(line):
                    continue
                if is_title(span, line):
                    if buf:
                        self._emit(docs, path, title, "\n".join(buf), pi + 1, section, "text")
                        buf = []
                    section = section_path  # 用标题栈维护的章节路径
                buf.append(line)
            if buf:
                self._emit(docs, path, title, "\n".join(buf), pi + 1, section, "text")

            # ---- 表格块 ----
            try:
                tables = page.find_tables()
            except Exception:
                tables = None
            if tables:
                for ti, tab in enumerate(tables.tables):
                    raw = tab.extract()
                    if not raw or len(raw) < 2:
                        continue
                    header = [str(c or "") for c in raw[0]]
                    body = [[str(c or "") for c in r] for r in raw[1:]]
                    # 表头拼在块首（不是块尾）：让块能自己解释自己
                    for si, md in enumerate(split_long_table(header, body)):
                        self._emit(
                            docs, path, title,
                            f"【表格】{section or title}\n{md}",
                            pi + 1, section, "table", table_idx=ti, seg=si,
                        )

        doc.close()
        return docs

    def _emit(
        self, docs: list[Document], path: Path, title: str, text: str,
        page: int, section: str, block_type: str, *, table_idx: int = 0, seg: int = 0,
    ) -> None:
        text, n = fix_broken_numbers(text)
        self.number_fixes += n
        text = text.strip()
        if not text:
            return
        suffix = f"_t{table_idx}s{seg}" if block_type == "table" else ""
        docs.append(Document(
            doc_id=f"pdfdig_{path.stem}_p{page}_{block_type}{suffix}_{len(docs)}",
            text=text,
            meta={
                "source_type": self.source_type,
                "source_file": path.name,
                "title": title,
                "section_path": section,
                "page": page,
                "block_type": block_type,  # text / table / ocr_fallback
                "url": "https://nvlpubs.nist.gov/",
            },
        ))

    def report(self, docs: list[Document]) -> dict:
        base = super().report(docs)
        scanned = sum(1 for d in self.decisions if d.decision == "scanned")
        missing = sum(1 for d in self.decisions if d.missing_table)
        tables = sum(1 for d in docs if d.meta.get("block_type") == "table")
        base.update({
            "pages": len(self.decisions),
            "scanned_pages": scanned,
            "missing_table_pages": missing,
            "missing_table_rate": round(missing / max(1, len(self.decisions)), 3),
            "table_blocks": tables,
            "number_fixes": self.number_fixes,
        })
        return base

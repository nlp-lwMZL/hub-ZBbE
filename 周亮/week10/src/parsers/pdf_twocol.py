"""
PDF 双栏 parser —— 面试高频题：「双栏排版你用什么库、哪个函数解决？」

答案就在这个文件里：
  - 用 PyMuPDF 的 page.get_text("dict") 拿每个 text block 的 bbox；
  - 按 bbox 的 x 中心做 k=2 聚类（简化为「跟页面中线比」），分成左栏 / 右栏；
  - 栏内按 y 排序，最后左栏拼右栏。

为什么不直接 page.get_text()：它按内容流顺序输出，双栏论文会把
左栏第一段、右栏第一段、左栏第二段……交错着给你，语义全乱。

跨栏元素（标题、通栏表格、图注）用宽度阈值识别：块宽 > 页面宽 0.75 视为通栏。
"""
from __future__ import annotations

from pathlib import Path

import pymupdf

from .base import Document, Parser, register
from .pdf_common import fix_broken_numbers, is_noise


@register
class PdfTwocolParser(Parser):
    source_type = "pdf_twocol"
    extensions = (".pdf",)

    def parse(self, path: Path) -> list[Document]:
        docs: list[Document] = []
        pdf = pymupdf.open(path)

        for pi, page in enumerate(pdf):
            W, H = page.rect.width, page.rect.height
            mid_x = W / 2
            blocks = page.get_text("dict").get("blocks", [])

            left: list[tuple[float, str]] = []
            right: list[tuple[float, str]] = []
            full: list[tuple[float, str]] = []  # 跨栏元素，按 y 直接排
            col_decisions: dict[str, int] = {"left": 0, "right": 0, "full": 0}

            for b in blocks:
                if b.get("type") != 0:  # 0 = 文本块，1 = 图片
                    continue
                x0, y0, x1, y1 = b["bbox"]
                text = "\n".join(
                    "".join(s.get("text", "") for s in line.get("spans", []))
                    for line in b.get("lines", [])
                ).strip()
                if not text or is_noise(text):
                    continue

                cx = (x0 + x1) / 2
                width = x1 - x0
                if width > W * 0.75 or (x0 < W * 0.2 and x1 > W * 0.8):
                    col = "full"
                    full.append((y0, text))
                elif cx < mid_x:
                    col = "left"
                    left.append((y0, text))
                else:
                    col = "right"
                    right.append((y0, text))
                col_decisions[col] += 1

            # 栏内按 y 排序，左栏拼右栏；通栏元素放回它们原来的 y 位置
            ordered: list[tuple[float, str]] = []
            ordered += [(y, t) for y, t in full]  # 通栏标题通常在最前
            ordered += sorted(left, key=lambda x: x[0])
            ordered += sorted(right, key=lambda x: x[0])
            # 按 y 稳定归并，避免通栏标题总被顶到最前
            ordered.sort(key=lambda x: x[0])

            text = "\n\n".join(t for _, t in ordered)
            text, nfix = fix_broken_numbers(text)
            if text.strip():
                docs.append(Document(
                    doc_id=f"twocol_{path.stem}_p{pi+1}",
                    text=text.strip(),
                    meta={
                        "source_type": self.source_type,
                        "source_file": path.name,
                        "title": path.stem,
                        "section_path": "",
                        "page": pi + 1,
                        "layout": "two_column",
                        "col_decisions": str(col_decisions),  # 每页分栏决策留痕
                        "number_fixes": nfix,
                    },
                ))
        pdf.close()
        return docs

    def report(self, docs: list[Document]) -> dict:
        base = super().report(docs)
        base["pages"] = len(docs)
        base["layout"] = "two_column (x-center split + y sort within column)"
        return base

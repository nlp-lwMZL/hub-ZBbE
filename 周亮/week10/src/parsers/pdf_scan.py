"""
PDF 扫描版 parser —— 只验证「判扫描页 → 走 OCR」流程，不追准确率。

OCR 用 RapidOCR（CPU，PP-OCR 的 ONNX 版）：pip 装完 onnxruntime 就能跑，
不需要 GPU。但要知道它的边界：只做检测+识别，没有版面分析，
输出是行级碎片，表格/分栏/阅读顺序它一概不管——这些要在自己的后处理里做。

本项目只有 1 份自造扫描件，原文已知，可以算 OCR 字准确率。
"""
from __future__ import annotations

from pathlib import Path

import pymupdf
import numpy as np

from .base import Document, Parser, register

# RapidOCR 懒加载：只有真遇到扫描页才 import，避免数字版 PDF 也付 import 代价
_ocr = None


def get_ocr():
    global _ocr
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr = RapidOCR()
    return _ocr


def ocr_page(page: pymupdf.Page) -> str:
    """把一页渲染成图 → RapidOCR → 拼文本。返回行级碎片拼接结果。"""
    engine = get_ocr()
    pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2))  # 2x 分辨率，OCR 更准
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        img = img[:, :, :3]
    result, _ = engine(img)
    if not result:
        return ""
    # result: [(bbox, text, score), ...]；按 y 排序还原阅读顺序
    items = sorted(result, key=lambda r: (r[0][0][1], r[0][0][0]))
    return "\n".join(r[1] for r in items)


@register
class PdfScanParser(Parser):
    source_type = "pdf_scan"
    extensions = (".pdf",)

    def parse(self, path: Path) -> list[Document]:
        docs: list[Document] = []
        pdf = pymupdf.open(path)
        for pi, page in enumerate(pdf):
            text = ocr_page(page)
            if not text.strip():
                continue
            docs.append(Document(
                doc_id=f"scan_{path.stem}_p{pi+1}",
                text=text.strip(),
                meta={
                    "source_type": self.source_type,
                    "source_file": path.name,
                    "title": path.stem,
                    "section_path": "",
                    "page": pi + 1,
                    "ocr_engine": "RapidOCR-CPU (no layout analysis)",
                    "synthetic": True,
                },
            ))
        pdf.close()
        return docs

    def report(self, docs: list[Document]) -> dict:
        base = super().report(docs)
        base["ocr"] = "RapidOCR CPU"
        base["note"] = "自造扫描件，原文已知可算字准确率；只验证流程"
        return base

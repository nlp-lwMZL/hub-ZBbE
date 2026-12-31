"""
docx parser —— 面试必问题：「为什么 doc.paragraphs 不够用？」

因为正文不一定在 body 的段落里：
  - 表格在 w:tbl（doc.paragraphs 整个漏掉）
  - 页眉页脚在 section.header/footer
  - 文本框 / 浮动图片在 w:txbxContent
  - 目录是 TOC 域（doc.paragraphs 只拿到域代码或空文本）
  - 分栏是 sectPr/cols（拿到但顺序是错的）

正确做法：遍历 document.element.body 的 XML 子节点，按 w:p / w:tbl 的
原始顺序取（表格和段落的相对位置不丢）；页眉页脚单独遍历 sections；
文本框走 xpath；TOC 域直接丢弃（对 RAG 没价值，还是纯噪声）。
"""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.oxml.ns import qn

from .base import Document as Doc
from .base import Parser, register

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _text_of_p(p) -> str:
    """取段落的全部 w:t，包括文本框里的。"""
    texts = []
    for t in p.iter(qn("w:t")):
        if t.text:
            texts.append(t.text)
    return "".join(texts).strip()


def _table_to_md(tbl) -> str:
    """表格转 Markdown，合并单元格填充主单元格值（不是重复输出）。"""
    # 用 docx 的 table model 拿到逻辑网格；合并单元格会重复返回同一个 _Tc 对象
    rows = []
    for row in tbl.rows:
        cells = []
        seen: set[int] = set()
        for cell in row.cells:
            ident = id(cell._tc)
            if ident in seen:
                cells.append("")  # 合并区域的延续格填空，避免同一值连写 N 遍
            else:
                seen.add(ident)
                cells.append(cell.text.replace("\n", " ").replace("|", "\\|").strip())
        rows.append(cells)
    if not rows:
        return ""
    lines = ["| " + " | ".join(rows[0]) + " |",
             "| " + " | ".join(["---"] * len(rows[0])) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def _is_toc(p) -> bool:
    xml = p.xml
    return "TOC" in xml or "fldChar" in xml and "instrText" in xml


@register
class DocxParser(Parser):
    source_type = "docx"
    extensions = (".docx",)

    def parse(self, path: Path) -> list[Doc]:
        doc = Document(path)
        out: list[Doc] = []

        # 坑 1+2：页眉页脚（doc.paragraphs 读不到，单独遍历 sections）
        headers: list[str] = []
        footers: list[str] = []
        for sec in doc.sections:
            for p in sec.header.paragraphs:
                if p.text.strip():
                    headers.append(p.text.strip())
            for p in sec.footer.paragraphs:
                if p.text.strip():
                    footers.append(p.text.strip())

        title = path.stem
        section = ""
        buf: list[str] = []
        idx = 0

        def flush(block_type: str = "text") -> None:
            nonlocal buf
            text = "\n".join(buf).strip()
            if text:
                out.append(Doc(
                    doc_id=f"docx_{path.stem}_{block_type}_{idx}_{len(out)}",
                    text="\n".join(dict.fromkeys(headers)) + "\n" + text
                         + "\n" + "\n".join(dict.fromkeys(footers)),
                    meta={
                        "source_type": self.source_type,
                        "source_file": path.name,
                        "title": title,
                        "section_path": section,
                        "block_type": block_type,
                        "synthetic": True,
                    },
                ))
            buf = []

        # 坑 3+4+5：按 body XML 原始顺序遍历 w:p / w:tbl，保留相对位置
        body = doc.element.body
        for child in body.iterchildren():
            tag = child.tag
            if tag == qn("w:p"):
                text = _text_of_p(child)
                if not text:
                    continue
                if _is_toc(child):
                    continue  # 目录域：直接丢，对 RAG 没价值
                # 坑：分栏后段落顺序会乱，但 XML 顺序是权威的
                if text.startswith(("一、", "二、", "三、", "四、")) or len(text) < 20:
                    section = text if not section else section
                buf.append(text)
            elif tag == qn("w:tbl"):
                flush("text")  # 遇表格先收尾正文，别让表头黏在上一段末尾
                # 用 python-docx 的 table 对象取逻辑网格
                from docx.table import Table
                tbl = Table(child, doc)
                md = _table_to_md(tbl)
                if md:
                    out.append(Doc(
                        doc_id=f"docx_{path.stem}_table_{idx}_{len(out)}",
                        text=f"【表格】{section or title}\n{md}",
                        meta={
                            "source_type": self.source_type,
                            "source_file": path.name,
                            "title": title,
                            "section_path": section,
                            "block_type": "table",
                            "synthetic": True,
                        },
                    ))
            idx += 1

        flush("text")
        return out

    def report(self, docs: list[Document]) -> dict:
        base = super().report(docs)
        base["synthetic"] = True
        base["note"] = "自造 docx：六个坑已处理，已知原文可算还原率"
        return base

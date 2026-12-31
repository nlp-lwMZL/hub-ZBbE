"""
Markdown parser —— 最简单的那个，用来演示「一个格式一个文件」的写法。

关键点：md 不是纯文本，它有标题层级。标题层级要落到 section_path，
因为下游引用要说清「这段话出自哪一节」——没有 section_path，
答案里的「来源：xxx.md」就只是一句废话，面试官一问就穿。

故意不做的事（留给 03_chunk.py）：
    不在这里切块。parser 的职责是「读对」，不是「切好」。
    混在一起做，解析错误会伪装成检索不准，排查时分不清是谁的锅。
"""
from __future__ import annotations

import re
from pathlib import Path

from .base import Document, Parser, register

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
# ATX 标题的闭合井号（### 标题 ###）也要去掉
_TRAILING_HASH = re.compile(r"\s+#+\s*$")


@register
class MarkdownParser(Parser):
    source_type = "md"
    extensions = (".md", ".markdown")

    def parse(self, path: Path) -> list[Document]:
        raw = path.read_text(encoding="utf-8", errors="replace")
        lines = raw.splitlines()

        title = path.stem
        # 标题栈：level -> 标题文本。用栈维护当前所处的章节路径。
        stack: list[tuple[int, str]] = []
        buf: list[str] = []
        docs: list[Document] = []
        section_start = 1

        def flush() -> None:
            nonlocal buf
            text = "\n".join(buf).strip()
            if not text:
                buf = []
                return
            docs.append(
                Document(
                    doc_id=f"md_{path.stem}_{len(docs)}",
                    text=text,
                    meta={
                        "source_type": self.source_type,
                        "source_file": path.name,
                        "title": title,
                        "section_path": " > ".join(t for _, t in stack),
                        "line_start": section_start,
                    },
                )
            )
            buf = []

        for lineno, line in enumerate(lines, start=1):
            m = _HEADING.match(line)
            if not m:
                buf.append(line)
                continue

            # 遇到标题：先把上一段收尾，再更新标题栈
            flush()
            level, text = len(m.group(1)), _TRAILING_HASH.sub("", m.group(2)).strip()
            if level == 1 and not stack:
                title = text
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, text))
            section_start = lineno + 1

        flush()
        return docs

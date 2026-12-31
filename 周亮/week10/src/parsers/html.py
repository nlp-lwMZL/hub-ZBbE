"""
html parser —— 深挖噪声剥离。

真实业务的 html 文档（Confluence 导出、离线文档站）最大问题不是解析，
是噪声：nav / aside / footer / script / style / cookie banner。
留着它们，同一句话会在每页重复出现，把正文挤出召回池。

用 BeautifulSoup 的 decompose() 直接删节点（不是正则——正则删 html 迟早翻车）。
正文提取策略：优先 <article>/<main>，其次取文本密度最高的 <div>。

OWASP bundle 里每篇有 18–34 个 <nav>、6 个 <script>，是很好的练手语料。
"""
from __future__ import annotations

import re
from pathlib import Path

from bs4 import BeautifulSoup

from .base import Document, Parser, register

DROP_TAGS = ["script", "style", "nav", "aside", "footer", "header",
             "form", "noscript", "svg", "iframe"]
DROP_CLASSES = re.compile(
    r"cookie|banner|advert|sidebar|breadcrumb|pagination|menu|toolbar|related|social|share",
    re.I,
)


@register
class HtmlParser(Parser):
    source_type = "html"
    extensions = (".html", ".htm")

    def __init__(self) -> None:
        self.noise_stats: dict[str, int] = {}

    def parse(self, path: Path) -> list[Document]:
        raw = path.read_bytes()
        # 编码探测：先看 meta charset，再 utf-8，最后 latin-1 兜底
        text = raw.decode("utf-8", errors="replace")
        m = re.search(rb'charset=["\']?([\w-]+)', raw[:2000], re.I)
        if m and m.group(1).decode(errors="ignore").lower() not in ("utf-8", "utf8"):
            try:
                text = raw.decode(m.group(1).decode())
            except (LookupError, UnicodeDecodeError):
                pass

        soup = BeautifulSoup(text, "html.parser")
        noise = {tag: len(soup.find_all(tag)) for tag in DROP_TAGS}
        self.noise_stats = noise

        title = ""
        if soup.title and soup.title.string:
            title = soup.title.string.strip()

        # 删噪声节点（decompose 从树里彻底移除）
        for tag in DROP_TAGS:
            for node in soup.find_all(tag):
                node.decompose()
        # 按 class/id 删
        for node in soup.find_all(attrs={"class": DROP_CLASSES}):
            node.decompose()
        for node in soup.find_all(attrs={"id": DROP_CLASSES}):
            node.decompose()

        # 正文提取：article/main 优先；否则取文本最长的 div
        body = soup.find("article") or soup.find("main") or soup.body or soup
        divs = body.find_all("div")
        if divs and not (soup.find("article") or soup.find("main")):
            best = max(divs, key=lambda d: len(d.get_text(strip=True)))
            if len(best.get_text(strip=True)) > len(body.get_text(strip=True)) * 0.3:
                body = best

        out: list[Document] = []
        buf: list[str] = []
        section = ""

        def flush() -> None:
            nonlocal buf
            t = "\n".join(buf).strip()
            if t:
                out.append(Document(
                    doc_id=f"html_{path.stem}_{len(out)}",
                    text=t,
                    meta={
                        "source_type": self.source_type,
                        "source_file": path.name,
                        "title": title or path.stem,
                        "section_path": section,
                        "noise_removed": str(noise),
                    },
                ))
            buf = []

        for el in body.find_all(["h1", "h2", "h3", "h4", "p", "li", "pre", "tr"]):
            tag = el.name
            t = el.get_text(" ", strip=True)
            if not t:
                continue
            if tag in ("h1", "h2", "h3", "h4"):
                flush()
                section = t
            buf.append(t)
        flush()
        return out

    def report(self, docs: list[Document]) -> dict:
        base = super().report(docs)
        base["noise_removed"] = str(self.noise_stats)
        base["nav_removed"] = self.noise_stats.get("nav", 0)
        return base

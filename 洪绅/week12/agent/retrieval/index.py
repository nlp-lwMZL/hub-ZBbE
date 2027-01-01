import asyncio
import logging
from pathlib import Path
from threading import Lock

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer

# 记录无法访问或解析的资料，便于定位缺失的检索来源。
log = logging.getLogger(__name__)


def pages(path: Path, source: str):
    """逐项生成来源标签和正文。PDF 按页读取并从 1 开始标号，文本文件整体读取。"""
    if path.suffix.lower() == ".pdf":
        with path.open("rb") as stream:
            for number, page in enumerate(PdfReader(stream).pages, 1):
                yield f"{source}#page={number}", page.extract_text()
    else:
        yield source, path.read_text(encoding="utf-8-sig")


class KnowledgeBase:
    """首次检索和目录变化时才构建内存索引。"""

    def __init__(self, root: Path):
        """记录资料根目录并创建线程锁，延迟到第一次检索时构建索引。"""
        self.root = root
        self.snapshot = None
        self.lock = Lock()

    def files(self):
        """按路径枚举支持的普通文件，生成路径及修改时间、大小、inode 组成的快照项。"""
        for path in sorted(self.root.rglob("*")):
            if path.suffix.lower() not in {".md", ".txt", ".markdown", ".csv", ".pdf"}:
                continue
            try:
                if path.is_symlink() or not path.is_file():
                    continue
                stat = path.stat()
                yield path, (stat.st_mtime_ns, stat.st_size, stat.st_ino)
            except OSError:
                log.warning("无法访问 %s", path)

    def refresh(self):
        """文件快照变化时重新切分文档并训练字符级 TF-IDF 索引，记录无法解析或没有正文的文件。"""
        snapshot = dict(self.files())
        if snapshot == self.snapshot:
            return
        chunks = []
        skipped = []
        for path in snapshot:
            source = str(path.relative_to(self.root))
            before = len(chunks)
            try:
                for label, text in pages(path, source):
                    # 每段最多 500 个字符，步长 420，让相邻段重叠 80 个字符，减少跨段漏检。
                    for start in range(0, len(text), 420):
                        part = text[start : start + 500].strip()
                        if part:
                            chunks.append((f"{label}@{start}", part))
                        if start + 500 >= len(text):
                            break
            except Exception as exc:  # noqa: BLE001 - 隔离单个损坏文档
                log.warning("解析失败 %s (%s)", source, type(exc).__name__)
                skipped.append(source)
            else:
                if before == len(chunks):
                    skipped.append(source)
        if chunks:
            vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 3))
            self.matrix = vectorizer.fit_transform([part for _, part in chunks])
            self.vectorizer = vectorizer
        self.chunks = chunks
        self.warning = (
            ("\n部分文件解析失败或无文本：" + "、".join(skipped[:5])) if skipped else ""
        )
        self.snapshot = snapshot

    async def search(self, query: str) -> str:
        """将文件读取和向量计算交给工作线程，避免阻塞其他异步任务。"""
        return await asyncio.to_thread(self._search, query)

    def _search(self, query):
        """在锁内刷新并查询同一版索引，返回最多三个得分为正的片段及其出处。"""
        with self.lock:
            self.refresh()
            if not self.chunks:
                return "知识库为空，请在 docs 下放入文本或带文本层的 PDF" + self.warning
            # TF-IDF 默认按行做 L2 归一化，因此点积就是查询和各片段的余弦相似度。
            scores = (
                (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
            )
            hits = [
                f"[{self.chunks[i][0]}] {self.chunks[i][1]}"
                for i in (-scores).argsort()[:3]
                if scores[i] > 0
            ]
            return ("\n\n".join(hits) or "无匹配资料") + self.warning

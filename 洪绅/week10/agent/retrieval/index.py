import asyncio
import json
import logging
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import faiss
import numpy as np
from filelock import FileLock
from pypdf import PdfReader

from .embedding import MODEL, REVISION, WEIGHTS, embed

SIZE, STRIDE = 500, 420

log = logging.getLogger(__name__)


def pages(path: Path, source: str):
    if path.suffix.lower() == ".pdf":
        with path.open("rb") as stream:
            for number, page in enumerate(PdfReader(stream).pages, 1):
                yield f"{source}#page={number}", page.extract_text()
    else:
        yield source, path.read_text(encoding="utf-8-sig")


class KnowledgeBase:
    """按文档内容和模型版本复用本地 FAISS 索引。"""

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.cache = self.root.parent / ".agent-data" / "rag" / self.root.name
        self.snapshot = None
        self.lock = Lock()

    def files(self):
        for path in sorted(self.root.rglob("*")):
            if path.suffix.lower() not in {".md", ".txt", ".markdown", ".csv", ".pdf"}:
                continue
            if not path.is_symlink() and path.is_file():
                with path.open("rb") as stream:
                    yield (
                        path.relative_to(self.root).as_posix(),
                        file_digest(stream, "sha256").hexdigest(),
                    )

    def restore(self, snapshot):
        try:
            meta = json.loads((self.cache / "chunks.json").read_text("utf-8"))
            if meta["snapshot"] != snapshot:
                return False
            data = (self.cache / "index.faiss").read_bytes()
            if sha256(data).hexdigest() != meta["checksum"]:
                return False
            index = faiss.deserialize_index(np.frombuffer(data, dtype=np.uint8))
            chunks = meta["chunks"]
            if not isinstance(chunks, list) or any(
                not isinstance(row, list)
                or len(row) != 2
                or not all(isinstance(v, str) for v in row)
                for row in chunks
            ):
                return False
            if index.ntotal != len(chunks) or index.d != 512:
                return False
            self.index, self.chunks = index, chunks
            return True
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            return False

    def persist(self, snapshot):
        data = faiss.serialize_index(self.index).tobytes()
        meta = {
            "snapshot": snapshot,
            "checksum": sha256(data).hexdigest(),
            "chunks": self.chunks,
        }
        # 先写临时文件。中途退出造成的版本不一致会在加载时通过校验和发现。
        with TemporaryDirectory(dir=self.cache) as tmp:
            binary = Path(tmp) / "index.faiss"
            metadata = Path(tmp) / "chunks.json"
            binary.write_bytes(data)
            metadata.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            binary.replace(self.cache / binary.name)
            metadata.replace(self.cache / metadata.name)

    def refresh(self):
        snapshot = {
            "model": [MODEL, REVISION, WEIGHTS],
            "chunking": [SIZE, STRIDE],
            "files": dict(self.files()),
        }
        if snapshot == self.snapshot:
            return
        self.snapshot = None
        if self.restore(snapshot):
            self.snapshot = snapshot
            self.warning = ""
            return

        chunks = []
        skipped = []
        for source in snapshot["files"]:
            before = len(chunks)
            try:
                for label, text in pages(self.root / source, source):
                    for start in range(0, len(text), STRIDE):
                        part = text[start : start + SIZE].strip()
                        if part:
                            chunks.append((f"{label}@{start}", part))
                        if start + SIZE >= len(text):
                            break
            except Exception:
                log.warning("解析失败 %s", source, exc_info=True)
                del chunks[before:]
            if before == len(chunks):
                skipped.append(source)

        # 单位向量的内积等于余弦相似度。FAISS 行号与原文片段下标一一对应。
        index = faiss.IndexFlatIP(512)
        if chunks:
            index.add(embed([text for _, text in chunks]))
        self.index, self.chunks = index, chunks
        self.warning = (
            "\n部分文件解析失败或无文本：" + "、".join(skipped[:5]) if skipped else ""
        )
        if skipped:
            # 不缓存解析失败的结果，允许下一次检索重试。
            for name in ("chunks.json", "index.faiss"):
                (self.cache / name).unlink(missing_ok=True)
            self.snapshot = None
        else:
            self.persist(snapshot)
            self.snapshot = snapshot

    async def search(self, query: str) -> str:
        return await asyncio.to_thread(self._search, query)

    def _search(self, query):
        if not query.strip():
            return "检索问题不能为空"
        with self.lock:
            self.cache.mkdir(parents=True, exist_ok=True, mode=0o700)
            with FileLock(self.cache / "build.lock"):
                self.refresh()
            if not self.chunks:
                return "知识库为空，请在 docs 下放入文本或带文本层的 PDF" + self.warning
            vector = embed(["为这个句子生成表示以用于检索相关文章：" + query.strip()])
            scores, rows = self.index.search(vector, 3)
            hits = [
                f"[{self.chunks[i][0]}] {self.chunks[i][1]}"
                for score, i in zip(scores[0], rows[0])
                if i >= 0 and score > 0
            ]
            return ("\n\n".join(hits) or "无匹配资料") + self.warning

"""
建索引：向量（FAISS）+ 关键词（BM25）。

为什么两路都要：
  年报里的问题分两类——「营业收入是多少」靠字面就能命中（BM25 更强），
  「它对AI业务的描述」要靠语义（向量更强）。
  只上一路，另一类题就会掉；这也是课上要做消融的地方。

为什么要支持多套索引并存：
  分块策略与 rerank 都要做消融，索引必须能按配置分别落盘、分别评测，
  不能每次覆盖同一个目录（否则历史数字不可复现）。

用法：
  python knowledge/index.py --corpus data/cetc --model qwen3
  python knowledge/index.py --corpus data/cetc --model bge-small --chunks chunks_target500.json
"""

import argparse
import json
import logging
import os
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# 模型根目录：默认靠 local_embedding 向上逐级查找 pretrain_models/，
# 需要指到别处时用环境变量 PRETRAIN_ROOT 覆盖（多个用分号隔开）。
PRETRAIN_ROOTS = [Path(p) for p in os.getenv("PRETRAIN_ROOT", "").split(os.pathsep) if p]


def build_vector_index(chunks: list[dict], model_key: str, out_dir: Path, batch: int = 32) -> int:
    import faiss
    from knowledge.local_embedding import get_embedder

    embedder = get_embedder(model_key, extra_roots=PRETRAIN_ROOTS, batch_size=batch)
    texts = [c["content"] for c in chunks]
    logger.info(f"向量化 {len(texts)} 条（{embedder.describe()}）")
    vecs = embedder.embed_documents(texts).astype("float32")

    dim = vecs.shape[1]
    # 归一化之后「内积」就等于「余弦相似度」：||a||=||b||=1 时 a·b = cos(a,b)。
    # 这样用 IndexFlatIP（内积索引）就能拿到余弦分数，不需要专门的余弦索引。
    # 代价是忘了归一化时分数会变成点积（量纲不同、无上界），排序看起来还行但阈值全失效。
    index = faiss.IndexFlatIP(dim)
    index.add(vecs)

    out_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out_dir / "faiss.bin"))
    (out_dir / "embed_meta.json").write_text(json.dumps({
        "model_key": model_key, "dim": dim, "count": len(texts),
        "describe": embedder.describe(),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"  向量索引 → {out_dir / 'faiss.bin'}（{dim} 维，{len(texts)} 条）")
    return dim


def build_bm25_index(chunks: list[dict], out_dir: Path) -> None:
    import jieba
    from rank_bm25 import BM25Okapi

    logger.info("建 BM25 索引（jieba 分词）")
    corpus_tokens = []
    for c in chunks:
        toks = [t for t in jieba.lcut(c["content"]) if t.strip() and len(t.strip()) > 0]
        corpus_tokens.append(toks)

    # BM25 现场在传入的 tokens 列表上建索引，不依赖外部结构，
    # 所以它可以「传一个子集进来」做元数据过滤——这点和 FAISS 不同（FAISS 行号是全量的）。
    bm25 = BM25Okapi(corpus_tokens)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "bm25.pkl", "wb") as f:
        pickle.dump({"bm25": bm25, "tokens": corpus_tokens}, f)
    logger.info(f"  BM25 → {out_dir / 'bm25.pkl'}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--model", default="qwen3", choices=("qwen3", "bge-small"))
    ap.add_argument("--chunks", default="chunks_target500.json")
    ap.add_argument("--out", default="", help="默认 <corpus>/index_<model>")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--skip_vector", action="store_true")
    args = ap.parse_args()

    corpus = Path(args.corpus)
    chunks_path = corpus / "chunks" / args.chunks
    if not chunks_path.exists():
        logger.error(f"找不到分块文件 {chunks_path}，先跑 knowledge/chunk.py")
        return 1

    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    out_dir = Path(args.out) if args.out else corpus / f"index_{args.model}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # chunk 元数据与顺序要和向量/BM25 严格对齐，单独存一份
    (out_dir / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")

    if not args.skip_vector:
        build_vector_index(chunks, args.model, out_dir, batch=args.batch)
    build_bm25_index(chunks, out_dir)

    (out_dir / "index_meta.json").write_text(json.dumps({
        "corpus": str(corpus), "chunks_file": args.chunks, "model": args.model,
        "count": len(chunks),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"\n索引完成 → {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

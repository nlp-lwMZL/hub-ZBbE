"""
04_embed_index.py — 本地 embedding + FAISS + BM25 双索引。

三个必须做对的点（做错了不报错，只是静默掉分）：
  1. 编码对称性：bge 是非对称训练的——查询侧加指令，文档侧不加。只改一边静默掉点。
  2. 强制 device="cpu"：Intel Mac 没有统一内存，走 MPS 会报
     "MPS backend is only supported on devices with unified memory"。
  3. 确定性检查：同一文本编码两次余弦 ≈ 1。不通过就别往下走。

索引落盘到 outputs/vectorstore/<strategy>/：
  faiss.bin        向量索引（IndexFlatIP，余弦 = 内积，因为向量已归一化）
  chunks.json      块正文 + meta（检索时按行号取回）
  embed_meta.json  模型名 / 维度 / 是否加指令 / 耗时

验收：记录 embedding 耗时、维度、索引大小。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
import jieba

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC.parent))

import config  # noqa: E402

# jieba 分词：BM25 需要中文分词，不分词整句当 token 等于没索引
jieba.setLogLevel(60)


def load_chunks(strategy: str) -> list[dict]:
    p = config.CHUNKS / f"all_{strategy}.json"
    if not p.exists():
        raise FileNotFoundError(f"找不到 {p}，先跑 03_chunk.py")
    return json.loads(p.read_text(encoding="utf-8"))


def build_embedder():
    from sentence_transformers import SentenceTransformer
    # device="cpu" 是必须的：Intel Mac 无统一内存，MPS 会炸
    return SentenceTransformer(config.EMBED_MODEL, device="cpu")


def encode_docs(model, texts: list[str], *, batch_size: int = 32) -> np.ndarray:
    """文档侧：原文直接编码，不加任何前缀。"""
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,  # 归一化后内积 = 余弦
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    return vecs.astype("float32")


def query_vec(model, query: str) -> np.ndarray:
    """查询侧：加任务指令。bge 非对称训练的成对用法。"""
    q = config.QUERY_INSTRUCT + query
    v = model.encode(q, normalize_embeddings=True, convert_to_numpy=True)
    return v.astype("float32")


def determinism_check(model) -> dict:
    a = model.encode("测试文本：SQL 注入的防御措施", normalize_embeddings=True)
    b = model.encode("测试文本：SQL 注入的防御措施", normalize_embeddings=True)
    sim = float(np.dot(a, b))
    return {"cosine": round(sim, 6), "pass": sim > 0.9999}


def build_index(strategy: str, force: bool = False) -> dict:
    chunks = load_chunks(strategy)
    out_dir = config.OUTPUTS / "vectorstore" / strategy
    faiss_path = out_dir / "faiss.bin"
    if faiss_path.exists() and not force:
        print(f"[SKIP] {strategy} 索引已存在。--force 重建。")
        return json.loads((out_dir / "embed_meta.json").read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    model = build_embedder()
    check = determinism_check(model)
    print(f"[CHECK] 确定性：余弦={check['cosine']} pass={check['pass']}")
    if not check["pass"]:
        raise RuntimeError("embedding 确定性检查失败，不建索引")

    texts = [c["text"] for c in chunks]
    print(f"[INFO] 编码 {len(texts)} 块（{config.EMBED_MODEL} / CPU）...")
    vecs = encode_docs(model, texts)
    if vecs.shape[1] != config.EMBED_DIM:
        raise RuntimeError(f"维度不符：期望 {config.EMBED_DIM}，实际 {vecs.shape[1]}")

    # FAISS IndexFlatIP：暴力内积，1 万量级 CPU 足够，不需要 ANN
    index = faiss.IndexFlatIP(config.EMBED_DIM)
    index.add(vecs)
    faiss.write_index(index, str(faiss_path))

    # BM25：jieba 分词
    print("[INFO] 构建 BM25 索引...")
    tokenized = [list(jieba.cut(t)) for t in texts]
    bm25 = BM25Okapi(tokenized)
    import pickle
    with (out_dir / "bm25.pkl").open("wb") as f:
        pickle.dump(bm25, f, protocol=4)

    (out_dir / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False), encoding="utf-8"
    )
    meta = {
        "model": config.EMBED_MODEL,
        "dim": config.EMBED_DIM,
        "query_instruct": config.QUERY_INSTRUCT,
        "doc_prefix": "",  # 文档侧不加前缀
        "normalize": True,
        "similarity": "cosine (inner product on normalized vectors)",
        "strategy": strategy,
        "n_chunks": len(chunks),
        "determinism": check,
        "seconds": round(time.time() - t0, 1),
        "faiss_mb": round(faiss_path.stat().st_size / 1024 / 1024, 2),
    }
    (out_dir / "embed_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[OK] {strategy}: {len(chunks)} 块 × {config.EMBED_DIM} 维, "
          f"索引 {meta['faiss_mb']} MB, 耗时 {meta['seconds']}s")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="建 FAISS + BM25 双索引")
    ap.add_argument("--strategy", choices=["fixed", "semantic", "hierarchical", "all"], default="all")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    strategies = ["fixed", "semantic", "hierarchical"] if args.strategy == "all" else [args.strategy]
    report = {}
    for st in strategies:
        try:
            report[st] = build_index(st, args.force)
        except Exception as e:
            print(f"[FAIL] {st}: {type(e).__name__}: {e}")

    (config.OUTPUTS / "index_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    ok = [s for s, m in report.items() if m]
    print(f"\n[SUMMARY] 成功 {len(ok)}/{len(strategies)}: {ok}")


if __name__ == "__main__":
    main()

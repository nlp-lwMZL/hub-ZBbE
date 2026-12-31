"""
Chroma 嵌入式基准：不用起服务、不用 Docker，进程内建库并查询。

为什么要单独测它：
  学生最容易卡在「向量库 = 要装一个服务」这个误解上。Chroma 的嵌入式模式
  证明「装个 pip 包就能用」，代价与收益都能当场量出来。
  这里量三件事：写入耗时、单次查询耗时、落盘体积。

注意：显式传 embeddings，不传 embedding_function——
否则 Chroma 会去拉默认的 ONNX 模型，离线环境直接失败。

用法：
  python knowledge/bench_chroma.py
  python knowledge/bench_chroma.py --full      # 用全部 10,997 条
"""

import argparse
import json
import logging
import os
import shutil
import statistics
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
# 模型根目录：默认靠 local_embedding 向上逐级查找 pretrain_models/，
# 需要指到别处时用环境变量 PRETRAIN_ROOT 覆盖（多个用分号隔开）。
PRETRAIN_ROOTS = [Path(p) for p in os.getenv("PRETRAIN_ROOT", "").split(os.pathsep) if p]


def dir_mb(path: Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / 1024 / 1024, 2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=str(ROOT / "data" / "cetc" / "index_qwen3"))
    ap.add_argument("--n", type=int, default=1000, help="写入条数")
    ap.add_argument("--full", action="store_true", help="写入全部向量")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--repeat", type=int, default=5)
    args = ap.parse_args()

    import chromadb
    import faiss
    from knowledge.local_embedding import get_embedder

    index_dir = Path(args.index)
    meta = json.loads((index_dir / "embed_meta.json").read_text(encoding="utf-8"))
    chunks = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))

    flat = faiss.read_index(str(index_dir / "faiss.bin"))
    vecs = flat.reconstruct_n(0, flat.ntotal).astype("float32")
    n = vecs.shape[0] if args.full else min(args.n, vecs.shape[0])
    vecs = vecs[:n]

    qs = json.loads((ROOT / "eval" / "questions_rag.json").read_text(encoding="utf-8"))["questions"]
    texts = [q["question"] for q in qs if not q.get("refuse")]
    embedder = get_embedder(meta["model_key"], extra_roots=PRETRAIN_ROOTS)
    qvecs = np.vstack([embedder.embed_query(t) for t in texts]).astype("float32")

    tmp = Path(tempfile.mkdtemp(prefix="chroma_bench_"))
    try:
        client = chromadb.PersistentClient(path=str(tmp))
        col = client.create_collection("bench", metadata={"hnsw:space": "cosine"})

        t0 = time.perf_counter()
        col.add(
            ids=[f"c{i}" for i in range(n)],
            embeddings=[v.tolist() for v in vecs],
            documents=[chunks[i]["content"][:400] for i in range(n)],
        )
        write_s = time.perf_counter() - t0
        logger.info(f"写入 {n} 条：{write_s:.2f} s")

        for qv in qvecs:                       # 预热
            col.query(query_embeddings=[qv.tolist()], n_results=args.k)
        times = []
        for _ in range(args.repeat):
            for qv in qvecs:
                t0 = time.perf_counter()
                col.query(query_embeddings=[qv.tolist()], n_results=args.k)
                times.append((time.perf_counter() - t0) * 1000)

        payload = {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "config": {"n": n, "dim": vecs.shape[1], "k": args.k, "nq": len(qvecs),
                       "repeat": args.repeat, "chromadb": chromadb.__version__},
            "write_s": round(write_s, 2),
            "query_ms_median": round(statistics.median(times), 2),
            "query_ms_p95": round(sorted(times)[int(len(times) * 0.95) - 1], 2),
            "disk_mb": dir_mb(tmp),
            "note": "嵌入式 PersistentClient，无服务、无 Docker；显式传 embeddings 避开默认 ONNX 模型下载",
        }
        out_dir = ROOT / "outputs" / "bench"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        (out_dir / f"chroma_bench_{stamp}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        print("\n" + "=" * 60)
        print(f"Chroma 嵌入式（chromadb {chromadb.__version__}）")
        print(f"  写入 {n} 条        {payload['write_s']} s")
        print(f"  单次查询(k={args.k})   {payload['query_ms_median']} ms（p95 {payload['query_ms_p95']} ms）")
        print(f"  落盘体积         {payload['disk_mb']} MB")
        print("=" * 60)
        print(f"→ {out_dir}/chroma_bench_{stamp}.json")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

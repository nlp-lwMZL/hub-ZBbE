"""
索引基准：同一批向量、同一批查询，量四种 FAISS 索引的耗时、召回、磁盘体积。

为什么要在自己的规模上量，而不是背通用结论：
  「IVF 快、HNSW 更快、PQ 省内存」都对，但快多少、省多少、掉多少召回，
  换个数据规模结论就可能反过来。实测本批 11k × 1024 上 PQ 比暴力还慢——
  量化编解码的开销压不过省下的比对，这条只有跑一遍才知道。

四个对象（全部用内积，向量已 L2 归一化，内积即余弦）：
  Flat     全量比对，精确解，作为召回基准
  IVF      先聚成 nlist 个桶，查询只扫最近的 nprobe 个桶
  HNSW     多层近邻图，从稀疏顶层逐层下降到稠密底层
  PQ       把向量切 m 段、每段用 256 个码字表示，省内存但丢精度

用法：
  python knowledge/bench_index.py
  python knowledge/bench_index.py --index data/cetc/index_qwen3 --k 10 --repeat 5
"""

import argparse
import json
import logging
import os
import statistics
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _rel(p) -> str:
    """产物里记录路径时用「相对项目根」的形式，避免把本机绝对路径写进交付物。

    产物是要交给学生的，写绝对路径（如 `D:\\某目录\\...`）到他机器上必然失效，
    而且会暴露本机的目录结构。统一转成相对路径，可读且可移植。
    """
    try:
        return str(Path(p).resolve().relative_to(Path(__file__).resolve().parent.parent))
    except Exception:
        return str(p)


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
# 模型根目录：默认靠 local_embedding 向上逐级查找 pretrain_models/，
# 需要指到别处时用环境变量 PRETRAIN_ROOT 覆盖（多个用分号隔开）。
PRETRAIN_ROOTS = [Path(p) for p in os.getenv("PRETRAIN_ROOT", "").split(os.pathsep) if p]


def load_vectors(index_dir: Path) -> tuple[np.ndarray, int]:
    """从已建好的 Flat 索引里把向量取回来，避免重新编码 11k 条（要几分钟）。"""
    import faiss

    index = faiss.read_index(str(index_dir / "faiss.bin"))
    n, dim = index.ntotal, index.d
    vecs = index.reconstruct_n(0, n).astype("float32")
    logger.info(f"取回向量 {n} 条 × {dim} 维（{n * dim * 4 / 1024 / 1024:.0f} MB）")
    return vecs, dim


def load_queries(index_dir: Path, model_key: str, k: int) -> tuple[np.ndarray, list[str]]:
    """用真实检索问题做查询向量——随机向量测不出真实分布下的召回。"""
    from knowledge.local_embedding import get_embedder

    qs = json.loads((ROOT / "eval" / "questions_rag.json").read_text(encoding="utf-8"))["questions"]
    texts = [q["question"] for q in qs if not q.get("refuse")]
    embedder = get_embedder(model_key, extra_roots=PRETRAIN_ROOTS)
    # 查询侧加任务指令、文档侧不加：这类模型是非对称训练的
    vecs = np.vstack([embedder.embed_query(t) for t in texts]).astype("float32")
    logger.info(f"编码查询 {len(texts)} 条（{embedder.describe()}）")
    return vecs, texts


def disk_bytes(index) -> int:
    """落盘体积：直接写一次临时文件量，比按公式估算可信。"""
    import faiss

    with tempfile.NamedTemporaryFile(suffix=".faiss", delete=False) as f:
        tmp = Path(f.name)
    try:
        faiss.write_index(index, str(tmp))
        return tmp.stat().st_size
    finally:
        tmp.unlink(missing_ok=True)


def bench(index, queries: np.ndarray, k: int, repeat: int) -> tuple[list[float], np.ndarray]:
    """返回每次查询的耗时（毫秒）与最后一次的 top-k 结果。"""
    for q in queries:                      # 预热：首查有冷缓存与线程池初始化
        index.search(q.reshape(1, -1), k)

    times: list[float] = []
    last = None
    for _ in range(repeat):
        for q in queries:
            t0 = time.perf_counter()
            _d, idx = index.search(q.reshape(1, -1), k)
            times.append((time.perf_counter() - t0) * 1000)
            last = idx
    return times, last


def recall_at_k(got: np.ndarray, truth: np.ndarray) -> float:
    """以 Flat 的 top-k 为真值，算命中比例。"""
    hits = len(set(int(x) for x in got[0] if x >= 0) & set(int(x) for x in truth[0] if x >= 0))
    return hits / max(len(truth[0]), 1)


def main() -> int:
    import faiss

    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=str(ROOT / "data" / "cetc" / "index_qwen3"))
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--nlist", type=int, default=100)
    ap.add_argument("--nprobe", type=int, default=8)
    ap.add_argument("--hnsw_m", type=int, default=32)
    ap.add_argument("--ef_search", type=int, default=64)
    ap.add_argument("--pq_m", type=int, default=64, help="子向量个数，必须能整除维度")
    args = ap.parse_args()

    index_dir = Path(args.index)
    meta = json.loads((index_dir / "embed_meta.json").read_text(encoding="utf-8"))
    vecs, dim = load_vectors(index_dir)
    queries, qtexts = load_queries(index_dir, meta["model_key"], args.k)
    if dim % args.pq_m:
        logger.error(f"pq_m={args.pq_m} 不能整除 dim={dim}")
        return 1

    k = args.k
    # 真值：Flat 全量比对
    flat = faiss.IndexFlatIP(dim)
    flat.add(vecs)
    flat_times, flat_top = bench(flat, queries, k, args.repeat)
    truth = [flat.search(q.reshape(1, -1), k)[1] for q in queries]

    builders = {}

    def build_ivf():
        quantizer = faiss.IndexFlatIP(dim)
        idx = faiss.IndexIVFFlat(quantizer, dim, args.nlist, faiss.METRIC_INNER_PRODUCT)
        idx.train(vecs)
        idx.add(vecs)
        idx.nprobe = args.nprobe
        return idx

    builders["IVF"] = build_ivf

    def build_hnsw():
        idx = faiss.IndexHNSWFlat(dim, args.hnsw_m, faiss.METRIC_INNER_PRODUCT)
        idx.hnsw.efConstruction = 200
        idx.add(vecs)
        idx.hnsw.efSearch = args.ef_search
        return idx

    builders["HNSW"] = build_hnsw

    def build_pq():
        idx = faiss.IndexPQ(dim, args.pq_m, 8, faiss.METRIC_INNER_PRODUCT)
        idx.train(vecs)
        idx.add(vecs)
        return idx

    builders["PQ"] = build_pq

    rows = [{
        "name": "Flat",
        "ms_median": round(statistics.median(flat_times), 2),
        "ms_p95": round(sorted(flat_times)[int(len(flat_times) * 0.95) - 1], 2),
        "recall@k": 1.0,
        "size_mb": round(disk_bytes(flat) / 1024 / 1024, 2),
        "build_s": 0.0,
        "note": "全量比对，精确，召回基准",
    }]

    for name, build in builders.items():
        t0 = time.perf_counter()
        idx = build()
        build_s = time.perf_counter() - t0

        # 召回按每题算，再取平均：单看一次查询会被偶然命中误导
        times, _ = bench(idx, queries, k, args.repeat)
        rec = []
        for q, gt in zip(queries, truth):
            _d, got = idx.search(q.reshape(1, -1), k)
            rec.append(recall_at_k(got, gt))

        rows.append({
            "name": name,
            "ms_median": round(statistics.median(times), 2),
            "ms_p95": round(sorted(times)[int(len(times) * 0.95) - 1], 2),
            "recall@k": round(float(np.mean(rec)), 3),
            "size_mb": round(disk_bytes(idx) / 1024 / 1024, 2),
            "build_s": round(build_s, 2),
            "note": {
                "IVF": f"nlist={args.nlist} nprobe={args.nprobe}，只扫最近的桶",
                "HNSW": f"M={args.hnsw_m} efSearch={args.ef_search}，多层图下降",
                "PQ": f"m={args.pq_m} nbits=8，每向量 {args.pq_m} 字节",
            }[name],
        })
        logger.info(f"{name}: {rows[-1]['ms_median']} ms, recall {rows[-1]['recall@k']}, "
                    f"{rows[-1]['size_mb']} MB, build {build_s:.1f}s")

    payload = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "config": {"index": _rel(index_dir), "n": int(vecs.shape[0]), "dim": dim, "k": k,
                   "nq": len(qtexts), "repeat": args.repeat, "nlist": args.nlist,
                   "nprobe": args.nprobe, "hnsw_m": args.hnsw_m,
                   "ef_search": args.ef_search, "pq_m": args.pq_m},
        "rows": rows,
    }
    out_dir = ROOT / "outputs" / "bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    (out_dir / f"index_bench_{stamp}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"{'索引':<7}{'单次查询':>10}{'p95':>9}{'top-10 召回':>13}{'体积':>10}{'建索引':>10}")
    print("-" * 78)
    for r in rows:
        print(f"{r['name']:<7}{r['ms_median']:>8.2f}ms{r['ms_p95']:>8.2f}ms"
              f"{r['recall@k']*100:>11.0f}%{r['size_mb']:>8.1f}MB{r['build_s']:>9.1f}s")
    print("=" * 78)
    print(f"规模 {vecs.shape[0]} 条 × {dim} 维 · 查询 {len(qtexts)} 条 · k={k} · repeat={args.repeat}")
    print(f"→ {out_dir}/index_bench_{stamp}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
端到端延迟：一次查询到底花在哪。

为什么单独量这个：
  「检索快还是图快」是个常被感觉替代的问题。实际上两边的量级差三个数量级——
  检索 90% 的时间花在把问题编码成向量上，图查询只是内存里的几次字典查找。
  把这条量出来，才知道优化该往哪放（换索引没用，要换编码）。

量的四件事：
  vector  编码 + FAISS 检索
  bm25    jieba 分词 + 打分
  hybrid  两路 + RRF 融合（学生在页面上点一次就是这条路径）
  graph   内存图里的控股链穿透

用法：
  python eval/bench_latency.py
"""

import json
import logging
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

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


def timed(fn, repeat: int) -> list[float]:
    fn()                                    # 预热
    out = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1000)
    return out


def main() -> int:
    from knowledge.retrieve import Retriever
    from knowledge.graph_query import GraphQA

    index_dir = ROOT / "data" / "cetc" / "index_qwen3"
    graph_dir = ROOT / "data" / "cetc" / "graph"

    meta = json.loads((index_dir / "embed_meta.json").read_text(encoding="utf-8"))
    retriever = Retriever(index_dir, model_key=meta["model_key"])

    qs = json.loads((ROOT / "eval" / "questions_rag.json").read_text(encoding="utf-8"))["questions"]
    sample = next(q for q in qs if not q.get("refuse"))
    question, company, year = sample["question"], sample["company"], sample["year"]

    qa = GraphQA(graph_dir)
    repeat = 10

    # 编码单独量：这是检索侧真正的成本中心
    enc = timed(lambda: retriever.embedder.embed_query("营业收入是多少"), repeat)

    vec = timed(lambda: retriever.search(question, top_k=5, company=company, year=year,
                                        mode="vector"), repeat)
    bm = timed(lambda: retriever.search(question, top_k=5, company=company, year=year,
                                       mode="bm25"), repeat)
    hyb = timed(lambda: retriever.search(question, top_k=5, company=company, year=year,
                                        mode="hybrid"), repeat)
    grp = timed(lambda: qa.chain_to_ultimate("萤石网络"), repeat)
    lst = timed(lambda: qa.listed_under(), repeat)

    rows = [
        {"name": "查询编码", "ms": round(statistics.median(enc), 1), "note": "embed_query，GPU 单条"},
        {"name": "向量检索", "ms": round(statistics.median(vec), 1), "note": "编码 + FAISS + 过滤"},
        {"name": "BM25", "ms": round(statistics.median(bm), 1), "note": "jieba 分词 + 打分"},
        {"name": "混合 RRF", "ms": round(statistics.median(hyb), 1), "note": "两路 + 融合，页面上的默认路径"},
        {"name": "图：控股链穿透", "ms": round(statistics.median(grp), 2), "note": "3 跳 DFS，内存图"},
        {"name": "图：18 家名单", "ms": round(statistics.median(lst), 2), "note": "一次字典查找"},
    ]

    payload = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "config": {"index": _rel(index_dir), "question": question,
                   "company": company, "year": year, "repeat": repeat},
        "rows": rows,
    }
    out_dir = ROOT / "outputs" / "bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    (out_dir / f"latency_bench_{stamp}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 66)
    print(f"{'环节':<18}{'中位耗时':>12}   备注")
    print("-" * 66)
    for r in rows:
        unit = f"{r['ms']:.2f} ms"
        print(f"{r['name']:<18}{unit:>12}   {r['note']}")
    print("=" * 66)
    print(f"样本问题：{question}（{company} {year}）")
    print(f"→ {out_dir}/latency_bench_{stamp}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
检索评测：Recall@K / MRR / Hit Rate + 3 组消融。

铁律：**检索指标不依赖 LLM 裁判**——运行快、可复现、不花钱，适合消融。
RAGAS 那套需要 LLM judge，放到 evaluate_ragas.py 单独跑。

命中判定：chunk_id 以任一 relevant_chunk_id 开头就算命中。
（因为一个源文档会切成多个块，標註时只标到文档级别。）

三组消融：vector / bm25 / hybrid
关键观察：精确编号题在 vector 单路大概率漏，这是「向量死穴」的证据。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
for p in (ROOT, SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

_spec = importlib.util.spec_from_file_location("retrieve_mod", SRC / "05_retrieve.py")
rmod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rmod)

EVAL = ROOT / "data" / "eval" / "questions.json"
OUT = ROOT / "evaluation" / "results"


def is_hit(hit: dict, gold_ids: list[str]) -> bool:
    cid = hit.get("chunk_id", "")
    did = hit.get("meta", {}).get("doc_id", "")
    for g in gold_ids:
        if cid.startswith(g) or did.startswith(g):
            return True
    return False


def evaluate(retriever, questions: list[dict], mode: str, *, disable_exact: bool = False) -> dict:
    """跑一组评测，返回总体指标 + 分类指标。"""
    per_q = []
    for q in questions:
        if q["category"] == "refusal":
            continue  # 拒答题检索层不评，留给生成层
        gold = q.get("relevant_chunk_ids", [])
        if not gold:
            continue
        # 评测检索质量时关掉精确通道——否则测的是路由不是召回
        res = retriever.retrieve(q["question"], mode, use_exact=not disable_exact)
        hits = res["hits"][:5]
        ranks = [i + 1 for i, h in enumerate(hits) if is_hit(h, gold)]
        per_q.append({
            "id": q["id"],
            "category": q["category"],
            "hit": bool(ranks),
            "rank": ranks[0] if ranks else None,
            "top1": hits[0]["chunk_id"] if hits else None,
        })

    n = len(per_q)
    if not n:
        return {"error": "没有可评测的题目"}
    hit_n = sum(1 for x in per_q if x["hit"])
    recall_at5 = hit_n / n  # 5 题里命中比例（等价于 Recall@5，因 gold 是文档级）
    mrr = sum(1.0 / x["rank"] for x in per_q if x["rank"]) / n
    hit_rate = hit_n / n

    by_cat: dict[str, dict] = {}
    for cat in ("semantic", "exact_id", "cross_format"):
        rows = [x for x in per_q if x["category"] == cat]
        if rows:
            by_cat[cat] = {
                "n": len(rows),
                "hit@5": round(sum(1 for x in rows if x["hit"]) / len(rows), 3),
                "mrr": round(sum(1.0 / x["rank"] for x in rows if x["rank"]) / len(rows), 3),
            }

    return {
        "mode": mode,
        "n_questions": n,
        "recall@5": round(recall_at5, 3),
        "mrr": round(mrr, 3),
        "hit_rate": round(hit_rate, 3),
        "by_category": by_cat,
        "per_question": per_q,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="检索评测 + 3 组消融")
    ap.add_argument("--strategy", default="fixed", choices=["fixed", "semantic", "hierarchical"])
    ap.add_argument("--no-exact", action="store_true", help="禁用精确通道（默认评测就禁用，测纯召回）")
    args = ap.parse_args()

    cfg = json.loads(EVAL.read_text(encoding="utf-8"))
    questions = cfg["questions"]
    r = rmod.Retriever(args.strategy)
    print(f"[INFO] {args.strategy} / {r.meta['n_chunks']} 块 / {len(questions)} 题")

    report = {"strategy": args.strategy, "note": "检索层评测关闭精确通道，测的是纯召回能力；精确通道在 Agent 层单独验证"}
    for mode in ("vector", "bm25", "hybrid"):
        res = evaluate(r, questions, mode, disable_exact=True)
        report[mode] = res
        print(f"\n[{mode:7s}] Recall@5={res['recall@5']} MRR={res['mrr']} HitRate={res['hit_rate']}")
        for cat, m in res["by_category"].items():
            print(f"          {cat:13s} n={m['n']:2d} hit@5={m['hit@5']} mrr={m['mrr']}")

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"retrieval_{args.strategy}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果 → {out}")

    # 核心证据：精确编号题在各模式下的差异
    print("\n=== 精确编号题 E01–E06 命中对比 ===")
    for mode in ("vector", "bm25", "hybrid"):
        rows = [x for x in report[mode]["per_question"] if x["category"] == "exact_id"]
        hits = [x["id"] for x in rows if x["hit"]]
        print(f"  {mode:7s}: {len(hits)}/6 命中 {hits}")


if __name__ == "__main__":
    main()

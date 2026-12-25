"""
用 RAGAS 跑同一批题，和我们自己的规则指标放在一起看。

为什么值得跑这一遍：
  RAGAS 是业界标准，课上一定要讲；但它**几乎全靠 LLM 当裁判**，
  而我们的做法是**规则优先**。两者不是替代关系，是互补关系——
  这个结论只有把两边都跑出来、并排看，才说得清楚。

具体对比的对应关系：

  我们（规则）                    RAGAS（LLM 裁判）
  ─────────────────────────────  ──────────────────────────────
  溯源率（数字能否在上下文找到）   Faithfulness（答案是否被上下文支持）
  Hit@K / MRR（gold 页是否命中）  Context Recall / Precision
  答案要点命中（规则匹配）         Answer Correctness / Answer Relevancy
  拒答正确率（该拒的拒没拒）        RAGAS 无直接对应 ← 我们补的

结论预期（也是要讲的）：
  - RAGAS 能算「语义级」指标（Faithfulness 判断答案是否被资料支持），规则做不到；
  - 但 RAGAS 每次跑分数会漂、要花钱、要联网，无法作为回归基线；
  - 所以定位是：**规则指标做回归（每次都跑），RAGAS 做体检（阶段性抽查）**。

用法：
  python eval/ragas_compare.py --limit 4
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# 每题写一句参考答案（RAGAS 的 context_recall / answer_correctness 需要 reference）。
# 我们的题集里只存了「关键词命中」，跑 RAGAS 需要补这层自然语言参考答案。
REFERENCES = {
    "R1": "萤石网络2024年营业收入为544,193.99万元（约54.42亿元）。",
    "R2": "海康威视2025年归属于上市公司股东的净利润为14,195,371,894.42元（约141.95亿元）。",
    "R3": "太极股份2024年研发投入占营业收入的比例为7.53%。",
    "R7": "萤石网络主营业务收入包括智能家居产品及物联网云平台。",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=str(ROOT / "data" / "cetc" / "index_qwen3"))
    ap.add_argument("--questions", default=str(ROOT / "eval" / "questions_rag.json"))
    ap.add_argument("--limit", type=int, default=4, help="跑几道（RAGAS 每题要多次 LLM 调用，很贵）")
    ap.add_argument("--mode", default="hybrid")
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "rag_eval"))
    args = ap.parse_args()

    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        print("缺少 LLM_API_KEY，RAGAS 需要裁判模型")
        return 1

    from common import llm_client
    from knowledge.retrieve import Retriever
    from eval.rag_eval import build_prompt, generate

    qs = json.loads(Path(args.questions).read_text(encoding="utf-8"))["questions"]
    qs = [q for q in qs if q["id"] in REFERENCES][: args.limit]
    if not qs:
        print("没有带参考答案的题可跑")
        return 1

    retriever = Retriever(Path(args.index))

    # 先按我们自己的流程跑一遍，拿到 answer 与 contexts
    samples = []
    for q in qs:
        hits = retriever.search(q["question"], top_k=args.top_k,
                                company=q.get("company") or None,
                                year=q.get("year") or None, mode=args.mode)
        answer = generate(q["question"], hits)
        samples.append({
            "user_input": q["question"],
            "response": answer,
            "retrieved_contexts": [h["content"] for h in hits],
            "reference": REFERENCES[q["id"]],
            "id": q["id"],
        })
        print(f"[{q['id']}] 已生成答案（{len(hits)} 条上下文）")

    # ---- RAGAS（0.4.x 的新接口）
    #
    # 踩过两个坑，都要讲：
    #   ① 必须用 AsyncOpenAI：collections 里的指标是 async-first，
    #      传同步 client 会报 "Cannot use agenerate() with a synchronous client"。
    #   ② 0.4.x 的 embeddings 只有 embed_text，没有老的 embed_query；
    #      混用旧指标（ragas.metrics.AnswerRelevancy）会静默算成 NaN。
    import asyncio

    from openai import AsyncOpenAI
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness,
    )

    client = AsyncOpenAI(api_key=api_key,
                         base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
                         default_headers=json.loads(os.getenv("LLM_EXTRA_HEADERS", "{}") or "{}"))
    judge = llm_factory(os.getenv("LLM_MODEL", "deepseek-v4-flash"),
                        client=client, max_tokens=4096)

    # 复用同一套模型定位逻辑：向上逐级找 pretrain_models/，不写死本机路径。
    # 这里只用于 RAGAS 内部算相似度，与建索引用的模型可以不同。
    from knowledge.local_embedding import resolve_model_path
    ragas_emb = HuggingFaceEmbeddings(
        model=str(resolve_model_path("bge-small-zh-v1.5"))
    )

    metrics = {
        "faithfulness": Faithfulness(llm=judge),
        "answer_relevancy": AnswerRelevancy(llm=judge, embeddings=ragas_emb),
        "context_precision": ContextPrecision(llm=judge),
        "context_recall": ContextRecall(llm=judge),
    }

    # 每个指标接受的参数不一样，必须分别传（传多了直接 TypeError）：
    #   Faithfulness     : user_input, response, retrieved_contexts
    #   AnswerRelevancy  : user_input, response
    #   ContextPrecision : user_input, reference, retrieved_contexts
    #   ContextRecall    : user_input, retrieved_contexts, reference
    METRIC_ARGS = {
        "faithfulness": ("user_input", "response", "retrieved_contexts"),
        "answer_relevancy": ("user_input", "response"),
        "context_precision": ("user_input", "reference", "retrieved_contexts"),
        "context_recall": ("user_input", "retrieved_contexts", "reference"),
    }

    async def score_all() -> list[dict]:
        rows = []
        for s in samples:
            row = {"id": s["id"]}
            for name, metric in metrics.items():
                kwargs = {k: s[k] for k in METRIC_ARGS[name]}
                try:
                    res = await metric.ascore(**kwargs)
                    row[name] = round(float(res.value), 3)
                except Exception as e:      # 单个指标失败不该中断整轮
                    row[name] = None
                    row[f"{name}_err"] = f"{type(e).__name__}: {str(e)[:80]}"
            rows.append(row)
            print(f"  {s['id']}: " + "  ".join(
                f"{k}={row.get(k)}" for k in metrics))
        return rows

    print(f"\n开始 RAGAS 评测（{len(samples)} 题 × {len(metrics)} 指标，每题多次 LLM 调用）…")
    rows = asyncio.run(score_all())

    print("\n" + "=" * 66)
    print("RAGAS 结果（逐题）")
    hdr = f"{'id':<5}" + "".join(f"{k:>20}" for k in metrics)
    print(hdr)
    for r in rows:
        print(f"{r['id']:<5}" + "".join(f"{str(r.get(k)):>20}" for k in metrics))

    print("\nRAGAS 各项均值")
    for k in metrics:
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        print(f"  {k:20s} {sum(vals)/len(vals):.3f}" if vals else f"  {k:20s} 无有效值")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "ragas_compare.json"
    path.write_text(json.dumps({"samples": samples, "ragas": rows},
                               ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

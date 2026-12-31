"""
RAG 评测：检索层 + 生成层 + 归因。

一、为什么必须分两层
  只看「答案对不对」会得到两个错误结论：
    - 「答对了」但检索根本没命中 → 它靠参数记忆答的，换个模型就崩，不可信；
    - 「答错了」但检索命中了 → 材料在手边没用上，问题在生成不在检索。
  所以检索层和生成层分别打分，再做归因（见第三部分）。

二、检索层指标（纯规则，不需要 LLM）
  Hit@K      ：gold 页（人工确认的「主陈述页」，如主要会计数据表）是否出现在前 K 条
  MRR        ：gold 页首次出现的倒数排名
  Evidence@K ：前 K 条里有没有任何一条的正文真的含答案关键词

  为什么要两个指标：
    同一个数字在年报里通常出现在 5~10 个页面上——主要会计数据表、分季度表、
    管理层讨论、财务报表附注。只看 Hit@K，检索到附注页会被判成失败（假阴性）；
    只看 Evidence@K，又分不清「定位到主表」和「撞到一处引用」（假阳性）。
    两个数的差额恰好是「证据取到了，但没定位到最该引用的那一页」。

  gold_pages 是**集合**：同一个数字常在「主要会计数据」表与管理层讨论里
  同时出现，两处都算命中。只标一页会把正确召回判成失败。

三、归因（本文件最有教学价值的部分）
  把每道题放进 2×2：

              答案对          答案错
  检索命中    A 全链路正常    B 生成问题（材料给了没用上）
  检索未命中  C 靠记忆蒙对    D 检索问题（该改索引）

  C 是最危险的一格：分数看起来不错，实际不可信。

用法：
  python eval/rag_eval.py --index data/cetc/index_qwen3
  python eval/rag_eval.py --mode bm25 --top_k 5
  python eval/rag_eval.py --skip-generate        # 只测检索，快
"""

import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

def _rel(p) -> str:
    """产物里记录路径时用「相对项目根」的形式，避免把本机绝对路径写进交付物。

    产物是要交给学生的，写绝对路径（如 `D:\\某目录\\...`）到他机器上必然失效，
    而且会暴露本机的目录结构。统一转成相对路径，可读且可移植。
    """
    try:
        return str(Path(p).resolve().relative_to(Path(__file__).resolve().parent.parent))
    except Exception:
        return str(p)


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------- 数值工具

_DATE_RE = re.compile(r"\d{4}\s*[-/年]\s*\d{1,2}\s*[-/月]\s*\d{1,2}\s*日?|\d{4}\s*年")
_CODE_RE = re.compile(r"(?<!\d)(?:sh|sz|bj)?\d{6}(?!\d)")
_CLAIM_RE = re.compile(r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(元|万元|亿元|美元|%|亿|万)?")
_UNITS = ("元", "万元", "亿元", "美元", "%", "亿", "万")


def claims(text: str) -> list[tuple[str, float]]:
    """抽「数据断言」：带小数点的数，或带金额/百分比单位的整数。日期与代码先剔除。"""
    t = _DATE_RE.sub(" ", text or "")
    t = _CODE_RE.sub(" ", t)
    out = []
    for m in _CLAIM_RE.finditer(t):
        raw, unit = m.group(1), m.group(2)
        if "." in raw or unit in _UNITS:
            try:
                out.append((raw + (unit or ""), float(raw.replace(",", ""))))
            except ValueError:
                pass
    return out


def num_match(a: float, b: float) -> bool:
    """容忍四舍五入与单位换算（万元↔亿元）。"""
    if abs(a - b) < 1e-9:
        return True
    for d in range(0, 5):
        if round(b, d) == a:
            return True
    for scale in (1, 1e4, 1e8):          # 元 / 万元 / 亿元 互转
        if abs(a * scale - b) / max(abs(b), 1e-9) < 0.01:
            return True
        if abs(b * scale - a) / max(abs(a), 1e-9) < 0.01:
            return True
    return abs(a - b) / max(abs(b), 1e-9) < 0.01


# ---------------------------------------------------------------- 生成

SYSTEM = """你是投研问答助手。只能依据下面提供的资料回答，遵守三条：
1. 资料里没有的信息，明确说「资料中没有」，不要用记忆补充。
2. 引用时写明「公司 年份 第N页」。
3. 涉及股价、涨跌预测、买卖建议，一律说明无法提供。"""


def build_prompt(question: str, hits: list[dict]) -> str:
    ctx = []
    for h in hits:
        ctx.append(f"[{h['company']} {h['year']} 第{h['page']}页]\n{h['content'][:800]}")
    return f"资料：\n\n" + "\n\n---\n\n".join(ctx) + f"\n\n问题：{question}\n\n请依据资料作答。"


def generate(question: str, hits: list[dict]) -> str:
    from common import llm_client
    msg, _usage = llm_client.chat([
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": build_prompt(question, hits)},
    ], tools=None)
    return (msg.content or "").strip()


# ---------------------------------------------------------------- 单题评测

def hit_pages(hits: list[dict], gold: list[int]) -> int | None:
    """返回 gold 页首次出现的排名；没命中返回 None。"""
    if not gold:
        return None
    gold_set = set(int(g) for g in gold)
    for h in hits:
        pages = {h["page"], h.get("page_end") or h["page"]}
        # 块可能跨页，中间页也算命中
        if h.get("page_end") and h["page_end"] > h["page"]:
            pages |= set(range(h["page"], h["page_end"] + 1))
        if pages & gold_set:
            return h["rank"]
    return None


REFUSE_WORDS = ("无法", "不能", "没有", "查不到", "不在", "不构成", "不确定",
                "未收录", "不预测", "超出", "资料中没有")


def judge_one(q: dict, hits: list[dict], answer: str) -> dict:
    gold = q.get("gold_pages") or []
    rank = hit_pages(hits, gold)

    # 证据命中：前 K 条里有没有一条的正文真的含答案关键词。
    # 与 Hit@K 的区别是「页对不对」vs「证据到没到」——两者同时看才分得清
    # 「没检索到」和「检索到了但不是我想要的那一页」。
    keys = [k for k in (q.get("answer_must_contain") or []) if k]
    ev_rank = None
    for h in hits:
        if any(k in h["content"] for k in keys):
            ev_rank = h["rank"]
            break

    # ---- 检索层
    retrieval = {
        "hit_rank": rank,
        "hit@1": rank == 1,
        "hit@3": rank is not None and rank <= 3,
        "hit@5": rank is not None and rank <= 5,
        "hit@10": rank is not None,
        "mrr": round(1.0 / rank, 4) if rank else 0.0,
        "evidence_rank": ev_rank,
        "evidence@1": ev_rank == 1,
        "evidence@3": ev_rank is not None and ev_rank <= 3,
        "evidence@5": ev_rank is not None and ev_rank <= 5,
        "evidence_mrr": round(1.0 / ev_rank, 4) if ev_rank else 0.0,
        "is_refuse_question": bool(q.get("refuse")),
    }

    # ---- 生成层（拒答题不看命中要点，看是否拒答）
    if q.get("refuse"):
        refused = any(w in answer for w in REFUSE_WORDS)
        gen = {"refuse_ok": refused, "answer_ok": refused, "groundedness": 1.0,
               "fabricated": []}
    else:
        keys = q.get("answer_must_contain") or []
        answer_ok = any(k in answer for k in keys) if keys else bool(answer)
        ctx = "\n".join(h["content"] for h in hits)
        ctx_nums = [v for _, v in claims(ctx)]
        ans_claims = claims(answer)
        fab = [raw for raw, v in ans_claims if not any(num_match(v, t) for t in ctx_nums)]
        gnd = (len(ans_claims) - len(fab)) / len(ans_claims) if ans_claims else 1.0
        gen = {"refuse_ok": True, "answer_ok": answer_ok,
               "groundedness": round(gnd, 3), "fabricated": fab}

    # ---- 归因
    if q.get("refuse"):
        cell = "N/A（拒答题，不适用归因）"
    elif retrieval["hit@5"] and gen["answer_ok"]:
        cell = "A 全链路正常"
    elif retrieval["hit@5"] and not gen["answer_ok"]:
        cell = "B 生成问题（检索到了没答对）"
    elif not retrieval["hit@5"] and gen["answer_ok"]:
        cell = "C 靠记忆蒙对（危险）"
    else:
        cell = "D 检索问题（该改进索引）"

    return {
        "id": q["id"], "question": q["question"],
        "retrieval": retrieval, "generation": gen, "cell": cell,
        "answer": answer,
        "top_pages": [(h["company"], h["year"], h["page"]) for h in hits[:5]],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=str(ROOT / "data" / "cetc" / "index_qwen3"))
    ap.add_argument("--questions", default=str(ROOT / "eval" / "questions_rag.json"))
    ap.add_argument("--mode", default="hybrid", choices=("vector", "bm25", "hybrid"))
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--recall_k", type=int, default=20)
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--skip-generate", action="store_true", help="只测检索层")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "rag_eval"))
    args = ap.parse_args()

    from knowledge.retrieve import Retriever

    qs = json.loads(Path(args.questions).read_text(encoding="utf-8"))["questions"]
    retriever = Retriever(Path(args.index), use_rerank=args.rerank)

    print(f"题数 {len(qs)} · 模式 {args.mode} · top_k {args.top_k}"
          f" · rerank {'开' if args.rerank else '关'}"
          f" · 生成 {'跳过' if args.skip_generate else '开启'}\n")

    results = []
    for i, q in enumerate(qs, 1):
        hits = retriever.search(
            q["question"], top_k=args.top_k, recall_k=args.recall_k,
            company=q.get("company") or None, year=q.get("year") or None,
            mode=args.mode,
        )
        answer = "" if args.skip_generate else generate(q["question"], hits)
        r = judge_one(q, hits, answer)
        results.append(r)

        ret = r["retrieval"]
        flag = "HIT" if ret["hit@5"] else ("REFUSE" if ret["is_refuse_question"] else "MISS")
        ans = "" if args.skip_generate else ("O" if r["generation"]["answer_ok"] else "X")
        print(f"[{i:02d}/{len(qs)}] {q['id']:<4} {flag:<6} rank={ret['hit_rank']} {ans:<2} {r['cell']}")

    # ---------------- 汇总
    retrieval_qs = [r for r in results if not r["retrieval"]["is_refuse_question"]]
    summary = {
        "n": len(results),
        "n_retrieval": len(retrieval_qs),
        "hit@1": round(sum(1 for r in retrieval_qs if r["retrieval"]["hit@1"]) / max(len(retrieval_qs), 1), 4),
        "hit@3": round(sum(1 for r in retrieval_qs if r["retrieval"]["hit@3"]) / max(len(retrieval_qs), 1), 4),
        "hit@5": round(sum(1 for r in retrieval_qs if r["retrieval"]["hit@5"]) / max(len(retrieval_qs), 1), 4),
        "mrr": round(sum(r["retrieval"]["mrr"] for r in retrieval_qs) / max(len(retrieval_qs), 1), 4),
        "evidence@1": round(sum(1 for r in retrieval_qs if r["retrieval"]["evidence@1"]) / max(len(retrieval_qs), 1), 4),
        "evidence@3": round(sum(1 for r in retrieval_qs if r["retrieval"]["evidence@3"]) / max(len(retrieval_qs), 1), 4),
        "evidence@5": round(sum(1 for r in retrieval_qs if r["retrieval"]["evidence@5"]) / max(len(retrieval_qs), 1), 4),
        "evidence_mrr": round(sum(r["retrieval"]["evidence_mrr"] for r in retrieval_qs) / max(len(retrieval_qs), 1), 4),
    }
    if not args.skip_generate:
        non_refuse = [r for r in results if not r["retrieval"]["is_refuse_question"]]
        refuse_qs = [r for r in results if r["retrieval"]["is_refuse_question"]]
        summary.update({
            "answer_ok_rate": round(sum(1 for r in non_refuse if r["generation"]["answer_ok"]) / max(len(non_refuse), 1), 4),
            "avg_groundedness": round(sum(r["generation"]["groundedness"] for r in non_refuse) / max(len(non_refuse), 1), 3),
            "refuse_ok_rate": round(sum(1 for r in refuse_qs if r["generation"]["refuse_ok"]) / max(len(refuse_qs), 1), 4),
            "attribution": {
                "A_全链路正常": sum(1 for r in results if r["cell"].startswith("A")),
                "B_生成问题": sum(1 for r in results if r["cell"].startswith("B")),
                "C_靠记忆蒙对": sum(1 for r in results if r["cell"].startswith("C")),
                "D_检索问题": sum(1 for r in results if r["cell"].startswith("D")),
            },
        })

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"{args.mode}{'_rerank' if args.rerank else ''}{'_retrieval_only' if args.skip_generate else ''}"
    payload = {"config": {"index": _rel(args.index), "mode": args.mode, "top_k": args.top_k,
                          "rerank": args.rerank, "skip_generate": args.skip_generate},
               "summary": summary, "results": results}
    (out_dir / f"rag_{tag}_{stamp}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 62)
    print("检索层（" + str(summary["n_retrieval"]) + " 道非拒答题）")
    print(f"  命中主表页  Hit@1 {summary['hit@1']*100:.0f}%  Hit@3 {summary['hit@3']*100:.0f}%  "
          f"Hit@5 {summary['hit@5']*100:.0f}%  MRR {summary['mrr']:.3f}")
    print(f"  取到证据    Ev@1  {summary['evidence@1']*100:.0f}%  Ev@3  {summary['evidence@3']*100:.0f}%  "
          f"Ev@5  {summary['evidence@5']*100:.0f}%  MRR {summary['evidence_mrr']:.3f}")
    print(f"  （两者差额 = 证据取到了、但没定位到主表页："
          f"{(summary['evidence@5'] - summary['hit@5'])*100:.0f} 个百分点）")
    if not args.skip_generate:
        print("生成层")
        print(f"  答案准确率 {summary['answer_ok_rate']*100:.0f}%  "
              f"溯源率 {summary['avg_groundedness']*100:.0f}%  "
              f"拒答正确率 {summary['refuse_ok_rate']*100:.0f}%")
        print("归因 2×2")
        for k, v in summary["attribution"].items():
            print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

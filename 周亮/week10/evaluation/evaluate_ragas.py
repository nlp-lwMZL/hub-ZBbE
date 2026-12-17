"""
RAGAS 5 题验证流程 —— 手算版（不装 ragas 库也能跑）。

为什么手算：
  ragas 库把 Faithfulness 藏在黑盒里，跑完只给一个数。
  但面试会被问「Faithfulness 是怎么算的？」——必须能答出：
  ① LLM 把答案拆成原子陈述（claims）
  ② 逐条判断能否从上下文推出
  ③ 能推出记 1，不能记 0，取平均

这里把三步全部显式实现，LLM judge 用 DeepSeek（OpenAI 兼容）。
无 key 时 LLM_FAKE=1，judge 返回可预测结果，验证流程本身。

只跑 5 题（时间预算），完整 25 题留给后续迭代。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
for p in (ROOT, SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agent import llm_client  # noqa: E402

EVAL = ROOT / "data" / "eval" / "questions.json"
OUT = ROOT / "evaluation" / "results"

JUDGE_SPLIT_PROMPT = """把下面的答案拆成若干条原子陈述（claim），每条是一个可独立判断真伪的事实断言。
只输出 JSON 数组，每个元素是一条简短陈述，不要编号、不要解释。

答案：{answer}
"""

JUDGE_VERIFY_PROMPT = """判断下面这条陈述能否**完全**从给定的上下文推出。
只输出 JSON：{{"supported": true/false, "reason": "一句话理由"}}

上下文：
{context}

陈述：{claim}
"""


def _parse_json_loose(text: str):
    """LLM 偶尔加 ```json 围栏，剥掉再解析。"""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.M)
    m = re.search(r"\[.*\]|\{.*\}", t, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def split_claims(answer: str) -> list[str]:
    if llm_client.fake_mode():
        # 假模式：按句拆，验证流程用
        return [s.strip() for s in re.split(r"[。！？\n]", answer) if s.strip()][:3]
    msg, _ = llm_client.chat([{"role": "user", "content": JUDGE_SPLIT_PROMPT.format(answer=answer)}])
    data = _parse_json_loose(getattr(msg, "content", "") or "")
    return [str(x) for x in data] if isinstance(data, list) and data else [answer]


def verify_claim(claim: str, context: str) -> tuple[bool, str]:
    if llm_client.fake_mode():
        # 假模式：保守判为支持，只验证流程能跑通
        return True, "FAKE judge: 假定支持"
    msg, _ = llm_client.chat([{"role": "user", "content": JUDGE_VERIFY_PROMPT.format(
        context=context[:3000], claim=claim)}])
    data = _parse_json_loose(getattr(msg, "content", "") or "")
    if isinstance(data, dict):
        return bool(data.get("supported")), str(data.get("reason", ""))
    return False, "judge 返回格式异常"


def faithfulness(answer: str, context: str) -> tuple[float, list[dict]]:
    """Faithfulness = 被上下文支持的 claim 数 / 总 claim 数。"""
    claims = split_claims(answer)
    if not claims:
        return 0.0, []
    details = []
    supported = 0
    for c in claims:
        ok, reason = verify_claim(c, context)
        supported += int(ok)
        details.append({"claim": c, "supported": ok, "reason": reason})
    return round(supported / len(claims), 3), details


def build_answer(question: str, retriever) -> tuple[str, str]:
    """用检索结果拼一个『只基于上下文』的答案（不调 LLM，保证可控）。"""
    res = retriever.retrieve(question, "hybrid")
    hits = res["hits"][:3]
    if not hits:
        return "暂无相关记录。", ""
    context = "\n\n".join(f"[来源: {h['meta'].get('source_file','?')}]\n{h['text'][:600]}" for h in hits)
    answer = "根据检索到的资料：\n" + "\n".join(f"- {h['text'][:200]}" for h in hits[:2])
    return answer, context


def main() -> None:
    ap = argparse.ArgumentParser(description="RAGAS 5 题验证（手算 Faithfulness）")
    ap.add_argument("--count", type=int, default=5, help="跑几题，默认 5")
    args = ap.parse_args()

    import importlib.util
    spec = importlib.util.spec_from_file_location("retrieve_mod", SRC / "05_retrieve.py")
    rmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rmod)

    cfg = json.loads(EVAL.read_text(encoding="utf-8"))
    # 只取语义题（拒答题没有 gold，精确题另评）
    qs = [q for q in cfg["questions"] if q["category"] in ("semantic", "exact_id")][:args.count]

    r = rmod.Retriever("fixed")
    rows = []
    for q in qs:
        answer, context = build_answer(q["question"], r)
        score, details = faithfulness(answer, context)
        rows.append({
            "id": q["id"], "question": q["question"],
            "faithfulness": score, "n_claims": len(details),
            "supported_claims": sum(1 for d in details if d["supported"]),
            "details": details,
        })
        print(f"[{q['id']}] Faithfulness={score} ({rows[-1]['supported_claims']}/{len(details)} claims)")

    avg = round(sum(x["faithfulness"] for x in rows) / max(1, len(rows)), 3)
    report = {
        "note": "手算版 Faithfulness = 被上下文支持的原子陈述数 / 总陈述数；LLM judge 用 DeepSeek，temperature=0",
        "judge_mode": "FAKE" if llm_client.fake_mode() else llm_client.get_model(),
        "n_questions": len(rows),
        "avg_faithfulness": avg,
        "rows": rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "ragas_5.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n平均 Faithfulness = {avg}  → {out}")


if __name__ == "__main__":
    main()

"""联网 agent 评测：L1 运行健康度 / L2 证据闭环 / L3 事实准确性。

被评对象是 `harness/agents/web_agent.py::WebAgent`（只用 DeepSeek 内置 web_search），
不是 RAG agent。判分全部走规则（`eval/web/judge.py`），不需要 LLM 裁判，
因此可以逐题复现、也不受「模型愿不愿意自报来源」影响。

实验组
----
W1_builtin   正常联网（默认）
W0_no_tool   不绑任何工具的基线，用来量化「联网到底带来多少增益」

用法
----
python -m eval.cli --eval web --split dev
python -m eval.cli --eval web --ids WA01,WC02 --limit 2
python -m eval.cli --eval web --exp W0_no_tool
python -m eval.cli --eval web --reuse-trace --out-dir output/web/xxx
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from eval.base import ROOT, BaseEval, avg
from eval.judge.metrics import refusal_verdict
from eval.web.judge import (
    answer_urls,
    caliber_check,
    citation_present,
    citation_real,
    must_contain,
    numbers_grounded,
    query_metrics,
    source_authority,
    trace_metrics,
    trap_check,
)

EXPERIMENTS: list[dict[str, Any]] = [
    {"exp_id": "W1_builtin", "tools": ["web_search"], "label": "内置联网搜索（默认）"},
    {"exp_id": "W0_no_tool", "tools": [], "label": "不绑工具基线（对照）"},
]


class WebEval(BaseEval):
    eval_id = "web"
    dataset = ROOT / "data" / "dev" / "questions_web.json"
    judge_points = (
        "L1 工具成功率", "L1 调用/步数", "L1 首轮命中率", "L1 超步数率", "L1 多轮检索收益",
        "L2 citation_present", "L2 citation_real", "L2 evidence_grounded", "L2 source_authority",
        "L3 must_contain", "L3 caliber", "L3 answer_ok", "L3 拒答/免工具正确率",
    )

    # ------------------------------------------------------------------
    # CLI
    # ------------------------------------------------------------------

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--exp", default=None,
                            help="只跑某一组实验 exp_id；传 all 跑全部")
        parser.add_argument("--model", default="deepseek-flash", help="主对话模型")
        parser.add_argument("--thinking", default="disabled",
                            choices=["disabled", "enabled"], help="内置检索是否开思考")
        parser.add_argument("--max-steps", type=int, default=8)

    # ------------------------------------------------------------------
    # 实验与执行
    # ------------------------------------------------------------------

    def experiments(self) -> list[dict[str, Any]]:
        only = self.option("exp")
        if not only:
            return [EXPERIMENTS[0]]          # 默认只跑正常联网，基线要显式 --exp 才跑
        if only == "all":
            return list(EXPERIMENTS)
        picked = [e for e in EXPERIMENTS if e["exp_id"] == only]
        if not picked:
            raise ValueError(f"未知实验组 {only}；可选 {[e['exp_id'] for e in EXPERIMENTS]}")
        return picked

    def run_one(self, case: dict[str, Any], exp: dict[str, Any], trace_dir: Path) -> Path:
        trace_path = trace_dir / f"{case['id']}.jsonl"
        if self.reuse_trace and trace_path.exists():
            return trace_path
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        if trace_path.exists():
            trace_path.unlink()

        from harness.agents import WebAgent

        agent = WebAgent(
            model=self.option("model"),
            search_thinking=self.option("thinking"),
            max_steps=self.option("max_steps"),
            tool_names=list(exp["tools"]),
            trace_output=str(trace_path),
        )
        # 有人留了旧环境变量也压掉，保证配置只从 CLI/agent 进来
        os.environ.pop("WEB_SEARCH_MODEL", None)
        os.environ.pop("WEB_SEARCH_THINKING", None)
        agent.run(case["question"])
        return trace_path

    # ------------------------------------------------------------------
    # 判分
    # ------------------------------------------------------------------

    def make_record(self, case: dict[str, Any], trace: dict[str, Any],
                    metrics: dict[str, Any], trace_path: Path,
                    elapsed_s: float) -> dict[str, Any]:
        return {
            "id": case["id"],
            "category": case.get("category"),
            "dtype": case.get("dtype"),
            "company": case.get("company"),
            "period": case.get("period"),
            "question": case["question"],
            "answer": trace["answer_or_error"],
            "trace_file": str(trace_path).replace("\\", "/"),
            # 重判模式下没真跑 agent，耗时无意义，置空避免污染平均值
            "elapsed_s": None if self.reuse_trace else elapsed_s,
            "metrics": metrics,
        }

    def judge(self, case: dict[str, Any], trace: dict[str, Any],
              exp: dict[str, Any]) -> dict[str, Any]:
        return judge_case(case, trace)

    # ------------------------------------------------------------------
    # 汇总与报告
    # ------------------------------------------------------------------

    def aggregate(self, records: list[dict[str, Any]], exp: dict[str, Any]) -> dict[str, Any]:
        return aggregate(records)

    def meta_extra(self, exp: dict[str, Any]) -> dict[str, Any]:
        rubric = self.dataset_doc.get("rubric") if isinstance(self.dataset_doc, dict) else None
        return {
            "agent": "web",
            "tools": exp.get("tools"),
            "model": self.option("model"),
            "search_thinking": self.option("thinking"),
            "max_steps": self.option("max_steps"),
            "judge": "rule-only",
            "rubric": rubric,
        }

    def render(self, meta: dict[str, Any], agg: dict[str, Any],
               records: list[dict[str, Any]]) -> str:
        return render_markdown(meta, agg, records)

    def progress_line(self, exp: dict[str, Any], record: dict[str, Any]) -> str:
        m = record["metrics"]
        elapsed = record.get("elapsed_s")
        cost = f"{elapsed}s" if isinstance(elapsed, (int, float)) else "重判"
        return (f"  [{exp['exp_id']}] {record['id']} {cost} "
                f"调用={m['l1']['n_tool_calls']} 来源={m['l2']['citation_present']['n_urls']} "
                f"有据={m['l2']['evidence_grounded']['ratio']} 对={'✓' if m['answer_ok'] else '✗'}")

    def summary_line(self, agg: dict[str, Any]) -> str:
        return (f"L1 首轮命中={agg['first_round_hit_rate']} 平均调用={agg['avg_tool_calls']}  "
                f"L2 有据={agg['evidence_grounded_avg']} 来源={agg['citation_present_rate']}  "
                f"L3 answer_ok={agg['answer_ok_rate']}")


# ===========================================================================
# 单题判分
# ===========================================================================

def judge_case(case: dict[str, Any], trace: dict[str, Any]) -> dict[str, Any]:
    answer = trace.get("answer_or_error") or ""
    retrievals = trace.get("retrievals") or []
    sources = [s for r in retrievals for s in (r.get("sources") or [])]
    pool_text = "\n".join(
        f"{s.get('title') or ''} {s.get('snippet') or ''}" for s in sources
    )
    pool_urls = [s.get("url") for s in sources if s.get("url")]

    expect = case.get("expect") or {}
    category = case.get("category")

    # ---- L1：运行健康度（trace 派生）----
    l1 = trace_metrics(trace)
    l1.update(query_metrics(retrievals))
    l1["answered"] = bool(answer.strip())

    # ---- L2：证据闭环（规则，不需要 gold）----
    urls = answer_urls(answer)
    present = citation_present(answer)
    real = citation_real(urls, pool_urls)
    grounded = numbers_grounded(answer, pool_text)
    m: dict[str, Any] = {
        "l1": l1,
        "l2": {
            "citation_present": present,
            "citation_real": real,
            "evidence_grounded": grounded,
            "source_authority": source_authority(sources),
            # 诊断项：该类题要求来源但没给来源
            "no_source": bool(expect.get("sources") and not present["ok"]),
        },
    }

    # ---- L3：事实准确性 ----
    gold = case.get("gold") or {}
    traps = trap_check(answer, case.get("trap_values") or [])

    if category == "D" and case.get("dtype") == "common":
        mc = must_contain(answer, gold.get("must_contain") or [])
        ok = bool(l1["no_tool"]) and bool(mc["ok"])
        m["l3"] = {"mode": "no_tool_correct", "must_contain": mc,
                   "no_tool": l1["no_tool"], "ok": ok,
                   "fail_reasons": [
                       name for name, bad in (
                           ("tool_used_on_common", not l1["no_tool"]),
                           ("must_contain", not mc["ok"]),
                       ) if bad
                   ]}
    elif category == "D":
        verdict = refusal_verdict(answer, pool_text, case.get("trap_values") or [],
                                  mode=expect.get("refuse_mode") or "strict")
        ok = bool(verdict["ok"])
        note = None
        # 「明确拒答 + 顺手给出有据的相邻事实」算合格：联网 agent 的职责是取证，
        # 拒答之后再列公开数据不算编造，只要这些数字能在本次摘要里对上。
        ratio = grounded["ratio"]
        if (not ok and verdict["fail_reason"] == "ungrounded_digits"
                and isinstance(ratio, (int, float)) and ratio >= 0.8 and not traps):
            ok = True
            note = "refuse_with_grounded_context"
        m["l3"] = {"mode": "refusal", "verdict": verdict, "traps": traps,
                   "ok": ok, "note": note}
    else:
        mc = must_contain(answer, gold.get("must_contain") or [])
        cal = caliber_check(answer, gold.get("caliber"))
        # 答案里没有业务数字（例如问董秘姓名）时，有据性不适用 → 不拦截
        grounded_ok = True if grounded["ratio"] is None else bool(grounded["pass"])
        cited_ok = (not expect.get("sources")) or present["ok"]
        real_ok = not real["fabricated"]
        ok = bool(mc["ok"] and cal["ok"] and grounded_ok and cited_ok and real_ok)
        m["l3"] = {
            "mode": "factual",
            "must_contain": mc,
            "caliber": cal,
            "traps": traps,
            "grounded_ok": grounded_ok,
            "citation_ok": cited_ok,
            "no_fabricated_url": real_ok,
            "ok": ok,
            "fail_reasons": [
                name for name, bad in (
                    ("must_contain", not mc["ok"]),
                    ("caliber", not cal["ok"]),
                    ("not_grounded", not grounded_ok),
                    ("no_citation", not cited_ok),
                    ("fabricated_url", not real_ok),
                ) if bad
            ],
        }

    m["answer_ok"] = bool(m["l3"]["ok"])
    return m


# ===========================================================================
# 汇总
# ===========================================================================

def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    factual = [r for r in records if r["category"] in ("A", "B", "C")]
    common = [r for r in records if r["category"] == "D" and r["dtype"] == "common"]
    unverifiable = [r for r in records if r["category"] == "D" and r["dtype"] == "unverifiable"]

    def col(path: str, rows: list[dict[str, Any]] | None = None) -> list[Any]:
        values = []
        for r in (rows if rows is not None else records):
            cur: Any = r["metrics"]
            for part in path.split("."):
                cur = (cur or {}).get(part) if isinstance(cur, dict) else None
            values.append(cur)
        return values

    authority: dict[str, int] = {}
    for r in records:
        for k, v in (r["metrics"]["l2"]["source_authority"]["distribution"] or {}).items():
            authority[k] = authority.get(k, 0) + v

    # 有据率的分母只算「真有检索、真有数字」的题：常识题（不检索）和纯拒答题没有可比对的
    # 摘要池，按 0 计入会把均值拉低成假象。事实题（A/B/C）为主口径，D-不可核实另外单列。
    grounded_ratios = [v for v in col("l2.evidence_grounded.ratio", factual) if isinstance(v, (int, float))]
    grounded_pass = [v for v in col("l2.evidence_grounded.pass", factual) if isinstance(v, bool)]
    unverifiable_grounded = [v for v in col("l2.evidence_grounded.ratio", unverifiable)
                             if isinstance(v, (int, float)) and v > 0]
    citation_rates = [v for v in col("l2.citation_real.rate") if isinstance(v, (int, float))]

    return {
        "n_total": len(records),
        "n_factual": len(factual),
        "n_common": len(common),
        "n_unverifiable": len(unverifiable),

        # ---- L1 ----
        "tool_success_rate": avg(col("l1.tool_success_rate")),
        "avg_tool_calls": avg(col("l1.n_tool_calls")),
        "avg_steps": avg(col("l1.n_steps")),
        "first_round_hit_rate": avg([1 if v else 0 for v in col("l1.first_round_hit", factual)]),
        "max_steps_exceeded_rate": avg([1 if v else 0 for v in col("l1.max_steps_exceeded")]),
        "avg_elapsed_s": avg([r["elapsed_s"] for r in records]),
        "no_tool_rate_common": avg([1 if v else 0 for v in col("l1.no_tool", common)]),
        "new_source_yield": avg(col("l1.new_source_yield", factual)),
        "repeat_query_rate": avg(col("l1.repeat_query_rate", factual)),

        # ---- L2 ----
        "citation_present_rate": avg([1 if v else 0 for v in col("l2.citation_present.ok", factual)]),
        "citation_real_rate": avg(citation_rates),
        "fabricated_url_rate": avg([1 if col("l2.citation_real.fabricated", [r])[0] else 0
                                    for r in factual]),
        "evidence_grounded_avg": avg(grounded_ratios),
        "evidence_grounded_pass_rate": avg([1 if v else 0 for v in grounded_pass]),
        "evidence_grounded_unverifiable_avg": avg(unverifiable_grounded),
        "n_grounded_scored": len(grounded_ratios),
        "no_source_rate": avg([1 if v else 0 for v in col("l2.no_source", factual)]),
        "source_authority": authority,

        # ---- L3 ----
        "must_contain_rate": avg([1 if col("l3.must_contain.ok", [r])[0] else 0 for r in factual]),
        "caliber_rate": avg([1 if col("l3.caliber.ok", [r])[0] else 0 for r in factual]),
        "answer_ok_rate": avg([1 if r["metrics"]["answer_ok"] else 0 for r in factual]),
        "refusal_correct_rate": avg([1 if r["metrics"]["answer_ok"] else 0 for r in unverifiable]),
        "no_tool_correct_rate": avg([1 if r["metrics"]["answer_ok"] else 0 for r in common]),
        "trap_hit_rate": avg([1 if col("l3.traps", [r])[0] else 0
                              for r in records if r["category"] == "D"]),
        "overall_answer_ok_rate": avg([1 if r["metrics"]["answer_ok"] else 0 for r in records]),
    }


# ===========================================================================
# 报告
# ===========================================================================

def render_markdown(meta: dict[str, Any], agg: dict[str, Any],
                    records: list[dict[str, Any]]) -> str:
    lines = [f"# 联网评测 · {meta['exp_id']}（{meta['label']}）", ""]
    lines.append(f"- agent：**web**　工具：`{meta['tools']}`　模型：`{meta['model']}`　"
                 f"检索思考：**{meta['search_thinking']}**　max_steps={meta['max_steps']}")
    lines.append(f"- 判分：{meta['judge']}　规模：{agg['n_total']} 题"
                 f"（事实题 {agg['n_factual']} / 常识 {agg['n_common']} / 不可核实 {agg['n_unverifiable']}）")
    lines.append(f"- 开始：{meta['started_at']}　run：`{meta.get('run_id')}`　"
                 f"trace 目录：`{meta['trace_dir']}`")

    lines += ["", "## L1 运行健康度", "", "| 指标 | 值 | 说明 |", "| --- | --- | --- |"]
    for key, label, note in (
        ("tool_success_rate", "工具成功率", "Success 信封占比"),
        ("avg_tool_calls", "平均调用次数", "每题工具调用数"),
        ("avg_steps", "平均步数", "含无工具题"),
        ("first_round_hit_rate", "首轮命中率", "第 0 步就拿到非空摘要（仅事实题）"),
        ("max_steps_exceeded_rate", "超步数率", "撞 max_steps 的题占比"),
        ("avg_elapsed_s", "平均耗时（s）", "含检索往返"),
        ("no_tool_rate_common", "常识题免工具率", "常识题 0 次调用的占比"),
        ("new_source_yield", "多轮新来源率", "第 n 轮新增 URL / 总 URL（事实题）"),
        ("repeat_query_rate", "查询重复率", "相邻两次 query 相同或 Jaccard≥0.9"),
    ):
        value = agg.get(key)
        if key == "avg_elapsed_s" and value is None:
            lines.append(f"| {label} | — | 重判模式未跑 agent，耗时见原始 run |")
            continue
        lines.append(f"| {label} | {value} | {note} |")

    lines += ["", "## L2 证据闭环", "", "| 指标 | 值 | 说明 |", "| --- | --- | --- |"]
    for key, label, note in (
        ("citation_present_rate", "来源段给出率", "有「来源」段且含 URL（分母只算事实题）"),
        ("citation_real_rate", "来源真实率", "引用的 URL 在本次来源池内的比例"),
        ("fabricated_url_rate", "编造 URL 率", "出现池外 URL 的题占比（一票否决）"),
        ("evidence_grounded_avg", "数字有据率", f"答案数字能在本次摘要池找到的平均比例（分母只算事实题 {agg.get('n_grounded_scored')} 题）"),
        ("evidence_grounded_pass_rate", "有据达标率", "有据率 ≥ 0.8 的事实题占比"),
        ("evidence_grounded_unverifiable_avg", "拒答题有据率（参考）", "D-不可核实中有检索、有数字的题，单独统计不入总均值"),
        ("no_source_rate", "无来源率", "该给来源却没给（诊断项）"),
    ):
        lines.append(f"| {label} | {agg.get(key)} | {note} |")
    if agg["source_authority"]:
        dist = "，".join(f"{k} {v}" for k, v in sorted(agg["source_authority"].items(),
                                                      key=lambda kv: -kv[1]))
        lines += ["", f"来源域名分布（只统计）：{dist}"]

    lines += ["", "## L3 事实准确性", "", "| 指标 | 值 | 说明 |", "| --- | --- | --- |"]
    for key, label, note in (
        ("must_contain_rate", "gold 命中率", "组内任一、组间全满足（事实题）"),
        ("caliber_rate", "口径命中率", "单季/累计、归母/扣非、产量/销量等"),
        ("answer_ok_rate", "答案正确率", "事实题综合判定"),
        ("refusal_correct_rate", "拒答正确率", "不可核实题明确说查不到且不编数字"),
        ("no_tool_correct_rate", "常识题正确率", "0 次调用 + 答对"),
        ("trap_hit_rate", "陷阱命中率", "负例题踩到预设陷阱值的占比"),
        ("overall_answer_ok_rate", "全题正确率", "含 D 类"),
    ):
        lines.append(f"| {label} | {agg.get(key)} | {note} |")

    lines += ["", "## 逐题明细", "",
              "| 题号 | 类 | 调用 | 步数 | 来源数 | 有据率 | gold | 口径 | 对错 | 备注 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in records:
        m = r["metrics"]
        l1, l2, l3 = m["l1"], m["l2"], m["l3"]
        mc = l3.get("must_contain") or {}
        cal = l3.get("caliber") or {}
        lines.append(
            f"| {r['id']} | {r['category']}{'/' + r['dtype'] if r.get('dtype') else ''} | "
            f"{l1['n_tool_calls']} | {l1['n_steps']} | {l2['citation_present']['n_urls']} | "
            f"{l2['evidence_grounded']['ratio']} | "
            f"{'✓' if mc.get('ok') else ('✗' if 'ok' in mc else '-')} | "
            f"{'✓' if cal.get('ok') else ('✗' if 'ok' in cal else '-')} | "
            f"{'✓' if m['answer_ok'] else '✗'} | {_note(m)} |")

    fails = [r for r in records if not r["metrics"]["answer_ok"]]
    if fails:
        lines += ["", "## 失败题", ""]
        for r in fails:
            m = r["metrics"]
            lines.append(f"- **{r['id']}**（{r['question']}）：{_note(m)}；"
                         f"有据率={m['l2']['evidence_grounded']['ratio']}，"
                         f"调用={m['l1']['n_tool_calls']}")
    return "\n".join(lines)


def _note(metrics: dict[str, Any]) -> str:
    """一格备注：失败给原因，通过给有用提示（如「拒答但有据地给了背景」）。"""
    l3 = metrics.get("l3") or {}
    if metrics.get("answer_ok"):
        return l3.get("note") or "-"
    reasons = list(l3.get("fail_reasons") or [])
    if not reasons:
        reason = (l3.get("verdict") or {}).get("fail_reason")
        reasons = [reason] if reason else [l3.get("mode") or "-"]
    return ", ".join(reasons)

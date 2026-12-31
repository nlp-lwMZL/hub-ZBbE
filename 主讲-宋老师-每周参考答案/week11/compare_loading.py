"""
compare_loading.py — 用真实数据回答两个问题：「为什么要渐进式披露」「触发词怎么写才不误伤」。

默认（不加 --live）完全不联网、不调大模型、零费用，输出三张实测表：
  表 1：渐进式披露 token 开销对比（用本地 tokenizer 实测各层 token 数，比较「规范全量常驻」与「索引常驻+按需加载」在多轮对话下的累计 token）
  表 2：触发词消融实验（20 条问题 = 10 条该触发 + 10 条不该触发，控制变量对比「宽触发词 vs 精选触发词」「严格子串 vs 归一化匹配」的精确率/召回率/F1）
  附表：脚本源码体量（说明为什么脚本是「运行」而不是「读进窗口」）

加 `--live` 时额外跑：
  表 3：真模型下 `--mode tool`（模型看索引自主调 read_skill）vs `--mode rule`（harness 按 triggers 注入正文、无 read_skill）
        在 4 个问题上的端到端表现（数据走 --mock 本地样例，排除抓取波动，只测路由与流程遵循差异）。

使用方式：
  python compare_loading.py                    # 零费用离线对比（表 1 + 表 2）
  python compare_loading.py --live             # 再跑真模型路由对比（表 3，需要 LLM_API_KEY / DEEPSEEK_API_KEY）
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from main import PROJECT_ROOT, run_agent, save_trajectory
from skill_loader import SkillRegistry
from token_counter import count_tokens, counter_label


# ──────────────────────────────────────────────────────────────────────────────
# 表 1：渐进式披露 token 开销
# ──────────────────────────────────────────────────────────────────────────────

def measure_progressive_disclosure(reg: SkillRegistry, skill_name: str = "daily_ai_digest") -> dict:
    s = reg.get(skill_name)
    idx_text = reg.index_block()
    body_text = s["body"]

    ref_tokens: dict[str, int] = {}
    ref_texts: dict[str, str] = {}
    for p in sorted((s["dir"] / "references").glob("*.md")):
        txt = p.read_text(encoding="utf-8")
        ref_texts[p.name] = txt
        ref_tokens[p.name], _ = count_tokens(txt)

    script_dir = s["dir"] / "scripts"
    code_tokens = 0
    code_files = 0
    code_lines = 0
    for p in sorted(script_dir.glob("*.py")):
        txt = p.read_text(encoding="utf-8")
        t, _ = count_tokens(txt)
        code_tokens += t
        code_files += 1
        code_lines += len(txt.splitlines())

    index_tok, counter_name = count_tokens(idx_text)
    body_tok, _ = count_tokens(body_text)

    # 「规范文本全量常驻」= 索引 + 正文 + 三份 references 全文（这是公平的对比：都是规范文本，脚本源码本来就不该全塞进 system）
    full_resident = index_tok + body_tok + sum(ref_tokens.values())

    # 场景 A：连续 10 轮对话，用户都在问别的问题（比如概念问答、查年报），一次日报都没触发
    #   全量常驻：10 轮每轮都背着全套规范文本
    #   渐进式披露：10 轮每轮只付索引钱，正文和 references 一次都没进窗口
    scene_a_full = 10 * full_resident
    scene_a_prog = 10 * index_tok

    # 场景 B：同样 10 轮对话，其中 1 轮用户要做日报（典型流程：读正文 + taste_profile + digest_template；
    #         信源正常时不读 sources.md —— 这一点已被我们真模型实测验证），其余 9 轮仍只带索引
    scene_b_full = 10 * full_resident
    scene_b_prog = 9 * index_tok + (index_tok + body_tok + ref_tokens.get("taste_profile.md", 0) + ref_tokens.get("digest_template.md", 0))

    return {
        "counter": counter_name,
        "layers_tokens": {
            "index_only": index_tok,
            "skill_body": body_tok,
            "references": ref_tokens,
            "references_total": sum(ref_tokens.values()),
            "full_rules_all_resident": full_resident,
            "scripts_source_code_total": code_tokens,
            "scripts_files": code_files,
            "scripts_lines": code_lines,
        },
        "scene_a_10_turns_no_digest": {
            "full_resident_total": scene_a_full,
            "progressive_total": scene_a_prog,
            "saved_tokens": scene_a_full - scene_a_prog,
            "saved_pct": round((1 - scene_a_prog / scene_a_full) * 100, 1),
        },
        "scene_b_10_turns_1_digest": {
            "full_resident_total": scene_b_full,
            "progressive_total": scene_b_prog,
            "saved_tokens": scene_b_full - scene_b_prog,
            "saved_pct": round((1 - scene_b_prog / scene_b_full) * 100, 1),
        },
    }


# ──────────────────────────────────────────────────────────────────────────────
# 表 2：触发词消融（控制变量）
# ──────────────────────────────────────────────────────────────────────────────

# 20 条评测问题：10 条应该触发日报技能，10 条不应该触发。
# 特意设计了 4 类陷阱：
#   - 语义换说法但不含触发词的正例（P7/P8）：考验规则匹配的真实召回上限；
#   - 大小写+空格混排的口语正例（P10）：考验匹配器是否归一化；
#   - 含裸 `AI` / `模型` / `论文` / `新闻` 但只是问概念或翻译的负例（N1/N3/N4/N8/N9）：惩罚把触发词写得太宽的人。
TRIGGER_TEST_CASES = [
    # (id, question, should_trigger, note)
    ("P1", "帮我生成今天的 AI 日报", True, "含触发词「日报」"),
    ("P2", "今天 AI 圈有什么新东西？", True, "含触发词「AI圈」但有空格"),
    ("P3", "给我来一份这周 AI 前沿动态汇总", True, "含「前沿动态」「ai前沿」"),
    ("P4", "最近有什么 AI 新闻值得关注？", True, "含「AI新闻」（中间带空格）"),
    ("P5", "给我做一份早报，看看最近的大模型动态", True, "含「早报」"),
    ("P6", "我想调整一下日报的口味偏好", True, "含「口味偏好」与「日报」"),
    ("P7", "帮我汇总一下过去两天大模型圈发生的大事", True, "【委婉换说法】不含任何日报触发词"),
    ("P8", "这两天新发布了什么好用的 AI 开源项目？给我说道说道", True, "【委婉换说法】只含裸 AI"),
    ("P9", "帮我整理一份今天的行业情报简报", True, "含「情报简报」"),
    ("P10", "今天 Ai 圈有什么新东西？", True, "【大小写+空格】口语写成 Ai 圈"),

    ("N1", "AI 这个词用英语怎么发音？", False, "【含裸 AI】语言问题"),
    ("N2", "给我讲讲 Transformer 注意力机制的原理", False, "概念原理问题"),
    ("N3", "这篇论文《Attention Is All You Need》的核心创新是什么？", False, "【含「论文」】单篇论文解读，不是每日情报"),
    ("N4", "什么是大模型里的上下文窗口？", False, "【含「模型」】概念问答"),
    ("N5", "帮我核对一下年报里的研发费用", False, "财务年报问题"),
    ("N6", "帮我写一个 Python 快速排序算法", False, "纯编程问题"),
    ("N7", "RAG 和微调各适合什么场景？", False, "技术选型概念问题"),
    ("N8", "解释一下什么是模型蒸馏", False, "【含「模型」】概念问答"),
    ("N9", "帮我把这段中文新闻稿翻译成英文", False, "【含「新闻」】翻译任务"),
    ("N10", "明天北京天气怎么样，适合跑步吗？", False, "日常闲聊"),
]

NAIVE_TRIGGERS = "AI,新闻,论文,模型,前沿,简报,日报"


def _match_with_rules(question: str, triggers_str: str, *, normalize: bool) -> int:
    """按给定触发词表算命中分数。normalize=True 时去空格+转小写；False 时严格子串 `t in q`（同课上 registry.py）。"""
    import re
    q = re.sub(r"\s+", "", question).lower() if normalize else (question or "")
    terms = [t for t in re.split(r"[,，、\s]+", triggers_str or "") if len(t.strip()) >= 2]
    return sum(1 for t in terms if (t.lower() in q if normalize else t in q))


def _eval_triggers(cases: list[tuple], triggers_str: str, *, normalize: bool) -> dict:
    tp = fp = fn = tn = 0
    fp_ids, fn_ids = [], []
    for cid, q, gold, _ in cases:
        pred = _match_with_rules(q, triggers_str, normalize=normalize) >= 1
        if pred and gold:
            tp += 1
        elif pred and not gold:
            fp += 1
            fp_ids.append(cid)
        elif not pred and gold:
            fn += 1
            fn_ids.append(cid)
        else:
            tn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(precision * 100, 1),
        "recall": round(recall * 100, 1),
        "f1": round(f1 * 100, 1),
        "fp_ids": fp_ids, "fn_ids": fn_ids,
    }


def run_trigger_ablation(reg: SkillRegistry) -> dict:
    ours_triggers = reg.get("daily_ai_digest")["triggers"]
    configs = [
        {
            "id": "C1",
            "label": "新手常见宽触发词（AI,新闻,论文,模型…）+ 严格子串匹配",
            "triggers": NAIVE_TRIGGERS, "normalize": False,
        },
        {
            "id": "C2",
            "label": "本技能精选 triggers + 课上严格子串匹配（不去空格/区分大小写）",
            "triggers": ours_triggers, "normalize": False,
        },
        {
            "id": "C3",
            "label": "本技能精选 triggers + 本作业归一化匹配（去空格+忽略大小写）",
            "triggers": ours_triggers, "normalize": True,
        },
    ]
    out = []
    for c in configs:
        m = _eval_triggers(TRIGGER_TEST_CASES, c["triggers"], normalize=c["normalize"])
        out.append({"id": c["id"], "label": c["label"], "triggers": c["triggers"], **m})
    return {
        "n_cases": len(TRIGGER_TEST_CASES),
        "n_positive": sum(1 for c in TRIGGER_TEST_CASES if c[2]),
        "n_negative": sum(1 for c in TRIGGER_TEST_CASES if not c[2]),
        "configs": out,
    }


# ──────────────────────────────────────────────────────────────────────────────
# 表 3（可选 --live）：真模型下 tool 路由 vs rule 注入
# ──────────────────────────────────────────────────────────────────────────────

LIVE_QUERIES = [
    ("L1", "帮我生成今天的 AI 日报", "含触发词「日报」，rule 模式预期命中"),
    ("L2", "今天 AI 圈有什么新东西？帮我整理一下", "含「AI 圈」（带空格），本作业匹配器去空格后命中「AI圈」，rule 模式预期命中"),
    ("L3", "帮我汇总一下过去两天大模型圈发生的大事", "不含任何日报触发词的换说法，rule 模式预期漏触发（无正文注入）"),
    ("L4", "我想跟进一下最近几天的 AI 前沿资讯，帮我跑一份看看", "含连续子串「ai前沿」（在「AI前沿资讯」内部），rule 也会命中——展示子串规则的『沾边命中』特性"),
]


def run_live_comparison(base_out: Path) -> list[dict]:
    rows: list[dict] = []
    for qid, question, note in LIVE_QUERIES:
        for mode in ("tool", "rule"):
            out_dir = base_out / f"{qid}_{mode}"
            out_dir.mkdir(parents=True, exist_ok=True)
            # 每次独立临时记忆库目录，避免前一组日报把条目写成已推影响后一组
            state_dir = out_dir / "state"
            print(f"\n>>> [live] {qid} | mode={mode} | {question}")
            res = run_agent(
                question,
                mode=mode,
                mock_feeds=True,          # 固定本地样例数据，隔离抓取波动，纯比技能路由与执行
                enable_web_search=False,  # 禁用付费搜索，控制变量且零检索费
                outputs_dir=out_dir,
                state_dir=state_dir,
                max_steps=24,
                verbose=True,
            )
            did_read_body = any(
                s["tool"] == "read_skill" and s["args"].get("path", "SKILL.md") in ("SKILL.md", "")
                for s in res["steps"]
            )
            did_inject = bool(res.get("rule_injected_skills"))
            skill_body_loaded = did_inject or did_read_body
            did_fetch = any(s["tool"] == "run_script" and s["args"].get("script_name") == "fetch_feeds.py" for s in res["steps"])
            did_audit = any(
                s["tool"] == "run_script" and s["args"].get("script_name") == "audit_digest.py" and "returncode=0" in (s.get("output_preview") or "")
                for s in res["steps"]
            )
            digest_created = bool(res.get("digest_files_written"))
            save_trajectory(res, out_dir)
            u = res["tokens"]["api_usage_total"]
            hit_rate = round(u.get("cache_hit", 0) / u["prompt"] * 100, 1) if u.get("prompt") else 0.0
            rows.append({
                "id": qid, "mode": mode, "question": question, "note": note,
                "skill_body_loaded": skill_body_loaded,
                "how_loaded": ("rule_inject" if did_inject else ("read_skill_tool" if did_read_body else "none")),
                "did_fetch": did_fetch,
                "did_audit": did_audit,
                "digest_created": digest_created,
                "n_tool_calls": res["n_tool_calls"],
                "n_rounds": res["n_rounds"],
                "stop_reason": res["stop_reason"],
                "prompt_tokens": u.get("prompt", 0),
                "completion_tokens": u.get("completion", 0),
                "cache_hit_tokens": u.get("cache_hit", 0),
                "cache_hit_rate_pct": hit_rate,
                "elapsed_s": round(res["elapsed_ms"] / 1000, 1),
                "answer_preview": res["answer"][:400],
            })
    return rows


# ──────────────────────────────────────────────────────────────────────────────
# 打印与落盘
# ──────────────────────────────────────────────────────────────────────────────

def print_offline_report(pd_res: dict, trig_res: dict) -> str:
    L: list[str] = []
    L.append("=" * 82)
    L.append(f"表 1：渐进式披露 token 开销（计数器：{pd_res['counter']}）")
    L.append("=" * 82)
    lt = pd_res["layers_tokens"]
    L.append(f"  第 1 层·索引常驻（index_block）            : {lt['index_only']:,} tokens")
    L.append(f"  第 2 层·正文按需（SKILL.md 正文）           : {lt['skill_body']:,} tokens")
    for k, v in lt["references"].items():
        L.append(f"  第 3 层·引用按需（{k:<22}）: {v:,} tokens")
    L.append(f"  三份 references 合计                        : {lt['references_total']:,} tokens")
    L.append(f"  【对比口径】全量规范文本常驻（索引+正文+3份 references）: {lt['full_rules_all_resident']:,} tokens")
    L.append(f"  【旁证】5 个 Python 脚本源码合计（{lt['scripts_files']} 个文件 / {lt['scripts_lines']} 行）: {lt['scripts_source_code_total']:,} tokens → 只执行不读源码！")
    for key, title in [
        ("scene_a_10_turns_no_digest", "场景 A：10 轮对话全是无关问题（日报技能 0 次触发）"),
        ("scene_b_10_turns_1_digest", "场景 B：10 轮对话里 1 轮做日报（读正文+口味+模板，未读信源文档）+ 9 轮无关问题"),
    ]:
        s = pd_res[key]
        L.append(f"  {title}")
        L.append(f"      全量常驻累计 {s['full_resident_total']:,} vs 渐进式累计 {s['progressive_total']:,} → 省 {s['saved_tokens']:,} tokens（{s['saved_pct']}%）")

    L.append("")
    L.append("=" * 82)
    L.append(f"表 2：触发词消融实验（{trig_res['n_cases']} 条问题 = {trig_res['n_positive']} 正例 + {trig_res['n_negative']} 负例）")
    L.append("=" * 82)
    L.append("  配置  精确率 P   召回率 R    F1     TP/FP/FN/TN      误触题号      漏触题号")
    for c in trig_res["configs"]:
        L.append(f"  {c['id']:<5} {c['precision']:>5.1f}%    {c['recall']:>5.1f}%    {c['f1']:>5.1f}%   "
                 f"{c['tp']:>2}/{c['fp']:<2}/{c['fn']:<2}/{c['tn']:<2}       {','.join(c['fp_ids']) or '无':<14} {','.join(c['fn_ids']) or '无'}")
        L.append(f"        方案说明：{c['label']}")
    text = "\n".join(L)
    print("\n" + text)
    return text


def print_live_table(rows: list[dict]) -> str:
    lines = [
        "",
        "=" * 98,
        "表 3：真模型下 --mode tool（模型自主调 read_skill） vs --mode rule（triggers 命中注入，无 read_skill）",
        "（统一走 --mock 本地离线样例数据，不挂 web_search；passed 审计需 returncode=0）",
        "=" * 98,
        "  题号  模式   正文加载方式       跑了采集   审计有PASS 生成日报   工具数/轮数   prompt(cache%)   耗时",
    ]
    for r in rows:
        lines.append(
            f"  {r['id']:<5} {r['mode']:<6} {r['how_loaded']:<19} {str(r['did_fetch']):<9} {str(r['did_audit']):<9} {str(r['digest_created']):<9} "
            f"{r['n_tool_calls']:>2}/{r['n_rounds']:<2}      {r['prompt_tokens']:>6} ({r['cache_hit_rate_pct']:>4.1f}%)   {r['elapsed_s']:>5.1f}s"
        )
    text = "\n".join(lines) + "\n注：「审计有PASS」指本次运行至少一次 audit_digest.py 返回 returncode=0（中途 FAIL 后修改重审通过也计 True）。"
    print(text)
    return text


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="渐进式披露与技能触发方式对比实验")
    ap.add_argument("--live", action="store_true", help="额外用真模型跑 --mode tool vs --mode rule 路由对比（需要 API Key，消耗模型 token）")
    ap.add_argument("--out-dir", default=None, help="报告保存目录（默认本项目的 outputs/）")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve() if args.out_dir else (PROJECT_ROOT / "outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    reg = SkillRegistry(PROJECT_ROOT / "skills")

    pd_res = measure_progressive_disclosure(reg)
    trig_res = run_trigger_ablation(reg)
    text_offline = print_offline_report(pd_res, trig_res)

    bundle: dict = {
        "counter_label": counter_label(),
        "progressive_disclosure": pd_res,
        "trigger_ablation": trig_res,
    }
    report_text = text_offline

    if args.live:
        rows = run_live_comparison(out_dir / "compare_live_runs")
        bundle["live_tool_vs_rule"] = rows
        report_text += "\n" + print_live_table(rows)
        (out_dir / "compare_live.json").write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n含真模型对比的完整数据已保存：{out_dir / 'compare_live.json'}")
    else:
        (out_dir / "compare_offline.json").write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n离线对比数据已保存：{out_dir / 'compare_offline.json'}（加 --live 可跑真模型路由对比表 3）")

    (out_dir / "compare_report.md").write_text("```text\n" + report_text + "\n```\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

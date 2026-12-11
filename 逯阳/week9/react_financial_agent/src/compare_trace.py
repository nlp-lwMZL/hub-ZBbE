"""
两版 ReAct 的逐轮「原始请求 / 原始响应」抓取与对照。

为什么需要这个文件：
  evaluate.py 只输出汇总指标（轮数、耗时、成功率），看不到两版在
  **协议层面**到底哪里不一样。要回答「同一问题两版的请求和返回差在哪」，
  必须把每一次 chat.completions.create 的入参和出参原样存下来。

做法：
  monkey-patch llm_client.get_client() 返回的那个 client 的
  chat.completions.create，包一层记录器。两个 react_*.py 都是通过
  llm_client 拿 client 的，所以不用改它们一行代码。

使用：
  python compare_trace.py                                  # 默认毛利率题
  python compare_trace.py --question "..."                 # 换题
  python compare_trace.py --outdir evaluation/trace_xxx    # 指定输出目录

输出：
  <outdir>/manual.json  手写版完整 trace
  <outdir>/fc.json      FC 版完整 trace
  <outdir>/report.md    逐轮对照表（人看的）
"""

import os
import re
import sys
import json
import time
import argparse
import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv  # noqa: E402

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# 本项目没有 .env，key 从同级的「序列标注项目」借；也允许外部已 export。
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SHARED_ENV = r"D:\project\序列标注项目\.env"
if not os.getenv("DEEPSEEK_API_KEY") and os.path.exists(_SHARED_ENV):
    load_dotenv(_SHARED_ENV)

DEFAULT_QUESTION = "贵州茅台和五粮液2023年的毛利率哪家更高？差多少个百分点？"


# ── 记录器 ────────────────────────────────────────────────────────────────────

def _jsonable(obj):
    """把 pydantic / 任意对象转成可 JSON 序列化的结构。"""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if hasattr(obj, "model_dump"):
        return _jsonable(obj.model_dump())
    return str(obj)


class Recorder:
    """
    包住 client.chat.completions.create，把每次调用的入参和出参记下来。

    注意入参 messages 里可能有 pydantic 对象（FC 版 messages.append(msg)），
    所以序列化必须走 model_dump，不能直接 json.dumps。
    """

    def __init__(self):
        self.calls = []

    def install(self):
        import llm_client
        client = llm_client.get_client()
        real_create = client.chat.completions.create
        recorder = self

        def create(**kwargs):
            t0 = time.time()
            resp = real_create(**kwargs)
            recorder.calls.append({
                "elapsed_s":  round(time.time() - t0, 2),
                "request":    _jsonable(kwargs),
                "response":   _jsonable(resp.model_dump()),
            })
            return resp

        client.chat.completions.create = create
        return self

    def uninstall(self):
        import llm_client
        # 客户端是懒加载单例，直接丢掉重建，create 恢复原样
        llm_client.reset_client()


def _summarize_call(call: dict) -> dict:
    """从一次原始调用里抽出对照要用的字段。"""
    req = call["request"]
    resp = call["response"]
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    usage = resp.get("usage") or {}

    tool_calls = msg.get("tool_calls") or []
    return {
        "elapsed_s":         call["elapsed_s"],
        "n_messages":        len(req.get("messages") or []),
        "prompt_tokens":     usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "cached_tokens":     (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "reasoning_tokens":  ((usage.get("completion_tokens_details") or {})
                              .get("reasoning_tokens")),
        "has_tools_param":   "tools" in req,
        "n_tools_schema":    len(req.get("tools") or []),
        "stop":              req.get("stop"),
        "finish_reason":     choice.get("finish_reason"),
        "content_len":       len(msg.get("content") or ""),
        "reasoning_len":     len(msg.get("reasoning_content") or ""),
        "n_tool_calls":      len(tool_calls),
        "tool_names":        [((t.get("function") or {}).get("name")) for t in tool_calls],
        "content_head":      (msg.get("content") or "")[:300],
        "reasoning_head":    (msg.get("reasoning_content") or "")[:300],
    }


def _run_one(mode: str, question: str, max_steps: int) -> dict:
    """跑一版，返回 {events, calls(原始), calls(摘要), 汇总}。"""
    recorder = Recorder().install()
    try:
        if mode == "manual":
            import react_manual as mod
        else:
            import react_function_calling as mod

        t0 = time.time()
        events = []
        try:
            for step_data in mod.run(question, max_steps=max_steps):
                events.append(_jsonable(step_data))
        except Exception as e:
            events.append({"type": "exception", "error": f"{type(e).__name__}: {e}"})
        wall = time.time() - t0
    finally:
        recorder.uninstall()

    calls = recorder.calls
    action_steps = [e for e in events if e.get("type") == "action"]
    final = next((e for e in events if e.get("type") == "final"), None)

    return {
        "mode":          mode,
        "question":      question,
        "wall_s":        round(wall, 2),
        "n_llm_calls":   len(calls),
        "rounds":        len({e["step"] for e in action_steps}) if action_steps else 0,
        "n_tool_calls":  len(action_steps),
        "answer":        (final or {}).get("answer", ""),
        "events":        events,
        "calls":         calls,
        "calls_summary": [_summarize_call(c) for c in calls],
        "total_prompt_tokens":     sum((c.get("prompt_tokens") or 0)
                                       for c in map(_summarize_call, calls)),
        "total_completion_tokens": sum((c.get("completion_tokens") or 0)
                                       for c in map(_summarize_call, calls)),
    }


# ── 报告 ──────────────────────────────────────────────────────────────────────

def _step_drop_stats(d: dict) -> list:
    """
    统计每轮「模型写了几个 Action」vs「代码实际执行了几个」。

    这是手写版最核心的隐藏损耗：格式约定「每次只能调用一个工具」，
    但模型经常一口气把整条链写完。解析器只取第一个 Action，
    剩下的被静默丢弃，下一轮模型只能重新规划一遍。
    这一项在 evaluate.py 的汇总指标里完全看不到。
    """
    import re
    rows = []
    for i, call in enumerate(d["calls"], 1):
        txt = (call["response"]["choices"][0]["message"].get("content") or "")
        n_action = len(re.findall(r"Action:\s*\w+", txt))
        n_final = len(re.findall(r"Final Answer:", txt))
        executed = len([e for e in d["events"]
                        if e["type"] == "action" and e["step"] == i])
        is_final = any(e["type"] == "final" and e.get("step") == i
                       for e in d["events"])
        rows.append({
            "round": i,
            "written_actions": n_action,
            "written_final": n_final,
            "executed": executed,
            "dropped_actions": max(n_action - executed, 0),
            "dropped_final": bool(n_final and not is_final),
        })
    return rows


_PCT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")


def _percentages(text: str) -> list:
    """从答案里抽出所有百分比数字，用于判断两版口径是否一致。"""
    return [float(x) for x in _PCT_RE.findall(text or "")]


def _md_report(question: str, manual: dict, fc: dict) -> str:
    L = []
    A = L.append

    A(f"# 手写版 vs Function Calling 版 —— 逐轮原始请求/响应对照\n")
    A(f"- 问题：{question}")
    A(f"- 时间：{datetime.datetime.now():%Y-%m-%d %H:%M:%S}")
    A(f"- 模型：两版同一个（见 `llm_client.MODEL`）")
    A(f"- 口径：temperature=0、max_tokens 相同；每轮 LLM 调用都记录在下方\n")

    A("## 1. 汇总\n")
    A("| 指标 | 手写版 | FC 版 | 差异 |")
    A("|---|---:|---:|---|")

    def row(name, a, b, fmt="{}"):
        try:
            d = b - a
            ds = f"{d:+d}" if isinstance(d, int) else f"{d:+.1f}"
        except TypeError:
            ds = "—"
        A(f"| {name} | {fmt.format(a)} | {fmt.format(b)} | {ds} |")

    row("LLM 往返次数", manual["n_llm_calls"], fc["n_llm_calls"])
    row("推理轮数", manual["rounds"], fc["rounds"])
    row("工具调用次数", manual["n_tool_calls"], fc["n_tool_calls"])
    row("总 prompt tokens", manual["total_prompt_tokens"], fc["total_prompt_tokens"])
    row("总 completion tokens", manual["total_completion_tokens"],
        fc["total_completion_tokens"])
    row("端到端耗时 (s)", manual["wall_s"], fc["wall_s"], "{:.1f}")
    A("")

    if manual["n_tool_calls"]:
        A(f"- 手写版 **轮数/调用数 = {manual['rounds']}/{manual['n_tool_calls']}**")
    if fc["n_tool_calls"]:
        A(f"- FC 版 **轮数/调用数 = {fc['rounds']}/{fc['n_tool_calls']}**"
          f"，平均每轮 {fc['n_tool_calls'] / max(fc['rounds'], 1):.2f} 个")
    A("")

    A("## 2. 每轮请求参数对照\n")
    A("| # | 侧 | msgs | prompt_tok | cached | 带tools | schema数 | stop | finish | content | reasoning | tool_calls |")
    A("|---:|---|---:|---:|---:|:---:|---:|---|---|---:|---:|---|")
    for side, d in (("手写", manual), ("FC", fc)):
        for i, s in enumerate(d["calls_summary"], 1):
            A(f"| {i} | {side} | {s['n_messages']} | {s['prompt_tokens']} | "
              f"{s['cached_tokens']} | {'是' if s['has_tools_param'] else '否'} | "
              f"{s['n_tools_schema']} | {s['stop'] or '—'} | {s['finish_reason']} | "
              f"{s['content_len']} | {s['reasoning_len']} | "
              f"{s['n_tool_calls']} {s['tool_names'] or ''} |")
    A("")

    A("## 3. 协议层差别（这是两版最根本的不同）\n")
    m1 = manual["calls_summary"][0] if manual["calls_summary"] else {}
    f1 = fc["calls_summary"][0] if fc["calls_summary"] else {}
    A("| 维度 | 手写版 | FC 版 |")
    A("|---|---|---|")
    A(f"| 请求是否带 `tools` | {'是' if m1.get('has_tools_param') else '**否**'} | "
      f"{'**是**' if f1.get('has_tools_param') else '否'} |")
    A(f"| 首轮 prompt tokens | {m1.get('prompt_tokens')} | {f1.get('prompt_tokens')} |")
    A(f"| `stop` 参数 | `{m1.get('stop')}` | `{f1.get('stop')}` |")
    A(f"| 工具调用怎么表达 | `content` 里的 `Action:` 文本，正则解析 | "
      f"`tool_calls[]` 结构化字段 |")
    A(f"| Observation 怎么回填 | 伪造一条 `role=user` 的 \"Observation: ...\" | "
      f"`role=tool` + `tool_call_id` |")
    A(f"| 一轮能调几个工具 | 1 个（格式只允许一个 Action） | N 个（同轮并发） |")
    A("")

    # ── 3.5 丢步统计 ──
    A("## 3.5 模型写了多少步，实际执行了多少步\n")
    A("手写版按格式约定「每次只能调用一个工具」，解析器只取第一个 `Action:`。"
      "但模型经常一口气把整条链写完，剩下的被静默丢弃，下一轮只能重新规划。\n")
    A("| 侧 | 轮 | 写了 Action | 执行 | 丢弃 Action | 丢弃 Final |")
    A("|---|---:|---:|---:|---:|:---:|")
    for side, d in (("手写", manual), ("FC", fc)):
        rows = _step_drop_stats(d)
        for r in rows:
            drop_final = "是" if r["dropped_final"] else ""
            A(f"| {side} | {r['round']} | {r['written_actions']} | {r['executed']} | "
              f"{r['dropped_actions'] or ''} | {drop_final} |")
    ms = _step_drop_stats(manual)
    fs = _step_drop_stats(fc)
    m_w = sum(r["written_actions"] for r in ms)
    m_e = sum(r["executed"] for r in ms)
    m_d = sum(r["dropped_actions"] for r in ms)
    f_w = sum(r["written_actions"] for r in fs)
    A(f"\n- 手写版：模型共写了 **{m_w}** 个 Action，实际执行 **{m_e}** 个，"
      f"**丢弃 {m_d} 个**（{m_d / m_w * 100:.0f}% 的规划被扔掉）")
    A(f"- FC 版：`tool_calls` 是数组，写了多少执行多少，不存在丢弃\n")

    A("## 4. 每轮实际发出的 assistant 内容\n")
    for side, d in (("手写版", manual), ("FC 版", fc)):
        A(f"### {side}\n")
        for i, s in enumerate(d["calls_summary"], 1):
            A(f"**[{side} #{i}]** `finish={s['finish_reason']}` "
              f"耗时 {s['elapsed_s']}s / prompt {s['prompt_tokens']} tok")
            if s["reasoning_len"]:
                A(f"\n- reasoning_content（{s['reasoning_len']} 字）：\n"
                  f"  ```\n  {s['reasoning_head']}\n  ```")
            if s["content_len"]:
                A(f"\n- content（{s['content_len']} 字）：\n"
                  f"  ```\n  {s['content_head']}\n  ```")
            if s["tool_names"]:
                A(f"\n- tool_calls：{s['tool_names']}")
            A("")

    # ── 4.5 答案一致性 ──
    A("## 4.5 两版答案是否一致\n")
    m_pct = _percentages(manual["answer"])
    f_pct = _percentages(fc["answer"])
    A(f"- 手写版答案里的百分比：{m_pct}")
    A(f"- FC 版答案里的百分比：{f_pct}")
    if m_pct and f_pct:
        only_m = sorted(set(m_pct) - set(f_pct))
        only_f = sorted(set(f_pct) - set(m_pct))
        if only_m or only_f:
            A(f"\n**两版数字不一致**：手写版独有 {only_m}，FC 版独有 {only_f}。")
            A("\n这通常不是谁算错了，而是**两版走了不同工具、拿到不同口径的数据**：")
            A("- 手写版倾向用 `rag_search` 从年报原文取数（可能是「分行业/酒类毛利率」）")
            A("- FC 版倾向用 `financial_indicator` 取结构化指标（通常是「整体毛利率」）")
            A("\n两者都自称有数据来源，但对同一个问题给出了不同答案，**不可直接比较**。")
        else:
            A("\n两版答案数字一致。")
    A("")

    A("## 5. 最终答案\n")
    A(f"### 手写版\n\n{manual['answer'] or '（无）'}\n")
    A(f"### FC 版\n\n{fc['answer'] or '（无）'}\n")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", default=DEFAULT_QUESTION)
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--from-json", default=None,
                    help="不重跑，直接从已有 trace 目录（含 manual.json/fc.json）重新生成 report.md")
    args = ap.parse_args()

    # 只重写报告，不花 LLM 调用
    if args.from_json:
        manual = json.load(open(os.path.join(args.from_json, "manual.json"), encoding="utf-8"))
        fc = json.load(open(os.path.join(args.from_json, "fc.json"), encoding="utf-8"))
        rpath = os.path.join(args.from_json, "report.md")
        with open(rpath, "w", encoding="utf-8") as f:
            f.write(_md_report(manual["question"], manual, fc))
        print(f"已从 {args.from_json} 重新生成 {rpath}")
        return args.from_json

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    outdir = args.outdir or os.path.join(_PROJECT_ROOT, "evaluation", f"trace_{stamp}")
    os.makedirs(outdir, exist_ok=True)

    print(f"问题: {args.question}")
    print(f"输出: {outdir}\n")

    print("[1/2] 跑手写版 ...")
    manual = _run_one("manual", args.question, args.max_steps)
    print(f"      {manual['n_llm_calls']} 次调用 / {manual['rounds']} 轮 / "
          f"{manual['n_tool_calls']} 次工具 / {manual['wall_s']}s")

    print("[2/2] 跑 FC 版 ...")
    fc = _run_one("fc", args.question, args.max_steps)
    print(f"      {fc['n_llm_calls']} 次调用 / {fc['rounds']} 轮 / "
          f"{fc['n_tool_calls']} 次工具 / {fc['wall_s']}s\n")

    for name, data in (("manual", manual), ("fc", fc)):
        path = os.path.join(outdir, f"{name}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"写出 {path}")

    report = _md_report(args.question, manual, fc)
    rpath = os.path.join(outdir, "report.md")
    with open(rpath, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"写出 {rpath}\n")

    # 控制台摘要
    print("=" * 72)
    print(f"{'指标':<22}{'手写版':>12}{'FC 版':>12}")
    print("-" * 72)
    for label, key in (("LLM 往返次数", "n_llm_calls"), ("推理轮数", "rounds"),
                       ("工具调用次数", "n_tool_calls"),
                       ("总 prompt tokens", "total_prompt_tokens"),
                       ("总 completion tokens", "total_completion_tokens")):
        print(f"{label:<22}{manual[key]:>12}{fc[key]:>12}")
    print(f"{'端到端耗时 (s)':<20}{manual['wall_s']:>12.1f}{fc['wall_s']:>12.1f}")
    print("=" * 72)
    return outdir


if __name__ == "__main__":
    main()

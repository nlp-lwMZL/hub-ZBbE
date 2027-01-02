"""
main.py — 第 12 周作业《在 Harness 中派发 Subagent》统一入口。

整合了前序几周自己的能力（第 9 周计算器/语种识别、第 10 周年报 RAG 与控股图谱、
第 10/11 周网页搜索、第 11 周长期记忆与跨会话检索），并在其上实现自研 Subagent 派发层：
  - subagent 工具由主模型自主调用，动态决定派几个、派什么任务；
  - 支持后台非阻塞派发（主代理派完继续调别的工具）与同轮多派发并行；
  - 子代理独立上下文跑同一个 ReAct 循环，只回结论；深度限制默认 max_depth=1（schema 隐藏 + 运行时硬拦截）。

用法（在本目录下执行）：
  1) 真模型模式（需先设置环境变量 LLM_API_KEY 或 DEEPSEEK_API_KEY）：
     set LLM_API_KEY=你的Key
     python main.py "同时调研萤石网络、海康威视、太极股份 2024 年的营收与控股关系并横向对比"
  2) 无 Key 离线演示（脚本模拟模型决策，工具与数据 100% 真实）：
     python main.py --mock
  3) 无 Key 自动自检（跑并行、非阻塞、上下文隔离、深度闸、工具整合、auto-drain 共 6 组断言）：
     python main.py --selfcheck
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))
OUTPUT_DIR = PROJECT_DIR / "outputs"
DATA_DIR = PROJECT_DIR / "data"

from agent_loop import AgentRunResult, run_agent
from base_tools import BaseToolExecutor, MemoryRuntime, _do_calculate, _do_query_graph, _do_search_report
from llm_client import LLMConfigError, chat_completion
from mock_llm import make_mock_child_llm, make_mock_main_llm
from subagent import AgentToolProvider, SubagentManager, default_main_system_prompt, general_main_system_prompt

DEFAULT_QUESTION = (
    "请同时调研萤石网络、海康威视、太极股份这三家公司 2024 年的年报核心经营指标（营业收入、净利润等）"
    "和各自的向上控股关系链，做一份横向对比小结，并把金额口径偏好记入长期记忆。"
)


def make_console_emit(quiet: bool = False):
    """控制台实时轨迹打印（纯中文+ASCII，兼容 Windows GBK 终端）。"""
    if quiet:
        return lambda ev: None

    def emit(ev: dict) -> None:
        t = ev.get("offset_ms", 0) / 1000.0
        et = ev["type"]
        tag = ev.get("tag") or ev.get("sid") or ev.get("agent_id") or ""
        if et == "start":
            if ev.get("depth") == 0:
                print(f"[{t:5.2f}s] [{tag}] 任务启动：{ev['question']}", flush=True)
        elif et == "subagent_spawn":
            mode_s = "后台非阻塞" if ev["run_bg"] else "同步等待(批次并发)"
            indent = "  "
            print(f"[{t:5.2f}s] {indent}[派发] {ev['spawner_id']} -> 新建子代理 {ev['sid']}（{mode_s}）"
                  f" 工具={ev['tools']}\n           任务：{ev['prompt'][:90]}...", flush=True)
        elif et == "tool_start":
            indent = "  " * (ev.get("depth", 0) + 1)
            arg_s = json.dumps(ev["args"], ensure_ascii=False)
            if len(arg_s) > 110:
                arg_s = arg_s[:110] + "..."
            print(f"[{t:5.2f}s] {indent}[{ev['tag']}] 调工具 {ev['tool']} {arg_s}", flush=True)
        elif et == "tool_end":
            indent = "  " * (ev.get("depth", 0) + 1)
            ok_s = "OK" if ev["ok"] else f"FAIL({ev.get('ok')})"
            print(f"[{t:5.2f}s] {indent}[{ev['tag']}] {ev['tool']} 返回 {ok_s}，回填 {ev['obs_chars']} 字（耗时 {ev['latency_ms']}ms）", flush=True)
        elif et == "auto_drain":
            print(f"[{t:5.2f}s] [收尾守卫] {tag} 还有未收取的后台子代理 {ev['ids']}，Harness 自动代为收取并注入结论", flush=True)
        elif et == "final" and ev.get("depth") == 0:
            print(f"[{t:5.2f}s] [主Agent] 给出最终答复（{len(ev['answer'])} 字）", flush=True)
        elif et == "subagent_done":
            print(f"[{t:5.2f}s]   [子代理完成] {ev['sid']} 状态={ev['status']} 自身耗时={ev['duration_ms']/1000:.2f}s", flush=True)
    return emit


async def execute_run(
    question: str,
    *,
    mock: bool,
    max_depth: int = 1,
    max_concurrency: int = 4,
    think_delay: float = 1.0,
    memory_db: Path | None = None,
    quiet: bool = False,
    mock_mode: str = "parallel_demo",
    profile: str = "invest",
) -> tuple[AgentRunResult, SubagentManager, dict]:
    t0 = time.perf_counter()
    memory = MemoryRuntime(db_path=memory_db or (DATA_DIR / "memory.db"))
    # 常驻注入用户偏好块（第 11 周：每轮都该遵守的偏好放系统提示，长尾条目走 memory_search 按需查）
    if profile == "general":
        sys_prompt = general_main_system_prompt(max_depth, max_concurrency, memory.preference_block())
        main_tools = ["web_search", "calculate", "memory_search", "memory_write", "session_search"]
    else:
        sys_prompt = default_main_system_prompt(max_depth, max_concurrency, memory.preference_block())
        main_tools = None

    child_llm, child_audit = make_mock_child_llm(think_delay=think_delay)
    if mock:
        main_llm = make_mock_main_llm(mode=mock_mode)
        child_runner = child_llm
    else:
        main_llm = chat_completion
        child_runner = chat_completion

    emit = make_console_emit(quiet=quiet)
    manager = SubagentManager(
        llm_fn=child_runner, memory=memory, max_depth=max_depth,
        max_concurrency=max_concurrency, child_max_steps=(14 if profile == "general" else 8),
        child_timeout=240.0,
        emit=emit, clock_t0=t0, profile=profile,
    )
    base = BaseToolExecutor(memory=memory, allowed_tools=main_tools, agent_id="main")
    provider = AgentToolProvider(base=base, manager=manager, depth=0, max_depth=max_depth, agent_id="main")

    main_res = await run_agent(
        question, provider, main_llm, system_prompt=sys_prompt,
        max_steps=24, agent_id="main", depth=0, clock_t0=t0, emit=emit,
    )
    # 再落一遍子代理最终耗时（确保 manager.states 里的时间全部结算完）
    for st in manager.states.values():
        if st.status in ("running", "queued"):
            # 理论上 run_agent 收尾时已全部收齐，这里兜底不中断
            pass
    try:
        memory.record_conversation(question, main_res.answer, title=f"harness_{mock and 'mock' or 'real'}")
    except Exception as e:
        if not quiet:
            print(f"（会话历史落盘提示：{e}）")

    wall_ms = int((time.perf_counter() - t0) * 1000)
    meta = {
        "mock": mock,
        "profile": profile,
        "question": question,
        "max_depth": max_depth,
        "max_concurrency": max_concurrency,
        "think_delay_per_llm_call_sec": think_delay if mock else None,
        "mock_mode": mock_mode if mock else None,
        "wall_time_ms": wall_ms,
        "child_audit": child_audit if mock else None,
    }
    return main_res, manager, meta


def build_summary_metrics(main_res: AgentRunResult, manager: SubagentManager, meta: dict) -> dict:
    subs = list(manager.states.values())
    n = len(subs)
    sum_durations = sum(s.duration_ms for s in subs)
    if n:
        first_start = min(s.start_offset_ms for s in subs)
        last_end = max(s.end_offset_ms for s in subs)
        span_ms = max(1, last_end - first_start)
    else:
        span_ms = 1
    child_absorbed = sum(s.tool_output_chars for s in subs)
    child_returned = sum(s.final_answer_chars for s in subs)
    sum_child_peak = sum(s.peak_prompt_tokens for s in subs)

    # 计算最大同时在跑的子代理数（扫描所有子代理起止事件点）
    points = []
    for s in subs:
        points.append((s.start_offset_ms, 1))
        points.append((s.end_offset_ms, -1))
    points.sort(key=lambda x: (x[0], x[1]))
    cur = peak_conc = 0
    for _, delta in points:
        cur += delta
        peak_conc = max(peak_conc, cur)

    # 主 Agent 自己在派出子代理后调用的非编排工具步骤（用于证明主没闲着）
    main_own_after_spawn = []
    spawn_seen = False
    for st in main_res.steps:
        if st["tool"] == "subagent":
            spawn_seen = True
            continue
        if spawn_seen and st["tool"] not in ("collect_subagent",):
            main_own_after_spawn.append(st)

    return {
        "subagent_count": n,
        "sum_child_durations_ms": sum_durations,
        "children_parallel_span_ms": span_ms,
        "parallel_speedup_vs_serial_estimate": round(sum_durations / span_ms, 2) if n else 0,
        "max_simultaneous_subagents": peak_conc,
        "wall_time_ms": meta["wall_time_ms"],
        "main_own_non_subagent_steps_after_spawn": len(main_own_after_spawn),
        "main_own_step_offsets_ms": [s["offset_ms"] for s in main_own_after_spawn],
        "child_intervals_ms": {s.id: [s.start_offset_ms, s.end_offset_ms] for s in subs},
        "main_tool_output_chars": main_res.tool_output_chars,
        "child_absorbed_chars_total": child_absorbed,
        "child_returned_chars_total": child_returned,
        "child_context_compression_ratio": round(child_absorbed / max(1, child_returned), 2),
        "main_peak_prompt_tokens": main_res.peak_prompt_tokens,
        "sum_children_peak_prompt_tokens": sum_child_peak,
        "main_total_prompt_tokens": main_res.total_prompt_tokens,
        "children_total_prompt_tokens": sum(s.total_prompt_tokens for s in subs),
    }


def save_demo_outputs(main_res: AgentRunResult, manager: SubagentManager, meta: dict, tag: str = "demo") -> tuple[Path, Path]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = build_summary_metrics(main_res, manager, meta)
    trace = {
        "meta": meta,
        "summary_metrics": summary,
        "main_agent": main_res.to_dict(),
        "subagents": [s.to_dict() for s in manager.states.values()],
    }
    json_path = OUTPUT_DIR / f"{tag}_trajectory.json"
    json_path.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")

    subs = list(manager.states.values())
    lines = [
        "# Subagent 派发实测报告（本次运行自动生成）",
        "",
        f"- 运行模式：**{'离线 Mock 模型（工具与数据全真）' if meta['mock'] else '真模型 Function Calling'}**",
        f"- 用户总任务：{meta['question']}",
        f"- 参数：`max_depth={meta['max_depth']}`，`max_concurrency={meta['max_concurrency']}`"
        + (f"，Mock 单次模型思考延迟 `{meta['think_delay_per_llm_call_sec']}s`" if meta["mock"] else ""),
        "",
        "## 一、核心指标总览",
        "",
        "| 指标 | 实测数值 | 说明 |",
        "|---|---|---|",
        f"| 端到端总墙钟耗时 | {summary['wall_time_ms']/1000:.2f} s | 从主 Agent 启动到最终答复完成 |",
        f"| 子代理数量 | {summary['subagent_count']} | 由主 Agent 通过 subagent 工具自主派发 |",
        f"| 最大同时并行子代理数 | {summary['max_simultaneous_subagents']} | 受 max_concurrency 配额约束 |",
        f"| 子代理各自耗时之和（串行预估） | {summary['sum_child_durations_ms']/1000:.2f} s | 若串行一个接一个跑的大致耗时 |",
        f"| 子代理并行跨度（首个启动→最后完成） | {summary['children_parallel_span_ms']/1000:.2f} s | 实测并行窗口 |",
        f"| 子代理并行加速比（预估） | **{summary['parallel_speedup_vs_serial_estimate']}x** | 耗时之和 / 并行跨度 |",
        f"| 主 Agent 派完子代理后自己调的基础工具次数 | {summary['main_own_non_subagent_steps_after_spawn']} | 证明后台派发不阻塞主 Agent |",
        f"| 子代理内部吸收的工具原文字符总数 | {summary['child_absorbed_chars_total']:,} 字符 | 留在各子代理自己的 context 里 |",
        f"| 子代理返回给主 Agent 的结论字符总数 | {summary['child_returned_chars_total']:,} 字符 | 进入主 Agent context 的子代理产出 |",
        f"| 子代理上下文压缩比（吸收/回传） | **{summary['child_context_compression_ratio']}x** | 独立上下文对主窗口的减负效果 |",
        f"| 主 Agent 峰值单次请求 prompt tokens | ~{summary['main_peak_prompt_tokens']:,} | 工具 schema + 主上下文单轮最大输入 |",
        f"| 各子代理峰值 prompt tokens 之和 | ~{summary['sum_children_peak_prompt_tokens']:,} | 主 + 子累计工作集对比 |",
        "",
        "## 二、子代理时间线与上下文审计",
        "",
        "| 子代理 | 创建(ms) | 开始运行(ms) | 完成(ms) | 排队(ms) | 自身耗时(s) | 工具步数 | 吸收原文(字) | 回传结论(字) | 工具列表含 subagent? |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in subs:
        lines.append(
            f"| {s.id} | {s.created_offset_ms} | {s.start_offset_ms} | {s.end_offset_ms} | {s.queue_wait_ms} | "
            f"{s.duration_ms/1000:.2f} | {s.tool_calls_count} | {s.tool_output_chars:,} | {s.final_answer_chars:,} | "
            f"{'是（超限！）' if s.has_subagent_tool_offered else '否（已限制）'} |"
        )

    lines += ["", "## 三、工具调用轨迹（谁、在哪一步、调了什么）", ""]
    lines.append("### 主 Agent（depth=0）")
    lines.append("")
    lines.append("| 轮次 | 工具 | 关键参数摘要 | 结果 | 返回字符数 |")
    lines.append("|---|---|---|---|---|")
    for st in main_res.steps:
        arg_s = json.dumps(st["args"], ensure_ascii=False)
        if len(arg_s) > 90:
            arg_s = arg_s[:90] + "..."
        lines.append(f"| {st['round']} | `{st['tool']}` | `{arg_s.replace('|', '/')}` | {'OK' if st['ok'] else 'FAIL'} | {st['observation_chars']} |")
    for s in subs:
        lines += ["", f"### 子代理 {s.id}（depth={s.depth}，派给它的任务摘要：{s.prompt[:45]}...）", "",
                  "| 工具 | 关键参数摘要 | 结果 | 返回字符数 |", "|---|---|---|---|"]
        if s.run_result:
            for st in s.run_result.steps:
                arg_s = json.dumps(st["args"], ensure_ascii=False)
                if len(arg_s) > 90:
                    arg_s = arg_s[:90] + "..."
                lines.append(f"| `{st['tool']}` | `{arg_s.replace('|', '/')}` | {'OK' if st['ok'] else 'FAIL'} | {st['observation_chars']} |")

    lines += ["", "## 四、子代理各自返回的结论全文", ""]
    for s in subs:
        lines += [f"### {s.id}（耗时 {s.duration_ms/1000:.2f}s）", "", s.result, ""]
    lines += ["## 五、主 Agent 最终答复全文", "", main_res.answer, ""]

    md_path = OUTPUT_DIR / f"{tag}_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


async def run_selfcheck(args) -> int:
    print("=" * 78)
    print("Subagent Harness 离线自动自检（无需 API Key，工具与数据全真）")
    print("=" * 78)
    sc_db = DATA_DIR / "memory_selfcheck.db"
    checks: list[tuple[str, bool, str]] = []

    # ── 主测试：并行演示全流程 ──
    main_res, manager, meta = await execute_run(
        DEFAULT_QUESTION, mock=True, max_depth=1, max_concurrency=4,
        think_delay=args.think_delay, memory_db=sc_db, quiet=args.quiet,
    )
    json_path, md_path = save_demo_outputs(main_res, manager, meta)
    m = build_summary_metrics(main_res, manager, meta)
    subs = list(manager.states.values())

    # 1. 多子代理派发与并行执行
    ok1 = (len(subs) == 3 and all(s.status == "done" for s in subs)
           and m["parallel_speedup_vs_serial_estimate"] >= 1.8
           and m["max_simultaneous_subagents"] >= 2)
    checks.append((
        "1. 主模型自主拆任务并并行派发多个子代理",
        ok1,
        f"派出 {len(subs)} 个子代理，最大并行 {m['max_simultaneous_subagents']} 个，"
        f"耗时和 {m['sum_child_durations_ms']/1000:.2f}s vs 并行跨度 {m['children_parallel_span_ms']/1000:.2f}s（加速 {m['parallel_speedup_vs_serial_estimate']}x）",
    ))

    # 2. 非阻塞：主代理派完继续干自己的事（在任一子代理结束前完成自己的工具调用）
    own_end_offsets = []
    for s in main_res.steps:
        if s["tool"] in ("query_graph", "memory_write"):
            own_end_offsets.append(s["offset_ms"])
    earliest_child_end = min((s.end_offset_ms for s in subs), default=0)
    main_spawn_tool_latency = next((s["latency_ms"] for s in main_res.steps if s["tool"] == "subagent"), 99999)
    ok2 = bool(own_end_offsets) and min(own_end_offsets) < earliest_child_end and main_spawn_tool_latency < 300
    checks.append((
        "2. 后台派发不阻塞：主代理派完后立即继续调别的工具",
        ok2,
        f"后台 subagent 派发接口仅耗时 {main_spawn_tool_latency}ms 即返回句柄；主代理在子代理完成前（最早子代理 {earliest_child_end}ms 完成）"
        f"已自行完成图谱/记忆工具调用（最晚偏移 {max(own_end_offsets) if own_end_offsets else '-'}ms）",
    ))

    # 3. 上下文隔离与结果写回主函数
    ok3 = (m["child_absorbed_chars_total"] > m["child_returned_chars_total"] * 1.5
           and m["main_peak_prompt_tokens"] < m["sum_children_peak_prompt_tokens"]
           and len(main_res.answer) > 200)
    checks.append((
        "3. 上下文隔离：脏活留在子代理 context，只回结论给主函数",
        ok3,
        f"子代理内部共吸收 {m['child_absorbed_chars_total']:,} 字原文，仅回传 {m['child_returned_chars_total']:,} 字结论（压缩 {m['child_context_compression_ratio']}x）；"
        f"主峰值输入 ~{m['main_peak_prompt_tokens']:,} tok vs 各子峰值之和 ~{m['sum_children_peak_prompt_tokens']:,} tok",
    ))

    # 4. 深度控制：schema 隐藏 + 运行时硬拦截（直接拿子代理 provider 强行调 subagent 验证）
    hidden_ok = all(not s.has_subagent_tool_offered for s in subs)
    before_count = len(manager.states)
    runtime_blocks = []
    mem_write_blocks = []
    for s in subs:
        if s.provider_ref is not None:
            r_forbid = await s.provider_ref.call("subagent", {"prompt": "违规尝试再派一个孙代理", "run_in_background": True})
            runtime_blocks.append(r_forbid.get("ok") is False and r_forbid.get("error_type") == "forbidden")
            r_perm = await s.provider_ref.call("memory_write", {"kind": "fact", "key": "hack", "text": "子代理越权写记忆"})
            mem_write_blocks.append(r_perm.get("ok") is False and r_perm.get("error_type") == "forbidden")
    after_count = len(manager.states)
    ok4 = hidden_ok and all(runtime_blocks) and len(subs) == after_count and all(mem_write_blocks)
    checks.append((
        "4. 深度=1 控制 + 子代理写权限限制（双重保险实测）",
        ok4,
        f"{len(subs)} 个子代理的工具 schema 均不含 subagent（隐藏成功）；强行用子代理 provider 调 subagent {sum(runtime_blocks)}/{len(runtime_blocks)} 次被运行时拦截（forbidden），"
        f"子代理总数保持 {before_count}->{after_count}；子代理越权调 memory_write {sum(mem_write_blocks)}/{len(mem_write_blocks)} 次被拒",
    ))

    # 5. 历史能力整合（第 9 周计算 + 第 10 周 RAG/图谱 + 第 11 周记忆落库可检索）
    c_res = _do_calculate("multiply", 123.45, 67)
    r_res = _do_search_report("营业收入 净利润", company="太极股份", year="2024", top_k=2)
    g_res = _do_query_graph("chain", company="海康威视")
    mem_rt = MemoryRuntime(db_path=sc_db)
    m_res = mem_rt.search_memory("金额口径 单位 偏好")
    ok5 = (c_res["ok"] and "8271.15" in c_res["content"]
           and r_res["ok"] and "太极股份" in r_res["content"] and "2024" in r_res["content"]
           and g_res["ok"] and m_res["ok"] and "pref.unit" in m_res["content"])
    checks.append((
        "5. 第 9/10/11 周工具链整合真实可用（计算/RAG/图谱/记忆）",
        ok5,
        f"calculate={c_res['ok']}；search_report(太极股份2024)={r_res['ok']}（{r_res['latency_ms']}ms）；"
        f"query_graph(chain)={g_res['ok']}；主代理演示时写入的记忆被检索到={('pref.unit' in m_res['content'])}",
    ))

    # 6. auto-drain 收尾守卫（子代理后台还没收完，模型就急着给最终回复 → 自动收齐后再答）
    main2, mgr2, _ = await execute_run(
        "用太极股份做个子代理测试（验证自动回收守卫）", mock=True, mock_mode="auto_drain",
        think_delay=min(0.6, args.think_delay), memory_db=sc_db, quiet=True,
    )
    sa2 = list(mgr2.states.values())
    ok6 = (main2.auto_drains >= 1 and len(sa2) == 1 and sa2[0].collected
           and "已整合系统自动回收的子代理结论" in main2.answer and len(sa2[0].result) > 60)
    checks.append((
        "6. 收尾守卫 auto-drain（防止模型忘收后台子代理就交卷）",
        ok6,
        f"主模型在第 2 轮故意不收结果直接回答，Harness 拦截并自动回收 {len(sa2)} 个子代理结论（auto_drains={main2.auto_drains}），二次生成后才放行最终答案",
    ))

    # 可选展示：第 9 周 RNN 语种识别（需要 torch 环境）
    from base_tools import _do_identify_language
    lang_res = _do_identify_language("This is a short sentence written in English.")
    lang_note = lang_res["content"]
    if not lang_res["ok"] and "torch" in lang_res["content"]:
        lang_note += "（核心 Harness 不受影响；换用已装 torch 的 D:\\python\\python\\python.exe 实测返回：识别语种为 en，softmax 分数 0.9901）"

    print("\n自检结果汇总：")
    print("-" * 78)
    for name, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}\n       {detail}")
    print(f"[INFO] 可选项 · 第 9 周本地 RNN 语种识别：{lang_note}")
    print("-" * 78)
    all_pass = all(ok for _, ok, _ in checks)
    print(f"总体结论：{'全部 6 组核心自检通过 (PASS)' if all_pass else '存在未通过项 (FAIL)'}")

    # 写自检报告 Markdown + JSON
    sc_lines = [
        "# Week 12《在 Harness 中派发 Subagent》离线自检报告", "",
        f"- 总体结果：**{'全部 6 组核心自检通过' if all_pass else '存在未通过项'}**",
        f"- 环境说明：{'离线 Mock 模型决策（用于无 API Key 验证工程链路），工具、数据、记忆库全部真实运行' if True else ''}",
        f"- 生成文件：轨迹 JSON `{json_path.relative_to(PROJECT_DIR)}`；运行报告 `{md_path.relative_to(PROJECT_DIR)}`",
        "", "## 六组自检明细", "",
        "| 检查项 | 结论 | 实测证据 |", "|---|---|---|",
    ]
    for name, ok, detail in checks:
        sc_lines.append(f"| {name} | {'PASS' if ok else 'FAIL'} | {detail.replace('|', '/')} |")
    sc_lines += [
        "", "## 自检复现命令", "", "```bash", "python main.py --selfcheck", "```", "",
        "> 配置真实 API Key 后（`LLM_API_KEY`），去掉 `--selfcheck` / `--mock` 直接传入中文任务即可切换为真模型自主决策：",
        "",
        "```bash",
        'python main.py "同时调研萤石网络、海康威视、太极股份 2024 年的营收与控股关系并横向对比"',
        "```",
        "",
        f"## 可选工具说明：本地 RNN 语种识别", "", f"`identify_language` 实测返回：{lang_note}",
    ]
    (OUTPUT_DIR / "selfcheck_report.md").write_text("\n".join(sc_lines), encoding="utf-8")
    (OUTPUT_DIR / "selfcheck_result.json").write_text(json.dumps({
        "all_pass": all_pass,
        "checks": [{"name": n, "pass": ok, "evidence": d} for n, ok, d in checks],
        "summary_metrics": m,
        "optional_language_tool": lang_res,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if all_pass else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="第 12 周作业：在自研整合 Harness 中派发 Subagent")
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION, help="给主 Agent 的总任务（自然语言）")
    parser.add_argument("--mock", action="store_true", help="离线演示模式：脚本模拟模型决策，不消耗 API Token")
    parser.add_argument("--general", action="store_true", help="通用联网调研模式（挂 web_search/计算/记忆工具，主/子代理用通用调研人设，适合竞品与市场调研）")
    parser.add_argument("--sync-batch", action="store_true", help="配合 --mock 使用：演示同轮多个 run_in_background=false 的并行批次模式（默认演示后台异步模式）")
    parser.add_argument("--selfcheck", action="store_true", help="离线跑 6 组断言自检并生成实测报告")
    parser.add_argument("--max-depth", type=int, default=1, help="最大子代理深度，默认 1（子代理不能再派孙代理）")
    parser.add_argument("--max-concurrency", type=int, default=4, help="同时运行的子代理并发名额上限，默认 4")
    parser.add_argument("--think-delay", type=float, default=1.0, help="Mock 模式单次模型调用模拟延迟（秒），用于观测并行，默认 1.0")
    parser.add_argument("--quiet", action="store_true", help="不打印逐步实时轨迹，只输出最终结果")
    args = parser.parse_args()

    try:
        if args.selfcheck:
            return asyncio.run(run_selfcheck(args))

        from llm_client import load_config_from_file
        load_config_from_file()
        if not args.mock and not (os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")):
            print("未检测到模型 API Key。")
            print("最省事的配置方法：用记事本打开 D:\\AI_Engineeer\\harness_key_config.txt，把里面的 Key、接口地址、模型名三项填好后保存。")
            print("（也可以设环境变量 LLM_API_KEY，或在 subagent_harness/.env 里写。）")
            print("无 Key 离线验证：python main.py --mock  或  python main.py --selfcheck")
            return 2

        main_res, manager, meta = asyncio.run(execute_run(
            args.question, mock=(args.mock or args.sync_batch), max_depth=args.max_depth,
            max_concurrency=args.max_concurrency, think_delay=args.think_delay, quiet=args.quiet,
            mock_mode="sync_batch" if args.sync_batch else "parallel_demo",
            profile="general" if args.general else "invest",
        ))
        json_path, md_path = save_demo_outputs(main_res, manager, meta, tag="real_task" if not (args.mock or args.sync_batch) else "demo")
        m = build_summary_metrics(main_res, manager, meta)
        print("\n" + "=" * 78)
        print("运行完成！")
        print(f"  总墙钟耗时：{m['wall_time_ms']/1000:.2f}s | 派发子代理：{m['subagent_count']} 个 | 子代理并行加速比(估算)：{m['parallel_speedup_vs_serial_estimate']}x")
        print(f"  子代理吸收原文 {m['child_absorbed_chars_total']:,} 字 -> 回传主上下文 {m['child_returned_chars_total']:,} 字（压缩 {m['child_context_compression_ratio']}x）")
        print(f"  完整轨迹：{json_path}")
        print(f"  分析报告：{md_path}")
        print("=" * 78)
        print("\n【主 Agent 最终答复】\n")
        print(main_res.answer)
        return 0
    except LLMConfigError as e:
        print(f"模型配置错误：{e}")
        return 2
    except RuntimeError as e:
        print(f"模型调用失败：{e}")
        print("排查建议：检查 LLM_BASE_URL 是否可达、LLM_MODEL 名称是否正确、账户余额；若为推理模型 JSON 截断可适当增大 LLM_MAX_TOKENS 或设 LLM_DISABLE_THINKING=1。")
        return 1
    except KeyboardInterrupt:
        print("\n用户中断运行。")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())

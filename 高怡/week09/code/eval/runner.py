"""评测执行器（runner）。

职责单一：跑 Agent → 拿 trajectory → 交 judge_case 判分。
判分细节、case schema、trajectory schema 全在 judge/rule_judge.py 里定义。

Mock 机制：case 里可以声明 mock_scenario，runner 跑前注入到 mock_injector，
registry.run_with_envelope 检测到有 mock 就直接走信封返回，不走真实 impl.run。
保证 L3 失败场景可复现——今天空明天不空的 AKShare 会让同一道题过/不过漂移。
"""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

from eval.judge.rule_judge import judge_case
from tools.registry import get_registry


def run_case(
    case: dict[str, Any],
    agent_kwargs: dict[str, Any],
) -> dict[str, Any]:
    """跑单条 case → 返回 Agent 运行结果 + judge_case 判分结果。

    职责分层：
      - 本函数：跑 Agent、解析轨迹成 trajectory dict、注入 mock、清除 mock
      - judge_case(case, trajectory)：纯规则判分（不 import Agent）
    """
    from harness.agent import Agent
    from tools import mock_injector  # 全局 mock 注入器

    case_id = case["id"]
    level = case["level"]
    query = case["query"]

    # --------- 1. 注入 mock ---------
    mock_scenario = case.get("mock_scenario")
    mock_tool = case.get("mock_tool")
    if mock_scenario:
        mock_injector.set_for_case(mock_scenario, mock_tool)

    try:
        # --------- 2. 跑 Agent，轨迹写到临时 JSONL ---------
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonl", delete=False, encoding="utf-8"
        ) as f:
            trace_path = f.name

        kwargs = dict(agent_kwargs)
        kwargs["trace_output"] = trace_path
        kwargs["trace_echo"] = False

        t0 = time.perf_counter()
        try:
            agent = Agent(**kwargs)
            final_answer = agent.run(query)
        except Exception as e:
            final_answer = f"[Agent 执行异常] {type(e).__name__}: {e}"
        elapsed_s = round(time.perf_counter() - t0, 3)

        # --------- 3. 解析轨迹成 trajectory dict ---------
        trajectory = _parse_trace(trace_path)

        # --------- 4. judge_case 判分 ---------
        judge_result = judge_case(case, trajectory)

        return {
            # runner 层自己的信息
            "case_id": case_id,
            "level": level,
            "query": query,
            "trace_path": trace_path,
            "wall_time_seconds": elapsed_s,
            "final_answer": final_answer,
            "tool_chain": trajectory["tool_chain"],
            # judge_case 的完整输出
            "judge": judge_result,
        }
    finally:
        # --------- 5. 清除 mock，不污染下一条 ---------
        mock_injector.clear()


# ============================================================================
# 轨迹解析：JSONL → trajectory dict
# ============================================================================

def _parse_trace(trace_path: str | Path) -> dict[str, Any]:
    """把 JSONL 轨迹文件解析成 judge_case 需要的 trajectory dict。

    trajectory schema（judge_case 输入格式）：
      {
        "tool_chain": [
          {"tool": str, "args": dict, "status": "Success"|"Failed"|"Unknown",
           "error_type": str | None, "content": str}
        ],
        "final_answer": str,
      }
    """
    entries: list[dict] = []
    for line in Path(trace_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            entries.append(json.loads(line))

    # tool_call / tool_return 配对
    calls: dict[str, dict] = {}
    returns: dict[str, dict] = {}
    for e in entries:
        if e["type"] == "tool_call":
            calls[e["payload"]["call_id"]] = e["payload"]
        elif e["type"] == "tool_return":
            returns[e["payload"]["call_id"]] = e["payload"]

    chain = []
    for call_id, call in calls.items():
        ret = returns.get(call_id, {})
        chain.append({
            "tool": call["name"],
            "args": call["args"],
            "status": ret.get("status", "Unknown"),
            "error_type": ret.get("error_type"),
            "content": ret.get("content", ""),
        })
    chain.sort(key=lambda c: c.get("_step", 0))  # 按注册顺序

    # final answer
    final_answer = ""
    finals = [e for e in entries if e["type"] == "final"]
    if finals:
        final_answer = finals[-1]["payload"].get("answer", "") or ""
    else:
        exhausted = [e for e in entries
                     if e["type"] == "error" and e["payload"].get("type") == "max_steps_exceeded"]
        if exhausted:
            final_answer = exhausted[-1]["payload"].get("answer", "") or ""

    return {"tool_chain": chain, "final_answer": final_answer}

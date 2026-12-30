"""评测执行器（runner）。

职责单一：跑 Agent → 拿 trajectory → 交 judge_case 判分。
判分细节、case schema、trajectory schema 全在 judge/rule_judge.py 里定义。

Mock 机制：case 里可以声明 mock_scenario，runner 跑前注入到 mock_injector，
registry.run_with_envelope 检测到有 mock 就直接走信封返回，不走真实 impl.run。
保证 L3 失败场景可复现——今天空明天不空的 AKShare 会让同一道题过/不过漂移。
"""
from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

from eval.judge.rule_judge import judge_case
from eval.trace import parse_trace, parse_trace_bundle
from subagent import trace_meta


def run_case(
    case: dict[str, Any],
    agent_kwargs: dict[str, Any],
) -> dict[str, Any]:
    """跑单条 case → 返回 Agent 运行结果 + judge_case 判分结果。

    职责分层：
      - 本函数：跑 Agent、解析轨迹成 trajectory dict、注入 mock、清除 mock
      - judge_case(case, trajectory)：纯规则判分（不 import Agent）
    """
    from harness.agents import FundAgent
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
        # --------- 2. 跑 Agent，轨迹写到统一会话目录 ---------
        session_id = trace_meta.safe_name(
            f"eval-run-{case_id}-{uuid.uuid4().hex[:8]}"
        )
        trace_path = trace_meta.main_trace_path(session_id, create_parent=True)

        kwargs = dict(agent_kwargs)
        kwargs.setdefault("user_id", "eval")
        kwargs["session_id"] = session_id
        kwargs["trace_output"] = str(trace_path)
        kwargs["trace_echo"] = False

        from subagent.headless import run_with_subagents

        t0 = time.perf_counter()
        try:
            agent = FundAgent(**kwargs)
            final_answer = run_with_subagents(agent, query)
            agent.close()
        except Exception as e:
            final_answer = f"[Agent 执行异常] {type(e).__name__}: {e}"
        elapsed_s = round(time.perf_counter() - t0, 3)

        # --------- 3. 解析轨迹成 trajectory dict（含子 trace bundle） ---------
        trajectory = _parse_trace(trace_path)
        bundle = parse_trace_bundle(trace_path)

        # --------- 4. judge_case 判分 ---------
        judge_result = judge_case(case, trajectory)

        return {
            # runner 层自己的信息
            "case_id": case_id,
            "level": level,
            "query": query,
            "session_id": session_id,
            "trace_path": str(trace_path),
            "wall_time_seconds": elapsed_s,
            "final_answer": final_answer,
            "tool_chain": trajectory["tool_chain"],
            "subagents": bundle.get("subagents", []),
            # judge_case 的完整输出
            "judge": judge_result,
        }
    finally:
        # --------- 5. 清除 mock，不污染下一条 ---------
        mock_injector.clear()


# ============================================================================
# 轨迹解析：统一走 eval/trace.py
# ============================================================================

def _parse_trace(trace_path: str | Path) -> dict[str, Any]:
    """把 trace 文件解析成 judge_case 需要的 trajectory dict。

    trajectory schema（judge_case 输入格式）：
      {
        "tool_chain": [
          {"tool": str, "args": dict, "status": "Success"|"Failed"|"Unknown",
           "error_type": str | None, "content": str}
        ],
        "final_answer": str,
      }

    解析本身在 eval/trace.py::parse_trace（唯一实现），这里只取子集。
    """
    parsed = parse_trace(trace_path)
    return {"tool_chain": parsed["tool_chain"], "final_answer": parsed["answer_or_error"]}

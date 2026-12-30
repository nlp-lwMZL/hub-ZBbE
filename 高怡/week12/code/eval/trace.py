"""唯一的 trace 解析器：JSONL 轨迹 → 归一化 dict。

为什么单独抽：重构前 `eval/runner.py::_parse_trace` 和
`eval/rag/run_eval.py::parse_trace` 各写了一份，产出的 schema 还不一样
（一个 tool_chain、一个 retrievals），判分器吃到的输入格式没有唯一契约。

现在所有评测都从这里取，字段是两者的并集，谁用哪个取哪个：

    {
      "answer":        str,          # type=final 的答案（原样，最后一次生效）
      "answer_or_error": str,        # 没有 final 时退回 max_steps_exceeded 的答案
      "system_prompt": str,
      "tool_chain":    [{"tool","args","status","error_type","content"}],
      "tool_calls":    [{"step","name","args"}],
      "retrievals":    [payload, ...],   # type=retrieval，含未截断的检索明细
      "errors":        [payload, ...],
      "missing":       bool,         # trace 文件不存在
    }

约定：解析只做搬运，不做任何加工（不截断、不排序、不丢空）。
tool_chain 的顺序 = tool_call 在文件里首次出现的顺序。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

TRACE_MISSING = "trace 缺失"


def parse_trace(path: str | Path) -> dict[str, Any]:
    """解析一个 trace 文件。文件不存在不抛异常，返回 missing=True 的空结果。"""
    p = Path(path)
    result: dict[str, Any] = {
        "answer": "",
        "answer_or_error": "",
        "system_prompt": "",
        "tool_chain": [],
        "tool_calls": [],
        "retrievals": [],
        "errors": [],
        "subagent_events": [],
        "subagent_rejected": [],
        "summary_tool_calls": [],
        "final_elapsed_ms": 0.0,
        "trace_metadata": {},
        "runs": [],
        "memory_summary": {},
        "session_summary": {},
        "system_tools": [],
        "missing": False,
    }
    if not p.exists():
        result["missing"] = True
        result["errors"] = [{"type": "trace_missing", "note": TRACE_MISSING}]
        return result

    calls: dict[str, dict[str, Any]] = {}
    returns: dict[str, dict[str, Any]] = {}
    answer = ""
    # 当前所属运行轮（system 事件带 turn_kind）：用于区分用户轮与汇总轮的工具调用（P7）
    round_turn_kind = "user"
    current_run: dict[str, Any] | None = None

    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue

        etype = entry.get("type")
        payload = entry.get("payload") or {}

        if etype == "system":
            result["system_prompt"] = payload.get("prompt", "")
            result["memory_summary"] = payload.get("memory") or {}
            result["session_summary"] = payload.get("session") or {}
            result["system_tools"] = list(payload.get("tools") or [])
            round_turn_kind = payload.get("turn_kind") or "user"
            # 多轮评测：按 system 事件切分每次 run，保留本轮输入/工具调用/最终答复
            current_run = {
                "turn_kind": round_turn_kind,
                "parent_turn_index": payload.get("parent_turn_index"),
                "system_prompt": result["system_prompt"],
                "memory": result["memory_summary"],
                "session": result["session_summary"],
                "tools": list(result["system_tools"]),
                "user_input": "",
                "tool_calls": [],
                "dispatch_calls": 0,
                "answer": "",
                "status": "",
                "source_task_ids": [],
            }
            result["runs"].append(current_run)
            for key in (
                "session_id", "parent_session_id", "parent_turn_index",
                "agent_id", "agent_role", "depth", "task_id",
                "subagent_session_id", "dispatch_seq",
                "trace_kind", "parent_agent_id", "parent_trace_file",
                "tools",
            ):
                if payload.get(key) is not None:
                    result["trace_metadata"][key] = payload.get(key)
        elif etype == "user":
            if current_run is not None:
                current_run["user_input"] = payload.get("input", "")
        elif etype in ("subagent_dispatch", "subagent_result", "subagent_notification"):
            result["subagent_events"].append({
                "type": etype,
                "step": entry.get("step_id"),
                "payload": payload,
            })
        elif etype == "subagent_rejected":
            # 派发被拒（配额/上下文/嵌套）：R6 配额门禁判分用
            result["subagent_rejected"].append(payload)
        elif etype == "retrieval":
            result["retrievals"].append(payload)
        elif etype == "tool_call":
            call_id = payload.get("call_id")
            if call_id is not None:
                calls[call_id] = payload
            result["tool_calls"].append({
                "step": entry.get("step_id"),
                "name": payload.get("name"),
                "args": payload.get("args"),
            })
            if current_run is not None:
                name = str(payload.get("name") or "")
                current_run["tool_calls"].append(name)
                if name == "subagent":
                    current_run["dispatch_calls"] += 1
            if round_turn_kind == "subagent_result":
                # 汇总轮段的工具调用（P7 工具隔离判分用）
                result["summary_tool_calls"].append(payload.get("name"))
        elif etype == "tool_return":
            call_id = payload.get("call_id")
            if call_id is not None:
                returns[call_id] = payload
        elif etype == "final":
            answer = payload.get("answer", "") or answer
            # 判分用：保留本轮耗时（final 事件的 elapsed_ms 即主/子任务总耗时）
            result["final_elapsed_ms"] = entry.get("elapsed_ms", result.get("final_elapsed_ms", 0.0))
            # 判分用：标记本轮类型（用户轮 user / 汇总轮 subagent_result）
            if payload.get("turn_kind") is not None:
                result["final_turn_kind"] = payload.get("turn_kind")
            if payload.get("source_task_ids"):
                result["final_source_task_ids"] = list(payload.get("source_task_ids"))
            if current_run is not None:
                current_run["answer"] = payload.get("answer", "") or ""
                current_run["status"] = payload.get("status", "") or ""
                current_run["source_task_ids"] = list(payload.get("source_task_ids") or [])
        elif etype == "error":
            result["errors"].append(payload)

    result["tool_chain"] = [
        {
            "tool": call.get("name"),
            "args": call.get("args"),
            "status": (returns.get(call_id) or {}).get("status", "Unknown"),
            "error_type": (returns.get(call_id) or {}).get("error_type"),
            "content": (returns.get(call_id) or {}).get("content", ""),
        }
        for call_id, call in calls.items()
    ]
    result["answer"] = answer

    fallback = answer
    if not fallback:
        for err in result["errors"]:
            if err.get("type") == "max_steps_exceeded":
                fallback = err.get("answer", "") or fallback
    result["answer_or_error"] = fallback
    return result


def parse_trace_bundle(path: str | Path) -> dict[str, Any]:
    """读取一条主 trace 及其会话目录下全部子 trace（只读，不依赖 Agent/UI）。

    返回：
      {
        "main": parse_trace(main),
        "subagents": [parse_trace(sub) + task_id/subagent_session_id/parent_turn_index/
                      dispatch_seq + status],
        "by_task": {task_id: subagent_entry},
        "rounds": [{parent_turn_index, tasks: [...]}] 按派发轮次分组，
        "answer": main["answer_or_error"],
      }
    """
    main_path = Path(path)
    main = parse_trace(main_path)
    directory = main_path.parent
    subagents: list[dict[str, Any]] = []
    if directory.exists():
        for sub_path in sorted(directory.glob("sub-*.jsonl")):
            parsed = parse_trace(sub_path)
            meta = dict(parsed.get("trace_metadata") or {})
            task_id = meta.get("task_id") or sub_path.stem
            entry = {
                "trace_file": sub_path.name,
                **parsed,
                "task_id": task_id,
                "subagent_session_id": meta.get("subagent_session_id") or sub_path.stem,
                "parent_session_id": meta.get("parent_session_id"),
                "parent_turn_index": meta.get("parent_turn_index"),
                "dispatch_seq": meta.get("dispatch_seq"),
                "status": (
                    "missing" if parsed.get("missing")
                    else ("succeeded" if parsed.get("answer") else "failed")
                ),
            }
            subagents.append(entry)
    subagents.sort(
        key=lambda x: (
            x.get("parent_turn_index") if isinstance(x.get("parent_turn_index"), int) else 1_000_000,
            x.get("dispatch_seq") if isinstance(x.get("dispatch_seq"), int) else 1_000_000,
            x.get("task_id") or "",
        )
    )
    by_task = {s["task_id"]: s for s in subagents}
    rounds_map: dict[Any, list[dict[str, Any]]] = {}
    for sub in subagents:
        rounds_map.setdefault(sub.get("parent_turn_index"), []).append(sub)
    rounds = []
    for turn in sorted(
        rounds_map,
        key=lambda x: (x is None, x if isinstance(x, int) else 1_000_000),
    ):
        rounds.append({"parent_turn_index": turn, "tasks": rounds_map[turn]})
    return {
        "main": main,
        "subagents": subagents,
        "by_task": by_task,
        "rounds": rounds,
        "answer": main.get("answer_or_error", ""),
    }

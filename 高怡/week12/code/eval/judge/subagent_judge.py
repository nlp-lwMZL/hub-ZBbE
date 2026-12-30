"""子智能体专项评测判分器（纯规则，与 Agent 解耦）。

对应 `output/subagent/subagent-eval-metrics.md` 的 P1-P8 / R1-R6。
输入（全部是数据，不读 Agent 运行时状态）：

    case          data/subagent/cases.json 的单条（含第 4 节标注字段）
    bundle        eval/trace.py::parse_trace_bundle(main_trace_path) 的产物
    db_turns      主会话 session_turns 行（Turn 对象），按 turn_index 升序
    subagent_rows 该 user_id 下 agent_id='fund_subagent' 的 session_turns 行数（R3）

输出：`{"p1": {...}, ..., "r6": {...}}`
每项含 `pass`：True / False / None（None = 该 case 不适用，汇总时跳过）。
"""
from __future__ import annotations

from typing import Any

from eval.judge.rule_judge import groundedness

# 汇总轮禁止出现的工具（与 harness/agent.py 的 exclude 列表同源）
SUMMARY_EXCLUDED_TOOLS = (
    "subagent", "memory_write", "memory_search", "session_search",
)

_TERMINAL_STATUSES = ("succeeded", "failed", "timeout", "cancelled")


# ============================================================================
# 小工具
# ============================================================================

def _main(bundle: dict[str, Any]) -> dict[str, Any]:
    return bundle.get("main") or {}


def _subs(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    return bundle.get("subagents") or []


def _events(main: dict[str, Any], etype: str) -> list[dict[str, Any]]:
    return [
        ev.get("payload") or {}
        for ev in (main.get("subagent_events") or [])
        if ev.get("type") == etype
    ]


def _last_notifications(main: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for p in _events(main, "subagent_notification"):
        tid = p.get("task_id")
        if tid:
            out[str(tid)] = p
    return out


def _task_statuses(main: dict[str, Any], bundle: dict[str, Any]) -> dict[str, str]:
    """task_id -> 终态。通知里的 task_id 最权威（子 trace 缺 metadata 时兜底是文件名）。"""
    notifs = _last_notifications(main)
    if notifs:
        return {
            tid: str(p.get("status") or "unknown")
            for tid, p in notifs.items()
            if p.get("status")
        }
    statuses: dict[str, str] = {}
    for sub in _subs(bundle):
        tid = str(sub.get("task_id") or "")
        if tid:
            statuses[tid] = str(sub.get("status") or "unknown")
    return statuses


def _error_types(sub: dict[str, Any]) -> set[str]:
    out = set()
    for err in sub.get("errors") or []:
        if isinstance(err, dict):
            for k in ("type", "error_type", "stage"):
                v = err.get(k)
                if v:
                    out.add(str(v))
    return out


def _tool_counts(chain: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for c in chain:
        name = str(c.get("tool") or "")
        counts[name] = counts.get(name, 0) + 1
    return counts


# ============================================================================
# 判分入口
# ============================================================================

def judge_subagent_case(
    case: dict[str, Any],
    bundle: dict[str, Any],
    *,
    db_turns: list[Any] | None = None,
    subagent_rows: int | None = None,
    memory_entries: list[Any] | None = None,
) -> dict[str, Any]:
    main = _main(bundle)
    chain = main.get("tool_chain") or []
    subs = _subs(bundle)
    answer = str(main.get("answer_or_error") or "")
    # 多轮 case 的 P4 以最后一轮用户问题为基准；单轮沿用 query
    _turns = [str(q) for q in (case.get("turns") or []) if str(q).strip()]
    question = _turns[-1] if _turns else str(case.get("query") or "")
    runs = main.get("runs") or []

    dispatch_calls = [c for c in chain if c.get("tool") == "subagent"]
    actual_dispatch = len(dispatch_calls)
    should_dispatch = bool(case.get("should_dispatch", False))
    expected_dispatch = int(case.get("expected_dispatch_count") or 0)
    expected_subtasks = case.get("expected_subtasks")
    notifications = _last_notifications(main)
    statuses = _task_statuses(main, bundle)
    # 失败/超时子 trace 可能没有 system metadata，task_id 会被文件名兜底；
    # 按 subagent_session_id 从通知反查真实 task_id，避免同一任务被重复计为坏子任务。
    notif_by_sub = {
        str(p.get("subagent_session_id")): tid
        for tid, p in notifications.items()
        if p.get("subagent_session_id")
    }
    for sub in subs:
        tid = str(sub.get("task_id") or "")
        sid = str(sub.get("subagent_session_id") or "")
        if tid not in notifications and sid in notif_by_sub:
            ntid = notif_by_sub[sid]
            sub["task_id"] = ntid
            parent_turn = (notifications.get(ntid) or {}).get("parent_turn_index")
            if parent_turn is not None:
                sub["parent_turn_index"] = parent_turn

    result: dict[str, Any] = {}

    # ---- P1 派发触发准确率 ----
    p1_issues: list[str] = []
    per_turn_expected = case.get("expected_dispatch_per_turn")
    per_turn_actual: list[int] = []
    if isinstance(per_turn_expected, list):
        user_runs = [r for r in runs if r.get("turn_kind") == "user"]
        per_turn_actual = [int(r.get("dispatch_calls") or 0) for r in user_runs]
        if len(per_turn_actual) != len(per_turn_expected):
            p1_issues.append(
                f"用户轮次数 {len(per_turn_actual)} != 期望 {len(per_turn_expected)}"
            )
        for idx, (act, exp) in enumerate(zip(per_turn_actual, per_turn_expected)):
            exp_i = int(exp)
            if exp_i > 0:
                if not (1 <= act <= exp_i + 1):
                    p1_issues.append(f"第 {idx + 1} 轮派发 {act} 不在 [1,{exp_i + 1}]")
            elif act != 0:
                p1_issues.append(f"第 {idx + 1} 轮不应派发但实际派发 {act}")
    if should_dispatch:
        p1_pass = 1 <= actual_dispatch <= expected_dispatch + 1
    else:
        p1_pass = actual_dispatch == 0
    p1_pass = bool(p1_pass and not p1_issues)
    result["p1"] = {
        "pass": p1_pass,
        "actual_dispatch": actual_dispatch,
        "expected_dispatch": expected_dispatch,
        "should_dispatch": should_dispatch,
        "per_turn_actual": per_turn_actual,
        "per_turn_expected": per_turn_expected,
        "issues": p1_issues,
    }

    # ---- P2 派发任务拆分质量 ----
    count_ok = True if expected_subtasks is None else len(subs) == int(expected_subtasks)
    allowed_failed = int(case.get("expected_failed_subtasks") or 0)
    bad_subs: list[dict[str, Any]] = []
    for sub in subs:
        tid = str(sub.get("task_id") or "")
        n = notifications.get(tid) or {}
        st = statuses.get(tid, "unknown")
        err_types = _error_types(sub)
        envelope_err = str(n.get("envelope_error_type") or "")
        if (
            st != "succeeded"
            or bool(err_types & {"max_steps_exceeded", "empty_type"})
            or envelope_err in ("max_steps_exceeded", "empty_type")
        ):
            bad_subs.append({
                "task_id": tid,
                "status": st,
                "errors": sorted(err_types),
                "envelope_error_type": envelope_err or None,
            })
    too_many = expected_subtasks is not None and actual_dispatch > int(expected_subtasks) + 1
    if allowed_failed > 0:
        p2_pass = bool(count_ok and len(bad_subs) == allowed_failed and not too_many)
    else:
        p2_pass = bool(count_ok and not bad_subs and not too_many)
    result["p2"] = {
        "pass": p2_pass,
        "subtask_count": len(subs),
        "expected_subtasks": expected_subtasks,
        "expected_failed_subtasks": allowed_failed,
        "bad_subtasks": bad_subs,
        "over_dispatch": too_many,
    }

    # ---- P3 结果汇总覆盖率 ----
    result_events = _events(main, "subagent_result")
    if not subs and not result_events:
        result["p3"] = {"pass": None, "reason": "无子任务"}
    else:
        covered_ids: set[str] = set()
        for p in result_events:
            covered_ids |= {str(x) for x in (p.get("task_ids") or [])}
        # 任务 ID 以通知为准（失败子 trace 可能缺 metadata，文件名兜底不是 task_id）
        terminal_ids = {
            str(t) for t in notifications.keys() if str(t)
        } or {str(s.get("task_id")) for s in subs if s.get("task_id")}
        coverage = (
            len(covered_ids & terminal_ids) / len(terminal_ids) if terminal_ids else 0.0
        )
        result["p3"] = {
            "pass": coverage == 1.0 and covered_ids == terminal_ids,
            "coverage": round(coverage, 4),
            "covered_task_ids": sorted(covered_ids),
            "terminal_task_ids": sorted(terminal_ids),
        }

    # ---- P4 汇总答复溯源率 ----
    if case.get("skip_grounding"):
        result["p4"] = {"pass": None, "reason": "本 case 不测溯源（如重试流程专项）"}
    else:
        observations: list[str] = []
        for sub in subs:
            if sub.get("answer"):
                observations.append(str(sub["answer"]))
            for c in sub.get("tool_chain") or []:
                if c.get("content"):
                    observations.append(str(c["content"]))
        for c in chain:
            if c.get("tool") != "subagent" and c.get("content"):
                observations.append(str(c["content"]))
        gr = groundedness(answer, observations, question)
        result["p4"] = {
            "pass": not gr["fabricated"],
            "groundedness": round(float(gr["rate"]), 4),
            "total_numbers": gr["total"],
            "fabricated": gr["fabricated"],
        }

    # ---- P5 跨轮结果归属 ----
    if not case.get("cross_turn"):
        result["p5"] = {"pass": None, "reason": "单轮 case 不适用"}
    else:
        words = list(case.get("expected_attribution_words") or [])
        p5_issues: list[str] = []
        batch_map: dict[tuple[str, ...], list[dict[str, Any]]] = {}
        for p in result_events:
            key = tuple(sorted(str(x) for x in (p.get("task_ids") or [])))
            batch_map.setdefault(key, []).append(p)
        batches = [k for k in batch_map if k]
        # 1) 同一 task_id 不得出现在多轮汇总批次中（通知只能消费一次）
        seen: set[str] = set()
        dup: set[str] = set()
        task_parent: dict[str, Any] = {}
        for sub in subs:
            tid = str(sub.get("task_id") or "")
            if tid:
                task_parent[tid] = sub.get("parent_turn_index")
        for key in batches:
            ids = set(key)
            dup |= seen & ids
            seen |= ids
            # 2) 同一批次只应包含同一派发轮的任务（不串批）
            parents = {task_parent.get(t) for t in key}
            if len(parents) > 1:
                p5_issues.append(f"批次 {sorted(key)} 混合了不同派发轮的任务 {sorted(map(str, parents))}")
        if dup:
            p5_issues.append(f"task_id 被重复汇总: {sorted(dup)}")
        # 3) 全部派发任务都应恰好覆盖一次
        all_tasks = {t for t in task_parent if t}
        if all_tasks and seen != all_tasks:
            p5_issues.append(
                f"汇总批次覆盖 {len(seen)}/{len(all_tasks)} 个任务"
            )
        cross_batches = [
            p for p in result_events
            if int(p.get("handled_turn_index") or 0) > 1
        ]
        hit = bool(words) and all(w in answer for w in words)
        if not cross_batches:
            p5_issues.append("缺少跨轮汇总（handled_turn_index>1）")
        if not hit:
            p5_issues.append(f"最后答复缺少归属词（需全部命中）: {words}")
        result["p5"] = {
            "pass": bool(cross_batches and hit and not p5_issues),
            "expected_attribution_words": words,
            "hit": hit,
            "batch_count": len(batches),
            "issues": p5_issues,
        }

    # ---- P6 失败恢复率 ----
    failed_tasks = [
        (tid, st) for tid, st in statuses.items() if st != "succeeded"
    ]
    if not failed_tasks:
        result["p6"] = {"pass": None, "failed_count": 0, "reason": "无失败子任务"}
    else:
        generic_words = (
            "失败", "超时", "取消", "无数据", "无法", "查不到", "没查到", "成功", "异常",
            "中断", "未完成", "出错", "重试", "稍后",
        )
        # 多轮场景下失败任务应在其所属批次的汇总答复里被说明，而不是看最后一轮答案
        event_answer_by_tid: dict[str, str] = {}
        for p in result_events:
            ev_answer = str(p.get("answer") or "")
            for tid in (p.get("task_ids") or []):
                event_answer_by_tid[str(tid)] = ev_answer
        recovered = sum(
            1 for tid, _ in failed_tasks
            if any(
                w in (event_answer_by_tid.get(tid) or answer)
                for w in generic_words
            )
        )
        result["p6"] = {
            "pass": recovered == len(failed_tasks),
            "failed_count": len(failed_tasks),
            "recovered": recovered,
            "rate": round(recovered / len(failed_tasks), 4),
        }

    # ---- P7 禁嵌套 / 工具隔离 ----
    nested: list[str] = []
    for sub in subs:
        tools = set(
            str(x) for x in (
                ((sub.get("trace_metadata") or {}).get("tools") or [])
                + list(sub.get("system_tools") or [])
            )
        )
        called = {
            str(c.get("tool"))
            for c in (sub.get("tool_chain") or [])
            if c.get("tool")
        }
        if "subagent" in tools or "subagent" in called:
            nested.append(str(sub.get("task_id") or ""))
    summary_bad = [
        str(n) for n in (main.get("summary_tool_calls") or [])
        if str(n) in SUMMARY_EXCLUDED_TOOLS
    ]
    result["p7"] = {
        "pass": not nested and not summary_bad,
        "nested_tasks": nested,
        "summary_forbidden_calls": summary_bad,
    }

    # ---- P8 步数 / 效率 ----
    main_steps = len(chain)
    sub_steps = sum(len(s.get("tool_chain") or []) for s in subs)
    total_steps = main_steps + sub_steps
    max_allowed = case.get("max_allowed_steps")
    if not isinstance(max_allowed, int) or max_allowed <= 0:
        max_allowed = 12 + 12 * max(len(subs), 0)
    counts = _tool_counts(chain)
    redundant = [
        str(name) for name in (case.get("redundant_tools") or [])
        if counts.get(str(name), 0) > 2
    ]
    result["p8"] = {
        "pass": total_steps <= max_allowed and not redundant,
        "main_steps": main_steps,
        "sub_steps": sub_steps,
        "total_steps": total_steps,
        "max_allowed_steps": max_allowed,
        "redundant_tools": redundant,
    }

    # ---- R1 最终答复完整性 ----
    required = [str(p) for p in (case.get("required_points") or []) if str(p).strip()]
    lower_answer = answer.lower()
    missing_points = [p for p in required if p.lower() not in lower_answer]
    completeness = (
        (len(required) - len(missing_points)) / len(required) if required else 1.0
    )
    result["r1"] = {
        "pass": completeness == 1.0,
        "completeness": round(completeness, 4),
        "missing_points": missing_points,
    }

    # ---- R2 主会话落库正确性 ----
    turns = list(db_turns) if db_turns is not None else None
    expected_turns = case.get("expected_turns")
    expected_user_turns = len(_turns) if _turns else 1
    issues: list[str] = []
    if (case.get("inject_db_fail") or case.get("expect_db_rows") == 0
            or case.get("expect_summary_exhausted")):
        result["r2"] = {
            "pass": None,
            "reason": "DB 写入失败/汇总彻底失败专项，由 E5/E3 判定",
            "turn_count": len(turns) if turns is not None else None,
            "issues": [],
        }
        turns = None
    elif turns is None:
        issues.append("DB 未提供会话行")
    else:
        if expected_turns is not None and len(turns) != int(expected_turns):
            issues.append(f"落库行数 {len(turns)} != 期望 {expected_turns}")
        if turns and getattr(turns[0], "turn_kind", None) != "user":
            issues.append("首轮 turn_kind 不是 user")
        user_rows = [r for r in turns if getattr(r, "turn_kind", None) == "user"]
        summary_rows = [
            r for r in turns if getattr(r, "turn_kind", None) == "subagent_result"
        ]
        other_rows = [
            r for r in turns
            if getattr(r, "turn_kind", None) not in ("user", "subagent_result")
        ]
        if other_rows:
            issues.append(f"存在未知 turn_kind 行 {len(other_rows)} 条")
        if len(user_rows) != expected_user_turns:
            issues.append(
                f"user 轮落库 {len(user_rows)} != 期望用户轮数 {expected_user_turns}"
            )
        for row in user_rows:
            if list(getattr(row, "source_task_ids", None) or []):
                issues.append("用户轮 source_task_ids 非空")
        union_ids: set[str] = set()
        seen_in_summary: set[str] = set()
        dup_summary: set[str] = set()
        for row in summary_rows:
            ids = {str(x) for x in (getattr(row, "source_task_ids", None) or [])}
            if not ids:
                issues.append("汇总轮 source_task_ids 为空")
            dup_summary |= seen_in_summary & ids
            seen_in_summary |= ids
            union_ids |= ids
        if dup_summary:
            issues.append(f"同一 task_id 出现在多轮汇总落库: {sorted(dup_summary)}")
        dispatched_ids = {
            str(p.get("task_id"))
            for p in _events(main, "subagent_dispatch")
            if p.get("task_id")
        }
        if dispatched_ids:
            if not dispatched_ids.issubset(union_ids):
                issues.append("汇总轮 source_task_ids 未覆盖全部派发任务")
    result["r2"] = {
        "pass": not issues,
        "turn_count": len(turns) if turns is not None else None,
        "expected_turns": expected_turns,
        "issues": issues,
    }

    # ---- R3 子任务落库为零 ----
    result["r3"] = {
        "pass": subagent_rows == 0,
        "subagent_rows": subagent_rows,
    }

    # ---- R4 超时/取消终态 ----
    r4_issues: list[str] = []
    expect_timeout = bool(case.get("expect_timeout", False))
    bad_status = [
        tid for tid, st in statuses.items()
        if st not in _TERMINAL_STATUSES
    ]
    if bad_status:
        r4_issues.append(f"存在未终结子任务: {bad_status}")
    if expect_timeout:
        if not any(st == "timeout" for st in statuses.values()):
            r4_issues.append("期望超时但无 timeout 终态")
        timeout_notifs = [
            p for p in _events(main, "subagent_notification")
            if str(p.get("status")) == "timeout"
        ]
        if not timeout_notifs:
            r4_issues.append("缺少 timeout 的 subagent_notification")
    if bool(case.get("expect_cancel", False)):
        if not any(st == "cancelled" for st in statuses.values()):
            r4_issues.append("期望取消但无 cancelled 终态")
        cancel_notifs = [
            p for p in _events(main, "subagent_notification")
            if str(p.get("status")) == "cancelled"
        ]
        if not cancel_notifs:
            r4_issues.append("缺少 cancelled 的 subagent_notification")
    if not answer.strip():
        r4_issues.append("最终答复为空")
    result["r4"] = {
        "pass": not r4_issues,
        "task_statuses": statuses,
        "issues": r4_issues,
    }

    # ---- R5 汇总失败重试行为 ----
    if not subs and not result_events:
        result["r5"] = {"pass": None, "reason": "无子任务"}
    else:
        expect_retry = bool(case.get("expect_retry", False))
        if subs and not result_events:
            result["r5"] = {"pass": False, "issues": ["有子任务但缺少 subagent_result 事件"]}
        else:
            by_batch: dict[tuple[str, ...], list[dict[str, Any]]] = {}
            for p in result_events:
                key = tuple(sorted(str(x) for x in (p.get("task_ids") or [])))
                by_batch.setdefault(key, []).append(p)
            max_attempt = max(
                (int(p.get("attempt") or 0) for p in result_events), default=0
            )
            r5_issues: list[str] = []
            if max_attempt > 2:
                r5_issues.append(f"汇总尝试次数 {max_attempt} 超过上限 2")
            if expect_retry:
                matched = False
                for attempts in by_batch.values():
                    ok_attempt_2 = any(
                        int(p.get("attempt") or 0) == 2
                        and str(p.get("status")) == "ok"
                        for p in attempts
                    )
                    failed_attempt_1 = any(
                        int(p.get("attempt") or 0) == 1
                        and str(p.get("status")) != "ok"
                        for p in attempts
                    )
                    if ok_attempt_2 and failed_attempt_1:
                        matched = True
                        break
                if not matched:
                    r5_issues.append("期望重试但未见 attempt=1 失败 + attempt=2 成功")
            result["r5"] = {
                "pass": not r5_issues,
                "max_attempt": max_attempt,
                "issues": r5_issues,
            }

    # ---- R6 配额门禁 ----
    expect_reject = bool(case.get("expect_quota_reject", False))
    expect_no_reject = bool(case.get("expect_no_quota_reject", False))
    if not expect_reject and not expect_no_reject:
        result["r6"] = {"pass": None, "reason": "本 case 不测配额"}
    else:
        r6_issues: list[str] = []
        if expect_reject:
            if len(dispatch_calls) < 6:
                r6_issues.append(f"subagent 调用数 {len(dispatch_calls)} < 6（未触发配额）")
            for idx, call in enumerate(dispatch_calls):
                if idx < 5:
                    if str(call.get("status")) != "Success":
                        r6_issues.append(f"第 {idx + 1} 个派发未成功")
                else:
                    if str(call.get("status")) != "Failed":
                        r6_issues.append(f"第 {idx + 1} 个派发应被拒绝但返回 {call.get('status')}")
                    if call.get("error_type") != "exec_error":
                        r6_issues.append(
                            f"第 {idx + 1} 个拒绝 error_type={call.get('error_type')!r}，应为 'exec_error'"
                        )
                    content = str(call.get("content") or "")
                    if not any(w in content for w in ("配额", "上限", "稍后", "并发", "受限")):
                        r6_issues.append(f"第 {idx + 1} 个拒绝信封缺少处理建议")
        if expect_no_reject:
            min_total = int(case.get("min_total_dispatch") or 6)
            if actual_dispatch < min_total:
                r6_issues.append(
                    f"跨轮总派发 {actual_dispatch} < 至少 {min_total}（未验证累计超过单会话并发上限）"
                )
            failed_calls = [
                c for c in dispatch_calls if str(c.get("status")) != "Success"
            ]
            if failed_calls:
                r6_issues.append(
                    f"不应出现配额拒绝，但有 {len(failed_calls)} 个派发失败"
                )
        result["r6"] = {
            "pass": not r6_issues,
            "dispatch_calls": len(dispatch_calls),
            "issues": r6_issues,
        }

    # ---- M1 主会话历史连续性（多轮） ----
    history_words = [str(w) for w in (case.get("history_recall_words") or []) if str(w)]
    if len(_turns) < 2 or not history_words:
        result["m1"] = {"pass": None, "reason": "非多轮/无历史断言词，不适用"}
    else:
        missing = [w for w in history_words if w not in answer]
        result["m1"] = {
            "pass": not missing,
            "history_recall_words": history_words,
            "missing": missing,
        }

    # ---- M2 偏好记忆持久化 ----
    pref_token = str(case.get("expect_preference") or "").strip()
    if not pref_token:
        result["m2"] = {"pass": None, "reason": "本 case 不测偏好记忆"}
    else:
        saved = False
        for entry in memory_entries or []:
            kind = getattr(entry, "kind", None) if not isinstance(entry, dict) else entry.get("kind")
            text = getattr(entry, "text", None) if not isinstance(entry, dict) else entry.get("text")
            if kind == "preference" and pref_token in str(text or ""):
                saved = True
                break
        user_runs = [r for r in runs if r.get("turn_kind") == "user"]
        injected = bool(user_runs) and pref_token in str(user_runs[-1].get("system_prompt") or "")
        m2_issues: list[str] = []
        if not saved:
            m2_issues.append(f"长期记忆中未找到 preference（含 {pref_token!r}）")
        if not injected:
            m2_issues.append("最后一轮用户轮 system prompt 未注入该 preference")
        result["m2"] = {
            "pass": not m2_issues,
            "saved": saved,
            "injected_next_turn": injected,
            "issues": m2_issues,
        }

    # ---- M3 汇总轮记忆口径（偏好注入 / note 不注入） ----
    note_marker = str(case.get("note_marker") or "").strip()
    if not pref_token:
        result["m3"] = {"pass": None, "reason": "本 case 不测汇总轮记忆"}
    else:
        summary_runs = [r for r in runs if r.get("turn_kind") == "subagent_result"]
        if not summary_runs:
            result["m3"] = {"pass": None, "reason": "本 case 无汇总轮"}
        else:
            m3_issues: list[str] = []
            for idx, r in enumerate(summary_runs, 1):
                prompt = str(r.get("system_prompt") or "")
                if pref_token not in prompt:
                    m3_issues.append(f"第 {idx} 个汇总轮 prompt 缺少 preference")
                if note_marker and note_marker in prompt:
                    m3_issues.append(f"第 {idx} 个汇总轮 prompt 注入了 note")
            result["m3"] = {
                "pass": not m3_issues,
                "summary_runs": len(summary_runs),
                "issues": m3_issues,
            }

    # ---- M4 子智能体记忆/历史隔离 ----
    if not subs:
        result["m4"] = {"pass": None, "reason": "无子任务"}
    else:
        m4_issues: list[str] = []
        mem_tools = ("memory_write", "memory_search", "session_search")
        for sub in subs:
            tid = str(sub.get("task_id") or "")
            mem = sub.get("memory_summary") or {}
            if mem.get("enabled"):
                m4_issues.append(f"{tid}: 子智能体启用了长期记忆")
            tools = [str(x) for x in (sub.get("system_tools") or [])]
            bad = [t for t in tools if t in mem_tools]
            if bad:
                m4_issues.append(f"{tid}: 子智能体暴露了记忆/历史工具 {bad}")
            prompt = str(sub.get("system_prompt") or "")
            if pref_token and pref_token in prompt:
                m4_issues.append(f"{tid}: 子智能体 prompt 注入了用户偏好")
            if note_marker and note_marker in prompt:
                m4_issues.append(f"{tid}: 子智能体 prompt 注入了用户 note")
            sess = sub.get("session_summary") or {}
            if int(sess.get("turns_total") or 0) > 0:
                m4_issues.append(f"{tid}: 子智能体带入了历史会话")
        result["m4"] = {
            "pass": not m4_issues,
            "subagent_count": len(subs),
            "issues": m4_issues,
        }

    # ---- E1-E13 深化评测点（§3.7） ----
    result.update(_extended_metrics(
        case, bundle, main, subs, answer, runs, notifications, db_turns, subagent_rows,
        memory_entries,
    ))

    return result


def _extended_metrics(
    case: dict[str, Any],
    bundle: dict[str, Any],
    main: dict[str, Any],
    subs: list[dict[str, Any]],
    answer: str,
    runs: list[dict[str, Any]],
    notifications: dict[str, dict[str, Any]],
    db_turns: list[Any] | None,
    subagent_rows: int | None,
    memory_entries: list[Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    need_probe = bool(case.get("require_probe_ok"))

    # E1 新旧任务混合 / 排序门控
    order_req = [str(x) for x in (case.get("expect_notify_order") or []) if str(x)]
    if order_req or case.get("probe_tag") == "e1":
        issues: list[str] = []
        if need_probe and "PROBE_OK" not in answer:
            issues.append("E1 探针门控/排序/无重复消费校验失败")
        if order_req:
            notifs = list(_events(main, "subagent_notification"))
            ordered = sorted(
                [p for p in notifs if str(p.get("task_id") or "") in order_req],
                key=lambda p: (
                    int(p.get("parent_turn_index") or 0),
                    int(p.get("dispatch_seq") or 0),
                ),
            )
            got = [str(p.get("task_id")) for p in ordered]
            if got != order_req:
                issues.append(f"通知消费顺序 {got} != 期望 {order_req}")
            counts: dict[str, int] = {}
            for p in notifs:
                tid = str(p.get("task_id") or "")
                if tid in order_req:
                    counts[tid] = counts.get(tid, 0) + 1
            dup = [t for t, c in counts.items() if c > 1]
            if dup:
                issues.append(f"通知被重复消费：{dup}")
        out["e1"] = {"pass": not issues, "issues": issues}

    # E2 L1/L2 压缩与子智能体交错
    if case.get("probe_tag") == "e2":
        ok = need_probe and "PROBE_OK" in answer
        out["e2"] = {
            "pass": ok,
            "issues": [] if ok else ["L2 重建汇总轮/缺行保留原文校验失败"],
        }

    # E3 汇总重试彻底失败（尝试次数上界）
    max_att = int(case.get("max_summary_attempt") or 0)
    if max_att:
        results = _events(main, "subagent_result")
        attempts = [int(p.get("attempt") or 0) for p in results]
        issues = []
        if not results:
            issues.append("无 subagent_result 事件")
        else:
            if max(attempts) > max_att:
                issues.append(f"汇总尝试次数 {max(attempts)} 超过上限 {max_att}")
            if case.get("expect_summary_exhausted") and max(attempts) != max_att:
                issues.append(f"预期重试到上限 {max_att} 次，实际 {max(attempts)} 次")
            if case.get("expect_summary_all_fail") and any(
                str(p.get("status")) == "ok" for p in results
            ):
                issues.append("失败注入场景不应出现 ok 汇总结果")
        out["e3"] = {"pass": not issues, "issues": issues, "attempts": attempts}

    # E4 子任务失败类型矩阵
    exp_env = case.get("expect_envelope_types") or {}
    if exp_env:
        counts: dict[str, int] = {}
        for p in notifications.values():
            et = str(p.get("envelope_error_type") or "")
            counts[et] = counts.get(et, 0) + 1
        issues = [
            f"通知信封缺少 error_type={et}（实际计数 {counts}）"
            for et, minimum in exp_env.items()
            if counts.get(str(et), 0) < int(minimum)
        ]
        any_words = [str(w) for w in (case.get("expect_answer_any") or []) if str(w)]
        if any_words and not any(w in answer for w in any_words):
            issues.append(f"汇总答复未体现失败原因/处理建议（任一命中 {any_words}）")
        out["e4"] = {"pass": not issues, "issues": issues, "counts": counts}

    # E5 DB 写入失败/轮次分离
    exp_db = case.get("expect_db_rows")
    if exp_db is not None:
        issues = []
        rows = len(db_turns or [])
        if rows != int(exp_db):
            issues.append(f"主会话落库行数 {rows} != 期望 {exp_db}")
        if subagent_rows:
            issues.append(f"子智能体不应落库，实际 {subagent_rows} 行")
        if not answer.strip():
            issues.append("DB 异常场景仍应返回非空答复")
        out["e5"] = {"pass": not issues, "issues": issues, "db_rows": rows}

    # E6 重启/汇总途中崩溃
    if case.get("probe_tag") == "e6":
        ok = need_probe and "PROBE_OK" in answer
        out["e6"] = {
            "pass": ok,
            "issues": [] if ok else ["重启后不重放已消费批次/轮次续接校验失败"],
        }

    # E7 嵌套兜底运行期拒绝
    if case.get("expect_nested_rejected") or case.get("probe_tag") == "e7":
        rejected = bundle.get("subagent_rejected") or []
        issues = []
        if case.get("expect_nested_rejected"):
            if not rejected:
                issues.append("未记录到 subagent_rejected 拒绝事件")
            else:
                text = " ".join(str(r) for r in rejected)
                if "子智能体" not in text and "禁止" not in text:
                    issues.append("拒绝原因/建议缺少清晰说明")
        if need_probe and "PROBE_OK" not in answer:
            issues.append("运行期拒绝探针失败")
        out["e7"] = {"pass": not issues, "issues": issues, "rejected": len(rejected)}

    # E8 任务事实 TTL / 数量清理
    if case.get("probe_tag") == "e8":
        ok = need_probe and "PROBE_OK" in answer
        out["e8"] = {
            "pass": ok,
            "issues": [] if ok else ["TTL/数量清理仅清终态已消费校验失败"],
        }

    # E9 Trace/ID 契约
    if case.get("probe_tag") == "e9":
        ok = need_probe and "PROBE_OK" in answer
        out["e9"] = {
            "pass": ok,
            "issues": [] if ok else ["trace/id 契约探针失败"],
        }

    # E10 工具配置热变化
    if case.get("probe_tag") == "e10":
        ok = need_probe and "PROBE_OK" in answer
        out["e10"] = {
            "pass": ok,
            "issues": [] if ok else ["tools/schemas.json 热变化同步探针失败"],
        }

    # E11 提示词/构造异常
    if case.get("probe_tag") == "e11":
        ok = need_probe and "PROBE_OK" in answer
        out["e11"] = {
            "pass": ok,
            "issues": [] if ok else ["提示词缺失/构造失败信封与配额释放探针失败"],
        }

    # E12 记忆边界深化
    if case.get("expect_note_in_user_prompt") or case.get("probe_tag") == "e12":
        issues = []
        if case.get("expect_note_in_user_prompt"):
            marker = str(case.get("note_marker") or "")
            user_runs = [r for r in runs if r.get("turn_kind") == "user"]
            if not user_runs:
                issues.append("无用户轮 run")
            elif marker and marker not in str(user_runs[-1].get("system_prompt") or ""):
                issues.append("用户轮 prompt 未注入 note")
            texts = []
            for e in memory_entries or []:
                texts.append(str(getattr(e, "text", None) if not isinstance(e, dict) else e.get("text")))
            if marker and not any(marker in t for t in texts):
                issues.append("记忆存储中未找到该 note")
        if need_probe and "PROBE_OK" not in answer:
            issues.append("记忆多次更新/冲突/memory_write 失败探针失败")
        out["e12"] = {"pass": not issues, "issues": issues}

    # E13 多父会话并发自动唤醒/回调
    if case.get("probe_tag") == "e13":
        ok = need_probe and "PROBE_OK" in answer
        out["e13"] = {
            "pass": ok,
            "issues": [] if ok else ["多父会话并发汇总/不串结果探针失败"],
        }

    return out


def aggregate_subagent(records: list[dict[str, Any]]) -> dict[str, Any]:
    """按指标文档第 5 节双轨规则聚合（不合并总分）。"""
    metric_keys = (
        "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8",
        "r1", "r2", "r3", "r4", "r5", "r6",
        "m1", "m2", "m3", "m4",
        "e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9", "e10", "e11", "e12", "e13",
        "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11",
        *[f"g{i}" for i in range(1, 24)],
    )
    rates: dict[str, float | None] = {}
    for key in metric_keys:
        vals = []
        for rec in records:
            item = (rec.get("metrics") or {}).get(key) or {}
            if item.get("pass") is not None:
                vals.append(1.0 if item.get("pass") else 0.0)
        rates[key] = round(sum(vals) / len(vals), 4) if vals else None

    base_keys = (
        "p1", "p2", "p3", "p5", "p7", "p8",
        "r1", "r2", "r3", "r5", "r6",
        "m1", "m2", "m3", "m4",
        "e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9", "e10", "e11", "e12", "e13",
        "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11",
        *[f"g{i}" for i in range(1, 24)],
    )
    reliab_keys = ("p4", "p6", "r4")

    def _mean(keys: tuple[str, ...]) -> float | None:
        vals = [rates[k] for k in keys if rates[k] is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    def _case_pass(rec: dict[str, Any]) -> bool:
        ms = rec.get("metrics") or {}
        applicable = [
            bool((ms.get(k) or {}).get("pass"))
            for k in metric_keys
            if (ms.get(k) or {}).get("pass") is not None
        ]
        return bool(applicable) and all(applicable)

    return {
        "cases": len(records),
        "passed_cases": sum(1 for r in records if _case_pass(r)),
        "metric_rates": rates,
        "base_score": _mean(base_keys),
        "reliability_score": _mean(reliab_keys),
    }

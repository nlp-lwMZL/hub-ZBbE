"""本地函数工具实现（function_call 与 CLI 模式共用）。

直接通过 REST 调用 test-agent（:8586），不经过 test-mcp；字段口径与
test-mcp 中的同名只读工具保持一致。所有函数只读，不修改平台数据。

对外统一入口是 dispatch(tool_name, args)：
  - 参数先经 tools/catalog.py 的 Pydantic 模型校验；
  - 业务结果包成 JSON 文本放进 content（与 MCP 返回保持一致）；
  - 接口/参数失败返回 {ok: False, error_type, content}，content 写清
    「发生了什么 / 为什么 / 下一步怎么办」，并明确禁止编造数据。
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable

import httpx
from dotenv import load_dotenv
from pydantic import ValidationError

from . import catalog, memory_tools, recall_tools, session_tools, web_search

load_dotenv()

_STATUS_TEXT = {
    "pending": "待执行",
    "running": "执行中",
    "completed": "成功",
    "failed": "失败",
    "queued": "排队中",
}

_TEN_DAYS_MS = 10 * 24 * 60 * 60 * 1000
_SNOWFLAKE_EPOCH_MS = 1704067200000
_BUG_LIST_DAYS = 30

_SCRIPT_BUG_STATUS_TEXT = {
    "pending": "待提交",
    "processing": "处理中",
    "closed": "已关闭",
    "expired": "已失效",
    "converted": "已转故事",
}
_BUG_DISPLAY_TEXT = {"stash": "暂存", "submitted": "已提交", "completed": "已完成"}


class ToolCallError(Exception):
    """本地工具调用失败：消息本身就是给模型看的提示词（三要素齐全）。"""

    def __init__(self, error_type: str, content: str):
        super().__init__(content)
        self.error_type = error_type
        self.content = content


def _failure(what: str, next_steps: list[str]) -> str:
    lines = [what.rstrip("。") + "。"]
    lines.append("下一步：" + "；".join(next_steps) + "。")
    lines.append("注意：这是调用或参数问题，不代表数据不存在；不要据此编造结果。")
    return "\n".join(lines)


def _validation_detail(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return "；".join(
            f"{'.'.join(str(x) for x in err['loc']) or 'args'}: {err['msg']}"
            for err in exc.errors()
        )
    return str(exc)


def _validation_content(tool_name: str, exc: Exception) -> str:
    return (
        f"工具 {tool_name} 参数校验失败：{_validation_detail(exc)}。\n"
        "下一步：按工具参数说明修正后重新调用，不要原样重发。\n"
        "注意：这是参数问题，不代表数据不存在；不要据此编造结果。"
    )


class PlatformClient:
    """带服务间鉴权与统一错误归类的只读 HTTP 客户端。"""

    def __init__(
        self,
        *,
        agent_base_url: str | None = None,
        service_token: str | None = None,
        timeout_s: float | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.agent_base = (
            agent_base_url
            or os.getenv("TEST_AGENT_BASE_URL", "http://localhost:8586/test-agent")
        ).rstrip("/")
        self.service_token = (
            service_token
            if service_token is not None
            else (
                os.getenv("SERVICE_TOKEN")
                or os.getenv("EXECUTOR_SHARED_SECRET")
                or "dev-test-shared-secret-2026"
            )
        )
        self.timeout_s = float(
            timeout_s if timeout_s is not None else os.getenv("TOOL_HTTP_TIMEOUT_S", "15")
        )
        self._client = httpx.AsyncClient(timeout=self.timeout_s, transport=transport)

    async def __aenter__(self) -> "PlatformClient":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        return {
            "X-Service-Token": self.service_token,
            "X-Request-Id": uuid.uuid4().hex,
        }

    async def get_json(self, path: str, params: dict[str, Any] | None = None) -> Any:
        url = f"{self.agent_base}{path}"
        try:
            resp = await self._client.get(url, params=params or {}, headers=self._headers())
        except httpx.TimeoutException as exc:
            raise ToolCallError(
                "timeout",
                _failure(
                    f"调用性能测试平台接口超时（{path}，超过 {self.timeout_s:g}s）",
                    ["不要原样重试，缩小查询范围或稍后再试", "仍失败则如实说明暂时拿不到数据"],
                ),
            ) from exc
        except httpx.RequestError as exc:
            raise ToolCallError(
                "transport",
                _failure(
                    f"无法连接性能测试平台（{path}）：{type(exc).__name__}: {exc}",
                    [
                        "确认 test-agent（默认 8586）已启动且 TEST_AGENT_BASE_URL 配置正确",
                        "仍失败则如实告知用户数据源不可用",
                    ],
                ),
            ) from exc

        status = resp.status_code
        if status >= 400:
            detail = (resp.text or "").strip().replace("\n", " ")[:200]
            if status in (401, 403):
                raise ToolCallError(
                    "auth",
                    _failure(
                        f"性能测试平台拒绝访问（HTTP {status}，{path}）：{detail or '鉴权失败'}",
                        ["检查 SERVICE_TOKEN 是否与平台一致", "不要编造结果"],
                    ),
                )
            if status == 404:
                raise ToolCallError(
                    "not_found",
                    _failure(
                        f"性能测试平台接口或资源不存在（HTTP 404，{path}）：{detail or '未找到'}",
                        ["核对 task_id、script_entry_id 是否来自工具真实返回，不要猜测 ID"],
                    ),
                )
            if status in (400, 422):
                raise ToolCallError(
                    "validation",
                    _failure(
                        f"性能测试平台拒绝了请求参数（HTTP {status}，{path}）：{detail or '参数不合法'}",
                        ["按工具参数说明修正后重试一次，不要原样重发"],
                    ),
                )
            raise ToolCallError(
                "upstream",
                _failure(
                    f"性能测试平台返回 HTTP {status}（{path}）：{detail or '请求失败'}",
                    ["稍后再试", "仍失败则如实说明平台异常，不要编造数据"],
                ),
            )

        try:
            return resp.json()
        except ValueError as exc:
            raise ToolCallError(
                "upstream",
                _failure(
                    f"性能测试平台返回了非 JSON 响应（{path}）",
                    ["稍后再试；仍失败则如实说明数据源返回异常"],
                ),
            ) from exc


# ── 通用字段口径（与 test-mcp 保持一致）────────────────────────────────


def _map_status(fstatus: Any, fk_ex_status: Any) -> tuple[str, str]:
    f = (fstatus or "").strip()
    ex = (fk_ex_status or "").strip()
    if f == "C":
        code = "completed" if ex == "1" else "failed" if ex == "0" else "pending"
    elif f == "D":
        code = "queued"
    elif f == "E":
        code = "running"
    else:
        code = "pending"
    return code, _STATUS_TEXT.get(code, code)


def _created_ms(task_id: Any) -> int:
    try:
        return (int(task_id) >> 22) + _SNOWFLAKE_EPOCH_MS
    except (TypeError, ValueError):
        return 0


def _iso_ms(value: str | None) -> int | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    except ValueError:
        return None


def _positive_id(value: Any, field_name: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} 必须是正整数") from exc
    if parsed <= 0:
        raise ValueError(f"{field_name} 必须是正整数")
    return parsed


def _group_by_scenario(tasks: list[dict[str, Any]]) -> dict[Any, dict[str, Any]]:
    groups: dict[Any, dict[str, Any]] = {}
    for task in tasks:
        if task.get("scenarioEnabled") is False:
            continue
        key = task.get("scenarioId") or f"__title__{task.get('fname')}"
        group = groups.setdefault(key, {"name": None, "tasks": []})
        group["tasks"].append(task)
        group["name"] = task.get("scenarioName") or task.get("fname")
    return groups


def _latest_task_per_scenario(tasks: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    for group in _group_by_scenario(tasks).values():
        items = sorted(group["tasks"], key=lambda x: _created_ms(x.get("taskId")), reverse=True)
        out.append((group["name"], items[0]))
    return out


def _scenario_key(task: dict[str, Any]) -> Any:
    return task.get("scenarioId") or f"__title__{task.get('fname')}"


def _sorted_batches(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(tasks, key=lambda x: _created_ms(x.get("taskId")), reverse=True)


def _ordinal_batch(tasks: list[dict[str, Any]], ordinal: str | None) -> dict[str, Any]:
    rows = _sorted_batches(tasks)
    value = (ordinal or "latest").strip().lower()
    if value == "latest":
        index = 0
    elif value == "previous":
        index = 1
    elif value.isdigit() and int(value) > 0:
        index = int(value) - 1
    else:
        raise ToolCallError(
            "validation",
            _failure(
                f"ordinal 不合法：{ordinal!r}，仅支持 latest、previous 或大于 0 的序号",
                ["改为 latest、previous 或正整数序号后重新调用"],
            ),
        )
    if index >= len(rows):
        return {
            "step": "notFound",
            "ordinal": value,
            "availableCount": len(rows),
            "message": "匹配范围内没有对应顺序的批次",
        }
    return rows[index]


def _batch_row(task: dict[str, Any]) -> dict[str, Any]:
    _, status = _map_status(task.get("fstatus"), task.get("fkExStatus"))
    return {
        "taskId": task.get("taskId"),
        "taskNumber": task.get("fnumber"),
        "taskName": task.get("fname"),
        "scenarioId": task.get("scenarioId"),
        "scenarioName": task.get("scenarioName"),
        "status": status,
        "scriptPassRate": task.get("passRate"),
        "transactionPassRate": task.get("transactionPassRate"),
        "beginTime": task.get("beginTime"),
        "endTime": task.get("endTime"),
        "archived": task.get("archived"),
        "archiveVersion": task.get("archiveVersion"),
    }


def _batch_candidates(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "step": "choose",
        "candidates": [_batch_row(t) for t in _sorted_batches(tasks)[:20]],
        "next": "请让用户根据场景、任务名称、状态和时间选择批次；不要自行猜测 taskId",
    }


async def _archive_batch_for_task(client: PlatformClient, task_id: Any) -> dict[str, Any]:
    payload = await client.get_json("/api/milestones")
    milestones = payload.get("data") if isinstance(payload, dict) else None
    for milestone in milestones or []:
        if not isinstance(milestone, dict):
            continue
        file_payload = await client.get_json(f"/api/milestones/{milestone.get('id')}/files")
        files = file_payload.get("data") if isinstance(file_payload, dict) else None
        for file in files or []:
            if isinstance(file, dict) and str(file.get("sourceTaskId")) == str(task_id):
                return {
                    "archiveBatchId": file.get("batchId"),
                    "milestoneId": milestone.get("id"),
                    "milestoneName": milestone.get("name"),
                }
    return {}


async def _resolved_batch(client: PlatformClient, task: dict[str, Any]) -> dict[str, Any]:
    result = {"step": "resolved", **_batch_row(task)}
    if task.get("archived"):
        result.update(await _archive_batch_for_task(client, task.get("taskId")))
        if not result.get("archiveBatchId"):
            result["archiveWarning"] = "任务已标记归档，但未定位到归档批次文件"
    return result


def _require_task_list(payload: Any, path: str) -> list[dict[str, Any]]:
    if not isinstance(payload, list):
        raise ToolCallError(
            "upstream",
            _failure(
                f"性能测试平台返回格式异常（{path} 期望任务列表，实际为 {type(payload).__name__}）",
                ["稍后再试；仍失败则如实说明数据源返回异常"],
            ),
        )
    return payload


# ── 5 个只读工具 ────────────────────────────────────────────────────────


async def list_latest_scenario_tasks(client: PlatformClient, days: int = 30) -> list[dict[str, Any]]:
    path = "/api/tasks"
    tasks = _require_task_list(
        await client.get_json(path, {"days": max(days, 11)}),
        path,
    )
    now_ms = int(time.time() * 1000)
    result: list[dict[str, Any]] = []
    for name, newest in _latest_task_per_scenario(tasks):
        code, text = _map_status(newest.get("fstatus"), newest.get("fkExStatus"))
        end_ms = _iso_ms(newest.get("endTime")) or _iso_ms(newest.get("beginTime"))
        within_10d = end_ms is not None and (now_ms - end_ms) <= _TEN_DAYS_MS
        if not (within_10d or code in ("running", "queued")):
            continue
        result.append({
            "taskId": newest.get("taskId"),
            "taskNumber": newest.get("fnumber"),
            "scenarioId": newest.get("scenarioId"),
            "scenarioName": name,
            "taskName": newest.get("fname"),
            "scriptPassRate": newest.get("passRate"),
            "transactionPassRate": newest.get("transactionPassRate"),
            "status": text,
            "date": newest.get("endTime") or newest.get("beginTime"),
            "archived": newest.get("archived"),
        })
    result.sort(key=lambda r: (0 if r["status"] == "执行中" else 1, r["scenarioName"] or ""))
    return result


async def resolve_task_batch(
    client: PlatformClient,
    *,
    task_id: str | None = None,
    task_number: str | None = None,
    task_name: str | None = None,
    scenario: str | None = None,
    ordinal: str | None = None,
    reference_task_id: str | None = None,
) -> dict[str, Any]:
    query = {
        key: value.strip() if isinstance(value, str) else value
        for key, value in {
            "taskId": task_id,
            "taskNumber": task_number,
            "taskName": task_name,
            "scenario": scenario,
            "ordinal": ordinal,
            "referenceTaskId": reference_task_id,
        }.items()
        if value is not None and (not isinstance(value, str) or value.strip())
    }
    if not query:
        raise ToolCallError(
            "validation",
            _failure(
                "至少提供任务 ID、任务编号、批次名称、场景或参照任务 ID",
                ["从用户输入中提取至少一个定位条件后重新调用"],
            ),
        )

    tasks = _require_task_list(await client.get_json("/api/tasks", {"days": 0}), "/api/tasks")

    if task_id:
        normalized_id = str(_positive_id(task_id, "task_id"))
        matches = [t for t in tasks if str(t.get("taskId")) == normalized_id]
    elif task_number:
        number = task_number.strip()
        matches = [t for t in tasks if (t.get("fnumber") or "") == number]
    elif reference_task_id:
        reference_id = str(_positive_id(reference_task_id, "reference_task_id"))
        reference = next((t for t in tasks if str(t.get("taskId")) == reference_id), None)
        if reference is None:
            return {"step": "notFound", "query": query, "candidates": []}
        key = _scenario_key(reference)
        rows = _sorted_batches([t for t in tasks if _scenario_key(t) == key])
        reference_index = next(
            i for i, t in enumerate(rows) if str(t.get("taskId")) == reference_id
        )
        relative = (ordinal or "previous").strip().lower()
        if relative == "previous":
            if reference_index + 1 >= len(rows):
                return {"step": "notFound", "query": query, "availableCount": len(rows)}
            return await _resolved_batch(client, rows[reference_index + 1])
        if relative != "latest":
            raise ToolCallError(
                "validation",
                _failure(
                    f"使用 reference_task_id 时 ordinal 只能是 latest 或 previous，收到 {ordinal!r}",
                    ["改为 latest 或 previous 后重新调用"],
                ),
            )
        return await _resolved_batch(client, rows[0])
    else:
        matches = list(tasks)
        if scenario:
            available = [t for t in matches if t.get("scenarioEnabled") is not False]
            value = scenario.strip().lower()
            exact = [
                t for t in available if (t.get("scenarioName") or "").lower() == value
            ]
            matches = exact or [
                t for t in available if value in (t.get("scenarioName") or "").lower()
            ]
        if task_name:
            value = task_name.strip().lower()
            exact = [t for t in matches if (t.get("fname") or "").lower() == value]
            matches = exact or [t for t in matches if value in (t.get("fname") or "").lower()]

    if not matches:
        return {"step": "notFound", "query": query, "candidates": []}
    if task_id or task_number:
        return (
            await _resolved_batch(client, matches[0])
            if len(matches) == 1
            else _batch_candidates(matches)
        )

    use_ordinal = ordinal is not None or (scenario and not task_name)
    if not use_ordinal:
        return (
            await _resolved_batch(client, matches[0])
            if len(matches) == 1
            else _batch_candidates(matches)
        )

    groups: dict[Any, list[dict[str, Any]]] = {}
    for task in matches:
        groups.setdefault(_scenario_key(task), []).append(task)
    if len(groups) > 1:
        selected = [_ordinal_batch(rows, ordinal or "latest") for rows in groups.values()]
        return _batch_candidates(
            [item for item in selected if isinstance(item, dict) and item.get("taskId")]
        )
    selected = _ordinal_batch(next(iter(groups.values())), ordinal or "latest")
    if isinstance(selected, dict) and selected.get("taskId"):
        return await _resolved_batch(client, selected)
    return selected


def _runtime_script_row(script: dict[str, Any]) -> dict[str, Any]:
    metrics = script.get("metrics") or {}
    return {
        "scriptEntryId": script.get("scriptEntryId"),
        "scriptCode": script.get("scriptCode"),
        "scriptName": script.get("scriptName"),
        "scriptDescription": script.get("scriptDesc"),
        "status": script.get("status"),
        "performResult": script.get("performResult"),
        "hasTransactions": script.get("hasTransactions"),
        "transactionCount": script.get("transactionCount"),
        "duration": script.get("duration"),
        "samples": metrics.get("totalSamples"),
        "errorRate": metrics.get("errorRate"),
        "errorCount": metrics.get("errorCount"),
        "avg": metrics.get("avgRt"),
        "p90": metrics.get("p90"),
        "p95": metrics.get("p95"),
        "p99": metrics.get("p99"),
        "tps": metrics.get("tps"),
        "ownerName": script.get("ownerName"),
        "architect": script.get("architect"),
        "representative": {
            "avg": script.get("repAvg"),
            "p90": script.get("repP90"),
            "tps": script.get("repTps"),
            "errorRate": script.get("repErrorRate"),
        },
        "baseline": {
            "avg": script.get("repAvgStd"),
            "tps": script.get("repTpsStd"),
            "errorRate": script.get("repErrorRateStd"),
        },
    }


async def get_batch_performance(client: PlatformClient, task_id: str) -> dict[str, Any]:
    normalized_id = _positive_id(task_id, "task_id")
    status_data, detail, performance = await asyncio.gather(
        client.get_json(f"/api/tasks/{normalized_id}/result"),
        client.get_json(f"/api/tasks/{normalized_id}/detail"),
        client.get_json(f"/api/tasks/{normalized_id}/performance"),
    )
    if not all(isinstance(x, dict) for x in (status_data, detail, performance)):
        raise ToolCallError(
            "upstream",
            _failure(
                "性能测试平台返回格式异常（批次结果/详情/性能应为对象）",
                ["稍后再试；仍失败则如实说明数据源返回异常"],
            ),
        )

    _, status = _map_status(status_data.get("fstatus"), status_data.get("fkExStatus"))
    task = detail.get("task") or {}
    scenario_ids = [
        entry.get("fkScenario", entry.get("fk_scenario"))
        for entry in detail.get("entries") or []
        if entry.get("fkScenario", entry.get("fk_scenario")) is not None
    ]
    summary = {
        key: performance.get(key)
        for key in (
            "totalScripts", "passedScripts", "failedScripts", "notExecutedScripts",
            "totalSamples", "totalErrorCount", "avgTps", "avgRt", "avgP90",
            "avgP99", "avgErrorRate", "totalTransactions", "passedTransactions",
            "failedTransactions", "transactionPassRate",
        )
    }
    return {
        "taskId": str(normalized_id),
        "taskNumber": status_data.get("fnumber"),
        "taskName": task.get("fname"),
        "status": status,
        "beginTime": status_data.get("fkBegintime"),
        "endTime": status_data.get("fkEndtime"),
        "queuePosition": status_data.get("queuePosition"),
        "scenarioIds": scenario_ids,
        "summary": summary,
        "isBaseline": performance.get("isBaseline"),
        "scripts": [
            _runtime_script_row(s) for s in performance.get("scriptDetails") or []
        ],
    }


def _child_request_rows(children: Any) -> list[dict[str, Any]]:
    return [
        {
            key: child.get(key)
            for key in (
                "label", "samples", "avg", "min", "max", "p90", "p95", "p99",
                "tps", "errorRate", "errorCount", "status", "traceIds", "rowcounts",
            )
        }
        for child in children or []
    ]


def _runtime_transaction_rows(
    transactions: Any, include_subrequests: bool = False
) -> list[dict[str, Any]]:
    rows = []
    for transaction in transactions or []:
        row = {
            key: transaction.get(key)
            for key in (
                "label", "samples", "avg", "min", "max", "p90", "p95", "p99",
                "tps", "errorRate", "errorCount", "status", "performResult", "performDetail",
            )
        }
        if include_subrequests:
            row["children"] = _child_request_rows(transaction.get("children"))
        rows.append(row)
    return rows


async def get_batch_script_transactions(
    client: PlatformClient,
    task_id: str,
    script_entry_id: str,
    include_subrequests: bool = False,
) -> dict[str, Any]:
    normalized_task_id = _positive_id(task_id, "task_id")
    normalized_script_id = _positive_id(script_entry_id, "script_entry_id")
    path = f"/api/tasks/{normalized_task_id}/script-transactions/{normalized_script_id}"
    transactions = await client.get_json(path)
    if not isinstance(transactions, list):
        raise ToolCallError(
            "upstream",
            _failure(
                f"性能测试平台返回格式异常（{path} 期望事务列表，实际为 {type(transactions).__name__}）",
                ["稍后再试；仍失败则如实说明数据源返回异常"],
            ),
        )
    return {
        "taskId": str(normalized_task_id),
        "scriptEntryId": str(normalized_script_id),
        "includeSubrequests": include_subrequests,
        "transactions": _runtime_transaction_rows(transactions, include_subrequests),
    }


# ── Bug 清单（与平台「任务总览-Bug清单」口径一致）──────────────────────


def _bug_list_scenarios(tasks: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for task in tasks:
        if task.get("fkExStatus") not in ("0", "1"):
            continue
        name = task.get("scenarioName") or task.get("fname")
        if not name:
            continue
        current = latest.get(name)
        begin = task.get("beginTime")
        if current is None or (
            begin and (not current.get("beginTime") or begin > current.get("beginTime"))
        ):
            latest[name] = task
    return latest


def _script_bug_status(bugs: list[dict[str, Any]]) -> str:
    if not bugs:
        return "pending"
    if all(b.get("kdtestStatusText") == "已失效" for b in bugs):
        return "expired"
    if any(
        b.get("kdtestStatusText") == "验证通过" or b.get("bugStatusDisplay") == "completed"
        for b in bugs
    ):
        return "closed"
    if any(b.get("kdtestStatusText") == "已转故事" for b in bugs):
        return "converted"
    return "processing"


async def _scenario_bug_rows(
    client: PlatformClient, scenario_name: str, task: dict[str, Any]
) -> dict[str, Any]:
    task_id = task.get("taskId")
    analysis = await client.get_json(f"/api/tasks/{task_id}/bug-analysis")
    analysis = analysis.get("data", analysis) if isinstance(analysis, dict) else {}
    scripts = analysis.get("scripts") or []

    owners: dict[str, Any] = {}
    try:
        perf = await client.get_json(f"/api/tasks/{task_id}/performance")
        for script in (perf or {}).get("scriptDetails") or []:
            owners[script.get("scriptName")] = script.get("ownerName")
    except ToolCallError:
        pass

    rows, bug_total = [], 0
    for script in scripts:
        bugs = script.get("bugs") or []
        bug_total += len(bugs)
        rows.append({
            "scriptName": script.get("scriptName"),
            "owner": owners.get(script.get("scriptName")),
            "status": _SCRIPT_BUG_STATUS_TEXT[_script_bug_status(bugs)],
            "bugs": [
                {
                    "billNo": bug.get("fbillno"),
                    "status": bug.get("kdtestStatusText")
                    or _BUG_DISPLAY_TEXT.get(
                        bug.get("bugStatusDisplay"), bug.get("bugStatusDisplay")
                    ),
                    "externalNo": bug.get("fkDmpNumber"),
                    "date": bug.get("createTime"),
                }
                for bug in bugs
            ],
        })
    return {
        "scenarioName": scenario_name,
        "taskName": task.get("fname"),
        "scriptCount": len(rows),
        "bugCount": bug_total,
        "scripts": rows,
    }


async def list_scenario_bugs(
    client: PlatformClient,
    scenarios: list[str] | None = None,
    all_scenarios: bool = False,
) -> dict[str, Any]:
    tasks = _require_task_list(
        await client.get_json("/api/tasks", {"days": _BUG_LIST_DAYS}),
        "/api/tasks",
    )
    latest = _bug_list_scenarios(tasks)
    names = sorted(latest)

    requested = [s.strip() for s in (scenarios or []) if s and s.strip()]
    if not all_scenarios and not requested:
        if not names:
            return {
                "step": "scenarios",
                "scenarios": [],
                "next": "最近 30 天内没有执行过的场景，告知用户暂无 Bug 数据",
            }
        return {
            "step": "scenarios",
            "scenarios": names,
            "next": "请让用户选择要查看的场景：可选一个、多个或全部",
        }

    targets: list[str] = []
    not_found: list[Any] = []
    ambiguous: list[dict[str, Any]] = []
    if all_scenarios:
        targets = names
    else:
        for raw in scenarios or []:
            q = (raw or "").strip().lower()
            if not q:
                continue
            hit = [n for n in names if n.lower() == q] or [n for n in names if q in n.lower()]
            if not hit:
                not_found.append(raw)
            elif len(hit) > 1:
                ambiguous.append({"name": raw, "candidates": hit})
            elif hit[0] not in targets:
                targets.append(hit[0])

    results: list[dict[str, Any]] = []
    for name in targets:
        try:
            results.append(await _scenario_bug_rows(client, name, latest[name]))
        except ToolCallError as exc:
            results.append({"scenarioName": name, "error": exc.content})

    out: dict[str, Any] = {"step": "bugs", "results": results}
    if not_found:
        out["notFound"] = [
            {"name": n, "message": "最近 30 天内未找到该场景的 Bug 记录"} for n in not_found
        ]
    if ambiguous:
        out["ambiguous"] = ambiguous
        out["next"] = "部分名称匹配到多个场景，请让用户从 candidates 中确认"
    return out


# ── 统一 dispatch ───────────────────────────────────────────────────────

_TOOL_FUNCS: dict[str, Callable[..., Any]] = {
    "resolve_task_batch": resolve_task_batch,
    "get_batch_performance": get_batch_performance,
    "get_batch_script_transactions": get_batch_script_transactions,
    "list_latest_scenario_tasks": list_latest_scenario_tasks,
    "list_scenario_bugs": list_scenario_bugs,
}

# 记忆/会话/外置取回：进程内读写本地 SQLite 或内存，不走平台 REST，因此不需要 client
_MEMORY_FUNCS: dict[str, Callable[..., dict]] = {
    "memory_search": memory_tools.memory_search,
    "memory_write": memory_tools.memory_write,
    "session_search": session_tools.session_search,
    "recall_result": recall_tools.recall_result,
}

# 联网搜索走外部 HTTP，是异步函数，单独一张表
_ASYNC_TOOL_FUNCS: dict[str, Callable[..., Any]] = {
    "web_search": web_search.web_search,
}


async def dispatch(
    tool_name: str,
    args: dict[str, Any],
    *,
    client: PlatformClient | None = None,
) -> dict[str, Any]:
    """执行一次本地工具调用，返回统一结构 {ok, content, error_type, latency_ms}。"""
    started = time.perf_counter()

    def elapsed() -> int:
        return int((time.perf_counter() - started) * 1000)

    spec = catalog.get_spec(tool_name)
    func = _TOOL_FUNCS.get(tool_name)
    mem_func = _MEMORY_FUNCS.get(tool_name)
    async_func = _ASYNC_TOOL_FUNCS.get(tool_name)
    if spec is None or (func is None and mem_func is None and async_func is None):
        return {
            "ok": False,
            "content": (
                f"工具 {tool_name} 不存在。\n"
                "下一步：只调用当前工具清单中开放的工具，不要编造工具名。"
            ),
            "error_type": "not_found",
            "latency_ms": 0,
        }

    try:
        clean = spec.validate_args(args)
    except (ValidationError, ValueError) as exc:
        return {
            "ok": False,
            "content": _validation_content(tool_name, exc),
            "error_type": "validation",
            "latency_ms": elapsed(),
        }

    if mem_func is not None or async_func is not None:
        try:
            raw = async_func(**clean) if async_func is not None else mem_func(**clean)
            if asyncio.iscoroutine(raw):
                raw = await raw
        except Exception as exc:
            raw = {
                "ok": False,
                "content": _failure(
                    f"工具 {tool_name} 调用异常：{type(exc).__name__}: {exc}",
                    ["检查参数后重试，必要时换一个工具"],
                ),
                "error_type": "upstream",
            }
        ok = bool(raw.get("ok"))
        return {
            "ok": ok,
            "content": "" if raw.get("content") is None else str(raw.get("content")),
            "error_type": raw.get("error_type") if not ok else None,
            "latency_ms": elapsed(),
        }

    try:
        if client is not None:
            payload = await func(client, **clean)
        else:
            async with PlatformClient() as owned:
                payload = await func(owned, **clean)
    except ToolCallError as exc:
        return {
            "ok": False,
            "content": exc.content,
            "error_type": exc.error_type,
            "latency_ms": elapsed(),
        }
    except ValueError as exc:
        return {
            "ok": False,
            "content": _validation_content(tool_name, exc),
            "error_type": "validation",
            "latency_ms": elapsed(),
        }
    except Exception as exc:
        return {
            "ok": False,
            "content": _failure(
                f"工具 {tool_name} 调用异常：{type(exc).__name__}: {exc}",
                ["检查参数与数据源状态，必要时换一个工具"],
            ),
            "error_type": "upstream",
            "latency_ms": elapsed(),
        }

    return {
        "ok": True,
        "content": json.dumps(payload, ensure_ascii=False, default=str),
        "error_type": None,
        "latency_ms": elapsed(),
    }

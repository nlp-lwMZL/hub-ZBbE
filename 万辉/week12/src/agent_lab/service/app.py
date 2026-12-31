"""Web 服务入口：单页工作台 + 运行接口 + SSE。

启动（推荐任选一种）：
  python main.py --serve
  PYTHONPATH=src uvicorn agent_lab.service.app:app --host 127.0.0.1 --port 8620

当前为单进程内存态：会话、运行、事件保存在进程内，重启即清空；接口形状遵循
docs/api-contract.md，后续接 DB/worker 时前端不需要改。
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..common import llm
from ..harness.context import TokenCounter
from ..harness.react import PROMPT_VERSION, Trajectory
from ..providers.factory import MODES, run_with_mode
from ..skills import registry as skill_registry
from ..tools import catalog, web_search

load_dotenv()

STATIC_DIR = Path(__file__).resolve().parents[1] / "web" / "static"
TERMINAL_STATUSES = {"completed", "failed", "cancelled"}
SERVER_PROVIDER = os.getenv("AGENT_LAB_PROVIDER", "function_call")
if SERVER_PROVIDER not in MODES:
    raise ValueError(f"AGENT_LAB_PROVIDER 必须是 {', '.join(MODES)} 之一，当前为 {SERVER_PROVIDER!r}")

EVAL_GROUPS = [
    {"id": "batch_compare", "name": "批次对比", "count": 0},
    {"id": "daily_report", "name": "最新日报", "count": 0},
    {"id": "disambiguation", "name": "多候选消歧", "count": 0},
    {"id": "refusal", "name": "拒答边界", "count": 0},
    {"id": "write_approval", "name": "写操作确认", "count": 0},
]


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


@dataclass
class Session:
    id: str
    title: str
    created_at: str
    updated_at: str
    run_ids: list[str] = field(default_factory=list)
    memory_session_id: int | None = None


@dataclass
class Run:
    id: str
    session_id: str
    question: str
    provider: str
    model: str
    prompt_version: str
    status: str = "queued"
    created_at: str = field(default_factory=_now_iso)
    started_at: str | None = None
    ended_at: str | None = None
    final_content: str = ""
    error: str | None = None
    usage: dict[str, Any] = field(default_factory=lambda: {
        "steps": 0, "tokens_in": 0, "tokens_out": 0, "latency_ms": 0,
    })
    steps: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task | None = None
    cancel_requested: bool = False
    finalized: bool = False


SESSIONS: dict[str, Session] = {}
RUNS: dict[str, Run] = {}
_SOURCES_CACHE: dict[str, Any] | None = None
_SOURCES_CACHE_AT: float = 0.0
_SOURCES_TTL_S = 10.0


def reset_state() -> None:
    """清空内存态（测试与本地重置用）。"""
    global _SOURCES_CACHE, _SOURCES_CACHE_AT
    SESSIONS.clear()
    RUNS.clear()
    _SOURCES_CACHE = None
    _SOURCES_CACHE_AT = 0.0


# ── 事件记录 ────────────────────────────────────────────────────────────

_STEP_FIELDS = (
    "seq", "thought", "tool", "args", "observation", "ok", "error_type",
    "latency_ms", "tokens_in", "tokens_out", "artifact_id",
)


def _record_event(run: Run, event: dict[str, Any]) -> None:
    ev = dict(event)
    ev.setdefault("type", "message")
    kind = ev.get("type")

    if kind == "meta":
        if ev.get("model"):
            run.model = str(ev["model"])
        if ev.get("prompt_version"):
            run.prompt_version = str(ev["prompt_version"])
    elif kind == "step":
        run.steps.append({key: ev.get(key) for key in _STEP_FIELDS})
        run.usage["steps"] = len(run.steps)
    elif kind == "final":
        run.final_content = str(ev.get("content") or "")
    elif kind == "summary":
        for key in ("steps", "tokens_in", "tokens_out", "latency_ms"):
            if ev.get(key) is not None:
                run.usage[key] = ev[key]

    run.events.append(ev)
    run.changed.set()


def _finish_run(run: Run, status: str, *, latency_ms: int | None = None) -> None:
    if run.finalized:
        return
    run.status = status
    if latency_ms is not None:
        run.usage["latency_ms"] = latency_ms
    if not run.ended_at:
        run.ended_at = _now_iso()
    run.finalized = True
    _record_event(run, {"type": "end", "status": status})
    sess = SESSIONS.get(run.session_id)
    if sess:
        sess.updated_at = _now_iso()


def _finalize_cancelled(run: Run, latency_ms: int = 0) -> None:
    if run.finalized:
        return
    _record_event(run, {"type": "cancelled"})
    _finish_run(run, "cancelled", latency_ms=latency_ms)


# ── 运行执行 ────────────────────────────────────────────────────────────

def _history_for(run: Run) -> list[dict[str, str]]:
    sess = SESSIONS.get(run.session_id)
    if not sess:
        return []
    history: list[dict[str, str]] = []
    for prev_id in sess.run_ids:
        if prev_id == run.id:
            continue
        prev = RUNS.get(prev_id)
        if prev and prev.status == "completed" and prev.final_content:
            history.append({"role": "user", "content": prev.question})
            history.append({"role": "assistant", "content": prev.final_content})
    return history


def _llm_error_message(exc: llm.LLMError) -> tuple[str, str]:
    if exc.code == "config":
        return "llm_config", "模型未配置：请在 .env 中设置 LLM_API_KEY 后重启服务。"
    if exc.code == "timeout":
        return "llm_timeout", f"模型调用超时：{exc.message}"
    return exc.code or "llm_error", f"模型调用失败（{exc.code}）：{exc.message}"


async def _execute_run(run: Run) -> None:
    run.status = "running"
    run.started_at = _now_iso()
    sess = SESSIONS.get(run.session_id)
    if sess:
        sess.updated_at = run.started_at
    history = _history_for(run)
    started = time.perf_counter()

    def emit(event: dict[str, Any]) -> None:
        _record_event(run, event)

    def elapsed_ms() -> int:
        return int((time.perf_counter() - started) * 1000)

    try:
        traj: Trajectory = await run_with_mode(
            run.question,
            run.provider,
            emit=emit,
            history=history or None,
            session_id=sess.memory_session_id if sess else None,
        )
    except asyncio.CancelledError:
        _finalize_cancelled(run, elapsed_ms())
        return
    except llm.LLMError as exc:
        partial = getattr(exc, "partial_trajectory", None)
        if sess and partial is not None and partial.memory_session_id is not None:
            sess.memory_session_id = partial.memory_session_id
        code, message = _llm_error_message(exc)
        run.error = message
        _record_event(run, {"type": "error", "code": code, "message": message})
        _finish_run(run, "failed", latency_ms=elapsed_ms())
        return
    except Exception as exc:
        partial = getattr(exc, "partial_trajectory", None)
        if sess and partial is not None and partial.memory_session_id is not None:
            sess.memory_session_id = partial.memory_session_id
        message = f"{type(exc).__name__}: {exc}"
        run.error = message
        _record_event(run, {"type": "error", "code": "upstream", "message": message})
        _finish_run(run, "failed", latency_ms=elapsed_ms())
        return

    if run.finalized:
        return
    if sess and traj.memory_session_id is not None:
        sess.memory_session_id = traj.memory_session_id
    run.model = traj.model or run.model
    run.prompt_version = traj.prompt_version or run.prompt_version
    run.final_content = traj.final_answer
    run.steps = [step.to_dict() for step in traj.steps] or run.steps
    run.usage = {
        "steps": len(traj.steps),
        "tokens_in": traj.tokens_in,
        "tokens_out": traj.tokens_out,
        "latency_ms": traj.latency_ms,
    }
    _finish_run(run, "completed")


# ── 数据源探测 ──────────────────────────────────────────────────────────

async def _probe_test_agent(client: httpx.AsyncClient) -> dict[str, Any]:
    base = os.getenv("TEST_AGENT_BASE_URL", "http://localhost:8586/test-agent").rstrip("/")
    started = time.perf_counter()
    headers = {"X-Request-Id": uuid.uuid4().hex}
    token = os.getenv("SERVICE_TOKEN") or os.getenv("EXECUTOR_SHARED_SECRET")
    if token:
        headers["X-Service-Token"] = token
    try:
        resp = await client.get(f"{base}/api/tasks", params={"days": 0}, headers=headers)
        latency = int((time.perf_counter() - started) * 1000)
        if resp.status_code == 200:
            return {"id": "test-agent", "name": "test-agent", "url": base, "ok": True,
                    "latency_ms": latency, "detail": "REST 可达"}
        if resp.status_code in (401, 403):
            return {"id": "test-agent", "name": "test-agent", "url": base, "ok": False,
                    "latency_ms": latency, "detail": f"鉴权失败（HTTP {resp.status_code}），检查 SERVICE_TOKEN"}
        return {"id": "test-agent", "name": "test-agent", "url": base, "ok": False,
                "latency_ms": latency, "detail": f"HTTP {resp.status_code}"}
    except Exception as exc:
        return {"id": "test-agent", "name": "test-agent", "url": base, "ok": False,
                "detail": f"不可达：{type(exc).__name__}"}


async def _probe_test_admin(client: httpx.AsyncClient) -> dict[str, Any]:
    base = os.getenv("TEST_ADMIN_BASE_URL", "http://localhost:8588").rstrip("/")
    started = time.perf_counter()
    try:
        resp = await client.get(base)
        latency = int((time.perf_counter() - started) * 1000)
        ok = resp.status_code < 500
        return {"id": "test-admin", "name": "test-admin", "url": base, "ok": ok,
                "latency_ms": latency, "detail": f"REST 可达（HTTP {resp.status_code}）" if ok else f"HTTP {resp.status_code}"}
    except Exception as exc:
        return {"id": "test-admin", "name": "test-admin", "url": base, "ok": False,
                "detail": f"不可达：{type(exc).__name__}"}


async def _probe_mcp() -> dict[str, Any]:
    url = os.getenv("MCP_URL", "http://127.0.0.1:8600/mcp")
    parsed = urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    started = time.perf_counter()
    writer = None
    try:
        _, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=2.0)
        latency = int((time.perf_counter() - started) * 1000)
        return {
            "id": "test-mcp", "name": "test-mcp", "url": url, "ok": True,
            "latency_ms": latency, "detail": "端口可达 · 工具清单按目录展示",
            "tools": catalog.source_tools(),
        }
    except Exception as exc:
        suffix = "当前模式不依赖它" if SERVER_PROVIDER != "mcp" else "MCP 模式依赖该服务"
        return {"id": "test-mcp", "name": "test-mcp", "url": url, "ok": False,
                "detail": f"不可达（{type(exc).__name__}）；{suffix}"}
    finally:
        if writer is not None:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass


def _probe_llm() -> dict[str, Any]:
    key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    model = llm.get_model()
    base = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
    return {
        "id": "llm", "name": "LLM 网关", "url": base, "ok": bool(key),
        "detail": f"{model} · " + ("Key 已配置" if key else "缺少 LLM_API_KEY"),
    }


def _probe_web_search() -> dict[str, Any]:
    key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    spec = catalog.get_spec("web_search")
    return {
        "id": "web-search", "name": "DeepSeek 联网搜索", "url": web_search.BASE_URL,
        "ok": bool(key),
        "detail": "web_search · " + ("Key 已配置（与 LLM 共用）" if key else "缺少 LLM_API_KEY"),
        "tools": [spec.source_meta()] if spec else [],
    }


async def _probe_sources() -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=httpx.Timeout(3.0)) as client:
        agent, admin, mcp = await asyncio.gather(
            _probe_test_agent(client),
            _probe_test_admin(client),
            _probe_mcp(),
        )
    return {
        "checked_at": _now_iso(),
        "sources": [mcp, agent, admin, _probe_llm(), _probe_web_search()],
    }


# ── FastAPI 应用 ────────────────────────────────────────────────────────

app = FastAPI(title="agent_lab · 性能测试投研工作台")


class CreateRunReq(BaseModel):
    session_id: str | None = None
    question: str = Field(min_length=1)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "ok": True,
        "provider": SERVER_PROVIDER,
        "sessions": len(SESSIONS),
        "runs": len(RUNS),
    }


@app.get("/api/sources")
async def api_sources(refresh: int = 0) -> dict[str, Any]:
    global _SOURCES_CACHE, _SOURCES_CACHE_AT
    now = time.time()
    if refresh or _SOURCES_CACHE is None or now - _SOURCES_CACHE_AT > _SOURCES_TTL_S:
        _SOURCES_CACHE = await _probe_sources()
        _SOURCES_CACHE_AT = now
    return _SOURCES_CACHE


@app.get("/api/skills")
async def api_skills() -> dict[str, Any]:
    """技能面板：索引常驻要多少钱、正文按需要多少钱，并排给出来。"""
    counter = TokenCounter()
    items = []
    for s in skill_registry.list_skills():
        items.append({
            "name": s["name"],
            "description": s["description"],
            "when_to_use": s["when_to_use"],
            "triggers": s["triggers"],
            "version": s["version"],
            "index_tokens": counter.count(
                f"- {s['name']}：{s['description']}｜何时用：{s['when_to_use']}"
            ),
            "body_tokens": counter.count(s["body"]),
        })
    index = skill_registry.index_block()
    return {
        "index": index,
        "index_tokens": counter.count(index),
        "items": items,
        "full_tokens": sum(i["body_tokens"] for i in items),
    }


@app.get("/api/sessions")
async def api_sessions() -> dict[str, Any]:
    items = sorted(SESSIONS.values(), key=lambda s: s.updated_at, reverse=True)
    return {
        "sessions": [
            {"id": s.id, "title": s.title, "created_at": s.created_at, "updated_at": s.updated_at}
            for s in items
        ]
    }


@app.get("/api/sessions/{session_id}/runs")
async def api_session_runs(session_id: str) -> dict[str, Any]:
    if session_id not in SESSIONS:
        raise HTTPException(status_code=404, detail="会话不存在")
    runs = [RUNS[rid] for rid in SESSIONS[session_id].run_ids if rid in RUNS]
    runs.sort(key=lambda r: r.created_at, reverse=True)
    return {
        "runs": [
            {
                "id": r.id,
                "question": r.question,
                "status": r.status,
                "provider": r.provider,
                "model": r.model,
                "created_at": r.created_at,
            }
            for r in runs
        ]
    }


@app.post("/api/runs", status_code=202)
async def api_create_run(req: CreateRunReq) -> dict[str, str]:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="问题不能为空")

    session_id = req.session_id
    sess = SESSIONS.get(session_id) if session_id else None
    if sess is None:
        now = _now_iso()
        sess = Session(
            id=_new_id("ses"),
            title=question[:30],
            created_at=now,
            updated_at=now,
        )
        SESSIONS[sess.id] = sess

    run = Run(
        id=_new_id("run"),
        session_id=sess.id,
        question=question,
        provider=SERVER_PROVIDER,
        model=llm.get_model(),
        prompt_version=PROMPT_VERSION,
    )
    RUNS[run.id] = run
    sess.run_ids.append(run.id)
    sess.updated_at = run.created_at
    run.task = asyncio.create_task(_execute_run(run))
    return {"run_id": run.id, "session_id": sess.id}


def _get_run(run_id: str) -> Run:
    run = RUNS.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="运行不存在")
    return run


@app.get("/api/runs/{run_id}")
async def api_get_run(run_id: str) -> dict[str, Any]:
    run = _get_run(run_id)
    return {
        "id": run.id,
        "session_id": run.session_id,
        "question": run.question,
        "provider": run.provider,
        "model": run.model,
        "prompt_version": run.prompt_version,
        "status": run.status,
        "created_at": run.created_at,
        "started_at": run.started_at,
        "ended_at": run.ended_at,
        "final": {"content": run.final_content} if run.final_content else None,
        "usage": dict(run.usage),
        "steps": list(run.steps),
        # 完整事件流（start/meta/context/step/final/summary/end）：轨迹页据此重建
        # 「每轮组装窗口 → 工具调用 → 最终回答」的完整流程，刷新/切换会话都不丢。
        "events": list(run.events),
        "error": run.error,
    }


@app.post("/api/runs/{run_id}/cancel")
async def api_cancel_run(run_id: str) -> dict[str, bool]:
    run = _get_run(run_id)
    if run.status in TERMINAL_STATUSES:
        return {"ok": True}
    run.cancel_requested = True
    if run.task is not None and not run.task.done():
        run.task.cancel()
    _finalize_cancelled(run)
    return {"ok": True}


async def _event_stream(run: Run, start_index: int):
    idx = max(0, min(start_index, len(run.events)))
    while True:
        while idx < len(run.events):
            event = run.events[idx]
            idx += 1
            payload = json.dumps(event, ensure_ascii=False, default=str)
            yield f"id: {idx}\ndata: {payload}\n\n"
            if event.get("type") == "end":
                return
        if run.status in TERMINAL_STATUSES and idx >= len(run.events):
            return
        run.changed.clear()
        if idx < len(run.events):
            continue
        try:
            await asyncio.wait_for(run.changed.wait(), timeout=15.0)
        except (asyncio.TimeoutError, TimeoutError):
            yield ": ping\n\n"


@app.get("/api/runs/{run_id}/events")
async def api_run_events(run_id: str, last_event_id: str | None = Header(default=None, alias="Last-Event-ID")):
    run = _get_run(run_id)
    try:
        start_index = max(0, int(last_event_id or 0))
    except ValueError:
        start_index = 0
    return StreamingResponse(
        _event_stream(run, start_index),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/evals/cases")
async def api_eval_cases() -> dict[str, Any]:
    return {"groups": EVAL_GROUPS, "cases": []}


@app.get("/api/evals")
async def api_evals() -> dict[str, Any]:
    return {"experiments": []}


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

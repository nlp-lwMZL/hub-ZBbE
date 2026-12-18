"""每步落盘，debug 全靠它。

主循环只负责 emit(event dict)；本模块把事件翻译成即时控制台输出与 JSONL 轨迹文件。
事件形状与老师实现一致：start / tool_start / step / final。
"""

import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_TRACE_DIR = Path("outputs") / "traces"


class TraceEmitter:
    """一次问答一个 trace 文件；emit 可被主循环直接当回调使用。"""

    def __init__(self, *, trace_dir: str | Path | None = None) -> None:
        self._dir = Path(trace_dir) if trace_dir is not None else DEFAULT_TRACE_DIR
        self._path: Path | None = None
        self._question = ""
        self._mode = ""
        self._steps: list[dict] = []
        self._seq = 0

    def emit(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "start":
            self._start(event)
        elif kind == "tool_start":
            self._tool_start(event)
        elif kind == "step":
            self._step(event)
        elif kind == "final":
            self._final(event)

    def _new_path(self) -> Path:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        suffix = f"_{self._seq}" if self._seq else ""
        self._seq += 1
        return self._dir / f"trace_{stamp}{suffix}.jsonl"

    def _ensure_path(self) -> Path:
        if self._path is None:
            self._path = self._new_path()
        if not self._path.parent.exists():
            self._path.parent.mkdir(parents=True)
        return self._path

    def _start(self, event: dict) -> None:
        self._question = event.get("question", "") or ""
        self._mode = event.get("mode", "") or ""
        self._steps = []
        print(f"[trace] 问题: {self._question}")
        print(f"[trace] 模式: {self._mode}")
        self._path = None
        self._path = self._ensure_path()
        self._path.touch(exist_ok=True)
        print(f"[trace] 轨迹文件: {self._path}")

    def _tool_start(self, event: dict) -> None:
        print(
            f"[tool_start] step: {event.get('step')}  tool: {event.get('tool', '')}  "
            f"args: {event.get('args', {})}"
        )

    @staticmethod
    def _as_dict(value: Any) -> dict:
        if hasattr(value, "to_dict"):
            return value.to_dict()
        return dict(value)

    def _step(self, event: dict) -> None:
        step = self._as_dict(event["step"])
        n = step.get("step")
        print(f"[step {n}] thought: {step.get('thought', '')}")
        print(f"[step {n}] tool: {step.get('tool', '')}  args: {step.get('args', {})}")
        print(f"[step {n}] observation: {step.get('observation', '')}")
        print(
            f"[step {n}] error_type: {step.get('error_type')}  "
            f"latency_ms: {step.get('latency_ms', 0)}  tokens: {step.get('tokens', {})}"
        )
        self._steps.append(step)
        with self._ensure_path().open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(step, ensure_ascii=False) + "\n")

    def _final(self, event: dict) -> None:
        trajectory = self._as_dict(event["trajectory"]) if "trajectory" in event else {}

        def pick(key: str, default: Any) -> Any:
            if key in event:
                return event[key]
            return trajectory.get(key, default)

        final_answer = pick("final_answer", "") or ""
        question = pick("question", self._question)
        mode = pick("mode", self._mode)
        total_ms = pick("total_ms", 0)
        total_tokens = pick("total_tokens", {})
        step_count = pick("step_count", len(self._steps))
        error_count = pick(
            "error_count", sum(1 for step in self._steps if not step.get("ok", True))
        )

        print(f"[final] 答案: {final_answer}")
        print(
            f"[final] 统计: step_count: {step_count}  error_count: {error_count}  "
            f"total_ms: {total_ms}  total_tokens: {total_tokens}"
        )
        summary = {
            "type": "final",
            "question": question,
            "mode": mode,
            "final_answer": final_answer,
            "total_ms": total_ms,
            "total_tokens": total_tokens,
            "step_count": step_count,
            "error_count": error_count,
        }
        with self._ensure_path().open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(summary, ensure_ascii=False) + "\n")


def make_emit(*, trace_dir: str | Path | None = None) -> Callable[[dict], None]:
    """造一个可直接交给 run_agent 的 emit 回调。"""
    return TraceEmitter(trace_dir=trace_dir).emit


_default_emitter: TraceEmitter | None = None


def emit(event: dict) -> None:
    """模块级默认 emit；每个 start 事件开启一份新的问答级 trace 文件。"""
    global _default_emitter
    if event.get("type") == "start" or _default_emitter is None:
        _default_emitter = TraceEmitter()
    _default_emitter.emit(event)

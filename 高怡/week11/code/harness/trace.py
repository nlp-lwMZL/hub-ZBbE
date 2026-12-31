"""轨迹记录器。

JSON Lines 格式——每行一个完整 JSON 对象，流式追加写入。
每条轨迹条目的通用字段：
  step_id   : int   所属 agent 步骤序号（从 0 开始）
  type      : str   条目类型：system / user / model_in / model_out / tool_call / tool_return / error / final
  timestamp : str   ISO-8601，UTC
  elapsed_ms: float 本条处理耗时（毫秒，精确到 1ms）
  payload   : any   类型相关的详细内容

真实可信要求：
- elapsed_ms 用 perf_counter 测，不做四舍五入到秒
- payload 原样记录，model 输入输出完整保留（包括 tool_calls 数组）
- 异常信息完整记录 traceback
"""
from __future__ import annotations

import json
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TraceRecorder:
    def __init__(self, output_path: str | Path | None = None, echo: bool = False) -> None:
        """
        Args:
            output_path: JSONL 输出路径。None 表示只在内存累计，不落盘（调试用）。
            echo: 是否同时 print 到 stdout（方便运行时观察）。
        """
        self._path = Path(output_path) if output_path else None
        self._echo = echo
        self._fh: TextIO | None = None
        self._entries: list[dict[str, Any]] = []
        self._start_time = time.perf_counter()

        # 句柄从构造开到 close() 为止，生命周期跟 agent 走，不跟单次 run 走：
        # 交互模式下同一个 agent 连跑多轮，轨迹必须落在同一个文件里。
        if self._path:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self._path, "a", encoding="utf-8")

    # ---------- 核心 ----------

    def _write(self, entry: dict[str, Any]) -> None:
        self._entries.append(entry)
        line = json.dumps(entry, ensure_ascii=False, default=str)
        if self._fh:
            self._fh.write(line + "\n")
            self._fh.flush()  # 每条都 flush，保证进程崩溃也不丢
        if self._echo:
            print(f"[trace step={entry['step_id']} type={entry['type']}] {entry.get('timestamp', '')}  "
                  f"elapsed={entry['elapsed_ms']}ms  payload_keys={list(entry['payload'].keys()) if isinstance(entry['payload'], dict) else type(entry['payload']).__name__}")

    # ---------- 条目生成 ----------

    def record(self, step_id: int, entry_type: str, payload: Any, elapsed_ms: float = 0.0) -> None:
        self._write({
            "step_id": step_id,
            "type": entry_type,
            "timestamp": _now_iso(),
            "elapsed_ms": round(float(elapsed_ms), 3),
            "payload": payload,
        })

    # ---------- 带计时的便捷方法 ----------

    def timed_record(self, step_id: int, entry_type: str, payload_fn) -> Any:
        """包一层：执行 payload_fn（返回 payload），自动计时。返回 payload_fn 的返回值。"""
        t0 = time.perf_counter()
        try:
            payload = payload_fn()
        except Exception as e:
            elapsed = (time.perf_counter() - t0) * 1000
            self.record(step_id, "error", {
                "type": entry_type,
                "exception_type": type(e).__name__,
                "message": str(e),
                "traceback": traceback.format_exc(),
            }, elapsed)
            raise
        elapsed = (time.perf_counter() - t0) * 1000
        self.record(step_id, entry_type, payload, elapsed)
        return payload

    # ---------- 生命周期 ----------

    def close(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None

    @property
    def elapsed_total_ms(self) -> float:
        return (time.perf_counter() - self._start_time) * 1000

    @property
    def path(self) -> str | None:
        return str(self._path) if self._path else None

    @property
    def entries(self) -> list[dict[str, Any]]:
        """已记录条目的快照（评测/调试用；返回新列表，调用方改不坏内部状态）。"""
        return list(self._entries)

    def summary(self) -> dict[str, Any]:
        total_by_type: dict[str, int] = {}
        for e in self._entries:
            total_by_type[e["type"]] = total_by_type.get(e["type"], 0) + 1
        return {
            "total_entries": len(self._entries),
            "by_type": total_by_type,
            "wall_time_ms": round(self.elapsed_total_ms, 3),
            "output_path": self.path,
        }


class TimingContext:
    """简易计时上下文管理器，用于包裹一段代码取 elapsed_ms。"""

    def __init__(self) -> None:
        self._t0 = 0.0
        self.elapsed_ms = 0.0

    def __enter__(self) -> "TimingContext":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.elapsed_ms = round((time.perf_counter() - self._t0) * 1000, 3)

"""
统一的轨迹格式（移植自课程 common/trajectory.py）。

为什么轨迹要和接入方式无关：
  前端展示、评测脚本、问题诊断都读同一份结构。
  如果 Function Call / CLI / MCP 各写一份日志格式，后面每加一种方式就翻倍。

这个项目的额外用途：**证明 Agent 没乱调工具**。
每一步的 thought / tool / args / observation / ok / latency 都留着，
面试时可以说"我有完整轨迹可回放"，而不是"模型说它调了"。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

ERROR_TYPES = ("exec_error", "empty", "timeout", "bad_args")


@dataclass
class Step:
    step: int
    thought: str = ""
    tool: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    observation: str = ""
    ok: bool = True
    error_type: str | None = None
    latency_ms: int = 0
    tokens: dict[str, int] = field(default_factory=dict)
    source_type: str = ""  # ★ 本项目新增：这次观察来自本地库还是 web

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Trajectory:
    question: str
    mode: str
    steps: list[Step] = field(default_factory=list)
    final_answer: str = ""
    total_ms: int = 0
    total_tokens: dict[str, int] = field(default_factory=dict)

    def add(self, step: Step) -> None:
        self.steps.append(step)

    @property
    def step_count(self) -> int:
        return len(self.steps)

    @property
    def error_count(self) -> int:
        return sum(1 for s in self.steps if not s.ok)

    @property
    def tools_used(self) -> list[str]:
        return [s.tool for s in self.steps]

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "mode": self.mode,
            "steps": [s.to_dict() for s in self.steps],
            "final_answer": self.final_answer,
            "total_ms": self.total_ms,
            "total_tokens": self.total_tokens,
            "step_count": self.step_count,
            "error_count": self.error_count,
            "tools_used": self.tools_used,
        }

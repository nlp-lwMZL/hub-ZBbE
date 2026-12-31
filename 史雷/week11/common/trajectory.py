"""
统一的轨迹（trajectory）格式。

为什么三种接入方式（Function Call / CLI / MCP）要共用同一份结构：
  前端只有一套，评测脚本也只有一套。若每种方式各写一份日志格式，
  前端要写三个渲染分支、评测要写三套解析，后面每加一种接入方式就再翻一倍。
"""

from dataclasses import dataclass, field, asdict
from typing import Any

# 工具失败的三种类型。课上要专门演示这三种，所以定成有限枚举而不是自由文本。
ERROR_TYPES = ("exec_error", "empty", "timeout")


@dataclass
class Step:
    """一次「模型决策 → 工具执行 → 拿到观察」的完整往返。"""
    step: int
    thought: str = ""
    tool: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    observation: str = ""
    ok: bool = True
    error_type: str | None = None
    latency_ms: int = 0
    tokens: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Trajectory:
    """一次完整问答的轨迹。"""
    question: str
    mode: str
    steps: list[Step] = field(default_factory=list)
    final_answer: str = ""
    total_ms: int = 0
    total_tokens: dict[str, int] = field(default_factory=dict)
    # 上下文账本：本轮最终一次的块级 token 明细（界面上的预算条就画它）
    ledger: dict = field(default_factory=dict)
    # 每一轮组装时的账本快照：画「窗口占用随轮次上升」的曲线用这个
    context_rounds: list[dict] = field(default_factory=list)
    # 本次运行最终的消息序列（role/content/kind/tool_name），给录制与回放用。
    # 只存这五个字段：tool_calls 里那些 id 对回放没有意义，存了反而把文件撑大。
    turns: list[dict] = field(default_factory=list)
    # 原始 Turn 对象（带 tool_call_id / tool_calls）。多轮会话续接必须用它：
    # 服务端要把整段历史原样回传给接口，而 tool 消息缺了 tool_call_id 会被判 400。
    # 不进 to_dict——Turn 是运行时对象，不是可序列化的日志格式。
    raw_turns: list = field(default_factory=list)

    def add(self, step: Step) -> None:
        self.steps.append(step)

    @property
    def step_count(self) -> int:
        return len(self.steps)

    @property
    def error_count(self) -> int:
        return sum(1 for s in self.steps if not s.ok)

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
            "ledger": self.ledger,
            "context_rounds": self.context_rounds,
            "turns": self.turns,
        }

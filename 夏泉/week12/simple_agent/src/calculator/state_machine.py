"""极简有限状态机（FSM）。

只负责三件事：

1. 维护「当前状态」；
2. 校验某个「事件」在「当前状态」下是否合法，合法则迁移到目标状态；
3. 记录每一次迁移的轨迹，便于调试和演示。

状态与事件都是任意可哈希对象（本项目里用 StrEnum），因此这个模块
不依赖任何业务逻辑，可以被别的 Agent / 工作流直接复用。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Hashable, Iterable

__all__ = [
    "StateMachine",
    "Transition",
    "TransitionStep",
    "StateMachineError",
    "InvalidTransition",
]


class StateMachineError(Exception):
    """状态机相关错误的基类。"""


def _label(value: Any) -> str:
    """尽量用人类可读的名字描述状态/事件。"""
    for attr in ("name", "value"):
        text = getattr(value, attr, None)
        if isinstance(text, str) and text:
            return text
    return str(value)


class InvalidTransition(StateMachineError):
    """当前状态不接受该事件（即迁移表里没有这条规则）。"""

    def __init__(self, source: Any, event: Any, allowed: Iterable[Any] = ()) -> None:
        self.source = source
        self.event = event
        self.allowed = list(allowed)
        if self.allowed:
            hint = f"，当前可用事件：{[_label(item) for item in self.allowed]}"
        else:
            hint = "，当前状态没有可用的迁移"
        super().__init__(f"状态 {_label(source)} 不接受事件 {_label(event)}{hint}")


@dataclass(frozen=True)
class Transition:
    """一条迁移规则：(source, event) -> target。"""

    source: Hashable
    event: Hashable
    target: Hashable


@dataclass(frozen=True)
class TransitionStep:
    """一次真实发生的迁移记录。"""

    source: Hashable
    event: Hashable
    target: Hashable


class StateMachine:
    """由「迁移表」驱动的确定性状态机。

    迁移表的优先级高于代码里的 if/else：凡是表里没有的组合，一律抛
    :class:`InvalidTransition`，从而把「非法状态流转」变成可测试的错误。
    """

    def __init__(
        self,
        initial: Hashable,
        transitions: Iterable[Transition],
        *,
        name: str = "fsm",
        states: Iterable[Hashable] | None = None,
    ) -> None:
        self.name = name
        self._initial = initial
        self._state = initial
        self._table: dict[tuple[Hashable, Hashable], Hashable] = {}

        known: set[Hashable] = set(states or ())
        known.add(initial)
        for rule in transitions:
            key = (rule.source, rule.event)
            if key in self._table:
                raise ValueError(
                    f"重复的迁移规则：{_label(rule.source)} --{_label(rule.event)}-->"
                )
            self._table[key] = rule.target
            known.add(rule.source)
            known.add(rule.target)

        self._states: frozenset[Hashable] = frozenset(known)
        self._history: list[TransitionStep] = []
        self._listeners: list[Callable[[TransitionStep, dict[str, Any]], None]] = []

    # ------------------------------------------------------------------ 只读属性
    @property
    def state(self) -> Hashable:
        """当前状态。"""
        return self._state

    @property
    def initial(self) -> Hashable:
        """初始状态。"""
        return self._initial

    @property
    def states(self) -> frozenset[Hashable]:
        """全部已知状态。"""
        return self._states

    @property
    def history(self) -> tuple[TransitionStep, ...]:
        """本次运行发生过的全部迁移。"""
        return tuple(self._history)

    # ------------------------------------------------------------------ 查询
    def can(self, event: Hashable) -> bool:
        """当前状态是否接受该事件。"""
        return (self._state, event) in self._table

    def events(self, state: Hashable | None = None) -> list[Hashable]:
        """某个状态（默认当前状态）可用的全部事件。"""
        current = self._state if state is None else state
        return [event for (source, event) in self._table if source == current]

    def path(self) -> list[Hashable]:
        """按顺序返回走过的状态列表，例如 [idle, thinking, acting, ...]。"""
        if not self._history:
            return [self._state]
        return [self._history[0].source, *(step.target for step in self._history)]

    # ------------------------------------------------------------------ 迁移
    def fire(self, event: Hashable, **payload: Any) -> Hashable:
        """触发事件并迁移到目标状态，返回新状态。"""
        key = (self._state, event)
        if key not in self._table:
            raise InvalidTransition(self._state, event, self.events())

        step = TransitionStep(source=self._state, event=event, target=self._table[key])
        self._state = step.target
        self._history.append(step)

        for listener in self._listeners:
            listener(step, payload)
        return self._state

    def reset(self, state: Hashable | None = None) -> Hashable:
        """回到初始状态（或指定状态），并清空轨迹。"""
        self._state = self._initial if state is None else state
        self._history.clear()
        return self._state

    def bind(self, listener: Callable[[TransitionStep, dict[str, Any]], None]) -> None:
        """注册迁移监听器，用于日志、埋点、UI 刷新等。"""
        self._listeners.append(listener)

    # ------------------------------------------------------------------ 展示
    def to_mermaid(self) -> str:
        """导出 Mermaid stateDiagram，方便画到文档里。"""
        lines = ["stateDiagram-v2"]
        for (source, event), target in self._table.items():
            lines.append(f"    {_label(source)} --> {_label(target)}: {_label(event)}")
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover - 仅调试用
        return f"<StateMachine {self.name} state={_label(self._state)}>"

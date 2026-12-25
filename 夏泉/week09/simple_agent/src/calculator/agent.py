"""基于状态机驱动的极简 Agent。

整个运行过程就是这台状态机：

    idle --START--> thinking --TOOL_CALL--> acting --TOOL_RESULT--> observing
                      |  ^                                            |
                      |  +----------------- OBSERVED ----------------+
                      |
                      +--FINAL--> answering --ANSWERED--> done

    出错时 thinking / acting --FAIL--> error；done 与 error 收到 RESET 回到 idle。

Agent 本身只负责「按状态做事」，具体想做什么由 :class:`Policy` 决定。
默认的 :class:`RuleBasedPolicy` 用正则从问题里抠算式，所以整个例子
不依赖任何模型或网络就能跑；要接大模型，只要实现同样的 ``decide()``。
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Callable, Protocol

from .state_machine import StateMachine, StateMachineError, Transition
from .tools import ALLOWED_IDENTIFIERS, ToolRegistry, ToolNotFound

__all__ = [
    "Agent",
    "AgentEvent",
    "AgentState",
    "Context",
    "Decision",
    "Observation",
    "Policy",
    "RuleBasedPolicy",
    "RunResult",
    "ToolCall",
    "TRANSITIONS",
    "extract_expression",
]


# --------------------------------------------------------------------------- 状态与事件
class AgentState(StrEnum):
    """Agent 的生命周期状态。"""

    IDLE = "idle"  # 空闲，等待新问题
    THINKING = "thinking"  # 决策：调用工具，还是直接回答
    ACTING = "acting"  # 执行工具
    OBSERVING = "observing"  # 记录工具结果
    ANSWERING = "answering"  # 组织最终答案
    DONE = "done"  # 本轮结束
    ERROR = "error"  # 出错终止


class AgentEvent(StrEnum):
    """驱动状态迁移的事件。"""

    START = "START"
    TOOL_CALL = "TOOL_CALL"
    FINAL = "FINAL"
    TOOL_RESULT = "TOOL_RESULT"
    OBSERVED = "OBSERVED"
    ANSWERED = "ANSWERED"
    FAIL = "FAIL"
    RESET = "RESET"


TRANSITIONS: tuple[Transition, ...] = (
    Transition(AgentState.IDLE, AgentEvent.START, AgentState.THINKING),
    Transition(AgentState.THINKING, AgentEvent.TOOL_CALL, AgentState.ACTING),
    Transition(AgentState.THINKING, AgentEvent.FINAL, AgentState.ANSWERING),
    Transition(AgentState.THINKING, AgentEvent.FAIL, AgentState.ERROR),
    Transition(AgentState.ACTING, AgentEvent.TOOL_RESULT, AgentState.OBSERVING),
    Transition(AgentState.ACTING, AgentEvent.FAIL, AgentState.ERROR),
    Transition(AgentState.OBSERVING, AgentEvent.OBSERVED, AgentState.THINKING),
    Transition(AgentState.ANSWERING, AgentEvent.ANSWERED, AgentState.DONE),
    Transition(AgentState.DONE, AgentEvent.RESET, AgentState.IDLE),
    Transition(AgentState.ERROR, AgentEvent.RESET, AgentState.IDLE),
)


# --------------------------------------------------------------------------- 数据结构
@dataclass(frozen=True)
class ToolCall:
    """一次工具调用请求。"""

    tool: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Decision:
    """策略的输出：要么（一批）工具调用，要么最终答案，二选一。"""

    tool_calls: tuple[ToolCall, ...] = ()
    final: str | None = None

    def __post_init__(self) -> None:
        if bool(self.tool_calls) == (self.final is not None):
            raise ValueError("Decision 必须二选一：tool_calls 或 final")

    @property
    def tool_call(self) -> ToolCall | None:
        """第一个工具调用（只调一个的时候用起来方便）。"""
        return self.tool_calls[0] if self.tool_calls else None

    @classmethod
    def act(cls, tool: str, **arguments: Any) -> Decision:
        """「我要调用这个工具」。"""
        return cls(tool_calls=(ToolCall(tool=tool, arguments=arguments),))

    @classmethod
    def act_many(cls, *calls: ToolCall) -> Decision:
        """「我要一次调用多个工具」（模型返回并行调用时用）。"""
        return cls(tool_calls=tuple(calls))

    @classmethod
    def finish(cls, text: str) -> Decision:
        """「我可以回答了」。"""
        return cls(final=text)


@dataclass
class Observation:
    """一次工具调用的观察结果（成功或失败）。"""

    tool: str
    arguments: dict[str, Any]
    ok: bool
    value: Any = None
    error: str | None = None

    def summary(self) -> str:
        if self.ok:
            return f"{self.tool} -> {self.value!r}"
        return f"{self.tool} 失败：{self.error}"


@dataclass
class Context:
    """策略能看到的全部信息。"""

    question: str
    observations: list[Observation] = field(default_factory=list)

    @property
    def last(self) -> Observation | None:
        return self.observations[-1] if self.observations else None

    @property
    def steps(self) -> int:
        return len(self.observations)


@dataclass(frozen=True)
class RunResult:
    """一轮问答的完整结果。"""

    question: str
    answer: str
    state: AgentState
    steps: int
    history: tuple[Any, ...]
    error: str | None = None

    def transition_path(self) -> list[str]:
        """走过的状态序列，例如 ['idle', 'thinking', 'acting', ...]。"""
        path = []
        for step in self.history:
            if not path:
                path.append(step.source.value)
            path.append(step.target.value)
        return path


class Policy(Protocol):
    """策略接口：给定上下文，决定下一步动作。

    想把规则策略换成大模型，只要实现这个方法即可，状态机一行都不用改。
    """

    def decide(self, context: Context) -> Decision:  # pragma: no cover - 接口声明
        ...


# --------------------------------------------------------------------------- 问题 -> 算式
_POWER_PATTERNS = (
    (re.compile(r"(\d+(?:\.\d+)?)\s*的\s*平方"), r"\1**2"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*的\s*立方"), r"\1**3"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*的\s*(\d+)\s*次[方幂]"), r"\1**\2"),
)

# 注意顺序：长词必须写在短词前面（"除以" 先于 "除"）。
_WORD_OPERATORS = (
    ("除以", "/"),
    ("乘以", "*"),
    ("加上", "+"),
    ("减去", "-"),
    ("加", "+"),
    ("减", "-"),
    ("乘", "*"),
    ("除", "/"),
)

_FILLERS = sorted(
    (
        "帮我算一下",
        "帮我算一算",
        "帮我计算一下",
        "帮我计算",
        "帮我算",
        "请计算一下",
        "请计算",
        "计算一下",
        "算一下",
        "算一算",
        "计算",
        "请问",
        "告诉我",
        "的结果是",
        "的结果",
        "结果",
        "等于多少",
        "等于几",
        "是多少",
        "是几",
        "多少",
        "然后",
        "呢",
    ),
    key=len,
    reverse=True,
)

_CANDIDATE = re.compile(r"[0-9A-Za-z_.+\-*/%()\s]+")
_OPERATOR = re.compile(r"[+\-*/%^]")
_WS = re.compile(r"\s+")


def _normalize_question(text: str) -> str:
    """中文/全角/口语化 -> 近似 ASCII 算式。"""
    for pattern, replacement in _POWER_PATTERNS:
        text = pattern.sub(replacement, text)
    for source, target in _WORD_OPERATORS:
        text = text.replace(source, target)
    for filler in _FILLERS:
        text = text.replace(filler, " ")
    return _WS.sub(" ", text)


def _try_parse(text: str) -> str | None:
    """这个片段能不能当作算式解析？能就返回它。"""
    if not text or len(text) > 120:
        return None
    if not any(ch.isdigit() for ch in text):
        return None
    if not _OPERATOR.search(text) and "(" not in text:
        return None
    try:
        tree = ast.parse(text.replace("^", "**"), mode="eval")
    except SyntaxError:
        return None
    # "what is 3*4" 会被解析成比较表达式（Name `what` + is + 3*4），
    # 因此这里额外检查标识符，只放行 pi/e 和计算器支持的函数名。
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    if not names <= ALLOWED_IDENTIFIERS:
        return None
    return text


def _parseable(text: str) -> str | None:
    """先整体试，不行就丢掉前面的单词再试（兼容 "what is 3*4"）。"""
    direct = _try_parse(text)
    if direct:
        return direct
    tokens = text.split()
    for start in range(1, len(tokens)):
        candidate = " ".join(tokens[start:]).rstrip("+-*/%. ")
        found = _try_parse(candidate)
        if found:
            return found
    return None


def extract_expression(question: str) -> str | None:
    """从一句自然语言里抠出可计算的算式，抠不到返回 None。

    >>> extract_expression("帮我算一下 (12+8)*3 等于多少")
    '(12+8)*3'
    """
    if not question:
        return None
    normalized = _normalize_question(question)
    best: str | None = None
    for match in _CANDIDATE.finditer(normalized):
        candidate = match.group().strip().rstrip("+-*/%. ")
        found = _parseable(candidate)
        if found and (best is None or len(found) > len(best)):
            best = found
    return best


# --------------------------------------------------------------------------- 策略
class RuleBasedPolicy:
    """规则策略：能抠出算式就调计算器，拿到结果就组织答案。

    它同时演示了「多轮工具调用」的写法：只要观察结果还没让模型满意，
    就可以继续返回 ``Decision.act(...)``，状态机会自动再走一圈。
    """

    def __init__(self, tool_name: str = "calculator") -> None:
        self.tool_name = tool_name

    def decide(self, context: Context) -> Decision:
        if context.last is not None:
            return self._answer_from(context.last)

        expression = extract_expression(context.question)
        if expression is None:
            return Decision.finish(
                "我目前只装了计算器工具，没在这句话里找到可计算的算式。"
                "可以试试：(12+8)*3、2的10次方、sqrt(2)*sqrt(2)。"
            )
        return Decision.act(self.tool_name, expression=expression)

    @staticmethod
    def _answer_from(observation: Observation) -> Decision:
        expression = observation.arguments.get("expression", "")
        if not observation.ok:
            reason = observation.error or "未知错误"
            return Decision.finish(f"计算出错了：{reason}（表达式：{expression}）")
        payload = observation.value or {}
        display = payload.get("display", payload.get("value"))
        return Decision.finish(f"{payload.get('expression', expression)} = {display}")


# --------------------------------------------------------------------------- Agent
class Agent:
    """状态机驱动的 Agent。

    :param registry: 工具注册表
    :param policy: 决策策略，默认 :class:`RuleBasedPolicy`
    :param max_steps: 单轮最多允许调用几次工具（防止策略死循环）
    :param verbose: 是否打印状态迁移轨迹
    """

    def __init__(
        self,
        registry: ToolRegistry,
        policy: Policy | None = None,
        *,
        max_steps: int = 5,
        verbose: bool = False,
        printer: Callable[[str], None] = print,
    ) -> None:
        self.registry = registry
        self.policy: Policy = policy or RuleBasedPolicy()
        self.max_steps = max(1, max_steps)
        self.verbose = verbose
        self._print = printer

        self._fsm = StateMachine(AgentState.IDLE, TRANSITIONS, name="agent")
        self._fsm.bind(self._on_transition)

        self._pending: tuple[ToolCall, ...] = ()
        self._answer: str | None = None
        self._error: str | None = None

    # ------------------------------------------------------------------ 属性
    @property
    def state(self) -> AgentState:
        return self._fsm.state  # type: ignore[return-value]

    @property
    def fsm(self) -> StateMachine:
        return self._fsm

    # ------------------------------------------------------------------ 主循环
    def run(self, question: str) -> RunResult:
        """跑一轮问答，返回包含答案与状态轨迹的结果。"""
        self._fsm.reset()
        self._pending = ()
        self._answer = None
        self._error = None

        context = Context(question=(question or "").strip(), observations=[])
        self._fsm.fire(AgentEvent.START)

        while self._fsm.state not in (AgentState.DONE, AgentState.ERROR):
            state = self._fsm.state
            if state is AgentState.THINKING:
                self._step_think(context)
            elif state is AgentState.ACTING:
                self._step_act(context)
            elif state is AgentState.OBSERVING:
                self._fsm.fire(AgentEvent.OBSERVED)
            elif state is AgentState.ANSWERING:
                self._fsm.fire(AgentEvent.ANSWERED)
            else:
                raise StateMachineError(f"运行到了未处理的状态：{state}")

        answer = self._answer if self._answer is not None else f"抱歉，运行失败：{self._error}"
        return RunResult(
            question=context.question,
            answer=answer,
            state=self.state,
            steps=len(context.observations),
            history=self._fsm.history,
            error=self._error,
        )

    # ------------------------------------------------------------------ 各状态的行为
    def _step_think(self, context: Context) -> None:
        try:
            decision = self.policy.decide(context)
        except Exception as exc:  # noqa: BLE001 - 策略崩了也不能让状态机乱掉
            self._fail(f"策略执行异常：{type(exc).__name__}: {exc}")
            return

        if not isinstance(decision, Decision):
            self._fail(f"策略返回值不合法：{decision!r}")
            return

        if not decision.tool_calls:
            self._answer = decision.final
            if self.verbose:
                self._log(f"(thinking) 直接回答：{decision.final}")
            self._fsm.fire(AgentEvent.FINAL)
            return

        if context.steps + len(decision.tool_calls) > self.max_steps:
            self._fail(f"工具调用次数超过上限（{self.max_steps} 次）")
            return

        self._pending = decision.tool_calls
        if self.verbose:
            for call in decision.tool_calls:
                self._log(f"(thinking) 调用工具 {call.tool}({call.arguments})")
        self._fsm.fire(AgentEvent.TOOL_CALL)

    def _step_act(self, context: Context) -> None:
        calls = self._pending
        if not calls:
            self._fail("内部错误：没有待执行的工具调用")
            return
        self._pending = ()

        for call in calls:
            observation = self._execute(call)
            context.observations.append(observation)
            if self.verbose:
                self._log(f"(acting) 观察：{observation.summary()}")
        self._fsm.fire(AgentEvent.TOOL_RESULT)

    def _execute(self, call: ToolCall) -> Observation:
        if not isinstance(call.arguments, dict):
            return Observation(call.tool, {}, False, None, "工具参数必须是 dict")
        try:
            tool = self.registry.get(call.tool)
        except ToolNotFound as exc:
            return Observation(call.tool, dict(call.arguments), False, None, str(exc))
        result = tool.run(**call.arguments)
        return Observation(
            tool=call.tool,
            arguments=dict(call.arguments),
            ok=result.ok,
            value=result.value,
            error=result.error,
        )

    # ------------------------------------------------------------------ 辅助
    def _fail(self, reason: str) -> None:
        self._error = reason
        self._pending = ()
        if self.verbose:
            self._log(f"!! {reason}")
        if self._fsm.can(AgentEvent.FAIL):
            self._fsm.fire(AgentEvent.FAIL)

    def _on_transition(self, step: Any, payload: dict[str, Any]) -> None:
        if self.verbose:
            self._log(
                f"[{step.source.value}] --{step.event.value}--> [{step.target.value}]"
            )

    def _log(self, message: str) -> None:
        self._print(f"  {message}")

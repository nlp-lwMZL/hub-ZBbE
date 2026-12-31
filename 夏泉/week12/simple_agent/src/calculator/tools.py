"""工具注册表 + 计算器工具。

设计要点：

* :class:`Tool` 是一个自描述的「函数 + JSON Schema」，既给 Agent 调用，
  也能直接 dump 成 LLM 的 function-calling 描述；
* :class:`ToolRegistry` 负责按名字注册/查找工具，重名直接报错；
* 计算器用 ``ast`` 白名单求值，**不使用 eval**，因此 ``__import__``、
  属性访问、下标、lambda 等一律被拒绝；
* 联网搜索工具在 :mod:`calculator.web_search`，默认注册表会把两个工具都装上；
* 传入 ``subagent_policy_factory`` 时还会注册 ``subagent`` 工具（见
  :mod:`calculator.subagent`），让主代理可以派发子代理。
"""

from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Iterator

if TYPE_CHECKING:  # pragma: no cover - 仅用于类型标注，避免与 agent 循环导入
    from .agent import Policy

__all__ = [
    "Tool",
    "ToolError",
    "ToolNotFound",
    "ToolAlreadyRegistered",
    "ToolRegistry",
    "ToolResult",
    "calculate",
    "CALCULATOR",
    "build_default_registry",
    "format_number",
]


# --------------------------------------------------------------------------- 异常
class ToolError(Exception):
    """工具执行失败（属于「可预期的业务错误」）。"""


class ToolNotFound(ToolError):
    """注册表里没有这个工具。"""


class ToolAlreadyRegistered(ToolError):
    """同名的工具已经注册过。"""


# --------------------------------------------------------------------------- 结果
@dataclass(frozen=True)
class ToolResult:
    """一次工具调用的结果，成功/失败都用它表达，便于 Agent 统一处理。"""

    tool: str
    ok: bool
    value: Any = None
    error: str | None = None

    def __str__(self) -> str:
        if self.ok:
            return f"{self.tool} -> {self.value!r}"
        return f"{self.tool} !! {self.error}"


# --------------------------------------------------------------------------- 工具
@dataclass(frozen=True)
class Tool:
    """一个可被 Agent 调用的工具。"""

    name: str
    description: str
    handler: Callable[..., Any]
    parameters: dict[str, Any] = field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )

    def schema(self) -> dict[str, Any]:
        """函数调用的 schema（OpenAI / DeepSeek 的 tools 字段格式）。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def run(self, **arguments: Any) -> ToolResult:
        """执行工具，永远返回 :class:`ToolResult`，不向调用方抛异常。"""
        missing = [key for key in self.parameters.get("required", []) if key not in arguments]
        if missing:
            return ToolResult(self.name, ok=False, error=f"缺少必需参数：{', '.join(missing)}")
        try:
            return ToolResult(self.name, ok=True, value=self.handler(**arguments))
        except ToolError as exc:
            return ToolResult(self.name, ok=False, error=str(exc))
        except Exception as exc:  # noqa: BLE001 - 兜底，保证工具层不炸穿 Agent
            return ToolResult(self.name, ok=False, error=f"{type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------- 注册表
class ToolRegistry:
    """工具注册表：名字 -> 工具。"""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    # 注册
    def register(self, tool: Tool) -> Tool:
        if tool.name in self._tools:
            raise ToolAlreadyRegistered(f"工具 {tool.name!r} 已注册")
        self._tools[tool.name] = tool
        return tool

    def tool(
        self,
        *,
        name: str,
        description: str,
        parameters: dict[str, Any] | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """装饰器写法：@registry.tool(name="calculator")。"""

        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            self.register(
                Tool(
                    name=name,
                    description=description,
                    handler=func,
                    parameters=parameters or {"type": "object", "properties": {}},
                )
            )
            return func

        return decorator

    # 查询
    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError:
            available = ", ".join(sorted(self._tools)) or "空"
            raise ToolNotFound(f"未注册的工具 {name!r}（可用：{available}）") from None

    def names(self) -> list[str]:
        return sorted(self._tools)

    def catalog(self) -> list[dict[str, Any]]:
        """全部工具的 schema 列表，可直接喂给 LLM。"""
        return [self._tools[name].schema() for name in self.names()]

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def __iter__(self) -> Iterator[Tool]:
        return iter(self._tools.values())


# --------------------------------------------------------------------------- 计算器
MAX_EXPRESSION_LEN = 200
MAX_NODES = 200
MAX_POWER_EXPONENT = 1_000
MAX_INT_DIGITS = 400

_BINOPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARYOPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_FUNCS: dict[str, Callable[..., Any]] = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
}
_CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e}

_FULLWIDTH = str.maketrans("０１２３４５６７８９", "0123456789")
_REPLACEMENTS = (("^", "**"), ("×", "*"), ("÷", "/"), ("−", "-"), ("，", ","))
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")


def _to_halfwidth(text: str) -> str:
    chars = []
    for ch in text:
        code = ord(ch)
        if 0xFF01 <= code <= 0xFF5E:  # 全角 ASCII
            chars.append(chr(code - 0xFEE0))
        elif code == 0x3000:  # 全角空格
            chars.append(" ")
        else:
            chars.append(ch)
    return "".join(chars).translate(_FULLWIDTH)


def _prepare(expression: str) -> str:
    """把用户写法的表达式规整成 Python 语法。"""
    text = _to_halfwidth(expression)
    for source, target in _REPLACEMENTS:
        text = text.replace(source, target)
    text = _THOUSANDS.sub("", text)
    return " ".join(text.split())


def format_number(value: Any) -> str:
    """把计算结果格式化成短小好看的样子。"""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        text = str(value)
        return text if len(text) <= 40 else f"{value:.6e}"
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return str(value)
        if value.is_integer() and abs(value) < 1e16:
            return str(int(value))
        return f"{value:.12g}"
    return str(value)


def _eval(node: ast.AST) -> Any:
    """递归求值，只放行白名单里的语法节点。"""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ToolError(f"只支持数字常量，收到：{node.value!r}")
        return node.value

    if isinstance(node, ast.BinOp):
        op = _BINOPS.get(type(node.op))
        if op is None:
            raise ToolError(f"不支持的运算符：{type(node.op).__name__}")
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_POWER_EXPONENT:
            raise ToolError(f"指数过大（上限 {MAX_POWER_EXPONENT}）")
        try:
            result = op(left, right)
        except ZeroDivisionError:
            raise ToolError("除数不能为 0") from None
        except OverflowError:
            raise ToolError("计算结果溢出") from None
        if isinstance(result, int) and len(str(abs(result))) > MAX_INT_DIGITS:
            raise ToolError("计算结果过大")
        return result

    if isinstance(node, ast.UnaryOp):
        op = _UNARYOPS.get(type(node.op))
        if op is None:
            raise ToolError(f"不支持的一元运算符：{type(node.op).__name__}")
        return op(_eval(node.operand))

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS:
            name = getattr(node.func, "id", type(node.func).__name__)
            raise ToolError(f"不支持的函数：{name}（可用：{', '.join(sorted(_FUNCS))}）")
        if node.keywords:
            raise ToolError("不支持关键字参数")
        func = _FUNCS[node.func.id]
        args = [_eval(arg) for arg in node.args]
        try:
            return func(*args)
        except (TypeError, ValueError, ZeroDivisionError) as exc:
            raise ToolError(f"{node.func.id}() 调用失败：{exc}") from None

    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        raise ToolError(f"未知的名称：{node.id}")

    raise ToolError(f"不支持的表达式结构：{type(node).__name__}")


def calculate(expression: str) -> dict[str, Any]:
    """安全地计算一个数学表达式。

    示例::

        >>> calculate("(12+8)*3/4")
        {'expression': '(12+8)*3/4', 'value': 15.0, 'display': '15'}
    """
    if not isinstance(expression, str) or not expression.strip():
        raise ToolError("表达式为空")
    if len(expression) > MAX_EXPRESSION_LEN:
        raise ToolError(f"表达式过长（上限 {MAX_EXPRESSION_LEN} 字符）")

    text = _prepare(expression)
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        raise ToolError(f"无法解析表达式：{expression!r}") from None
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise ToolError("表达式过于复杂")

    value = _eval(tree.body)
    return {"expression": text, "value": value, "display": format_number(value)}


CALCULATOR = Tool(
    name="calculator",
    description=(
        "计算一个数学表达式，支持 + - * / // % ** 与括号，"
        "以及 sqrt / abs / round / min / max 和常量 pi、e"
    ),
    handler=calculate,
    parameters={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "要计算的数学表达式，例如 (12+8)*3 或 sqrt(2)",
            }
        },
        "required": ["expression"],
    },
)


def _base_registry() -> ToolRegistry:
    """只含基础工具（计算器 + 联网搜索）的注册表。"""
    # 延迟导入：web_search 需要从本模块导入 Tool / ToolError，避免循环导入。
    from .web_search import WEB_SEARCH

    registry = ToolRegistry()
    registry.register(CALCULATOR)
    registry.register(WEB_SEARCH)
    return registry


def build_default_registry(
    *,
    subagent_policy_factory: Callable[[ToolRegistry], "Policy"] | None = None,
) -> ToolRegistry:
    """装好默认工具（计算器 + 联网搜索）的注册表。

    传入 ``subagent_policy_factory`` 时额外注册 ``subagent`` 工具：主代理可以把
    一个自包含的任务交给子代理执行。子代理拿到的始终是基础注册表
    （calculator + web_search），不会再包含 subagent，避免无限递归。

    :param subagent_policy_factory: ``(子代理注册表) -> 决策策略`` 的工厂，
        例如 ``lambda registry: OpenAIPolicy(config, registry)``。
    """
    registry = _base_registry()
    if subagent_policy_factory is not None:
        from .subagent import build_subagent_tool

        registry.register(build_subagent_tool(subagent_policy_factory))
    return registry

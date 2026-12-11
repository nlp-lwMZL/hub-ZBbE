"""从模型输出解析 Thought/Action"""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ParsedAction:
    """一条工具调用，以及解析阶段可能出现的失败信息。"""

    id: str
    name: str
    arguments: dict[str, Any]
    ok: bool = True
    error_type: str | None = None
    error: str | None = None


@dataclass
class ParsedMessage:
    """一次模型响应拆出的思考与动作列表。"""

    thought: str
    actions: list[ParsedAction] = field(default_factory=list)


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def parse_message(message: Any) -> ParsedMessage:
    thought = _field(message, "content", "") or ""
    actions: list[ParsedAction] = []
    for call in _field(message, "tool_calls") or []:
        function = _field(call, "function")
        raw = _field(function, "arguments", None) or "{}"
        ok = True
        error_type = None
        error = None
        try:
            arguments = dict(raw) if isinstance(raw, Mapping) else json.loads(raw)
        except (json.JSONDecodeError, TypeError) as exc:
            arguments = {}
            ok = False
            error_type = "exec_error"
            error = f"参数不是合法 JSON：{exc}"
        actions.append(
            ParsedAction(
                id=_field(call, "id", "") or "",
                name=_field(function, "name", "") or "",
                arguments=arguments,
                ok=ok,
                error_type=error_type,
                error=error,
            )
        )
    return ParsedMessage(thought=thought, actions=actions)

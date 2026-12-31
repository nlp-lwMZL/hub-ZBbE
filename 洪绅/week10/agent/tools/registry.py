import json
import re
from collections.abc import Awaitable, Callable

from jsonschema import validate

Handler = Callable[..., Awaitable[str]]


class Registry:
    def __init__(self):
        self._tools: dict[str, tuple[dict, Handler]] = {}

    def add(self, name: str, description: str, schema: dict, handler: Handler):
        if name in self._tools or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name):
            raise ValueError(f"重复或无效的工具名 {name}")
        self._tools[name] = (
            {"name": name, "description": description, "parameters": schema},
            handler,
        )

    def add_text(self, name: str, description: str, arg: str, handler: Handler):
        self.add(
            name,
            description,
            {
                "type": "object",
                "properties": {
                    arg: {"type": "string", "minLength": 1, "maxLength": 2000}
                },
                "required": [arg],
                "additionalProperties": False,
            },
            handler,
        )

    def schemas(self):
        return [
            {"type": "function", "function": spec} for spec, _ in self._tools.values()
        ]

    async def invoke(self, name: str, arguments: str) -> str:
        # 参数错误和工具失败交给模型处理，允许下一轮纠正。
        try:
            spec, handler = self._tools[name]
            args = json.loads(arguments)
            validate(args, spec["parameters"])
            result = await handler(**args)
            return result if len(result) <= 8000 else result[:8000] + "…[已截断]"
        except Exception as exc:  # noqa: BLE001 - 隔离第三方工具异常
            return f"工具错误 {type(exc).__name__} {str(exc)[:400]}"

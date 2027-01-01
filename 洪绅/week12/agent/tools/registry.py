import json
import re
from collections.abc import Awaitable, Callable

from jsonschema import validate

# 工具处理函数接收通过校验的参数，异步返回供模型读取的字符串。
Handler = Callable[..., Awaitable[str]]


class Registry:
    """按工具名管理模型可见的参数定义和本地执行函数。"""

    def __init__(self):
        """创建独立的工具映射，每个条目同时保存接口定义和异步处理函数。"""
        self._tools: dict[str, tuple[dict, Handler]] = {}

    def add(self, name: str, description: str, schema: dict, handler: Handler):
        """注册一个工具，名称重复或不符合接口命名规则时抛出 ValueError。"""
        if name in self._tools or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name):
            raise ValueError(f"重复或无效的工具名 {name}")
        self._tools[name] = (
            {"name": name, "description": description, "parameters": schema},
            handler,
        )

    def add_text(self, name: str, description: str, arg: str, handler: Handler):
        """为只有一个必填字符串参数的工具生成校验规则并注册，拒绝多余参数。"""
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

    def subset(self, names: set[str]) -> "Registry":
        """创建只包含指定已注册工具的新注册表，复用原有定义和处理函数。"""
        registry = Registry()
        registry._tools = {
            name: tool for name, tool in self._tools.items() if name in names
        }
        return registry

    def schemas(self):
        """生成模型接口需要的函数定义列表，仅包含名称、描述和参数规则。"""
        return [
            {"type": "function", "function": spec} for spec, _ in self._tools.values()
        ]

    async def invoke(self, name: str, arguments: str) -> str:
        # 参数错误和工具失败交给模型处理，允许下一轮纠正。
        """解析并校验模型给出的 JSON 参数，执行工具并限制返回长度。失败时返回可供模型纠正的错误文本。"""
        try:
            spec, handler = self._tools[name]
            args = json.loads(arguments)
            validate(args, spec["parameters"])
            result = await handler(**args)
            return result if len(result) <= 8000 else result[:8000] + "…[已截断]"
        except Exception as exc:  # noqa: BLE001 - 隔离第三方工具异常
            return f"工具错误 {type(exc).__name__} {str(exc)[:400]}"

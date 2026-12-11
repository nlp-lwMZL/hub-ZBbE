"""Function Calling Provider：三个进程内 Python 函数，schema 与函数映射同处定义。"""

import os
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any


def _get_current_time() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def _get_env_var(name: str) -> str:
    return os.getenv(name, "")


def _save_report_to_markdown(filename: str, content: str, output_dir: Path) -> str:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return str(path)

def _calculate(formula: str) -> str:
    return eval(formula)

# schema 与执行函数在同一处定义；新增工具只需要在这里加一条。
_TOOL_SPECS: dict[str, dict[str, Any]] = {
    "get_current_time": {
        "schema": {
            "type": "function",
            "function": {
                "name": "get_current_time",
                "description": "返回当前本地日期和时间。",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        "func": _get_current_time,
        "required": (),
    },
    "get_env_var": {
        "schema": {
            "type": "function",
            "function": {
                "name": "get_env_var",
                "description": "读取指定的环境变量值。",
                "parameters": {
                    "type": "object",
                    "properties": {"name": {"type": "string", "description": "环境变量名"}},
                    "required": ["name"],
                },
            },
        },
        "func": _get_env_var,
        "required": ("name",),
    },
    "save_report_to_markdown": {
        "schema": {
            "type": "function",
            "function": {
                "name": "save_report_to_markdown",
                "description": "把 Markdown 内容写入报告目录并返回文件路径。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filename": {"type": "string", "description": "报告文件名"},
                        "content": {"type": "string", "description": "Markdown 正文"},
                    },
                    "required": ["filename", "content"],
                },
            },
        },
        "func": _save_report_to_markdown,
        "required": ("filename", "content"),
        "inject": ("output_dir",),
    },
    "calculation" : {
        "schema": {
            "type": "function",
            "function":{
                "name" : "calculation",
                "description": "数学计算器，进行任何的数学计算。",
                "parameters" : {
                    "type" : "object",
                    "properties" : {
                        "formula":{"type" : "string", "description": "需要计算的数学公式"}
                    }
                },
                "required": ["formula"]
            }
        },
        "func": _calculate,
        "required": ("formula",),
    },
}


def _failure(content: str, started: float) -> dict[str, Any]:
    return {
        "ok": False,
        "content": content,
        "error_type": "exec_error",
        "latency_ms": round((perf_counter() - started) * 1000, 3),
    }


class FunctionCallingProvider:
    name = "function_call"

    def __init__(self, output_dir: str | Path | None = None) -> None:
        self.output_dir = (
            Path(output_dir) if output_dir is not None else Path("outputs/reports")
        )

    def openai_tools(self) -> list[dict[str, Any]]:
        return [spec["schema"] for spec in _TOOL_SPECS.values()]

    async def call(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        started = perf_counter()
        spec = _TOOL_SPECS.get(tool_name)
        if spec is None:
            return _failure(f"未知工具：{tool_name}", started)
        missing = [key for key in spec.get("required", ()) if key not in args]
        if missing:
            return _failure(
                f"工具 {tool_name} 缺少必填参数：{', '.join(missing)}", started
            )
        kwargs = dict(args)
        for attribute in spec.get("inject", ()):
            kwargs[attribute] = getattr(self, attribute)
        try:
            content = spec["func"](**kwargs)
        except Exception as exc:
            return _failure(f"工具 {tool_name} 执行失败：{exc}", started)
        return {
            "ok": True,
            "content": str(content),
            "error_type": None,
            "latency_ms": round((perf_counter() - started) * 1000, 3),
        }

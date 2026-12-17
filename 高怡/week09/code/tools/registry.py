"""工具注册表。

从 tools/schemas.json 加载所有 schema（集中定义），
然后每个工具目录下动态加载 impl.py 拿到 run() / format_for_agent()。

对外：
  - list_tools() / get_schema(name) / get_run(name) / get_all_langchain_tool_dicts()
  - run_with_envelope(name, args, allowlist)  —— 统一执行 + 信封包装
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any, Callable


TOOLS_DIR = Path(__file__).parent.resolve()
SCHEMAS_PATH = TOOLS_DIR / "schemas.json"


def _load_schemas() -> list[dict[str, Any]]:
    with open(SCHEMAS_PATH, encoding="utf-8") as f:
        return json.load(f)["tools"]


class ToolRegistry:
    """工具注册表（单例）。"""

    def __init__(self) -> None:
        self._tools: dict[str, dict[str, Any]] = {}
        self._load_all()

    def _load_all(self) -> None:
        for schema in _load_schemas():
            self._load_one(schema)

    def _load_one(self, schema: dict[str, Any]) -> None:
        name = schema["name"]
        tool_dir = TOOLS_DIR / name
        impl_path = tool_dir / "impl.py"

        run_fn: Callable[..., Any]
        fmt_fn: Callable[..., str] | None = None

        if impl_path.exists():
            mod_name = f"tools.{name}.impl"
            spec = importlib.util.spec_from_file_location(mod_name, impl_path)
            mod = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
            run_fn = getattr(mod, "run")
            fmt_fn = getattr(mod, "format_for_agent", None)
        else:
            # fund_recommend 这种 impl 在外部 HTTP 服务，impl.py 必须存在
            raise FileNotFoundError(f"工具 {name} 缺少 impl.py（期望路径: {impl_path}）")

        self._tools[name] = {
            "name": name,
            "display_name": schema.get("display_name", name),
            "schema": schema,
            "run": run_fn,
            "format_for_agent": fmt_fn,
            "dir": str(tool_dir),
        }

    # ---------- 基础查询 ----------

    def list_tools(self) -> list[str]:
        return list(self._tools.keys())

    def get(self, name: str) -> dict[str, Any]:
        if name not in self._tools:
            raise KeyError(f"工具 '{name}' 未注册，当前已有: {self.list_tools()}")
        return self._tools[name]

    def get_schema(self, name: str) -> dict[str, Any]:
        return self.get(name)["schema"]

    def get_run(self, name: str) -> Callable[..., Any]:
        return self.get(name)["run"]

    def get_langchain_tool_dict(self, name: str) -> dict[str, Any]:
        """产出 LangChain bind_tools 能吃的 dict schema（OpenAI function calling 格式）。"""
        schema = self.get_schema(name)
        return {
            "type": "function",
            "function": {
                "name": schema["name"],
                "description": schema.get("description", ""),
                "parameters": schema.get("parameters", {"type": "object", "properties": {}}),
            },
        }

    def get_all_langchain_tool_dicts(self) -> list[dict[str, Any]]:
        return [self.get_langchain_tool_dict(n) for n in self.list_tools()]

    def get_filtered_tool_dicts(
        self,
        tool_names: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        if tool_names is None:
            return self.get_all_langchain_tool_dicts()
        registered = set(self.list_tools())
        names = [n for n in tool_names if n in registered]
        return [self.get_langchain_tool_dict(n) for n in names]

    # ---------- 执行（统一信封包装）----------

    def run_tool(self, name: str, args: dict[str, Any]) -> Any:
        """直接调 impl.run()，返回原始结果（不带信封）。"""
        return self.get_run(name)(**args)

    def run_with_envelope(
        self,
        name: str,
        args: dict[str, Any],
        allowlist: set[str] | None = None,
    ) -> str:
        """执行工具并返回统一信封 JSON 字符串。

        Mock 机制：eval 跑 L3 case 时注入 mock_scenario，
        让同一道题每次都触发相同的失败场景，保证可复现。
        """
        from tools.tool_result import classify_error, failure, wrap_result

        # --- mock 检查（runner 跑 L3 case 时注入）---
        from tools import mock_injector
        scenario = mock_injector.current_scenario(name)
        if scenario and scenario != "success":
            etype, content = mock_injector.build_failure_content(scenario, name, args)
            if scenario == "empty_result":
                from tools.tool_result import empty as _empty
                return _empty(content, tool_name=name, last_args=args)
            # 其他场景都是失败信封
            return failure(content, error_type=etype, tool_name=name)

        if allowlist is not None and name not in allowlist:
            return failure(
                f"工具 '{name}' 不在允许列表中",
                error_type="parameter_error",
                tool_name=name,
            )

        try:
            meta = self.get(name)
        except KeyError:
            return failure(
                f"工具 '{name}' 未注册",
                error_type="parameter_error",
                tool_name=name,
            )

        fn = meta["run"]
        try:
            raw = fn(**args)
        except Exception as e:  # noqa: BLE001
            etype, reason = classify_error(e, tool_name=name, context="工具执行")
            return failure(reason, error_type=etype, tool_name=name)

        return wrap_result(raw, tool_name=name, last_args=args)


# 单例
_registry: ToolRegistry | None = None


def get_registry() -> ToolRegistry:
    global _registry
    if _registry is None:
        _registry = ToolRegistry()
    return _registry


# 便于 force-reload（schema 热更新）
def reset_registry() -> ToolRegistry:
    global _registry
    _registry = None
    return get_registry()


if __name__ == "__main__":
    r = get_registry()
    print("已注册工具:", r.list_tools())
    for n in r.list_tools():
        s = r.get_schema(n)
        print(f"\n--- {n} ({s.get('display_name')}) ---")
        print(f"  impl_type: {s.get('impl_type')}")
        print(f"  ak_funcs: {s.get('ak_funcs')}")

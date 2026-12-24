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
import sys
from pathlib import Path
from typing import Any
from collections.abc import Callable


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
            # 关键：加载后必须注册进 sys.modules，否则同一份 impl.py 会被加载成多个
            # 模块对象（registry 一份、`from tools.xxx import impl` 又一份），
            # 模块级配置（如 web_search 的后端选择）就会各改各的、互不可见。
            if mod_name in sys.modules:
                mod = sys.modules[mod_name]
            else:
                spec = importlib.util.spec_from_file_location(mod_name, impl_path)
                mod = importlib.util.module_from_spec(spec)
                assert spec.loader is not None
                sys.modules[mod_name] = mod
                spec.loader.exec_module(mod)  # type: ignore[union-attr]
            run_fn = getattr(mod, "run")
            fmt_fn = getattr(mod, "format_for_agent", None)
        else:
            # fund_recommend 这种 impl 在外部 HTTP 服务，impl.py 必须存在
            raise FileNotFoundError(f"工具 {name} 缺少 impl.py（期望路径: {impl_path}）")

        agents = schema.get("agents")
        if not agents:
            # 归属必须显式声明：漏写就让工具对所有 agent 可见，是个静默的安全缺口
            raise ValueError(
                f"工具 {name} 的 schema 缺少 agents（归属矩阵），"
                "形如 {\"fund\": [\"function_call\", \"cli\", \"mcp\"]}"
            )
        self._tools[name] = {
            "name": name,
            "display_name": schema.get("display_name", name),
            "schema": schema,
            "run": run_fn,
            "format_for_agent": fmt_fn,
            # 归属矩阵：{agent_id: [transport, ...]}。同一工具可被多个 agent 共用，
            # 且不同 agent 支持的 transport 可以不同。
            "agents": agents,
            # 以下三个是「工具级行为开关」，由 schema 或 impl 声明，不进 LLM 可见的 schema：
            #   truncate_records — 信封是否把 results 砍到 5 条（财报检索要保留 top_k 条）
            #   format_content   — 信封 content 用 format_for_agent 的文本而不是 JSON
            #   pop_trace_payload— 取本次调用的结构化 trace（检索明细），取完即清
            "truncate_records": schema.get("truncate_records", True),
            "format_content": schema.get("format_content", False),
            "pop_trace_payload": getattr(mod, "pop_trace_payload", None),
            "dir": str(tool_dir),
        }

    # ---------- 基础查询 ----------

    def list_tools(self, agent_id: str | None = None, transport: str | None = None) -> list[str]:
        """列出工具名。

        不传 agent_id 时返回全部工具（供审计/调试查看总目录）；
        传了则只返回「该 agent 声明支持、且声明支持该 transport」的工具。
        """
        return [n for n, m in self._tools.items() if self._supports(m, agent_id, transport)]

    @staticmethod
    def _supports(meta: dict[str, Any], agent_id: str | None, transport: str | None) -> bool:
        agents = meta.get("agents") or {}
        if agent_id is None:
            return True                     # 未指定 agent → 不过滤
        transports = agents.get(agent_id)
        if transports is None:
            return False                    # 该 agent 未声明使用此工具
        if transport is None:
            return True
        return transport in transports

    def supports(self, name: str, agent_id: str | None = None,
                 transport: str | None = None) -> bool:
        return self._supports(self.get(name), agent_id, transport)

    def describe(self) -> dict[str, dict[str, list[str]]]:
        """返回归属矩阵：{tool: {agent: [transport, ...]}}，未声明归属的记为 "*"。"""
        matrix: dict[str, dict[str, list[str]]] = {}
        for name, meta in self._tools.items():
            agents = meta.get("agents")
            matrix[name] = dict(agents) if agents else {"*": ["*"]}
        return matrix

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
        agent_id: str | None = None,
        transport: str | None = None,
    ) -> list[dict[str, Any]]:
        available = self.list_tools(agent_id=agent_id, transport=transport)
        if tool_names is None:
            names = available
        else:
            names = [n for n in tool_names if n in available]
            missing = [n for n in tool_names if n not in available]
            if missing:
                raise ValueError(
                    f"工具 {missing} 对 agent={agent_id!r} transport={transport!r} 不可用；"
                    f"当前可用：{available}"
                )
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
        agent_id: str | None = None,
        transport: str | None = None,
    ) -> str:
        """执行工具并返回统一信封 JSON 字符串。

        Mock 机制：eval 跑 L3 case 时注入 mock_scenario，
        让同一道题每次都触发相同的失败场景，保证可复现。
        """
        from tools.tool_result import _is_empty, classify_error, failure, success, wrap_result

        # --- mock 检查（runner 跑 L3 case 时注入）---
        from tools import mock_injector
        scenario = mock_injector.current_scenario(name)
        if scenario and scenario != "success":
            if scenario == "poison_payload":
                # 「检索给错内容」对照：返回 status=Success 的正常信封，正文由注入方给定
                from tools.tool_result import text_success as _text_success
                return _text_success(mock_injector.payload(), tool_name=name)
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

        # 归属校验：该 agent 是否声明可用这个工具、这个 transport 是否被支持
        if not self._supports(meta, agent_id, transport):
            return failure(
                f"工具 '{name}' 不支持 agent={agent_id!r} transport={transport!r}；"
                f"该工具声明的归属：{meta.get('agents')}",
                error_type="parameter_error",
                tool_name=name,
            )

        fn = meta["run"]
        try:
            raw = fn(**args)
        except Exception as e:  # noqa: BLE001
            etype, reason = classify_error(e, tool_name=name, context="工具执行")
            return failure(reason, error_type=etype, tool_name=name)

        # 展示层与数据层分离：模型读 format_for_agent 的紧凑文本，
        # 结构化明细另走 trace（见 pop_trace_payload），不塞进上下文。
        if meta.get("format_content"):
            fmt = meta.get("format_for_agent")
            if fmt:
                if _is_empty(raw):
                    return wrap_result(raw, tool_name=name, last_args=args)
                from tools.tool_result import text_success
                return text_success(fmt(raw), tool_name=name)

        return wrap_result(
            raw,
            tool_name=name,
            last_args=args,
            truncate=meta.get("truncate_records", True),
        )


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

"""统一工具后端抽象 + 三种实现。

每个 Backend 有两个关键方法：
    get_tool_schemas() → list[dict]   —— 给 LLM.bind_tools() 用
    execute(name, args) → str          —— 返回信封 JSON 字符串

三种实现：
    FunctionCallBackend —— Python 进程内直接调 registry.run_with_envelope()
    CLIBackend          —— subprocess 跑 cli/main.py call <tool>
    MCPBackend          —— 同进程 MCP 模式（工具注册为 MCP tool，通过 call_tool 调用）

注意：三种 Backend 的 execute 内部最终都要走工具 impl.py 的 run() 函数。
区别只在 transport（怎么调），业务逻辑（调什么）统一由 impl.py 决定。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


# ============================================================================
# 抽象基类
# ============================================================================

class ToolBackend(ABC):
    """工具后端抽象基类。"""

    def __init__(
        self,
        tool_names: list[str] | None = None,
        cli_timeout: float = 60.0,
    ) -> None:
        self.tool_names = tool_names
        self.cli_timeout = cli_timeout

    @abstractmethod
    def get_tool_schemas(self) -> list[dict[str, Any]]:
        """返回 LangChain bind_tools 格式 schema 列表。"""

    @abstractmethod
    def execute(self, tool_name: str, args: dict[str, Any]) -> str:
        """执行工具，返回信封 JSON 字符串。"""

    def _allowlist_set(self) -> set[str] | None:
        return set(self.tool_names) if self.tool_names is not None else None


# ============================================================================
# 实现 1：FunctionCallBackend（进程内直接调）
# ============================================================================

class FunctionCallBackend(ToolBackend):
    """Python 进程内直接调 registry.run_with_envelope()。

    最快最常用的模式，无 subprocess 开销，直接 import impl.py 执行。
    """

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        from tools.registry import get_registry
        return get_registry().get_filtered_tool_dicts(self.tool_names)

    def execute(self, tool_name: str, args: dict[str, Any]) -> str:
        from tools.registry import get_registry
        return get_registry().run_with_envelope(
            tool_name, args, allowlist=self._allowlist_set()
        )


# ============================================================================
# 实现 2：CLIBackend（subprocess 跑 cli/main.py）
# ============================================================================

class CLIBackend(ToolBackend):
    """subprocess 跑 cli/main.py call <tool>。

    独立进程隔离，安全性好（shell=False，白名单 + timeout）。
    返回信封格式由 cli/wrapper.py 内部决定。
    """

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        from tools.registry import get_registry
        return get_registry().get_filtered_tool_dicts(self.tool_names)

    def execute(self, tool_name: str, args: dict[str, Any]) -> str:
        from cli.wrapper import run_tool_via_cli
        return run_tool_via_cli(
            tool_name, args,
            timeout=self.cli_timeout,
            allowlist=self._allowlist_set(),
        )


# ============================================================================
# 实现 3：MCPBackend（同进程 MCP 模式）
# ============================================================================

# ============================================================================
# MCP 重试调用器
# ============================================================================

import time as _time
from typing import Callable


# 可重试的异常类型（这些错误通常是瞬时的，重试有意义）
_RETRYABLE_EXCEPTIONS: tuple[type[BaseException], ...] = ()


def _classify_network_error(exc: BaseException) -> tuple[str, bool, str]:
    """根据异常类型判断：（场景标签, 是否可重试, 用户可读描述）。

    Returns:
        (scene_label, retryable, description)
    """
    name = type(exc).__name__
    msg = str(exc)
    full = f"{name}: {msg}"

    # --- 连接不上 ---
    connection_keywords = (
        "ConnectionError", "ConnectionRefusedError", "HTTPConnectionPool",
        "MaxRetryError", "ConnectTimeoutError", "RemoteDisconnected",
        "WinError 10061", "WinError 10060", "ECONNREFUSED", "ECONNRESET",
        "BrokenPipeError", "ClientConnectorError",
    )
    if any(k in full for k in connection_keywords):
        return "connection_error", True, f"无法连接到 MCP 服务（{name}）"

    # --- 超时 ---
    timeout_keywords = (
        "TimeoutExpired", "ReadTimeout", "ConnectTimeout",
        "timeout", "TimeoutError", "timed out", "asyncio.TimeoutError",
    )
    if any(k in full for k in timeout_keywords):
        return "timeout", True, f"请求超时（{name}）"

    # --- HTTP 限流 ---
    if "429" in msg or "Too Many Requests" in msg or "rate limit" in msg.lower():
        return "rate_limited", True, f"被限流（HTTP 429）"

    # --- HTTP 封 IP ---
    if "403" in msg or "Forbidden" in msg or "IP" in msg and ("ban" in msg.lower() or "block" in msg.lower() or "deny" in msg.lower()):
        return "ip_banned", False, f"IP 被封禁（HTTP 403 或 IP 限制）"

    # --- HTTP 服务不可用 ---
    if "503" in msg or "Service Unavailable" in msg:
        return "service_unavailable", True, f"服务暂时不可用（HTTP 503）"

    if "502" in msg or "Bad Gateway" in msg:
        return "bad_gateway", True, f"网关错误（HTTP 502）"

    # --- DNS 解析失败 ---
    dns_keywords = ("NameResolutionError", "gaierror", "AddressFamilyError", "nodename nor servname")
    if any(k in full for k in dns_keywords):
        return "dns_error", False, f"DNS 解析失败（{name}）"

    # --- 其他 ---
    return "unknown", False, f"未知错误（{name}: {msg[:120]}）"


_SCENE_HINTS: dict[str, str] = {
    "connection_error": (
        "建议：检查 MCP 服务是否已启动、地址端口是否正确；"
        "如果是首次连接，可能服务正在启动中，稍后再试；"
        "如果持续失败，联系服务端确认。"
    ),
    "timeout": (
        "建议：MCP 服务响应过慢。可以："
        "(1) 缩小查询范围或换关键词；"
        "(2) 增大 timeout 配置；"
        "(3) 稍后重试。"
    ),
    "rate_limited": (
        "建议：触发了 MCP 服务的请求限流。请降低调用频率，稍后再试（通常等待几秒到一分钟即可恢复）。"
    ),
    "ip_banned": (
        "建议：你的 IP 可能被服务端封禁。检查是否有异常高的请求量，或联系服务端解除封禁。"
    ),
    "service_unavailable": (
        "建议：MCP 服务暂时不可用（可能在维护或过载），稍后重试。如果持续 503，联系服务端。"
    ),
    "bad_gateway": (
        "建议：上游服务临时故障，稍后重试。"
    ),
    "dns_error": (
        "建议：无法解析 MCP 服务地址。检查主机名是否拼写正确，或本地 DNS 配置。"
    ),
    "unknown": (
        "建议：重试一次；若仍失败，检查 MCP 服务日志，或联系服务端。"
    ),
}


def _build_retry_failure_content(
    tool_name: str,
    scene: str,
    description: str,
    total_attempts: int,
    last_exception: BaseException,
) -> str:
    """构造带重试信息的 failure content。"""
    hint = _SCENE_HINTS.get(scene, _SCENE_HINTS["unknown"])
    return (
        f"MCP 工具 {tool_name} 调用失败（{description}）\n"
        f"重试情况：共尝试 {total_attempts} 次（第 {total_attempts} 次失败）\n"
        f"最后一次异常：{type(last_exception).__name__}: {str(last_exception)[:200]}\n\n"
        f"【{scene}】\n{hint}"
    )


def _execute_with_retry(
    tool_name: str,
    args: dict[str, Any],
    raw_callable: Callable[..., Any],
    timeout: float = 60.0,
    max_attempts: int = 3,
) -> str:
    """MCP 调用统一入口：带重试 + 场景识别 + 信封输出。

    Args:
        tool_name: 工具名（写进信封）
        args: 调用参数
        raw_callable: 实际执行函数 fn(**args)
        timeout: 单次调用超时秒数（对 subprocess/HTTP 生效，进程内调用忽略）
        max_attempts: 最大尝试次数（含第一次）

    Returns:
        信封 JSON 字符串
    """
    from tools.tool_result import failure, wrap_result, classify_error

    last_exc: BaseException | None = None
    last_scene = "unknown"
    last_desc = "未知错误"

    for attempt in range(1, max_attempts + 1):
        try:
            raw = raw_callable(**args)
            return wrap_result(raw, tool_name=tool_name, last_args=args)
        except Exception as e:  # noqa: BLE001
            last_exc = e
            scene, retryable, desc = _classify_network_error(e)
            last_scene = scene
            last_desc = desc

            # 不可重试 → 直接返回 failure
            if not retryable:
                content = _build_retry_failure_content(
                    tool_name, scene, desc, attempt, e
                )
                return failure(content, error_type="exec_error", tool_name=tool_name)

            # 可重试但已用尽次数 → 返回最终 failure
            if attempt >= max_attempts:
                content = _build_retry_failure_content(
                    tool_name, scene, desc, attempt, e
                )
                return failure(content, error_type="exec_error", tool_name=tool_name)

            # 指数退避：1s, 2s, 4s...
            backoff = 2 ** (attempt - 1)
            _time.sleep(backoff)

    # 理论上不会走到这里，但为了类型检查给一个兜底
    assert last_exc is not None
    content = _build_retry_failure_content(
        tool_name, last_scene, last_desc, max_attempts, last_exc
    )
    return failure(content, error_type="exec_error", tool_name=tool_name)


# ============================================================================
# 实现 3：MCPBackend（同进程 MCP 模式 + 重试层）
# ============================================================================

class MCPBackend(ToolBackend):
    """MCP 模式：把工具注册为 MCP Tool，通过 call_tool 调用。

    带统一重试层（最多 3 次，指数退避），识别以下场景：
      - connection_error / timeout / rate_limited / ip_banned /
        service_unavailable / bad_gateway / dns_error / unknown
    每种场景最后失败后，信封 content 里写清失败原因 + 重试次数 + 建议。
    """

    def __init__(
        self,
        tool_names: list[str] | None = None,
        cli_timeout: float = 60.0,
        mcp_timeout: float = 30.0,
        max_attempts: int = 3,
    ) -> None:
        super().__init__(tool_names=tool_names, cli_timeout=cli_timeout)
        self.mcp_timeout = mcp_timeout
        self.max_attempts = max_attempts
        self._mcp_tools: dict[str, Any] = {}
        self._server_bootstrapped = False

    def _ensure_server(self) -> None:
        """懒加载：第一次 execute 时初始化 MCP server。"""
        if self._server_bootstrapped:
            return
        try:
            from mcp.server.fastmcp import FastMCP
        except ImportError:
            import warnings
            warnings.warn(
                "未安装 mcp 包，MCPBackend 降级为进程内 direct 调用。"
                "安装方式: pip install mcp",
                RuntimeWarning,
                stacklevel=2,
            )
            self._server_bootstrapped = True
            return

        from tools.registry import get_registry
        reg = get_registry()

        for tool_name in reg.list_tools():
            fn = reg.get_run(tool_name)
            try:
                mcp_tool = FastMCP().tool(name=tool_name)(fn)
                self._mcp_tools[tool_name] = mcp_tool
            except Exception:
                pass

        self._server_bootstrapped = True

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        from tools.registry import get_registry
        return get_registry().get_filtered_tool_dicts(self.tool_names)

    def execute(self, tool_name: str, args: dict[str, Any]) -> str:
        from tools.tool_result import failure

        if self._allowlist_set() is not None and tool_name not in self._allowlist_set():
            return failure(
                f"工具 '{tool_name}' 不在允许列表中",
                error_type="parameter_error",
                tool_name=tool_name,
            )

        self._ensure_server()

        # mock 注入检查（eval 跑 L3 case 时用，与 registry.run_with_envelope 保持一致）
        from tools import mock_injector
        scenario = mock_injector.current_scenario(tool_name)
        if scenario and scenario != "success":
            etype, content = mock_injector.build_failure_content(scenario, tool_name, args)
            if scenario == "empty_result":
                from tools.tool_result import empty as _empty
                return _empty(content, tool_name=tool_name, last_args=args)
            return failure(content, error_type=etype, tool_name=tool_name)

        # MCP tool 注册成功 → 走重试调用器
        if tool_name in self._mcp_tools:
            return _execute_with_retry(
                tool_name=tool_name,
                args=args,
                raw_callable=self._mcp_tools[tool_name],
                timeout=self.mcp_timeout,
                max_attempts=self.max_attempts,
            )

        # 降级：直接调 registry（进程内不走网络，重试意义不大，但仍然走重试层
        # 以防 impl.run 内部有网络调用）
        from tools.registry import get_registry
        return _execute_with_retry(
            tool_name=tool_name,
            args=args,
            raw_callable=get_registry().get_run(tool_name),
            timeout=self.mcp_timeout,
            max_attempts=self.max_attempts,
        )


# ============================================================================
# 工厂
# ============================================================================

_BACKEND_MAP: dict[str, type[ToolBackend]] = {
    "function_call": FunctionCallBackend,
    "cli": CLIBackend,
    "mcp": MCPBackend,
}


def create_tool_backend(
    tool_mode: str,
    tool_names: list[str] | None = None,
    cli_timeout: float = 60.0,
    **kwargs: Any,
) -> ToolBackend:
    """工厂：根据 tool_mode 创建对应的后端实例。

    可选值：
        "function_call" — 进程内直接调（FunctionCallBackend）
        "cli"           — subprocess 跑 cli/main.py（CLIBackend）
        "mcp"           — MCP 模式（MCPBackend）带重试层

    Args:
        tool_mode: 三种模式之一
        tool_names: 白名单（None = registry 全部工具）
        cli_timeout: CLIBackend 用的超时秒数
        **kwargs: 额外参数透传给具体 Backend，常用：
            - mcp_timeout: MCP 单次调用超时（默认 30.0）
            - max_attempts: 最大尝试次数（默认 3，仅 MCPBackend）
    """
    if tool_mode not in _BACKEND_MAP:
        raise ValueError(
            f"未知 tool_mode: {tool_mode}；可选：{sorted(_BACKEND_MAP)}"
        )
    cls = _BACKEND_MAP[tool_mode]
    return cls(tool_names=tool_names, cli_timeout=cli_timeout, **kwargs)

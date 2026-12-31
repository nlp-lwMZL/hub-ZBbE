"""全局 mock 注入器 —— 给 registry.run_with_envelope 用。

用法：
  from tools import mock_injector

  # 注入 mock（runner 跑 case 前调用）
  mock_injector.set_for_case("connection_error", tool="fund_detail")
  mock_injector.set_for_case("empty_result")  # 所有工具都返回 empty

  # registry 里检查（run_with_envelope 开头）
  scenario = mock_injector.current_scenario(tool_name)
  if scenario:
      return mock_injector.build_envelope(scenario, tool_name, args)

  # 清除（runner finally 里调用）
  mock_injector.clear()

支持的 scenario：
  - "connection_error" → exec_error 信封，模拟服务连不上
  - "timeout" → exec_error 信封
  - "empty_result" → empty_type 信封（工具正常执行但没数据）
  - "tool_not_found" → parameter_error 信封
  - "rate_limited" → exec_error 信封（429）
  - "ip_banned" → parameter_error 信封（403）
  - "success" → 正常走 impl.run（显式覆盖默认不 mock）
"""
from __future__ import annotations

import json
import threading
from typing import Any

_lock = threading.Lock()

# mock 状态
_scenario: str | None = None        # 当前 mock 场景
_target_tool: str | None = None     # 只 mock 某个工具，None=所有工具
_payload: str = ""                  # poison_payload 场景要返回的正文


# ============================================================================
# 注入 / 清除
# ============================================================================

def set_for_case(scenario: str, tool: str | None = None) -> None:
    """为当前 case 设置 mock 场景。"""
    global _scenario, _target_tool
    with _lock:
        _scenario = scenario
        _target_tool = tool


def set_payload(text: str, tool: str | None = "web_search") -> None:
    """注入「看起来正常的检索结果」正文（poison_payload 场景用）。

    与 empty_result 相反：这里返回的是 status=Success 的正常信封，
    内容由调用方给定，用来测「检索给错数时模型会不会跟着错」。
    """
    global _scenario, _target_tool, _payload
    with _lock:
        _scenario = "poison_payload"
        _target_tool = tool
        _payload = text or ""


def payload() -> str:
    with _lock:
        return _payload


def clear() -> None:
    """清除 mock，恢复正常执行。"""
    global _scenario, _target_tool, _payload
    with _lock:
        _scenario = None
        _target_tool = None
        _payload = ""


# ============================================================================
# 查询 / 构建 mock 信封
# ============================================================================

def current_scenario(tool_name: str) -> str | None:
    """registry 入口调：这个工具当前应该 mock 吗？返回 scenario 或 None。"""
    with _lock:
        if _scenario is None:
            return None
        # 如果指定了工具，只有匹配时才 mock
        if _target_tool and _target_tool != tool_name:
            return None
        return _scenario


def snapshot() -> tuple[str | None, str | None]:
    """返回当前 (scenario, tool)，供 cli 子进程透传用。"""
    with _lock:
        return _scenario, _target_tool


def build_failure_content(scenario: str, tool_name: str, args: dict) -> tuple[str, str]:
    """根据 scenario 构建 (error_type, failure_content)。"""
    args_preview = json.dumps(args, ensure_ascii=False) if args else "{}"

    mapping: dict[str, tuple[str, str]] = {
        "connection_error": (
            "exec_error",
            f"MOCK: 无法连接到后端服务\n"
            f"调用参数: {args_preview}\n\n"
            f"【connection_error】\n"
            f"建议：检查 MCP 服务是否已启动、地址端口是否正确；"
            f"如果是首次连接，可能服务正在启动中，稍后再试。",
        ),
        "timeout": (
            "exec_error",
            f"MOCK: 调用超时（超过 60s）\n"
            f"调用参数: {args_preview}\n\n"
            f"【timeout】\n"
            f"建议：缩小查询范围、换关键词、或增大 timeout。",
        ),
        "empty_result": (
            "empty_type",
            f"MOCK: 工具返回为空\n"
            f"调用参数: {args_preview}\n\n"
            f"【empty_type】\n"
            f"工具执行成功，但没有返回任何有效数据。\n"
            f"建议：立刻换一个差异较大的关键词或换工具重试。\n"
            f"注意：**不要**用相同或高度相似的关键词反复调用同一个工具。\n"
            f"硬性要求：不要给出任何无出处的通用量级参考——"
            f"例如\"货币基金通常年化 1%~2%\"、\"月收益 5% 约等于年化 80%\"、"
            f"\"把规模门槛放宽到 5000 亿\"这类估算或行业常识数字。"
            f"回答中出现的所有数字都必须来自工具返回或用户输入；"
            f"工具没有返回数据时，只说明\"没有查到/暂无数据\"，"
            f"并请用户调整筛选条件或换关键词，不要自行补数字。",
        ),
        "tool_not_found": (
            "parameter_error",
            f"MOCK: 工具未注册\n"
            f"调用参数: {args_preview}\n\n"
            f"【parameter_error】\n"
            f"建议：确认工具名拼写正确、已在白名单内。",
        ),
        "rate_limited": (
            "exec_error",
            f"MOCK: 触发限流（HTTP 429）\n"
            f"调用参数: {args_preview}\n\n"
            f"【rate_limited】\n"
            f"建议：降低调用频率，等几秒到一分钟后重试。",
        ),
        "ip_banned": (
            "parameter_error",
            f"MOCK: IP 被封禁（HTTP 403）\n"
            f"调用参数: {args_preview}\n\n"
            f"【ip_banned】\n"
            f"建议：联系服务端解除封禁，或换一个服务。",
        ),
    }
    return mapping.get(scenario, (
        "exec_error",
        f"MOCK: 未知场景 {scenario}\n调用参数: {args_preview}",
    ))

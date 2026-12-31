"""统一工具返回信封。

所有三种工具调用模式（function_call / cli / mcp）最终都要通过本模块输出。

返回格式（JSON 字符串，作为 ToolMessage.content 喂给 LLM）：
    成功：
        {
          "status": "Success",
          "content": "{\"fund_recommend\": {\"query\": \"...\", \"results\": ...}}",
          "date": "2026-12-08",   // 可选
          "error_type": null
        }
    空结果（工具执行成功但返回数据为空）：
        {
          "status": "Failed",
          "content": "工具返回为空：fund_recommend 查询'新能源'没有命中任何结果。\n\n【空结果】...\n建议：换关键词...（不要用相似关键词反复试）",
          "error_type": "empty_type"
        }
    失败：
        {
          "status": "Failed",
          "content": "执行失败：无法连接...\\n\\n建议：...",
          "error_type": "exec_error" | "parameter_error"
        }

error_type 分类（全部可能值）：
    None              — status=Success，没有错误
    parameter_error   — 参数缺失/类型错/白名单拦截/工具名不存在
    exec_error        — impl.run 抛异常/超时/网络错误/服务端返回非预期
    empty_type        — 工具执行成功但返回空（list 空/dict 空/字符串空/None）
                        重点：这个 type 的 content 里会明确要求 LLM 换关键词/换工具，
                        绝不能用相同或相似关键词反复调用同一个工具导致步数耗尽。

日期归一化：返回值里任何 datetime 对象或常见日期字符串（YYYY/MM/DD、YYYY.MM.DD、
中文日期等）都会被转换成 YYYY-MM-DD，避免 LLM 需要理解多种格式。
"""
from __future__ import annotations

import datetime as _dt
import json
import re
from typing import Any

# ---------------------------------------------------------------------------
# 日期归一化
# ---------------------------------------------------------------------------

_DATE_PATTERNS = [
    # YYYY-MM-DD / YYYY/MM/DD / YYYY.MM.DD / YYYY_MM_DD
    re.compile(r"(\d{4})[-/.\_/年](\d{1,2})[-/.\_/月](\d{1,2})"),
    # YYYYMMDD（紧凑 8 位）
    re.compile(r"(?<!\d)(\d{4})(\d{2})(\d{2})(?!\d)"),
]


def normalize_date(value: Any) -> str | None:
    """把任意日期格式转成 YYYY-MM-DD。无法识别返回 None。

    支持：
        - datetime.date / datetime.datetime
        - "2026-12-08" / "2026/12/08" / "2026.12.8" / "2026年12月8日"
        - "20261208"
    """
    if isinstance(value, _dt.datetime):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, _dt.date):
        return value.strftime("%Y-%m-%d")
    if not isinstance(value, str):
        return None

    text = value.strip()
    for pat in _DATE_PATTERNS:
        m = pat.search(text)
        if m:
            groups = m.groups()
            try:
                y = int(groups[0])
                mo = int(groups[1])
                d = int(groups[2])
                if 1900 <= y <= 2100 and 1 <= mo <= 12 and 1 <= d <= 31:
                    return f"{y:04d}-{mo:02d}-{d:02d}"
            except (ValueError, IndexError):
                continue
    return None


def _walk_and_normalize(obj: Any) -> Any:
    """递归遍历 dict/list，把字符串里的日期替换成 YYYY-MM-DD，并收集到 __dates__ 列表。"""
    collected: list[str] = []

    def _walk(o: Any) -> Any:
        if isinstance(o, dict):
            return {k: _walk(v) for k, v in o.items()}
        if isinstance(o, list):
            return [_walk(v) for v in o]
        if isinstance(o, tuple):
            return tuple(_walk(v) for v in o)
        if isinstance(o, (_dt.datetime, _dt.date)):
            return normalize_date(o)
        if isinstance(o, str):
            # 只有「整个字符串就是一个日期」时才替换。
            # 曾经这里用 normalize_date(o)（内部是 search），导致长文本里只要出现一个日期，
            # 整段内容被替换成那一个日期——财报检索的正文就是这么被丢光的。
            stripped = o.strip()
            if 0 < len(stripped) <= 12:
                nd = normalize_date(stripped)
                if nd and nd != stripped:
                    collected.append(nd)
                    return nd
            # 长文本只收集其中出现的日期，正文原样保留
            text = o
            for pat in _DATE_PATTERNS:
                m = pat.search(text)
                if m:
                    groups = m.groups()
                    try:
                        y, mo, d = int(groups[0]), int(groups[1]), int(groups[2])
                        if 1900 <= y <= 2100 and 1 <= mo <= 12 and 1 <= d <= 31:
                            collected.append(f"{y:04d}-{mo:02d}-{d:02d}")
                    except ValueError:
                        pass
            return o
        return o

    result = _walk(obj)
    # 去重保序
    seen: set[str] = set()
    unique_dates: list[str] = []
    for d in collected:
        if d not in seen:
            seen.add(d)
            unique_dates.append(d)
    return result, unique_dates


# ---------------------------------------------------------------------------
# 失败提示词生成
# ---------------------------------------------------------------------------

_HINT_TABLE: list[tuple[str, str]] = [
    # (错误关键词或异常类名, 建议提示词)
    ("ConnectionError", "请先启动对应的后端服务（如 FastAPI 服务），或检查 endpoint 配置是否正确。"),
    ("TimeoutExpired", "工具执行超时，考虑缩小查询范围、换关键词，或增大超时时间。"),
    ("ReadTimeout", "工具执行超时，考虑缩小查询范围、换关键词，或增大超时时间。"),
    ("HTTPConnectionPool", "无法连接后端服务，请确认服务地址和端口是否正确、服务是否已启动。"),
    ("WinError 10061", "连接被拒绝——后端服务未启动。请先启动服务再重试。"),
    ("exit_code", "命令执行失败，可能是参数格式不对或脚本内部报错。先检查调用参数。"),
    ("参数缺失", "调用参数不完整。请根据工具 Schema 补齐必填参数后重试。"),
    ("缺少必填参数", "调用参数不完整。请根据工具 Schema 补齐必填参数后重试。"),
    ("不在允许列表", "工具调用被安全策略拦截。请确认要调用的工具在白名单内。"),
    ("不在白名单", "工具调用被安全策略拦截。请确认要调用的工具在白名单内。"),
    ("未注册", "工具名不存在。请先检查工具名拼写，或确认对应工具是否已正确注册（schema.json + impl.py）。"),
    ("SecurityError", "安全策略拦截。当前工具不在允许列表内。"),
    ("JSONDecodeError", "工具返回内容解析失败。可能工具内部返回了非 JSON 格式的内容。"),
    ("空", "工具返回了空结果。建议换个关键词重试，或放宽筛选条件。"),
    ("无结果", "工具返回了空结果。建议换个关键词重试，或放宽筛选条件。"),
    ("未找到", "没有找到匹配结果。建议换个关键词或调整筛选条件。"),
    ("ValueError", "参数校验失败。请检查调用参数是否符合工具 Schema 要求。"),
    ("TypeError", "参数类型不对。请按工具 Schema 要求传入正确的参数类型。"),
    ("KeyError", "工具内部字段缺失。可能是后端数据结构变更或 bug。"),
]


def _failure_hint(message: str, error_type: str) -> str:
    """根据错误消息 + error_type 生成"接下来怎么办"的提示词。"""
    hint_parts: list[str] = []

    # error_type 专属说明
    if error_type == "parameter_error":
        hint_parts.append("【参数错误】请检查工具名和必填参数，确保与工具 Schema 一致。")
    elif error_type == "exec_error":
        hint_parts.append("【执行错误】工具内部运行失败。")
    elif error_type == "empty_type":
        hint_parts.append("【空结果】工具执行成功，但没有返回任何有效数据。")

    # 关键词扫 message，找第一条命中的具体建议（自动加"建议："前缀）
    matched = False
    for keyword, hint_body in _HINT_TABLE:
        if keyword in message or keyword in str(error_type):
            if not hint_body.startswith("建议"):
                hint_body = f"建议：{hint_body}"
            hint_parts.append(hint_body)
            matched = True
            break

    # 如果没命中任何关键词，追加 error_type 级别的通用建议
    if not matched:
        if error_type == "parameter_error":
            hint_parts.append("建议：确认工具名拼写正确、必填参数齐全、类型匹配（字符串/数字/布尔/JSON）。")
        elif error_type == "exec_error":
            hint_parts.append("建议：重试一次；若仍失败，缩小查询范围、换关键词、或换一个工具。")
        elif error_type == "empty_type":
            hint_parts.append(
                "建议：立刻换一个差异较大的关键词或换工具重试。\n"
                "注意：**不要**用相同或高度相似的关键词反复调用同一个工具——"
                "这会迅速耗尽步数且不会得到新结果。"
            )
        else:
            hint_parts.append("建议：换个参数、换个关键词、或换个工具重试。")

    # 空结果场景的硬性约束：不管上面命中哪条建议，都要要求模型"不要补常识数字"。
    # 否则模型容易在"没查到"之后给出无出处的通用量级参考（如年化 1%~2%、放宽到 5000 亿），
    # 这类数字无法溯源，等价于编造。
    if error_type == "empty_type":
        hint_parts.append(
            "硬性要求：不要给出任何无出处的通用量级参考——"
            "例如\"货币基金通常年化 1%~2%\"、\"月收益 5% 约等于年化 80%\"、"
            "\"把规模门槛放宽到 5000 亿\"这类估算或行业常识数字。"
            "回答中出现的所有数字都必须来自工具返回或用户输入；"
            "工具没有返回数据时，只说明\"没有查到/暂无数据\"，"
            "并请用户调整筛选条件或换关键词，不要自行补数字。"
        )

    return "\n".join(hint_parts)


# ---------------------------------------------------------------------------
# 空结果检测
# ---------------------------------------------------------------------------

def _is_empty(raw: Any) -> bool:
    """判断工具返回值是否"实质上为空"。

    判定规则（任一满足即为空）：
        - None
        - 空字符串（"", "   "）
        - 空列表 []
        - 空 dict {}
        - dict 里所有 value 都是空（递归判定）
        - list 里所有元素都是空（递归判定）
    """
    if raw is None:
        return True
    if isinstance(raw, str):
        return raw.strip() == ""
    if isinstance(raw, (list, tuple)):
        if len(raw) == 0:
            return True
        # list 里全是空元素
        return all(_is_empty(x) for x in raw)
    if isinstance(raw, dict):
        if len(raw) == 0:
            return True
        # dict 里所有 value 都是空
        return all(_is_empty(v) for v in raw.values())
    if isinstance(raw, (int, float, bool)):
        return False  # 0 / False 有语义，不算空
    return False  # 其他类型（dataclass、自定义对象）默认非空


# ---------------------------------------------------------------------------
# 信封构造
# ---------------------------------------------------------------------------

VALID_ERROR_TYPES = ("exec_error", "parameter_error", "empty_type")


# 统一截断阈值：records/results 超过这个数量只返回前 N 条 + 总数说明
_MAX_RECORDS = 5
_RECORD_KEYS = ("records", "results", "holdings", "announcements")


def _truncate_records(obj: Any) -> Any:
    """递归遍历 dict/list，找到 records/results 等列表字段，超过 _MAX_RECORDS 时截断。

    截断规则：
      - list 长度 <= _MAX_RECORDS → 不动
      - list 长度 > _MAX_RECORDS → 保留前 5 条，加 _truncated=True 和 _total=N
      - 只对 dict 里 key 属于 _RECORD_KEYS 的 list 生效，避免误伤嵌套的小 list
    """
    if isinstance(obj, dict):
        result = {}
        for k, v in obj.items():
            if k in _RECORD_KEYS and isinstance(v, list) and len(v) > _MAX_RECORDS:
                total = len(v)
                result[k] = v[:_MAX_RECORDS]
                result["_truncated"] = True
                result["_total"] = total
            else:
                result[k] = _truncate_records(v)
        return result
    if isinstance(obj, list):
        return [_truncate_records(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_truncate_records(x) for x in obj)
    return obj


def success(raw: Any, tool_name: str = "", include_dates: bool = False,
            truncate: bool = True) -> str:
    """构造成功信封，返回 JSON 字符串。

    统一处理：
      - 日期归一化（YYYY-MM-DD）
      - 记录截断：records/results 超过 5 条 → 只返回前 5 + _total 说明
        （truncate=False 时跳过——财报检索的 top_k 是评测变量，砍成 5 条就没法测 K=10）
    """
    normalized, dates = _walk_and_normalize(raw)
    if truncate:
        normalized = _truncate_records(normalized)

    if isinstance(normalized, str):
        content_str = normalized
    else:
        content_str = json.dumps(normalized, ensure_ascii=False, default=str)

    envelope: dict[str, Any] = {
        "status": "Success",
        "content": content_str,
        "error_type": None,
    }
    if include_dates and dates:
        envelope["date"] = dates if len(dates) > 1 else dates[0]
    if tool_name:
        envelope["tool"] = tool_name

    return json.dumps(envelope, ensure_ascii=False)


def text_success(text: str, tool_name: str = "") -> str:
    """已经渲染好的展示文本直接装信封：不做日期归一化、不截断。

    展示文本里天然含大量日期（报告期、披露日），任何"归一化"都会破坏它。
    """
    envelope: dict[str, Any] = {
        "status": "Success",
        "content": text,
        "error_type": None,
    }
    if tool_name:
        envelope["tool"] = tool_name
    return json.dumps(envelope, ensure_ascii=False)


def empty(
    reason: str,
    tool_name: str = "",
    last_args: dict[str, Any] | None = None,
) -> str:
    """构造空结果信封（status=Failed, error_type=empty_type）。

    Args:
        reason: 具体空的描述，例如 "查询'新能源基金'没有命中任何基金"
        tool_name: 工具名
        last_args: 本次调用的参数（可选，用于帮助 LLM 看到上次用了什么参数）
    """
    hint = _failure_hint(reason, "empty_type")
    parts = [f"工具返回为空：{reason}"]
    if last_args:
        parts.append(f"上次调用参数：{json.dumps(last_args, ensure_ascii=False, default=str)}")
    parts.append(hint)
    content = "\n\n".join(parts)

    envelope: dict[str, Any] = {
        "status": "Failed",
        "content": content,
        "error_type": "empty_type",
    }
    if tool_name:
        envelope["tool"] = tool_name

    return json.dumps(envelope, ensure_ascii=False)


def failure(
    reason: str,
    error_type: str = "exec_error",
    tool_name: str = "",
) -> str:
    """构造失败信封，返回 JSON 字符串。"""
    if error_type not in VALID_ERROR_TYPES:
        error_type = "exec_error"

    hint = _failure_hint(reason, error_type)
    content = f"执行失败：{reason}\n\n{hint}"

    envelope: dict[str, Any] = {
        "status": "Failed",
        "content": content,
        "error_type": error_type,
    }
    if tool_name:
        envelope["tool"] = tool_name

    return json.dumps(envelope, ensure_ascii=False)


def classify_error(exc: BaseException, tool_name: str = "", context: str = "") -> tuple[str, str]:
    """根据异常类型快速判断 error_type + 原因文本。

    Returns:
        (error_type, reason_text)
    """
    name = type(exc).__name__
    msg = str(exc) or name
    full_msg = f"{context}: {msg}" if context else msg

    parameter_keywords = [
        "参数", "allowlist", "白名单", "未注册", "schema", "missing", "缺少",
        "blocked", "not in", "doesn't exist", "不存在", "required", "必填",
    ]
    if any(k.lower() in full_msg.lower() for k in parameter_keywords) or isinstance(
        exc, (ValueError, KeyError, TypeError)
    ):
        return "parameter_error", full_msg

    return "exec_error", full_msg


def wrap_result(raw: Any, tool_name: str, last_args: dict[str, Any] | None = None,
                truncate: bool = True) -> str:
    """工具成功执行后的统一入口：先空检测，空的走 empty 信封，否则走 success 信封。

    三个 wrapper 共用，避免复制粘贴。
    """
    if _is_empty(raw):
        return empty(
            f"工具 {tool_name} 执行成功但返回空数据",
            tool_name=tool_name,
            last_args=last_args,
        )
    return success(raw, tool_name=tool_name, truncate=truncate)


def parse_envelope(text: str) -> dict[str, Any] | None:
    """尝试把 ToolMessage.content 反解回信封 dict。失败返回 None。"""
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and "status" in obj and obj.get("status") in ("Success", "Failed"):
            return obj
    except (json.JSONDecodeError, AttributeError):
        pass
    return None

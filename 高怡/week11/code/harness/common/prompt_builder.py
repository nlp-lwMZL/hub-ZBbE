"""System prompt 的通用拼装：时间槽位 + 无工具提示。

这里不含任何业务文案——具体的 prompt 正文由各 agent 类自己提供，
本模块只负责两件所有 agent 都要做的事：
    1. 把「当前时间快照」拼到 prompt 末尾（相对时间要靠它推算）
    2. 本次运行没有可用工具时，补一段说明，避免模型幻觉调用工具
"""
from __future__ import annotations

from datetime import datetime

# 星期映射：周一=0 → "一" ... 周日=6 → "日"
_WEEKDAY_CN = ["一", "二", "三", "四", "五", "六", "日"]

NO_TOOLS_NOTICE = (
    "\n\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    "【当前无可用工具】\n"
    "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    "本次运行未启用任何工具。请直接用你的已有知识回答用户问题。\n"
    "不要尝试调用不存在的工具；如实回答，不知道就说不知道。"
)


def inject_time_slot(prompt: str, now: datetime | None = None) -> str:
    """把当前时间槽位注入 prompt（Agent 启动时快照）。"""
    t = now or datetime.now()
    time_block = (
        "\n\n【当前时间（Agent 启动时快照）】"
        f"\n- 日期：{t.strftime('%Y-%m-%d')}（YYYY-MM-DD）"
        f"\n- 星期：星期{_WEEKDAY_CN[t.weekday()]}"
        f"\n- 时间：{t.strftime('%H:%M:%S')}"
        "\n- UTC 偏移：本脚本运行时的本地时区"
    )
    return prompt + time_block


def build_system_prompt(prompt: str, has_tools: bool = True,
                        now: datetime | None = None) -> str:
    """通用拼装：时间槽位 + （无工具时）无工具说明。

    注意：agent 的上下文现在由 context/manager.py 的 ContextManager 统一拼装
    （提示词正文 + 技能清单 + 时间槽位 + 无工具说明）。本函数保留给
    「不需要技能清单」的简单调用方与测试，两处共用同一组槽位函数，规则不会分叉。
    """
    text = inject_time_slot(prompt, now=now)
    if not has_tools:
        text += NO_TOOLS_NOTICE
    return text

"""步数用尽时的诚实回答构造（不调模型，直接按工具返回的信封汇总）。

按 (tool, error_type) 聚合所有 ToolMessage，分四种情况说明：
  1. 有 Success → 用它们给部分回答，同时声明步数耗尽
  2. 全是空结果 → 说明查过哪些词、为什么没命中
  3. 有 exec_error → 说明哪些工具没调起来（服务/网络）
  4. 参数错误 → 列出被拦截的调用
"""
from __future__ import annotations

from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage

from compact.compactor import PLACEHOLDER_PREFIX
from harness.common.envelope import parse_tool_envelope
from tools.tool_result import parse_envelope


def build_exhausted_answer(messages: list[BaseMessage], max_steps: int,
                           user_input: str) -> str:
    successes: list[dict] = []     # [{tool, content, date}]
    empties: list[dict] = []       # [{tool, content}]
    exec_errors: list[dict] = []   # [{tool, content}]
    param_errors: list[dict] = []  # [{tool, content}]
    compressed: list[dict] = []    # [{tool}] 结果已被 L1 换成占位符
    unknown_failed: list[dict] = []

    # 只统计本轮：messages 里前面的轮次（含 L2 重建保留的、以及夹具合成的）
    # 同样带着 ToolMessage，算进来会把「这一轮调用了几次」说大，
    # 与 trace 里的 tool_call 事件数对不上，用户看到的数字就是假的。
    start = 0
    for i, msg in enumerate(messages):
        if isinstance(msg, HumanMessage):
            start = i
    for msg in messages[start:]:
        if not isinstance(msg, ToolMessage):
            continue
        env = parse_envelope(msg.content)
        if env is None:
            # L1 压缩把返回正文换成了占位符，调用本身是成功的，
            # 单列一档，否则汇总里各分项相加对不上总数。
            if str(msg.content).startswith(PLACEHOLDER_PREFIX):
                compressed.append({"tool": msg.name})
            else:
                unknown_failed.append({"tool": msg.name, "raw": str(msg.content)[:200]})
            continue
        tool = env.get("tool") or msg.name
        if env.get("status") == "Success":
            successes.append({"tool": tool, "content": env.get("content", "")[:500],
                              "date": env.get("date")})
        else:
            et = env.get("error_type", "")
            bucket = {
                "empty_type": empties,
                "exec_error": exec_errors,
                "parameter_error": param_errors,
            }.get(et, unknown_failed)
            bucket.append({"tool": tool, "content": env.get("content", "")[:300]})

    total_calls = (len(successes) + len(empties) + len(exec_errors)
                   + len(param_errors) + len(compressed) + len(unknown_failed))

    lines = [f"已达到最大步数限制（{max_steps} 步），Agent 停止继续调用工具。"]
    lines.append(f"\n**用户提问**：{user_input}")
    tally = (f"成功 {len(successes)} / 空结果 {len(empties)} / "
             f"执行错误 {len(exec_errors)} / 参数错误 {len(param_errors)}")
    if compressed:
        tally += f" / 结果已被压缩 {len(compressed)}"
    if unknown_failed:
        tally += f" / 结果无法解析 {len(unknown_failed)}"
    lines.append(f"**共执行 {total_calls} 次工具调用**：{tally}")

    if successes:
        lines.append(f"\n**已拿到 {len(successes)} 条有效结果**，基于它们给出部分回答：")
        for s in successes[:3]:
            content_preview = s["content"].replace("\n", " ")[:300]
            lines.append(f"  - 来自 `{s['tool']}`：{content_preview}")
        if len(successes) > 3:
            lines.append(f"  - ...以及其他 {len(successes) - 3} 条结果（因篇幅未展开）")

    if empties:
        lines.append(f"\n**{len(empties)} 次工具调用返回空**（工具正常执行但没匹配到数据）：")
        for e in empties[:3]:
            lines.append(f"  - `{e['tool']}`：{e['content'].splitlines()[0] if e['content'] else '空'}")
        if len(empties) > 3:
            lines.append(f"  - ...以及其他 {len(empties) - 3} 次空结果")
        lines.append("  → 可能原因：关键词太窄、筛选条件过严、或数据本身覆盖不到。"
                     "建议换用更宽泛的描述词，或补充更多约束让我缩小范围。")

    if exec_errors:
        lines.append(f"\n**{len(exec_errors)} 次工具调用执行失败**：")
        for e in exec_errors[:3]:
            lines.append(f"  - `{e['tool']}`：{e['content'].splitlines()[0] if e['content'] else '执行失败'}")
        lines.append("  → 可能原因：后端服务未启动、网络超时、或服务内部异常。"
                     "请检查对应服务是否正常运行。")

    if param_errors:
        lines.append(f"\n**{len(param_errors)} 次工具调用因参数问题被拦截**：")
        for e in param_errors[:3]:
            lines.append(f"  - `{e['tool']}`：{e['content'].splitlines()[0] if e['content'] else '参数错误'}")

    if not successes:
        lines.append("\n**注意**：本次运行未能从任何工具拿到有效数据，因此无法给出有依据的结论。"
                     "请根据上面列出的原因排查问题后重试。")

    return "\n".join(lines)

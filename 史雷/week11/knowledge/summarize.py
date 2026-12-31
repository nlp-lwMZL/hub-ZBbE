"""
把「结构化查询结果」交给模型，生成一段自然语言回复。

为什么单独一个模块：
    「图查询结果 → 模型回复」这件事有两个调用方——演示页面的图谱页、以及图题评测的
    LLM 对照。两边必须用**同一份提示词与同一种拼法**，否则页面上看到的回复和评测里
    统计的回复不是一回事，对比就失去意义。所以集中在这里，谁用都调它。

两个函数的分工：
    summarize_graph()   —— 输入是图谱工具返回的那段结构化文本（边/链/名单）
    summarize_context() —— 输入是检索到的若干原文片段；内部复用 pipeline 的提示词

两者刻意**不共用同一套提示词**：它们的输入形态本来就不同（一个是关系集合，一个是
原文段落），用同一套反而是误导。但两者的约束一致：只依据给定内容、没有就说没有、
给出来源、不给建议、不用 markdown。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import llm_client  # noqa: E402

# 图谱结果 → 回复。要点：
#   1. 输入是**已经算好**的结构化结果，模型只负责说人话，不允许自己再推一遍关系；
#   2. 必须把年份与页码带上——这两样是「可核验」的全部依据；
#   3. 否证类结果（「没有这条关系」）要如实说「没有」，这是图最擅长、检索最做不到的事；
#   4. 禁 markdown：展示端不渲染（页面会把 ** 显示成字面星号）。
GRAPH_SYSTEM_PROMPT = """你是投研问答助手。下面给你的是**已经查好的图谱结果**（关系、链条、名单、金额）。
请据此用自然语言回答用户的问题，遵守五条：

1. 只用给定结果里的信息，不要补充、不要推测、不要用你自己的知识修正它。
2. 结果里说「没有这条关系」，就明确回答「没有」；这是查询结论，不是查询失败。
3. 提到具体关系时带上年份与页码；结果里写「页码未定位」「年份未标注」的，如实说明。
4. 涉及股价、涨跌预测、买卖建议，一律说明无法提供。
5. 用纯文本作答，不要用 markdown 标记（如 **加粗**、# 标题、`代码`）。"""

GRAPH_USER_TEMPLATE = """【图谱查询结果】
{tool_content}

【用户的问题】
{question}

请依据上面的查询结果作答。"""


def summarize_graph(question: str, tool_content: str) -> dict:
    """
    把图谱工具返回的结构化文本交给模型，生成一段回复。

    返回 {ok, answer, usage}。模型调用失败时 ok=False，answer 里给出可读的原因，
    调用方（页面 / 评测）可以直接展示，不必自己再包一层异常处理。
    """
    q = (question or "").strip()
    ctx = (tool_content or "").strip()
    if not ctx:
        return {"ok": False, "answer": "没有可总结的查询结果。", "usage": {}}

    user = GRAPH_USER_TEMPLATE.format(tool_content=ctx, question=q or "（未提供问题）")
    msgs = [
        {"role": "system", "content": GRAPH_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
    # 输入较长（比如 18 家名单全列）时，上游偶发返回空正文。重试一次再判失败：
    # 空正文是「这次没生成出来」，不是「这题答不了」，不该记成一次失败。
    answer, usage, err = "", {}, None
    for _ in range(2):
        try:
            msg, usage = llm_client.chat(msgs, tools=None)
        except Exception as e:                   # 网络 / 鉴权 / 超时 / 返回体异常都归这里
            err = f"{type(e).__name__}: {e}"
            continue
        answer = (msg.content or "").strip()
        if answer:
            break
    if not answer:
        return {"ok": False,
                "answer": f"生成失败：{err}" if err else "模型连续两次返回空内容（可能是输入过长）",
                "usage": usage or {}}
    return {"ok": True, "answer": answer, "usage": usage or {},
            "system": GRAPH_SYSTEM_PROMPT, "user": user,
            "system_chars": len(GRAPH_SYSTEM_PROMPT), "user_chars": len(user)}


def summarize_context(question: str, hits: list[dict]) -> dict:
    """
    检索链路那边：把 top-k 原文片段交给模型，生成回复。

    这里直接复用 pipeline.build_messages —— 它的提示词就是「检索与生成」那条链路
    在用的那一份，这样「图链路 vs 检索链路」的对比里，检索侧才是它真实的样子，
    而不是为了对比临时编一个提示词。
    """
    from knowledge.pipeline import build_messages

    if not hits:
        return {"ok": False, "answer": "没有检索到可用片段。", "usage": {}}
    prompt = build_messages(question, hits)
    try:
        msg, usage = llm_client.chat([
            {"role": "system", "content": prompt["system"]},
            {"role": "user", "content": prompt["user"]},
        ], tools=None)
    except Exception as e:
        return {"ok": False, "answer": f"生成失败：{type(e).__name__}: {e}", "usage": {}}

    answer = (msg.content or "").strip()
    if not answer:
        return {"ok": False, "answer": "模型返回了空内容。", "usage": usage or {}}
    return {"ok": True, "answer": answer, "usage": usage or {},
            "system": prompt["system"], "user": prompt["user"],
            "system_chars": prompt["system_chars"], "user_chars": prompt["user_chars"]}

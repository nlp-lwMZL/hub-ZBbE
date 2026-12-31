"""
共享状态。

LangGraph 的核心就两样：状态（大家往同一份字典里写）和图（谁读完谁接着跑）。
每个节点只返回「自己改了哪些字段」，框架负责合并——所以节点之间不用互相调用。

evidence 和 log 用 Annotated[list, operator.add]：
   两路检索并行跑，各写各的；合并时不是互相覆盖，而是拼接。
   不写这个注解的话，后完成的那一路会把先完成的那一路整个盖掉。

numbers / analysis / scope 是普通字典，只有分析节点（和规划节点）会写，
   所以用默认的「后者覆盖前者」就够了。
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class TeamState(TypedDict):
    question: str                                   # 原始问题（真模型模式下可以是任意问题）
    scope: dict                                     # {"companies": [...], "years": [...]}：问题里提到的公司与年份
    plan: list[str]                                 # 规划者拆出的子问题
    evidence: Annotated[list[dict], operator.add]   # 证据：检索两路 + 分析取数，合并
    analysis: dict                                  # 实际执行的取数与计算计划
    numbers: dict                                   # 取到的数字与算出的派生值，id -> {...}
    draft: str                                      # 撰稿人的稿子
    review: dict                                    # 审查结果 {"passed": bool, "issues": [...]}
    loop_count: int                                 # 退回次数（防死循环）
    log: Annotated[list[str], operator.add]         # 每个节点一句话，方便回看

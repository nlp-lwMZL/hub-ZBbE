# -*- coding: utf-8 -*-
"""
最小工具注册表：只含本次作业新增的两个工具。

完整课上项目的 registry 里还有行情、新闻等六个工具。这里刻意只留两个，
是为了让作业能**独立跑通**、又不把整套项目搬过来。结构完全照搬课堂：

    TOOL_IMPLS   工具名 → 实现
    TOOL_SPECS   工具名 / 描述 / 参数（Function Call 用的 schema）
    TOOL_NAMES   工具名清单（评测、日志用）
    dispatch()   循环实际调用工具的唯一入口

合回完整项目时，把下面三段并进课堂 registry 即可：
  ① 顶部 import
  ② TOOL_IMPLS 里加两行
  ③ TOOL_SPECS 末尾加两个 dict
（README 附录 A 有可直接照抄的片段。）
"""

from . import calculator, langid

# ---------------------------------------------------------------- 工具实现

TOOL_IMPLS = {
    "detect_language": langid.detect_language,
    "calculate": calculator.calculate,
}

# ---------------------------------------------------------------- Schema 定义

# 工具描述（description）不是写给老师看的，是写给模型看的：
# 模型完全靠它决定调哪个工具、什么时候调。两段描述都写清了
# 「什么时候用」和「边界在哪」——这比写「这是一个语种工具」有用得多。
TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "detect_language",
            "description": "判断一段文本的语种（支持 ar/en/es/hi/ja/pt/ru/zh 八种）。"
                           "用于：用户用非中文提问时先确认语种；拿到外文新闻、公告原文、"
                           "邮件时不确定是哪国语言。只判断语种，不翻译。"
                           "注意：法语、德语等不在支持列表里的语言也会被强行归到最接近的一类，"
                           "结果要结合置信度看；它不是万能的语种检测器。",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "要判断语种的原文，建议整句、至少 3 个字符；"
                                       "不要只给一个词，短文本置信度会明显下降。",
                    }
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "计算确定性的算术表达式：加减乘除、整除 //、取余 %、乘方 **、"
                           "括号，以及 abs / round / min / max / sqrt。"
                           "凡是需要精确数字的地方都用它（股价×股数、佣金、涨跌幅、复利、比例折算），"
                           "不要心算。百分数先换成小数（5% 写成 0.05）；只算数，不带单位。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "纯算术表达式，如 (1478.93*300)*(1+0.005) 或 "
                                       "round(12.34/56.78*100, 2)。不要带中文、单位、等号。",
                    }
                },
                "required": ["expression"],
            },
        },
    },
]

TOOL_NAMES = [s["function"]["name"] for s in TOOL_SPECS]


def get_specs(names: list[str] | None = None) -> list[dict]:
    """取工具的 schema。传 names 可以只暴露一部分。"""
    if not names:
        return TOOL_SPECS
    wanted = set(names)
    return [s for s in TOOL_SPECS if s["function"]["name"] in wanted]


def dispatch(name: str, args: dict) -> dict:
    """
    执行一个工具。永远不抛异常——失败也要变成结构化结果，
    否则一次工具报错就把整条 Agent 循环打断，学生看不到「失败后怎么恢复」。

    两个新工具内部已经各自兜了异常，这里是最后一道防线：
    模型传错参数名（TypeError）或工具里漏掉的意外，都在这一层收住。
    """
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return {"ok": False, "content": f"没有名为 {name} 的工具",
                "error_type": "exec_error", "latency_ms": 0, "data": None}

    try:
        return impl(**args)
    except TypeError as e:
        return {"ok": False, "content": f"参数不匹配：{e}",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
    except Exception as e:  # 兜底，保证循环不断
        return {"ok": False, "content": f"工具执行异常：{type(e).__name__}: {e}",
                "error_type": "exec_error", "latency_ms": 0, "data": None}

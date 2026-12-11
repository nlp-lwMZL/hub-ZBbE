"""
工具注册表：一处定义 schema，三处（Function Call / CLI / MCP）共用。

当前只保留 calculate 一个工具：模型负责给出表达式，程序负责精确求值。
工具名、参数名、返回结构在这里定一次，三种接入方式只负责「怎么把它暴露出去」。

工具描述（description）不是写给老师看的，是写给模型看的：
模型完全靠它决定调哪个工具、传什么参数。
"""

from . import calculator

# ---------------------------------------------------------------- 工具实现

TOOL_IMPLS = {
    "calculate": calculator.calculate,
}

# ---------------------------------------------------------------- Schema 定义

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "执行精确的算术计算：加、减、乘、除、整除、取余、乘方、括号，"
                "以及 sqrt / abs / round / min / max 和常量 pi / e。"
                "凡是答案需要「由数字算出来」的问题都用它，尤其是多步运算、大数、"
                "小数和百分比——不要自己在心里算，心算容易在末位或小数点上出错。"
                "百分数写成 (x/100)。不支持变量赋值和方程求解。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "算术表达式字符串。示例：(1469.65-1400)/1400*100、"
                                       "round(1234.567*1.13, 2)、sqrt(2)",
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


def get_python_schema() -> list[dict]:
    """
    CLI 模式用：只要参数名和是否必填，不需要 OpenAI 那一层 type/function 包装。
    这个「同一份定义、两种视图」正是三种接入方式能共存的根基。
    """
    out = []
    for s in TOOL_SPECS:
        fn = s["function"]
        out.append({
            "name": fn["name"],
            "description": fn["description"],
            "params": fn["parameters"]["properties"],
            "required": fn["parameters"].get("required", []),
        })
    return out


def dispatch(name: str, args: dict) -> dict:
    """
    执行一个工具。永远不抛异常——失败也要变成结构化结果，
    否则一次参数错误就把整条 Agent 循环打断。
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

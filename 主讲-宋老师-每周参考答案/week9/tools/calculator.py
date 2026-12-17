# -*- coding: utf-8 -*-
"""
计算器工具：把「算数」从模型手里拿走，交给确定性的解释器。

为什么需要它：
  LLM 做乘除、百分比、复利经常算错，而且错得很像对的——不核对根本看不出来。
  这类问题不该让模型心算：把表达式交给一个确定性求值器，模型只负责把结果组织成话。

为什么不用 eval()：
  eval("__import__('os').system('...')") 能直接执行任意代码。
  模型生成的参数是不可信输入，工具又是进程内直接执行的，用 eval 等于把
  整台机器交给模型。这里用 ast 解析 + 节点白名单：只允许数字、四则运算、
  乘方和几个数学函数，其他语法一律拒绝。

能力边界（写进返回消息里）：
  只做纯算术，不认单位、不认中文、不认「%」符号。
  「5%」要写成 0.05；「300 股 × 1480 元」只算数字 300*1480，单位由模型自己说明。
"""

import ast
import math
import time

if __package__:
    from . import messages          # 作为 tools 包的成员被 registry 导入时
else:                               # 直接调试：python tools/calculator.py "1+2*3"
    import messages

MAX_EXPR_LEN = 200          # 表达式长度上限：正常算式不会超过这个数
MAX_INT_BITS = 256          # 整数结果位数上限，挡住 9**9**9 这类「算到天荒地老」
MAX_POW_EXP = 1000          # 乘方指数的上限，先挡一层再计算
MAX_ARGS = 4                # 函数参数个数上限

# 白名单函数：够用即可。不引入 open/eval/exec/__import__ 这类入口。
_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
}


class _CalcError(ValueError):
    """表达式不合法（语法、类型、除零、结果过大），统一转成参数错误消息。"""


def _guard(value: int | float) -> int | float:
    """每次运算后检查一次，避免算出一个塞不进内存的整数。"""
    if isinstance(value, int) and value.bit_length() > MAX_INT_BITS:
        raise _CalcError(f"结果过大（超过 {MAX_INT_BITS} 位整数），请缩小数量级或改用科学计数法")
    return value


def _eval_node(node: ast.AST, depth: int = 0):
    """按白名单递归求值。任何一个不在白名单里的节点都会抛 _CalcError。"""
    if depth > 30:
        raise _CalcError("表达式嵌套太深，请拆成几步计算")

    if isinstance(node, ast.Expression):
        return _eval_node(node.body, depth + 1)

    if isinstance(node, ast.Constant):
        # bool 是 int 的子类，True+1 也能算，但那不是用户想要的计算，直接拒绝
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise _CalcError(f"只支持数字，收到了 {type(node.value).__name__}")
        return node.value

    if isinstance(node, ast.UnaryOp):
        value = _eval_node(node.operand, depth + 1)
        if isinstance(node.op, ast.USub):
            return -value
        if isinstance(node.op, ast.UAdd):
            return +value
        raise _CalcError(f"不支持的一元运算符：{type(node.op).__name__}")

    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, depth + 1)
        right = _eval_node(node.right, depth + 1)
        op = node.op
        if isinstance(op, ast.Add):
            return _guard(left + right)
        if isinstance(op, ast.Sub):
            return _guard(left - right)
        if isinstance(op, ast.Mult):
            return _guard(left * right)
        if isinstance(op, ast.Div):
            if right == 0:
                raise _CalcError("除数为 0，表达式无意义")
            return _guard(left / right)
        if isinstance(op, ast.FloorDiv):
            if right == 0:
                raise _CalcError("除数为 0，表达式无意义")
            return _guard(left // right)
        if isinstance(op, ast.Mod):
            if right == 0:
                raise _CalcError("除数为 0，取余无意义")
            return _guard(left % right)
        if isinstance(op, ast.Pow):
            # 先挡指数，再算：9**9**9 会在算完内层之后卡死，不能等算完再检查
            if isinstance(left, int) and isinstance(right, int) and right > MAX_POW_EXP:
                raise _CalcError(f"指数过大（上限 {MAX_POW_EXP}），请分开计算或改用对数")
            return _guard(left ** right)
        raise _CalcError(f"不支持的运算符：{type(op).__name__}")

    if isinstance(node, ast.Call):
        # 只允许「函数名(参数...)」这一种调用形式，且函数名必须在白名单里
        if not isinstance(node.func, ast.Name):
            raise _CalcError("只支持调用 abs / round / min / max / sqrt")
        name = node.func.id
        if name not in _FUNCS:
            raise _CalcError(f"不支持的函数：{name}")
        if node.keywords:
            raise _CalcError("不支持关键字参数")
        if len(node.args) > MAX_ARGS:
            raise _CalcError(f"参数太多（最多 {MAX_ARGS} 个）")
        args = [_eval_node(a, depth + 1) for a in node.args]
        try:
            return _guard(_FUNCS[name](*args))  # type: ignore[operator]
        except (TypeError, ValueError) as e:
            raise _CalcError(f"{name}() 参数不合法：{e}") from e

    # 变量名、属性访问、列表、字符串、比较、赋值……全部落到这里
    raise _CalcError(f"不支持的语法：{type(node).__name__}")


def calculate(expression: str) -> dict:
    """
    计算一个纯算术表达式。返回 {ok, content, error_type, latency_ms, data}。

    示例：calculate("1478.93*300*(1+0.005)") → 445896.5（未四舍五入）
    """
    started = time.perf_counter()
    result = {"ok": False, "content": "", "error_type": None,
              "latency_ms": 0, "data": None}

    expr = str(expression or "").strip()
    if not expr:
        result["content"] = messages.param_block(
            "calculate", "expression", "非空的算术表达式", expr,
            example='calculate(expression="1478.93*300*(1+0.005)")',
        )
        return result
    if len(expr) > MAX_EXPR_LEN:
        result["content"] = messages.param_block(
            "calculate", "expression", f"不超过 {MAX_EXPR_LEN} 个字符的表达式", expr[:40] + "…",
            example="把长算式拆成几步，每步单独调用一次",
        )
        return result

    try:
        # mode="eval" 只允许一个表达式；parse 失败会抛 SyntaxError，
        # 在下面转成带正确示例的参数错误。
        tree = ast.parse(expr, mode="eval")
        value = _eval_node(tree)
        if isinstance(value, float) and not math.isfinite(value):
            raise _CalcError("结果是无穷大/NaN，请检查除数或乘方")
    except SyntaxError as e:
        result["content"] = messages.param_block(
            "calculate", "expression",
            "合法算术表达式（数字、+ - * / // % **、括号、abs/round/min/max/sqrt）",
            expr, example='calculate(expression="round(1478.93*300*1.005, 2)")',
        )
        return result
    except _CalcError as e:
        result["content"] = messages.param_block(
            "calculate", "expression", str(e), expr,
            example='百分数先换成小数：5% → 0.05；乘方用 **：1.005**3',
        )
        return result
    except ZeroDivisionError:
        result["content"] = messages.fail_block(
            "计算", "除数为 0，表达式无意义。", next_steps=["检查分母是不是漏填/算错", "改用其他表达式重新计算"],
        )
        result["error_type"] = "exec_error"
        return result
    except Exception as e:  # 兜底：任何意外都变成结构化结果，不能打断 Agent 循环
        result.update(error_type="exec_error", content=messages.fail_block(
            "计算", f"计算失败：{type(e).__name__}: {e}", next_steps=["检查表达式写法", "拆成几步分别计算"]))
        return result

    # 展示用：整数原样输出；浮点先取 12 位有效数字（避免把 446219.99999999994
    # 这种二进制尾差直接甩给模型抄），再把精确值单独列一行——
    # 需要严格数值时模型能看到真实值，需要写进回答时用干净的那一行。
    if isinstance(value, int):
        shown, exact = str(value), None
    else:
        shown = f"{value:.12g}"
        exact = f"浮点精确值：{value!r}" if repr(value) != shown else None

    notes = [
        "只做纯算术，不带单位：元/股/百分比要由你按题意换算，回答时把单位说清楚。",
        "需要保留固定位数请用 round(x, n)，不要在回答里手写四舍五入。",
    ]
    result.update(
        ok=True,
        latency_ms=int((time.perf_counter() - started) * 1000),
        data={"expression": expr, "value": value,
              "type": "int" if isinstance(value, int) else "float"},
        content=messages.ok_block(
            "计算", f"{expr} = {shown}",
            items=[exact] if exact else None,
            source="本地计算器（AST 白名单求值，无网络）",
            note="\n".join(notes),
        ),
    )
    return result


if __name__ == "__main__":  # 单独调试：python tools/calculator.py "1+2*3"
    import sys

    print(calculate(" ".join(sys.argv[1:]) or "1+2*3")["content"])

"""
安全计算器：只算四则运算，不执行任意代码。

为什么不用 eval：模型给的表达式可能夹带函数调用（__import__ 之类），
   用 ast 白名单只放行数字与 + - * / // % **，其余一律拒绝。
"""

from __future__ import annotations

import ast
import operator
import time

from .base import err, ok

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}


def _eval(node) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _eval(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    raise ValueError(f"不支持的表达式元素：{type(node).__name__}")


def calculate(expression: str) -> dict:
    t0 = time.perf_counter()
    try:
        value = _eval(ast.parse(expression or "", mode="eval"))
    except ZeroDivisionError:
        return err("除数为 0", "exec_error", t0)
    except (SyntaxError, ValueError) as e:
        return err(f"表达式不合法：{e}（只支持数字与 + - * / // % **）", "bad_args", t0)
    return ok(f"{value:.6g}", t0, value=value)

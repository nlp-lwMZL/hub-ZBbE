"""本地十进制四则运算。"""

import ast
import operator
import re
from decimal import Decimal, DivisionByZero, InvalidOperation, localcontext

_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _evaluate(node: ast.expr, expression: str) -> Decimal:
    """递归计算语法树。以 (2 + 3) * 4 为例，乘法节点先求出左侧的和，再乘以 4。"""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        # 从原算式截取数字文本，让 Decimal 直接读入 "0.1"，避免引入 float 的舍入误差。
        return Decimal(ast.get_source_segment(expression, node))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate(node.operand, expression)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](
            _evaluate(node.left, expression), _evaluate(node.right, expression)
        )
    raise ValueError("仅支持十进制数字、括号和四则运算")


def calculate(expression: str) -> dict:
    """执行 Agent 传入的算式，通过工具注册表约定的字段返回结果或错误。"""
    try:
        if not isinstance(expression, str) or len(expression) > 256:
            raise ValueError("请输入 256 字符以内的算式")
        expression = expression.strip()
        if not re.fullmatch(r"[0-9.+*/() \t-]+", expression):
            raise ValueError("仅支持十进制数字、括号和四则运算")
        # 这里只把算式解析成语法树。像 ** 这样的组合也能通过字符检查，
        # 实际求值时由 _evaluate 检查节点和运算符，只执行支持的运算。
        tree = ast.parse(expression, mode="eval")
        with localcontext() as ctx:
            # 28 指有效数字位数，例如 1 / 3 会按此精度舍入。设置只对本次计算生效。
            ctx.prec = 28
            result = str(_evaluate(tree.body, expression))
    except (InvalidOperation, DivisionByZero):
        # Decimal 对 0 / 0 和 1 / 0 抛出不同异常，给 Agent 的纠错提示相同。
        error = "除数不能为零"
    except SyntaxError:
        error = "算式语法错误，请检查数字、运算符和括号"
    except ValueError as exc:
        error = str(exc)
    else:
        return {"ok": True, "content": result, "data": {"result": result},
                "error_type": None, "latency_ms": 0}
    return {"ok": False, "content": error, "data": None,
            "error_type": "exec_error", "latency_ms": 0}

"""计算器的工具描述和本地实现。"""

import ast
import operator
import re
from decimal import Decimal, localcontext


MAX_EXPRESSION_LENGTH = 256
CALCULATOR_TOOL = {
    "type": "function",
    "function": {
        "name": "calculate",
        "description": "计算四则运算表达式。把自然语言中的数字和运算关系转换成算式后传入。",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": (
                        "使用十进制数字、英文括号和 + - * /，例如 (220 * 3) * 0.85 + 12。"
                        "百分比请先转换成小数。"
                    ),
                    "maxLength": MAX_EXPRESSION_LENGTH,
                },
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
    },
}

BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def calculate(expression: str) -> str:
    """按运算优先级计算表达式，返回十进制字符串。"""
    expression = expression.strip()
    if not expression or len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError(f"算式长度须为 1 到 {MAX_EXPRESSION_LENGTH} 个字符。")
    if not re.fullmatch(r"[0-9.+*/() \t-]+", expression):
        raise ValueError("算式只能包含十进制数字、英文括号和 + - * /。")

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        raise ValueError("算式语法有误，请检查括号和运算符。") from None

    with localcontext() as context:
        context.prec = 28
        result = _evaluate(tree.body, expression)

    if result.is_zero():
        return "0"
    formatted = format(result, "f")
    return formatted.rstrip("0").rstrip(".") if "." in formatted else formatted


def _evaluate(node: ast.expr, expression: str) -> Decimal:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        # 从原始文本构造 Decimal，避免 AST 中的 float 值引入精度误差。
        return Decimal(ast.get_source_segment(expression, node))
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY_OPERATORS:
        left = _evaluate(node.left, expression)
        right = _evaluate(node.right, expression)
        if isinstance(node.op, ast.Div) and right.is_zero():
            raise ValueError("除数不能为 0。")
        return BINARY_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY_OPERATORS:
        return UNARY_OPERATORS[type(node.op)](_evaluate(node.operand, expression))
    raise ValueError("只支持加、减、乘、除及正负号。")

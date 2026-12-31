import ast
import math
import operator

OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def _number(node):
    # 仅解释数字和白名单运算符，拒绝变量、属性访问和函数调用。
    match node:
        case ast.Constant(value=n) if type(n) in (int, float):
            value = n
        case ast.UnaryOp(op=ast.USub(), operand=x):
            value = -_number(x)
        case ast.UnaryOp(op=ast.UAdd(), operand=x):
            value = _number(x)
        case ast.BinOp(left=x, op=op, right=y) if type(op) in OPS:
            a, b = _number(x), _number(y)
            if isinstance(op, ast.Pow) and abs(b) > 100:
                raise ValueError("指数绝对值不能超过 100")
            value = OPS[type(op)](a, b)
        case _:
            raise ValueError("不支持的表达式")
    if isinstance(value, complex) or abs(value) > 10**100 or not math.isfinite(value):
        raise ValueError("超出实数计算范围")
    return value


async def calculate(expression: str) -> str:
    if len(expression) > 256:
        raise ValueError("表达式过长")
    return str(_number(ast.parse(expression.strip(), mode="eval").body))

"""
计算器工具：把「算」从模型的生成能力里拿出来，交给确定性的程序。

为什么模型需要一个计算器：
  模型擅长决定「算什么」，不擅长「算得准」。多位数乘除、百分比、复利、
  汇率折算这类运算，它经常在末位数字或小数点上出错，而且错得非常自信。
  工具的价值就是把「算」从概率性生成变成确定性执行——模型负责给表达式，
  程序负责给结果。

安全边界（这个文件最重要的一课）：
  **绝对不能用 eval()。** 表达式来自模型输出，等于一段不可信输入，
  eval("__import__('os').system('rm -rf /')") 可以直接执行任意代码。
  这里用 AST 白名单：只放行数字、四则运算、乘方/取余/整除、括号和几个
  数学函数；属性访问、下标、赋值、lambda、推导式、导入等节点一律拒绝。
  这和 CLI 模式的子命令白名单是同一个思路——**表达力换安全**。

数值精度：
  全程用 decimal.Decimal，不用 float。0.1 + 0.2 在 float 下是
  0.30000000000000004，在金额场景里这种尾差会被当成数据错误。
  展示时最多保留 15 位有效数字并去掉末尾多余的 0，整数结果原样输出。
"""

import ast
import math
import operator
import time
from decimal import Decimal, DecimalException, InvalidOperation, ROUND_HALF_UP, localcontext

from . import messages

# 表达式长度与规模上限：防止模型（或用户）塞一整段程序进来拖垮进程。
MAX_EXPR_LEN = 500
MAX_NODES = 200
# 指数上限：挡住 9**9**9 这类「写起来很短、算起来爆炸」的表达式。
MAX_EXPONENT = 1000
# 结果量级上限（十进制指数），超过就认为没有计算意义。
MAX_ADJUSTED = 1000
# 求值精度必须覆盖「1000 位整数」这种合法结果，否则 2**100 会被舍入成
# 1267650600228229401496703205000。多给 100 位余量用于中间除法。
EVAL_PRECISION = MAX_ADJUSTED + 100

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}

# 常量用 Decimal 字符串，避免 math.pi 的二进制浮点尾巴。
_CONSTANTS = {
    "pi": Decimal("3.14159265358979323846264338327950288419716939937510"),
    "e": Decimal("2.71828182845904523536028747135266249775724709369996"),
}

# 模型偶尔会把运算符写成中文/全角形式，先做一次无害归一，减少「格式错」类失败。
_TRANS = str.maketrans({
    "×": "*", "÷": "/", "−": "-", "–": "-", "—": "-",
    "（": "(", "）": ")", "，": ",", "％": "%",
})


class CalcError(ValueError):
    """表达式不合法 / 无法求值。消息直接写给模型看。"""


def _normalize(expr: str) -> str:
    return expr.translate(_TRANS).strip()


def _count_nodes(node: ast.AST) -> int:
    return 1 + sum(_count_nodes(child) for child in ast.iter_child_nodes(node))


def _sqrt(value: Decimal) -> Decimal:
    if value < 0:
        raise CalcError("sqrt 的参数不能是负数")
    with localcontext() as ctx:
        ctx.prec = 34
        return value.sqrt()


def _round(value: Decimal, ndigits: Decimal = Decimal(0)) -> Decimal:
    """
    四舍五入到指定小数位。

    刻意用 ROUND_HALF_UP 而不是 Python 默认的银行家舍入：
    财务口径里 round(2.5) 应该是 3，而不是 2。
    """
    try:
        n = int(ndigits)
    except (TypeError, ValueError):
        raise CalcError("round 的第二个参数必须是整数")
    if ndigits != n:
        raise CalcError("round 的第二个参数必须是整数")
    if abs(n) > 100:
        raise CalcError("round 的小数位数不能超过 100")
    with localcontext() as ctx:
        # 精度要能容纳大整数的全部数字，否则 quantize 会抛 InvalidOperation。
        ctx.prec = EVAL_PRECISION
        return value.quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP)


def _min(*values: Decimal) -> Decimal:
    if not values:
        raise CalcError("min 至少需要一个参数")
    return min(values)


def _max(*values: Decimal) -> Decimal:
    if not values:
        raise CalcError("max 至少需要一个参数")
    return max(values)


_FUNCTIONS = {
    "sqrt": _sqrt,
    "abs": abs,
    "round": _round,
    "min": _min,
    "max": _max,
}


def _pow(base: Decimal, exponent: Decimal) -> Decimal:
    if exponent != exponent.to_integral_value() and base < 0:
        raise CalcError("负数不能开非整数次方")
    if abs(exponent) > MAX_EXPONENT:
        raise CalcError(f"指数绝对值不能超过 {MAX_EXPONENT}")
    try:
        value = base ** exponent
    except (InvalidOperation, ZeroDivisionError, DecimalException) as e:
        raise CalcError(f"乘方无法计算：{type(e).__name__}")
    _guard_range(value)
    return value


def _guard_range(value: Decimal) -> None:
    if not value.is_finite():
        raise CalcError("结果超出可计算范围")
    if value != 0 and abs(value.adjusted()) > MAX_ADJUSTED:
        raise CalcError("结果太大或太小，超出可计算范围")


def _eval_node(node: ast.AST) -> Decimal:
    """递归求值。只认白名单里的节点，其余全部拒绝——这就是安全边界。"""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        value = node.value
        # bool 是 int 的子类，必须显式排除，否则 True 会被当成 1。
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise CalcError(f"不支持的常量 {value!r}；只允许十进制数字")
        if isinstance(value, float) and not math.isfinite(value):
            raise CalcError("数字太大，超出可精确表示的范围")
        return Decimal(str(value))

    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise CalcError(f"不支持的一元运算符 {type(node.op).__name__}")
        return op(_eval_node(node.operand))

    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Pow):
            return _pow(_eval_node(node.left), _eval_node(node.right))
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise CalcError(f"不支持的运算符 {type(node.op).__name__}；只允许 + - * / // % **")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise CalcError("除数不能为 0")
        try:
            return op(left, right)
        except (InvalidOperation, DecimalException) as e:
            raise CalcError(f"运算无法完成：{type(e).__name__}")

    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        raise CalcError(f"未知名称 {node.id!r}；不支持变量，常量只有 pi / e")

    if isinstance(node, ast.Tuple):
        # "1,000" 会被 Python 解析成元组 (1, 0)，单独给一句更好懂的提示。
        raise CalcError("不支持逗号分组；千分位数字请去掉逗号（写成 1000 而不是 1,000）")

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise CalcError("只允许直接调用 sqrt / abs / round / min / max，不支持属性调用")
        name = node.func.id
        fn = _FUNCTIONS.get(name)
        if fn is None:
            raise CalcError(f"不支持的函数 {name!r}；可用：sqrt / abs / round / min / max")
        if node.keywords:
            raise CalcError("函数不支持关键字参数")
        args = [_eval_node(arg) for arg in node.args]
        try:
            return fn(*args)
        except TypeError:
            raise CalcError(f"{name} 的参数个数不对")
        except DecimalException as e:
            raise CalcError(f"{name} 无法计算：{type(e).__name__}")

    # 属性访问、下标、赋值、lambda、推导式、导入……全部落在这里。
    raise CalcError(f"不支持的语法 {type(node).__name__}；只允许数字、运算符、括号和数学函数")


def evaluate(expression: str) -> Decimal:
    """对表达式求值。成功后返回 Decimal，失败抛 CalcError。"""
    raw = (expression or "").strip()
    if not raw:
        raise CalcError("表达式不能为空")
    if len(raw) > MAX_EXPR_LEN:
        raise CalcError(f"表达式太长（{len(raw)} 字符），上限 {MAX_EXPR_LEN}")

    expr = _normalize(raw)
    # 百分号不在 Python 语法里，提前给一句能直接照做的改写提示。
    if "%" in expr:
        raise CalcError("不支持百分号；请把 50% 写成 (50/100)，涨跌幅写成 (现价-昨收)/昨收*100")

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise CalcError(f"表达式语法错误：{e.msg}")

    if _count_nodes(tree) > MAX_NODES:
        raise CalcError("表达式过于复杂")

    with localcontext() as ctx:
        ctx.prec = EVAL_PRECISION
        value = _eval_node(tree)

    if not isinstance(value, Decimal):  # 理论上不会发生，兜底
        raise CalcError("计算结果不是数值")
    _guard_range(value)
    return value


def _fmt_result(value: Decimal) -> str:
    """
    结果的展示格式。

    整数原样输出（大整数不因显示被截断）；小数最多保留 15 位有效数字，
    再去掉末尾多余的 0。刻意不加千分位逗号——模型抄写带逗号的数字更容易漏位。
    """
    if value == 0:
        return "0"
    if value == value.to_integral_value():
        text = format(value, "f")
        return text.split(".")[0] if "." in text else text

    with localcontext() as ctx:
        ctx.prec = 15
        rounded = +value
    text = format(rounded, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def calculate(expression: str) -> dict:
    """
    计算器的工具实现。返回结构与其它工具一致：
    {ok, content, error_type, latency_ms, data}。

    content 是给模型看的提示词：成功时给出「表达式 = 结果」并说明可
    直接引用；失败时给原因和可照做的改写示例，避免它原样重发。
    """
    started = time.perf_counter()
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}

    raw = (expression or "").strip()
    if not raw:
        result.update(
            error_type="exec_error",
            content=messages.param_block(
                "calculate", "expression",
                "非空的算术表达式字符串",
                expression,
                example="(1469.65-1400)/1400*100",
            ),
        )
        return result

    try:
        value = evaluate(raw)
    except CalcError as e:
        result.update(
            error_type="exec_error",
            latency_ms=int((time.perf_counter() - started) * 1000),
            content=messages.param_block(
                "calculate", "expression",
                f"合法的算术表达式（本次问题：{e}）",
                raw,
                example="(1469.65-1400)/1400*100 或 round(1234.567*1.13, 2)",
            ),
        )
        return result

    text = _fmt_result(value)
    result.update(
        ok=True,
        latency_ms=int((time.perf_counter() - started) * 1000),
        data={"expression": raw, "result": text},
        content=messages.ok_block(
            "计算",
            f"{raw} = {text}",
            source="本地 Decimal 精确计算",
            note="结果是确定性的，可直接引用；需要限定小数位时用 round(表达式, 位数)。",
        ),
    )
    return result

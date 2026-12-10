"""
计算器工具：让 Agent 用 Python 算数，而不是自己心算。

为什么要做成工具（而不是让模型直接算）：
  模型的口算在多位小数、开方、百分比、括号嵌套上很容易错；
  而一个算错的数字写进答案，在评测里会被溯源率直接判成「编造」——
  看起来最像正确答案的错误，恰好是最危险的那一类（第四段讲的病 3）。
  所以：凡是加减乘除、平方开方、百分比、取整、四舍五入，一律走这个工具。

安全：表达式是模型生成的，**绝不能裸 eval**。
  这里先用 ast 做白名单校验（只允许算术节点 + 白名单里的数学函数与常量），
  再在 `__builtins__` 被清空的命名空间里 eval —— 保留 eval 的表达力，又不给任意代码执行。
  被挡住的写法：属性访问（().__class__.__bases__）、下标、赋值、lambda、推导式、
  import、f-string、字符串常量。这些都是「模型想临时干点别的」的常见入口。

设计对齐 tools/messages.py 的四条硬规则：
  · 成功消息带「表达式 / 结果 / 精度 / 来源 / 时间」——模型不必自己补任何东西；
  · 参数与语法错误给「正确示例」——只说「格式错了」等于让它猜，它会原样重发；
  · 除零 / 定义域 / 溢出与「格式错」分开措辞——前者是算不出来，后者是写法不对；
  · 结果不带千分位逗号——模型抄写带逗号的数字容易漏位，抄错就成编造。
"""

from __future__ import annotations

import ast
import math
import re
import time

from . import messages

# ---------------------------------------------------------------- 限制参数
# 这些上限不是为了「防坏人」，而是为了不让一条表达式把课堂演示挂住：
# 2**100000000 会把内存吃光和把 CPU 占满，9**9**9 同理。
MAX_EXPRESSION_LEN = 400
MAX_PRECISION = 12
MAX_POW_EXPONENT = 512
MAX_INT_BITS = 4096

# ---------------------------------------------------------------- 白名单
# 只放「常用计算方法」：绝对值、取整、四舍五入、开方、指数对数、三角、阶乘、最大公约数。
# 注意：函数名要连 eval 的命名空间一起给，模型才能直接写 sqrt(2) 这种写法。
_SAFE_FUNCS: dict[str, object] = {
    "abs": abs, "round": round, "min": min, "max": max, "pow": pow,
    "int": int, "float": float,
    "sqrt": math.sqrt, "isqrt": math.isqrt,
    "exp": math.exp, "log": math.log, "log10": math.log10, "log2": math.log2,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan, "atan2": math.atan2,
    "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
    "degrees": math.degrees, "radians": math.radians,
    "floor": math.floor, "ceil": math.ceil, "trunc": math.trunc, "fabs": math.fabs,
    "factorial": math.factorial, "gcd": math.gcd, "hypot": math.hypot,
    "fmod": math.fmod, "cbrt": getattr(math, "cbrt", None),  # cbrt 要 3.11+
}
_SAFE_FUNCS = {k: v for k, v in _SAFE_FUNCS.items() if callable(v)}

_SAFE_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}

# 允许出现的语法节点：只有算术表达式，没有赋值/属性/下标/函数定义。
_ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
    ast.Call, ast.Name, ast.Load,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.UAdd, ast.USub,
)

_FUNC_HINT = "abs / round / min / max / sqrt / exp / log / sin / cos / floor / ceil / factorial"

# ---------------------------------------------------------------- 表达式规范化
# 用户和模型都可能写中文符号、全角字符、^ 当乘方。先统一成 Python 能解析的标准写法。
_TRANS = str.maketrans({
    "×": "*", "✕": "*", "＊": "*",
    "÷": "/", "／": "/",
    "＋": "+", "－": "-", "−": "-", "–": "-", "—": "-",
    "（": "(", "）": ")", "［": "[", "］": "]",
    "，": ",", "．": ".",
    "％": "%", "＾": "^",
    "²": "**2", "³": "**3",
})

# √9 / √(1+2)：直接映射成 sqrt(...)，否则「√」会被解析器当成非法字符
_SQRT_RE = re.compile(r"√\s*(\([^()]*\)|\d+(?:\.\d+)?)")


def normalize_expression(raw: str) -> str:
    """把各种写法归一成一条标准 Python 算术表达式（不执行，只做文本处理）。"""
    expr = _SQRT_RE.sub(r"sqrt(\1)", raw)
    expr = expr.translate(_TRANS)
    expr = expr.replace("^", "**")          # 数学写法 2^10 → Python 的 2**10
    expr = expr.strip()
    # 模型经常把「= 结果」也带上，尾部等号属于噪声
    expr = expr.rstrip("= ＝")
    return expr.strip()


# ---------------------------------------------------------------- 输出格式化
def _fmt(value: object, precision: int) -> str:
    """
    结果的显示格式。

    规则（和 messages.num 同一个理由）：
      · 整数结果不带小数点（写 7 而不是 7.000000），模型更不容易抄错；
      · 小数按 precision 位保留，去掉尾巴上的 0；
      · 特别小/特别大的数走科学计数法，避免出现 0.000000 这种把值吃掉的显示；
      · 全程不加千分位逗号。
    """
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if not isinstance(value, float):
        return str(value)

    if value == 0:
        return "0"
    if value.is_integer() and abs(value) < 1e16:
        return str(int(value))
    if abs(value) < 1e-4 or abs(value) >= 1e16:
        return f"{value:.{max(precision, 6)}g}"

    text = f"{value:.{precision}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


# ---------------------------------------------------------------- 校验与执行
def _first_unsafe_node(tree: ast.AST) -> str | None:
    """遍历语法树，返回第一条违规说明；全部合法则返回 None。"""
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            return (f"不支持 `{type(node).__name__}` 这种写法"
                    f"（只允许数字、四则运算、括号和白名单函数）")

        if isinstance(node, ast.Call):
            func = node.func
            if not isinstance(func, ast.Name):
                return "只能用白名单函数直接调用，不支持属性调用"
            if func.id not in _SAFE_FUNCS:
                return f"不支持函数 `{func.id}`（可用：{_FUNC_HINT}）"
            if node.keywords:
                return "函数不支持关键字参数，请按位置传参，例如 round(3.14159, 2)"

        if isinstance(node, ast.Name):
            if node.id not in _SAFE_FUNCS and node.id not in _SAFE_CONSTS:
                return f"不支持变量 `{node.id}`（常量只认 pi / e / tau）"

        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            return "表达式里只能出现数字，不能出现字符串或其他类型"

        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            right = node.right
            if (isinstance(right, ast.Constant)
                    and isinstance(right.value, (int, float))
                    and abs(right.value) > MAX_POW_EXPONENT):
                return f"指数 {right.value} 太大（上限 {MAX_POW_EXPONENT}），请先化简"

    return None


def _eval_expression(expr: str) -> tuple[object | None, str, str | None]:
    """
    执行一条已规范化的表达式。

    返回 (值, 错误文案, error_type)。值为 None 时看错误文案与 error_type。
    注意：这里刻意不抛异常——一次表达式写错不该打断整条 Agent 循环。
    """
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        offset = getattr(e, "offset", None)
        # offset 常常是 1（指向开头），对定位没帮助，反而让消息更啰嗦；
        # 只有指到中间某个位置时才值得告诉模型「大概错在哪」。
        where = f"（第 {offset} 个字符附近）" if isinstance(offset, int) and offset > 1 else ""
        return None, f"语法不合法{where}：{e.msg}", "exec_error"

    unsafe = _first_unsafe_node(tree)
    if unsafe:
        return None, unsafe, "exec_error"

    # 真正的计算：__builtins__ 清空 + 只放白名单，表达力够用、没有后门。
    namespace = {"__builtins__": {}, **_SAFE_CONSTS, **_SAFE_FUNCS}
    try:
        value = eval(compile(tree, "<calculator>", "eval"), namespace)  # noqa: S307
    except ZeroDivisionError:
        return None, "除数为 0", "exec_error"
    except ValueError as e:
        # sqrt(-1) / log(0) / factorial(-1) 这类定义域问题都落在这里
        return None, f"参数超出函数定义域（{e}）", "exec_error"
    except OverflowError:
        return None, "结果超出浮点数范围", "exec_error"
    except TypeError as e:
        return None, f"参数类型或个数不对（{e}）", "exec_error"
    except Exception as e:  # 兜底，保证循环不断
        return None, f"{type(e).__name__}: {e}", "exec_error"

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None, "算出来的不是一个数字", "exec_error"
    if isinstance(value, float) and not math.isfinite(value):
        return None, "结果不是有限数（无穷大或 NaN）", "exec_error"
    if isinstance(value, int) and value.bit_length() > MAX_INT_BITS:
        return None, f"结果太大（超过 {MAX_INT_BITS} 位二进制）", "exec_error"

    return value, "", None


def _coerce_precision(precision: object) -> int:
    """precision 可能来自模型（字符串/浮点/None），统一夹到 0..12。"""
    try:
        n = int(float(precision))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        n = 6
    return max(0, min(n, MAX_PRECISION))


# ---------------------------------------------------------------- 工具入口
def calculate(expression: str, precision: int = 6) -> dict:
    """
    计算一条数学表达式。这是注册到 registry 的工具实现，签名要和 TOOL_SPECS 一致。

    例：
      calculate("3+4")                            -> 7
      calculate("(1481.41-1452.99)/1452.99*100")  -> 1.955967
      calculate("sqrt(2)", 10)                    -> 1.4142135624
      calculate("(1481.41+1452.99)/2")            -> 1467.2
    """
    result: dict = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}
    started = time.perf_counter()

    def done() -> dict:
        result["latency_ms"] = int((time.perf_counter() - started) * 1000)
        return result

    raw = (expression or "").strip() if isinstance(expression, str) else str(expression).strip()
    if not raw:
        result.update(
            error_type="exec_error",
            content=messages.param_block(
                "calculator", "expression",
                "一个数学表达式字符串，如 3+4",
                expression,
                example="expression=3+4",
            ),
        )
        return done()

    if len(raw) > MAX_EXPRESSION_LEN:
        result.update(
            error_type="exec_error",
            content=messages.param_block(
                "calculator", "expression",
                f"不超过 {MAX_EXPRESSION_LEN} 个字符的表达式",
                f"长度 {len(raw)}",
                example="expression=(1481.41-1452.99)/1452.99*100",
            ),
        )
        return done()

    # 中文/汉字基本可以断定模型把「问题」而不是「表达式」传进来了
    if re.search(r"[\u4e00-\u9fff]", raw):
        result.update(
            error_type="exec_error",
            content=messages.param_block(
                "calculator", "expression",
                "纯数学表达式（数字、运算符号、括号、白名单函数），不要带中文、单位或问句",
                raw,
                example="expression=1478.93/0.15015",
            ),
        )
        return done()

    expr = normalize_expression(raw)
    if not expr:
        result.update(
            error_type="exec_error",
            content=messages.param_block(
                "calculator", "expression", "一个非空的数学表达式", raw, example="expression=3+4",
            ),
        )
        return done()

    value, err, err_type = _eval_expression(expr)
    if value is None:
        # 除零 / 定义域 / 溢出 / 语法错统一走 fail_block：
        # 措辞里明确「这是计算本身没成立」，并给下一步，不让模型自己猜原因。
        result.update(
            error_type=err_type or "exec_error",
            content=messages.fail_block(
                "计算",
                f"`{raw}` 这个表达式没算出来 —— {err}。",
                next_steps=[
                    "检查表达式是否有笔误（括号是否配对、运算符是否写全）",
                    "除零类问题先确认除数（如基准价、总股本）不为 0",
                    "换个写法再试一次，例如把百分比拆成 (新值-旧值)/旧值*100",
                ],
            ),
        )
        return done()

    precision_n = _coerce_precision(precision)
    shown = _fmt(value, precision_n)

    # 消息要短：每一步的 observation 都会进上下文，重复的说明等于持续付费（病 4）。
    # 所以这里只保留三样东西 —— 表达式、结果、必要的口径说明。
    items = []
    if expr != raw:
        items.append(f"标准写法 {expr}")
    if isinstance(value, float) and not value.is_integer():
        items.append(f"按 {precision_n} 位小数保留")

    result.update(
        ok=True,
        data={
            "expression": raw,
            "normalized": expr,
            "result": value,
            "formatted": shown,
            "precision": precision_n,
        },
        content=messages.ok_block(
            "计算",
            f"{raw} = {shown}",
            items=items,
            source="本地计算（Python eval）",
            as_of=messages.now_str(),
            note="精确结果，可直接引用；不要再自行心算或四舍五入。",
        ),
    )
    return done()

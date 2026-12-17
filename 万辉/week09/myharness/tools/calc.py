"""
计算器工具：安全求值一个数学表达式。

和行情/新闻那几个工具最大的不同：它是**纯计算**，不联网、不查数据。
所以它不需要 fixtures、不进 mock 主键表——离线联网结果完全一致，
这也让它成为「先不接真实接口、只把工具链路跑通」最省心的练习标的。

为什么不能用 eval()：
  参数 expression 来自模型输出，属于不可信输入。eval("__import__('os').system(...)")
  就是任意代码执行。标准做法是把表达式解析成 AST，再递归求值，
  只对白名单里的节点/运算/函数放行——和 modes/cli/runner.py 的
  「命令白名单 + 不用 shell=True」是同一个安全思路。

返回值仍然是五键结构（ok / content / error_type / latency_ms / data），
和 registry.dispatch 的契约一致；差别只在失败态：计算器没有「查不到」，
只有「表达式本身不合法」（param 级，改写法重试）和「数学上无解/溢出」
（fail 级，换写法或如实说算不出来，不要编数）。
"""

import ast
import math
import operator
import re
import time

from . import messages


# ------------------------------------------------------------ 白名单

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}

# log 一律按「自然对数」处理（和 Python/计算器上的 ln 一致）；
# 需要常用对数请显式写 log10。这一点必须写进 schema，否则模型会把 log(100) 当成 2。
_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "cbrt": lambda x: math.copysign(abs(x) ** (1.0 / 3.0), x),
    "exp": math.exp,
    "ln": math.log,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "floor": math.floor,
    "ceil": math.ceil,
    "pow": None,  # 占位，下面用带保护的 _guarded_pow 覆盖
}

_MAX_LEN = 400          # 表达式过长（多半是模型在乱拼）直接判参数错误
_MAX_EXPONENT = 128     # 拦住 2**1000000 这类会把 CPU 打满的指数


class CalcError(Exception):
    """表达式能解析、但在本工具允许的语义下算不出来（除零/定义域/溢出/非法结构）。"""


def _guarded_pow(a, b):
    """幂运算：先卡指数大小，再算，避免大整数幂把进程拖死。"""
    if isinstance(b, int) and abs(b) > _MAX_EXPONENT:
        raise CalcError(f"指数过大（|指数| 不能超过 {_MAX_EXPONENT}）")
    if isinstance(b, float) and abs(b) > 1e6:
        raise CalcError("指数过大")
    try:
        r = a ** b
    except OverflowError:
        raise CalcError("结果溢出：数值超出可表示范围")
    if isinstance(r, float) and (r != r or math.isinf(r)):
        raise CalcError("结果溢出：数值超出可表示范围")
    return r


_FUNCS["pow"] = _guarded_pow


# ------------------------------------------------------------ 预处理

# 模型常混入全角运算符、用 ^ 表示幂、写中文括号。这些在语法层面就崩，
# 与其让它失败，不如先归一成 ASCII——但归一后仍非法的一律拒绝，不猜意图。
_NORMALIZE = {
    "×": "*", "＊": "*",
    "÷": "/", "／": "/",
    "＋": "+",
    "－": "-", "−": "-", "–": "-",
    "（": "(", "）": ")",
    "［": "[", "］": "]",
    "^": "**",
    "。": ".", "·": ".",
}


def _normalize(expr: str) -> str:
    s = (expr or "").strip()
    for src, dst in _NORMALIZE.items():
        s = s.replace(src, dst)
    # 去掉所有空白：3 * 4 → 3*4，模型爱带空格
    s = re.sub(r"\s+", "", s)
    return s


# ------------------------------------------------------------ AST 求值

def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        # 挡住 bool：True 是 int 的子类，但「True+1」不是我们想要的计算
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalcError("只允许数字常量（不支持字符串、布尔、None）")
        return node.value

    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Pow):
            return _guarded_pow(_eval_node(node.left), _eval_node(node.right))
        fn = _BIN_OPS.get(type(node.op))
        if fn is None:
            raise CalcError(f"不支持的运算符：{type(node.op).__name__}")
        return fn(_eval_node(node.left), _eval_node(node.right))

    if isinstance(node, ast.UnaryOp):
        fn = _UNARY_OPS.get(type(node.op))
        if fn is None:
            raise CalcError(f"不支持的一元运算符：{type(node.op).__name__}")
        return fn(_eval_node(node.operand))

    if isinstance(node, ast.Call):
        # 只允许「直接按名字调用白名单函数」，挡掉 obj.method()、(lambda)() 这类
        if not isinstance(node.func, ast.Name):
            raise CalcError("只能调用内置数学函数，不支持方法或表达式函数")
        name = node.func.id
        if name not in _FUNCS:
            raise CalcError(f"不支持的函数：{name}")
        if node.keywords:
            raise CalcError("函数参数不支持 key= 写法")
        args = [_eval_node(a) for a in node.args]
        try:
            return _FUNCS[name](*args)
        except TypeError as e:
            raise CalcError(f"{name}() 的参数不对：{e}")

    if isinstance(node, ast.Name):
        if node.id in _CONSTS:
            return _CONSTS[node.id]
        raise CalcError(f"未知的名字：{node.id}（可用常量只有 pi、e、tau）")

    raise CalcError(f"表达式里不允许出现 {type(node).__name__}")


# ------------------------------------------------------------ 渲染

def _fmt(v) -> str:
    """结果格式化：整数值不带 .0，浮点保留 10 位有效数字且去尾零。"""
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if v != v:
            return "NaN"
        if math.isinf(v):
            return "inf"
        if v.is_integer() and abs(v) < 1e15:
            return str(int(v))
        return f"{v:.10g}"
    return str(v)


def calculate(expression: str) -> dict:
    """
    计算一个数学表达式。

    返回给模型的 content 会显式回显「归一后的表达式 → 结果」，
    这样即便模型写成 sqrt(4) 而工具按 x**(0.5) 求值，它也能核对算的是不是自己要的那个式子。
    """
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}
    t0 = time.perf_counter()

    raw = (expression or "").strip()
    if not raw:
        result["error_type"] = "exec_error"
        result["content"] = messages.param_block(
            "calculate", "expression",
            "一个算术表达式（数字、+ - * / // % **、括号、sqrt/log 等函数）",
            expression, example="expression=(300750-240000)/240000*100",
        )
        return result

    expr = _normalize(raw)
    if len(expr) > _MAX_LEN:
        result["error_type"] = "exec_error"
        result["content"] = messages.param_block(
            "calculate", "expression", f"不超过 {_MAX_LEN} 个字符的表达式",
            f"{expr[:60]}…（共 {len(expr)} 字符）",
            example="expression=sqrt(2)*pi",
        )
        return result

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        result["error_type"] = "exec_error"
        result["latency_ms"] = int((time.perf_counter() - t0) * 1000)
        result["content"] = messages.param_block(
            "calculate", "expression",
            "合法算术表达式（括号配对、无多余符号、不含字母变量）",
            raw, example="expression=(1456.5*3 - 200)/7",
        ) + f"\n（解析提示：{e.msg}）"
        return result

    try:
        value = _eval_node(tree)
    except ZeroDivisionError:
        result["error_type"] = "exec_error"
        result["latency_ms"] = int((time.perf_counter() - t0) * 1000)
        result["content"] = messages.fail_block(
            "计算", "除以零：这个表达式在数学上没有结果。",
            next_steps=[
                "检查除数是不是 0（或某个中间量算出来是 0）",
                "确认公式写法，改好后重算一次",
                "不要编造一个数当作结果",
            ],
        )
        return result
    except CalcError as e:
        result["error_type"] = "exec_error"
        result["latency_ms"] = int((time.perf_counter() - t0) * 1000)
        result["content"] = messages.fail_block(
            "计算", f"无法求值：{e}",
            next_steps=[
                "按提示换一种写法（本工具支持 + - * / // % **、括号与内置函数）",
                "确认函数名和参数个数（log 是自然对数，常用对数用 log10）",
                "确实算不出来就如实说明，不要用记忆里的数代替",
            ],
        )
        return result
    except (ValueError, OverflowError) as e:
        result["error_type"] = "exec_error"
        result["latency_ms"] = int((time.perf_counter() - t0) * 1000)
        result["content"] = messages.fail_block(
            "计算", f"数学定义域或溢出错误：{e}",
            next_steps=[
                "检查定义域（如 sqrt 不能是负数、log 的参数要大于 0）",
                "缩小数值范围或改写表达式后重试",
                "仍失败就说明该式算不出来，不要编造结果",
            ],
        )
        return result

    result["ok"] = True
    result["latency_ms"] = int((time.perf_counter() - t0) * 1000)
    result["data"] = {"expression": expr, "value": value, "display": _fmt(value)}
    result["content"] = messages.ok_block(
        "计算",
        f"{expr} = {_fmt(value)}",
        items=[f"精确值 {value!r}" if not isinstance(value, int) else f"整数 {value}"],
        source="本地 AST 求值（不联网、可复现）",
        note=("这是纯数值结果，不带币种/单位；回答里要自己补上单位。"
              "log 按自然对数计算，常用对数用 log10。"),
    )
    return result

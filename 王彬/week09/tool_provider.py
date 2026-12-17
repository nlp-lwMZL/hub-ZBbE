"""Week 9 作业的本地工具。语种模型只在首次使用时加载。"""

from copy import deepcopy
from decimal import Context, Decimal, Inexact, localcontext
from functools import lru_cache
from operator import add, mul, sub, truediv
from pathlib import Path
import sys
from time import perf_counter


_LANGID_DIR = Path(__file__).resolve().parents[2] / "week3-深度学习处理文本" / "语种识别实战"
_CHECKPOINT = _LANGID_DIR / "langid_rnn_v12.pt"
_MAX_TEXT_LENGTH = 4000
_MAX_OPERAND = 10**100
_OPERATIONS = {
    "add": (add, "+"),
    "subtract": (sub, "−"),
    "multiply": (mul, "×"),
    "divide": (truediv, "÷"),
}

_TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "identify_language",
            "description": "用 Week 3 训练的本地 RNN 识别文本语种，返回语种代码和模型分数。",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "待识别的原文，保留原语种。",
                        "maxLength": _MAX_TEXT_LENGTH,
                    },
                },
                "required": ["text"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "对两个数做一次加、减、乘或除。a 是左操作数，b 是右操作数。",
            "parameters": {
                "type": "object",
                "properties": {
                    "operation": {"type": "string", "enum": list(_OPERATIONS)},
                    "a": {"type": "number"},
                    "b": {"type": "number"},
                },
                "required": ["operation", "a", "b"],
                "additionalProperties": False,
            },
        },
    },
]


@lru_cache(maxsize=1)
def _load_language_model():
    if not _CHECKPOINT.is_file():
        raise FileNotFoundError(f"找不到 Week 3 模型 {_CHECKPOINT.name}")

    import torch

    # 原评测脚本从同目录导入模型定义。临时加入该目录，复用原推理流程。
    source_dir = str(_LANGID_DIR)
    sys.path.insert(0, source_dir)
    try:
        from eval_langid import score_batch
        from train_langid_cls import LangIDClassifier, normalize
    finally:
        sys.path.remove(source_dir)

    checkpoint = torch.load(_CHECKPOINT, map_location="cpu", weights_only=True)
    vocab = checkpoint["vocab"]
    labels = checkpoint["labels"]
    model = LangIDClassifier(
        len(vocab),
        len(labels),
        embed_dim=checkpoint["embed_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        dropout=checkpoint["dropout"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, vocab, labels, normalize, score_batch


def _identify_language(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text 必须是非空文本。")
    if len(text) > _MAX_TEXT_LENGTH:
        raise ValueError(f"text 最多可输入 {_MAX_TEXT_LENGTH} 个字符。")

    model, vocab, labels, normalize, score_batch = _load_language_model()
    if not normalize(text):
        raise ValueError("请提供含字母或文字的文本。仅有标点和数字无法判断语种。")

    scores = score_batch(model, [text], vocab)[0]
    best = int(scores.argmax().item())
    language = labels[best]
    score = round(float(scores[best]), 6)
    content = f"识别语种为 {language}，模型 softmax 分数为 {score:.4f}。"
    return content, {"language": language, "score": score, "model": _CHECKPOINT.name}


def _number(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须是有限数字。")
    if isinstance(value, int) and abs(value) > _MAX_OPERAND:
        raise ValueError(f"{name} 的绝对值不得超过 10 的 100 次方。")
    number = Decimal(str(value))
    if not number.is_finite():
        raise ValueError(f"{name} 必须是有限数字。")
    if number.copy_abs() > _MAX_OPERAND:
        raise ValueError(f"{name} 的绝对值不得超过 10 的 100 次方。")
    return number


def _decimal_text(number):
    if number.is_zero():
        return "0"
    text = format(number, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _calculate(operation, a, b):
    if not isinstance(operation, str) or operation not in _OPERATIONS:
        raise ValueError("operation 只接受 add、subtract、multiply 或 divide。")

    left = _number("a", a)
    right = _number("b", b)
    if operation == "divide" and right.is_zero():
        raise ValueError("除数 b 不能为 0。")

    arithmetic, symbol = _OPERATIONS[operation]
    # 受限操作数做加减乘可保持精确。非终止小数的除法保留 28 位有效数字。
    precision = 28 if operation == "divide" else 1024
    with localcontext(Context(prec=precision)) as context:
        result = _decimal_text(arithmetic(left, right))
        rounded = bool(context.flags[Inexact])

    expression = f"{_decimal_text(left)} {symbol} {_decimal_text(right)}"
    content = f"计算结果为 {expression} {'≈' if rounded else '='} {result}。"
    return content, {"operation": operation, "result": result, "rounded": rounded}


class HomeworkTools:
    """暴露模型工具定义，并执行一次实际的本地调用。"""

    name = "assignment_tools"

    def openai_tools(self) -> list[dict]:
        return deepcopy(_TOOL_SPECS)

    def call(self, name: str, args: object) -> dict:
        started = perf_counter()
        data = None
        try:
            if not isinstance(args, dict):
                raise ValueError("工具参数必须是 JSON 对象。")
            if name == "identify_language":
                if args.keys() != {"text"}:
                    raise ValueError("identify_language 需要且只接受 text 参数。")
                content, data = _identify_language(args["text"])
            elif name == "calculate":
                if args.keys() != {"operation", "a", "b"}:
                    raise ValueError("calculate 需要 operation、a、b 三个参数。")
                content, data = _calculate(args["operation"], args["a"], args["b"])
            else:
                raise ValueError(f"没有名为 {name} 的工具。")
        except ValueError as error:
            content = f"工具调用失败：{error}"
        except Exception as error:
            content = f"本地执行失败（{type(error).__name__}）：{error}"

        ok = data is not None
        return {
            "ok": ok,
            "content": content,
            "error_type": None if ok else "exec_error",
            "latency_ms": int((perf_counter() - started) * 1000),
            "data": data,
        }

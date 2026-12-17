"""在 CPU 上调用 Week 8 已训练的中文句对匹配模型。"""

from copy import deepcopy
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from time import perf_counter


_WORKSPACE = Path(__file__).resolve().parents[2]
_WEEK8 = _WORKSPACE / "week8-文本匹配" / "week8-文本匹配"
_MODEL_SOURCE = _WEEK8 / "code" / "common" / "model.py"
_BERT_DIR = _WEEK8 / "pretrain_models" / "bert-base-chinese"
_CHECKPOINTS = {name: _WEEK8 / "my_train" / "checkpoints" / filename for name, filename in (
    ("lcqmc", "lcqmc_full_cross.pt"), ("bq", "bq_full_cross.pt"),
)}
_MAX_TOKENS = 128
_MAX_CHARS = 4000
_MATCH_THRESHOLD = 0.5

_TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "compare_sentences",
            "description": "使用 Week 8 已训练的中文句对模型，判断两句中文是否表达相同的问题或意图。",
            "parameters": {
                "type": "object",
                "properties": {
                    "text_a": {
                        "type": "string",
                        "description": "用于比较的第一句中文原文。",
                        "maxLength": _MAX_CHARS,
                    },
                    "text_b": {
                        "type": "string",
                        "description": "用于比较的第二句中文原文。",
                        "maxLength": _MAX_CHARS,
                    },
                },
                "required": ["text_a", "text_b"],
                "additionalProperties": False,
            },
        },
    },
]


@lru_cache(maxsize=2)
def _load_model(checkpoint):
    required = (
        _MODEL_SOURCE,
        _BERT_DIR / "config.json",
        _BERT_DIR / "vocab.txt",
        _BERT_DIR / "model.safetensors",
        checkpoint,
    )
    missing = [path.relative_to(_WEEK8).as_posix() for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Week 8 文件缺失：{', '.join(missing)}")

    import torch
    from transformers import BertTokenizer

    # 用独立模块名加载原模型类，避免与 Week 9 的 common 包重名。
    spec = spec_from_file_location("_week8_homework_crossencoder", _MODEL_SOURCE)
    if spec is None or spec.loader is None:
        raise ImportError("无法读取原 Week 8 CrossEncoder 定义。")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    tokenizer = BertTokenizer.from_pretrained(str(_BERT_DIR), local_files_only=True)
    model = module.CrossEncoder(str(_BERT_DIR), num_hidden_layers=4)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    return torch, tokenizer, model


def _compare_sentences(text_a, text_b, checkpoint):
    for name, value in (("text_a", text_a), ("text_b", text_b)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} 必须是非空文本。")
        if len(value) > _MAX_CHARS:
            raise ValueError(f"{name} 最多可输入 {_MAX_CHARS} 个字符。")

    torch, tokenizer, model = _load_model(checkpoint)
    inputs = tokenizer(
        text_a,
        text_b,
        max_length=_MAX_TOKENS,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )
    with torch.inference_mode():
        logits = model(inputs["input_ids"], inputs["attention_mask"], inputs["token_type_ids"])[0]
        score = float(logits.softmax(dim=-1)[1].item())
        # 原项目使用二分类 logits 的 argmax。同分时选择标签 0。
        label = int(logits.argmax().item())
    is_match = label == 1
    judgement = "更可能表达相同意图" if is_match else "更可能表达不同意图"
    content = f"模型判断两句话{judgement}，匹配分数为 {score:.4f}，判定边界为 {_MATCH_THRESHOLD:.2f}。"
    data = {
        "label": label,
        "is_match": is_match,
        "score": score,
        "threshold": _MATCH_THRESHOLD,
        "model": checkpoint.name,
    }
    return content, data


class Week8Tools:
    """以 Week 9 的统一工具接口暴露 Week 8 文本匹配服务。"""

    name = "week8_text_matching"

    def __init__(self, checkpoint="lcqmc"):
        self.checkpoint = _CHECKPOINTS[checkpoint]

    def openai_tools(self) -> list[dict]:
        return deepcopy(_TOOL_SPECS)

    def call(self, name: str, args: object) -> dict:
        started = perf_counter()
        data = None
        try:
            if name != "compare_sentences":
                raise ValueError(f"没有名为 {name} 的工具。")
            if not isinstance(args, dict) or args.keys() != {"text_a", "text_b"}:
                raise ValueError("compare_sentences 需要一个只含 text_a、text_b 的 JSON 对象。")
            content, data = _compare_sentences(args["text_a"], args["text_b"], self.checkpoint)
        except ValueError as error:
            content = f"工具调用失败：{error}"
        except Exception as error:
            content = f"本地匹配失败（{type(error).__name__}）：{error}"

        ok = data is not None
        return {
            "ok": ok,
            "content": content,
            "error_type": None if ok else "exec_error",
            "latency_ms": int((perf_counter() - started) * 1000),
            "data": data,
        }

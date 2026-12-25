"""
token_counter.py — 统计文本 token 数（用于展示「渐进式披露」到底省了多少 token）。

为什么优先用 `tokenizers` 直接读 `tokenizer.json`，而不是 `AutoTokenizer.from_pretrained`：
  两者算出来的 token 数完全一致，但 import 并初始化 transformers 在本机可能要 20 秒以上，
  而读一个 tokenizer.json 只要零点几秒。找不到本地词表时退回「中文字符 ×1 + 英文/数字 ÷3.5」的估算，
  并明确把口径标成 estimated——**绝不把估算值伪装成精确 tokenizer 值**。
"""

from __future__ import annotations

import os
from pathlib import Path

_TIK = None
_LABEL = "estimated"


def _find_tokenizer_file() -> Path | None:
    env = os.getenv("TOKENIZER_PATH", "").strip()
    if env:
        p = Path(env)
        if p.is_file():
            return p
        if (p / "tokenizer.json").is_file():
            return p / "tokenizer.json"

    here = Path(__file__).resolve()
    model_names = ["Qwen3-0.6B", "Qwen3-Embedding-0.6B", "bge-small-zh-v1.5"]
    # 向上找父目录下的 pretrain_models/<模型>/tokenizer.json（八斗课件库目录结构）
    for parent in here.parents:
        for m in model_names:
            cand = parent / "pretrain_models" / m / "tokenizer.json"
            if cand.is_file():
                return cand
        # 同级「项目材料准备/pretrain_models」的情况（作业目录在 课后作业/ 下时）
        prep = parent / "项目材料准备" / "pretrain_models"
        for m in model_names:
            cand = prep / m / "tokenizer.json"
            if cand.is_file():
                return cand
    return None


def _get_tokenizer():
    global _TIK, _LABEL
    if _TIK is not None or _LABEL.startswith("local:"):
        return _TIK
    path = _find_tokenizer_file()
    if path is not None:
        try:
            from tokenizers import Tokenizer
            _TIK = Tokenizer.from_file(str(path))
            _LABEL = f"local:{path.parent.name}"
            return _TIK
        except Exception:
            _TIK = None
    _LABEL = "estimated"
    return None


def count_tokens(text: str) -> tuple[int, str]:
    """返回 (token 数, 计数口径标签)。"""
    text = text or ""
    tok = _get_tokenizer()
    if tok is not None:
        return len(tok.encode(text, add_special_tokens=False).ids), _LABEL
    # 估算回退：中文及全角符号按 1 字约 1 token，其余按 3.5 字符 1 token 估
    cjk = sum(1 for ch in text if ord(ch) > 0x2E7F)
    other = len(text) - cjk
    return int(round(cjk + other / 3.5)), "estimated"


def counter_label() -> str:
    _get_tokenizer()
    return _LABEL

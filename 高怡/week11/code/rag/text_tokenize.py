"""轻量 BM25 分词（只依赖 re）。

从 rag/hybrid_search.py 提出来单独成模块，原因是 hybrid_search 在模块级 import 了
chromadb / jieba / langchain_ollama：任何只想用 bigram 分词的地方（比如长期记忆检索）
一旦 import 它，就顺带把向量库和 embedding 依赖全拉起来。

hybrid_search.py 改为 from rag.text_tokenize import tokenize_bigram，
全项目只有这一处定义，避免两份分词实现漂移。
"""
from __future__ import annotations

import re

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")


def tokenize_bigram(text: str) -> list[str]:
    """BM25 分词：bigram（相邻汉字二元组）+ 英文/数字串。

    例如"创新药产业" → ["创新", "新药", "药产", "产业"]；
    "000001" 这种代码整串保留，不会被切成 "000" / "000" / "001"。
    """
    tokens: list[str] = []
    for match in re.finditer(
        r"[\u3400-\u4dbf\u4e00-\u9fff]+|[A-Za-z0-9]+(?:\.[0-9]+)?%?", text
    ):
        segment = match.group(0)
        if _CJK_RE.fullmatch(segment):
            if len(segment) == 1:
                tokens.append(segment)
            else:
                tokens.extend(segment[i:i + 2] for i in range(len(segment) - 1))
        else:
            tokens.append(segment.lower())
    return tokens

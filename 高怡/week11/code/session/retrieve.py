"""会话召回：中文 bigram（两字一组）+ BM25L。

与记忆召回（memory/retrieve.py）保持同一套实现与参数，差别只有三点：
    1. 文档 = 「当轮 query + 当轮 answer」整段切词。只看 query 会漏掉
       「上次你推荐的那只基金叫什么」这类关键词只出现在回答里的提问。
    2. 框架级 top_k 收到 2：会话每轮都要注入，比记忆更吃 token，宁少勿滥。
    3. 候选集有上界（RECALL_WINDOW）：只让最近 N 轮参与打分。sqlite 全表 +
       全量切词的开销随历史线性增长，而越久远的对话相关性越低。

为什么不用 sqlite 的 LIKE / FTS5：
    LIKE 只能做子串命中，既排不了序（取哪两条全看 rowid），也表达不了
    「没命中就别注入」（二值，没有相关性尺度）；中文还要拆成几十个 OR LIKE。
    FTS5 的 unicode61 不切中文，得自己预切词写第二列，多一条写路径却没有额外收益。
    这里的 BM25 已经是现成实现，几十到两千条文本都是毫秒级。
"""
from __future__ import annotations

from typing import Sequence

from rank_bm25 import BM25L

from rag.text_tokenize import tokenize_bigram
from session.store import Turn

# 框架强制召回：2 条（每轮注入，先压住体积）
FRAMEWORK_TOP_K = 2
# 工具检索：5 条（模型显式发起，允许它多要一点）
TOOL_TOP_K = 5
# 相对阈值：低于最相关项一半的当噪声丢掉
REL_FLOOR = 0.5
K1 = 1.5
B = 0.75
# 参与打分的最近轮数上界
RECALL_WINDOW = 2000


def _doc_text(turn: Turn) -> str:
    return f"{turn.query}\n{turn.answer}"


def search(
    turns: Sequence[Turn],
    query: str,
    top_k: int = FRAMEWORK_TOP_K,
    rel_floor: float = REL_FLOOR,
) -> list[tuple[Turn, float]]:
    """在 turns 里按 query 召回，返回 [(turn, score)]，按分数降序。

    没有 turns、query 为空、或全部未命中时返回空列表——调用方据此整段不注入。
    """
    items = list(turns)
    text = (query or "").strip()
    if not items or not text or top_k <= 0:
        return []

    query_tokens = tokenize_bigram(text)
    if not query_tokens:
        return []

    corpus = [tokenize_bigram(_doc_text(t)) for t in items]
    if not any(corpus):
        return []

    # 每次现建索引：两千条文本仍是毫秒级，换来「刚存的一轮立刻能被召回」
    bm25 = BM25L(corpus, k1=K1, b=B)
    scores = bm25.get_scores(query_tokens)

    order = sorted(range(len(items)), key=lambda i: -float(scores[i]))
    top = float(scores[order[0]])
    if top <= 0:
        return []

    hits: list[tuple[Turn, float]] = []
    for i in order:
        score = float(scores[i])
        if score <= 0 or score < rel_floor * top:
            break  # 已按分数降序，后面只会更低
        hits.append((items[i], score))
        if len(hits) >= top_k:
            break
    return hits

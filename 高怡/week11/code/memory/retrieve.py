"""记忆召回：中文 bigram（两字一组）+ BM25。

复用项目已有实现，不另起一套：
    分词  rag/text_tokenize.tokenize_bigram（与财报 BM25 检索同一份定义）
    打分  rank_bm25.BM25L(k1=1.5, b=0.75)

为什么不复用 rag/hybrid_search.HybridRetriever：它构造即连 Chroma 并加载 embedding，
记忆检索只需要几十条文本的 BM25，不值得为它拉起向量库。

为什么是 BM25L 而不是财报侧用的 BM25Okapi：Okapi 的 IDF 是 ln((N-df+0.5)/(df+0.5))，
当某个词出现在一半以上的文档里就 ≤0 被裁成 0——记忆条数少（2~3 条）时，常见词
（基金号、日期）会直接得 0 分，召回整段失效。实测 2 条记忆时 Okapi 对
「000001 这只基金怎么样」全为 0，BM25L 是 [2.63, 0]。BM25L 的 IDF=ln((N+1)/(df+0.5))
恒正，且未命中的文档得分恰好 0，正好满足「没命中就不注入」。

为什么不用 BM25Plus：它给每条文档加 delta 底分（实测 5 条记忆时无关文档也有 1.79），
相对阈值被压缩得很窄，容易把无关记忆一起召回。

为什么不用停用词表：「怎么」「么样」这类词在记忆里不存在，未命中的 token
贡献恒为 0，人工词表只会多一处要维护的东西。

阈值为什么是相对的：score>0 且 >= 0.5×top。记忆条数变化会让 IDF 尺度整体漂移，
绝对分数阈值撑不住；相对阈值只关心「跟最相关的那条是否同一量级」。
"""
from __future__ import annotations

from typing import Sequence

from rank_bm25 import BM25L

from memory.store import Entry
from rag.text_tokenize import tokenize_bigram

# 框架强制召回用 3 条：每轮都注入，宁少勿滥
FRAMEWORK_TOP_K = 3
# 工具检索放宽到 5 条（由模型显式发起，允许它多要一点上下文）
TOOL_TOP_K = 5
# 相对阈值：低于最相关项一半的当作噪声
REL_FLOOR = 0.5
K1 = 1.5
B = 0.75


def search(
    entries: Sequence[Entry],
    query: str,
    top_k: int = FRAMEWORK_TOP_K,
    rel_floor: float = REL_FLOOR,
) -> list[tuple[Entry, float]]:
    """在 entries 里按 query 召回，返回 [(entry, score)]，按分数降序。

    没有 entries、query 为空、或全部未命中时返回空列表——调用方据此决定
    「整段不注入」，不要拿不相关记忆凑数。
    """
    items = list(entries)
    text = (query or "").strip()
    if not items or not text or top_k <= 0:
        return []

    query_tokens = tokenize_bigram(text)
    if not query_tokens:
        return []

    corpus = [tokenize_bigram(e.text) for e in items]
    if not any(corpus):
        return []

    # 每次现建索引：几十条文本是微秒级，换来「记忆刚更新就能召回」，不做跨请求缓存
    bm25 = BM25L(corpus, k1=K1, b=B)
    scores = bm25.get_scores(query_tokens)

    order = sorted(range(len(items)), key=lambda i: -float(scores[i]))
    top = float(scores[order[0]])
    if top <= 0:
        return []

    hits: list[tuple[Entry, float]] = []
    for i in order:
        score = float(scores[i])
        if score <= 0 or score < rel_floor * top:
            break  # scores 已降序，后面只会更低
        hits.append((items[i], score))
        if len(hits) >= top_k:
            break
    return hits

"""
检索层：向量 + BM25 混合，RRF 融合，可选 CrossEncoder 精排。

三个组件各自解决一个具体问题，课上要分别做消融：

1. **向量检索**：能处理「说法不一样但意思一样」（问「盈利」，文档写「归属于股东的净利润」）
2. **BM25**：能处理精确数字与专有名词（问「825,092,181.63」，向量未必命中）
3. **RRF 融合**：把两路排名合并。用排名而不是分数，因为余弦相似度（0~1）与 BM25 分数
   （几到几十）量纲完全不同，直接加权相加必须调参，RRF 不需要。
4. **rerank**：只对前若干条精排。召回求全、精排求准；且 rerank 很贵，不能全量跑。

元数据过滤要单独强调：
  同一个表述在 5 家公司 3 个年份的年报里反复出现。不做过滤，
  问「萤石 2024 营收」会把海康 2023 的表格捞上来——数字对不上，看起来却很像。
"""

import json
import logging
import os
import pickle
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logger = logging.getLogger(__name__)

# 模型根目录：默认靠 local_embedding 向上逐级查找 pretrain_models/，
# 需要指到别处时用环境变量 PRETRAIN_ROOT 覆盖（多个用分号隔开）。
PRETRAIN_ROOTS = [Path(p) for p in os.getenv("PRETRAIN_ROOT", "").split(os.pathsep) if p]
# 精排模型的名字。**注意：本交付包未附带这个模型，因此精排从未真正启用过。**
# 设计意图是「有则精排、无则跳过」：缺模型时 reranker 返回 None，链路照常跑。
# 但这也意味着「跑通了」不等于「精排生效了」——判断依据是结果里的 "rerank" 字段，
# 以及日志里有没有那条「未找到 reranker 模型」的 warning。
# 想补这次实验：把模型放到 pretrain_models/bge-reranker-base/，再跑 eval/rag_eval.py --mode hybrid --rerank，
# 与不开的那次对比。查找规则与 embedding 模型一致（见 common/paths.py）；放在当前工作目录下也认。
RERANK_MODEL_NAME = "bge-reranker-base"


def rrf_fuse(rank_lists: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """
    Reciprocal Rank Fusion：score = Σ 1/(k + rank)。

    用排名的好处：两路分数量纲不同也能合并，不需要调权重。
    k 越大，靠前的名次影响越平缓；60 是常用默认值。
    """
    scores: dict[int, float] = {}
    for ranks in rank_lists:
        for rank, idx in enumerate(ranks, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


def rewrite_query_detail(question: str, company: str | None, year: str | None) -> dict:
    """
    查询改写：把已经用于元数据过滤的公司名与年份从查询里去掉。

    为什么必须做：这些信息已经通过 filter 施加了，再留在查询文本里只会稀释语义信号。
    实测（萤石网络 2024 营业收入）：
      原句「萤石网络2024年的营业收入是多少」→ 向量检索 top-10 全是封面页与公司简介，
      目标页根本没进候选；去掉公司名与年份后，目标页直接排到第 1。
    原因很直白：封面页通篇都是公司名和年份，与「萤石网络 + 2024」的字面/语义都最接近。

    两个容易忽略的细节（都是实测踩出来的）：

    1. **删完要清理悬空虚词。**
       「萤石网络2024年的营业收入是多少」删掉公司名与年份后剩「的营业收入是多少」——
       句子没被截断，原文一字不少，但句首那个「的」失去了主人，看着像 bug，
       而且会让查询向量轻微偏向「的」这类高频噪声词。所以删完再把悬空的「的」一起收掉。

    2. **年份只删「N 年 / N 年度」这种带年的写法，不要裸删数字。**
       早先的实现是 `q.replace(year, " ")`，会把问句里任何位置的 2024 都删掉：
       「2024 年的营收比 2025 年高多少」这种对比题会被删成一个空壳。
       只匹配「年份 + 年」既够用，也不会误伤正文数字。

    返回 rewritten 与 removed（删掉了哪些串），后者给教学页面展示用。
    """
    q = question or ""
    removed: list[str] = []

    if company:
        # 常见简称变体也一并去掉，避免漏网（「太极股份」→「太极」）
        variants = [company]
        for short in ("公司", "股份"):
            if company.endswith(short) and len(company) > len(short):
                variants.append(company[: -len(short)])
        for v in sorted(set(variants), key=len, reverse=True):   # 长的先删，避免「太极」先吃掉「太极股份」
            if v and v in q:
                q = q.replace(v, " ")
                removed.append(v)

    if year:
        # 只认「2024 年 / 2024年度 / 2024年」，不裸删数字
        pat = re.compile(rf"(?<!\d){re.escape(str(year))}\s*年(?:度)?")
        m = pat.search(q)
        if m:
            removed.append(m.group(0).strip())
            q = pat.sub(" ", q)

    # 收尾：删掉悬空虚词。只处理「前面是空白（说明刚删过东西）+ 的」与句首句末，
    # 不会碰「公司的研发投入」这类正常用法（那里的「的」前面是汉字）。
    q = re.sub(r"\s+的(?=\S)", " ", q)
    q = " ".join(q.split())
    q = q.strip("的地得，,。.、 ")

    if not q:
        # 整句只剩公司名和年份（如「萤石网络2024年」），删完就没内容了。
        # 这时候退回原句：发一个空查询去检索，结果必然是垃圾。
        return {"rewritten": question, "removed": removed, "changed": False,
                "fallback": True}

    return {"rewritten": q, "removed": removed, "changed": q != question,
            "fallback": False}


def rewrite_query(question: str, company: str | None, year: str | None) -> str:
    """只要改写后的字符串时用它。逻辑与 rewrite_query_detail 同一处，不重复实现。"""
    return rewrite_query_detail(question, company, year)["rewritten"]


class Retriever:
    def __init__(self, index_dir: Path, model_key: str = "qwen3",
                 use_rerank: bool = False, rerank_model: str | None = None):
        self.index_dir = Path(index_dir)
        self.model_key = model_key
        self.use_rerank = use_rerank

        self.chunks = json.loads((self.index_dir / "chunks.json").read_text(encoding="utf-8"))
        meta = json.loads((self.index_dir / "embed_meta.json").read_text(encoding="utf-8"))
        self.dim = meta["dim"]

        import faiss
        self.faiss_index = faiss.read_index(str(self.index_dir / "faiss.bin"))

        with open(self.index_dir / "bm25.pkl", "rb") as f:
            payload = pickle.load(f)
        self.bm25 = payload["bm25"]
        self.bm25_tokens = payload["tokens"]

        self._embedder = None
        self._reranker = None
        self._rerank_model_name = rerank_model

    # ---------------------------------------------------------------- 编码
    @property
    def embedder(self):
        if self._embedder is None:
            from knowledge.local_embedding import get_embedder
            self._embedder = get_embedder(self.model_key, extra_roots=PRETRAIN_ROOTS)
        return self._embedder

    @property
    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            from common.paths import find_model_dir
            path = find_model_dir(RERANK_MODEL_NAME) or Path(RERANK_MODEL_NAME)
            if not path.exists():
                # 没下模型就优雅降级：宁可少一路精排，也不要整条链路起不来
                logger.warning(f"未找到 reranker 模型 {RERANK_MODEL_NAME}"
                               f"（应放在 pretrain_models/ 下），跳过精排")
                return None
            self._reranker = CrossEncoder(str(path))
        return self._reranker

    # ---------------------------------------------------------------- 过滤
    def _filter_ids(self, company: str | None, year: str | None) -> list[int]:
        ids = []
        for i, c in enumerate(self.chunks):
            if company and c.get("company_name") != company:
                continue
            if year and str(c.get("year")) != str(year):
                continue
            ids.append(i)
        return ids

    # ---------------------------------------------------------------- 单路
    def vector_search(self, query: str, top_k: int = 10,
                      allowed: list[int] | None = None) -> list[tuple[int, float]]:
        qv = self.embedder.embed_query(query).astype("float32")
        if allowed is None:
            scores, idxs = self.faiss_index.search(qv, top_k)
            return [(int(i), float(s)) for i, s in zip(idxs[0], scores[0]) if i >= 0]

        # 元数据过滤必须用 IDSelector 做「前置过滤」。
        # 先把结果取回来再筛列表是错的：FAISS 返回的是全量索引行号，
        # 筛过的短列表再去索引会错位甚至越界（上一版项目踩过这个坑）。
        import faiss
        selector = faiss.IDSelectorBatch(np.array(allowed, dtype="int64"))
        params = faiss.SearchParametersIVF(sel=selector) if hasattr(faiss, "SearchParametersIVF") \
            else faiss.SearchParameters(sel=selector)
        scores, idxs = self.faiss_index.search(qv, min(top_k, len(allowed)), params=params)
        return [(int(i), float(s)) for i, s in zip(idxs[0], scores[0]) if i >= 0]

    def bm25_search(self, query: str, top_k: int = 10,
                    allowed: list[int] | None = None) -> list[tuple[int, float]]:
        import jieba
        # jieba 首次加载会往日志里打「Prefix dict has been built」，刷屏且无信息量
        jieba.setLogLevel(logging.WARNING)
        tokens = [t for t in jieba.lcut(query) if t.strip()]
        scores = self.bm25.get_scores(tokens)

        pool = allowed if allowed is not None else range(len(scores))
        ranked = sorted(((i, float(scores[i])) for i in pool), key=lambda x: -x[1])
        return ranked[:top_k]

    # ---------------------------------------------------------------- 混合
    def search(self, query: str, top_k: int = 5, company: str | None = None,
               year: str | None = None, mode: str = "hybrid",
               recall_k: int = 20, rewrite: bool = True) -> list[dict]:
        """
        mode: vector | bm25 | hybrid
        返回 [{chunk, score, rank, source}]

        rewrite=True 时会把已用于过滤的公司名/年份从查询里去掉（见 rewrite_query）。
        """
        allowed = None
        if company or year:
            allowed = self._filter_ids(company, year)
            if not allowed:
                return []

        actual_query = rewrite_query(query, company, year) if rewrite else query

        if mode == "vector":
            hits = self.vector_search(actual_query, recall_k, allowed)
        elif mode == "bm25":
            hits = self.bm25_search(actual_query, recall_k, allowed)
        else:
            v = self.vector_search(actual_query, recall_k, allowed)
            b = self.bm25_search(actual_query, recall_k, allowed)
            fused = rrf_fuse([[i for i, _ in v], [i for i, _ in b]])
            lookup = dict(v)
            lookup.update(dict(b))
            hits = [(i, lookup.get(i, 0.0)) for i, _ in fused]

        # 精排：只对召回结果重排序，不扩大候选集
        if self.use_rerank and mode != "vector" and len(hits) > 1:
            reranker = self.reranker
            if reranker is not None:
                pairs = [(actual_query, self.chunks[i]["content"][:1000]) for i, _ in hits]
                scores = reranker.predict(pairs)
                order = np.argsort(-np.asarray(scores))
                hits = [(hits[j][0], float(scores[j])) for j in order]

        out = []
        for rank, (idx, score) in enumerate(hits[:top_k], start=1):
            c = self.chunks[idx]
            out.append({
                "rank": rank,
                "score": round(float(score), 6),
                "chunk_id": c["chunk_id"],
                "company": c.get("company_name", ""),
                "year": c.get("year", ""),
                "page": c.get("page_num", 0),
                "page_end": c.get("page_end", c.get("page_num", 0)),
                "section": c.get("section", ""),
                "content": c["content"],
                "source": mode,
            })
        return out


def main() -> int:
    """命令行自测：跑一条查询看看召回。"""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=r"data/cetc/index_qwen3")
    ap.add_argument("--query", required=True)
    ap.add_argument("--company", default=None)
    ap.add_argument("--year", default=None)
    ap.add_argument("--mode", default="hybrid", choices=("vector", "bm25", "hybrid"))
    ap.add_argument("--top_k", type=int, default=5)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    r = Retriever(Path(args.index))
    hits = r.search(args.query, top_k=args.top_k, company=args.company,
                    year=args.year, mode=args.mode)
    for h in hits:
        print(f"[{h['rank']}] {h['company']} {h['year']} p{h['page']}  score={h['score']}")
        print("    " + h["content"][:160].replace("\n", " | "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
05_retrieve.py — 三路检索 + 精确编号独立通道。

模式：
  vector  纯向量（余弦）
  bm25    纯关键词
  hybrid  两路各召回 Top-20，RRF 按排名融合

精确通道：
  CVE-2021-44228、T1190 这类标识符在 query 里出现时，直接走 meta 精确匹配，
  不进向量——向量对编号天然失效（编号之间的语义距离和看起来像的编号几乎一样）。

关键陷阱（面试必问）：
  阈值必须读原始向量相似度 vec_score，不能读 RRF 融合分。
  两者量纲完全不同：余弦 0~1，RRF 约 0.016。用错会让系统永远拒答。

验收：精确 CVE 编号查询在 hybrid 下命中、vector_only 下大概率漏——
这是「向量检索死穴」的核心亮点证据。

用法：
  python src/05_retrieve.py --question "CVE-2021-44228 的 CVSS 评分"
  python src/05_retrieve.py --question "SQL 注入怎么防" --strategy fixed
  python src/05_retrieve.py --demo        # 跑预设的对比演示
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from pathlib import Path

import faiss
import jieba
import numpy as np
from rank_bm25 import BM25Okapi

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC.parent))

import config  # noqa: E402

jieba.setLogLevel(60)

# 精确标识符正则：CVE 编号 / ATT&CK 技术 ID / CWE 编号
EXACT_ID = re.compile(
    r"\b(CVE-\d{4}-\d{4,7}|T\d{4}(\.\d{3})?|CWE-\d+)\b", re.I
)


class Retriever:
    def __init__(self, strategy: str = "fixed"):
        self.strategy = strategy
        d = config.OUTPUTS / "vectorstore" / strategy
        if not (d / "faiss.bin").exists():
            raise FileNotFoundError(f"索引不存在：{d}，先跑 04_embed_index.py")

        self.index = faiss.read_index(str(d / "faiss.bin"))
        self.chunks = json.loads((d / "chunks.json").read_text(encoding="utf-8"))
        with (d / "bm25.pkl").open("rb") as f:
            self.bm25: BM25Okapi = pickle.load(f)
        self.meta = json.loads((d / "embed_meta.json").read_text(encoding="utf-8"))
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(config.EMBED_MODEL, device="cpu")
        return self._model

    # ---------------------------------------------------------------- 单路
    def vector_search(self, q: str, top_k: int = None) -> list[dict]:
        top_k = top_k or config.TOP_K_RECALL
        v = self.model.encode(
            config.QUERY_INSTRUCT + q,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32").reshape(1, -1)
        scores, idxs = self.index.search(v, min(top_k, len(self.chunks)))
        return [
            {
                "rank": i + 1,
                "chunk_id": self.chunks[int(idx)]["chunk_id"],
                "text": self.chunks[int(idx)]["text"],
                "meta": self.chunks[int(idx)]["meta"],
                "vec_score": round(float(s), 4),  # ★ 原始余弦，阈值判断用这个
                "source": "vector",
            }
            for i, (s, idx) in enumerate(zip(scores[0], idxs[0]))
            if idx != -1
        ]

    def bm25_search(self, q: str, top_k: int = None) -> list[dict]:
        top_k = top_k or config.TOP_K_RECALL
        toks = list(jieba.cut(q))
        scores = self.bm25.get_scores(toks)
        order = np.argsort(-scores)[:top_k]
        # BM25 分数无上界，这里只保留原始分做参考，不做阈值判断
        return [
            {
                "rank": i + 1,
                "chunk_id": self.chunks[int(idx)]["chunk_id"],
                "text": self.chunks[int(idx)]["text"],
                "meta": self.chunks[int(idx)]["meta"],
                "bm25_score": round(float(scores[int(idx)]), 4),
                "source": "bm25",
            }
            for i, idx in enumerate(order)
            if scores[int(idx)] > 0
        ]

    # ---------------------------------------------------------------- 融合
    def hybrid_search(self, q: str, top_k: int = None) -> list[dict]:
        top_k = top_k or config.TOP_K_RECALL
        vec = self.vector_search(q, top_k)
        kw = self.bm25_search(q, top_k)

        # RRF：score = Σ 1/(k + rank_i)，按排名融合，不看原始分数，不用调权重
        scores: dict[str, float] = {}
        best: dict[str, dict] = {}
        for lst in (vec, kw):
            for hit in lst:
                cid = hit["chunk_id"]
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (config.RRF_K + hit["rank"])
                best.setdefault(cid, hit)

        ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
        out = []
        for i, (cid, score) in enumerate(ranked):
            h = dict(best[cid])
            h["rrf_score"] = round(score, 6)
            h["rank"] = i + 1
            h["source"] = "hybrid"
            # ★ 保留原始向量分：阈值判断必须用它，不能用 rrf_score
            if "vec_score" not in h:
                vec_hit = next((v for v in vec if v["chunk_id"] == cid), None)
                h["vec_score"] = vec_hit["vec_score"] if vec_hit else 0.0
            out.append(h)
        return out

    # ---------------------------------------------------------------- 精确通道
    def exact_search(self, q: str) -> tuple[list[dict], str | None]:
        m = EXACT_ID.search(q)
        if not m:
            return [], None
        ident = m.group(1).upper()
        hits = []
        for i, c in enumerate(self.chunks):
            if c["meta"].get("cve_id", "").upper() == ident or ident in c["text"].upper():
                hits.append({
                    "rank": len(hits) + 1,
                    "chunk_id": c["chunk_id"],
                    "text": c["text"],
                    "meta": c["meta"],
                    "vec_score": 1.0,  # 精确命中不靠相似度
                    "source": "exact",
                })
                if len(hits) >= config.TOP_K_FINAL:
                    break
        return hits, ident

    # ---------------------------------------------------------------- 统一入口
    def retrieve(self, q: str, mode: str = "hybrid", *, use_exact: bool = True) -> dict:
        if mode not in ("vector", "bm25", "hybrid"):
            raise ValueError(f"未知模式 {mode}")

        exact_hits, ident = self.exact_search(q) if use_exact else ([], None)
        if exact_hits:
            return {
                "question": q,
                "mode": mode,
                "exact_id": ident,
                "bypassed_vector": True,  # ★ 证据：走精确通道，绕过了向量
                "hits": exact_hits,
                "n_hits": len(exact_hits),
            }

        if mode == "vector":
            hits = self.vector_search(q)
        elif mode == "bm25":
            hits = self.bm25_search(q)
        else:
            hits = self.hybrid_search(q)

        final = hits[:config.TOP_K_FINAL]
        # 阈值判断用原始向量分，不用 RRF 融合分
        above = [h for h in final if h.get("vec_score", 0) >= config.SIM_THRESHOLD]
        return {
            "question": q,
            "mode": mode,
            "exact_id": None,
            "bypassed_vector": False,
            "threshold": config.SIM_THRESHOLD,
            "threshold_field": "vec_score (原始向量相似度，不是 rrf_score)",
            "n_above_threshold": len(above),
            "hits": final,
            "n_hits": len(final),
        }

    def compare(self, q: str) -> dict:
        """三个模式跑同一问题，看精确编号题的命中差异。"""
        out = {}
        for mode in ("vector", "bm25", "hybrid"):
            out[mode] = self.retrieve(q, mode, use_exact=False)
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description="三路检索 + 精确编号通道")
    ap.add_argument("--question", "-q", help="要检索的问题")
    ap.add_argument("--strategy", default="fixed", choices=["fixed", "semantic", "hierarchical"])
    ap.add_argument("--mode", default="hybrid", choices=["vector", "bm25", "hybrid"])
    ap.add_argument("--no-exact", action="store_true", help="禁用精确通道（用于演示向量死穴）")
    ap.add_argument("--demo", action="store_true", help="跑预设对比演示")
    args = ap.parse_args()

    r = Retriever(args.strategy)
    print(f"[INFO] 索引：{args.strategy} / {r.meta['n_chunks']} 块 / {r.meta['dim']} 维")

    if args.demo:
        qs = [
            "CVE-2021-44228 的 CVSS 评分是多少",   # 精确编号：向量应当失效
            "SQL 注入怎么防御",                      # 语义问答：向量应当有效
            "T1190 是什么技术",                     # ATT&CK ID
        ]
        for q in qs:
            print(f"\n{'='*70}\n问题：{q}")
            cmp = r.compare(q)
            for mode, res in cmp.items():
                top = res["hits"][0] if res["hits"] else None
                score = top.get("vec_score") if top else None
                print(f"  {mode:7s} → 命中 {res['n_hits']:2d} 条, "
                      f"Top1 vec_score={score}, "
                      f"Top1={(top['chunk_id'] if top else '-')}")
            # 再看开启精确通道后的效果
            exact = r.retrieve(q, "hybrid")
            print(f"  开启精确通道 → bypassed_vector={exact['bypassed_vector']}, "
                  f"exact_id={exact['exact_id']}, hits={exact['n_hits']}")
        return

    if not args.question:
        ap.error("需要 --question 或 --demo")

    res = r.retrieve(args.question, args.mode, use_exact=not args.no_exact)
    print(json.dumps({
        "question": res["question"],
        "mode": res["mode"],
        "exact_id": res.get("exact_id"),
        "bypassed_vector": res["bypassed_vector"],
        "n_hits": res["n_hits"],
    }, ensure_ascii=False, indent=2))
    for h in res["hits"]:
        print(f"\n[{h['rank']}] {h['chunk_id']}  source={h['source']}  "
              f"vec={h.get('vec_score')} rrf={h.get('rrf_score')} bm25={h.get('bm25_score')}")
        print("   " + h["text"][:180].replace("\n", " "))


if __name__ == "__main__":
    main()

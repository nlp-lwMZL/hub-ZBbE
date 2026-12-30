"""向量检索失败归因工具（离线，不跑 agent）。

对指定 exp 的 trace，逐题给出三件事：
  1. 当时改写后的查询，在整份报告子集里 gold 块的**精确名次**（暴力算余弦，
     Chroma 只给 top-k，看不到真名次）；
  2. 同一 where 换成「agent 原查询」「人工补报表结构词」后的 gold 名次；
  3. 首轮 top10 里是否已经出现答案数字（区分「检索真丢」与「gold 页太窄」）。

用法：
    python -m eval.rag.diag_vector --exp E2_vector_rewrite
    python -m eval.rag.diag_vector --exp E2_vector_rewrite --ids R14,R29,R30

关键词表（报表结构词）在 KEYWORD 里维护；没收录的题只跑 A/B 两档。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from rag.hybrid_search import HybridRetriever
from subagent import trace_meta

DATASET = ROOT / "data" / "dev" / "questions_rag.json"
PARSE_DIR = ROOT / "data" / "rag" / "parse"

# 人工补的「报表结构词」版本：用来验证「缺结构先验」这一假设
KEYWORD = {
    "R14": "合并利润表 营业收入 营业总收入 中国平安 2025年度",
    "R29": "研发投入合计 研发投入情况表 恒瑞医药 2025年",
    "R30": "研发投入 研发投入情况表 比亚迪 2025年",
    "R34": "合并利润表 归属于母公司股东的净利润 美的集团 2025年度",
    "R01": "合并利润表 营业收入 美的集团 2025年度",
    "R22": "合并利润表 营业收入 中信证券 2026年半年度",
    "R08": "合并利润表 营业收入 中信证券 2025年度",
    "R33": "合并利润表 手续费及佣金净收入 中信证券 2025年度",
    "R12": "合并利润表 营业收入 中国神华 2025年度",
}


def gold_pages(q: dict) -> set[int]:
    pages: set[int] = set()
    for a, b in q["gold"].get("pages") or []:
        pages.update(range(int(a), int(b) + 1))
    return pages


def gold_chunk_ids(q: dict, known: set[str]) -> list[str]:
    """gold 块：page 落在 gold 页、类型属于 gold.matches 声明的类型。"""
    files = list(PARSE_DIR.glob(f"{q['stock_code']}_*_{q['year']}_{q['report_type']}.json"))
    if not files:
        return []
    chunks = json.loads(files[0].read_text(encoding="utf-8"))
    if isinstance(chunks, dict):
        chunks = chunks.get("chunks") or chunks.get("data")
    prefix = f"{q['stock_code']}_{q['year']}_{q['report_type']}_"
    want = {str(m.get("type")) for m in q["gold"].get("matches") or []}
    pages = gold_pages(q)
    out = []
    for c in chunks:
        ps = set(range(int(c["page_start"]), int(c.get("page_end") or c["page_start"]) + 1))
        if ps & pages and (not want or c["chunk_type"] in want):
            fid = prefix + str(c["chunk_id"])
            if not known or fid in known:
                out.append(fid)
    return out


def first_retrieval(trace: Path) -> dict | None:
    for line in trace.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["type"] == "retrieval":
            return row["payload"]
    return None


def cos_sims(qv, mat):
    qv = np.asarray(qv)
    return (mat @ qv) / (np.linalg.norm(mat, axis=1) * np.linalg.norm(qv) + 1e-9)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, help="实验组 id，如 E2_vector_rewrite")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--ids", default=None, help="逗号分隔，默认只诊断首轮未进前 5 的题")
    args = ap.parse_args()

    legacy_dir = ROOT / "runs" / "rag" / args.split / args.exp
    cases = {q["id"]: q for q in json.loads(DATASET.read_text(encoding="utf-8"))["questions"]}
    r = HybridRetriever()
    col = r._collection

    print(f"{'题':4} {'A改写后':>8} {'B原查询':>8} {'C结构词':>8} "
          f"{'top10含答案':>11}  改写后查询")
    for qid, q in cases.items():
        if q.get("refuse") or not q.get("gold", {}).get("pages"):
            continue
        sid = trace_meta.safe_name(f"eval-rag-{args.split}-{args.exp}-{qid}")
        unified = trace_meta.TRACE_BASE / sid / "main.jsonl"
        legacy = legacy_dir / f"{qid}.jsonl"
        trace = unified if unified.exists() or not legacy.exists() else legacy
        if not trace.exists():
            continue
        st = first_retrieval(trace)
        if not st:
            continue
        gold = gold_pages(q)
        tokens = [t for g in q["answer_must_contain"] if isinstance(g, list) for t in g]
        answer_rank = next((h["rank"] for h in st.get("hits") or []
                            if any(t in (h.get("content_full") or "") for t in tokens)), None)
        first_hit = next((h["rank"] for h in st.get("hits") or []
                          if set(range(int(h["page_start"]), int(h.get("page_end") or h["page_start"]) + 1)) & gold),
                         None)
        if args.ids:
            wanted = [x.strip() for x in args.ids.split(",")]
            if qid not in wanted:
                continue
        elif first_hit is not None and first_hit <= 5:
            continue

        data = col.get(where=st["where"], include=["documents", "metadatas"], limit=4000)
        ids = data["ids"]
        mats = np.asarray(col.get(ids=ids, include=["embeddings"])["embeddings"])
        gids = gold_chunk_ids(q, set(ids))
        variants = {
            "A": st.get("query_sparse") or st.get("query_effective") or "",
            "B": st.get("query_dense") or st.get("query_original") or q["question"],
            "C": KEYWORD.get(qid),
        }
        ranks = []
        for key in ("A", "B", "C"):
            query = variants[key]
            if not query:
                ranks.append(None)
                continue
            sims = cos_sims(r._emb.embed_query(query), mats)
            order = np.argsort(-sims)
            rank_of = {ids[i]: k + 1 for k, i in enumerate(order)}
            ranks.append(min((rank_of[g] for g in gids if g in rank_of), default=None))
        print(f"{qid:4} {str(ranks[0]):>8} {str(ranks[1]):>8} {str(ranks[2]):>8} "
              f"{str(answer_rank):>11}  {variants['A'][:30]!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

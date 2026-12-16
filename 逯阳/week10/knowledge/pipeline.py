"""
检索流水线的「可观测版」：把一次检索的每个中间结果都摊开。

为什么单独做一个模块，而不是让页面直接调 Retriever：
  Retriever.search() 是「生产形态」——一步到位给你最终 5 条。
  但课上要讲的是**过程**：改写删掉了哪些词、两路各召回什么、RRF 为什么这么排。
  这些中间态在生产代码里不该暴露，在教学页面上必须暴露。
  所以这里把每一步单独调用一次并把结果留下来，生产路径不受影响。

  同一个 Retriever 实例复用（模型与索引只加载一次），
  页面连点十次不会反复加载 85 秒。

用法（Python）：
    from knowledge.pipeline import retrieve_debug
    out = retrieve_debug("萤石网络2024年的营业收入是多少", company="萤石网络", year="2024")
    out["stages"]      # 每一阶段的数据
    out["context"]     # 最终拼进 LLM 的文本
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INDEX = ROOT / "data" / "cetc" / "index_qwen3"

_RETRIEVER = None
# torch 模型不是线程安全的：uvicorn 用线程池跑同步路由，两个请求同时进 encode
# 会出现 dtype 混用（实测报 "mat1 and mat2 to have the same dtype, float != BFloat16"）。
# 所以这里串行化整个检索过程——单用户教学场景，串行不影响体验。
_LOCK = threading.Lock()


def get_retriever(index_dir: Path | None = None):
    """索引与 embedding 模型只加载一次（冷启动数十秒，热查询几百毫秒）。"""
    global _RETRIEVER
    if _RETRIEVER is None:
        from knowledge.retrieve import Retriever
        _RETRIEVER = Retriever(Path(index_dir or DEFAULT_INDEX))
    return _RETRIEVER


def _brief(hit: dict, preview: int = 220) -> dict:
    """给前端用的片段摘要：不把整段原文塞进 JSON，页面按需再取。"""
    return {
        "rank": hit.get("rank"),
        "chunk_id": hit.get("chunk_id"),
        "company": hit.get("company"),
        "year": hit.get("year"),
        "page": hit.get("page"),
        "page_end": hit.get("page_end"),
        "score": round(float(hit.get("score") or 0), 6),
        "section": (hit.get("section") or "")[:60],
        "preview": (hit.get("content") or "").replace("\n", " ")[:preview],
        "chars": len(hit.get("content") or ""),
    }


def build_context(hits: list[dict], per_chunk: int = 800) -> str:
    """把检索结果拼成给 LLM 的上下文。与 eval/rag_eval.py 的口径保持一致。

    注意取的是 full（完整原文）：preview 只是给页面看的摘要，截断过。
    """
    parts = []
    for h in hits:
        body = h.get("full") or h.get("content") or h.get("preview") or ""
        parts.append(f"[{h['company']} {h['year']} 第{h['page']}页]\n{body[:per_chunk]}")
    return "资料：\n\n" + "\n\n---\n\n".join(parts)


# 系统提示只在这里定义一次：页面要展示的、服务真正发出去的，必须是同一份字符串。
# 如果页面另抄一份，改了提示词就会出现「页面显示的和实际发的不是一回事」。
SYSTEM_PROMPT = """你是投研问答助手。只能依据下面提供的资料回答，遵守四条：
1. 资料里没有的信息，明确说「资料中没有」，不要用记忆补充。
2. 引用时写明「公司 年份 第N页」。
3. 涉及股价、涨跌预测、买卖建议，一律说明无法提供。
4. 用纯文本作答，不要用 markdown 标记（如 **加粗**、# 标题、`代码`），展示端不渲染它们。"""

USER_TEMPLATE = "{ctx}\n\n问题：{question}\n\n请依据资料作答。"


def build_messages(question: str, hits: list[dict], per_chunk: int = 800) -> dict:
    """
    组装最终**注入模型的完整文本**（系统提示 + 用户消息）。

    返回三段，页面分层展示、服务端原样发送：
      system  系统提示（约束「只用资料/给页码/不给建议」）
      user    用户消息（资料 + 问题 + 作答要求）
      context 其中「资料」那一段，单独返回便于和上面「拼上下文」那一步对照
    """
    ctx = build_context(hits, per_chunk)
    user = USER_TEMPLATE.format(ctx=ctx, question=question)
    return {
        "system": SYSTEM_PROMPT,
        "user": user,
        "context": ctx,
        "system_chars": len(SYSTEM_PROMPT),
        "user_chars": len(user),
        "context_chars": len(ctx),
        "total_chars": len(SYSTEM_PROMPT) + len(user),
    }


def retrieve_debug(question: str, company: str | None = None, year: str | None = None,
                   mode: str = "hybrid", top_k: int = 5, recall_k: int = 20,
                   rewrite: bool = True, index_dir: Path | None = None) -> dict:
    """
    跑一次「带中间态」的检索。

    mode=vector|bm25 时也只跑一路，但另一路仍会跑一遍并返回（用于课堂上对比
    「同一题换一路会捞到什么」）。可以在页面上同时看到三路结果。
    """
    # 整个检索串行执行：embedding 模型不是线程安全的（见 _LOCK 的说明）
    with _LOCK:
        return _retrieve_debug_locked(question, company, year, mode, top_k,
                                      recall_k, rewrite, index_dir)


def _retrieve_debug_locked(question: str, company: str | None, year: str | None,
                           mode: str, top_k: int, recall_k: int,
                           rewrite: bool, index_dir: Path | None) -> dict:
    t_all = time.perf_counter()
    r = get_retriever(index_dir)
    timing: dict[str, int] = {}

    # ---- ① 查询改写
    from knowledge.retrieve import rewrite_query_detail
    t0 = time.perf_counter()
    if rewrite:
        rw = rewrite_query_detail(question, company, year)
        rewritten, removed, fallback = rw["rewritten"], rw["removed"], rw["fallback"]
    else:
        rewritten, removed, fallback = question, [], False
    timing["rewrite_ms"] = int((time.perf_counter() - t0) * 1000)

    # ---- ② 元数据前置过滤（不是先取再筛）
    t0 = time.perf_counter()
    allowed = r._filter_ids(company or None, str(year) if year else None) \
        if (company or year) else None
    timing["filter_ms"] = int((time.perf_counter() - t0) * 1000)
    if allowed is not None and not allowed:
        return {
            "ok": False,
            "reason": f"过滤后没有可检索的块（company={company} year={year}）——"
                      f"该组合不在语料里",
            "stages": {}, "timing": timing, "context": "",
        }

    # ---- ③ 查询编码
    t0 = time.perf_counter()
    qv = r.embedder.embed_query(rewritten).astype("float32")
    timing["encode_ms"] = int((time.perf_counter() - t0) * 1000)

    # ---- ④ 两路召回
    t0 = time.perf_counter()
    vec = r.vector_search(rewritten, recall_k, allowed)
    timing["vector_ms"] = int((time.perf_counter() - t0) * 1000)
    t0 = time.perf_counter()
    bm = r.bm25_search(rewritten, recall_k, allowed)
    timing["bm25_ms"] = int((time.perf_counter() - t0) * 1000)

    def _mk(hits, chunks=None):
        out = []
        src = chunks if chunks is not None else r.chunks
        for rank, (idx, score) in enumerate(hits, 1):
            c = src[idx]
            out.append({
                "rank": rank, "chunk_id": c["chunk_id"],
                "company": c.get("company_name", ""), "year": str(c.get("year", "")),
                "page": c.get("page_num", 0), "page_end": c.get("page_end", c.get("page_num", 0)),
                "score": round(float(score), 6),
                "section": (c.get("section") or "")[:60],
                "preview": (c.get("content") or "").replace("\n", " ")[:220],
                "chars": len(c.get("content") or ""),
            })
        return out

    vec_rows, bm_rows = _mk(vec), _mk(bm)

    # ---- ⑤ RRF 融合（把每一路的贡献也算出来，课上要指着讲）
    from knowledge.retrieve import rrf_fuse
    t0 = time.perf_counter()
    K = 60
    fused = rrf_fuse([[i for i, _ in vec], [i for i, _ in bm]], k=K)
    lookup = dict(vec)
    lookup.update(dict(bm))

    rank_v = {idx: rk for rk, (idx, _) in enumerate(vec, 1)}
    rank_b = {idx: rk for rk, (idx, _) in enumerate(bm, 1)}
    fused_rows = []
    for rank, (idx, sc) in enumerate(fused, 1):
        c = r.chunks[idx]
        rv, rb = rank_v.get(idx), rank_b.get(idx)
        fused_rows.append({
            "rank": rank,
            "chunk_id": c["chunk_id"],
            "company": c.get("company_name", ""), "year": str(c.get("year", "")),
            "page": c.get("page_num", 0),
            "rrf": round(float(sc), 6),
            "from_vector": rv, "from_bm25": rb,
            "c_vector": round(1.0 / (K + rv), 6) if rv else 0.0,
            "c_bm25": round(1.0 / (K + rb), 6) if rb else 0.0,
            "section": (c.get("section") or "")[:60],
            "preview": (c.get("content") or "").replace("\n", " ")[:220],
            "chars": len(c.get("content") or ""),
        })
    timing["fuse_ms"] = int((time.perf_counter() - t0) * 1000)

    # ---- ⑥ 按选定 mode 取最终结果
    if mode == "vector":
        final = [(i, s) for i, s in vec]
    elif mode == "bm25":
        final = [(i, s) for i, s in bm]
    else:
        final = [(i, lookup.get(i, 0.0)) for i, _ in fused]
    final_rows = []
    for rank, (idx, score) in enumerate(final[:top_k], 1):
        c = r.chunks[idx]
        final_rows.append({
            "rank": rank, "chunk_id": c["chunk_id"],
            "company": c.get("company_name", ""), "year": str(c.get("year", "")),
            "page": c.get("page_num", 0), "page_end": c.get("page_end", c.get("page_num", 0)),
            "score": round(float(score), 6),
            "section": (c.get("section") or "")[:60],
            "preview": (c.get("content") or "").replace("\n", " ")[:220],
            "full": c.get("content") or "",
            "chars": len(c.get("content") or ""),
        })

    # 最终注入模型的完整文本（系统提示 + 用户消息）——页面要展示的就是服务端真正发的那份
    prompt = build_messages(question, final_rows)
    timing["total_ms"] = int((time.perf_counter() - t_all) * 1000)

    return {
        "ok": True,
        "question": question,
        "rewritten": rewritten,
        # 改写删掉了哪些串：页面直接把「删了什么」列出来，
        # 避免学生看到「的营业收入是多少」以为句子被截断了
        "rewrite_removed": removed,
        "rewrite_fallback": fallback,
        "rewrite_changed": rewritten != question,
        "filters": {"company": company or "", "year": str(year) if year else "",
                    "allowed_chunks": len(allowed) if allowed is not None else len(r.chunks)},
        "mode": mode, "top_k": top_k, "recall_k": recall_k, "rrf_k": K,
        "timing": timing,
        "stages": {
            "vector": vec_rows,
            "bm25": bm_rows,
            "fused": fused_rows[:max(top_k * 2, 10)],
            "final": final_rows,
        },
        "prompt": prompt,
        "context": prompt["context"],
        "context_chars": prompt["context_chars"],
    }

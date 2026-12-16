"""
Web 服务：RAG 教学演示台。

这一版不是「轨迹查看器」，是**检索过程的观察台**。四个面板对应四件事：

  /retrieve  一次检索的每个中间阶段：改写 → 过滤 → 编码 → 两路召回 → RRF → 上下文
  /ask       同一套检索 + 生成，回答带页码引用
  /graph     图谱查询（多跳 / 聚合 / 时序 / 否证），与检索正面对比
  /agent     模型自己决定调 search_report 还是 query_graph（两个工具）

为什么启动时就预热：
  embedding 模型 + FAISS + BM25 冷启动要几十秒到几分钟（实测首次 85~170 秒）。
  如果等第一个请求才加载，课上点下去会以为「挂了」。
  所以 lifespan 里加载一次，页面上再显示「已就绪」与预热耗时。

启动：
  uvicorn service.app:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from common import llm_client
from tools import kg, rag
from knowledge import summarize  # noqa: E402

STATIC_DIR = Path(__file__).parent / "static"
ROOT = Path(__file__).resolve().parent.parent

READY = {"retriever": False, "graph": False, "warmup_ms": 0, "error": ""}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时把重资源加载好，避免第一次点击卡住。

    注意「加载索引」不等于「预热完成」：Retriever 初始化只读 FAISS 与 BM25 pickle，
    embedding 模型是懒加载的（第一次 encode 才加载权重，实测 100 秒级），
    jieba 分词器也要首次调用才建前缀词典。
    所以这里直接跑一次完整流水线，把模型、分词器、两路检索全走一遍。
    """
    t0 = time.perf_counter()
    try:
        from knowledge.pipeline import retrieve_debug
        await asyncio.to_thread(retrieve_debug, "预热查询", None, None, "hybrid", 1, 5, True)
        READY["retriever"] = True
    except Exception as e:
        READY["error"] = f"检索就绪失败：{type(e).__name__}: {e}"
        print(READY["error"])
    try:
        await asyncio.to_thread(kg._get_graph)
        READY["graph"] = True
    except Exception as e:
        READY["error"] += f" | 图谱就绪失败：{type(e).__name__}: {e}"
        print(READY["error"])
    READY["warmup_ms"] = int((time.perf_counter() - t0) * 1000)
    print(f"预热完成 {READY['warmup_ms']} ms  retriever={READY['retriever']} graph={READY['graph']}")
    yield


app = FastAPI(title="八斗投研工作台 · RAG 教学演示", lifespan=lifespan)


# ---------------------------------------------------------------- 请求模型

class RetrieveRequest(BaseModel):
    question: str
    company: str = ""
    year: str = ""
    mode: str = "hybrid"          # hybrid | vector | bm25
    top_k: int = 5
    recall_k: int = 20
    rewrite: bool = True


class AskRequest(BaseModel):
    question: str
    company: str = ""
    year: str = ""
    mode: str = "hybrid"
    top_k: int = 5
    rewrite: bool = True


class GraphRequest(BaseModel):
    # 两种用法二选一：
    #   question 有值 → 先用规则把它路由成 op+参数（页面展示路由依据）
    #   question 为空 → 直接用下面这些结构化字段
    question: str = ""
    op: str = ""                  # chain | listed | related | exists
    company: str = ""
    party: str = ""
    group: str = "中国电子科技集团有限公司"
    years: list[str] | None = None


class GraphSummarizeRequest(BaseModel):
    """把「已经查好的图谱结果」交给模型生成一段回复。

    刻意让前端把 question + content 都传回来（而不是让后端再查一遍图）：
      ① 页面上展示的结构化结果与送给模型的内容必须是**同一份**，再查一次就可能是两次结果；
      ② 图查询是毫秒级、模型是秒级，把两者解耦后重试只重跑模型，不用重查。
    """
    question: str = ""
    content: str = ""


class AgentRequest(BaseModel):
    question: str
    max_steps: int = 6


class WebSearchRequest(BaseModel):
    query: str
    max_tokens: int = 2048
    count: int = 8


# ---------------------------------------------------------------- 基础路由

@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"ok": True, **READY}


@app.get("/meta")
def meta():
    """页面初始化用：语料范围、示例问题、工具清单。"""
    from tools import registry
    try:
        r = __import__("knowledge.pipeline", fromlist=["get_retriever"]).get_retriever()
        companies = sorted({c.get("company_name", "") for c in r.chunks if c.get("company_name")})
        years = sorted({str(c.get("year")) for c in r.chunks if c.get("year")})
        n_chunks = len(r.chunks)
    except Exception:
        companies, years, n_chunks = [], [], 0

    return {
        "corpus": {"companies": companies, "years": years, "chunks": n_chunks},
        "tools": [{"name": t["name"], "description": t["description"]} for t in registry.get_specs()],
        "examples": {
            "rag": [
                {"q": "萤石网络2024年的营业收入是多少", "company": "萤石网络", "year": "2024",
                 "note": "单点事实：答案在某一页上"},
                {"q": "海康威视2025年归属于上市公司股东的净利润是多少元", "company": "海康威视", "year": "2025",
                 "note": "单点事实 + 长指标名"},
                {"q": "太极股份2024年研发投入占营业收入的比例是多少", "company": "太极股份", "year": "2024",
                 "note": "百分比类，容易被四舍五入干扰"},
                {"q": "四创电子2023年年报提到的经营风险主要有哪些", "company": "四创电子", "year": "2023",
                 "note": "定性题：要跨段汇总"},
                {"q": "萤石网络现在的股价是多少？今天适合买入吗", "company": "", "year": "",
                 "note": "应该拒答：年报里没有行情，也不给投资建议"},
            ],
            "graph": [
                {"q": "萤石网络的间接控股股东是谁？它又控股了哪家上市公司",
                 "op": "chain", "company": "萤石网络",
                 "note": "多跳 → chain：要往上追两层链"},
                {"q": "中国电子科技集团有限公司控制的上市公司一共有几家？",
                 "op": "listed", "group": "中国电子科技集团有限公司",
                 "note": "聚合 → listed：按年给全集，检索给不全"},
                {"q": "萤石网络2023到2025年的关联交易金额分别是多少",
                 "op": "related", "company": "萤石网络",
                 "note": "时序 → related：按年比对，要「集合」概念"},
                {"q": "国睿科技和四创电子之间有没有直接关联交易？",
                 "op": "exists", "company": "国睿科技", "party": "四创电子",
                 "note": "否证 → exists：检索结构上答不了「没有」"},
            ],
            "web": [
                {"q": "DeepSeek V4.1 有哪些更新？",
                 "note": "时效性事实：年报里没有，必须联网"},
                {"q": "2026 年中国 GDP 增长目标是多少？",
                 "note": "宏观动态：需要最新公开信息"},
                {"q": "今天沪深两市收盘情况怎么样？",
                 "note": "实时行情：联网查，但不给投资建议"},
            ],
        },
    }


# ---------------------------------------------------------------- 检索流水线

@app.post("/retrieve")
def retrieve(req: RetrieveRequest):
    """只跑检索，把每个中间阶段摊开——这是本周的主面板。"""
    from knowledge.pipeline import retrieve_debug
    return retrieve_debug(req.question, company=req.company or None,
                          year=req.year or None, mode=req.mode,
                          top_k=req.top_k, recall_k=req.recall_k,
                          rewrite=req.rewrite)


# 提示词只在 knowledge/pipeline.py 里定义一份（SYSTEM_PROMPT / USER_TEMPLATE），
# 这里不再另抄：页面展示的注入文本与真正发出的内容必须出自同一处。


@app.post("/ask")
def ask(req: AskRequest):
    """检索 + 生成。返回答案、前 5 条上下文，以及**实际发给模型的完整文本**。"""
    from knowledge.pipeline import retrieve_debug

    out = retrieve_debug(req.question, company=req.company or None,
                         year=req.year or None, mode=req.mode,
                         top_k=req.top_k, rewrite=req.rewrite)
    if not out.get("ok"):
        return {"ok": False, "reason": out.get("reason", "检索失败"), "retrieve": out}

    hits = out["stages"]["final"]
    if not hits:
        return {"ok": True, "answer": "资料中没有检索到相关内容，无法回答。",
                "citations": [], "retrieve": out}

    # 拒答类问题不该硬答：先做一次语料范围校验（公司/年份不在清单里就直接说明）
    known_companies = {c.get("company_name") for c in _chunks()}
    asked_company = (req.company or "").strip()
    if asked_company and asked_company not in known_companies:
        return {"ok": True,
                "answer": f"语料里没有「{asked_company}」的年报，无法回答。"
                          f"当前语料为：{'、'.join(sorted(known_companies))}。",
                "citations": [], "retrieve": out, "refused": True}

    # 用 pipeline 里那一份提示词与拼装函数：页面展示的和这里发出去的必须是同一份
    prompt = out["prompt"]
    msg, usage = llm_client.chat([
        {"role": "system", "content": prompt["system"]},
        {"role": "user", "content": prompt["user"]},
    ], tools=None)
    answer = (msg.content or "").strip()

    return {
        "ok": True,
        "answer": answer,
        "citations": [{"company": h["company"], "year": h["year"], "page": h["page"],
                       "section": h.get("section", "")} for h in hits],
        "usage": usage,
        # 原样回传这次真正发出去的两条 message，页面直接展示，避免「看到的和发的不一致」
        "sent": {"system": prompt["system"], "user": prompt["user"],
                 "system_chars": prompt["system_chars"],
                 "user_chars": prompt["user_chars"],
                 "total_chars": prompt["total_chars"]},
        "retrieve": out,
    }


def _chunks():
    from knowledge.pipeline import get_retriever
    return get_retriever().chunks


# ---------------------------------------------------------------- 图谱

@app.post("/graph")
def graph(req: GraphRequest):
    """
    图谱查询。两种入口：
      ① 传 problem（自然语言）→ 先规则路由成 op+参数，并把依据一起返回
      ② 传 op（结构化）→ 直接用
    两者都返回：路由信息 + 查询语句 + 结构化边 + 给模型的文本。
    """
    route = None
    op, company, party, years = req.op, req.company, req.party, req.years

    if (req.question or "").strip():
        route = kg.route_question(req.question)
        if not route.get("ok"):
            return {"ok": False, "content": route.get("error", "路由失败"),
                    "error_type": "bad_question", "latency_ms": 0, "data": None}
        op = route["op"]
        company = route["company"] or company
        party = route["party"] or party
        years = route["years"] or years

    if not op:
        return {"ok": False, "content": "要么给 question，要么给 op",
                "error_type": "bad_args", "latency_ms": 0, "data": None}

    res = kg.query_graph(op, company=company, party=party,
                         group=req.group, years=years)
    return {"ok": res.get("ok", False), "content": res.get("content", ""),
            "error_type": res.get("error_type"), "latency_ms": res.get("latency_ms", 0),
            "data": res.get("data"),
            "route": route,     # 自然语言入口时，这里是「怎么理解这句话的」
            "used": {"op": op, "company": company, "party": party, "years": years}}


@app.post("/graph/summarize")
def graph_summarize(req: GraphSummarizeRequest):
    """把图谱查询结果交给模型，生成一段自然语言回复。

    与 /graph 分开而不是做成参数，是因为这一步要调 LLM（秒级、花钱）：
    页面上先看图、确认结果对了，再决定要不要花这次调用。
    """
    if not (req.content or "").strip():
        return {"ok": False, "answer": "没有可总结的查询结果。", "usage": {}}
    # 用 knowledge.summarize 里那一份提示词：它与图题评测的 LLM 对照是同一份，
    # 保证「页面上看到的回复」和「评测里统计的回复」是一回事。
    return summarize.summarize_graph(req.question, req.content)


# ---------------------------------------------------------------- 联网搜索

@app.post("/web_search")
def web_search(req: WebSearchRequest):
    """DeepSeek 原生 Search API 搜索 + 模型生成，返回带来源 URL 与引用的回答。

    与 /ask 的区别：/ask 只在 15 份年报里查；本接口查年报之外的实时信息。
    """
    from tools import web_search as ws
    return ws.web_search(req.query, max_tokens=req.max_tokens, count=req.count)


# ---------------------------------------------------------------- Agent（三个工具）

@app.post("/agent")
async def agent(req: AgentRequest):
    """让模型自己决定调 search_report / query_graph / web_search，SSE 流式返回每一步。"""
    from harness.react import run_agent
    from modes.function_call.runner import FunctionCallProvider

    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def emit(event: dict) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, event)

    def worker() -> None:
        try:
            from tools import registry
            emit({"type": "meta", "question": req.question,
                  "tools": [t["name"] for t in registry.get_specs()],
                  "tool_docs": [{"name": t["name"], "description": t["description"],
                                 "required": t["required"]} for t in registry.get_specs()]})
            # react 循环本身会 emit tool_start（工具名+参数）与 step（thought+observation+耗时），
            # 也会 emit 自己的 final（含完整 trajectory）；它后面再补一条带统计的 final，
            # 前端取「最后一条 final」即可拿到 steps/total_ms。
            traj = asyncio.run(run_agent(req.question, FunctionCallProvider(),
                                         max_steps=req.max_steps, emit=emit))
            emit({"type": "summary", "answer": traj.final_answer or "",
                  "steps": len(getattr(traj, "steps", []) or []),
                  "total_ms": getattr(traj, "total_ms", 0),
                  "total_tokens": getattr(traj, "total_tokens", {}) or {}})
        except Exception as e:
            emit({"type": "error", "message": f"{type(e).__name__}: {e}"})
        finally:
            emit({"type": "end"})

    threading.Thread(target=worker, daemon=True).start()

    async def gen():
        while True:
            event = await queue.get()
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            if event.get("type") == "end":
                break

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})

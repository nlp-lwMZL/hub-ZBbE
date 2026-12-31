"""
联网搜索工具：两阶段——原生 Search API 取结果 + 模型生成带引用的答案。

为什么是两阶段：
  DeepSeek 的 /v1/tools/search 是**纯搜索 API**，只返回结构化的 results 数组
  （title / url / snippet / summary / content / date / authority），不会生成答案。
  要让 Agent 和网页拿到「能直接用的回答」，需要再把结果交给模型生成。
  这样分工也符合直觉：搜索负责取事实，模型负责组织语言。

请求链：
  ① POST /v1/tools/search   {"query", "count", "need_content"}  -> results[]
  ② POST /chat/completions  system(日期+引用规则) + user(问题+编号结果) -> 答案正文

为什么用原生 Search API（而不是 deepseek_web_search 服务端工具）：
  - 原生 API 返回结构化字段（rerank_score / authority / summary），可观测性更好；
  - 计费透明：Search 按成功请求次数计费（5 元 / 1000 次），模型 token 另算；
  - 与 Agent / RAG 应用的对接更直接。

返回结构与其他工具对齐：{ok, content, error_type, latency_ms, data}
"""

from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_BASE_URL = "https://api.deepseek.com"
ANSWER_MODEL = "deepseek-flash"          # 生成答案用的模型

# ① 原生搜索接口（用户指定的接口）
SEARCH_API_PATH = "/v1/tools/search"
# ② 生成答案接口
CHAT_COMPLETIONS_PATH = "/chat/completions"

DEFAULT_COUNT = 8           # 搜索结果条数（1~50）
MAX_RESULT_CHARS = 1200     # 每条结果喂给模型的摘要上限，控制上下文


def _get_config() -> tuple[str, dict[str, str]]:
    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError(
            "未配置 API Key：请设置 LLM_API_KEY 或 DEEPSEEK_API_KEY 环境变量。"
        )
    base_url = os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    raw_extra = os.getenv("LLM_EXTRA_HEADERS", "").strip()
    if raw_extra:
        import json
        try:
            headers.update(json.loads(raw_extra))
        except json.JSONDecodeError as e:
            raise RuntimeError(f"LLM_EXTRA_HEADERS 不是合法 JSON: {e}") from e
    return base_url, headers


def _call_search_api(query: str, count: int, base_url: str, headers: dict,
                     ori_question: str | None = None) -> tuple[list[dict] | None, str]:
    """阶段①：调原生 Search API，返回 (results, error)。"""
    import requests

    payload = {
        "query": query,
        "count": count,
        "need_content": True,   # 返回网页正文；填 False 时 content 恒为空
    }
    if ori_question:
        payload["ori_question"] = ori_question

    try:
        resp = requests.post(
            base_url + SEARCH_API_PATH, headers=headers, json=payload, timeout=120
        )
    except requests.RequestException as e:
        return None, f"网络请求失败：{type(e).__name__}: {e}"

    if resp.status_code != 200:
        return None, f"Search API HTTP {resp.status_code}: {resp.text[:400]}"

    try:
        body = resp.json()
        return body.get("results") or [], ""
    except ValueError as e:
        return None, f"Search API 响应解析失败：{e}; 原文 {resp.text[:300]}"


def _results_to_sources(results: list[dict]) -> list[dict]:
    """把 Search API 的 results 字段映射成前端统一来源结构。"""
    sources = []
    for r in results:
        url = r.get("url") or ""
        if not url:
            continue
        sources.append({
            "title": r.get("title") or url,
            "url": url,
            "snippet": (r.get("snippet") or "")[:300],
            "summary": r.get("summary") or "",
            "content": (r.get("content") or "")[:MAX_RESULT_CHARS],
            "site_name": r.get("site_name") or "",
            "published_at": r.get("date") or "",
            "rerank_score": r.get("rerank_score"),
            "authority": r.get("authority"),
        })
    return sources


def _build_citations(answer: str, sources: list[dict]) -> list[dict]:
    """从答案里的 [n] 引用标记生成 citations，让前端能统计引用条数。"""
    used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer) if 1 <= int(n) <= len(sources)})
    citations = []
    for n in used:
        s = sources[n - 1]
        pos = answer.find(f"[{n}]")
        citations.append({
            "url": s["url"],
            "title": s["title"],
            "start_index": pos,
            "end_index": pos + len(f"[{n}]"),
        })
    return citations


def _generate_answer(query: str, sources: list[dict], date_note: str,
                     base_url: str, headers: dict, max_tokens: int) -> tuple[str, dict]:
    """
    阶段②：把编号后的搜索结果作为上下文交给模型生成答案。
    返回 (answer, usage)。模型在答案里用 [n] 引用搜索结果编号。
    """
    import requests

    lines = []
    for i, s in enumerate(sources, 1):
        lines.append(
            f"[{i}] {s['title']}\n"
            f"    站点: {s['site_name']} 发布时间: {s['published_at']}\n"
            f"    URL: {s['url']}\n"
            f"    摘要: {s['snippet']}"
        )
    context = "\n\n".join(lines) if lines else "（本次搜索没有返回结果）"

    system = (
        date_note
        + "\n你是一个严谨的助手。请严格依据下面给出的搜索结果回答问题，"
          "在答案中用 [数字] 标注引用来源（数字对应结果编号）。"
          "不要编造结果里没有的 URL 或事实；如果搜索结果与问题无关或为空，"
          "就如实说明，并可以基于你已知的可靠信息回答（日期类问题以 system 中的日期为准）。"
    )
    user = f"用户问题：{query}\n\n搜索结果：\n{context}"

    payload = {
        "model": ANSWER_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": max(256, min(int(max_tokens or 2048), 8192)),
        "stream": False,
    }
    try:
        resp = requests.post(
            base_url + CHAT_COMPLETIONS_PATH, headers=headers, json=payload, timeout=180
        )
    except requests.RequestException as e:
        return "", {"error": f"生成请求失败：{type(e).__name__}: {e}"}
    if resp.status_code != 200:
        return "", {"error": f"生成 HTTP {resp.status_code}: {resp.text[:300]}"}
    try:
        body = resp.json()
        answer = (body["choices"][0]["message"].get("content") or "").strip()
        return answer, body.get("usage") or {}
    except (ValueError, KeyError, IndexError) as e:
        return "", {"error": f"生成响应解析失败：{e}; 原文 {resp.text[:300]}"}


def web_search(query: str, max_tokens: int = 2048, count: int = DEFAULT_COUNT) -> dict:
    """
    联网搜索并给出带引用的回答。两阶段：Search API -> 模型生成。

    query   ：问什么（不要用公司名/年份做过滤，那是 search_report 的职责）
    count   ：搜索结果条数 1~50
    max_tokens：生成阶段的输出上限
    """
    t0 = time.perf_counter()
    if not (query or "").strip():
        return {"ok": False, "content": "query 不能为空", "error_type": "bad_args",
                "latency_ms": 0, "data": None}

    try:
        base_url, headers = _get_config()
    except RuntimeError as e:
        return {"ok": False, "content": str(e), "error_type": "config_error",
                "latency_ms": 0, "data": None}

    # 注入本机真实日期（搜索 API 给不出可靠的「今天几号」，模型靠这条 system 消息回答）
    from datetime import datetime
    now = datetime.now()
    weekdays = "一二三四五六日"
    date_note = (
        f"今天的日期是 {now:%Y-%m-%d}，星期{weekdays[now.weekday()]}。"
        "这是权威信息，涉及日期的问题以此为准。"
    )

    # ① 搜索。纯日期类问题跳过搜索：Search API 给不出可靠的「今天几号」，
    #    且按次计费（5元/1000次），搜了也是白花钱；日期由上面的 date_note 提供。
    date_only = bool(re.search(r"(今天|今日|现在|当前).{0,6}(几号|星期|周几|日期|哪天|Day|date)", query, re.I))
    if date_only:
        sources = []
        err = ""
    else:
        results, err = _call_search_api(query, max(1, min(int(count), 50)), base_url, headers,
                                        ori_question=query)
        if err:
            return {"ok": False, "content": err, "error_type": "exec_error",
                    "latency_ms": int((time.perf_counter() - t0) * 1000), "data": None}
        sources = _results_to_sources(results or [])

    # ② 生成
    answer, gen_usage = _generate_answer(
        query, sources, date_note, base_url, headers, max_tokens
    )

    elapsed = int((time.perf_counter() - t0) * 1000)
    if gen_usage.get("error"):
        # 搜索成功但生成失败：仍返回来源，让调用方至少能看到事实材料
        content = "搜索成功，但答案生成失败：" + gen_usage["error"]
        if sources:
            content += "\n\n搜索结果：" + "\n".join(
                f"[{i}] {s['title']} — {s['url']}" for i, s in enumerate(sources, 1)
            )
        return {"ok": False, "content": content, "error_type": "exec_error",
                "latency_ms": elapsed, "data": {"answer": "", "sources": sources,
                                                "citations": [], "usage": gen_usage}}

    citations = _build_citations(answer, sources)

    parts = [answer] if answer else []
    if sources:
        parts.append("搜索来源：\n" + "\n".join(
            f"[{i}] {s['title']} — {s['url']}" for i, s in enumerate(sources, 1)
        ))
    content = "\n\n".join(parts) if parts else "联网搜索没有返回内容"

    data = {
        "answer": answer,
        "sources": sources,
        "citations": citations,
        "usage": {
            "prompt_tokens": gen_usage.get("prompt_tokens", 0),
            "completion_tokens": gen_usage.get("completion_tokens", 0),
            "search_results": len(sources),
            "api": SEARCH_API_PATH,
        },
    }
    return {"ok": True, "error_type": "", "content": content,
            "latency_ms": elapsed, "data": data}


def main() -> int:
    import argparse
    import json
    ap = argparse.ArgumentParser(description="DeepSeek 原生 Search API 自检")
    ap.add_argument("--query", default="DeepSeek V4.1 有哪些更新？")
    ap.add_argument("--count", type=int, default=DEFAULT_COUNT)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    r = web_search(args.query, count=args.count)
    if args.json:
        print(json.dumps(r, ensure_ascii=False, indent=2))
    else:
        print(f"[ok={r['ok']} type={r['error_type']} {r['latency_ms']}ms]")
        print(r["content"][:2000])
        if r.get("data"):
            print(f"\n来源 {len(r['data']['sources'])} 条，引用 {len(r['data']['citations'])} 处")
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

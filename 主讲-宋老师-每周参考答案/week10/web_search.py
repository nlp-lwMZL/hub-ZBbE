"""
DeepSeek 网页搜索 / 网页抓取接口的客户端。

## 用的是哪个接口

DeepSeek 有两套「联网」能力，别搞混：

| 用法 | 调用方式 | 谁来搜 | 适合 |
|------|---------|--------|------|
| 服务端联网工具 | 在 chat 请求里声明 `deepseek_web_search` 工具 | **服务端**，客户端不执行任何工具 | 做 Chatbot，模型自己决定搜不搜 |
| Search / Fetch 接口 | `POST /v1/tools/search`、`/v1/tools/fetch` | **你的代码** | 做 Agent / 自己的 RAG，要自己编排搜索 |

这个作业练的是**第二种**：搜索这件事由你的代码发起，所以「搜什么、搜几次、搜完还差什么」
都在你的掌控里——这才谈得上「多跳检索」。如果直接用服务端工具，客户端什么都不用做，
也就看不到检索过程了。

## 接口要点（照着官方文档抄的，不是猜的）

    POST https://api.deepseek.com/v1/tools/search
      body: {query, count(1~50, 默认10), ori_question, localization, need_content}
      返回: {results: [{rerank_score, title, url, snippet, summary, content,
                       site_name, site_icon, date, authority}]}

    POST https://api.deepseek.com/v1/tools/fetch
      body: {url}
      返回: {title, content}   # content 是 Markdown 正文

计费按**成功请求次数**算：Search、Fetch 各 5 元 / 1000 次；没有结果或失败不计费。
限速：Search 100 QPS、Fetch 25 QPS（账号级）。
错误是 OpenAI 风格：`{"error": {"message", "type", "param", "code"}}`，
408 / 429 / 5xx 可以重试，其余 4xx 改了请求再试。

## 这个文件做三件事

1. 把 HTTP 细节收起来：超时、重试、把英文错误码翻成能照着修的提示；
2. 把结果压成「给模型看的文本」：只留 title / url / summary / date，控制长度；
3. 提供**离线样例模式**：没网、没 Key 也能把 Agent 链路跑通（数据是示意，会明确标注）。

依赖：requests
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import requests

DEFAULT_BASE_URL = "https://api.deepseek.com"
SEARCH_PATH = "/v1/tools/search"
FETCH_PATH = "/v1/tools/fetch"

# 官方计费：每 1000 次成功请求 5 元。演示时把花费算出来，让学生对「多跳的成本」有概念：
# 一次 3 跳的检索 ≈ 0.015 元，比模型 token 便宜得多，所以多搜几次通常比分错更划算。
PRICE_PER_1000 = 5.0


class WebSearchError(RuntimeError):
    """搜索/抓取失败。带上 HTTP 状态码与可读原因，方便上层决定「重试还是换查询」。"""

    def __init__(self, message: str, *, status: int | None = None, code: str = "",
                 retryable: bool = False):
        super().__init__(message)
        self.status = status
        self.code = code
        self.retryable = retryable


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, "").strip() or default


def explain_http_error(status: int, body: dict | str) -> WebSearchError:
    """
    把 HTTP 错误翻译成「看了就知道怎么修」的一句话。

    为什么值得单独写：学生第一次接接口，90% 的挫败感来自「401 到底是我 Key 错还是没充值」。
    官方文档里每个状态码的含义都很明确，直接抄过来当提示，比抛原始 JSON 有用得多。
    """
    if isinstance(body, dict):
        err = body.get("error") or {}
        detail = err.get("message") or json.dumps(body, ensure_ascii=False)[:300]
        code = str(err.get("code") or "")
    else:
        detail = str(body)[:300]
        code = ""

    hints = {
        400: "请求不合法：检查 query 长度（1~128 字符）、count（1~50）、JSON 格式。",
        401: "鉴权失败：检查 DEEPSEEK_API_KEY 是否正确、有没有多余空格。",
        402: "余额不足：需要先充值。",
        403: "被安全策略拒绝（Fetch 常见）：这个 URL 不让抓，换一个来源。",
        404: "没抓到可用网页（Fetch）：URL 失效、被站点拦截、或页面没有可提取正文。",
        408: "读取请求体超时：稍后重试。",
        413: "请求体超过大小限制。",
        429: "触发限速（Search 100 QPS / Fetch 25 QPS）：等一会再试。",
        500: "服务端内部错误：可重试。",
        504: "下游超时：可重试。",
    }
    hint = hints.get(status, "未知错误，先看上面的原始信息。")
    retryable = status in (408, 429, 500, 502, 503, 504)
    return WebSearchError(
        f"HTTP {status}：{hint}\n  服务端原文：{detail}",
        status=status, code=code, retryable=retryable,
    )


class DeepSeekWebSearch:
    """
    一个薄客户端：`search()` 检索、`fetch()` 抓正文。

    两个设计取舍：

    1. **不重试 4xx**（除了 408/429）。4xx 代表「请求本身有问题」，
       重试只是把同一个错误再犯一遍，还白白浪费时间。
    2. **失败不抛到主循环之外**：上层（Agent）需要知道「这次搜索失败了」，
       然后决定换关键词还是用已有信息作答。直接崩掉，就丢掉前面几跳拿到的结果了。
       ——当然 `search()` 本身还是抛异常的，是 Agent 那一层把它转成「观察结果」。
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        *,
        timeout: float = 25.0,
        max_retries: int = 2,
        offline: bool = False,
        mock_path: str | Path | None = None,
    ):
        self.base_url = (base_url or _env("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
        # 搜索默认和对话用同一个 Key；要分开也可以，用 DEEPSEEK_SEARCH_API_KEY 覆盖。
        self.api_key = api_key or _env("DEEPSEEK_SEARCH_API_KEY") or _env("DEEPSEEK_API_KEY") \
            or _env("LLM_API_KEY")
        self.timeout = timeout
        self.max_retries = max_retries
        self.offline = offline
        self.session = requests.Session()

        self.mock_path = Path(mock_path) if mock_path else (
            Path(__file__).resolve().parent / "examples" / "mock_search.json"
        )
        self._mock = self._load_mock() if offline else {}

        # 统计：给「花了多少钱、搜了几次」用
        # mock_* 单独计数：离线样例没有真的发请求，不能算钱。
        self.stats = {"search_calls": 0, "fetch_calls": 0, "search_ok": 0,
                      "fetch_ok": 0, "mock_search_ok": 0, "mock_fetch_ok": 0,
                      "cached": 0}

    # ── 对外接口 ──────────────────────────────────────────────────────────────

    def search(self, query: str, count: int = 5, need_content: bool = False,
               ori_question: str | None = None) -> dict:
        """
        检索网页。

        参数都有硬约束，客户端先做一遍校验再发请求：
        query 1~128 字符、count 1~50。为什么不交给服务端报错？
        因为「本地立刻报错」比「发出去再等 400」快，而且错误信息可以更具体。
        """
        query = (query or "").strip()
        if not query:
            raise WebSearchError("query 不能为空")
        if len(query) > 128:
            # 不是截断，而是明确报错：截断会让后半句的检索意图消失，搜出来的东西看似正常其实跑偏。
            raise WebSearchError(
                f"query 太长（{len(query)} 字符，上限 128）。把它拆成两个更具体的查询。"
            )
        count = max(1, min(int(count or 5), 50))

        self.stats["search_calls"] += 1
        t0 = time.perf_counter()

        if self.offline:
            result = self._mock_search(query, count)
        else:
            payload = {"query": query, "count": count, "need_content": bool(need_content)}
            if ori_question:
                # ori_question 帮搜索引擎理解「这句话是从哪个问题里拆出来的」，
                # 对多跳里那些很短的查询（如只搜一个公司名）尤其有用。
                payload["ori_question"] = ori_question[:128]
            data = self._post(SEARCH_PATH, payload)
            result = self._normalize(data.get("results") or [], need_content)

        result["query"] = query
        result["elapsed_ms"] = int((time.perf_counter() - t0) * 1000)
        if result["results"]:
            self.stats["search_ok"] += 1
            if self.offline:
                self.stats["mock_search_ok"] += 1
        return result

    def fetch(self, url: str, max_chars: int = 6000) -> dict:
        """
        抓取单个网页的 Markdown 正文。

        用途：搜索结果只有摘要（600~800 字），遇到「要原文里的具体数字/条款」时，
        得把页面打开。但正文可能很长，所以默认截断到 max_chars：
        一次抓 3 万字会把上下文顶满，而且大部分内容与问题无关。
        """
        url = (url or "").strip()
        if not url:
            raise WebSearchError("url 不能为空")

        self.stats["fetch_calls"] += 1
        t0 = time.perf_counter()

        if self.offline:
            data = self._mock_fetch(url)
        else:
            data = self._post(FETCH_PATH, {"url": url})

        content = data.get("content") or ""
        if data.get("title") or content:
            self.stats["fetch_ok"] += 1
            if self.offline:
                self.stats["mock_fetch_ok"] += 1
        out = {
            "url": url,
            "title": data.get("title") or "",
            "content": content[:max_chars],
            "chars": len(content),
            "truncated": len(content) > max_chars,
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        }
        if self.offline:
            out["mock"] = True
        return out

    # ── HTTP ──────────────────────────────────────────────────────────────────

    def _post(self, path: str, payload: dict) -> dict:
        if not self.api_key:
            raise WebSearchError(
                "没有 API Key：请设置 DEEPSEEK_API_KEY（或 LLM_API_KEY）环境变量。\n"
                "  想先跑通链路、不花钱：加 --offline 用本地样例数据。"
            )

        url = f"{self.base_url}{path}"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.session.post(url, headers=headers, json=payload,
                                         timeout=self.timeout)
            except requests.exceptions.SSLError as e:
                # 内网 HTTPS 代理/证书拦截：公司网络里访问外部 API 常见的失败方式。
                # 注意：不要用 verify=False 绕过。正确做法是让 IT 提供根证书，
                # 再用 REQUESTS_CA_BUNDLE 指过去；或者换一个能直连的网络。
                raise WebSearchError(
                    "TLS 证书校验失败，可能被公司/学校网络的 HTTPS 代理拦截了。\n"
                    "  处理办法：换到能直连外网的网络；\n"
                    "           或让 IT 给出根证书，设 REQUESTS_CA_BUNDLE=证书路径；\n"
                    "           想先跑通链路：加 --offline 用本地样例数据。\n"
                    f"  原始错误：{type(e).__name__}: {e}"
                ) from e
            except requests.exceptions.Timeout as e:
                last_error = e
                if attempt < self.max_retries:
                    time.sleep(1.2 ** attempt)   # 稍微等一等再试，别把限速打得更狠
                    continue
                raise WebSearchError(f"请求超时（{self.timeout}s），重试 {attempt} 次仍失败。") from e
            except requests.exceptions.RequestException as e:
                raise WebSearchError(f"网络错误：{type(e).__name__}: {e}") from e

            if resp.status_code == 200:
                try:
                    return resp.json()
                except ValueError as e:
                    raise WebSearchError(f"返回体不是合法 JSON：{resp.text[:200]}") from e

            # 4xx/5xx：先尝试解析 OpenAI 风格的 error 对象，解析不了就原样带上
            try:
                body: dict | str = resp.json()
            except ValueError:
                body = resp.text[:400]

            error = explain_http_error(resp.status_code, body)
            if error.retryable and attempt < self.max_retries:
                last_error = error
                time.sleep(1.2 ** attempt)
                continue
            raise error

        raise WebSearchError(f"重试耗尽：{last_error}")

    # ── 结果整理 ──────────────────────────────────────────────────────────────

    @staticmethod
    def _normalize(raw: list[dict], need_content: bool) -> dict:
        """
        只留下对模型有用的字段。

        为什么丢掉 site_icon / 长 content：这些字段占了返回体的一大半体积，
        对推理没有帮助。上下文是有限资源，省下来的位置应该给更多搜索结果。
        """
        out = []
        for r in raw:
            item = {
                "title": (r.get("title") or "").strip(),
                "url": (r.get("url") or "").strip(),
                "summary": (r.get("summary") or r.get("snippet") or "").strip(),
                "date": r.get("date") or "",
                "site": r.get("site_name") or "",
                "authority": r.get("authority"),
                "rerank_score": r.get("rerank_score"),
            }
            if need_content and r.get("content"):
                item["content"] = str(r["content"])
            out.append(item)
        return {"results": out}

    # ── 离线样例（没有网络/没有 Key 时用）────────────────────────────────────

    def _load_mock(self) -> dict:
        if not self.mock_path.exists():
            raise FileNotFoundError(
                f"离线样例文件不存在：{self.mock_path}\n"
                f"它应该随作业包一起提供（examples/mock_search.json）。"
            )
        return json.loads(self.mock_path.read_text(encoding="utf-8"))

    def _mock_search(self, query: str, count: int) -> dict:
        """
        按关键词命中样例：每条样例可写 `match`（全部出现才算命中）或 `match_any`（出现其一即命中）。

        这是**示意数据**，不是真实检索结果，只用来验证「循环、调用、拼上下文」这套管道。
        样例文件里 `_note` 字段会一直提醒这一点，Agent 的输出里也会打 [离线样例] 标记。
        """
        q = query.lower()
        for item in self._mock.get("searches", []):
            must = [w.lower() for w in item.get("match", [])]
            any_of = [w.lower() for w in item.get("match_any", [])]
            if must and not all(w in q for w in must):
                continue
            if any_of and not any(w in q for w in any_of):
                continue
            if not must and not any_of:
                continue
            results = item.get("results", [])[:count]
            return {"results": results, "mock": True, "mock_hit": item.get("name", "")}
        default = self._mock.get("default", {})
        return {"results": default.get("results", [])[:count], "mock": True, "mock_hit": "default"}

    def _mock_fetch(self, url: str) -> dict:
        for item in self._mock.get("fetches", []):
            if item.get("url") == url or (item.get("match") and item["match"] in url):
                return {"title": item.get("title", ""), "content": item.get("content", "")}
        return {"title": "", "content": ""}


# ── 给模型看的文本格式 ────────────────────────────────────────────────────────

def format_results_for_model(result: dict, max_summary: int = 700, max_content: int = 1200) -> str:
    """
    把检索结果压成一段文本，作为 tool 消息喂回模型。

    为什么不用 JSON 原样喂：
      · JSON 里的引号、括号会占掉不少 token（中文摘要本来就长）；
      · 文本格式更接近模型在预训练里见过的「搜索结果列表」，引用的时候也更自然。

    每条的格式：
        [1] 标题 —— 站点（日期）
            URL: https://...
            摘要: ...
    """
    rows = result.get("results") or []
    if not rows:
        return (f"搜索「{result.get('query', '')}」没有返回结果。\n"
                f"建议：换关键词（去掉太具体的限定词）、改英文关键词、或用 site:/after: 语法。")

    lines = [f"搜索「{result.get('query', '')}」返回 {len(rows)} 条："]
    for i, r in enumerate(rows, start=1):
        meta = " —— ".join(x for x in [r.get("site") or "", r.get("date") or ""] if x)
        lines.append(f"\n[{i}] {r.get('title', '')}" + (f"（{meta}）" if meta else ""))
        lines.append(f"    URL: {r.get('url', '')}")
        summary = (r.get("summary") or "").strip()
        if summary:
            lines.append(f"    摘要: {summary[:max_summary]}")
        content = (r.get("content") or "").strip()
        if content:
            lines.append(f"    正文片段: {content[:max_content]}")
    return "\n".join(lines)


def format_fetch_for_model(page: dict, max_chars: int = 3000) -> str:
    """抓取结果 → 给模型看的文本。"""
    if not page.get("content"):
        return (f"抓取 {page.get('url', '')} 没有得到正文（页面可能需要登录、被站点拦截，"
                f"或没有可提取的内容）。可以换一个来源再试。")
    head = f"已抓取：{page.get('title') or page.get('url')}\nURL: {page.get('url')}\n"
    if page.get("truncated"):
        head += f"（原文 {page.get('chars')} 字，已截断到前 {max_chars} 字）\n"
    return head + "\n正文：\n" + page["content"][:max_chars]


def estimate_cost(stats: dict) -> float:
    """
    按官方计费估算花费（元）。

    只算成功且是真实请求的次数：
      · 没结果/失败不计费（官方规则）；
      · 离线样例根本没发请求，也不计费。
    """
    real = (stats.get("search_ok", 0) - stats.get("mock_search_ok", 0)
            + stats.get("fetch_ok", 0) - stats.get("mock_fetch_ok", 0))
    return round(real * PRICE_PER_1000 / 1000, 4)


# ── 自检 ──────────────────────────────────────────────────────────────────────

def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="DeepSeek 网页搜索接口自检")
    ap.add_argument("--offline", action="store_true", help="用本地样例数据，不联网")
    ap.add_argument("--query", default="DeepSeek 网页搜索接口 计费")
    ap.add_argument("--count", type=int, default=3)
    args = ap.parse_args()

    client = DeepSeekWebSearch(offline=args.offline)
    print(f"接口：{client.base_url}{SEARCH_PATH}")
    print(f"模式：{'离线样例' if args.offline else '真实请求'}\n")
    try:
        result = client.search(args.query, count=args.count)
    except WebSearchError as e:
        print("[失败] " + str(e))
        print("\n没网/没 Key 时，先跑这条把链路看懂：\n  python web_search.py --offline")
        return 1

    print(format_results_for_model(result))
    print(f"\n耗时 {result['elapsed_ms']} ms，花费约 {estimate_cost(client.stats):.4f} 元")
    if result.get("mock"):
        print("[离线样例] 以上内容来自 examples/mock_search.json，不是真实检索结果。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
联网搜索 Agent 的工具实现。

四个核心能力：
  1. web_search    联网搜索（默认 Bing 网页搜索；配置 TAVILY_API_KEY 时优先用 Tavily）
  2. fetch_webpage 抓取并提取网页正文（搜索摘要不够时补细节）
  3. calculate     安全的四则/函数计算（用 AST 白名单求值，不调用 eval）
  4. get_weather   实时天气与短期预报（Open-Meteo，无需 API Key）

工具返回统一契约：
  {"ok": bool, "content": str, "error_type": None|"exec_error"|"empty"|"timeout",
   "latency_ms": int, "data": Any}

设计原则：
  - content 是写给模型看的提示词：成功带来源与时间，失败说清原因和下一步；
  - 「查不到（empty）」和「接口坏了（exec_error/timeout）」严格分开；
  - 所有返回长度受控，避免一次工具调用把上下文挤爆。
"""

from __future__ import annotations

import ast
import base64
import html
import ipaddress
import math
import operator
import os
import re
import socket
import time
from datetime import datetime
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlparse

import requests

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

_SESSION = requests.Session()
_SESSION.headers.update({
    "User-Agent": UA,
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    "Connection": "keep-alive",
})


class _ToolError(Exception):
    """工具内部的失败，统一转成结构化返回。"""

    def __init__(self, error_type: str, message: str):
        super().__init__(message)
        self.error_type = error_type
        self.message = message


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def _pack(ok: bool, content: str, *, error_type: str | None = None,
          latency_ms: int = 0, data=None) -> dict:
    return {"ok": ok, "content": content, "error_type": error_type,
            "latency_ms": latency_ms, "data": data}


def _fail(tag: str, reason: str, next_steps: list[str]) -> str:
    lines = [f"【{tag}·调用失败】{reason}"]
    if next_steps:
        lines.append("下一步：" + "；".join(next_steps) + "。")
    lines.append("注意：这是调用本身出了问题，不代表查不到；不要据此编造结果。")
    return "\n".join(lines)


def _empty(tag: str, what: str, reasons: list[str], next_steps: list[str]) -> str:
    lines = [f"【{tag}·暂无结果】没有查到 {what}。"]
    if reasons:
        lines.append("可能原因：" + "；".join(reasons) + "。")
    if next_steps:
        lines.append("下一步：" + "；".join(next_steps) + "。")
    lines.append("注意：查不到就是查不到，不要凭记忆或推测补一个答案。")
    return "\n".join(lines)


def _elapsed_ms(t0: float) -> int:
    return int((time.perf_counter() - t0) * 1000)


def _http_get(url: str, *, params: dict | None = None, headers: dict | None = None,
              timeout: float = 10.0, retries: int = 1) -> requests.Response:
    """GET 请求，把网络异常收敛成 timeout / exec_error。"""
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = _SESSION.get(url, params=params, headers=headers, timeout=timeout)
            if resp.status_code >= 400:
                raise _ToolError("exec_error", f"HTTP {resp.status_code}（{url}）")
            return resp
        except requests.Timeout as e:
            last = e
            if attempt < retries:
                time.sleep(0.4)
                continue
            raise _ToolError("timeout", f"请求超时（>{timeout:.0f}s）：{url}") from e
        except requests.RequestException as e:
            last = e
            if attempt < retries:
                time.sleep(0.4)
                continue
            raise _ToolError("exec_error", f"网络请求失败：{type(e).__name__}: {e}") from e
    raise _ToolError("exec_error", f"网络请求失败：{last}")


# ---------------------------------------------------------------- 编码与 HTML 解析

_META_CHARSET = re.compile(rb'<meta[^>]+charset=["\']?\s*([\w-]+)', re.I)
_META_CONTENT_CHARSET = re.compile(
    rb'<meta[^>]+content=["\'][^"\']*charset=\s*([\w-]+)', re.I
)


def _decode_html(raw: bytes, content_type: str = "") -> str:
    """按 响应头 → meta 标签 → 常见编码 的顺序解码，避免中文页面乱码。"""
    candidates: list[str] = []
    m = re.search(r"charset\s*=\s*([\w-]+)", content_type or "", re.I)
    if m:
        candidates.append(m.group(1))
    for pat in (_META_CHARSET, _META_CONTENT_CHARSET):
        mm = pat.search(raw[:4096])
        if mm:
            candidates.append(mm.group(1).decode("ascii", "ignore"))
            break
    # 很多中文站点的响应头默认写 ISO-8859-1，实际是 UTF-8/GBK：
    # 所以 latin-1 只放到最后兜底，且不在前面的候选里去重丢失
    ordered: list[str] = []
    for enc in candidates:
        e = enc.lower().strip()
        if e in ("gb2312", "gbk"):
            e = "gb18030"
        if e in ("iso-8859-1", "latin-1"):
            continue
        if e and e not in ordered:
            ordered.append(e)
    ordered += ["utf-8", "gb18030", "latin-1"]

    for enc in ordered:
        try:
            return raw.decode(enc)
        except (LookupError, UnicodeDecodeError):
            continue
    return raw.decode("utf-8", errors="replace")


class _ReadableParser(HTMLParser):
    """从 HTML 里抽标题、meta 描述和可见正文（标准库实现，无第三方依赖）。"""

    SKIP_TAGS = {"script", "style", "noscript", "svg", "template", "iframe", "canvas", "form"}
    BLOCK_TAGS = {
        "p", "div", "br", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6",
        "tr", "td", "th", "table", "section", "article", "main", "aside",
        "blockquote", "pre", "hr", "dt", "dd", "title",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.description = ""
        self._skip_depth = 0
        self._in_title = False
        self._title_done = False
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in self.SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag == "title" and not self._title_done:
            self._in_title = True
            return
        if tag == "meta":
            d = {k.lower(): (v or "") for k, v in attrs}
            key = (d.get("name") or d.get("property") or "").lower()
            if key in ("description", "og:description") and not self.description:
                self.description = d.get("content", "").strip()
            return
        if tag in self.BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_startendtag(self, tag: str, attrs) -> None:
        if tag in self.BLOCK_TAGS and not self._skip_depth:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP_TAGS:
            if self._skip_depth:
                self._skip_depth -= 1
            return
        if self._skip_depth:
            return
        if tag == "title":
            self._in_title = False
            self._title_done = True
            return
        if tag in self.BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
            return
        if self._skip_depth:
            return
        if data.strip():
            self._chunks.append(data)

    def text(self) -> str:
        raw = "".join(self._chunks)
        raw = html.unescape(raw)
        raw = raw.replace("\u00a0", " ").replace("\u3000", " ")
        raw = re.sub(r"[ \t\r\f\v]+", " ", raw)
        raw = re.sub(r"\n\s*\n+", "\n", raw)
        return "\n".join(line.strip() for line in raw.splitlines() if line.strip())


def _extract_page(page_html: str) -> tuple[str, str, str]:
    parser = _ReadableParser()
    try:
        parser.feed(page_html)
        parser.close()
    except Exception:
        pass
    title = " ".join(parser.title.split())
    desc = " ".join(parser.description.split())
    return title, desc, parser.text()


# ---------------------------------------------------------------- web_search

class _BingParser(HTMLParser):
    """解析 Bing 结果页的 <li class="b_algo"> 块。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.items: list[dict] = []
        self._active: dict | None = None
        self._li_depth = 0
        self._in_h2 = False
        self._in_h2_a = False
        self._capture: str | None = None
        self._buf: list[str] = []

    @staticmethod
    def _clean(parts: list[str]) -> str:
        return " ".join("".join(parts).split())

    def handle_starttag(self, tag: str, attrs) -> None:
        a = {k.lower(): (v or "") for k, v in attrs}
        if self._active is None:
            if tag == "li" and "b_algo" in (a.get("class") or "").split():
                self._active = {"title": "", "url": "", "snippet": ""}
                self._li_depth = 1
            return

        if tag == "li":
            self._li_depth += 1
        elif tag == "h2" and not self._in_h2 and not self._active["url"]:
            self._in_h2 = True
        elif tag == "a" and self._in_h2 and not self._active["url"]:
            href = a.get("href") or ""
            if href:
                self._active["url"] = href
                self._in_h2_a = True
                self._buf = []
        elif tag == "p" and self._capture is None and not self._active["snippet"]:
            self._capture = "snippet"
            self._buf = []

    def handle_startendtag(self, tag: str, attrs) -> None:
        # 自闭合标签（<br/> 等）对结果抽取无影响
        return

    def handle_data(self, data: str) -> None:
        if self._active is None:
            return
        if self._in_h2_a or self._capture:
            self._buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._active is None:
            return
        if tag == "a" and self._in_h2_a:
            self._active["title"] = self._clean(self._buf)
            self._in_h2_a = False
            self._buf = []
            return
        if tag == "h2":
            self._in_h2 = False
            return
        if tag == "p" and self._capture == "snippet":
            text = self._clean(self._buf)
            # 有些首条结果的第一个 <p> 只是标题重复，留给后面的 <p>
            if text and text != self._active["title"]:
                self._active["snippet"] = text
            self._capture = None
            self._buf = []
            return
        if tag == "li":
            self._li_depth -= 1
            if self._li_depth <= 0:
                item = self._active
                if item["url"] and item["title"]:
                    self.items.append(item)
                self._active = None
                self._in_h2 = False
                self._in_h2_a = False
                self._capture = None
                self._buf = []


def _unwrap_bing_url(url: str) -> str:
    """Bing 有时把结果链接包成 bing.com/ck/a?...&u=a1<base64>，还原真实 URL。"""
    if "bing.com/ck/a" in url:
        u = (parse_qs(urlparse(url).query).get("u") or [""])[0]
        if u.startswith("a1"):
            u = u[2:]
        if u:
            try:
                pad = "=" * (-len(u) % 4)
                decoded = base64.urlsafe_b64decode(u + pad).decode("utf-8", "ignore")
                if decoded.startswith(("http://", "https://")):
                    return decoded
            except Exception:
                pass
    if url.startswith("//"):
        return "https:" + url
    return url


def _search_bing(query: str, limit: int) -> list[dict]:
    resp = _http_get(
        "https://www.bing.com/search",
        params={"q": query, "setlang": "zh-CN", "cc": "CN", "count": limit},
        timeout=10.0,
    )
    text = _decode_html(resp.content, resp.headers.get("content-type", ""))
    parser = _BingParser()
    parser.feed(text)
    parser.close()

    results: list[dict] = []
    seen: set[str] = set()
    for item in parser.items:
        url = _unwrap_bing_url(item["url"])
        if not url.startswith(("http://", "https://")) or url in seen:
            continue
        seen.add(url)
        results.append({
            "title": item["title"],
            "url": url,
            "snippet": " ".join(item["snippet"].split())[:260],
        })
        if len(results) >= limit:
            break
    return results


def _search_tavily(query: str, limit: int) -> list[dict]:
    key = os.getenv("TAVILY_API_KEY", "").strip()
    if not key:
        raise _ToolError("exec_error", "未配置 TAVILY_API_KEY")
    resp = _SESSION.post(
        "https://api.tavily.com/search",
        json={"api_key": key, "query": query, "max_results": limit,
              "search_depth": "basic", "include_answer": False},
        timeout=15.0,
    )
    if resp.status_code >= 400:
        raise _ToolError("exec_error", f"Tavily HTTP {resp.status_code}")
    payload = resp.json()
    out = []
    for r in (payload.get("results") or [])[:limit]:
        out.append({
            "title": (r.get("title") or "").strip(),
            "url": r.get("url") or "",
            "snippet": " ".join((r.get("content") or "").split())[:260],
        })
    return [r for r in out if r["url"] and r["title"]]


def web_search(query: str, limit: int = 5, site: str = "") -> dict:
    """联网搜索，返回标题 + URL + 摘要。"""
    t0 = time.perf_counter()
    query = (query or "").strip()
    if not query:
        return _pack(False, _fail(
            "联网搜索", "query 不能为空。",
            ["传入具体的关键词，例如 query=\"海康威视 2024 年 营业收入\""],
        ), error_type="exec_error")

    try:
        limit = max(1, min(int(limit or 5), 10))
    except (TypeError, ValueError):
        limit = 5
    site = (site or "").strip()
    full_query = f"{query} site:{site}" if site else query

    provider = "Bing"
    try:
        if os.getenv("TAVILY_API_KEY", "").strip():
            try:
                results = _search_tavily(full_query, limit)
                provider = "Tavily"
            except Exception:
                results = _search_bing(full_query, limit)
                provider = "Bing"
        else:
            results = _search_bing(full_query, limit)
    except _ToolError as e:
        return _pack(False, _fail(
            "联网搜索", f"搜索接口失败（{e.error_type}）：{e.message}",
            [
                "把问题拆成更短的关键词（如「海康威视 营业收入」）重试一次",
                "换用英文关键词或去掉 site 限制",
                "仍然失败就如实告诉用户暂时无法联网搜索，不要凭记忆编造",
            ],
        ), error_type=e.error_type, latency_ms=_elapsed_ms(t0))

    latency = _elapsed_ms(t0)
    if not results:
        return _pack(False, _empty(
            "联网搜索", f"「{query}」的网页结果",
            ["关键词太长或太偏", "带 site 限制的站点里没有相关内容", "搜索引擎临时限流"],
            [
                "缩短关键词、去掉引号或 site 限制后重试一次",
                "换成英文关键词或更通用的事件名称",
                "如实告诉用户没有搜到相关结果",
            ],
        ), error_type="empty", latency_ms=latency, data=[])

    lines = [f"【联网搜索】「{query}」返回 {len(results)} 条结果（来源：{provider}）"]
    for i, r in enumerate(results, start=1):
        lines.append(f"{i}. {r['title']}")
        lines.append(f"   URL: {r['url']}")
        lines.append(f"   摘要: {r['snippet'] or '（无摘要）'}")
    lines.append("提示：摘要只够判断相关性；需要具体细节或引用原文时，"
                 "请对上面的 URL 调用 fetch_webpage。")
    lines.append(f"检索时间：{_now()}")

    return _pack(True, "\n".join(lines), latency_ms=latency, data=results)


# ---------------------------------------------------------------- fetch_webpage

def _check_public_url(url: str) -> str:
    """只允许公网 http/https URL，拦截 localhost / 内网地址。"""
    url = (url or "").strip()
    if not url:
        raise _ToolError("exec_error", "url 不能为空")
    if "://" not in url:
        url = "https://" + url
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise _ToolError("exec_error", f"只支持 http/https URL，收到 {parsed.scheme!r}")
    host = parsed.hostname
    if not host:
        raise _ToolError("exec_error", "URL 缺少域名")
    if host.lower() == "localhost" or host.lower().endswith(".local"):
        raise _ToolError("exec_error", "不允许访问本机或内网地址")

    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
        except socket.gaierror as e:
            raise _ToolError("exec_error", f"域名无法解析：{host}") from e
        for info in infos:
            try:
                addr = ipaddress.ip_address(info[4][0])
            except ValueError:
                continue
            if not addr.is_global:
                raise _ToolError("exec_error", f"不允许访问内网地址（{host} → {addr}）")
    else:
        if not ip.is_global:
            raise _ToolError("exec_error", f"不允许访问内网地址（{host}）")
    return url


def fetch_webpage(url: str, max_chars: int = 3000) -> dict:
    """抓取网页并提取可读正文。"""
    t0 = time.perf_counter()
    try:
        url = _check_public_url(url)
        max_chars = max(200, min(int(max_chars or 3000), 8000))
    except (TypeError, ValueError):
        max_chars = 3000
    except _ToolError as e:
        return _pack(False, _fail(
            "网页读取", e.message,
            ["传入以 http:// 或 https:// 开头的公网网页 URL"],
        ), error_type="exec_error")

    max_bytes = 1_000_000
    try:
        with _SESSION.get(url, timeout=12.0, stream=True, allow_redirects=True) as resp:
            if resp.status_code >= 400:
                raise _ToolError("exec_error", f"HTTP {resp.status_code}")
            ctype = (resp.headers.get("content-type") or "").lower()
            allowed_types = ("text/", "application/xhtml", "application/json", "application/xml")
            if ctype and not any(ctype.startswith(t) for t in allowed_types):
                raise _ToolError(
                    "exec_error",
                    f"该 URL 不是网页文本（Content-Type: {ctype}），暂不支持解析 PDF/图片等二进制内容",
                )
            raw = b""
            truncated_bytes = False
            for chunk in resp.iter_content(16384):
                if not chunk:
                    continue
                raw += chunk
                if len(raw) >= max_bytes:
                    truncated_bytes = True
                    break
            final_url = resp.url or url
            content_type = resp.headers.get("content-type", "")
    except requests.Timeout:
        return _pack(False, _fail(
            "网页读取", f"请求超时（>12s）：{url}",
            ["换一个搜索结果里的其他 URL", "如实告诉用户该网页打开超时"],
        ), error_type="timeout", latency_ms=_elapsed_ms(t0))
    except requests.RequestException as e:
        return _pack(False, _fail(
            "网页读取", f"网络请求失败：{type(e).__name__}: {e}",
            ["检查 URL 是否完整正确", "换一个搜索结果里的其他 URL"],
        ), error_type="exec_error", latency_ms=_elapsed_ms(t0))
    except _ToolError as e:
        return _pack(False, _fail(
            "网页读取", e.message,
            ["从 web_search 结果里换一个 URL", "如实告诉用户该网页暂时无法读取"],
        ), error_type=e.error_type, latency_ms=_elapsed_ms(t0))

    page_html = _decode_html(raw, content_type)
    title, desc, text = _extract_page(page_html)
    latency = _elapsed_ms(t0)

    if len(text) < 20:
        return _pack(False, _empty(
            "网页读取", f"{final_url} 的可读正文",
            ["页面依赖 JavaScript 渲染，静态抓取拿不到内容", "页面需要登录或反爬校验", "页面本身几乎没有正文"],
            ["换 web_search 结果里的其他 URL", "只依据搜索结果摘要回答并说明局限", "如实告诉用户该页面读不到正文"],
        ), error_type="empty", latency_ms=latency,
            data={"url": url, "final_url": final_url, "title": title})

    clipped = text[:max_chars]
    was_cut = len(text) > max_chars
    lines = [f"【网页正文】{title or '（无标题）'}", f"URL: {final_url}"]
    if desc:
        lines.append(f"网页描述: {desc[:300]}")
    lines.append(
        f"正文（共提取 {len(text)} 字"
        + (f"，已截断至前 {max_chars} 字" if was_cut else "")
        + "）："
    )
    lines.append(clipped)
    if was_cut:
        lines.append(f"（正文过长，已截断；如需后文可把 max_chars 调大，上限 8000）")
    if truncated_bytes:
        lines.append("（原始响应超过 1MB，仅解析了前 1MB）")
    lines.append("注意：以上是网页可见文本的摘录，可能含导航/广告等噪音；引用请核对原文并注明来源 URL。")

    return _pack(True, "\n".join(lines), latency_ms=latency, data={
        "url": url, "final_url": final_url, "title": title,
        "length": len(text), "truncated": was_cut,
    })


# ---------------------------------------------------------------- calculate

_ALLOWED_FUNCS = {
    "sqrt": math.sqrt, "abs": abs, "round": round, "min": min, "max": max,
    "log": math.log, "ln": math.log, "log10": math.log10, "exp": math.exp,
    "sin": math.sin, "cos": math.cos, "tan": math.tan, "pow": pow,
    "floor": math.floor, "ceil": math.ceil,
}
_CONSTS = {"pi": math.pi, "e": math.e}
_BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval_ast(node) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"不支持的常量：{node.value!r}")
        return node.value
    if isinstance(node, ast.BinOp):
        if type(node.op) not in _BINOPS:
            raise ValueError("只支持 + - * / // % ** 运算")
        left, right = _eval_ast(node.left), _eval_ast(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > 1000:
                raise ValueError("指数过大（上限 1000），请缩小规模或分步计算")
            if abs(left) > 1e6 and right > 10:
                raise ValueError("幂运算结果可能过大，请缩小规模或分步计算")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ZeroDivisionError("除数不能为 0")
        result = _BINOPS[type(node.op)](left, right)
        if isinstance(result, complex):
            raise ValueError("结果是复数，当前只支持实数运算")
        return result
    if isinstance(node, ast.UnaryOp):
        if type(node.op) not in _UNARY:
            raise ValueError("不支持的一元运算")
        return _UNARY[type(node.op)](_eval_ast(node.operand))
    if isinstance(node, ast.Call):
        if node.keywords:
            raise ValueError("函数调用不支持关键字参数")
        if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS:
            names = ", ".join(sorted(_ALLOWED_FUNCS))
            raise ValueError(f"不支持的函数；可用函数：{names}")
        args = [_eval_ast(a) for a in node.args]
        try:
            return _ALLOWED_FUNCS[node.func.id](*args)
        except TypeError as e:
            raise ValueError(f"函数 {node.func.id} 参数不对：{e}") from e
    if isinstance(node, ast.Name):
        if node.id in _CONSTS:
            return _CONSTS[node.id]
        raise ValueError(f"不支持的名称：{node.id}（可用常数：pi, e）")
    raise ValueError(f"表达式包含不支持的语法：{type(node).__name__}")


def _fmt_number(value: float | int, precision: int) -> str:
    if isinstance(value, int):
        return str(value)
    if value == 0:
        return "0"
    return f"{value:.{precision}g}"


def calculate(expression: str, precision: int = 10) -> dict:
    """安全的数学表达式求值（AST 白名单，不使用 eval）。"""
    t0 = time.perf_counter()
    expression = (expression or "").strip()
    if not expression:
        return _pack(False, _fail(
            "计算器", "expression 不能为空。",
            ["传入数学表达式，例如 expression=\"(1469.65-1400)/1400*100\""],
        ), error_type="exec_error")
    if len(expression) > 300:
        return _pack(False, _fail(
            "计算器", f"表达式过长（{len(expression)} 字符，上限 300）。",
            ["把长表达式拆成几步分别计算"],
        ), error_type="exec_error")
    try:
        precision = max(1, min(int(precision or 10), 15))
    except (TypeError, ValueError):
        precision = 10

    try:
        tree = ast.parse(expression, mode="eval")
        value = _eval_ast(tree)
    except ZeroDivisionError:
        return _pack(False, _fail(
            "计算器", f"表达式非法：除数不能为 0（{expression}）。",
            ["检查分母是否写错或为 0，修正表达式后重试"],
        ), error_type="exec_error", latency_ms=_elapsed_ms(t0))
    except SyntaxError as e:
        return _pack(False, _fail(
            "计算器", f"表达式语法错误：{e.msg}（{expression}）。",
            ["检查括号、运算符是否配对；乘法写 * 而不是 ×"],
        ), error_type="exec_error", latency_ms=_elapsed_ms(t0))
    except (ValueError, OverflowError, TypeError) as e:
        return _pack(False, _fail(
            "计算器", f"表达式非法：{e}（{expression}）。",
            ["检查表达式是否只包含数字、括号、+ - * / // % ** 和工具支持的函数"],
        ), error_type="exec_error", latency_ms=_elapsed_ms(t0))

    if isinstance(value, float) and not math.isfinite(value):
        return _pack(False, _fail(
            "计算器", f"计算结果不是有限数（溢出或未定义）：{expression}。",
            ["缩小数值规模，或分步计算"],
        ), error_type="exec_error", latency_ms=_elapsed_ms(t0))

    formatted = _fmt_number(value, precision)
    content = (f"【计算器】{expression} = {formatted}\n"
               f"说明：按 Python 浮点精度计算并保留最多 {precision} 位有效数字。")
    return _pack(True, content, latency_ms=_elapsed_ms(t0), data={
        "expression": expression, "value": value, "formatted": formatted,
    })


# ---------------------------------------------------------------- get_weather

_WMO_CODES = {
    0: "晴", 1: "大致晴朗", 2: "多云", 3: "阴",
    45: "雾", 48: "霜雾",
    51: "小毛毛雨", 53: "毛毛雨", 55: "大毛毛雨",
    56: "冻毛毛雨", 57: "强冻毛毛雨",
    61: "小雨", 63: "中雨", 65: "大雨",
    66: "冻雨", 67: "强冻雨",
    71: "小雪", 73: "中雪", 75: "大雪", 77: "雪粒",
    80: "小阵雨", 81: "中阵雨", 82: "强阵雨",
    85: "小阵雪", 86: "强阵雪",
    95: "雷暴", 96: "雷暴伴小冰雹", 99: "雷暴伴大冰雹",
}


def _weather_desc(code) -> str:
    try:
        return _WMO_CODES.get(int(code), f"未知天气码({code})")
    except (TypeError, ValueError):
        return "未知"


def get_weather(city: str, days: int = 3) -> dict:
    """查询城市实时天气与未来几天预报（Open-Meteo，无需 API Key）。"""
    t0 = time.perf_counter()
    city = (city or "").strip()
    if not city:
        return _pack(False, _fail(
            "天气", "city 不能为空。",
            ["传入城市名，例如 city=\"北京\" 或 city=\"杭州\""],
        ), error_type="exec_error")
    try:
        days = max(1, min(int(days or 3), 7))
    except (TypeError, ValueError):
        days = 3

    try:
        geo_resp = _http_get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "zh", "format": "json"},
            timeout=10.0,
        )
        geo = geo_resp.json()
        places = geo.get("results") or []
        if not places:
            return _pack(False, _empty(
                "天气", f"城市「{city}」的地理位置",
                ["城市名拼写不对或使用非标准简称", "该地点不在 Open-Meteo 地理库中"],
                ["换更完整的城市名（如「北京市」）或英文名重试",
                 "改用 web_search 搜索该城市天气", "如实告诉用户查不到"],
            ), error_type="empty", latency_ms=_elapsed_ms(t0), data=[])

        place = places[0]
        lat, lon = place.get("latitude"), place.get("longitude")
        name = (place.get("name") or "").strip()
        admin1 = (place.get("admin1") or "").strip()
        country = (place.get("country") or "").strip()
        if admin1 and name and (name in admin1 or admin1 in name):
            region = admin1  # 如 name=北京, admin1=北京市 → 只显示「北京市」
        else:
            region = " ".join(x for x in (name, admin1) if x)
        display = "，".join(x for x in (region or name, country) if x)

        forecast_resp = _http_get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat, "longitude": lon,
                "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "timezone": "auto", "forecast_days": days,
            },
            timeout=10.0,
        )
        fc = forecast_resp.json()
    except _ToolError as e:
        return _pack(False, _fail(
            "天气", f"天气接口失败（{e.error_type}）：{e.message}",
            ["稍后重试一次", "改用 web_search 搜索该城市天气", "仍失败就如实告诉用户查不到，不要编造"],
        ), error_type=e.error_type, latency_ms=_elapsed_ms(t0))
    except (ValueError, KeyError, TypeError) as e:
        return _pack(False, _fail(
            "天气", f"天气接口返回格式异常：{e}",
            ["稍后重试一次", "改用 web_search 搜索该城市天气"],
        ), error_type="exec_error", latency_ms=_elapsed_ms(t0))

    current = fc.get("current") or {}
    daily = fc.get("daily") or {}
    tz = fc.get("timezone") or place.get("timezone") or ""
    if not current.get("temperature_2m") and not daily.get("time"):
        return _pack(False, _fail(
            "天气", "天气接口返回了空数据。",
            ["稍后重试一次", "改用 web_search 搜索该城市天气"],
        ), error_type="empty", latency_ms=_elapsed_ms(t0))

    lines = [f"【天气】{display}（{tz}）"]
    if current:
        observed = str(current.get("time", "")).replace("T", " ")
        lines.append(
            f"当前实况（{observed}）："
            f"气温 {current.get('temperature_2m')}°C，"
            f"体感 {current.get('apparent_temperature')}°C，"
            f"{_weather_desc(current.get('weather_code'))}，"
            f"湿度 {current.get('relative_humidity_2m')}%，"
            f"风速 {current.get('wind_speed_10m')} km/h"
        )
    dates = daily.get("time") or []
    tmax = daily.get("temperature_2m_max") or []
    tmin = daily.get("temperature_2m_min") or []
    codes = daily.get("weather_code") or []
    probs = daily.get("precipitation_probability_max") or []
    if dates:
        lines.append(f"未来 {len(dates)} 天预报：")
        for i, d in enumerate(dates):
            def at(seq, idx, default="?"):
                return seq[idx] if idx < len(seq) and seq[idx] is not None else default
            lines.append(
                f"- {d}：{_weather_desc(at(codes, i))}，"
                f"{at(tmin, i)}~{at(tmax, i)}°C，"
                f"降水概率 {at(probs, i)}%"
            )
    lines.append("来源：Open-Meteo（免费公共天气接口） · 查询时间：" + _now())
    lines.append("注意：天气预报存在不确定性，临近出行请以当地气象台最新发布为准。")

    return _pack(True, "\n".join(lines), latency_ms=_elapsed_ms(t0), data={
        "city": display, "latitude": lat, "longitude": lon, "timezone": tz,
        "current": current, "daily": daily,
    })

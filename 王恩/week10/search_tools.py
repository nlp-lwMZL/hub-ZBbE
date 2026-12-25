"""联网搜索和课件年报搜索。两个工具都返回标题、出处和可供模型阅读的片段。"""

import json
import re
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from ddgs import DDGS
from ddgs.exceptions import DDGSException, TimeoutException


CORPUS = Path(__file__).resolve().parents[2] / "courseware/week10/code/data/cetc"
CHUNKS = CORPUS / "chunks/chunks_target500.json"
COMPANIES = ["太极股份", "海康威视", "国睿科技", "四创电子", "萤石网络"]
YEARS = [2023, 2024, 2025]


def web_search(query: str) -> list[dict]:
    """搜索公开网页，保留有有效地址的结果，并按网址去重。"""
    region = "cn-zh" if re.search(r"[\u4e00-\u9fff]", query) else "us-en"
    # 部分搜索引擎可能暂时限流。首选服务不可用时，换一组引擎再查一次。
    error = "搜索服务未返回结果，请换关键词或检查网络。"
    for backend in ("yahoo", "duckduckgo,startpage"):
        try:
            rows = DDGS(timeout=8).text(query, region=region, backend=backend, max_results=6)
            hits = clean_results(rows)
            if hits:
                return hits
        except TimeoutException:
            error = "联网搜索超时，请稍后重试。"
        except DDGSException:
            continue
    raise RuntimeError(error)


def clean_results(rows: list[dict]) -> list[dict]:
    hits = {}
    for row in rows:
        url = (row.get("href") or "").strip()
        try:
            parsed = urlsplit(url)
        except ValueError:
            continue
        if parsed.scheme not in ("https", "http") or not parsed.hostname or url in hits:
            continue
        title = " ".join((row.get("title") or "").split())
        snippet = " ".join((row.get("body") or "").split())
        if title or snippet:
            hits[url] = {
                "title": title[:150] or parsed.hostname,
                "source": url,
                "snippet": snippet[:500],
            }
        if len(hits) == 4:
            break
    return list(hits.values())


@lru_cache(maxsize=1)
def load_chunks() -> list[dict]:
    with CHUNKS.open(encoding="utf-8") as file:
        return json.load(file)


def search_report(company: str, year: int, keyword: str) -> list[dict]:
    """先过滤公司和年份，再按原文顺序取前三个命中片段。"""
    hits = []
    term = re.compile(r"\s*".join(map(re.escape, "".join(keyword.split()))), re.I)
    for chunk in load_chunks():
        if chunk["company_name"] != company or chunk["year"] != str(year):
            continue
        # 表格抽取后一个词可能跨行或被空格隔开。
        text = chunk["content"]
        match = term.search(text)
        if not match:
            continue
        pages = str(chunk["page_num"])
        if chunk["page_num"] != chunk["page_end"]:
            pages += f'-{chunk["page_end"]}'
        hits.append({
            "title": f"{company} {year} 年年度报告",
            "source": f'{chunk["doc_id"]}.pdf 第 {pages} 页（{chunk["chunk_id"]}）',
            "snippet": text[max(0, match.start() - 250):match.end() + 450],
        })
        if len(hits) == 3:
            break
    return hits


# 函数、用途和参数放在同一个注册表中，用它生成模型看到的工具列表。
TOOLS = {
    "web_search": (
        web_search,
        "联网检索公开网页，查询最新信息或核实事实。返回搜索摘要和原链接。",
        {"query": {"type": "string", "description": "简短的搜索关键词，可包含年份或站点"}},
    ),
    "search_report": (
        search_report,
        "查课件中的本地年报，提供原文片段和页码。每次查一家公司的一年。",
        {
            "company": {"type": "string", "enum": COMPANIES},
            "year": {"type": "integer", "enum": YEARS},
            "keyword": {"type": "string", "description": "年报原文中的一个短语，如营业收入"},
        },
    ),
}


def tool_schemas() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": list(properties),
                    "additionalProperties": False,
                },
            },
        }
        for name, (_, description, properties) in TOOLS.items()
    ]


def dispatch(name: str, arguments: str) -> list[dict]:
    """模型生成的参数仍需在执行前校验。"""
    if name not in TOOLS:
        raise ValueError(f"未知工具 {name}")
    function, _, properties = TOOLS[name]
    try:
        args = json.loads(arguments)
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError("工具参数必须是合法 JSON。") from exc
    if not isinstance(args, dict) or args.keys() != properties.keys():
        raise ValueError(f"参数应为 {', '.join(properties)}")
    for key, spec in properties.items():
        value = args[key]
        if spec["type"] == "string":
            if not isinstance(value, str) or not value.strip() or len(value) > 256:
                raise ValueError(f"{key} 应为 1 到 256 字的非空文本")
            args[key] = value.strip()
        elif type(value) is not int:
            raise ValueError(f"{key} 应为整数")
        if "enum" in spec and args[key] not in spec["enum"]:
            raise ValueError(f'{key} 的可选值为 {spec["enum"]}')
    hits = function(**args)
    if not hits:
        raise RuntimeError("没有匹配结果，请换一个关键词。")
    return hits

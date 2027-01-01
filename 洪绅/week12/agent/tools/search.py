import json
from urllib.parse import urlsplit

import httpx


async def web_search(query: str, *, api_key: str = "") -> str:
    """查询 DeepSeek，筛选并去重有效链接，返回最多五条 JSON 结果或简短的状态说明。"""
    if not api_key:
        return "工具错误 请在 .env 配置 DEEPSEEK_API_KEY 后重新连接"
    if not query.strip():
        return "工具错误 搜索词不能为空"
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            response = await client.post(
                "https://api.deepseek.com/v1/tools/search",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "query": query.strip(),
                    "count": 5,
                },
            )
            response.raise_for_status()
            results = response.json()["results"]
            if not isinstance(results, list):
                return "工具错误 DeepSeek 响应格式异常"
    except httpx.HTTPStatusError as exc:
        return f"工具错误 DeepSeek HTTP {exc.response.status_code}，请检查密钥、额度或查询参数"
    except httpx.TimeoutException:
        return "工具错误 DeepSeek 搜索超时"
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return "工具错误 DeepSeek 网络或响应异常"
    hits = []
    seen = set()
    for row in results:
        if not isinstance(row, dict) or not isinstance(url := row.get("url"), str):
            continue
        try:
            link = urlsplit(url)
            if link.scheme not in ("http", "https") or not link.hostname:
                continue
        except ValueError:
            continue
        if url in seen or len(url) > 500:
            continue
        seen.add(url)
        hits.append(
            {
                "title": str(row.get("title") or link.hostname)[:150],
                "url": url,
                "snippet": str(row.get("summary") or "")[:800],
            }
        )
        if len(hits) == 5:
            break
    return json.dumps(hits, ensure_ascii=False) if hits else "未找到可引用的搜索结果"

"""基金推荐工具实现。

通过 HTTP 调用已部署的基金语义检索 FastAPI 服务的精简端点 /api/search_top，
该端点只返回 CrossEncoder 精排后的 TopK 基金（默认 5 只），响应紧凑、解析简单。

要求：service.app:app 已在 http://127.0.0.1:8000 运行。
"""
from __future__ import annotations

import json
import time
from typing import Any

import requests

DEFAULT_ENDPOINT = "http://127.0.0.1:8000/api/search_top"
DEFAULT_TIMEOUT = 30.0


def run(query: str, endpoint: str = DEFAULT_ENDPOINT, timeout: float = DEFAULT_TIMEOUT) -> dict[str, Any]:
    """执行基金推荐，返回精排 TopK 基金列表。

    Args:
        query: 用户的基金需求描述
        endpoint: FastAPI 服务地址（精简端点 /api/search_top）
        timeout: 请求超时秒数

    Returns:
        {
          "query": str,               # 用户原始查询
          "top_k": int,               # 返回数量
          "corpus_size": int,         # 基金池规模
          "candidates": int,          # 进入 CrossEncoder 精排的候选数
          "results": [                # 精排后的 TopK，按得分从高到低
            {"code", "name", "type", "scale", "company", "score", "label"},
            ...
          ]
        }

    Raises:
        requests.RequestException: 网络/超时错误
        RuntimeError: 服务返回非 2xx
    """
    if not query or not query.strip():
        raise ValueError("query 不能为空")

    t0 = time.time()
    try:
        resp = requests.post(
            endpoint,
            json={"query": query.strip()},
            timeout=timeout,
            headers={"Content-Type": "application/json"},
        )
    except requests.ConnectionError as e:
        raise RuntimeError(
            f"无法连接基金推荐服务 {endpoint}。"
            f"请先启动：conda run -n py312 uvicorn service.app:app --host 127.0.0.1 --port 8000。"
            f"原始错误：{e}"
        ) from e

    if resp.status_code != 200:
        raise RuntimeError(
            f"基金推荐服务返回 HTTP {resp.status_code}：{resp.text[:500]}"
        )

    data = resp.json()
    data["_meta"] = {"elapsed_seconds": round(time.time() - t0, 3)}
    return data


def format_for_agent(result: dict[str, Any]) -> str:
    """把原始 JSON 结果整理成适合 Agent 喂给 LLM 的可读文本。

    只展示精排后的 TopK 结果。
    """
    lines = []
    lines.append(
        f"【基金检索结果】query=\"{result.get('query', '')}\"  "
        f"top={result.get('top_k', 0)}  "
        f"候选={result.get('candidates', 0)}  "
        f"总规模={result.get('corpus_size', 0)}"
    )

    results = result.get("results", [])
    if results:
        lines.append("\n— 精排 TopK —")
        for i, r in enumerate(results, 1):
            lines.append(
                f"  {i}. [{r.get('code','')}] {r.get('name','')}  "
                f"类型={r.get('type','')}  "
                f"规模={r.get('scale','')}  "
                f"基金公司={r.get('company','')}  "
                f"得分={r.get('score','')}"
            )

    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    q = sys.argv[1] if len(sys.argv) > 1 else "低风险债券基金"
    r = run(q)
    print(format_for_agent(r))

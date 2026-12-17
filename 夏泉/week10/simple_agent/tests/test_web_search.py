"""联网搜索工具的单元测试：用固定的 RSS 文本模拟响应，不联网。"""

import unittest
import urllib.error
import urllib.parse
import urllib.request
from unittest import mock

from calculator import WEB_SEARCH, ToolError, build_default_registry, web_search

RSS_TEMPLATE = """<?xml version="1.0" encoding="utf-8"?>
<rss version="2.0"><channel><title>必应：{query}</title>
{items}
</channel></rss>"""

ITEM_TEMPLATE = """<item>
<title>{title}</title>
<link>{link}</link>
<description>{description}</description>
<pubDate>Thu, 17 Dec 2026 07:34:00 GMT</pubDate>
</item>"""


def make_rss(*items: tuple[str, str, str], query: str = "测试") -> bytes:
    body = "\n".join(
        ITEM_TEMPLATE.format(title=title, link=link, description=description)
        for title, link, description in items
    )
    return RSS_TEMPLATE.format(query=query, items=body).encode("utf-8")


class FakeResponse:
    """够用的 urlopen 返回值：支持 with 和 read()。"""

    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def read(self) -> bytes:
        return self.payload

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *exc_info) -> bool:
        return False


def patched_urlopen(payload: bytes = b"", *, side_effect=None):
    kwargs = {"return_value": FakeResponse(payload)} if side_effect is None else {"side_effect": side_effect}
    return mock.patch("calculator.web_search.urllib.request.urlopen", **kwargs)


class WebSearchTest(unittest.TestCase):
    def test_parses_rss_into_results(self) -> None:
        payload = make_rss(
            ("Python 官方教程", "https://example.com/python", "从零开始学习 &lt;b&gt;Python&lt;/b&gt; 入门"),
            ("Python 维基百科", "https://example.com/wiki", "Python 是一种编程语言"),
            ("多余的第三条", "https://example.com/extra", "不应该被返回"),
        )
        with patched_urlopen(payload) as opener:
            result = web_search("Python 教程", max_results=2)

        self.assertEqual(result["query"], "Python 教程")
        self.assertEqual(result["count"], 2)
        self.assertEqual(len(result["results"]), 2)
        self.assertEqual(result["results"][0]["title"], "Python 官方教程")
        self.assertEqual(result["results"][0]["url"], "https://example.com/python")
        self.assertEqual(result["results"][0]["snippet"], "从零开始学习 Python 入门")
        self.assertEqual(result["results"][1]["url"], "https://example.com/wiki")

    def test_request_uses_bing_rss_and_encodes_query(self) -> None:
        with patched_urlopen(make_rss(("标题", "https://example.com", "摘要"))) as opener:
            web_search("Python 教程 & 技巧")

        request = opener.call_args.args[0]
        self.assertIsInstance(request, urllib.request.Request)
        self.assertEqual(request.get_method(), "GET")
        parsed = urllib.parse.urlparse(request.full_url)
        params = urllib.parse.parse_qs(parsed.query)
        self.assertEqual(params["format"], ["rss"])
        self.assertEqual(params["q"], ["Python 教程 & 技巧"])
        self.assertIn("Mozilla", request.get_header("User-agent"))

    def test_max_results_is_clamped(self) -> None:
        payload = make_rss(
            ("一", "https://example.com/1", "1"),
            ("二", "https://example.com/2", "2"),
            ("三", "https://example.com/3", "3"),
        )
        with patched_urlopen(payload):
            self.assertEqual(web_search("x", max_results=0)["count"], 1)
            self.assertEqual(web_search("x", max_results=100)["count"], 3)

    def test_no_results_is_not_an_error(self) -> None:
        with patched_urlopen(make_rss()):
            result = web_search("没有结果的问题")
        self.assertEqual(result, {"query": "没有结果的问题", "count": 0, "results": []})

    def test_empty_query_rejected(self) -> None:
        with self.assertRaises(ToolError):
            web_search("   ")

    def test_non_integer_max_results_rejected(self) -> None:
        with self.assertRaises(ToolError):
            web_search("x", max_results="3")  # type: ignore[arg-type]

    def test_bad_xml_is_reported(self) -> None:
        with patched_urlopen(b"<html><body>"):
            with self.assertRaises(ToolError) as ctx:
                web_search("x")
        self.assertIn("无法解析", str(ctx.exception))

    def test_network_error_is_reported(self) -> None:
        with patched_urlopen(side_effect=urllib.error.URLError("offline")):
            with self.assertRaises(ToolError) as ctx:
                web_search("x")
        self.assertIn("联网搜索失败", str(ctx.exception))
        self.assertIn("offline", str(ctx.exception))

    def test_timeout_is_reported(self) -> None:
        with patched_urlopen(side_effect=TimeoutError("slow")):
            with self.assertRaises(ToolError) as ctx:
                web_search("x")
        self.assertIn("联网搜索失败", str(ctx.exception))

    def test_tool_schema(self) -> None:
        schema = WEB_SEARCH.schema()
        self.assertEqual(schema["type"], "function")
        self.assertEqual(schema["function"]["name"], "web_search")
        self.assertEqual(schema["function"]["parameters"]["required"], ["query"])
        self.assertIn("query", schema["function"]["parameters"]["properties"])

    def test_tool_run_wraps_errors(self) -> None:
        result = WEB_SEARCH.run()
        self.assertFalse(result.ok)
        self.assertIn("缺少必需参数", result.error or "")

    def test_default_registry_exposes_search(self) -> None:
        registry = build_default_registry()
        self.assertIn("web_search", registry)
        self.assertIs(registry.get("web_search"), WEB_SEARCH)


if __name__ == "__main__":
    unittest.main()

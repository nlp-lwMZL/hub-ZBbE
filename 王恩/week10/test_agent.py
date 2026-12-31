"""离线验证工具和多轮调用，不需要 API 密钥。"""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ddgs.exceptions import TimeoutException

from main import run_agent
from search_tools import dispatch, search_report, web_search


ROW = {"title": "Python 文档", "href": "https://docs.python.org/", "body": "文档摘要"}


def response(text="", calls=()):
    message = SimpleNamespace(content=text, tool_calls=calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def call(call_id, query):
    function = SimpleNamespace(name="web_search", arguments=json.dumps({"query": query}))
    return SimpleNamespace(id=call_id, function=function)


class ToolTests(unittest.TestCase):
    @patch("search_tools.DDGS")
    def test_fallback_and_filter(self, ddgs):
        search = ddgs.return_value.text
        search.side_effect = [TimeoutException(), [ROW, ROW, {**ROW, "href": "file:///tmp/x"}]]
        hits = web_search("Python")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["source"], ROW["href"])
        self.assertNotEqual(*(c.kwargs["backend"] for c in search.call_args_list))

    def test_invalid_arguments(self):
        for args in ("{", "[]", '{"query":1}', '{"query":" "}', '{"query":"a","other":1}'):
            with self.subTest(args=args), self.assertRaises(ValueError):
                dispatch("web_search", args)
        with self.assertRaises(ValueError):
            dispatch("unknown", "{}")

    def test_course_report(self):
        hit = search_report("萤石网络", 2024, "营业收入")[0]
        self.assertIn("688475_2024_萤石网络.pdf 第 7 页", hit["source"])
        self.assertIn("5,441,939,939.51", hit["snippet"])


@patch("search_tools.DDGS")
class AgentTests(unittest.TestCase):
    def test_skipped_search(self, ddgs):
        client = Mock()
        client.chat.completions.create.return_value = response("未检索的结论[1]")
        with self.assertRaisesRegex(RuntimeError, "未调用检索工具"):
            run_agent(client, "test", "请联网查询")
        self.assertEqual(client.chat.completions.create.call_count, 2)
        ddgs.assert_not_called()

    def test_multiple_calls_and_citations(self, ddgs):
        ddgs.return_value.text.side_effect = [[ROW], [ROW, {**ROW, "href": "https://python.org/"}]]
        client = Mock()
        create = client.chat.completions.create
        create.side_effect = [
            response(calls=[call("a", "文档"), call("b", "主页")]),
            response("见主页[2]，另有[99]。"),
        ]
        answer = run_agent(client, "test", "查询 Python")
        messages = create.call_args.kwargs["messages"]
        self.assertEqual([msg["tool_call_id"] for msg in messages[-2:]], ["a", "b"])
        hits = json.loads(messages[-1]["content"])["results"]
        self.assertEqual([hit["id"] for hit in hits], [1, 2])
        self.assertIn("[2] Python 文档\nhttps://python.org/", answer)
        self.assertNotIn(ROW["href"], answer)
        self.assertNotIn("[99]", answer)

    def test_web_then_report(self, ddgs):
        ddgs.return_value.text.return_value = [
            {**ROW, "title": "模拟年报公告", "body": "营业收入约 54.42 亿元"}
        ]
        report = SimpleNamespace(
            name="search_report",
            arguments='{"company":"萤石网络","year":2024,"keyword":"营业收入"}',
        )
        client = Mock()
        client.chat.completions.create.side_effect = [
            response(calls=[call("a", "萤石网络 2024 年报")]),
            response(calls=[SimpleNamespace(id="b", function=report)]),
            response("约 54.42 亿元[1][2]。"),
        ]
        answer = run_agent(client, "test", "联网查询并核对年报")
        self.assertIn("[1] 模拟年报公告", answer)
        self.assertIn("[2] 萤石网络 2024 年年度报告", answer)
        self.assertIn("5,441,939,939.51", answer)

    @patch("main.MAX_CALLS", 1)
    def test_budget_and_uncited_fallback(self, ddgs):
        ddgs.return_value.text.return_value = [ROW]
        client = Mock()
        create = client.chat.completions.create
        create.side_effect = [
            response(calls=[call("a", "Python"), call("b", "多余调用")]),
            response("未经标注的结论"),
        ]
        answer = run_agent(client, "test", "查询 Python")
        self.assertEqual(ddgs.return_value.text.call_count, 1)
        self.assertNotIn("tools", create.call_args.kwargs)
        self.assertIn("文档摘要", answer)
        self.assertNotIn("未经标注的结论", answer)

    def test_no_results(self, ddgs):
        ddgs.return_value.text.return_value = []
        client = Mock()
        client.chat.completions.create.side_effect = [
            response(calls=[call("a", "Python")]), response("无依据的答案[1]")
        ]
        with self.assertRaisesRegex(RuntimeError, "无法核实"):
            run_agent(client, "test", "查询 Python")


if __name__ == "__main__":
    unittest.main()

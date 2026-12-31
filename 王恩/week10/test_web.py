"""Web 事件流的离线测试。"""

import json
import unittest
from unittest.mock import patch

from test_agent import ROW, call, response
from web import ChatRequest, stream


class WebTests(unittest.TestCase):
    @patch("search_tools.DDGS")
    def test_progress_before_search(self, ddgs):
        ddgs.return_value.text.return_value = [ROW]
        events = map(json.loads, stream(ChatRequest(mode="web", question="Python")))
        self.assertEqual(next(events)["type"], "tool_start")
        ddgs.assert_not_called()
        self.assertEqual(next(events)["hits"][0]["source"], ROW["href"])
        self.assertEqual(next(events)["count"], 1)

    def test_no_match(self):
        request = ChatRequest(mode="report", question="不存在的年报检索词", year=2024, company="萤石网络")
        start, end, final = map(json.loads, stream(request))
        self.assertEqual(start["name"], "search_report")
        self.assertIn("没有匹配结果", end["error"])
        self.assertEqual(final["count"], 0)

    @patch("web.api_key", return_value=None)
    def test_no_key(self, _):
        event, = map(json.loads, stream(ChatRequest(mode="agent", question="查资料")))
        self.assertEqual(event["type"], "error")

    @patch("web.api_key", return_value="test")
    @patch("web.model_client")
    @patch("search_tools.DDGS")
    def test_agent_history_and_citations(self, ddgs, model_client, _):
        ddgs.return_value.text.return_value = [ROW]
        create = model_client.return_value.__enter__.return_value.chat.completions.create
        create.side_effect = [response(calls=[call("a", "Python")]), response("见文档[1]。")]
        request = ChatRequest(mode="agent", question="文档呢？",
                              history=[{"question": "什么语言？", "answer": "Python"}])
        start, end, final = map(json.loads, stream(request))
        messages = create.call_args.kwargs["messages"]
        self.assertEqual([msg["content"] for msg in messages[1:4]], ["什么语言？", "Python", "文档呢？"])
        self.assertEqual(start["name"], "web_search")
        self.assertEqual(end["hits"][0]["id"], 1)
        self.assertEqual(final["answer"], "见文档[1]。")


if __name__ == "__main__":
    unittest.main()

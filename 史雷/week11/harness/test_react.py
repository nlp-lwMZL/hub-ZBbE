"""
ReAct 循环的离线自测：假 Provider + 假模型，不联网。

为什么循环也要有离线测试：
  这一讲改的是「每轮怎么拼 messages」。拼错了不是逻辑错，是**请求 400**——
  而且是跑到一半才 400（前面几步都正常）。这种错在课堂演示里最要命，
  所以要用断言把消息序列的形状钉住：
    · assistant 带 tool_calls；
    · tool 带 tool_call_id；
    · 压缩之后这两个字段不能丢。

用法：
  python -m harness.test_react
"""

import asyncio
from types import SimpleNamespace

import harness.react as R
from harness.context import ContextManager, Turn

ok = 0
fail = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global ok, fail
    if cond:
        ok += 1
        print(f"  ✓ {name}")
    else:
        fail += 1
        print(f"  ✗ {name}  {detail}")


class FakeProvider:
    name = "fake"

    def __init__(self, results):
        self.results = results
        self.calls = []

    def openai_tools(self):
        return [{"type": "function",
                 "function": {"name": "search_report", "description": "检索年报",
                              "parameters": {"type": "object", "properties": {}}}}]

    async def call(self, tool_name, args):
        self.calls.append((tool_name, args))
        return self.results.pop(0)


def tool_call(cid: str, name: str, args: str):
    return SimpleNamespace(id=cid, type="function",
                           function=SimpleNamespace(name=name, arguments=args))


def make_chat(script):
    """按顺序返回预设的 assistant 消息，并把每次请求的 messages 存下来。"""
    seen = []

    def _chat(messages, tools=None, **kw):
        seen.append(messages)
        item = script.pop(0)
        return item["msg"], {"prompt": 1000, "completion": 100}

    return _chat, seen


def main() -> int:
    real_chat = R.llm_client.chat

    print("[1] 两轮：先调工具，再收尾")
    provider = FakeProvider([{"ok": True, "content": "萤石网络 2024 年营业收入 5,441,939,939.51 元", "latency_ms": 12}])
    script = [
        {"msg": SimpleNamespace(content="", tool_calls=[tool_call("c1", "search_report",
                                                                  '{"company":"萤石网络"}')])},
        {"msg": SimpleNamespace(content="萤石网络 2024 年营业收入为 54.42 亿元。", tool_calls=None)},
    ]
    chat, seen = make_chat(script)
    R.llm_client.chat = chat
    try:
        events = []
        traj = asyncio.run(R.run_agent("萤石网络 2024 年营业收入是多少", provider, emit=events.append))
    finally:
        R.llm_client.chat = real_chat

    check("拿到最终答案", "54.42" in traj.final_answer)
    check("记了 1 步", traj.step_count == 1, str(traj.step_count))
    check("工具真的被调用", provider.calls == [("search_report", {"company": "萤石网络"})])
    kinds = [e["type"] for e in events]
    check("推了 start / context / step / final", all(k in kinds for k in ("start", "context", "step", "final")), str(kinds))
    second = seen[1]
    check("第二轮里 assistant 带 tool_calls", any(m.get("tool_calls") for m in second))
    check("第二轮里 tool 带 tool_call_id", any(m.get("tool_call_id") == "c1" for m in second))
    check("账本落了盘", traj.ledger.get("total", 0) > 0, str(traj.ledger))
    check("最终回答进入了历史（下一轮组装时模型才看得到自己答过什么）",
          traj.raw_turns[-1].role == "assistant" and traj.raw_turns[-1].content == traj.final_answer,
          str([(t.role, t.content[:12]) for t in traj.raw_turns]))
    check("落盘用的精简版历史里也有最终回答", traj.turns[-1]["content"] == traj.final_answer)

    print("[2] 小预算触发压缩，压缩后消息序列仍然合法")
    long_result = "数" * 30_000
    provider2 = FakeProvider([{"ok": True, "content": long_result, "latency_ms": 5}])
    script2 = [
        {"msg": SimpleNamespace(content="", tool_calls=[tool_call("c2", "read_report_section", "{}")])},
        {"msg": SimpleNamespace(content="看完了。", tool_calls=None)},
    ]
    chat2, seen2 = make_chat(script2)
    R.llm_client.chat = chat2
    try:
        cm = ContextManager(budget=20_000, reserve=0, threshold=0.5,
                            strategy="externalize", keep_recent=4)
        traj2 = asyncio.run(R.run_agent("查一下", provider2, context=cm))
    finally:
        R.llm_client.chat = real_chat

    check("发生过压缩", bool(traj2.ledger.get("compacted")), str(traj2.ledger.get("actions")))
    last = seen2[-1]
    check("压缩后仍有 tool_call_id",
          any(m.get("tool_call_id") == "c2" for m in last), str([m.get("role") for m in last]))
    check("工具结果被外置成句柄",
          any("[已外置" in m.get("content", "") for m in last))
    check("压缩后第一条不是 tool（没有孤儿工具结果）",
          [m["role"] for m in last if m["role"] != "system"][0] != "tool",
          str([m.get("role") for m in last]))

    print("[3] 带历史：先放历史，再接本轮问题")
    provider3 = FakeProvider([])
    script3 = [{"msg": SimpleNamespace(content="它在跟踪池里。", tool_calls=None)}]
    chat3, seen3 = make_chat(script3)
    R.llm_client.chat = chat3
    try:
        from harness.context import Turn
        hist = [Turn("user", "我主要看太极股份"), Turn("assistant", "好的")]
        traj3 = asyncio.run(R.run_agent("它的控股股东是谁", provider3, history=hist))
    finally:
        R.llm_client.chat = real_chat

    msgs = seen3[0]
    check("第一条是 system", msgs[0]["role"] == "system")
    check("历史两条都在", [m["content"] for m in msgs[1:3]] == ["我主要看太极股份", "好的"],
          str([m["content"] for m in msgs[1:4]]))
    check("本轮问题在最后", msgs[-1]["content"] == "它的控股股东是谁")
    check("没调工具也能收尾", traj3.final_answer.startswith("它在跟踪池"))

    print("[4] 接着上一轮继续问：上一轮的最终回答要在历史里")
    provider4 = FakeProvider([{"ok": True, "content": "【年报章节】内容", "latency_ms": 3}])
    script4 = [
        {"msg": SimpleNamespace(content="", tool_calls=[tool_call("c3", "read_report_section", "{}")])},
        {"msg": SimpleNamespace(content="第一条主线是信创。", tool_calls=None)},
        {"msg": SimpleNamespace(content="第二条主线是数据要素。", tool_calls=None)},
    ]
    chat4, seen4 = make_chat(script4)
    R.llm_client.chat = chat4
    try:
        first = asyncio.run(R.run_agent("提炼两条主线", provider4))
        second = asyncio.run(R.run_agent("再补一条", provider4, history=first.raw_turns))
    finally:
        R.llm_client.chat = real_chat
    req = seen4[2]                       # 第二轮的第一次请求
    contents = [m["content"] for m in req]
    check("历史里有上一轮的最终回答", "第一条主线是信创。" in contents, str([c[:10] for c in contents]))
    check("最终回答排在本轮问题之前",
          contents.index("第一条主线是信创。") < contents.index("再补一条"))
    check("历史里的 tool 消息仍带 tool_call_id",
          any(m.get("tool_call_id") == "c3" for m in req))

    print("[5] 模型调用出错：已经产生的消息不丢，调用方可以把它们写进会话记录")
    provider5 = FakeProvider([{"ok": True, "content": "【年报章节】一部分内容", "latency_ms": 2}])
    calls5 = {"n": 0}

    def flaky(messages, tools=None, **kw):
        # 第一次调用正常返回一个工具调用；第二次（工具结果回填之后）模型接口超时
        calls5["n"] += 1
        if calls5["n"] == 1:
            return (SimpleNamespace(content="", tool_calls=[tool_call("c4", "read_report_section", "{}")]),
                    {"prompt": 100, "completion": 10})
        raise RuntimeError("上游超时")

    R.llm_client.chat = flaky
    caught = None
    try:
        asyncio.run(R.run_agent("读一节", provider5))
    except RuntimeError as e:
        caught = e
    finally:
        R.llm_client.chat = real_chat
    partial = getattr(caught, "partial_turns", None)
    check("错误被原样抛出", caught is not None and "上游超时" in str(caught))
    check("异常上带着到目前为止的消息", partial is not None and
          [t.role for t in partial] == ["user", "assistant", "tool"], str([t.role for t in partial or []]))

    print(f"\n结果：{ok} 通过 / {fail} 失败")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())

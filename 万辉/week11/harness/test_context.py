"""
上下文管理的离线自测：不调模型、不联网。

用「1 字符 = 1 token」的假计数器，把五种策略的账算清楚。
历史的形状照着真实循环来：用户问题 → 一次调用（assistant 带 tool_calls）→ 它的若干条 tool 结果 → 最终回答。
早先的自测里工具结果前面没有对应的调用消息，形状本身就不合法，
所以一直没测出「压缩后 tool 消息找不到调用方」的问题——这一版把形状钉住。

验的是六件事：
  1. none 会把窗口撑爆，且账本如实报告（对照组必须准）；
  2. 压缩之后消息序列仍然合法：一次调用和它的结果同进同退，用户原话一条不少；
  3. window 与 truncate 的结果不一样（只留最近几个单元 vs 装得下就留），
     这两个策略最容易被讲成一回事；
  4. summary 真的调用了摘要器；没给摘要器时退化成截断，不静默；
  5. externalize 先外置模型已经读过的结果，刚返回的排在最后；句柄稳定、能取回；
  6. 录制轨迹那种「没有 tool_calls 字段」的历史，规则同样成立（否则重放的账和真实运行对不上）。

用法：
  python -m harness.test_context
"""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.context import ContextManager, ResultStore, TokenCounter, Turn  # noqa: E402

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


class CharCounter(TokenCounter):
    """1 字符 = 1 token，便于用字符串长度精确控制账本。"""

    def __init__(self):
        super().__init__(tokenizer=None)

    def count(self, text: str) -> int:
        return len(text or "")

    def count_json(self, obj) -> int:
        return len(json.dumps(obj, ensure_ascii=False))


def question(text: str) -> Turn:
    return Turn("user", text)


def call_group(cid: str, sizes: list[int], with_calls: bool = True) -> list[Turn]:
    """一次工具调用：一条 assistant（带 tool_calls）+ 若干条 tool 结果。每条结果的内容互不相同。"""
    head = Turn("assistant", f"我来读{cid}。")
    if with_calls:
        head.tool_calls = [{"id": f"{cid}-{i}", "type": "function",
                            "function": {"name": "read_report_section", "arguments": "{}"}}
                           for i in range(len(sizes))]
    group = [head]
    for i, n in enumerate(sizes):
        group.append(Turn("tool", f"{cid}第{i}家" + "数" * n, kind="tool_result",
                          tool_name="read_report_section",
                          tool_call_id=f"{cid}-{i}" if with_calls else ""))
    return group


def two_turns(with_calls: bool = True, each: int = 7000) -> list[Turn]:
    """文档里那组演示的形状：两轮提问，每轮五次整节通读，中间有一条最终回答。"""
    return (
        [question("把五家年报的管理层讨论各读一遍")]
        + call_group("a", [each] * 5, with_calls)
        + [Turn("assistant", "答" * 150)]
        + [question("再把五家的重要事项各读一遍")]
        + call_group("b", [each] * 5, with_calls)
    )


def problems(messages: list[dict]) -> list[str]:
    """按接口的校验规则检查消息序列；返回不合法的地方。

    能拿到 id 时按 id 核对「结果对得上调用」；录制轨迹那种没有 id 的形状，只能按角色顺序核对：
    tool 消息的前一条必须是 assistant 或 tool。
    """
    out = []
    body = [m for m in messages if m["role"] != "system"]
    if not body:
        out.append("除 system 外没有任何消息")
    else:
        if body[0]["role"] == "tool":
            out.append("第一条就是 tool：没有发起它的 assistant")
        if not any(m["role"] == "user" for m in body):
            out.append("没有 user 消息：问题被丢了")
    open_ids = set()
    prev = None
    for m in body:
        if m["role"] == "assistant":
            open_ids = {tc.get("id") for tc in m.get("tool_calls", [])}
        elif m["role"] == "tool":
            if m.get("tool_call_id") and m.get("tool_call_id") not in open_ids:
                out.append(f"tool(id={m.get('tool_call_id')}) 找不到调用方")
            elif not m.get("tool_call_id") and prev not in ("assistant", "tool"):
                out.append("tool 前面不是发起它的 assistant")
        elif m["role"] == "user":
            open_ids = set()
        prev = m["role"]
    return out


SHORT = {"system": "S", "user": "U", "assistant": "A", "tool": "T"}
SYSTEM = "你是投研助手" * 20          # 120 字
TOOLS = [{"type": "function", "function": {"name": "read_report_section", "description": "读一节" * 60}}]
LIMIT = 64_000 * 0.8                   # reserve=0 时的压缩起点


def roles(messages):
    return "".join(SHORT[m["role"]] for m in messages)


def main() -> int:
    hist = two_turns()
    raw = sum(len(t.content) for t in hist)
    print(f"历史：{len(hist)} 条 / {raw} 字符（两轮，各五次通读）")

    print("\n[0] 压缩起点的算法")
    cm0 = ContextManager(budget=64_000, counter=CharCounter())
    check("默认 64k 预算下，压缩起点 = (64000 - 4000) × 0.8 = 48,000", cm0.trigger == 48_000, str(cm0.trigger))

    print("\n[1] 基线：不压缩，账本如实报告超预算")
    cm = ContextManager(budget=64_000, reserve=0, counter=CharCounter(), strategy="none")
    msgs, led = cm.build(system=SYSTEM, tools=TOOLS, history=hist)
    check("消息数与历史一致", len(msgs) == len(hist) + 1, f"{len(msgs)}")
    check("账本 total = 固定 + 历史",
          led.total == 120 + len(json.dumps(TOOLS, ensure_ascii=False)) + raw, f"total={led.total}")
    check("超过了压缩起点", led.total > LIMIT)
    check("没有发生压缩", led.compacted is False)
    check("原始序列本身合法", not problems(msgs), str(problems(msgs)))

    print("\n[2] 滑动窗口：只留最近几个单元，用户原话全部保留")
    cm_w = ContextManager(budget=64_000, reserve=0, counter=CharCounter(), strategy="window")
    msgs_w, led_w = cm_w.build(system=SYSTEM, tools=TOOLS, history=hist)
    act_w = led_w.actions[0] if led_w.actions else {}
    check("压后总量在压缩起点内", led_w.total <= LIMIT, f"{led_w.total}")
    check("两个问题都还在", sum(1 for m in msgs_w if m["role"] == "user") == 2, roles(msgs_w))
    check("最早那一组调用被整个拿掉", act_w.get("turns_dropped") == 6, str(act_w))
    check("最近一组的五条结果完整保留", sum(1 for m in msgs_w if m["role"] == "tool") == 5, roles(msgs_w))
    check("压缩后的序列合法", not problems(msgs_w), str(problems(msgs_w)))

    print("\n[3] 硬截断：从最早开始拿，够停就停，所以比窗口留得多")
    # 一次提问，模型分 6 轮各读了一节（每节约 9,000 字符）
    many = [question("把六家年报各读一节")]
    for k in "abcdef":
        many += call_group(k, [9_000])
    cm_t = ContextManager(budget=64_000, reserve=0, counter=CharCounter(), strategy="truncate")
    msgs_t, led_t = cm_t.build(system=SYSTEM, tools=TOOLS, history=many)
    cm_w2 = ContextManager(budget=64_000, reserve=0, counter=CharCounter(), strategy="window")
    msgs_w2, led_w2 = cm_w2.build(system=SYSTEM, tools=TOOLS, history=many)
    check("压后总量在压缩起点内", led_t.total <= LIMIT, f"{led_t.total}")
    check("截断丢得比窗口少", led_t.actions[0]["turns_dropped"] < led_w2.actions[0]["turns_dropped"],
          f"窗口丢 {led_w2.actions[0]['turns_dropped']} / 截断丢 {led_t.actions[0]['turns_dropped']}")
    check("窗口只留最近 3 轮调用", sum(1 for m in msgs_w2 if m["role"] == "tool") == 3, roles(msgs_w2))
    check("截断能留 5 轮调用", sum(1 for m in msgs_t if m["role"] == "tool") == 5, roles(msgs_t))
    check("用户问题还在", sum(1 for m in msgs_t if m["role"] == "user") == 1, roles(msgs_t))
    check("压缩后的序列合法", not problems(msgs_t), str(problems(msgs_t)))
    check("窗口压缩后的序列合法", not problems(msgs_w2), str(problems(msgs_w2)))

    print("\n[4] 摘要：真的调了摘要器，结果是「摘要 + 最近几个单元」，用户原话保留")
    calls = {"n": 0, "text": ""}

    def fake_summary(text: str) -> str:
        calls["n"] += 1
        calls["text"] = text
        return "用户读完了五家年报的管理层讨论。" * 2

    cm_s = ContextManager(budget=64_000, reserve=0, counter=CharCounter(),
                          strategy="summary", summarizer=fake_summary)
    msgs_s, led_s = cm_s.build(system=SYSTEM, tools=TOOLS, history=hist)
    check("摘要器被调用 1 次", calls["n"] == 1, str(calls))
    check("摘要的输入是被拿掉的那一组", "a第0家" in calls["text"] and "b第0家" not in calls["text"])
    check("第一条历史是摘要", msgs_s[1]["content"].startswith("【前情摘要】"), msgs_s[1]["content"][:20])
    check("压后总量在压缩起点内", led_s.total <= LIMIT, f"{led_s.total}")
    check("两个问题都还在", sum(1 for m in msgs_s if m["role"] == "user") == 2, roles(msgs_s))
    check("账本记了「生成了摘要」", led_s.actions[0]["summarized"] is True, str(led_s.actions[0]))
    check("压缩后的序列合法", not problems(msgs_s), str(problems(msgs_s)))

    print("\n[5] 摘要器缺失时退化成截断（不静默返回全量）")
    cm_s2 = ContextManager(budget=64_000, reserve=0, counter=CharCounter(), strategy="summary")
    msgs_s2, led_s2 = cm_s2.build(system=SYSTEM, tools=TOOLS, history=hist)
    check("仍然压到了起点内", led_s2.total <= LIMIT, f"{led_s2.total}")
    check("账本标了 compacted", led_s2.compacted is True)
    check("没有摘要，但也没有留下不合法的序列", not problems(msgs_s2), str(problems(msgs_s2)))

    print("\n[6] 外置：从最早的开始换，装得下就停；刚返回的留给模型看")
    store = ResultStore()
    cm_e = ContextManager(budget=64_000, reserve=0, counter=CharCounter(),
                          strategy="externalize", results=store)
    msgs_e, led_e = cm_e.build(system=SYSTEM, tools=TOOLS, history=hist)
    act_e = led_e.actions[0]
    handles = [m for m in msgs_e if "[已外置" in m["content"]]
    check("压后总量在压缩起点内", led_e.total <= LIMIT, f"{led_e.total}")
    # 这条历史要腾出约 1.9 万 tokens 才能回到压缩起点之内，每条约 7,000：换最早的三条就够了
    check("外置的是第一轮里最早的几条（模型已经读过的）",
          act_e["externalized"] == 3 and all("a第" in h["content"][:80] for h in handles),
          str(act_e))
    check("被换成句柄的条数与账本一致", len(handles) == act_e["externalized"], f"{len(handles)} / {act_e}")
    check("装得下就停：第一轮最近读过的两条仍是原文",
          sum(1 for m in msgs_e if m["role"] == "tool" and m["content"].startswith("a第")) == 2,
          roles(msgs_e))
    check("第二轮刚返回的五条仍是原文",
          sum(1 for m in msgs_e if m["role"] == "tool" and m["content"].startswith("b第")) == 5,
          roles(msgs_e) + " " + str(act_e))
    check("没有丢掉任何消息", act_e["turns_dropped"] == 0, str(act_e))
    check("句柄里写了怎么取回", all("recall_result" in m["content"] for m in handles))
    check("用户原话一条没少", sum(1 for m in msgs_e if m["role"] == "user") == 2)
    check("按句柄能取回原文", store.get("r001") is not None and "a第0家" in store.get("r001")["content"])
    check("压缩后的序列合法", not problems(msgs_e), str(problems(msgs_e)))

    print("\n[7] 外置：刚返回的结果只在超过硬预算时才换成句柄")
    alone = [question("读一节")] + call_group("x", [60_000])          # 超过压缩起点，没超过硬预算
    cm_e2 = ContextManager(budget=64_000, reserve=0, counter=CharCounter(),
                           strategy="externalize", results=ResultStore())
    msgs_e2, led_e2 = cm_e2.build(system=SYSTEM, tools=TOOLS, history=alone)
    check("没超过硬预算：刚返回的结果原样保留",
          not any("[已外置" in m["content"] for m in msgs_e2) and any(m.get("tool_call_id") == "x-0" for m in msgs_e2),
          roles(msgs_e2))
    check("这时不算发生过压缩", led_e2.compacted is False, str(led_e2.actions))
    alone = [question("读一节")] + call_group("x", [70_000])          # 连硬预算都超了
    cm_e2b = ContextManager(budget=64_000, reserve=0, counter=CharCounter(),
                            strategy="externalize", results=ResultStore())
    msgs_e2b, led_e2b = cm_e2b.build(system=SYSTEM, tools=TOOLS, history=alone)
    check("超过硬预算：刚返回的结果也被换成了句柄",
          any("[已外置" in m["content"] for m in msgs_e2b), roles(msgs_e2b))
    check("换成的句柄仍然带着 tool_call_id", any(m.get("tool_call_id") == "x-0" for m in msgs_e2b))
    check("用户问题还在", any(m["role"] == "user" for m in msgs_e2b))

    print("\n[8] 同一份原文每轮拿到同一个句柄")
    store2 = ResultStore()
    cm_e3 = ContextManager(budget=64_000, reserve=0, counter=CharCounter(),
                           strategy="externalize", results=store2)
    _, _ = cm_e3.build(system=SYSTEM, tools=TOOLS, history=hist)
    first = [h for h in store2._data]
    msgs_e4, _ = cm_e3.build(system=SYSTEM, tools=TOOLS, history=hist)
    n_first = len(store2)
    check("第一次组装外置了三条", n_first == 3, f"{n_first}")
    check("第二次组装没有新增句柄", len(store2) == n_first, f"{len(store2)} / 第一次 {n_first}")
    check("两次组装给出的句柄相同", sorted(first) == sorted(m["content"].split("]")[0][5:] for m in msgs_e4 if "[已外置" in m["content"]))

    print("\n[9] 小预算：拿掉所有能拿的之后，至少要把问题留给模型")
    small = [question("读一节")] + call_group("y", [7000])
    for strat in ("window", "truncate"):
        cm_small = ContextManager(budget=8_000, counter=CharCounter(), strategy=strat)
        msgs_small, led_small = cm_small.build(system=SYSTEM, tools=TOOLS, history=small)
        check(f"{strat}：8k 预算下用户问题还在", any(m["role"] == "user" for m in msgs_small), roles(msgs_small))
        check(f"{strat}：没有留下不合法的序列", not problems(msgs_small), str(problems(msgs_small)))

    print("\n[10] 录制轨迹的形状（没有 tool_calls 字段）规则同样成立")
    for strat in ("window", "truncate", "summary", "externalize"):
        cm_r = ContextManager(budget=64_000, reserve=0, counter=CharCounter(), strategy=strat,
                              results=ResultStore(), summarizer=fake_summary)
        msgs_r, led_r = cm_r.build(system=SYSTEM, tools=TOOLS, history=two_turns(with_calls=False))
        check(f"{strat}：压缩后的序列合法", not problems(msgs_r), str(problems(msgs_r)))
        check(f"{strat}：两个问题都还在", sum(1 for m in msgs_r if m["role"] == "user") == 2, roles(msgs_r))

    print("\n[11] 刚返回的一批结果超过了压缩起点、但没超过硬预算：先不拿")
    batch = [question("三节各读一遍")] + call_group("p", [8_000] * 3)      # 约 2.4 万，起点 2.24 万，硬预算 2.8 万
    for strat in ("window", "truncate", "summary"):
        cm_b = ContextManager(budget=32_000, counter=CharCounter(), strategy=strat,
                              summarizer=fake_summary, results=ResultStore())
        msgs_b, led_b = cm_b.build(system=SYSTEM, tools=TOOLS, history=batch)
        check(f"{strat}：三条结果都还在（模型这一轮能读到）",
              sum(1 for m in msgs_b if m["role"] == "tool") == 3 and not led_b.compacted, roles(msgs_b))
    batch = [question("四节各读一遍")] + call_group("q", [8_000] * 4)      # 约 3.2 万，超过硬预算
    cm_b = ContextManager(budget=32_000, counter=CharCounter(), strategy="window")
    msgs_b, led_b = cm_b.build(system=SYSTEM, tools=TOOLS, history=batch)
    check("超过硬预算：这一批还是会被拿掉，但问题留着",
          not any(m["role"] == "tool" for m in msgs_b) and any(m["role"] == "user" for m in msgs_b), roles(msgs_b))
    check("拿掉之后序列合法", not problems(msgs_b), str(problems(msgs_b)))

    print(f"\n结果：{ok} 通过 / {fail} 失败")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())

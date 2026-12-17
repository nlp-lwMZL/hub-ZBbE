# -*- coding: utf-8 -*-
"""
离线自检：不联网、不调真实 LLM，验证两个工具和 Agent 循环都接对了。

分两部分：

  A. 直接调用工具 —— 绕过模型，确认工具的输入输出、错误兜底都符合约定。
     工具写错了，模型再聪明也没用，所以先单独测工具。

  B. 脚本化假模型跑真循环 —— 把 common.llm_client.chat 换成一个
     「按剧本返回工具调用」的假模型，驱动真正的 harness/react.run_agent。
     这样没有 API Key、没有网络，也能看到完整的
     「模型决策 → 工具执行 → 观察回填 → 再决策 → 收尾」轨迹。

运行（在本目录，与 main.py 同级）：
    python offline_selfcheck.py
全部通过时退出码为 0，任何一项失败退出码为 1。
"""

import asyncio
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import llm_client          # noqa: E402
from harness.react import run_agent    # noqa: E402
from modes.function_call.runner import FunctionCallProvider  # noqa: E402
from tools import registry             # noqa: E402

FAILS: list[str] = []


def check(cond: bool, name: str, detail: str = "") -> None:
    """记录一项检查；失败不中断，最后统一汇总。"""
    if cond:
        print(f"  [PASS] {name}")
    else:
        print(f"  [FAIL] {name}  {detail}")
        FAILS.append(f"{name} {detail}".strip())


# ──────────────────────────────────────────────────────────────── A. 直接调用
def check_tools_directly() -> None:
    print("\n== A. 工具直接调用 ==")

    lang = registry.dispatch("detect_language", {"text": "El Banco Central elevó las tasas de interés."})
    check(lang["ok"] and lang["data"]["lang"] == "es", "detect_language 西语 → es",
          f"got={lang['data']} content={lang['content'][:80]}")
    check("置信度" in lang["content"] and "只支持" in lang["content"],
          "detect_language 消息带置信度与能力边界")

    ja = registry.dispatch("detect_language", {"text": "茅台の株価はいくらですか？"})
    check(ja["ok"] and ja["data"]["lang"] == "ja", "detect_language 日语 → ja", f"got={ja['data']}")

    zh = registry.dispatch("detect_language", {"text": "贵州茅台今天的股价是多少？"})
    check(zh["ok"] and zh["data"]["lang"] == "zh", "detect_language 中文 → zh", f"got={zh['data']}")

    short = registry.dispatch("detect_language", {"text": "好"})
    check(not short["ok"] and "参数错误" in short["content"],
          "detect_language 过短文本 → 参数错误（不瞎猜）", short["content"][:80])

    no_letter = registry.dispatch("detect_language", {"text": "123 456 789"})
    check(not no_letter["ok"] and "参数错误" in no_letter["content"],
          "detect_language 无字母 → 参数错误", no_letter["content"][:80])

    calc = registry.dispatch("calculate", {"expression": "1478.93*300*(1+0.005)"})
    check(calc["ok"] and abs(calc["data"]["value"] - 445897.395) < 1e-6,
          "calculate 乘法+百分比", f"got={calc['data']}")

    rnd = registry.dispatch("calculate", {"expression": "round(17.3/100*1480, 2)"})
    check(rnd["ok"] and abs(rnd["data"]["value"] - 256.04) < 1e-9,
          "calculate round() 保留两位", f"got={rnd['data']}")

    div0 = registry.dispatch("calculate", {"expression": "1/0"})
    check(not div0["ok"] and "除数为 0" in div0["content"],
          "calculate 除零 → 结构化报错", div0["content"][:80])

    # 安全边界：模型生成的参数不可信，绝不能落进 eval()
    inject = registry.dispatch("calculate", {"expression": "__import__('os').system('echo hacked')"})
    check(not inject["ok"] and "只支持调用" in inject["content"],
          "calculate 拒绝 __import__ 注入", inject["content"][:80])

    huge = registry.dispatch("calculate", {"expression": "9**9**9"})
    check(not huge["ok"] and "指数过大" in huge["content"],
          "calculate 拒绝指数爆炸", huge["content"][:80])

    bad = registry.dispatch("calculate", {"expression": "a + b"})
    check(not bad["ok"] and "不支持" in bad["content"],
          "calculate 拒绝变量名", bad["content"][:80])

    names = registry.TOOL_NAMES
    check("detect_language" in names and "calculate" in names,
          "两个新工具都进了 TOOL_NAMES", f"names={names}")
    check(len(names) == 2, "最小版只有两个工具（合回完整项目才和原工具并列）", f"n={len(names)}")

    spec = registry.get_specs(["calculate"])[0]["function"]
    check(spec["parameters"]["required"] == ["expression"] and
          spec["parameters"]["properties"]["expression"]["type"] == "string",
          "calculate 的 schema 参数类型正确")


# ──────────────────────────────────────────────────────────────── B. 假模型跑真循环
class FakeModel:
    """
    按剧本返回消息的假模型。

    剧本每一步是：
      {"tool": 工具名, "args": dict 或 callable(messages)}  → 返回一次工具调用
      {"final": "答案"}                                      → 返回最终回答（结束循环）

    callable 形式用来演示「第二步要看第一步的观察再决定参数」——
    这正是多步 Agent 与单次函数调用的区别。
    """

    def __init__(self, script: list[dict]):
        self.script = list(script)
        self.calls = 0

    def __call__(self, messages, tools=None, temperature=0.0):
        self.calls += 1
        step = self.script.pop(0)
        if "tool" in step:
            args = step["args"](messages) if callable(step["args"]) else step["args"]
            call = SimpleNamespace(
                id=f"call_{self.calls}",
                type="function",
                function=SimpleNamespace(
                    name=step["tool"],
                    arguments=json.dumps(args, ensure_ascii=False),
                ),
            )
            msg = SimpleNamespace(content="", tool_calls=[call])
        else:
            msg = SimpleNamespace(content=step["final"], tool_calls=None)
        return msg, {"prompt": 120, "completion": 30}


def _emit(event: dict) -> None:
    if event.get("type") == "tool_start":
        print(f"    → 第 {event['step']} 步调用 {event['tool']}  {event['args']}")
    elif event.get("type") == "step":
        s = event["step"]
        body = " | ".join(s["observation"].splitlines())
        print(f"      [{('OK' if s['ok'] else 'ERR')}] {body[:70]}")
    elif event.get("type") == "final":
        t = event["trajectory"]
        print(f"      最终答案：{t['final_answer'][:60]}（{t['step_count']} 步）")


def run_script(question: str, script: list[dict]):
    fake = FakeModel(script)
    original = llm_client.chat
    llm_client.chat = fake            # 只替换模型调用，循环 / provider / dispatch 全是真的
    try:
        return asyncio.run(run_agent(question, FunctionCallProvider(), max_steps=6, emit=_emit))
    finally:
        llm_client.chat = original


def _confidence_from_observation(messages) -> float:
    """从上一个工具结果里抓置信度 —— 模拟模型「看观察再决定参数」。"""
    observation = messages[-1]["content"]
    m = re.search(r"置信度\s*([\d.]+)", observation)
    if not m:
        raise AssertionError(f"观察里没有置信度：{observation[:120]}")
    return float(m.group(1))


def check_loop_scripted() -> None:
    print("\n== B. 脚本化假模型驱动真实 Agent 循环 ==")

    # B1：单工具，语种判断
    traj = run_script(
        "这句外文新闻是哪种语言？'El Banco Central elevó las tasas de interés.'",
        [
            {"tool": "detect_language",
             "args": {"text": "El Banco Central elevó las tasas de interés."}},
            {"final": "这是一句西班牙语（es）新闻。"},
        ],
    )
    check(traj.step_count == 1 and traj.steps[0].tool == "detect_language" and traj.steps[0].ok,
          "B1 单工具：轨迹里有 detect_language 且成功",
          f"steps={[s.to_dict() for s in traj.steps]}")
    check("es" in traj.steps[0].observation, "B1 观察里回填了语种结果")

    # B2：单工具，计算器
    traj = run_script(
        "1480 元买 300 股，佣金 0.5%，总成本是多少？",
        [
            {"tool": "calculate", "args": {"expression": "1480*300*(1+0.005)"}},
            {"final": "按 1480 元买 300 股、佣金 0.5%，总成本约 446220 元。"},
        ],
    )
    check(traj.step_count == 1 and traj.steps[0].tool == "calculate" and traj.steps[0].ok,
          "B2 单工具：轨迹里有 calculate 且成功")
    check(traj.steps[0].args["expression"] == "1480*300*(1+0.005)",
          "B2 参数被原样传给工具", f"args={traj.steps[0].args}")
    check("= 446220" in traj.steps[0].observation,
          "B2 观察里回填了计算结果（浮点尾差已格式化为 446220）",
          traj.steps[0].observation[:80])

    # B3：多步，第二步参数来自第一步的观察
    traj = run_script(
        "先判断这句外文是哪种语言，再把置信度乘以 100 保留一位小数："
        "'El Banco Central elevó las tasas de interés.'",
        [
            {"tool": "detect_language",
             "args": {"text": "El Banco Central elevó las tasas de interés."}},
            {"tool": "calculate", "args": lambda msgs: {
                "expression": f"round({_confidence_from_observation(msgs)}*100, 1)"}},
            {"final": "这句是西班牙语（es），置信度换算成百分比是 81.1%。"},
        ],
    )
    check(traj.step_count == 2, "B3 多步：两步工具调用", f"n={traj.step_count}")
    check([s.tool for s in traj.steps] == ["detect_language", "calculate"],
          "B3 工具序列正确", f"seq={[s.tool for s in traj.steps]}")
    check(all(s.ok for s in traj.steps), "B3 两步都成功")
    check(traj.steps[1].args["expression"] == "round(0.811*100, 1)",
          "B3 第二步参数来自第一步的观察（置信度 0.811）",
          f"expr={traj.steps[1].args.get('expression')}")
    check("= 81.1" in traj.steps[1].observation,
          "B3 算出来的百分比正确（81.1）",
          traj.steps[1].observation[:80])


def main() -> int:
    print("离线自检（不联网、不需要 API Key）")
    check_tools_directly()
    check_loop_scripted()

    print("\n" + "=" * 60)
    if FAILS:
        print(f"结果：{len(FAILS)} 项失败")
        for f in FAILS:
            print("  -", f)
        return 1
    print("结果：全部通过（工具调用 + Agent 循环都不依赖网络）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Agent 端到端测试：重点是状态轨迹是否正确，以及各种异常是否被状态机兜住。"""

import sys
from pathlib import Path

# 动态找到 src 目录并加入 sys.path
_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import unittest

import calculator
from calculator import (
    Agent,
    AgentState,
    Decision,
    ToolCall,
    ToolRegistry,
    build_default_registry,
)


class CalculatorPolicy:
    """测试用策略：把问题直接当算式交给 calculator，再根据观察结果回答。"""

    def decide(self, context):
        if context.last is None:
            return Decision.act("calculator", expression=context.question)
        if not context.last.ok:
            return Decision.finish(f"计算出错了：{context.last.error}")
        payload = context.last.value or {}
        return Decision.finish(f"{payload.get('expression', context.question)} = {payload.get('display')}")


class DirectAnswerPolicy:
    """测试用策略：不调用工具，直接回答。"""

    def __init__(self, answer: str) -> None:
        self.answer = answer

    def decide(self, context):
        return Decision.finish(self.answer)


def make_agent(policy=None, **kwargs) -> Agent:
    return Agent(build_default_registry(), policy or CalculatorPolicy(), **kwargs)


class AgentFlowTest(unittest.TestCase):
    def test_calculator_question(self) -> None:
        result = make_agent().run("(12+8)*3/4")
        self.assertEqual(result.answer, "(12+8)*3/4 = 15")
        self.assertIs(result.state, AgentState.DONE)
        self.assertEqual(result.steps, 1)
        self.assertEqual(
            result.transition_path(),
            ["idle", "thinking", "acting", "observing", "thinking", "answering", "done"],
        )

    def test_answer_without_tool(self) -> None:
        result = make_agent(DirectAnswerPolicy("你好，我可以算数和联网搜索。")).run("你好，你会做什么？")
        self.assertIs(result.state, AgentState.DONE)
        self.assertEqual(result.steps, 0)
        self.assertIn("算数", result.answer)
        self.assertNotIn("acting", result.transition_path())

    def test_tool_error_is_reported_not_crashed(self) -> None:
        result = make_agent().run("100 / 0")
        self.assertIs(result.state, AgentState.DONE)
        self.assertIn("计算出错了", result.answer)
        self.assertIn("除数", result.answer)

    def test_agent_is_reusable(self) -> None:
        agent = make_agent()
        first = agent.run("1+1")
        second = agent.run("2+3")
        self.assertEqual(first.answer, "1+1 = 2")
        self.assertEqual(second.answer, "2+3 = 5")
        self.assertEqual(len(second.history), 6)  # 每次 run 都重新开始，不累积

    def test_verbose_trace(self) -> None:
        lines: list[str] = []
        agent = Agent(
            build_default_registry(), CalculatorPolicy(), verbose=True, printer=lines.append
        )
        agent.run("1+1")
        self.assertTrue(any("--TOOL_CALL-->" in line for line in lines))
        self.assertTrue(any("调用工具 calculator" in line for line in lines))


class ScriptedPolicy:
    """演示多轮工具调用：先算 2+3，再把结果乘 10。"""

    def decide(self, context):
        if context.steps == 0:
            return Decision.act("calculator", expression="2+3")
        if context.steps == 1:
            value = context.last.value["value"]
            return Decision.act("calculator", expression=f"{value}*10")
        return Decision.finish(f"最终结果 {context.last.value['display']}")


class AgentEdgeCaseTest(unittest.TestCase):
    def test_policy_is_required(self) -> None:
        # 规则兜底策略已经删除，Agent 必须显式传入决策策略。
        with self.assertRaises(TypeError):
            Agent(build_default_registry())  # type: ignore[call-arg]

    def test_rule_fallback_symbols_are_removed(self) -> None:
        self.assertFalse(hasattr(calculator, "RuleBasedPolicy"))
        self.assertFalse(hasattr(calculator, "extract_expression"))

    def test_multiple_tool_calls_in_one_run(self) -> None:
        result = make_agent(policy=ScriptedPolicy()).run("两步计算")
        self.assertEqual(result.answer, "最终结果 50")
        self.assertEqual(result.steps, 2)
        self.assertEqual(result.transition_path().count("acting"), 2)

    def test_unknown_tool_becomes_observation(self) -> None:
        class WantsUnknownTool:
            def decide(self, context):
                if context.steps == 0:
                    return Decision.act("search", query="hi")
                return Decision.finish(context.last.error or "")

        agent = Agent(ToolRegistry(), WantsUnknownTool())
        result = agent.run("搜一下")
        self.assertIs(result.state, AgentState.DONE)
        self.assertIn("未注册的工具", result.answer)

    def test_parallel_calls_in_one_step(self) -> None:
        class ParallelPolicy:
            def decide(self, context):
                if context.steps == 0:
                    return Decision.act_many(
                        ToolCall("calculator", {"expression": "1+2"}),
                        ToolCall("calculator", {"expression": "10*10"}),
                    )
                values = " / ".join(str(item.value["display"]) for item in context.observations)
                return Decision.finish(values)

        result = make_agent(policy=ParallelPolicy()).run("两个式子")
        self.assertEqual(result.answer, "3 / 100")
        self.assertEqual(result.steps, 2)
        self.assertEqual(result.transition_path().count("acting"), 1)

    def test_max_steps_guard(self) -> None:
        class GreedyPolicy:
            def decide(self, context):
                return Decision.act("calculator", expression="1+1")

        agent = Agent(build_default_registry(), GreedyPolicy(), max_steps=2)
        result = agent.run("一直算")
        self.assertIs(result.state, AgentState.ERROR)
        self.assertIn("上限", result.answer)
        self.assertEqual(result.steps, 2)

    def test_policy_crash_goes_to_error(self) -> None:
        class BoomPolicy:
            def decide(self, context):
                raise RuntimeError("boom")

        result = Agent(build_default_registry(), BoomPolicy()).run("随便")
        self.assertIs(result.state, AgentState.ERROR)
        self.assertIn("策略执行异常", result.answer)

    def test_invalid_decision_goes_to_error(self) -> None:
        class BadPolicy:
            def decide(self, context):
                return "not a decision"

        result = Agent(build_default_registry(), BadPolicy()).run("随便")
        self.assertIs(result.state, AgentState.ERROR)
        self.assertIn("不合法", result.answer)

    def test_illegal_transition_is_rejected(self) -> None:
        agent = make_agent()
        with self.assertRaises(Exception):
            agent.fsm.fire("TOOL_CALL")  # idle 状态不能直接调工具


if __name__ == "__main__":
    unittest.main()

"""Agent 端到端测试：重点是状态轨迹是否正确，以及各种异常是否被状态机兜住。"""

import unittest

from calculator import (
    Agent,
    AgentState,
    Decision,
    RuleBasedPolicy,
    ToolCall,
    ToolRegistry,
    build_default_registry,
    extract_expression,
)


def make_agent(policy=None, **kwargs) -> Agent:
    return Agent(build_default_registry(), policy or RuleBasedPolicy(), **kwargs)


class ExtractExpressionTest(unittest.TestCase):
    def test_plain_expression(self) -> None:
        self.assertEqual(extract_expression("帮我算一下 (12+8)*3/4 等于多少"), "(12+8)*3/4")

    def test_chinese_operators(self) -> None:
        self.assertEqual(extract_expression("10除以4是多少"), "10/4")
        self.assertEqual(extract_expression("3加5"), "3+5")

    def test_chinese_power(self) -> None:
        self.assertEqual(extract_expression("2的10次方"), "2**10")
        self.assertEqual(extract_expression("5的平方"), "5**2")

    def test_english_question(self) -> None:
        self.assertEqual(extract_expression("what is 3*4"), "3*4")

    def test_no_expression(self) -> None:
        self.assertIsNone(extract_expression("你好，你会做什么？"))
        self.assertIsNone(extract_expression(""))


class AgentFlowTest(unittest.TestCase):
    def test_calculator_question(self) -> None:
        result = make_agent().run("帮我算一下 (12+8)*3/4 等于多少")
        self.assertEqual(result.answer, "(12+8)*3/4 = 15")
        self.assertIs(result.state, AgentState.DONE)
        self.assertEqual(result.steps, 1)
        self.assertEqual(
            result.transition_path(),
            ["idle", "thinking", "acting", "observing", "thinking", "answering", "done"],
        )

    def test_answer_without_tool(self) -> None:
        result = make_agent().run("你好，你会做什么？")
        self.assertIs(result.state, AgentState.DONE)
        self.assertEqual(result.steps, 0)
        self.assertIn("计算器", result.answer)
        self.assertNotIn("acting", result.transition_path())

    def test_tool_error_is_reported_not_crashed(self) -> None:
        result = make_agent().run("100 / 0 等于多少")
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
            build_default_registry(), RuleBasedPolicy(), verbose=True, printer=lines.append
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

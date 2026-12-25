"""OpenAI 策略的测试：注入假客户端，不联网、也不依赖真的装 SDK。"""

import json
import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

from calculator import (
    Agent,
    AgentState,
    LLMError,
    OpenAIConfig,
    OpenAIPolicy,
    build_default_registry,
)
from calculator.agent import Context, Observation
from calculator.llm import _to_llm_error

CONFIG = OpenAIConfig(api_key="sk-test", model="deepseek-flash")


class FakeCompletions:
    """记录请求、按顺序返回预设响应（或抛异常）。"""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def create(self, **params):
        self.calls.append(params)
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class FakeClient:
    """长得像 openai.OpenAI 的最小客户端。"""

    def __init__(self, *responses):
        self.completions = FakeCompletions(*responses)
        self.chat = SimpleNamespace(completions=self.completions)


def tool_call_response(arguments='{"expression": "1+2"}', *, name="calculator", count=1):
    """模拟 SDK 返回的 ChatCompletion（这里用 dict，等价于 pydantic 对象的字段）。"""
    calls = [
        {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": arguments}}
        for i in range(count)
    ]
    return {
        "choices": [
            {"message": {"role": "assistant", "content": None, "tool_calls": calls},
             "finish_reason": "tool_calls"}
        ]
    }


def text_response(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}


def sdk_tool_call_response(arguments='{"expression": "2+3"}'):
    """用属性风格的对象模拟真实 SDK 的 pydantic 返回值。"""
    call = SimpleNamespace(
        id="call_sdk",
        type="function",
        function=SimpleNamespace(name="calculator", arguments=arguments),
    )
    message = SimpleNamespace(role="assistant", content=None, tool_calls=[call])
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="tool_calls")])


def sdk_text_response(text):
    message = SimpleNamespace(role="assistant", content=text, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])


def observation(**overrides):
    data = dict(
        tool="calculator",
        arguments={"expression": "1+2"},
        ok=True,
        value={"expression": "1+2", "value": 3, "display": "3"},
    )
    data.update(overrides)
    return Observation(**data)


class ConfigTest(unittest.TestCase):
    def test_defaults_point_to_deepseek(self):
        config = OpenAIConfig(api_key="k")
        self.assertEqual(config.base_url, "https://api.deepseek.com")
        self.assertEqual(config.model, "deepseek-flash")
        self.assertEqual(config.endpoint, "https://api.deepseek.com/chat/completions")

    def test_endpoint_joining(self):
        self.assertEqual(
            OpenAIConfig(api_key="k", base_url="https://api.openai.com/v1/").endpoint,
            "https://api.openai.com/v1/chat/completions",
        )
        self.assertEqual(
            OpenAIConfig(api_key="k", base_url="https://api.openai.com/v1/chat/completions").endpoint,
            "https://api.openai.com/v1/chat/completions",
        )
        self.assertEqual(
            OpenAIConfig(api_key="k", base_url="https://api.deepseek.com").endpoint,
            "https://api.deepseek.com/chat/completions",
        )

    def test_from_env(self):
        env = {
            "DEEPSEEK_API_KEY": "sk-env",
            "DEEPSEEK_MODEL": "deepseek-chat",
            "DEEPSEEK_BASE_URL": "https://proxy/v1",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            config = OpenAIConfig.from_env()
        self.assertEqual(config.api_key, "sk-env")
        self.assertEqual(config.model, "deepseek-chat")
        self.assertEqual(config.base_url, "https://proxy/v1")

    def test_explicit_arguments_win_over_env(self):
        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "sk-env"}, clear=False):
            config = OpenAIConfig.from_env(api_key="sk-cli", model="m")
        self.assertEqual(config.api_key, "sk-cli")
        self.assertEqual(config.model, "m")

    def test_missing_key(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(LLMError) as ctx:
                OpenAIConfig.from_env()
        self.assertIn("DEEPSEEK_API_KEY", str(ctx.exception))

    def test_extra_body_is_copied(self):
        config = OpenAIConfig(api_key="k", extra_body={"thinking": {"type": "disabled"}})
        self.assertEqual(config.extra_body["thinking"]["type"], "disabled")


class OpenAIPolicyTest(unittest.TestCase):
    def make(self, *responses, config=CONFIG):
        client = FakeClient(*responses)
        policy = OpenAIPolicy(config, build_default_registry(), client=client)
        return policy, client

    # ------------------------------------------------------------------ 基本决策
    def test_system_prompt_mentions_both_tools(self):
        policy, client = self.make(tool_call_response())
        policy.decide(Context(question="1+2 等于几"))
        content = client.completions.calls[0]["messages"][0]["content"]
        self.assertIn("calculator", content)
        self.assertIn("web_search", content)

    def test_first_decision_asks_for_tool(self):
        policy, _ = self.make(tool_call_response())
        decision = policy.decide(Context(question="1+2 等于几"))

        self.assertEqual(len(decision.tool_calls), 1)
        self.assertEqual(decision.tool_calls[0].tool, "calculator")
        self.assertEqual(decision.tool_calls[0].arguments, {"expression": "1+2"})

    def test_request_params_shape(self):
        policy, client = self.make(tool_call_response())
        policy.decide(Context(question="1+2 等于几"))

        params = client.completions.calls[0]
        self.assertEqual(params["model"], "deepseek-flash")
        self.assertEqual(params["temperature"], 0.0)
        self.assertFalse(params["stream"])
        self.assertEqual(params["tools"][0]["function"]["name"], "calculator")
        self.assertEqual(
            {tool["function"]["name"] for tool in params["tools"]},
            {"calculator", "web_search"},
        )
        self.assertEqual(params["messages"][0]["role"], "system")
        self.assertEqual(params["messages"][1], {"role": "user", "content": "1+2 等于几"})
        self.assertNotIn("extra_body", params)
        self.assertNotIn("max_tokens", params)

    def test_extra_body_and_max_tokens_are_forwarded(self):
        config = OpenAIConfig(
            api_key="k",
            max_tokens=256,
            extra_body={"thinking": {"type": "disabled"}},
        )
        policy, client = self.make(tool_call_response(), config=config)
        policy.decide(Context(question="1+2"))

        params = client.completions.calls[0]
        self.assertEqual(params["max_tokens"], 256)
        self.assertEqual(params["extra_body"], {"thinking": {"type": "disabled"}})

    def test_second_decision_rebuilds_tool_history(self):
        policy, client = self.make(text_response("1+2 = 3"))
        decision = policy.decide(Context(question="1+2", observations=[observation()]))

        self.assertEqual(decision.final, "1+2 = 3")
        self.assertIsNone(decision.tool_call)

        messages = client.completions.calls[0]["messages"]
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "tool"])
        self.assertIsNone(messages[2]["content"])
        self.assertEqual(messages[2]["tool_calls"][0]["id"], "call_0")
        self.assertEqual(
            messages[2]["tool_calls"][0]["function"]["arguments"], '{"expression": "1+2"}'
        )
        self.assertEqual(messages[3]["tool_call_id"], "call_0")
        self.assertEqual(json.loads(messages[3]["content"])["display"], "3")

    def test_failed_observation_is_reported_to_model(self):
        policy, client = self.make(text_response("除数不能为 0"))
        policy.decide(
            Context(
                question="1/0",
                observations=[observation(ok=False, value=None, error="除数不能为 0")],
            )
        )

        tool_message = client.completions.calls[0]["messages"][-1]
        self.assertEqual(tool_message["role"], "tool")
        self.assertEqual(tool_message["content"], "工具执行失败：除数不能为 0")

    def test_parallel_tool_calls_are_kept(self):
        policy, _ = self.make(tool_call_response(count=2))
        decision = policy.decide(Context(question="算两个式子"))
        self.assertEqual(len(decision.tool_calls), 2)

    # ------------------------------------------------------------------ SDK 对象风格
    def test_pydantic_style_response_is_supported(self):
        policy, _ = self.make(sdk_tool_call_response())
        decision = policy.decide(Context(question="2+3"))
        self.assertEqual(decision.tool_calls[0].tool, "calculator")
        self.assertEqual(decision.tool_calls[0].arguments, {"expression": "2+3"})

    def test_pydantic_style_text_response(self):
        policy, _ = self.make(sdk_text_response("3"))
        self.assertEqual(policy.decide(Context(question="1+2")).final, "3")

    # ------------------------------------------------------------------ 异常输入
    def test_arguments_given_as_object(self):
        response = tool_call_response()
        response["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = {"expression": "1+2"}
        policy, _ = self.make(response)
        self.assertEqual(policy.decide(Context(question="1+2")).tool_calls[0].arguments, {"expression": "1+2"})

    def test_missing_arguments_means_empty_dict(self):
        response = tool_call_response()
        response["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = None
        policy, _ = self.make(response)
        self.assertEqual(policy.decide(Context(question="1+2")).tool_calls[0].arguments, {})

    def test_invalid_argument_json(self):
        policy, _ = self.make(tool_call_response(arguments="{oops"))
        with self.assertRaises(LLMError) as ctx:
            policy.decide(Context(question="1+2"))
        self.assertIn("不是合法 JSON", str(ctx.exception))

    def test_tool_call_without_name(self):
        response = tool_call_response()
        response["choices"][0]["message"]["tool_calls"][0]["function"]["name"] = ""
        policy, _ = self.make(response)
        with self.assertRaises(LLMError) as ctx:
            policy.decide(Context(question="1+2"))
        self.assertIn("name", str(ctx.exception))

    def test_empty_content_fallback(self):
        policy, _ = self.make(text_response("   "))
        decision = policy.decide(Context(question="1+2"))
        self.assertIn("没有返回内容", decision.final)

    def test_missing_choices(self):
        policy, _ = self.make({"error": {"message": "bad"}})
        with self.assertRaises(LLMError) as ctx:
            policy.decide(Context(question="x"))
        self.assertIn("choices", str(ctx.exception))


class ClientInjectionTest(unittest.TestCase):
    def test_given_client_is_used_directly(self):
        client = FakeClient(text_response("ok"))
        policy = OpenAIPolicy(CONFIG, build_default_registry(), client=client)
        self.assertIs(policy.client, client)
        self.assertEqual(policy.decide(Context(question="hi")).final, "ok")

    def test_client_is_created_lazily(self):
        policy = OpenAIPolicy(CONFIG, build_default_registry())
        self.assertIsNone(policy._client)  # 没调用模型就不建客户端
        with mock.patch("calculator.llm.build_client", return_value=FakeClient(text_response("ok"))) as builder:
            self.assertEqual(policy.decide(Context(question="hi")).final, "ok")
        builder.assert_called_once_with(CONFIG)


class ErrorMappingTest(unittest.TestCase):
    """把 SDK 异常翻译成 LLMError，这里用假的 openai 模块，不依赖真装 SDK。"""

    def setUp(self):
        class FakeAPIStatusError(Exception):
            def __init__(self, status_code, message="boom"):
                super().__init__(message)
                self.status_code = status_code
                self.message = message

        class FakeAuthenticationError(FakeAPIStatusError):
            pass

        class FakePermissionDeniedError(FakeAPIStatusError):
            pass

        class FakeNotFoundError(FakeAPIStatusError):
            pass

        class FakeRateLimitError(FakeAPIStatusError):
            pass

        fake = types.SimpleNamespace(
            APIStatusError=FakeAPIStatusError,
            AuthenticationError=FakeAuthenticationError,
            RateLimitError=FakeRateLimitError,
            PermissionDeniedError=FakePermissionDeniedError,
            NotFoundError=FakeNotFoundError,
            APITimeoutError=type("APITimeoutError", (Exception,), {"message": "timeout"}),
            APIConnectionError=type("APIConnectionError", (Exception,), {"message": "refused"}),
        )
        self._patch = mock.patch.dict(sys.modules, {"openai": fake})
        self._patch.start()
        self.addCleanup(self._patch.stop)

    def test_401_is_mapped(self):
        error = _to_llm_error(sys.modules["openai"].AuthenticationError(401, "Invalid API key"))
        self.assertIn("401", str(error))
        self.assertIn("Invalid API key", str(error))
        self.assertIn("API Key", str(error))

    def test_429_is_mapped(self):
        error = _to_llm_error(sys.modules["openai"].RateLimitError(429, "slow down"))
        self.assertIn("429", str(error))
        self.assertIn("slow down", str(error))

    def test_generic_status_is_mapped(self):
        error = _to_llm_error(sys.modules["openai"].APIStatusError(500, "server boom"))
        self.assertIn("HTTP 500", str(error))
        self.assertIn("server boom", str(error))

    def test_timeout_is_mapped(self):
        error = _to_llm_error(sys.modules["openai"].APITimeoutError())
        self.assertIn("超时", str(error))

    def test_connection_error_is_mapped(self):
        error = _to_llm_error(sys.modules["openai"].APIConnectionError())
        self.assertIn("无法连接", str(error))

    def test_llm_error_passes_through(self):
        original = LLMError("网络断了")
        self.assertIs(_to_llm_error(original), original)

    def test_unknown_exception_is_wrapped(self):
        error = _to_llm_error(ValueError("weird"))
        self.assertIn("ValueError", str(error))


class AgentIntegrationTest(unittest.TestCase):
    def test_agent_runs_tool_then_answers(self):
        client = FakeClient(
            tool_call_response(arguments='{"expression": "(12+8)*3/4"}'),
            text_response("(12+8)*3/4 = 15"),
        )
        registry = build_default_registry()
        agent = Agent(registry, OpenAIPolicy(CONFIG, registry, client=client))

        result = agent.run("帮我算一下 (12+8)*3/4 等于多少")

        self.assertEqual(result.answer, "(12+8)*3/4 = 15")
        self.assertEqual(result.steps, 1)
        self.assertEqual(
            result.transition_path(),
            ["idle", "thinking", "acting", "observing", "thinking", "answering", "done"],
        )
        self.assertEqual(len(client.completions.calls), 2)

    def test_client_error_becomes_error_state(self):
        registry = build_default_registry()
        policy = OpenAIPolicy(CONFIG, registry, client=FakeClient(LLMError("网络断了")))
        result = Agent(registry, policy).run("1+1")
        self.assertIs(result.state, AgentState.ERROR)
        self.assertIn("网络断了", result.answer)

    def test_chat_history_is_carried_across_runs(self):
        client = FakeClient(
            tool_call_response(),
            text_response("3"),
            tool_call_response(arguments='{"expression": "4+5"}'),
            text_response("9"),
        )
        registry = build_default_registry()
        agent = Agent(registry, OpenAIPolicy(CONFIG, registry, client=client))

        self.assertEqual(agent.run("1+2").answer, "3")
        self.assertEqual(agent.run("4+5").answer, "9")

        # 第二轮的首个请求会带上第一轮的问答历史，但不会带上第一轮的工具观察
        messages = client.completions.calls[2]["messages"]
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "user"])
        self.assertEqual(messages[1]["content"], "1+2")
        self.assertEqual(messages[2]["content"], "3")
        self.assertEqual(messages[3]["content"], "4+5")


if __name__ == "__main__":
    unittest.main()

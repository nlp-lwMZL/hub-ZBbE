"""通过 Function Calling 让大模型调用本地计算器。"""

import argparse
import json
import os
import sys

from openai import APIError, OpenAI

from calculator import CALCULATOR_TOOL, calculate


DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"
MAX_TOOL_ROUNDS = 4
SYSTEM_PROMPT = (
    "你是计算助手。遇到需要计算的问题时，先把问题转换成十进制四则运算表达式，"
    "再调用 calculate，并根据工具结果回答用户。百分比写成小数，例如 85% 写成 0.85。"
    "工具报错时可以修正表达式后重试。缺少必要信息时向用户确认。"
    "如果没有得到有效的工具结果，就说明原因，禁止编造计算结果。"
)


def call_tool(name: str, raw_arguments: str) -> dict:
    if name != CALCULATOR_TOOL["function"]["name"]:
        return {"ok": False, "error": f"未知工具 {name}。"}

    try:
        arguments = json.loads(raw_arguments)
    except (ValueError, RecursionError):
        return {"ok": False, "error": "参数必须是合法 JSON。"}
    if (
        not isinstance(arguments, dict)
        or arguments.keys() != {"expression"}
        or not isinstance(arguments["expression"], str)
    ):
        return {"ok": False, "error": "参数必须是只包含字符串 expression 的 JSON 对象。"}

    try:
        expression = arguments["expression"]
        return {"ok": True, "expression": expression, "result": calculate(expression)}
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}


def run_calculator(client: OpenAI, model: str, question: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    for round_index in range(MAX_TOOL_ROUNDS + 1):
        can_call_tool = round_index < MAX_TOOL_ROUNDS
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=[CALCULATOR_TOOL],
            tool_choice="auto" if can_call_tool else "none",
        )
        if not response.choices:
            raise RuntimeError("模型未返回消息。")
        message = response.choices[0].message
        if not message.tool_calls:
            answer = (message.content or "").strip()
            if not answer:
                raise RuntimeError("模型未返回最终回答。")
            return answer
        if not can_call_tool:
            raise RuntimeError(f"已达到 {MAX_TOOL_ROUNDS} 轮工具调用上限。")

        # 每组工具结果紧跟其 assistant 消息，保留模型返回的工具调用 ID。
        messages.append(message)
        for tool_call in message.tool_calls:
            if tool_call.type != "function":
                raise RuntimeError(f"未知的工具调用类型 {tool_call.type}。")
            function = tool_call.function
            result = call_tool(function.name, function.arguments)
            content = json.dumps(result, ensure_ascii=False)
            print(f"[工具] {tool_call.id} {function.name} {content}", file=sys.stderr)
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": content,
            })

    raise RuntimeError("模型未在限定轮次内完成计算。")


def main() -> int:
    parser = argparse.ArgumentParser(description="让大模型调用本地四则运算计算器。")
    parser.add_argument("question", help="自然语言问题或数学算式")
    args = parser.parse_args()
    if not args.question.strip():
        parser.error("请输入需要计算的问题。")

    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        parser.error("请设置 LLM_API_KEY 或 DEEPSEEK_API_KEY 环境变量。")
    base_url = os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL)
    model = os.getenv("LLM_MODEL", DEFAULT_MODEL)

    try:
        with OpenAI(api_key=api_key, base_url=base_url, timeout=60.0) as client:
            print(run_calculator(client, model, args.question))
    except (APIError, RuntimeError) as exc:
        print(f"运行失败：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

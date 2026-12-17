from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Protocol

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tool_provider import HomeworkTools


WORKSPACE = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = WORKSPACE / "week6-分类任务" / "pretrain_models" / "Qwen3-0.6B"

SYSTEM_PROMPT = """你是一个工具助手。以下是回答规则：
- 用户问指定文本的语种，调用 identify_language，按原样传入用户给出的文本。
- 用户要求加减乘除，调用 calculate，传入 operation、a、b。
- 收到工具回执后，用中文简短说明结果。工具报错时，解释回执中的原因。除非用户要处理另一项任务，否则不要重复同一个调用。
- 普通问候或无需工具的问题直接回答。不要编造工具结果。"""

WEEK8_SYSTEM_PROMPT = """你是中文问题匹配助手。用户询问两句话是否在问同一件事时，调用 compare_sentences，把两句原文分别填入 text_a 和 text_b。工具参数只填原句，去掉 A/B 等题面标签。收到回执后，用中文简短转述模型的判断和匹配分数，不要自己增加、修改分数，也不要再次调用同一对文本。普通问候直接回答。"""

TOOL_BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)

DEMO = (
    ("语种识别", "Use the language identification tool to identify the language of this text: 这是一次自然语言处理实验。"),
    ("计算器", "请调用计算器计算 37 × 19，用中文告诉我工具的计算结果。"),
    ("无需工具", "你好，请用一句话介绍你自己。"),
    ("错误回填", "请调用计算器检查 10 除以 0。根据工具回执说明原因，不要重试。"),
)


WEEK8_DEMO = (
    ("同一意图", '请使用 compare_sentences 工具判断以下句对的意图是否相同，并报告工具分数。句对 {"text_a":"花呗可以推迟还款吗","text_b":"花呗能延后还款吗"}'),
    ("不同意图", '请使用 compare_sentences 工具判断以下句对的意图是否相同，并报告工具分数。句对 {"text_a":"花呗可以推迟还款吗","text_b":"花呗提前还款有手续费吗"}'),
)


class ToolProvider(Protocol):
    def openai_tools(self) -> list[dict]: ...

    def call(self, name: str, args: object) -> dict: ...


class CallFormatError(ValueError):
    """The model did not return a complete, readable tool request."""


class LocalQwen:
    """Convert local Qwen's generated tool blocks into structured function calls."""

    def __init__(self, model_dir: Path, threads: int):
        if not model_dir.is_dir():
            raise FileNotFoundError(f"找不到本地模型目录 {model_dir}")
        torch.set_num_threads(threads)
        self.name = model_dir.name
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            local_files_only=True,
            torch_dtype="auto",
            low_cpu_mem_usage=True,
        ).eval()
        # In greedy mode the sampling parameters in Qwen's local config do not apply.
        self.generation = self.model.generation_config
        self.generation.do_sample = False
        self.generation.temperature = None
        self.generation.top_p = None
        self.generation.top_k = None
        self.generation.max_new_tokens = 192
        self.generation.pad_token_id = self.tokenizer.pad_token_id

    def generate(self, messages: list[dict], tools: list[dict]) -> str:
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tools=tools or None,
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        with torch.inference_mode():
            generated = self.model.generate(**inputs, generation_config=self.generation)
        new_tokens = generated[0, inputs["input_ids"].shape[-1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def parse_reply(raw: str) -> tuple[str, list[dict]]:
    calls = []
    for match in TOOL_BLOCK.finditer(raw):
        try:
            request = json.loads(match.group(1))
        except json.JSONDecodeError as error:
            raise CallFormatError("模型生成的工具调用不是合法 JSON。") from error
        if not isinstance(request, dict) or not isinstance(request.get("name"), str) or not request["name"]:
            raise CallFormatError("模型生成的工具调用缺少工具名。")
        calls.append({"name": request["name"], "arguments": request.get("arguments")})
    answer = TOOL_BLOCK.sub("", raw).strip()
    if "<tool_call>" in answer or "</tool_call>" in answer:
        raise CallFormatError("模型的工具调用没有完整结束。")
    return answer, calls


def run_agent(
    question: str, model: LocalQwen, provider: ToolProvider, max_calls: int = 4,
    *, system_prompt: str = SYSTEM_PROMPT,
) -> dict:
    """Ask the model, execute its requested tools, then ask again with their replies."""
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": question}]
    history: list[dict] = []
    executed = 0
    started = time.perf_counter()
    schemas = provider.openai_tools()

    for round_no in range(1, max_calls + 2):
        active_tools = schemas if executed < max_calls else []
        raw = model.generate(messages, active_tools)
        content, requests = parse_reply(raw)
        calls = [
            {"id": f"call_{round_no:02}_{index:02}", "type": "function", "function": request}
            for index, request in enumerate(requests, 1)
        ]
        assistant = {"role": "assistant", "content": content}
        if calls:
            assistant["tool_calls"] = calls
        messages.append(assistant)
        history.append({"round": round_no, **assistant, "model_output": raw})

        if not calls:
            if not content:
                raise CallFormatError("模型返回了空答案。")
            return {
                "model": model.name,
                "question": question,
                "messages": history,
                "tool_executions": executed,
                "model_rounds": round_no,
                "final_answer": content,
                "elapsed_ms": round((time.perf_counter() - started) * 1000),
            }
        if not active_tools:
            raise CallFormatError("工具次数已用完，模型没有按要求收尾。")

        for call in calls:
            request = call["function"]
            if executed < max_calls:
                result = provider.call(request["name"], request["arguments"])
                executed += 1
            else:
                result = {
                    "ok": False, "error_type": "exec_error", "latency_ms": 0, "data": None,
                    "content": "工具执行次数已达上限。请根据已经取得的回执回答。",
                }
            tool_message = {"role": "tool", "tool_call_id": call["id"], "content": result["content"]}
            messages.append(tool_message)
            history.append({"round": round_no, **tool_message, "name": request["name"], "result": result})
        if executed >= max_calls:
            messages.append({"role": "user", "content": "工具次数已用完，请只依据已经取得的工具结果作答。"})


def print_trace(trace: dict) -> None:
    print(f"\n问题　{trace['question']}")
    for message in trace["messages"]:
        if message["role"] == "assistant":
            for call in message.get("tool_calls", []):
                request = call["function"]
                args = json.dumps(request["arguments"], ensure_ascii=False)
                print(f"第 {message['round']} 轮　模型请求 {call['id']}  {request['name']}({args})")
        else:
            print(f"            工具回填 {message['tool_call_id']}  {message['content']}")
    print(f"最终回答　{trace['final_answer']}")
    print(f"本地执行　模型 {trace['model_rounds']} 轮，工具 {trace['tool_executions']} 次")


def main() -> int:
    parser = argparse.ArgumentParser(description="第九周作业。本地大模型可以调用语种识别、计算器或 Week8 文本匹配工具。")
    parser.add_argument("question", nargs="?", help="给 Agent 的问题")
    parser.add_argument(
        "--tools", choices=("week3", "week8"), default="week3",
        help="week3 使用语种识别与计算器，week8 使用中文文本匹配",
    )
    parser.add_argument("--demo", action="store_true", help="运行当前工具组的示例")
    parser.add_argument("--trace", type=Path, help="将实际调用轨迹写入 JSON")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL, help="本地 Qwen3 模型目录")
    parser.add_argument("--threads", type=int, default=4, help="使用的 CPU 线程数")
    options = parser.parse_args()
    if options.demo == bool(options.question):
        parser.error("请输入一个问题，或使用 --demo。")
    if options.threads < 1:
        parser.error("--threads 至少为 1。")

    try:
        model = LocalQwen(options.model_dir, options.threads)
        if options.tools == "week8":
            from week8_match import Week8Tools

            provider, system_prompt, examples = Week8Tools(), WEEK8_SYSTEM_PROMPT, WEEK8_DEMO
        else:
            provider, system_prompt, examples = HomeworkTools(), SYSTEM_PROMPT, DEMO
        traces = []
        tasks = examples if options.demo else (("单题", options.question),)
        for scenario, question in tasks:
            trace = run_agent(question, model, provider, system_prompt=system_prompt)
            trace["tool_set"] = options.tools
            trace["scenario"] = scenario
            traces.append(trace)
            print_trace(trace)
        if options.trace:
            options.trace.write_text(json.dumps(traces, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"\n调用轨迹　{options.trace.resolve()}")
    except (CallFormatError, FileNotFoundError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

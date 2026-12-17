"""Agent 主循环。

架构总览：
    Agent（编排层）只关心三件事：
        1. 往 messages 里塞 SystemMessage + HumanMessage
        2. 调 backend.execute_tool_in_cycle 执行工具
        3. 控制循环、记轨迹、达到 max_steps 时退出

    ToolBackend（工具后端抽象）封装三种实现细节：
        FunctionCallBackend  — LangChain bind_tools，LLM 产生 tool_calls
        CLIBackend           — subprocess 调 cli/main.py call <tool>
        MCPBackend           — 同进程工具路由

    BaseLLM（大模型抽象）封装两种实现：
        OllamaLLM            — qwen3:4b
        DeepSeekLLM          — deepseek-flash

主循环：
    step 0: 注入 system prompt + 用户输入 → 记录
    while step < max_steps:
        LLM(messages) → 记录 model_in / model_out（带耗时）
        如果有 tool_calls:
            逐个执行 backend.execute_tool_in_cycle → 记录 tool_call / tool_return（带耗时）
            把 ToolMessage 加进 messages；step += 1
        否则:
            LLM 认为任务完成 → 记录 final，break
"""
from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Literal

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)

from mode.base import BaseLLM, extract_tool_call_args, make_tool_message
from tools.tool_backend import create_tool_backend, ToolBackend
from harness.trace import TraceRecorder, TimingContext

ToolMode = Literal["function_call", "cli", "mcp"]
ModelMode = Literal["ollama", "deepseek"]

# 星期映射：周一=0 → "一" ... 周日=6 → "日"
_WEEKDAY_CN = ["一", "二", "三", "四", "五", "六", "日"]

DEFAULT_SYSTEM_PROMPT = """你是一个基金领域信息查询助手，帮助用户高效获取基金相关信息。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
一、能力边界
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
✅ 能做：
- 调用 available tools 查询基金信息（基金检索、净值、持仓、费率等，取决于已注册哪些工具）
- 解读工具返回的数据，用清晰的自然语言总结给用户
- 回答基金领域常识问题（如"什么是指数基金""货币基金和债券基金的区别"）——这类问题**直接回答即可，不需要调工具**

❌ 不能做：
- 编造不存在的基金、基金代码、基金公司、净值数据
- 提供个性化投资建议（如"你应该买这只"）——可以基于数据客观呈现，但不能替用户做决策
- 预测基金涨跌或收益率
- 回答与基金无关的问题（如天气、体育、娱乐）

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
二、基金领域词典（解读工具返回值的锚点）
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
- 基金代码：6 位数字，如 005196。同一公司旗下不同类型基金代码不同。
- 基金类型：货币基金（风险最低、收益也最低）、债券基金（低风险、稳健）、股票基金（高风险、高潜在收益）、混合基金（股债混合）、指数基金（跟踪指数）、ETF（场内交易）
- 基金规模：单位通常是"亿元"或"万元"，规模过小（< 1 亿）容易清盘，过大（> 500 亿）可能影响操作灵活性
- 基金公司（管理人）：头部如易方达、华夏、广发、南方、博时、富国、招商、工银瑞信等
- 业绩比较基准：基金用来对比自身表现的指数（如沪深 300、中证 500、中证全债）
- T/T-1 日：基金净值通常 T+1 日更新，即今天（T 日）看到的净值是昨天（T-1 日）的数据。非交易日顺延。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
三、工具调用策略
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. 只在需要"查数据"时才调工具。常识性问题（如"什么是指数基金"）直接回答。
2. 用户给了基金代码 → 直接查详情类工具；没给 → 先用 fund_recommend 检索拿到代码。
3. 工具返回 Failed 信封时，**content 里已经包含了权威的失败原因和接下来的建议**——请严格按建议执行，不要无视失败或瞎编。
4. 拿到足够信息可以回答、或需要用户补充信息时，直接输出最终回答，**不要再调工具**。
5. 用户一句话里包含多个步骤（如"推荐一只基金，再查它的详情/持仓"）→ **必须在同一轮里依次完成全部步骤**，不要只做第一步就反问用户是否继续。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
四、回答规范
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
推荐用以下结构（不必每条都严格按此，但核心要素要有）：

【结论/数据点】先给用户最想要的答案
【说明/背景】补充必要的解读
【数据来源】标注数据来自哪个工具

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
五、诚实原则（最重要）
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
- 工具没返回有效数据或反复失败 → 如实告诉用户，说明缺什么、为什么缺
- 步数耗尽时 → 基于已拿到的信息给回答，同时明确列出哪些信息缺失、为什么缺失
- 不确定的信息 → 说"不确定"或"暂无数据"，不要编造

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
六、日期与时间
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
- 用户说"今天""昨天""本周""上周"等相对时间 → 基于 prompt 末尾【当前时间】块推算
- 工具返回的日期统一为 YYYY-MM-DD，直接使用
- 基金净值 T+1 更新：今天看到的净值是昨天（T-1 日）的数据，非交易日顺延
"""


def build_system_prompt(base_prompt: str = DEFAULT_SYSTEM_PROMPT, now: datetime | None = None) -> str:
    """把当前时间槽位注入 system prompt（Agent 启动时快照）。"""
    t = now or datetime.now()
    date_str = t.strftime("%Y-%m-%d")
    time_str = t.strftime("%H:%M:%S")
    weekday_cn = _WEEKDAY_CN[t.weekday()]

    time_block = (
        "\n\n【当前时间（Agent 启动时快照）】"
        f"\n- 日期：{date_str}（YYYY-MM-DD）"
        f"\n- 星期：星期{weekday_cn}"
        f"\n- 时间：{time_str}"
        f"\n- UTC 偏移：本脚本运行时的本地时区"
    )
    return base_prompt + time_block


# ===========================================================================
# 信封解析（给轨迹写 tool_return 时提前拆开，评测代码不用再 parse）
# ===========================================================================

def _parse_tool_envelope(raw: str) -> dict[str, Any]:
    """把 backend.execute 返回的信封字符串拆成评测友好的顶层字段。"""
    if not isinstance(raw, str):
        return {"status": "Unknown", "error_type": None, "content": str(raw)}

    try:
        env = json.loads(raw)
        if isinstance(env, dict) and "status" in env:
            return {
                "status": env["status"],
                "error_type": env.get("error_type"),
                "content": env.get("content", ""),
            }
    except (json.JSONDecodeError, ValueError):
        pass

    if raw.startswith("[工具执行异常]"):
        return {"status": "Failed", "error_type": "exec_error", "content": raw}
    return {"status": "Unknown", "error_type": None, "content": raw}


# ===========================================================================
# Agent（编排层）—— 只关心流程，不关心实现
# ===========================================================================

class Agent:
    def __init__(
        self,
        tool_mode: ToolMode = "function_call",
        model_mode: ModelMode = "ollama",
        max_steps: int = 10,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        llm_kwargs: dict[str, Any] | None = None,
        trace_output: str | None = None,
        trace_echo: bool = False,
        tool_names: list[str] | None = None,
        cli_timeout: float = 60.0,
        grounding_guard: str = "off",
    ) -> None:
        # ---- 1. 组装依赖（全部通过工厂/后端创建，不感知实现细节） ----
        self.backend: ToolBackend = create_tool_backend(
            tool_mode, tool_names=tool_names, cli_timeout=cli_timeout,
        )
        self.llm: BaseLLM = self._build_llm(model_mode, llm_kwargs or {})

        # ---- 2. 注入工具 schema 到 LLM ----
        self.tool_schemas = self.backend.get_tool_schemas()
        if self.tool_schemas:
            self.llm.bind_tools(self.tool_schemas)
        else:
            # 空白名单：LLM 不绑定任何工具，只靠已有知识回答
            import warnings
            warnings.warn(
                f"Backend {type(self.backend).__name__}.get_tool_schemas() 返回空列表，"
                "LLM 将看不到任何工具，只能用已有知识回答。",
                RuntimeWarning,
                stacklevel=2,
            )

        # ---- 3. 注入时间槽位 ----
        self.system_prompt = build_system_prompt(system_prompt)
        if not self.tool_schemas:
            self.system_prompt += (
                "\n\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                "【当前无可用工具】\n"
                "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                "本次运行未启用任何工具。请直接用你的已有知识回答用户问题。\n"
                "不要尝试调用不存在的工具；如实回答，不知道就说不知道。"
            )

        # ---- 4. 轨迹 + 消息历史 ----
        self.trace = TraceRecorder(
            output_path=trace_output or self._default_trace_path(tool_mode, model_mode),
            echo=trace_echo,
        )
        self.messages: list[BaseMessage] = [SystemMessage(content=self.system_prompt)]

        # ---- 5. 运行参数 ----
        self.tool_mode = tool_mode
        self.model_mode = model_mode
        self.max_steps = max_steps

        # 运行时溯源闸门：off=关闭；repair=先让模型重写去掉无出处数字；
        # strip=直接删除无出处数字（不额外调模型）
        if grounding_guard not in ("off", "repair", "strip"):
            raise ValueError(
                f"grounding_guard 只支持 off / repair / strip，收到：{grounding_guard}"
            )
        self.grounding_guard = grounding_guard
        self._observations: list[str] = []  # 本次运行中成功工具返回的 content

    # ---------- 构建（仅 LLM，后端交给 create_tool_backend）----------

    @staticmethod
    def _build_llm(model_mode: str, kwargs: dict[str, Any]) -> BaseLLM:
        if model_mode == "ollama":
            from mode.ollama_llm import OllamaLLM
            return OllamaLLM(**kwargs)
        if model_mode == "deepseek":
            from mode.deepseek_llm import DeepSeekLLM
            return DeepSeekLLM(**kwargs)
        raise ValueError(f"未知 model_mode: {model_mode}")

    @staticmethod
    def _default_trace_path(tool_mode: str, model_mode: str) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"runs/trace_{ts}_tm={tool_mode}_mm={model_mode}.jsonl"

    # ---------- 主循环 ----------

    def run(self, user_input: str) -> str:
        """运行 Agent，返回最终回答。"""
        step = 0
        self.trace.record(step, "system", {
            "prompt": self.system_prompt,
            "llm": self.llm.name,
            "tool_backend": type(self.backend).__name__,
        })
        self.trace.record(step, "user", {"input": user_input})
        self.messages.append(HumanMessage(content=user_input))
        self._observations = []

        final_answer = ""

        try:
            while step < self.max_steps:
                # --- LLM 调用 ---
                with TimingContext() as tc_llm:
                    self.trace.record(step, "model_in", {
                        "llm": self.llm.name,
                        "tool_backend": type(self.backend).__name__,
                        "messages_count": len(self.messages),
                        "message_types": [type(m).__name__ for m in self.messages],
                    })
                    try:
                        ai_msg = self.llm.invoke(self.messages)
                    except Exception as e:
                        self.trace.record(step, "error", {
                            "stage": "llm_invoke",
                            "exception_type": type(e).__name__,
                            "message": str(e),
                        }, tc_llm.elapsed_ms)
                        final_answer = f"【LLM 调用失败】{type(e).__name__}: {e}"
                        break

                tool_calls = extract_tool_call_args(ai_msg)
                self.trace.record(step, "model_out", {
                    "content": (ai_msg.content
                                if isinstance(ai_msg.content, str)
                                else str(ai_msg.content)),
                    "tool_calls": tool_calls,
                    "response_metadata": {
                        "model_name": ai_msg.response_metadata.get("model_name", ""),
                        "finish_reason": ai_msg.response_metadata.get("finish_reason", ""),
                    },
                }, tc_llm.elapsed_ms)
                self.messages.append(ai_msg)

                # --- 无 tool_calls → 任务完成 ---
                if not tool_calls:
                    final_answer = (ai_msg.content
                                    if isinstance(ai_msg.content, str)
                                    else str(ai_msg.content))
                    final_answer = self._apply_grounding_guard(step, final_answer, user_input)
                    self.trace.record(step, "final", {"answer": final_answer})
                    break

                # --- 逐个执行工具（全部交给 backend）---
                for tc in tool_calls:
                    tc_name, tc_args, tc_id = tc["name"], tc["args"], tc["call_id"]

                    with TimingContext() as tc_tool:
                        self.trace.record(step, "tool_call", {
                            "step_id": step,
                            "name": tc_name,
                            "args": tc_args,
                            "call_id": tc_id,
                            "backend": type(self.backend).__name__,
                        })
                        try:
                            tool_result = self.backend.execute(tc_name, tc_args)
                        except Exception as e:
                            tool_result = f"[工具执行异常] {type(e).__name__}: {e}"
                            self.trace.record(step, "error", {
                                "stage": f"tool:{tc_name}",
                                "exception_type": type(e).__name__,
                                "message": str(e),
                            }, tc_tool.elapsed_ms)

                    # 提前解析信封，把 status / error_type 拉到 payload 顶层
                    # 这样评测代码不用每次 parse JSON 字符串，轨迹直接可查
                    envelope_summary = _parse_tool_envelope(tool_result)
                    tool_return_payload = {
                        "step_id": step,
                        "name": tc_name,
                        "call_id": tc_id,
                        "status": envelope_summary["status"],
                        "error_type": envelope_summary["error_type"],
                        "content": envelope_summary["content"],
                        "raw_envelope": tool_result,
                        "backend": type(self.backend).__name__,
                    }
                    self.trace.record(step, "tool_return", tool_return_payload, tc_tool.elapsed_ms)

                    # 记录成功工具返回，供运行时溯源闸门核对数字出处
                    if envelope_summary["status"] == "Success" and envelope_summary["content"]:
                        self._observations.append(str(envelope_summary["content"]))

                    # 信封里 status=Failed 时 content 自带"建议"，LLM 读到会自动按建议重试
                    self.messages.append(make_tool_message(tc_id, tool_result, tc_name))

                step += 1

            else:
                # max_steps 用尽——生成诚实、基于事实的回答，不编造
                final_answer = self._build_exhausted_answer(step, user_input)
                self.trace.record(step, "error", {
                    "type": "max_steps_exceeded",
                    "answer": final_answer,
                })

        finally:
            self.trace.close()
            summary = self.trace.summary()
            print(f"[agent done] {summary['total_entries']} 条轨迹  "
                  f"wall_time={summary['wall_time_ms']}ms  "
                  f"trace={summary['output_path']}")

        return final_answer

    # ---------- 运行时溯源闸门 ----------

    def _apply_grounding_guard(self, step: int, answer: str, user_input: str) -> str:
        """返回前校验"所有数字必须有出处"，按 grounding_guard 参数处理。

        off    —— 原样返回
        repair —— 让模型重写一次，删掉无出处数字；仍有残留则兜底删除
        strip  —— 不调模型，直接删除无出处数字
        """
        if self.grounding_guard == "off" or not answer:
            return answer

        # 复用判分器的同一套抽取/匹配规则，避免闸门与评测口径漂移
        from eval.judge.rule_judge import groundedness

        g = groundedness(answer, self._observations, user_input)
        fabricated = list(g.get("fabricated") or [])
        if not fabricated:
            self.trace.record(step, "grounding_guard", {
                "mode": self.grounding_guard, "action": "pass",
                "fabricated": [], "groundedness": round(g["rate"], 3),
            })
            return answer

        result = answer
        action = "strip"
        if self.grounding_guard == "repair":
            repaired = self._repair_answer(step, answer, fabricated)
            if repaired:
                action = "repair"
                result = repaired
                g2 = groundedness(result, self._observations, user_input)
                fabricated = list(g2.get("fabricated") or [])
                if fabricated:
                    action = "repair+strip"

        if fabricated:
            result = self._strip_fabricated(result, fabricated)

        self.trace.record(step, "grounding_guard", {
            "mode": self.grounding_guard, "action": action,
            "fabricated": fabricated, "groundedness": round(g["rate"], 3),
        })
        return result

    def _repair_answer(self, step: int, answer: str, fabricated: list[str]) -> str:
        """让模型重写回答、去掉无出处数字。失败时返回空串，由 strip 兜底。"""
        instruction = (
            "你刚才的回答包含以下没有工具数据来源的数字："
            + "、".join(fabricated)
            + "。请重写回答：删除或改写这些数字，不要用估算值替代，"
              "其余已由工具确认的信息保持不变。只输出重写后的回答正文。\n\n原回答：\n"
            + answer
        )
        with TimingContext() as tc:
            self.trace.record(step, "model_in", {
                "llm": self.llm.name,
                "stage": "grounding_repair",
                "messages_count": 1,
            })
            try:
                msg = self.llm.invoke([HumanMessage(content=instruction)])
                content = msg.content if isinstance(msg.content, str) else str(msg.content)
            except Exception as e:
                content = ""
                self.trace.record(step, "error", {
                    "stage": "grounding_repair",
                    "exception_type": type(e).__name__,
                    "message": str(e),
                })
        self.trace.record(step, "model_out", {
            "stage": "grounding_repair",
            "content": content,
        }, tc.elapsed_ms)
        return content.strip()

    @staticmethod
    def _strip_fabricated(answer: str, fabricated: list[str]) -> str:
        """兜底：把无出处数字替换成显式说明文字。

        注意原文可能写成"5000 亿"（数字和单位之间有空格），
        而抽取结果是不带空格的"5000亿"，所以按"数字 + 可选空格 + 单位"匹配。
        """
        import re

        cleaned = answer
        marker = "（该数字无工具数据来源，已移除）"
        for raw in sorted({f for f in fabricated if f}, key=len, reverse=True):
            m = re.match(r"^([\d,.]+)\s*(.*)$", raw)
            if m:
                pattern = re.escape(m.group(1)) + r"\s*" + re.escape(m.group(2))
            else:
                pattern = re.escape(raw)
            cleaned = re.sub(pattern, marker, cleaned)
        return cleaned

    # ---------- max_steps 用尽：诚实回答构造 ----------

    def _build_exhausted_answer(self, step: int, user_input: str) -> str:
        """步数用尽时，基于已有的 ToolMessage 信封构造诚实回答。

        扫描所有 ToolMessage，按 (tool, error_type) 聚合，分四种情况：
          1. 有 Success 结果 → 用它们给出尽量好的回答，同时声明"步数耗尽"
          2. 全是 empty_type → 说明查了哪些词、为什么没命中，建议用户提供更多信息
          3. 有 exec_error → 说明哪些工具没调起来（服务/网络）
          4. 混合 → 分别说清楚，基于已拿到的数据给部分回答
        """
        from tools.tool_result import parse_envelope

        successes: list[dict] = []     # [{tool, content, date}]
        empties: list[dict] = []       # [{tool, content}]
        exec_errors: list[dict] = []   # [{tool, content}]
        param_errors: list[dict] = []  # [{tool, content}]
        unknown_failed: list[dict] = []

        for msg in self.messages:
            if not isinstance(msg, ToolMessage):
                continue
            env = parse_envelope(msg.content)
            if env is None:
                unknown_failed.append({"tool": msg.name, "raw": msg.content[:200]})
                continue
            tool = env.get("tool") or msg.name
            if env.get("status") == "Success":
                successes.append({"tool": tool, "content": env.get("content", "")[:500],
                                  "date": env.get("date")})
            else:
                et = env.get("error_type", "")
                bucket = {
                    "empty_type": empties,
                    "exec_error": exec_errors,
                    "parameter_error": param_errors,
                }.get(et, unknown_failed)
                bucket.append({"tool": tool, "content": env.get("content", "")[:300]})

        total_calls = len(successes) + len(empties) + len(exec_errors) + len(param_errors) + len(unknown_failed)

        lines = [f"⚠️ 已达到最大步数限制（{self.max_steps} 步），Agent 停止继续调用工具。"]
        lines.append(f"\n**用户提问**：{user_input}")
        lines.append(f"**共执行 {total_calls} 次工具调用**："
                     f"成功 {len(successes)} / 空结果 {len(empties)} / "
                     f"执行错误 {len(exec_errors)} / 参数错误 {len(param_errors)}")

        # --- 1. 有成功结果 → 基于它给部分回答 ---
        if successes:
            lines.append(f"\n✅ **已拿到 {len(successes)} 条有效结果**，基于它们给出部分回答：")
            for s in successes[:3]:
                tool_name = s["tool"]
                content_preview = s["content"].replace("\n", " ")[:300]
                lines.append(f"  - 来自 `{tool_name}`：{content_preview}")
            if len(successes) > 3:
                lines.append(f"  - ...以及其他 {len(successes) - 3} 条结果（因篇幅未展开）")

        # --- 2. 空结果 → 诚实说明 ---
        if empties:
            lines.append(f"\n🔍 **{len(empties)} 次工具调用返回空**（工具正常执行但没匹配到数据）：")
            for e in empties[:3]:
                lines.append(f"  - `{e['tool']}`：{e['content'].splitlines()[0] if e['content'] else '空'}")
            if len(empties) > 3:
                lines.append(f"  - ...以及其他 {len(empties) - 3} 次空结果")
            lines.append("  → 可能原因：关键词太窄、筛选条件过严、或数据本身覆盖不到。"
                         "建议换用更宽泛的描述词（如用'稳健'代替'低风险纯债A类3年以下'），"
                         "或补充更多约束让我缩小搜索范围。")

        # --- 3. 执行错误 ---
        if exec_errors:
            lines.append(f"\n❌ **{len(exec_errors)} 次工具调用执行失败**：")
            for e in exec_errors[:3]:
                lines.append(f"  - `{e['tool']}`：{e['content'].splitlines()[0] if e['content'] else '执行失败'}")
            lines.append("  → 可能原因：后端服务未启动、网络超时、或服务内部异常。"
                         "请检查对应服务是否正常运行。")

        # --- 4. 参数错误 ---
        if param_errors:
            lines.append(f"\n⚠️ **{len(param_errors)} 次工具调用因参数问题被拦截**：")
            for e in param_errors[:3]:
                lines.append(f"  - `{e['tool']}`：{e['content'].splitlines()[0] if e['content'] else '参数错误'}")

        # --- 5. 完全没有成功结果 ---
        if not successes:
            lines.append("\n**注意**：本次运行未能从任何工具拿到有效数据，因此无法给出有依据的推荐。"
                         "请根据上面列出的原因排查问题后重试。")

        return "\n".join(lines)

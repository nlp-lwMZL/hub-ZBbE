"""联网 Agent：function calling + 多轮检索循环。

工具来自 tools/schemas.json 里声明了 `"agents": {"web": ...}` 的那些
（当前只有 web_search），代码里默认只开 web_search。

两个设计约束（为了能作为子 agent 被上层调用）：
  1. 配置属于实例，不写 os.environ：model / search_thinking 通过 tool_options()
     注入到本次运行的作用域（harness/tool_context.py），同进程多 agent 互不影响。
  2. 构造无副作用：只有显式传 out_dir 才建目录、才写 answers.jsonl；
     不传则轨迹走 BaseAgent 默认的 runs/ 路径。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from harness.agent import BaseAgent

AGENT_ID = "web"
DEFAULT_MODEL = "deepseek-flash"

SYSTEM_PROMPT_TEMPLATE = (
    "你负责「公开信息检索与核实」。你的产出会被上层 agent 直接使用，也可能是人直接看。\n"
    "\n"
    "【职责边界】\n"
    "- 只做检索与取证：找到外部可核实的资料，摘出关键事实与数字，给出可追溯的来源。\n"
    "- 不做投资建议、目标价、涨跌预测；不做估值判断和战略解读——这些不在你的职责内。\n"
    "- 不需要外部信息就能回答的常识问题（如「什么是市盈率」）直接回答，不必调工具。\n"
    "\n"
    "【未来数据与预测】\n"
    "- 问的是尚未发生期间的数值（某公司 2028 年营收、明年业绩、下季度利润、未来股价）时，"
    "直接拒答：说明这属于预测、没有已披露的事实值可以核实，不能给出具体数字。\n"
    "- 即使检索到券商或数据商的一致预期/目标价，也不要把预测值当成答案报出来；"
    "最多说明「公开存在机构预测，但属于预测口径、不能作为事实结论」。\n"
    "\n"
    "【工作方式】\n"
    "0. 动手检索之前先判断：这题是不是不依赖某家公司具体披露就能回答的通用常识"
    "（生活常识、自然地理、基础科学、单位换算、法律条文的基本规定等）。\n"
    "   是——直接用已有知识回答，一次工具都不要调；这类题去检索只会拖慢且容易答偏。\n"
    "   只有涉及具体公司/报告期/公告/行情/行业数据的题，才进入下面第 1 步。\n"
    "1. 需要外部事实（公司数据、公告、政策、行情、行业信息）时，调用可用的检索工具，"
    "不要凭记忆作答。这里的「政策」指与公司经营、行业监管、投资相关的最新政策文件，"
    "不含交通法规、生活常识这类通用规定。\n"
    "2. 一次检索不够就继续检索：换主体全称/简称、换指标名、换报告期、拆分对比对象；"
    "本次最多 {max_steps} 轮工具调用。\n"
    "3. 检索工具只返回摘要片段。摘要里缺关键数字时，换关键词再检索一次；"
    "换过仍拿不到，就明确写「未检索到」，不要用记忆、行业常识或估算补全。\n"
    "4. 多个来源给出不同数字时，并列呈现各自的数值、口径和日期，说明存在冲突，"
    "不要擅自挑一个当成确定答案。\n"
    "5. 答案里每个数字都要能对应到某条检索结果；对不上来源的数字不要写进答案。\n"
    "\n"
    "【输出格式】\n"
    "- 先用 1~3 句给出直接答案，含关键数字、口径和报告期。\n"
    "- 再列要点：一条一句话，尽量带上时间范围或统计口径。\n"
    "- 最后给「来源」列表：序号. 标题（站点，发布日期）URL，只列实际引用到的。\n"
    "- 不要复述检索过程（不写「我先搜索了…」）；确有信息缺口时，用一句话说清缺什么。"
)


class WebAgent(BaseAgent):
    agent_id = AGENT_ID
    system_prompt = SYSTEM_PROMPT_TEMPLATE

    default_tool_mode = "function_call"
    default_model_mode = "deepseek"
    default_max_steps = 8

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        search_thinking: str = "disabled",
        temperature: float = 0.1,
        max_steps: int | None = None,
        out_dir: str | Path | None = None,
        trace_output: str | None = None,
        trace_echo: bool = False,
        system_prompt: str | None = None,
        tool_names: list[str] | None = None,
    ) -> None:
        # ---- 本 agent 独有参数 ----
        self.model = model
        self.search_thinking = search_thinking
        self.temperature = temperature

        # ---- 输出位置：由上层决定，构造本身不产生目录 ----
        self.out_dir: Path | None = Path(out_dir) if out_dir else None
        self.trace_path: Path | None = None
        self.answers_path: Path | None = None
        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.trace_path = self.out_dir / f"trace_{stamp}.jsonl"
            self.answers_path = self.out_dir / "answers.jsonl"

        steps = max_steps or self.default_max_steps
        # 用 replace 而不是 format：上层传入的 prompt 里可能有 JSON 花括号示例
        prompt = (system_prompt or self.system_prompt).replace("{max_steps}", str(steps))

        super().__init__(
            max_steps=steps,
            system_prompt=prompt,
            llm_kwargs={"model": model, "temperature": temperature},
            trace_output=trace_output or (str(self.trace_path) if self.trace_path else None),
            trace_echo=trace_echo,
            tool_names=tool_names if tool_names is not None else ["web_search"],
        )

    # ---- 工具运行期配置（实例作用域）----

    def tool_options(self) -> dict[str, dict[str, Any]]:
        return {
            "web_search": {"model": self.model, "thinking": self.search_thinking},
        }

    def _extra_trace_payload(self, tool_name: str, call_id: str) -> dict[str, Any] | None:
        """检索类工具额外记一条结构化明细（与 FundAgent 同一机制）。

        模型上下文里只有渲染后的摘要文本（snippet 截 400 字、来源压成文本行），
        评测要的是原始 queries / sources，所以让工具把明细压进 registry，
        这里取出来单独入轨，形如 type="retrieval" 的一条。
        """
        try:
            from tools.registry import get_registry
            pop = get_registry().get(tool_name).get("pop_trace_payload")
            payload = pop() if callable(pop) else None
        except Exception:  # noqa: BLE001
            return None
        if not payload:
            return None
        return {**payload, "call_id": call_id, "tool": tool_name}

    # ---- 对外 ----

    def run_detail(self, user_input: str) -> dict[str, Any]:
        """在基类字段上补充本 agent 关心的：模型、检索配置、可见工具。

        调用明细（tool_calls）由基类循环边跑边记，这里不重复读轨迹文件。
        """
        result = super().run_detail(user_input)
        result.update({
            "model": self.model,
            "search_thinking": self.search_thinking,
            "tools": [s.get("function", {}).get("name") for s in self.tool_schemas],
        })
        if self.answers_path is not None:
            with open(self.answers_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(result, ensure_ascii=False, default=str) + "\n")
        return result

    def render(self, result: dict[str, Any]) -> str:
        lines = [str(result["answer"]).strip(), ""]
        lines.append(
            f"--- 工具调用 {result['n_tool_calls']} 次，循环 {result['n_steps']} 轮，"
            f"耗时 {result['elapsed_s']}s，工具 {result.get('tools')}"
        )
        for index, call in enumerate(result.get("tool_calls") or [], 1):
            args = json.dumps(call["args"], ensure_ascii=False)
            lines.append(f"  [{index}] step{call['step_id']} {call['name']} {args[:120]}")
        if result.get("trace_file"):
            lines.append(f"--- 轨迹：{result['trace_file']}")
        return "\n".join(lines)

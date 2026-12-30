"""
通用 ReAct 引擎（主 agent 与 subagent 共用，区别只在工具集）。

和 market_research 那版的两个改动，都是踩过的坑：

1. **max_tokens 分档 + 截断续写**。
   那版所有步骤都用 768，最终报告也被卡在 768，实测两次产物都断在句中
   （1,317 / 1,280 字符）。这里默认 2500，并且检查 finish_reason：
   撞 length 就带着已有内容再请求一次「从断点继续」，最多续 2 次。

2. **解析顺序先 Action 后兜底**。
   ReAct 模型经常在拿到工具结果后直接写报告、不带 "Final Answer:" 前缀。
   如果先匹配 Final Answer 再匹配 Action，一旦模型同时输出了 Action 和报告，
   就会丢掉 Action。这里先看有没有 Action，没有再当 Final Answer。
"""
import json
import logging
import re
import time
from typing import Callable, Optional

from llm_client import llm_chat

logger = logging.getLogger(__name__)

# 输出格式契约。**单独抽出来，永远追加到 system prompt 末尾**，不被 persona 替换掉。
#
# 为什么必须这样做：主 agent 传了自己的 MAIN_SYSTEM，而构造函数是
# `system_prompt or REACT_SYSTEM`——persona 一传进来，格式说明就整个没了。
# 实测后果是模型退回它训练里更熟的 <tool_call>{"name":...}</tool_call> XML，
# 解析器认不出，整段被当成 Final Answer，一轮就结束了，工具一次没调。
# 格式是引擎的契约，不是人格的一部分，所以不能让人格有机会删掉它。
FORMAT_SPEC = """
严格按下面格式输出，每轮只做一件事：

Thought: 你的推理（还缺什么信息）
Action: 工具名
Action Input: 工具参数

工具执行后会返回 Observation。收集够了就这样收尾：

Thought: 信息已经足够
Final Answer: 完整回答（用 Markdown，关键数字要标出来源工具）

规则：
- Action 必须是上面列出的工具名之一，不要自创
- Action Input 只写参数本身，不要加引号或解释
- 每轮只调用一个工具，等 Observation 再决定下一步
- **禁止输出 <tool_call> 标签或 JSON 对象来调用工具**。只认上面那三行纯文本格式，
  写成 XML/JSON 会被当成普通文本，工具不会被调用，这一轮就白费了
- 数字必须来自工具结果，不要凭记忆编造 Dota2 数据"""

REACT_SYSTEM = """你是 Dota2 数据分析助手，可以通过工具查询 OpenDota 的真实数据。

可用工具：
{tools_desc}"""


def build_tools_desc(tools: dict) -> str:
    return "\n".join(f"- {name}: {desc}" for name, (fn, desc) in tools.items())


class ReActLoop:
    def __init__(self, agent_name: str, tools: dict, max_steps: int = 6,
                 system_prompt: Optional[str] = None, max_tokens: int = 2500):
        self.agent_name = agent_name
        self.tools = tools
        self.max_steps = max_steps
        self.max_tokens = max_tokens
        self._system_template = system_prompt or REACT_SYSTEM
        self.trace: list[dict] = []

    # ── 主循环 ────────────────────────────────────────────────────────────────

    def run(self, question: str, on_step: Callable = None,
            shared_state: dict = None) -> dict:
        self.trace = []
        t0 = time.time()
        # 格式段无条件追加。persona 里如果自己写了格式说明也没关系，重复一次只会更稳。
        system = (self._system_template.format(tools_desc=build_tools_desc(self.tools))
                  + "\n" + FORMAT_SPEC)
        history = f"Question: {question}\n\n"
        final_answer = ""
        truncated = False

        for step_idx in range(self.max_steps):
            llm_out, hit_limit = self._complete(system, history)
            truncated = truncated or hit_limit
            thought, action, action_input = self._parse(llm_out)

            step = {"idx": step_idx, "agent": self.agent_name, "thought": thought,
                    "action": action, "action_input": action_input,
                    "observation": None, "final": False}

            if action == "Final Answer":
                step["final"] = True
                final_answer = action_input
                if hit_limit:
                    final_answer += "\n\n---\n⚠️ 输出达到长度上限，以上内容可能不完整。"
                self.trace.append(step)
                if on_step:
                    on_step(step)
                break

            # 先发一次「已决定要做什么」，让前端马上看到决策（不用等工具返回）
            if on_step:
                on_step(step)

            observation = self._exec_tool(action, action_input, shared_state)

            step["observation"] = observation
            step["done"] = True
            self.trace.append(step)
            if on_step:
                on_step(step)

            # Observation 截断后再进历史：完整结果留在 trace 里给前端看
            history += llm_out + f"Observation: {observation[:1800]}\n"
        else:
            last_obs = (self.trace[-1].get("observation") or "") if self.trace else ""
            final_answer = ("已达到最大步数，未能得出结论。\n\n"
                            f"最后一次工具返回：\n{last_obs[:800]}")
            step = {"idx": self.max_steps, "agent": self.agent_name,
                    "thought": "达到步数上限", "action": "Final Answer",
                    "action_input": final_answer, "observation": None, "final": True}
            self.trace.append(step)
            if on_step:
                on_step(step)

        return {"final_answer": final_answer, "trace": self.trace,
                "duration": round(time.time() - t0, 2), "truncated": truncated}

    # ── LLM 调用 + 截断续写 ───────────────────────────────────────────────────

    def _complete(self, system: str, history: str) -> tuple[str, bool]:
        """返回 (完整输出, 是否撞过长度上限)。撞了就续写，最多两次。"""
        r = llm_chat(system, history, temperature=0.0,
                     max_tokens=self.max_tokens, stop=["Observation:"])
        text = r["content"]
        hit = r["finish_reason"] == "length"
        if not hit:
            return text, False

        for _ in range(2):
            logger.info(f"{self.agent_name} 撞长度上限，续写")
            cont = llm_chat(
                system,
                history + text + "\n\n（上一条输出因长度限制被截断，"
                "请紧接着断点继续输出，不要重复已写过的内容，也不要重新开始）",
                temperature=0.0, max_tokens=self.max_tokens, stop=["Observation:"])
            text += cont["content"]
            if cont["finish_reason"] != "length":
                return text, True
        return text, True

    # ── 解析 ──────────────────────────────────────────────────────────────────

    def _parse(self, text: str) -> tuple[str, str, str]:
        text = text or ""
        thought = ""
        m = re.search(r"Thought:\s*(.*?)(?=\n\s*Action:|\n\s*Final Answer:|$)", text, re.S)
        if m:
            thought = m.group(1).strip()
            # thought 里若混进了 <tool_call> 尾巴要摘掉，否则前端展示会带一坨 JSON
            thought = re.sub(r"<tool_call>.*?</tool_call>", "", thought, flags=re.S).strip()[:400]

        # 先找 Action。只有明确没有 Action 时才把整段当 Final Answer，
        # 否则「模型先写 Action 又顺带写了报告」会把 Action 丢掉。
        ma = re.search(r"Action:\s*([^\n]+)", text)
        if ma:
            action = ma.group(1).strip().strip("`'\"")
            mi = re.search(r"Action Input:\s*(.*?)(?=\n\s*(?:Thought:|Action:|Final Answer:)|$)",
                           text, re.S)
            action_input = mi.group(1).strip().strip("`'\"") if mi else ""
            # Final Answer 也可能和 Action 同时出现（模型抢跑），Action 优先
            return thought, action, action_input

        mfa = re.search(r"Final Answer:\s*(.*)", text, re.S)
        if mfa:
            return thought, "Final Answer", mfa.group(1).strip()

        # 兜底：模型偶尔会退回 <tool_call>{"name":..,"arguments":{..}}</tool_call>。
        # 格式契约已经禁止了，但真发生时不该让整轮作废（白花一次 LLM 调用），
        # 所以这里认下来。注意必须排在 Final Answer 之后、整段兜底之前。
        xml = self._parse_tool_call_xml(text)
        if xml:
            return thought, xml[0], xml[1]

        if text.strip():
            return thought or "直接给出回答", "Final Answer", text.strip()
        return thought, "", ""

    @staticmethod
    def _parse_tool_call_xml(text: str) -> tuple[str, str] | None:
        """从 <tool_call>{json}</tool_call> 里取出 (工具名, 参数字符串)。取不到返回 None。"""
        m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S)
        if not m:
            return None
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            return None
        name = obj.get("name") or obj.get("tool") or ""
        if not name:
            return None
        args = obj.get("arguments", obj.get("args", {}))
        if isinstance(args, dict):
            # 单参数工具（account_id / 英雄名）只把值交出去，多参数用逗号串起来，
            # 和 Action Input 的纯文本约定保持一致。
            vals = [str(v) for v in args.values() if v is not None]
            arg = ", ".join(vals) if len(vals) > 1 else (vals[0] if vals else "")
        else:
            arg = str(args)
        return str(name).strip(), arg.strip()

    # ── 工具执行 ──────────────────────────────────────────────────────────────

    def _exec_tool(self, action: str, action_input: str, shared_state: dict) -> str:
        if action not in self.tools:
            return (f"工具 {action!r} 不存在。可用工具：{list(self.tools.keys())}。"
                    "请换一个，或直接给 Final Answer。")
        fn, _ = self.tools[action]
        try:
            return str(fn(action_input, shared_state=shared_state))
        except Exception as e:
            logger.exception(f"工具 {action} 执行失败")
            return f"工具执行出错：{type(e).__name__}: {str(e)[:160]}"


# ── 自测：不接 LLM，只验解析 ──────────────────────────────────────────────────
if __name__ == "__main__":
    loop = ReActLoop("t", tools={"x": (lambda a, **k: "", "测试工具")})
    cases = [
        "Thought: 需要查玩家\nAction: resolve_player\nAction Input: Miracle-",
        "Thought: 够了\nFinal Answer: 答案是 42",
        "Action: player_heroes\nAction Input: 70388657\nFinal Answer: 顺便给个结论",
        'Thought: 先打分\n<tool_call>{"name": "recommend_heroes", "arguments": {"account_id": 70388657}}</tool_call>',
        "直接一段没有格式的报告",
        "",
    ]
    for c in cases:
        print(repr(c[:40]), "→", loop._parse(c))

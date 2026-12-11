"""
带会话记忆的 Function Calling 版 ReAct Agent（多轮对话）

与 react_function_calling.py 的关系：
  **不改动原文件**。本文件独立实现，只复用它的 FC_SYSTEM_PROMPT 和 tools 模块。
  原文件是「一问一答」的教学版：每次 run() 都从空 messages 开始，
  问题之间没有任何关联。本文件补上「会话」这一层。

为什么不能直接给 run() 传历史：
  run(question, max_steps) 内部第一行就是 messages = [system, user]，
  签名里没有历史入口。要复用只能改原文件 —— 而用户明确要求不动，
  所以这里重写循环。核心逻辑与原版一致，差异只有三点：
    1. 循环跑在「历史 + 本轮」的副本上，而不是空列表
    2. 结束后把本轮轨迹按记忆策略写回历史
    3. 记录每轮的 token 消耗，便于观察上下文膨胀

会话记忆的三种策略（memory 参数）：
  - "full"     保留本轮完整轨迹（含 tool 消息、完整 Observation）。
               信息最全，但 rag_search 一次能返回 8840 字，
               两三轮就能把上下文撑爆，不推荐。
  - "summary"  默认。保留 tool_calls 结构和 Observation，但**截断**到
               obs_max_chars 字。既让模型知道「上轮查过什么、查到什么」，
               又不会失控。
  - "answer"   只保留 user + 最终答案，丢掉全部工具轨迹。
               最省 token，但用户追问「那五粮液呢」时模型不知道茅台是多少。

为什么要截断 Observation 而不是丢掉：
  金融追问的典型形态是「那它呢」「这个数哪来的」「换成 2022 年呢」，
  这些都需要历史里的**具体数字**。只留最终答案会丢数；
  留全文会爆上下文。截断是折中。

跨轮 reasoning_content 的处理（踩过的坑）：
  DeepSeek 思考模式下，**同一轮 ReAct 循环内**的 assistant 消息必须回传
  reasoning_content，否则 API 报 400「must be passed back」。
  所以循环内部用 pydantic 对象 append（messages.append(msg)），不能手工拼 dict。
  但**跨轮历史**里不需要（也不需要保留），所以写回历史时转成普通 dict，
  只留 role/content/tool_calls —— 这样历史可 JSON 序列化、可存盘、可恢复。

使用方式：
  python react_fc_memory.py                       # 交互模式，Ctrl-D 退出
  python react_fc_memory.py --ask "茅台2023年毛利率？"
  python react_fc_memory.py --ask "茅台2023年毛利率？" --ask "那五粮液呢？"
  python react_fc_memory.py --memory answer --ask "..." --ask "..."

环境变量：
  DEEPSEEK_API_KEY  必需
  AGENT_MODEL       可选，默认 deepseek-v4-flash
"""

import os
import sys
import json
import time
import argparse
import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# 本项目没有 .env。若当前环境没 export DEEPSEEK_API_KEY，
# 就从同级的「序列标注项目/.env」借一个，方便直接跑。
# 已经 export 过的优先，不会被覆盖（load_dotenv 默认 override=False）。
if not os.getenv("DEEPSEEK_API_KEY"):
    _SHARED_ENV = r"D:\project\序列标注项目\.env"
    if os.path.exists(_SHARED_ENV):
        try:
            from dotenv import load_dotenv
            load_dotenv(_SHARED_ENV)
        except ImportError:
            pass

from llm_client import MAX_TOKENS, MODEL, get_client  # noqa: E402
from tools import TOOLS_MAP, TOOLS_SCHEMA            # noqa: E402
from react_function_calling import FC_SYSTEM_PROMPT  # noqa: E402


# ── 多轮场景的 System Prompt ──────────────────────────────────────────────────
# 在原 FC prompt 后面追加多轮规则。不动原常量，只做拼接。
MEMORY_RULES = """
多轮对话规则（比单轮多出来的部分）：
- 用户可能用「它」「那家」「刚才那个」「这个数据」等指代前文，
  请结合对话历史理解指代对象，不要重新问用户。
- 历史里已经查到的数据直接引用，**不要重复调用同样的工具和参数**。
- 如果用户问「哪来的」「怎么算的」，依据历史里的工具调用记录回答，
  不要编造新的数据来源。
- 只有在历史数据不足时才调用工具。
"""

MEMORY_SYSTEM_PROMPT = FC_SYSTEM_PROMPT.rstrip() + "\n" + MEMORY_RULES


# ── 工具函数 ──────────────────────────────────────────────────────────────────

def _truncate(text: str, limit: int) -> str:
    """截断 Observation。超长时保留头部并标注被截掉多少字。"""
    if not text:
        return ""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[已截断，原长 {len(text)} 字]"


def _slim_assistant(msg) -> dict:
    """
    把 pydantic 的 assistant 消息转成可 JSON 序列化的 dict。

    故意**不保留 reasoning_content**：
      - 跨轮历史不需要它（API 只要求同一轮循环内回传）
      - 它可能很长（实测单条 78~708 字），留着纯属浪费上下文
    tool_calls 必须保留：下一轮的 tool 消息要靠 tool_call_id 对应上。
    """
    out = {"role": "assistant", "content": msg.content or ""}
    if msg.tool_calls:
        out["tool_calls"] = [
            {
                "id":   tc.id,
                "type": "function",
                "function": {
                    "name":      tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in msg.tool_calls
        ]
    return out


def _tool_msg(tool_call_id: str, observation: str, obs_max_chars: int) -> dict:
    return {
        "role":         "tool",
        "tool_call_id": tool_call_id,
        "content":      _truncate(str(observation), obs_max_chars),
    }


# ── 会话 ──────────────────────────────────────────────────────────────────────

class ChatSession:
    """
    一个会话 = 一份 messages 历史 + 若干轮问答记录。

    用法：
        s = ChatSession()
        r1 = s.ask("茅台2023年毛利率是多少？")
        r2 = s.ask("那五粮液呢？")        # 能理解「那」指五粮液
        print(r2["answer"])
        s.save("session.json")            # 可选：存盘
    """

    def __init__(
        self,
        system_prompt: str = MEMORY_SYSTEM_PROMPT,
        memory: str = "summary",
        obs_max_chars: int = 400,
        max_history_turns: int = 8,
        max_steps: int = 10,
        verbose: bool = False,
    ):
        if memory not in ("full", "summary", "answer"):
            raise ValueError(f"memory 只能是 full / summary / answer，收到 {memory!r}")

        self.system_prompt      = system_prompt
        self.memory             = memory
        self.obs_max_chars      = obs_max_chars
        self.max_history_turns  = max_history_turns
        self.max_steps          = max_steps
        self.verbose            = verbose

        self.messages: list[dict] = [{"role": "system", "content": system_prompt}]
        self.turns:    list[dict] = []      # 每轮的结构化记录（含 token 统计）
        self._created_at = datetime.datetime.now()

    # ── 核心：问一轮 ──────────────────────────────────────────────────────────

    def ask(self, question: str, on_step=None) -> dict:
        """
        提一个问题，跑完整的 ReAct 循环，把结果并入历史。

        参数：
          on_step  可选回调，每产生一步就调用一次，用于流式推送到前端。
                   会在**工作线程**里被调用，回调内部若要操作 asyncio 对象，
                   必须自己走 loop.call_soon_threadsafe。
                   收到的事件形如 {"type": "action"|"final"|"max_steps", ...}。

        返回：
          {
            "question": str,
            "answer":   str,
            "rounds":   int,          # 有工具调用的轮数
            "tool_calls": [ {name, args, observation(截断), elapsed} ],
            "steps":    [ ... ],      # 每步明细，给 CLI 打印用
            "usage":    {prompt_tokens, completion_tokens, total_tokens},
            "elapsed_s": float,
          }
        """
        client = get_client()

        # 工作副本：历史 + 本轮提问。循环里的增删只影响副本。
        working = list(self.messages)
        working.append({"role": "user", "content": question})

        # 本轮产生的轨迹，结束后按记忆策略并入历史
        turn_trace: list[dict] = []          # 只存 dict（可序列化）
        steps:      list[dict] = []
        tool_calls: list[dict] = []
        usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        t_start = time.time()
        answer  = ""
        rounds  = 0

        # full 策略不截断 Observation；其余策略截断到 obs_max_chars
        obs_limit = 10 ** 9 if self.memory == "full" else self.obs_max_chars

        for step in range(1, self.max_steps + 1):
            t_llm = time.time()
            resp = client.chat.completions.create(
                model=MODEL,
                messages=working,
                tools=TOOLS_SCHEMA,
                tool_choice="auto",
                temperature=0,
                max_tokens=MAX_TOKENS,
            )
            llm_elapsed = round(time.time() - t_llm, 2)

            if resp.usage:
                usage_total["prompt_tokens"]     += resp.usage.prompt_tokens or 0
                usage_total["completion_tokens"] += resp.usage.completion_tokens or 0
                usage_total["total_tokens"]      += resp.usage.total_tokens or 0

            msg    = resp.choices[0].message
            reason = resp.choices[0].finish_reason

            # 关键：循环内部必须 append pydantic 对象。
            # 手工拼 dict 会丢掉 reasoning_content，思考模式下 API 直接 400：
            #   The reasoning_content in the thinking mode must be passed back to the API.
            working.append(msg)

            thought = getattr(msg, "reasoning_content", None) or ""

            # 模型决定直接回答
            if reason == "stop" or not msg.tool_calls:
                answer = msg.content or "（模型返回空内容）"
                steps.append({
                    "step": step, "type": "final",
                    "thought": thought, "answer": answer,
                    "llm_elapsed": llm_elapsed,
                })
                turn_trace.append(_slim_assistant(msg))
                if on_step:
                    on_step({"type": "final", "step": step,
                             "thought": thought, "answer": answer,
                             "llm_elapsed": llm_elapsed})
                break

            # 模型请求调用工具（可能一次多个）
            rounds += 1
            for tc in msg.tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    args = {}

                t_tool = time.time()
                fn = TOOLS_MAP.get(name)
                if fn is None:
                    observation = f"未知工具 '{name}'"
                else:
                    try:
                        observation = fn(**args)
                    except TypeError as e:
                        observation = f"工具参数错误: {e}"
                tool_elapsed = round(time.time() - t_tool, 2)

                tm = _tool_msg(tc.id, observation, obs_limit)
                working.append(tm)
                turn_trace.append(tm)

                steps.append({
                    "step": step, "type": "action",
                    "thought": thought, "action": name,
                    "action_input": args,
                    "observation": str(observation),
                    "llm_elapsed": llm_elapsed,
                    "tool_elapsed": tool_elapsed,
                })
                tool_calls.append({
                    "name": name, "args": args,
                    "observation": _truncate(str(observation), obs_limit),
                    "elapsed_s": tool_elapsed,
                })
                if on_step:
                    on_step({"type": "action", "step": step,
                             "thought": thought, "action": name,
                             "action_input": args,
                             "observation": str(observation)[:600],
                             "tool_elapsed": tool_elapsed})

            # assistant(tool_calls) 要进历史，否则下一轮的 tool 消息没有对应项
            turn_trace.insert(len(turn_trace) - len(msg.tool_calls),
                              _slim_assistant(msg))
        else:
            # for-else：循环正常走完都没 break，说明撞了 max_steps
            answer = f"已达最大步数 {self.max_steps}，未能得出最终答案"
            steps.append({"step": self.max_steps + 1, "type": "max_steps",
                          "answer": answer})
            if on_step:
                on_step({"type": "max_steps", "answer": answer})

        elapsed = round(time.time() - t_start, 2)

        # 本轮记录
        record = {
            "turn":      len(self.turns) + 1,
            "question":  question,
            "answer":    answer,
            "rounds":    rounds,
            "tool_calls": tool_calls,
            "steps":     steps,
            "usage":     usage_total,
            "elapsed_s": elapsed,
            "time":      datetime.datetime.now().isoformat(timespec="seconds"),
        }
        self.turns.append(record)

        # 并入历史
        self._commit(question, turn_trace, answer)
        return record

    # ── 记忆写回 ──────────────────────────────────────────────────────────────

    def _commit(self, question: str, trace: list[dict], answer: str) -> None:
        """
        把本轮轨迹按策略并入 self.messages。

        注意 turn_trace 的顺序已经是 [assistant(tool_calls), tool, assistant(tool_calls), tool, ..., assistant(final)]，
        直接 extend 即可保持协议合法（tool 消息紧跟对应的 assistant）。
        """
        self.messages.append({"role": "user", "content": question})

        if self.memory == "answer":
            # 只留最终答案，丢掉全部工具轨迹
            self.messages.append({"role": "assistant", "content": answer})

        elif self.memory == "summary":
            # 保留轨迹，Observation 已在 ask() 里按策略截断过
            self.messages.extend(trace)

        else:  # full
            # 与 summary 的区别只在于 ask() 里没截断 Observation，这里同样是整段 extend
            self.messages.extend(trace)

        self._enforce_turn_limit()

    def _enforce_turn_limit(self) -> None:
        """
        控制历史长度：超过 max_history_turns 就丢掉最早的整轮。

        「整轮」的边界怎么找：user 消息是每轮的起点，
        system 是第 0 条不动。所以切掉从第 1 条 user 到下一个 user 之前的内容。
        """
        user_idx = [i for i, m in enumerate(self.messages) if m["role"] == "user"]
        # user 条数 = 已完成轮数（本轮的 user 也在里面）
        while len(user_idx) > self.max_history_turns:
            start = user_idx[0]
            # 下一轮的起点
            end = user_idx[1] if len(user_idx) > 1 else len(self.messages)
            del self.messages[start:end]
            user_idx = [i for i, m in enumerate(self.messages) if m["role"] == "user"]

    # ── 工具方法 ──────────────────────────────────────────────────────────────

    def reset(self) -> None:
        """清空历史，但保留配置。"""
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self.turns = []

    @property
    def total_usage(self) -> dict:
        t = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        for r in self.turns:
            for k in t:
                t[k] += r["usage"].get(k, 0)
        return t

    def context_chars(self) -> int:
        """当前历史的总字符数，用来观察上下文膨胀。"""
        return sum(len(json.dumps(m, ensure_ascii=False)) for m in self.messages)

    def save(self, path: str) -> None:
        """存盘。只存可序列化部分（历史 + 轮次记录），不含 client。"""
        data = {
            "created_at": self._created_at.isoformat(timespec="seconds"),
            "saved_at":   datetime.datetime.now().isoformat(timespec="seconds"),
            "config": {
                "memory":            self.memory,
                "obs_max_chars":     self.obs_max_chars,
                "max_history_turns": self.max_history_turns,
                "max_steps":         self.max_steps,
                "model":             MODEL,
            },
            "messages": self.messages,
            "turns":    self.turns,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "ChatSession":
        """从存盘文件恢复。配置按存盘时的来，除非调用方显式改。"""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        cfg = data.get("config", {})
        s = cls(
            memory=cfg.get("memory", "summary"),
            obs_max_chars=cfg.get("obs_max_chars", 400),
            max_history_turns=cfg.get("max_history_turns", 8),
            max_steps=cfg.get("max_steps", 10),
        )
        s.messages = data.get("messages", s.messages)
        s.turns    = data.get("turns", [])
        return s


# ── CLI ───────────────────────────────────────────────────────────────────────

COLORS = {
    "thought": "\033[36m", "action": "\033[33m", "obs": "\033[32m",
    "final":   "\033[35m", "error":  "\033[31m", "dim": "\033[90m",
    "reset":   "\033[0m",
}


def _c(color: str, text: str) -> str:
    return f"{COLORS[color]}{text}{COLORS['reset']}"


def _print_turn(rec: dict, verbose: bool = False) -> None:
    print(f"\n{'='*66}")
    print(f"第 {rec['turn']} 轮 · 问题: {rec['question']}")
    print(f"{'='*66}")

    for st in rec["steps"]:
        if st["type"] == "action":
            if verbose and st.get("thought"):
                print(_c("thought", f"🧠 Thought: {st['thought'][:300]}"))
            print(_c("action", f"🔧 {st['action']}"
                               f"({json.dumps(st['action_input'], ensure_ascii=False)})"))
            print(_c("obs", f"👁  {st['observation'][:200]}"))
        elif st["type"] in ("final", "max_steps"):
            if verbose and st.get("thought"):
                print(_c("thought", f"🧠 Thought: {st['thought'][:300]}"))
            print(_c("final", f"\n✅ {st['answer']}"))

    u = rec["usage"]
    print(_c("dim", f"\n— {rec['rounds']} 轮工具 / {len(rec['tool_calls'])} 次调用"
                    f" / {rec['elapsed_s']}s"
                    f" / tokens {u['prompt_tokens']}+{u['completion_tokens']}"))


def main():
    ap = argparse.ArgumentParser(description="带会话记忆的 FC 版 ReAct Agent")
    ap.add_argument("--ask", action="append", default=None,
                    help="提问，可重复多次模拟多轮；不给则进入交互模式")
    ap.add_argument("--memory", choices=["full", "summary", "answer"],
                    default="summary")
    ap.add_argument("--obs-max-chars", type=int, default=400)
    ap.add_argument("--max-history-turns", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--load",  default=None, help="从存盘的会话恢复")
    ap.add_argument("--save",  default=None, help="结束后存盘路径")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    session = ChatSession.load(args.load) if args.load else ChatSession(
        memory=args.memory,
        obs_max_chars=args.obs_max_chars,
        max_history_turns=args.max_history_turns,
        max_steps=args.max_steps,
    )
    session.verbose = args.verbose

    # 批量模式
    if args.ask:
        for q in args.ask:
            _print_turn(session.ask(q), args.verbose)
        u = session.total_usage
        print(f"\n{'='*66}")
        print(f"共 {len(session.turns)} 轮 · 累计 tokens "
              f"{u['prompt_tokens']}+{u['completion_tokens']}={u['total_tokens']}"
              f" · 上下文 {session.context_chars()} 字符")
        if args.save:
            session.save(args.save)
            print(f"会话已存盘: {args.save}")
        return

    # 交互模式
    print(_c("dim", f"带记忆的 ReAct 会话（memory={session.memory}）。"
                    f"输入 exit 退出，reset 清空历史，save <path> 存盘。"))
    while True:
        try:
            q = input("\n你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in ("exit", "quit"):
            break
        if q.lower() == "reset":
            session.reset()
            print(_c("dim", "历史已清空。"))
            continue
        if q.lower().startswith("save "):
            session.save(q[5:].strip())
            print(_c("dim", f"已存盘: {q[5:].strip()}"))
            continue

        try:
            _print_turn(session.ask(q), args.verbose)
        except Exception as e:
            print(_c("error", f"出错: {type(e).__name__}: {e}"))

    if session.turns:
        u = session.total_usage
        print(_c("dim", f"\n共 {len(session.turns)} 轮 · tokens {u['total_tokens']}"
                        f" · 上下文 {session.context_chars()} 字符"))


if __name__ == "__main__":
    main()

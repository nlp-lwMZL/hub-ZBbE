"""
主 agent + 并行 subagent 编排。

范式沿用 market_research_subagents（动态 Orchestrator-Workers），但工具换成了
OpenDota 数据接口，并且多了一层「共享事实」：

  主 agent 先用 resolve_player 把昵称确定成 account_id，写进 shared_state["facts"]；
  派发时把 facts 拼进每个子 agent 的问题里。否则 3 个子 agent 会各自去 /search 一遍，
  既浪费限速额度，还可能解析成三个不同的人（同名玩家有 50 个）。

工具分工：
  - 事实类工具（overview / heroes / winrates / counters）：查数据
  - recommend_heroes：**在代码里算分**，不让模型自己算——LLM 做加权平均必翻车
  - dispatch_subagents：把「多侧面调查」拆出去并行，各自出结论，主 agent 综合
"""
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable

import tools
from react_loop import ReActLoop

logger = logging.getLogger(__name__)

MAIN_SYSTEM = """你是 Dota2 数据分析助手，用 OpenDota 的真实数据回答问题。

可用工具：
{tools_desc}

【决策原则】
1. 身份优先：问到具体玩家而手上没有 account_id 时，先 resolve_player。
   返回多个候选就把候选连队伍列给用户选，不要猜。
2. 数据只来自工具。胜率、排名、推荐分都由工具算好，你只做解释和综合。
   查不到（隐私设置、样本不足）就照实说，不要用印象补；工具**报错**时最多换个参数
   或换个工具再试一次，同一个调用不要重试三遍——接口挂了重试也是挂。
3. 派发的唯一判据是**能否拆成 2 个以上互不依赖的子任务**，与问题听起来复不复杂无关：
   - 拆不出来（一个人、一个英雄、一件事实）→ 直接调工具，不要派发；
   - 拆得出来（多个玩家 / 几件互不相关的事）→ 必须派发，一个子任务一个子 agent；
   - 子课题里写清关键参数（如 account_id），不要指望子 agent 自己认人。
4. 推荐类问题（该练什么、该玩什么、怎么选）：先调 recommend_heroes 拿打分表，
   再派子 agent 补对位和版本背景。打分与派发缺一不可，也不要自己估权重。
5. 子课题必须自包含：写成一句能独立执行的话，不要出现「上面那个」「接着查」。

【示例】可拆分的多任务
Question: <玩家A> 和 <玩家B> 最近在玩什么英雄，版本热门是谁
Thought: 这是 3 个独立子任务，先把身份各自定下来
Action: resolve_player
Action Input: <玩家A昵称>
Observation: account_id = <idA>
Thought: A 定了，再定 B
Action: resolve_player
Action Input: <玩家B昵称>
Observation: account_id = <idB>
Thought: 身份齐了，拆 3 个子课题并行
Action: dispatch_subagents
Action Input: 查 <idA> 的常玩英雄与胜率 | 查 <idB> 的常玩英雄与胜率 | 查版本热门英雄与胜率
Observation: 并行调研完成：3 个子调研员...
Final Answer: （A 与 B 的英雄池对比 + 版本热门）

【输出】中文，Markdown，结论先行；关键数字标注来源工具。"""


# ── 工具描述：只写一份 ──────────────────────────────────────────────────────
#
# 主 agent 和子 agent 有 5 个重名工具，原来两处各抄一遍描述。这属于最容易腐化的
# 那种重复：改一处忘另一处，提示词里写的和工具实际行为就不一致了，而模型只会
# 照着提示词去调，报错还很难归因。描述本身是提示词的一部分，所以合并到一处。

_DESC = {
    "player_overview": "段位、总场次、近 10 场战绩，参数 account_id",
    "player_heroes": "常玩英雄与胜率，参数 account_id[,top_n]",
    "global_hero_winrates": "全英雄版本胜率榜，参数可空或 bracket 1-8",
    "hero_counters": "英雄克制关系，参数英雄英文名（如 Anti-Mage）",
    "recommend_heroes": "综合个人胜率与版本胜率算推荐分（唯一能算推荐分的工具），"
                        "参数 account_id[,min_games]",
}

# ── 子 agent 的工具集（不能派发，避免无限递归）──────────────────────────────

def _sub_tools() -> dict:
    return {
        "resolve_player": (tools.resolve_player, "昵称/ID → account_id（优先查职业选手库）"),
        **{k: (getattr(tools, k), v) for k, v in _DESC.items()},
    }


def _facts_block(shared_state: dict) -> str:
    """把主 agent 已经确认的玩家拼成一段前置上下文，省掉子 agent 重复解析。"""
    facts = (shared_state or {}).get("facts") or {}
    players = facts.get("players") or []
    if not players and not facts.get("account_id"):
        return ""

    lines = ["【主 agent 已确认的上下文，可直接使用，不要重新查】"]
    if len(players) > 1:
        # 多个玩家必须逐条列清楚，并明确提醒子 agent 只查自己那位。
        # 只给一个 id 的话，两个子 agent 会查成同一个人（这坑踩过）。
        for label, aid in players:
            lines.append(f"{label} → account_id = {aid}")
        lines.append("注意：这里有**多位玩家**，只查你子课题里点名的那一位，不要混用别人的 id。")
    elif players:
        lines.append(f"account_id = {players[0][1]}")
    else:
        lines.append(f"account_id = {facts['account_id']}")
    return "\n".join(lines) + "\n\n"


# ── dispatch_subagents ────────────────────────────────────────────────────────

def _dispatch_subagents(action_input: str, shared_state: dict = None,
                        on_subagent_step: Callable = None,
                        on_subagent_done: Callable = None,
                        on_dispatch: Callable = None,
                        serial: bool = False) -> str:
    """
    action_input: "子课题1 | 子课题2 | ..."（管道分隔）
    serial=True 时串行执行（A/B 对比基线用）。

    返回给主 agent 的汇总文本里每个子结论截断到 600 字：
    完整 trace 留在 shared_state 里给前端看，但不能全塞回主 agent 的 context。
    """
    subtopics = [s.strip() for s in str(action_input or "").split("|") if s.strip()][:4]
    if not subtopics:
        return "没有解析出子课题。请用 | 分隔多个子课题，例如：英雄池分析 | 版本强势英雄"

    shared_state = shared_state if shared_state is not None else {}
    shared_state.setdefault("subagents", {})
    ctx = _facts_block(shared_state)

    defs = []
    for topic in subtopics:
        sid = f"sub_{uuid.uuid4().hex[:6]}"
        sub = ReActLoop(agent_name=sid, tools=_sub_tools(), max_steps=5, max_tokens=1800)
        defs.append((sid, sub, topic))

    dispatch_info = {"subtopics": subtopics, "subagent_ids": [s for s, _, _ in defs]}
    shared_state.setdefault("dispatches", []).append(dispatch_info)
    if on_dispatch:
        on_dispatch(dispatch_info)

    t0 = time.time()
    results = {}

    def _run_one(sid, sub, topic):
        return sid, sub.run(topic + "\n\n" + ctx if ctx else topic,
                            on_step=(lambda step, sid=sid: on_subagent_step(sid, step)
                                     if on_subagent_step else None))

    if serial:
        for sid, sub, topic in defs:
            sid, res = _run_one(sid, sub, topic)
            results[sid] = (topic, res)
            shared_state["subagents"][sid] = {"subtopic": topic, "trace": res["trace"],
                                              "duration": res["duration"],
                                              "final_answer": res["final_answer"]}
            if on_subagent_done:
                on_subagent_done(sid, res["duration"], topic)
    else:
        with ThreadPoolExecutor(max_workers=len(defs)) as pool:
            futs = {pool.submit(_run_one, sid, sub, topic): sid for sid, sub, topic in defs}
            for fut in as_completed(futs):
                sid, res = fut.result()
                topic = next(t for s, _, t in defs if s == sid)
                results[sid] = (topic, res)
                shared_state["subagents"][sid] = {"subtopic": topic, "trace": res["trace"],
                                                  "duration": res["duration"],
                                                  "final_answer": res["final_answer"]}
                if on_subagent_done:
                    on_subagent_done(sid, res["duration"], topic)

    wall = round(time.time() - t0, 2)
    serial_sum = round(sum(r["duration"] for _, r in results.values()), 2)
    stats = {"n_subagents": len(defs), "wall_clock": wall, "serial_sum": serial_sum,
             "speedup": round(serial_sum / wall, 2) if wall else 0}
    shared_state.setdefault("parallel_stats", []).append(stats)

    parts = [f"【子课题：{topic}】（用时 {r['duration']}s）\n{r['final_answer'][:600]}"
             for sid, (topic, r) in results.items()]
    return (f"并行调研完成：{len(defs)} 个子调研员，wall-clock {wall}s"
            f"（串行需 {serial_sum}s，加速 {stats['speedup']}×）\n\n" + "\n\n".join(parts))


# ── 主流程 ────────────────────────────────────────────────────────────────────

def run_research(question: str, on_main_step: Callable = None,
                 on_subagent_step: Callable = None,
                 on_subagent_done: Callable = None,
                 on_dispatch: Callable = None,
                 serial: bool = False) -> dict:
    shared_state = {"subagents": {}, "dispatches": [], "parallel_stats": [], "facts": {}}

    def dispatch_tool(action_input, shared_state=None):
        return _dispatch_subagents(action_input, shared_state=shared_state or {},
                                   on_subagent_step=on_subagent_step,
                                   on_subagent_done=on_subagent_done,
                                   on_dispatch=on_dispatch,
                                   serial=serial)

    main = ReActLoop(
        agent_name="main",
        tools={
            "resolve_player": (tools.resolve_player, "昵称/SteamID64/account_id → 确定玩家身份（昵称优先在职业选手库匹配，返回队伍信息）"),
            **{k: (getattr(tools, k), v) for k, v in _DESC.items()},
            "dispatch_subagents": (dispatch_tool, "派发多个子调研员并行调查，参数=用 | 分隔的子课题。"
                                                  "涉及多个玩家或几件互不相关的事时用它并行，不要串行自己查"),
        },
        max_steps=8,
        system_prompt=MAIN_SYSTEM,
        max_tokens=3000,
    )
    result = main.run(question, on_step=on_main_step, shared_state=shared_state)
    return {
        "final_answer": result["final_answer"],
        "main_trace": result["trace"],
        "subagents": shared_state["subagents"],
        "parallel_stats": shared_state["parallel_stats"],
        "dispatches": shared_state["dispatches"],
        "truncated": result.get("truncated", False),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    q = "帮我看看 account_id 70388657 适合玩什么英雄"
    r = run_research(q)
    print("主 agent 动作:", [s["action"] for s in r["main_trace"]])
    print("派发次数:", len(r["dispatches"]), "| 子 agent:", len(r["subagents"]))
    print("并行统计:", r["parallel_stats"])
    print("\n报告:\n", r["final_answer"][:600])

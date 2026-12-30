"""派发行为到底由提示词的哪一部分决定？三个变体，只跑一句不含关键词的问题。

背景：把原则 3 从「关键词判据」换成「结构判据」后，同题行为**没有变化**（都派发）。
说明真正起作用的不止那条规则。这里逐个拆开，看行为来自哪里：

  A 关键词判据   —— 换掉原则 3
  B 删掉示例     —— 保留全部原则，只去掉【示例】段
  C 基线         —— 当前线上版本

用法：python tests/ab_dispatch_source.py [变体字母，默认 ABC]
"""
import logging
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
logging.basicConfig(level=logging.ERROR)

import agents
import tools
from react_loop import ReActLoop

Q = "Dendi 和 SumaiL 谁的英雄池更深，顺手看下当前版本什么英雄强势"

PRINCIPLE_RULE = """3. 派发的唯一判据是**能否拆成 2 个以上互不依赖的子任务**，与问题听起来复不复杂无关：
   - 拆不出来（一个人、一个英雄、一件事实）→ 直接调工具，不要派发；
   - 拆得出来（多个玩家 / 几件互不相关的事）→ 必须派发，一个子任务一个子 agent；
   - 子课题里写清关键参数（如 account_id），不要指望子 agent 自己认人。"""

KEYWORD_RULE = """3. 推荐类问题（问题里出现「推荐」「适合玩什么」「该玩什么」「该怎么选」）→ 必须派发。
   其它问题（单一玩家、单一英雄、单一事实）→ 不派发，直接调工具。"""


def strip_example(prompt: str) -> str:
    """删掉整个【示例】段，其它原样保留。"""
    out = re.sub(r"【示例】.*?(?=【输出】)", "", prompt, flags=re.S)
    assert "【示例】" not in out, "示例段没删干净"
    return out


def build_tools():
    calls = []

    def stub_dispatch(action_input, shared_state=None):
        calls.append(str(action_input))
        return "（已派发，本对照实验不执行子 agent）"

    t = {
        "resolve_player": (tools.resolve_player, "昵称/SteamID64/account_id → 确定玩家身份"),
        "player_overview": (tools.player_overview, agents._DESC["player_overview"]),
        "player_heroes": (tools.player_heroes, agents._DESC["player_heroes"]),
        "global_hero_winrates": (tools.global_hero_winrates, agents._DESC["global_hero_winrates"]),
        "hero_counters": (tools.hero_counters, agents._DESC["hero_counters"]),
        "recommend_heroes": (tools.recommend_heroes, agents._DESC["recommend_heroes"]),
        "dispatch_subagents": (stub_dispatch, "派发多个子调研员并行调查，参数=用 | 分隔的子课题"),
    }
    return t, calls


def run_once(prompt: str, tag: str) -> bool:
    shared = {"subagents": {}, "dispatches": [], "parallel_stats": [], "facts": {}}
    t, calls = build_tools()
    loop = ReActLoop(agent_name=tag, tools=t, max_steps=8,
                     system_prompt=prompt, max_tokens=1200)
    res = loop.run(Q, shared_state=shared)
    acts = [s["action"] for s in res["trace"]]
    print(f"  [{tag}] 派发={bool(calls)}  动作={acts}", flush=True)
    return bool(calls)


def main() -> int:
    rounds = 2
    which = sys.argv[1] if len(sys.argv) > 1 else "ABC"
    assert PRINCIPLE_RULE in agents.MAIN_SYSTEM, "原则 3 原文变了，先同步本脚本"

    variants = {
        "A": ("关键词判据", agents.MAIN_SYSTEM.replace(PRINCIPLE_RULE, KEYWORD_RULE)),
        "B": ("删掉示例", strip_example(agents.MAIN_SYSTEM)),
        "C": ("基线（线上）", agents.MAIN_SYSTEM),
    }
    print(f"问题：{Q}\n")
    for k in "ABC":
        if k not in which:
            continue
        name, prompt = variants[k]
        print(f"{k} = {name}（{len(prompt)} 字符）")
        n = sum(run_once(prompt, f"{k}{i+1}") for i in range(rounds))
        print(f"  → 派发 {n}/{rounds}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

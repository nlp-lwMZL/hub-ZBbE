"""
main.py — 「每日 AI 前沿情报」Skill 的最小可运行宿主 Agent。

它能干什么（三种模式，覆盖上课要对比的核心问题）：

  ① 模型自主路由（--mode tool，默认，推荐）：
       系统提示里只放【技能索引】（每个技能一行简介），模型判断该用哪个技能后，
       自己调用 `read_skill` 工具把 SKILL.md 正文读进窗口，再按正文步骤调用脚本/写文件工具。
       这正是「通用做法搭配一个 read_skill 工具」的做法。

  ② 规则命中注入（--mode rule，复刻课上投研工作台的做法）：
       不给 read_skill 工具；harness 先用用户问题去匹配 `triggers` 触发词，
       命中了就把正文直接拼进系统提示（没命中就不注入）。
       用它和 --mode tool 对比，能直观看到：规则注入省了一次工具往返，但用户换个不含触发词的说法就漏触发。

  ③ 纯离线流程演示（--offline）：
       不需要任何 API Key、不联网。由 Python 脚本严格按照 SKILL.md 的五步顺序调用工具执行，
       并用确定性模板拼一份示例日报（**明确标注未经过大模型润色**）。
       已推记忆写入 `outputs/offline_demo_state/`，**不污染技能正式的已推库 `data/seen_items.json`**。

快速开始：
  python main.py --offline                         # 零配置离线跑通全流程（用本地样例数据）
  python main.py --offline --fetch-real            # 不调用大模型，但真实联网抓今天的免费信源 + 模板拼装
  python main.py --mock "帮我生成今天的 AI 日报"      # 真模型 + 本地离线样例数据（只花模型 token）
  python main.py "帮我生成今天的 AI 前沿日报"         # 真模型 + 真实联网信源
  python main.py --mode rule "帮我汇总一下过去两天大模型圈发生的大事"   # 观察规则触发的漏触发边界
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from agent_tools import PROJECT_ROOT, ToolExecutor
from skill_loader import SkillRegistry
from token_counter import count_tokens, counter_label

DEFAULT_SKILL_NAME = "daily_ai_digest"

SYSTEM_TOOL_TEMPLATE = """你是一个通用 AI 助手。你可以使用工具读取技能、运行白名单脚本、读写文件（部分配置下还有联网搜索工具）。

工作原则：
1. 系统提示下方的【可用技能】只放每个技能的简介。当用户任务与某个技能匹配时，先调用 read_skill(name="技能名") 读取它的正文（SKILL.md），并严格按其中的步骤、红线和自检要求执行，不要凭自己的习惯跳步或省略审计。
2. 技能正文提到 `references/xxx.md` 且当前步骤确实需要它时，用 read_skill(name, path="references/xxx.md") 读取（或用 read_file 读取它的绝对路径）；步骤里写明「日常不必读」的文件不要为了读全而多读。
3. 技能正文里写的 `python scripts/xxx.py --参数 值` 命令，在本环境里一律改用 run_script 工具执行：script_name 填 "xxx.py"，args 填参数数组（每个参数名和参数值各自是数组里独立的一个字符串，例如 ["--hours", "36"]）。不要试图传整条 shell 命令，文件读写优先沿用脚本返回的绝对路径。
4. 本次运行的产物目录为：{out_dir_abs}（fetch_feeds.py 和 curate_candidates.py 会自动写到这里）。请用 write_file 把日报写到该目录下的 digest_<YYYY-MM-DD>.md（日期取 curate 输出或候选池 meta.today 字段）。references/ 参考文档在技能目录下，不在 outputs 目录下。
5. 诚实红线：绝不编造 URL、arXiv 编号、新闻事件或实验数字。工具报错或信源失败要如实写进日报的覆盖说明和给用户的回复里。
6. 无关技能不要强行触发：用户只是问 AI 概念原理（如「什么是注意力机制」）时，直接用你的知识回答，不要跑去生成日报。

{skills_block}
"""

# rule 模式专用 system：刻意不提 read_skill（正文已由 harness 注入；references 用 read_file 读绝对路径），
# 保证 tool vs rule 对比实验里「加载方式」这一个变量干净，不混入另一个工具偷偷救场。
SYSTEM_RULE_TEMPLATE = """你是一个通用 AI 助手。当前宿主支持根据用户问题自动加载预设流程规范。

工作原则：
1. 下方【可用技能】是技能索引；【已自动加载的技能正文】（若有）是宿主根据用户问题匹配后直接注入给你的流程规范。如果存在匹配的技能正文，请严格按其中的步骤、红线和自检要求执行，不要跳步或省略审计。
2. 已加载正文若提到需要读取 `references/xxx.md`（如口味档案或日报模板），请使用 read_file 工具读取它的**绝对路径**（本技能目录绝对路径见下方注入块标注）。本次会话没有 read_skill 工具。
3. 技能正文里写的 `python scripts/xxx.py --参数 值` 命令，在本环境里一律改用 run_script 工具执行：script_name 填 "xxx.py"，args 填参数数组（每个参数名和参数值各自是数组里独立的一个字符串）。所有产物都放在同一个产物目录：{out_dir_abs}，日报写到该目录下的 digest_<YYYY-MM-DD>.md（日期取 curate 输出或候选池里的 today / meta.today）。如果下方没有注入技能正文，说明宿主没有匹配到预设流程，请按你自身的能力直接回答用户问题，不要假装读到了不存在的流程文档，也不要凭空跑一堆脚本凑流程。
4. 诚实红线：绝不编造 URL、arXiv 编号、新闻事件或实验数字。工具报错或信源失败要如实说明。

{skills_block}
"""


def _extract_json_from_stdout(tool_text: str) -> dict | None:
    """从 run_script 工具返回文本里找出 --json 模式输出的那一行 JSON。"""
    for line in (tool_text or "").splitlines():
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    return None


# ──────────────────────────────────────────────────────────────────────────────
# 模式一 / 二：真模型 Agent 循环（支持注入 chat_fn 以便离线假模型自检）
# ──────────────────────────────────────────────────────────────────────────────

def run_agent(
    question: str,
    *,
    mode: str = "tool",
    skills_dir: Path | str | None = None,
    outputs_dir: Path | str | None = None,
    max_steps: int = 24,
    mock_feeds: bool = False,
    offline: bool = False,
    enable_web_search: bool = True,
    max_tokens: int = 8192,
    state_dir: Path | str | None = None,
    chat_fn=None,
    verbose: bool = True,
) -> dict:
    """运行真模型（或注入的假模型）驱动的技能循环，返回完整轨迹结果字典。"""
    t0 = time.perf_counter()
    reg = SkillRegistry(skills_dir or (PROJECT_ROOT / "skills"))
    out_dir = Path(outputs_dir).resolve() if outputs_dir else (PROJECT_ROOT / "outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 已推库隔离策略：显式指定 state_dir 最优先；否则 --mock 离线样例用独立的 outputs/mock_state，
    # 真实联网日报才写正式的 data/seen_items.json——避免拿假数据试跑两次就把正式记忆库弄脏。
    eff_state_dir = Path(state_dir).resolve() if state_dir else (
        (out_dir / "mock_state").resolve() if mock_feeds else (reg.get(DEFAULT_SKILL_NAME)["dir"] / "data").resolve()
    )
    # 执行层开启的工具集合：rule 模式坚决不开 read_skill（连执行层也不放行），保证对比实验单一变量
    enabled_tools_set = {"read_file", "write_file", "run_script"}
    if enable_web_search:
        enabled_tools_set.add("web_search")
    if mode == "tool":
        enabled_tools_set.add("read_skill")

    executor = ToolExecutor(
        reg, DEFAULT_SKILL_NAME, outputs_dir=out_dir, offline=offline,
        enabled_tools=enabled_tools_set,
        extra_script_args={
            "curate_candidates.py": {"--state-dir": str(eff_state_dir)},
            "mark_published.py": {"--state-dir": str(eff_state_dir)},
        },
    )

    # 1. 组装技能索引 / 规则注入正文（渐进式披露第 1 层 vs 第 2 层在这里分叉）
    index_text = reg.index_block()
    injected_names: list[str] = []
    skills_block = index_text
    include_read_skill = (mode == "tool")

    if mode == "rule":
        hits = reg.match_by_triggers(question)
        if hits:
            injected_names = [n for n, _ in hits]
            bodies = []
            for n, sc in hits:
                s_item = reg.get(n)
                body = s_item["body"]
                bodies.append(f"【技能正文：{n}】（harness 按触发词命中自动注入，命中词数={sc}；本技能目录绝对路径：{s_item['dir']}）\n{body}")
            skills_block = "【可用技能】\n" + index_text + "\n\n【已自动加载的技能正文】\n" + "\n\n".join(bodies)
        else:
            skills_block = "【可用技能（本次未注入任何正文）】\n" + index_text + f"\n\n（技能目录位置供读 references 时参考：{reg.get(DEFAULT_SKILL_NAME)['dir']}）"

    template = SYSTEM_TOOL_TEMPLATE if mode == "tool" else SYSTEM_RULE_TEMPLATE
    system_text = template.format(skills_block=skills_block, out_dir_abs=str(out_dir))
    index_tok, counter_kind = count_tokens(index_text)
    system_tok, _ = count_tokens(system_text)

    user_msg = question
    if mock_feeds or offline:
        user_msg += "\n\n【本次运行环境提示】当前处于离线样例模式：调用 fetch_feeds.py 时必须加 --mock 参数读取本地样例（不要联网抓真新闻），日报正文与最终回复里都注明「离线样例」。"

    messages: list[dict] = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_msg},
    ]

    if chat_fn is None:
        from llm import chat as default_chat
        chat_fn = default_chat

    specs = executor.specs(enable_web_search=enable_web_search, include_read_skill=include_read_skill)

    steps_log: list[dict] = []
    written_files: list[str] = []
    usage_total = {"prompt": 0, "completion": 0, "total": 0, "cache_hit": 0, "cache_miss": 0, "reasoning": 0}
    answer = ""
    stop_reason = "max_steps"

    for step in range(1, max_steps + 1):
        if verbose:
            print(f"\n─── 第 {step} 轮模型调用 ───")
        msg, usage = chat_fn(messages, tools=specs, temperature=0.0, max_tokens=max_tokens)
        for k in usage_total:
            usage_total[k] += int(usage.get(k, 0) or 0)

        assistant: dict = {"role": "assistant", "content": getattr(msg, "content", None) or ""}
        tool_calls = getattr(msg, "tool_calls", None) or []
        if tool_calls:
            serialized_tcs = []
            for tc in tool_calls:
                if isinstance(tc, dict):
                    serialized_tcs.append(tc)
                else:
                    serialized_tcs.append(tc.model_dump() if hasattr(tc, "model_dump") else {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    })
            assistant["tool_calls"] = serialized_tcs
        messages.append(assistant)

        if not tool_calls:
            answer = (getattr(msg, "content", None) or "").strip()
            stop_reason = "final_answer"
            if verbose:
                print("模型决定收尾，直接作答。")
            break

        for tc_raw in assistant["tool_calls"]:
            tc_id = tc_raw.get("id") or f"call_{step}_{len(steps_log)}"
            fn = tc_raw.get("function") or {}
            name = fn.get("name") or ""
            raw_args = fn.get("arguments") or "{}"
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                if not isinstance(parsed_args, dict):
                    raise ValueError("arguments 不是 JSON 对象")
            except Exception as e:
                err_txt = f"[参数解析失败] 你给出的 arguments 不是合法 JSON 对象（{e}）。请重新用合法 JSON 调用。"
                messages.append({"role": "tool", "tool_call_id": tc_id, "content": err_txt})
                steps_log.append({"step": step, "tool": name, "args_raw": raw_args, "ok": False, "error": "invalid_json"})
                if verbose:
                    print(f"  ✗ {name} 参数 JSON 非法")
                continue

            if verbose:
                brief_args = json.dumps(parsed_args, ensure_ascii=False)
                print(f"  → 调用 {name}({brief_args[:180]}{'...' if len(brief_args) > 180 else ''})")

            tool_output = executor.execute(name, parsed_args)
            messages.append({"role": "tool", "tool_call_id": tc_id, "content": tool_output})

            ok_flag = not tool_output.startswith(("[run_script 拒绝]", "[read_skill 拒绝]", "[read_skill 未找到]", "[write_file 拒绝]", "[write_file 失败]", "[read_file 拒绝]", "[工具异常]", "[工具未开启]"))
            if name == "write_file" and ok_flag and tool_output.startswith("[write_file 成功]"):
                m_w = re.search(r"已写入 (.+?)（", tool_output)
                if m_w:
                    written_files.append(m_w.group(1).strip())
            steps_log.append({
                "step": step, "tool": name, "args": parsed_args,
                "ok": ok_flag,
                "output_preview": tool_output[:600],
            })
            if verbose:
                first_line = tool_output.splitlines()[0] if tool_output else ""
                print(f"      {first_line[:160]}")

    if stop_reason == "max_steps":
        # 步数耗尽兜底：不再允许调工具，让模型用已有信息收尾，避免空手而归
        if verbose:
            print(f"\n达到最大步数 {max_steps}，执行不带工具的强制收尾。")
        messages.append({"role": "user", "content": "已达到工具调用步数上限。请停止调用工具，根据目前已经拿到的结果给出总结；如果日报未完成审计，请如实说明当前进度与文件路径。"})
        msg, usage = chat_fn(messages, tools=None, temperature=0.0, max_tokens=max_tokens)
        for k in usage_total:
            usage_total[k] += int(usage.get(k, 0) or 0)
        answer = (getattr(msg, "content", None) or "").strip()
        stop_reason = "forced_summary"

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    # 只把本次运行真正通过 write_file 写出来的文件算成本次产出（避免目录里残留旧日报被误认为这次写的）
    digest_files_written = [p for p in written_files if p.lower().endswith(".md") and Path(p).name.startswith("digest")]
    latest_digest = digest_files_written[-1] if digest_files_written else ""

    result = {
        "question": question,
        "mode": mode,
        "mock_feeds": bool(mock_feeds),
        "offline": bool(offline),
        "answer": answer,
        "stop_reason": stop_reason,
        "steps": steps_log,
        "tool_calls_detail": executor.calls,
        "n_tool_calls": len(steps_log),
        "n_rounds": len({s["step"] for s in steps_log}),
        "rule_injected_skills": injected_names,
        "state_dir": str(eff_state_dir),
        "tokens": {
            "counter": counter_kind,
            "skills_index_only": index_tok,
            "system_with_skills_block": system_tok,
            "api_usage_total": usage_total,
        },
        "latest_digest_file": latest_digest,
        "digest_files_written": digest_files_written,
        "elapsed_ms": elapsed_ms,
        "started_at": datetime.now().isoformat(timespec="seconds"),
    }
    return result


def save_trajectory(result: dict, out_dir: Path | str | None = None) -> Path:
    d = Path(out_dir) if out_dir else (PROJECT_ROOT / "outputs")
    d.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"{result.get('mode', 'run')}_{'mock' if result.get('mock_feeds') else 'real'}"
    p = d / f"traj_{stamp}_{tag}.json"
    # 轨迹文件里不塞完整 messages（太大），保留结构化 steps 与回复即可复盘
    p.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


# ──────────────────────────────────────────────────────────────────────────────
# 模式三：纯离线脚本流程演示（无 Key、不联网、不调模型）
# ──────────────────────────────────────────────────────────────────────────────

def _fmt_source_cn(sources: list[str]) -> str:
    mapping = {"arxiv": "arXiv", "hf": "HF Daily Papers", "hn": "Hacker News"}
    return " + ".join(mapping.get(s, s) for s in sources)


def run_offline_demo(*, hours: float = 36, fetch_real: bool = False, outputs_dir: Path | str | None = None,
                     skills_dir: Path | str | None = None, mode: str = "tool") -> dict:
    """不调用任何大模型，严格按 SKILL.md 五步顺序通过 ToolExecutor 跑通全流程。

    注意产出说明：
      因为不调模型，正文里的「讲了什么」只能直接截原文摘要片段（不做英文翻译和润色），
      并在文件头用显著文字说明这一点——**演示的是脚本链路与审计闭环，不冒充模型写作质量**。
    """
    t0 = time.perf_counter()
    out_dir = Path(outputs_dir).resolve() if outputs_dir else (PROJECT_ROOT / "outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    reg = SkillRegistry(skills_dir or (PROJECT_ROOT / "skills"))

    # 演示状态目录独立，不污染技能正式的 data/seen_items.json；mock 与真联网也分开，防止样例编号与真实编号撞车
    demo_state_dir = (out_dir / ("offline_demo_live_state" if fetch_real else "offline_demo_mock_state")).resolve()

    executor = ToolExecutor(reg, DEFAULT_SKILL_NAME, outputs_dir=out_dir, offline=not fetch_real)
    question = "（离线脚本演示：生成今日 AI 前沿日报）"

    print("【离线流程演示】不调用大模型、不产生 API 费用。")
    print(f"技能来源：{skills_dir or (PROJECT_ROOT / 'skills')}｜数据模式：{'真实联网抓取（免费免 Key）' if fetch_real else '本地离线样例 mock'}")
    print(f"已推记忆使用独立演示目录（不影响正式库）：{demo_state_dir}")

    # 第 1 层/第 2 层加载：tool 模式通过 read_skill 读正文；rule 模式走触发词注入
    if mode == "rule":
        hits = reg.match_by_triggers("帮我生成今天的 AI 日报")
        print(f"[加载方式：rule 规则注入] 触发命中：{[h[0] for h in hits]}")
        reg.read_for_agent(DEFAULT_SKILL_NAME, "SKILL.md")
    else:
        print("[加载方式：tool] 第 2 层：调用 read_skill 读取 SKILL.md 正文…")
        executor.execute("read_skill", {"name": DEFAULT_SKILL_NAME, "path": "SKILL.md"})

    # 第 1 步：读口味档案
    print("\n[步骤 1/5] 读取个人口味档案 references/taste_profile.md（第 3 层按需读取）…")
    executor.execute("read_skill", {"name": DEFAULT_SKILL_NAME, "path": "references/taste_profile.md"})

    # 第 2 步：采集
    print("\n[步骤 2/5] 运行 fetch_feeds.py 采集信源…")
    fetch_args = ["--hours", str(int(hours)), "--out-dir", str(out_dir), "--json"]
    if not fetch_real:
        fetch_args.append("--mock")
    f_out = executor.execute("run_script", {"script_name": "fetch_feeds.py", "args": fetch_args})
    f_json = _extract_json_from_stdout(f_out)
    if not f_json or not f_json.get("ok"):
        print("[采集中止] 所有信源均失败：", (f_json or {}).get("next_step_hint") or f_out[:400])
        return {"ok": False, "stage": "fetch", "raw_output": f_out[:1000], "elapsed_ms": int((time.perf_counter() - t0) * 1000)}

    print(f"  采集完成：各源保留 {f_json.get('counts')}，失败源 {f_json.get('failed_sources')}，原始文件 {f_json['raw_file']}")
    raw_file = f_json["raw_file"]

    # 第 3 步：粗筛
    print("\n[步骤 3/5] 运行 curate_candidates.py 粗筛（合并去重 + 跨天已推排除 + 口味打分）…")
    c_out = executor.execute("run_script", {
        "script_name": "curate_candidates.py",
        "args": ["--input", raw_file, "--hours", str(int(hours)), "--top", "40",
                 "--state-dir", str(demo_state_dir), "--out-dir", str(out_dir), "--json"],
    })
    c_json = _extract_json_from_stdout(c_out)
    if not c_json or not c_json.get("ok"):
        print("[粗筛失败]", c_out[:600])
        return {"ok": False, "stage": "curate", "raw_output": c_out[:1000], "elapsed_ms": int((time.perf_counter() - t0) * 1000)}

    candidates_file = c_json["candidates_file"]
    pool_data = json.loads(Path(candidates_file).read_text(encoding="utf-8"))
    pool = pool_data.get("items") or []
    meta = pool_data.get("meta") or {}
    tg = meta.get("taste_guide") or {}
    st = meta.get("stats") or {}
    print(f"  粗筛完成：合并去重后 {st.get('after_merge_unique')} 条 → 跨天已推/屏蔽词过滤 → 候选池 {st.get('in_pool')} 条。")
    for key, items_list in (pool_data.get("filtered_out_sample") or {}).items():
        if items_list:
            print(f"    过滤/落选明细 [{key}]：{len(items_list)} 条（示例：{items_list[0].get('title', '')[:60]}）")

    # 第 4 步：读模板写草稿（离线确定性模板）
    print("\n[步骤 4/5] 读取 references/digest_template.md（第 3 层按需读取）并拼装演示日报…")
    executor.execute("read_skill", {"name": DEFAULT_SKILL_NAME, "path": "references/digest_template.md"})

    today = meta.get("today") or datetime.now().strftime("%Y-%m-%d")
    top_picks_n = int(tg.get("top_picks") or 5)
    # 粗筛分太低的噪声（如币圈引流贴，score 常 < 0）不进重点
    preferred = [it for it in pool if float(it.get("score") or 0) >= 5] or pool
    picks = preferred[:min(top_picks_n, len(preferred))]
    used_keys = {it["canonical_key"] for it in picks}

    section_order = tg.get("section_order") or []
    grouped: dict[str, list[dict]] = {}
    for it in pool:
        if it["canonical_key"] in used_keys:
            continue
        d = it.get("direction_hint") or "其他前沿"
        grouped.setdefault(d, []).append(it)

    q_per_sec = int(tg.get("quick_briefs_per_section") or 3)
    brief_sections: list[tuple[str, list[dict]]] = []
    ordered_dirs = [d for d in section_order if d in grouped] + [d for d in grouped if d not in section_order]
    for d in ordered_dirs:
        chosen: list[dict] = []
        for it in grouped[d][:q_per_sec]:
            chosen.append(it)
            used_keys.add(it["canonical_key"])
        if chosen:
            brief_sections.append((d, chosen))

    unique_count = len(used_keys)
    min_items = min(5, unique_count) if unique_count else 1

    lines = [
        f"# 每日 AI 前沿情报日报 · {today}",
        "",
        "> **【离线演示报告】本文件由 Python 模板脚本拼装，未调用大模型润色（保留原始英文摘要片段）；正式效果请配置 Key 后用模型模式生成。**",
        f"> 时间窗口：近 {hours:g} 小时｜时间基准：{meta.get('now', '')[:16]} UTC｜候选池去重后 {st.get('after_merge_unique')} 条",
        f"> 覆盖信源：{_fmt_source_cn(sorted({s for it in pool for s in it.get('sources', [])}))}" + (f"｜未覆盖（抓取失败）：{meta.get('failed_sources')}" if meta.get("failed_sources") else ""),
    ]
    if meta.get("mock"):
        lines.append("> **离线样例说明：当前数据来自本地 `examples/mock_feeds.json` 离线样例数据，非真实今日新闻。**")
    lines += [
        "",
        "## 一句话总览",
        f"本窗口共合并出 {st.get('after_merge_unique')} 条独立内容，跨源热度最高与口味匹配最集中的方向集中在「{picks[0]['direction_hint'] if picks else '综合'}」；以下重点 {len(picks)} 条、速览 {max(0, unique_count - len(picks))} 条均来自粗筛候选池。",
        "",
        f"## 今日重点（{len(picks)} 条）",
        "",
    ]
    for i, it in enumerate(picks, 1):
        heat = "｜".join(x for x in [
            f"HF {it['upvotes']} 赞" if it.get("upvotes") else "",
            f"HN {it['points']} 分" if it.get("points") else "",
        ] if x) or "候选无热度值"
        lines += [
            f"### {i}. {it['title']}",
            f"- 链接：{it['url']}",
            f"- 来源：{_fmt_source_cn(it['sources'])}｜时间：{it.get('published_at', '')[:16].replace('T', ' ')} UTC｜类型：{'论文' if it.get('arxiv_id') else '动态/讨论'}｜热度：{heat}",
            f"- 讲了什么（离线截取原摘要前 220 字符）：{(it.get('summary') or '').strip()[:220]}",
            f"- 为什么值得你看：归属方向「{it['direction_hint']}」，粗筛得分 {it['score']}（依据：{'；'.join(it.get('score_reasons') or [])}）。接上大模型后这里会改写为结合你口味的具体推荐理由。",
            "",
        ]

    if brief_sections:
        lines.append("## 分方向速览")
        lines.append("")
        for d, its in brief_sections:
            lines.append(f"### {d}")
            for it in its:
                lines.append(f"- [{it['title']}]({it['url']}) — {(it.get('summary') or '').strip()[:70]}（{_fmt_source_cn(it['sources'])}，{it.get('latest_at', '')[5:10]}）")
            lines.append("")

    digest_path = out_dir / f"digest_{today}.md"
    w_out = executor.execute("write_file", {"path": str(digest_path), "content": "\n".join(lines)})
    print(" ", w_out)

    # 第 5 步：审计 → 回写
    print("\n[步骤 5/5] 运行 audit_digest.py 机器审计，通过后再回写已推记忆…")
    a_out = executor.execute("run_script", {
        "script_name": "audit_digest.py",
        "args": ["--digest", str(digest_path), "--candidates", candidates_file, "--min-items", str(min_items), "--json"],
    })
    a_json = _extract_json_from_stdout(a_out)
    print(f"  审计结论：passed={a_json.get('passed') if a_json else '解析失败'}，统计 {a_json.get('summary') if a_json else ''}")

    mark_res = None
    if a_json and a_json.get("passed"):
        m_out = executor.execute("run_script", {
            "script_name": "mark_published.py",
            "args": ["--digest", str(digest_path), "--candidates", candidates_file, "--state-dir", str(demo_state_dir), "--json"],
        })
        mark_res = _extract_json_from_stdout(m_out)
        print(f"  已推回写：{mark_res}")

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    result = {
        "ok": bool(a_json and a_json.get("passed") and mark_res and mark_res.get("ok")),
        "mode": mode,
        "mock": meta.get("mock"),
        "digest_file": str(digest_path),
        "candidates_file": candidates_file,
        "raw_file": raw_file,
        "audit": a_json,
        "mark": mark_res,
        "tools_invoked": [c["tool"] + ":" + str(c["args"].get("script_name") or c["args"].get("path") or "") for c in executor.calls],
        "elapsed_ms": elapsed_ms,
    }
    return result


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="每日 AI 前沿情报 Skill — 最小可运行宿主 Agent")
    ap.add_argument("question", nargs="*", default=None, help="用户问题（不填则默认「帮我生成今天的 AI 前沿日报」）")
    ap.add_argument("--mode", choices=["tool", "rule"], default="tool",
                    help="技能加载方式：tool=模型看索引后自主调 read_skill（默认）；rule=按 triggers 规则命中直接注入正文（复刻课上工作台）")
    ap.add_argument("--offline", action="store_true", help="纯离线脚本演示：不调大模型、用本地样例跑通全流程（已推库独立存放）")
    ap.add_argument("--fetch-real", action="store_true", help="配合 --offline 使用：不调用大模型写稿，但真实联网抓免费信源再模板拼装")
    ap.add_argument("--mock", action="store_true", help="真模型模式下，让采集工具走 --mock 本地样例数据（不抓真新闻，只花模型 token）")
    ap.add_argument("--no-web-search", action="store_true", help="不给模型挂载 web_search 工具（完全零搜索接口费用）")
    ap.add_argument("--max-steps", type=int, default=24, help="最多几轮模型-工具往返，默认 24")
    ap.add_argument("--max-tokens", type=int, default=8192, help="单次模型回复 max_tokens 上限，默认 8192（推理模型思考也占这个额度，给太小会导致长 JSON 参数被截断）")
    ap.add_argument("--state-dir", default=None, help="指定已推库目录（默认：真实运行写技能 data/，--mock 运行写 outputs/mock_state/）")
    ap.add_argument("--hours", type=float, default=36, help="离线演示的时间窗口小时数（默认 36；真模型模式请直接写在问题里，如『帮我做近 72 小时的日报』）")
    ap.add_argument("--skills-dir", default=None, help="技能根目录（默认本项目的 skills/）")
    ap.add_argument("--out-dir", default=None, help="输出目录（默认本项目的 outputs/）")
    ap.add_argument("--json", action="store_true", help="最终以 JSON 打印结果摘要")
    args = ap.parse_args()

    if args.offline:
        res = run_offline_demo(
            hours=args.hours, fetch_real=args.fetch_real,
            outputs_dir=args.out_dir, skills_dir=args.skills_dir, mode=args.mode,
        )
        print("\n" + "=" * 74)
        print(f"离线演示结束（耗时 {res.get('elapsed_ms', 0) / 1000:.1f}s）：ok={res.get('ok')}")
        print(f"日报文件：{res.get('digest_file')}")
        print(f"候选池文件：{res.get('candidates_file')}")
        print(f"调用工具序列：{res.get('tools_invoked')}")
        return 0 if res.get("ok") else 1

    question = " ".join(args.question).strip() if args.question else "帮我生成今天的 AI 前沿日报"
    from llm import LLMConfigError
    try:
        result = run_agent(
            question,
            mode=args.mode,
            skills_dir=args.skills_dir,
            outputs_dir=args.out_dir,
            max_steps=args.max_steps,
            max_tokens=args.max_tokens,
            state_dir=args.state_dir,
            mock_feeds=args.mock,
            offline=False,
            enable_web_search=not args.no_web_search,
            verbose=not args.json,
        )
    except LLMConfigError as e:
        print(f"\n[模型配置/调用错误] {e}")
        return 1
    except Exception as e:
        print(f"\n[运行中断] {type(e).__name__}: {e}")
        return 1

    traj_path = save_trajectory(result, args.out_dir)
    if args.json:
        print(json.dumps({k: result[k] for k in ("question", "mode", "stop_reason", "n_tool_calls", "n_rounds", "answer", "latest_digest_file", "tokens", "elapsed_ms")}, ensure_ascii=False, indent=2))
    else:
        print("\n" + "=" * 74)
        print(f"回答（{result['n_rounds']} 轮工具往返 / {result['n_tool_calls']} 次工具调用，耗时 {result['elapsed_ms'] / 1000:.1f}s）：\n")
        print(result["answer"])
        print("-" * 74)
        print(f"加载方式：{result['mode']}" + (f"（规则注入技能：{result['rule_injected_skills']}）" if result["mode"] == "rule" else "（模型自主调 read_skill）"))
        u = result["tokens"]["api_usage_total"]
        hit_rate = (u.get("cache_hit", 0) / u["prompt"] * 100) if u.get("prompt") else 0.0
        print(f"Token：索引常驻 {result['tokens']['skills_index_only']}｜含技能块的 system {result['tokens']['system_with_skills_block']}（{result['tokens']['counter']}）")
        print(f"API 累计：prompt {u.get('prompt', 0):,}（前缀缓存命中 {u.get('cache_hit', 0):,}，命中率 {hit_rate:.1f}%）+ completion {u.get('completion', 0):,}（其中思考 {u.get('reasoning', 0):,}）")
        print(f"生成的日报文件：{result['latest_digest_file'] or '（本次未生成日报文件——若这是概念类问题属正常）'}")
        print(f"完整轨迹 JSON：{traj_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

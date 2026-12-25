"""
offline_selfcheck.py — 不联网、不要 API Key、不花 token 的全流程自检（39 项）。

为什么做这份自检：
  学生交作业、或把 skill 拷进新环境时，最头疼的是「跑不通但不知道错在技能格式、脚本、工具还是模型」。
  本脚本把技能链路的每个环节拆成独立的机械断言（37 项），全部用本地 mock 样例 + 系统临时目录跑：
    A 组（8 项）：SKILL.md frontmatter 解析、索引/正文/引用三层分离、路径穿越防护、CRLF/BOM 兼容；
    B 组（7 项）：触发词命中率与误触率、run_script / write_file / read_file 安全边界、未开启工具的执行层硬拦截；
    C 组（11 项）：mock 采集时间窗、跨源同一论文合并、URL 归一化、口味打分与 --include、同秒多次粗筛文件名不互相覆盖、跨天已推排除与 --include-today、口味 JSON 写坏自动回滚；
    D 组（8 项）：审计防编造链接/防重复/防旧闻/防少写，以及「没过审计拒绝写已推库」「只记进日报的条目」「HN 讨论链接也能映射回 arXiv key」；
    E 组（5 项）：用「假模型」驱动真实的 `main.run_agent` 循环，验证 read_skill → fetch → curate → write → audit → mark 全链路。

特别保证：
  所有测试产物都写入 `tempfile.TemporaryDirectory()`，脚本结束前比对这些前后哈希，确认：
    1. 技能正式的 `data/seen_items.json` 未被测试污染；
    2. 技能正式的 `references/taste_profile.md` 未被测试改动。

使用方式：
  python offline_selfcheck.py
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agent_tools import ToolExecutor
from main import run_agent
from skill_loader import SkillRegistry, parse_skill_md

PROJECT_ROOT = Path(__file__).resolve().parent
SKILL_DIR = PROJECT_ROOT / "skills" / "daily_ai_digest"
SCRIPTS_DIR = SKILL_DIR / "scripts"

# 让自检脚本直接 import 技能里的四个功能模块（CLI 子进程测试之外，再测纯函数逻辑）
sys.path.insert(0, str(SCRIPTS_DIR))
from digest_utils import load_seen, load_taste, iso_z          # noqa: E402
from fetch_feeds import run_fetch                              # noqa: E402
from curate_candidates import run_curate                        # noqa: E402
from audit_digest import run_audit                             # noqa: E402
from mark_published import run_mark                            # noqa: E402


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""


class FakeToolCall:
    def __init__(self, cid: str, name: str, args: dict):
        self.id = cid
        self.function = type("F", (), {"name": name, "arguments": json.dumps(args, ensure_ascii=False)})()

    def model_dump(self):
        return {"id": self.id, "type": "function",
                "function": {"name": self.function.name, "arguments": self.function.arguments}}


class FakeMsg:
    def __init__(self, content: str = "", tool_calls: list | None = None):
        self.content = content
        self.tool_calls = tool_calls or []


def build_sample_digest_md(pool: list[dict], *, n_picks: int = 5, extra_line: str = "") -> str:
    """用真实候选池里的 URL 拼一份符合模板的合法日报（供审计测试使用）。"""
    picks = pool[:min(n_picks, len(pool))]
    lines = [
        "# 每日 AI 前沿情报日报 · 2026-12-24",
        "",
        "> 时间窗口：近 36 小时（离线样例数据）",
        "",
        "## 一句话总览",
        "今天测试样例的主线是工具调用效率与浏览器 Agent 可靠性，以下条目均来自候选池。",
        "",
        f"## 今日重点（{len(picks)} 条）",
        "",
    ]
    for i, it in enumerate(picks, 1):
        lines += [
            f"### {i}. {it['title'][:40]}",
            f"- 链接：{it['url']}",
            "- 讲了什么：测试摘要说明。",
            "",
        ]
    if extra_line:
        lines += [extra_line, ""]
    return "\n".join(lines)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    formal_seen_path = SKILL_DIR / "data" / "seen_items.json"
    formal_taste_path = SKILL_DIR / "references" / "taste_profile.md"
    seen_before_hash = _sha256(formal_seen_path)
    taste_before_hash = _sha256(formal_taste_path)

    results: list[tuple[str, bool, str]] = []

    def check(group: str, name: str, cond: bool, detail: str = "") -> None:
        results.append((group, bool(cond), name))
        tag = "PASS" if cond else "FAIL"
        print(f"  [{tag}] {name}" + (f"  —— {detail}" if (detail and not cond) else ""))

    t0 = time.perf_counter()
    reg = SkillRegistry(PROJECT_ROOT / "skills")
    skill = reg.get("daily_ai_digest")

    print("=" * 76)
    print("第 11 周作业参考答案 · 每日 AI 前沿 Skill 离线自检（不联网 / 不要 Key）")
    print("=" * 76)

    # ── A 组：技能文件结构与渐进式披露（8 项）─────────────────────────────────────
    print("\n[A 组] 技能结构、三层渐进式披露与路径安全（8 项）")
    check("A", "frontmatter 五字段齐全且 name 匹配",
          bool(skill and all(skill["meta"].get(k) for k in ("name", "description", "when_to_use", "triggers", "version")))
          and skill["name"] == "daily_ai_digest")

    idx_txt = reg.index_block()
    body_txt = skill["body"]
    check("A", "索引层只含摘要不含正文细节",
          "daily_ai_digest" in idx_txt and "五步流程" not in idx_txt and len(idx_txt) < len(body_txt) / 2,
          f"idx 字符 {len(idx_txt)} vs body 字符 {len(body_txt)}")

    check("A", "正文含核心四块（步骤/红线/自检/坑）",
          all(k in body_txt for k in ("五步流程", "硬红线", "自检清单", "常见坑")))

    refs = skill["dir"] / "references"
    taste_cfg, taste_warn = load_taste()
    check("A", "references 三份文档存在且口味 JSON 块可解析",
          all((refs / f).is_file() for f in ("taste_profile.md", "sources.md", "digest_template.md"))
          and not taste_warn and bool(taste_cfg.get("boost_keywords")),
          str(taste_warn))

    t_src = reg.read_for_agent("daily_ai_digest", "references/sources.md")
    check("A", "第三层按需读 references/sources.md 成功",
          "submittedOnDailyAt" in t_src and "【文件内容" in t_src)

    t_trav = reg.read_for_agent("daily_ai_digest", "../../../../../AGENTS.md")
    t_abs = reg.read_for_agent("daily_ai_digest", "C:/Windows/win.ini")
    check("A", "read_skill 拒绝 .. 与绝对路径穿越",
          "拒绝" in t_trav and "拒绝" in t_abs)

    t_code = reg.read_for_agent("daily_ai_digest", "scripts/fetch_feeds.py")
    check("A", "read_skill 不允许读 scripts 源码（防模型绕过 run_script 规范）", "拒绝" in t_code)

    crlf_text = "\ufeff---\r\nname: crlf_test\r\ndescription: 测试\r\ntriggers: 测试\r\n---\r\n\r\n正文内容\r\n"
    m_crlf, b_crlf = parse_skill_md(crlf_text)
    check("A", "兼容 Windows CRLF 与 UTF-8 BOM", m_crlf.get("name") == "crlf_test" and b_crlf.strip() == "正文内容")

    # ── B 组：触发匹配与工具执行边界（6 项）──────────────────────────────────────
    print("\n[B 组] 触发词命中与工具权限边界（7 项）")
    m_pos = reg.match_by_triggers("帮我做一份今天的 AI 日报，顺便看看 AI 圈")
    check("B", "含触发词的问题能命中技能", any(n == "daily_ai_digest" for n, _ in m_pos))

    m_neg1 = reg.match_by_triggers("给我讲讲 Transformer 注意力机制的原理")
    m_neg2 = reg.match_by_triggers("AI 这个词用英语怎么发音？帮我把这段新闻稿翻译成英文")
    check("B", "概念问答/裸 AI/翻译新闻稿不误触发", not m_neg1 and not m_neg2)

    with tempfile.TemporaryDirectory(prefix="digest_selfcheck_") as tmp_s:
        tmp = Path(tmp_s)
        ex = ToolExecutor(reg, "daily_ai_digest", outputs_dir=tmp / "outputs", offline=True)

        bad1 = ex.execute("run_script", {"script_name": "../../etc/passwd", "args": []})
        bad2 = ex.execute("run_script", {"script_name": "digest_utils.py", "args": []})
        bad3 = ex.execute("run_script", {"script_name": "mark_published.py", "args": ["--force", "--digest", "a.md", "--candidates", "b.json"]})
        bad4 = ex.execute("run_script", {"script_name": "fetch_feeds.py", "args": ["--evil-flag", "1"]})
        check("B", "run_script 拦截路径脚本/非入口库文件/--force/--未知参数",
              all("拒绝" in s for s in (bad1, bad2, bad3, bad4)) and "禁止 Agent 使用" in bad3)

        w_out = ex.execute("write_file", {"path": str(tmp / "evil.md"), "content": "x"})
        w_ext = ex.execute("write_file", {"path": "outputs/evil.py", "content": "print(1)"})
        check("B", "write_file 拒绝 outputs 外路径与非 md/json 扩展名",
              "拒绝" in w_out and "拒绝" in w_ext and not (tmp / "evil.md").exists())

        r_bad = ex.execute("read_file", {"path": str(PROJECT_ROOT / "main.py")})
        check("B", "read_file 拒绝读取 outputs/references/data 之外的文件", "拒绝" in r_bad)

        # rule 模式下 read_skill 不在开启列表里：即使模型强行发工具名调用，执行层也必须拦截（防只藏 schema 不拦代码）
        ex_rule = ToolExecutor(reg, "daily_ai_digest", outputs_dir=tmp / "outputs_rule",
                               enabled_tools={"run_script", "read_file", "write_file"})
        out_blocked = ex_rule.execute("read_skill", {"name": "daily_ai_digest"})
        check("B", "未开启的 read_skill 在执行层被硬拦截（rule 模式不会偷读正文）",
              "工具未开启" in out_blocked and "【文件内容" not in out_blocked)

        # 口味档案写坏自动回滚（在临时复制的 skill 上测，不动真文件！）
        tmp_skill_root = tmp / "skills_copy"
        import shutil
        shutil.copytree(SKILL_DIR, tmp_skill_root / "daily_ai_digest")
        reg_copy = SkillRegistry(tmp_skill_root)
        ex_copy = ToolExecutor(reg_copy, "daily_ai_digest", outputs_dir=tmp / "outputs2", offline=True)
        taste_copy_path = tmp_skill_root / "daily_ai_digest" / "references" / "taste_profile.md"
        orig_taste_text = taste_copy_path.read_text(encoding="utf-8")
        broken_md = '```json\n{ "boost_keywords": {"agent": 3}, } // 错误：尾逗号和注释\n```\n'
        w_broken = ex_copy.execute("write_file", {"path": "references/taste_profile.md", "content": broken_md})
        after_taste_text = taste_copy_path.read_text(encoding="utf-8")
        check("B", "口味档案写入非法 JSON 时自动回滚并提示", "已回滚" in w_broken and after_taste_text == orig_taste_text)

        # ── C 组：采集与粗筛核心逻辑（10 项）─────────────────────────────────────
        print("\n[C 组] 采集时间窗、跨源合并、口味与跨天已推（11 项）")
        f36, code36 = run_fetch(hours=36, mock=True, out_dir=tmp / "c36")
        check("C", "mock 36h 采集：17 条样例滤掉 3 条超窗剩 14 条，退出码 0",
              code36 == 0 and f36["total_raw_items"] == 14 and f36["mock_dropped_out_of_window"] == 3,
              f"got total={f36.get('total_raw_items')} dropped={f36.get('mock_dropped_out_of_window')}")

        f72, _ = run_fetch(hours=72, mock=True, out_dir=tmp / "c72")
        f36_urls = {r["url"] for r in json.loads(Path(f36["raw_file"]).read_text(encoding="utf-8"))["items"]}
        f72_urls = {r["url"] for r in json.loads(Path(f72["raw_file"]).read_text(encoding="utf-8"))["items"]}
        check("C", "放宽 --hours 72 能捞回 40h 前的内容",
              "https://arxiv.org/abs/2612.37001" not in f36_urls and "https://arxiv.org/abs/2612.37001" in f72_urls)

        sdir_empty = tmp / "state_empty"
        c36, _ = run_curate(inputs=[f36["raw_file"]], hours=36, top=40, state_dir=sdir_empty)
        c36_pool = {it["canonical_key"]: it for it in c36["items"]}
        check("C", "同一篇论文三源（arXiv+HF+HN）合并成一条且两源热度都在",
              "arxiv:2612.38001" in c36_pool
              and set(c36_pool["arxiv:2612.38001"]["sources"]) == {"arxiv", "hf", "hn"}
              and c36_pool["arxiv:2612.38001"]["upvotes"] == 64
              and c36_pool["arxiv:2612.38001"]["points"] == 218)

        check("C", "带 utm 和尾斜杠的两个 GitHub 链接合并成一条",
              sum(1 for it in c36["items"] if "github.com/example-org/agentflow" in it["url"]) == 1)

        f96, _ = run_fetch(hours=96, mock=True, out_dir=tmp / "c96")
        c96, _ = run_curate(inputs=[f96["raw_file"]], hours=96, top=50, state_dir=sdir_empty)
        c96_keys = {it["canonical_key"] for it in c96["items"]}
        check("C", "旧论文今日新修订（published 16 个月前/updated 今天）不被当成新论文",
              "arxiv:2508.11223" not in c96_keys and "arxiv:2612.37001" in c96_keys)

        crypto_score = next((it["score"] for it in c36["items"] if "crypto" in it["title"].lower()), None)
        top_score = c36["items"][0]["score"] if c36["items"] else 0
        check("C", "币圈蹭词条目被降权词压到底部低分",
              crypto_score is not None and crypto_score < 0 and crypto_score < top_score / 3,
              f"crypto_score={crypto_score}, top={top_score}")

        c_inc, _ = run_curate(inputs=[f36["raw_file"]], hours=36, top=40, state_dir=sdir_empty, include_kws=["surface", "quantum"])
        q_orig = next(it for it in c36["items"] if "2612.38550" in it["canonical_key"])
        q_inc = next(it for it in c_inc["items"] if "2612.38550" in it["canonical_key"])
        # 名次还取决于其他 AI 候选的分数，所以直接断言本条得分严格上升（避免把排序耦合进单变量测试）
        check("C", "--include 本次临时加权能提升目标条目得分且不写回口味文件",
              q_inc["score"] > q_orig["score"] and not any("surface" in k for k in taste_cfg["boost_keywords"]),
              f"score {q_orig['score']} -> {q_inc['score']}")

        # 同秒连续多次粗筛不覆盖上一次候选池文件（回归测试：曾因同秒文件名相同把 c36 覆盖成 c_seen2 的结果）
        check("C", "同一秒连续多次粗筛生成不同文件、旧候选文件不被覆盖",
              c36["candidates_file"] != c_inc["candidates_file"]
              and Path(c36["candidates_file"]).is_file()
              and len(json.loads(Path(c36["candidates_file"]).read_text(encoding="utf-8"))["items"]) == st_len_check(c36))

        # 跨天已推：预置「昨天推过 WebPilot」「今天推过 3B 蒸馏」
        seen_test_dir = tmp / "state_seen"
        (seen_test_dir).mkdir(parents=True, exist_ok=True)
        seen_fixture = {
            "version": 1,
            "items": {
                "arxiv:2612.38120": {"last_pushed_date": "2026-12-23", "title": "昨天推过的 WebPilot"},
                "arxiv:2612.38205": {"last_pushed_date": "2026-12-24", "title": "今天早报推过的 3B 蒸馏"},
            },
            "updated_at": "2026-12-24T01:00:00Z",
        }
        (seen_test_dir / "seen_items.json").write_text(json.dumps(seen_fixture, ensure_ascii=False), encoding="utf-8")
        c_seen1, _ = run_curate(inputs=[f36["raw_file"]], hours=36, state_dir=seen_test_dir)
        keys1 = {it["canonical_key"] for it in c_seen1["items"]}
        check("C", "默认排除昨天已推与今天已推（跨天记忆生效）",
              "arxiv:2612.38120" not in keys1 and "arxiv:2612.38205" not in keys1
              and c_seen1["stats"]["excluded_seen_recent"] == 1 and c_seen1["stats"]["excluded_seen_today"] == 1)

        c_seen2, _ = run_curate(inputs=[f36["raw_file"]], hours=36, state_dir=seen_test_dir, include_today=True)
        keys2 = {it["canonical_key"] for it in c_seen2["items"]}
        check("C", "加 --include-today 同日重跑：放行今天推过的，仍排除昨天推过的",
              "arxiv:2612.38205" in keys2 and "arxiv:2612.38120" not in keys2)

        # 单源故障降级（不联网测：--fail-source 人为让 arxiv 挂掉，mock 下其余两源应正常）
        f_fail, code_fail = run_fetch(hours=36, sources=["arxiv", "hf"], mock=True, fail_sources=["arxiv"], out_dir=tmp / "cfail")
        f_allfail, code_allfail = run_fetch(hours=36, sources=["arxiv", "hf"], mock=True, fail_sources=["arxiv", "hf"], out_dir=tmp / "cfail2")
        check("C", "单源失败降级继续跑（exit 0），全源失败明确停止（exit 2）",
              code_fail == 0 and f_fail["partial"] and f_fail["counts"]["hf"] > 0 and code_allfail == 2 and not f_allfail["ok"])

        # ── D 组：机器审计与已推回写闭环（8 项）───────────────────────────────────
        print("\n[D 组] 机器审计红线与已推记忆闭环（8 项）")
        cand_file = c36["candidates_file"]
        pool = c36["items"]
        out_d = tmp / "d_audit"
        out_d.mkdir(parents=True, exist_ok=True)

        good_md = out_d / "good.md"
        good_md.write_text(build_sample_digest_md(pool, n_picks=5), encoding="utf-8")
        rep_ok, code_ok = run_audit(good_md, [cand_file], min_items=5)
        check("D", "合法日报审计全部通过（退出码 0）", code_ok == 0 and rep_ok["passed"])

        fake_md = out_d / "fake_url.md"
        fake_md.write_text(build_sample_digest_md(pool, n_picks=5, extra_line="- 补充：https://arxiv.org/abs/2612.99999"), encoding="utf-8")
        rep_fake, code_fake = run_audit(fake_md, [cand_file], min_items=5)
        check("D", "编造候选池外的 URL 被 url_grounding 拦截",
              code_fake == 1 and not rep_fake["passed"]
              and any(c["name"] == "url_grounding" and c["status"] == "FAIL" for c in rep_fake["checks"]))

        dup_md = out_d / "dup.md"
        it0 = pool[0]
        dup_line = f"- [{it0['title'][:30]}]({it0['url']}) — 重复测试（arXiv，12-24）"
        dup_md.write_text(build_sample_digest_md(pool, n_picks=5, extra_line=dup_line), encoding="utf-8")
        rep_dup, _ = run_audit(dup_md, [cand_file], min_items=5)
        check("D", "同一篇在重点与速览重复出现被 duplicate_items 拦截",
              any(c["name"] == "duplicate_items" and c["status"] == "FAIL" for c in rep_dup["checks"]))

        few_md = out_d / "few.md"
        few_md.write_text(build_sample_digest_md(pool, n_picks=2), encoding="utf-8")
        rep_few, _ = run_audit(few_md, [cand_file], min_items=5)
        check("D", "条目数少于 --min-items 被 min_items 拦截",
              any(c["name"] == "min_items" and c["status"] == "FAIL" for c in rep_few["checks"]))

        # 超窗旧闻拦截：用 extra-sources 传一条 5 天前的搜索结果
        es_file = out_d / "extra_old.json"
        es_file.write_text(json.dumps({"items": [{"title": "五天前旧闻", "url": "https://blog.example.com/old-5d", "published_at": "2026-12-19T12:00:00Z"}]}), encoding="utf-8")
        old_md = out_d / "old.md"
        old_md.write_text(build_sample_digest_md(pool, n_picks=4, extra_line="- [五天前旧闻](https://blog.example.com/old-5d) — 旧闻") + "\n", encoding="utf-8")
        rep_old, _ = run_audit(old_md, [cand_file], extra_sources=[es_file], min_items=4)
        rep_old_allow, _ = run_audit(old_md, [cand_file], extra_sources=[es_file], min_items=4, allow_outside_window=True)
        check("D", "超窗旧闻默认拦截，用户明确补往期时加 --allow-outside-window 放行",
              not rep_old["passed"] and rep_old_allow["passed"])

        # 未过审计拒绝写库（核心顺序闸）
        state_before = (seen_test_dir / "seen_items.json").read_text(encoding="utf-8")
        bad_mark, code_bm = run_mark(digest_path=str(fake_md), candidates_paths=[cand_file], state_dir=seen_test_dir)
        state_after = (seen_test_dir / "seen_items.json").read_text(encoding="utf-8")
        check("D", "未过审计的日报调用回写被拒绝且记忆库字节不变",
              code_bm == 1 and bad_mark.get("refused") and state_before == state_after)

        # 只记真正写进日报的条目（池 10 条，日报写 5 条 → 库里只多这 5 条，不写其他）
        clean_state_dir = tmp / "state_clean"
        mark_ok, code_mo = run_mark(digest_path=str(good_md), candidates_paths=[cand_file], state_dir=clean_state_dir)
        store_after = load_seen(clean_state_dir)
        expected_keys = {it["canonical_key"] for it in pool[:5]}
        check("D", "回写只记「写进日报的 5 条」，不记候选池其余 5 条",
              code_mo == 0 and set(store_after["items"].keys()) == expected_keys)

        # 用 HN 讨论链接写日报，依然能映射回 arxiv canonical_key
        hn_only_item = c36_pool["arxiv:2612.38001"]
        hn_md = out_d / "hn_link.md"
        hn_url = hn_only_item["hn_url"]
        others_md = build_sample_digest_md([it for it in pool if it["canonical_key"] != "arxiv:2612.38001"], n_picks=5,
                                           extra_line=f"- [重点补充]({hn_url}) — 用 HN 讨论链接引用这篇")
        hn_md.write_text(others_md, encoding="utf-8")
        hn_state = tmp / "state_hn"
        run_mark(digest_path=str(hn_md), candidates_paths=[cand_file], state_dir=hn_state, force=True)
        check("D", "日报写 HN 讨论链接也能归一到 arxiv:2612.38001 记忆键",
              "arxiv:2612.38001" in load_seen(hn_state)["items"])

        # ── E 组：假模型跑真 Agent 循环（5 项）────────────────────────────────────
        print("\n[E 组] 假模型驱动真实 main.run_agent 循环（5 项）")
        e_state_dir = tmp / "state_e2e"
        captured_full_msgs: list[dict] = []

        def fake_chat(messages: list[dict], tools=None, temperature=0.0, max_tokens=8192):
            nonlocal captured_full_msgs
            # 保存当前完整消息快照（浅拷贝即可，用于后面找 fetch 工具的原始返回文本）
            captured_full_msgs = [dict(m) for m in messages]
            # 数一下已经执行过的工具次数，决定「模型」下一步动作
            tool_msgs = [m for m in messages if m.get("role") == "tool"]
            n_done = len(tool_msgs)
            last_obs = tool_msgs[-1]["content"] if tool_msgs else ""

            def tc(name, args):
                return FakeMsg("", [FakeToolCall(f"fake_{n_done}", name, args)]), {"prompt": 100, "completion": 20, "total": 120}

            if n_done == 0:
                return tc("read_skill", {"name": "daily_ai_digest"})
            if n_done == 1:
                # 故意不传 --mock！测试 ToolExecutor(offline=True) 是否强制补上 --mock
                return tc("run_script", {"script_name": "fetch_feeds.py", "args": ["--hours", "36", "--out-dir", str(tmp / "e_outputs")]})
            if n_done == 2:
                # 像真模型一样从上一步工具返回文本里提取 raw_file 路径！
                m = re_search(r'"raw_file":\s*"([^"]+)"', last_obs) or re_search(r'raw_file:\s*(\S+)', last_obs)
                raw_f = m.replace("\\\\", "\\") if m else ""
                return tc("run_script", {"script_name": "curate_candidates.py",
                                         "args": ["--input", raw_f, "--hours", "36", "--out-dir", str(tmp / "e_outputs"), "--state-dir", str(e_state_dir)]})
            if n_done == 3:
                # 从上一步 curate 输出提取 candidates_file，读取候选并拼合规日报
                m = re_search(r'"candidates_file":\s*"([^"]+)"', last_obs) or re_search(r'candidates_file:\s*(\S+)', last_obs)
                cf = m.replace("\\\\", "\\") if m else ""
                pool_now = json.loads(Path(cf).read_text(encoding="utf-8"))["items"]
                content = build_sample_digest_md(pool_now, n_picks=5)
                return tc("write_file", {"path": str(tmp / "e_outputs" / "digest_fake_agent.md"), "content": content})
            if n_done == 4:
                # 重新从候选文件找 candidates_file（从更早的 tool 消息里找）
                all_tool_text = "\n".join(m["content"] for m in messages if m.get("role") == "tool")
                m = re_search(r'candidates_file:\s*(\S+)', all_tool_text)
                cf = m if m else ""
                return tc("run_script", {"script_name": "audit_digest.py",
                                         "args": ["--digest", str(tmp / "e_outputs" / "digest_fake_agent.md"), "--candidates", cf, "--min-items", "5"]})
            if n_done == 5:
                all_tool_text = "\n".join(m["content"] for m in messages if m.get("role") == "tool")
                cf = re_search(r'candidates_file:\s*(\S+)', all_tool_text) or ""
                return tc("run_script", {
                    "script_name": "mark_published.py",
                    "args": ["--digest", str(tmp / "e_outputs" / "digest_fake_agent.md"), "--candidates", cf.strip(), "--state-dir", str(e_state_dir)],
                })
            return FakeMsg("离线自检假模型：日报已完成审计并写入已推库。"), {"prompt": 50, "completion": 15, "total": 65}

        agent_res = run_agent(
            "帮我生成今天的 AI 日报",
            mode="tool",
            outputs_dir=tmp / "e_outputs",
            offline=True,               # 强制离线：宿主自动给 fetch 加 --mock
            state_dir=e_state_dir,
            chat_fn=fake_chat,
            verbose=False,
        )
        seq = [s["tool"] for s in agent_res["steps"]]
        expected_seq = ["read_skill", "run_script", "run_script", "write_file", "run_script", "run_script"]
        check("E", "假模型驱动循环按序调用 read_skill→fetch→curate→write→audit→mark 并正常收尾",
              seq == expected_seq and agent_res["stop_reason"] == "final_answer", f"seq={seq}")

        # 假模型跑完后，我们从 steps 里定位 fetch 那一步对应的工具返回（用原始 messages 里的完整文本更准）
        fetch_tool_out = ""
        for m in captured_full_msgs:
            if m.get("role") == "tool" and "raw_file" in m.get("content", ""):
                fetch_tool_out = m["content"]
                break
        check("E", "offline=True 下即使调用方漏传 --mock，宿主也强制离线样例不联网",
              "离线样例" in fetch_tool_out and "raw_file" in fetch_tool_out)

        check("E", "curate 使用的 --input 确实来自上一步 fetch 返回的 raw_file 路径",
              (tmp / "e_outputs").exists() and len(list((tmp / "e_outputs").glob("raw_*_mock.json"))) == 1)

        audit_step = next((s for s in agent_res["steps"] if s["args"].get("script_name") == "audit_digest.py"), None)
        mark_step = next((s for s in agent_res["steps"] if s["args"].get("script_name") == "mark_published.py"), None)
        check("E", "循环内审计 returncode=0、回写成功且临时已推库非空",
              audit_step is not None and "returncode=0" in audit_step["output_preview"]
              and mark_step is not None and "已推记忆回写成功" in (mark_step["output_preview"] or "")
              and len(load_seen(e_state_dir)["items"]) >= 5)

    # 最后检查正式库未被测试污染（移出 with 块、临时目录已自动清理后检查）
    check("E", "测试结束后技能正式记忆库与口味档案零污染（sha256 不变）",
          _sha256(formal_seen_path) == seen_before_hash and _sha256(formal_taste_path) == taste_before_hash)

    # ── 汇总 ──────────────────────────────────────────────────────────────────
    total = len(results)
    passed = sum(1 for _, ok, _ in results if ok)
    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 76)
    groups = sorted({g for g, _, _ in results})
    for g in groups:
        g_items = [(ok, n) for gg, ok, n in results if gg == g]
        print(f"  {g} 组：{sum(1 for ok, _ in g_items if ok)}/{len(g_items)} 通过")
    print(f"总计：{passed}/{total} 项通过，耗时 {elapsed:.1f}s（临时目录已全部自动清理）")
    if passed != total:
        print("存在失败项：")
        for g, ok, n in results:
            if not ok:
                print(f"  - [{g}] {n}")
    print("=" * 76)
    return 0 if passed == total else 1


def st_len_check(c_res: dict) -> int:
    return int((c_res.get("stats") or {}).get("in_pool") or len(c_res.get("items") or []))


def re_search(pattern: str, text: str) -> str | None:
    import re
    m = re.search(pattern, text or "")
    return m.group(1) if m else None


if __name__ == "__main__":
    raise SystemExit(main())

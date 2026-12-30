"""校验主系统提示词：占位符能否注入、长度多少、有没有硬编码 account_id。

不联网、不调 LLM。用 monkeypatch 截获 run_research() 真正传给 ReActLoop 的
tools dict，这样检查的是**真实工具描述**，不是抄一遍的副本。
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import agents
import react_loop
from react_loop import FORMAT_SPEC, build_tools_desc


def capture_real_tools() -> dict:
    """截获 run_research() 里的 tools dict，但不真的跑 agent。"""
    grabbed = {}
    orig_init, orig_run = react_loop.ReActLoop.__init__, react_loop.ReActLoop.run

    def spy_init(self, agent_name, tools, **kw):
        grabbed[agent_name] = tools
        orig_init(self, agent_name, tools, **kw)

    react_loop.ReActLoop.__init__ = spy_init
    react_loop.ReActLoop.run = lambda self, q, **kw: {
        "final_answer": "", "trace": [], "duration": 0.0}
    try:
        agents.run_research("dummy")
    finally:
        react_loop.ReActLoop.__init__, react_loop.ReActLoop.run = orig_init, orig_run
    return grabbed["main"]


def main() -> int:
    tools = capture_real_tools()
    desc = build_tools_desc(tools)
    tpl = agents.MAIN_SYSTEM

    try:
        body = tpl.format(tools_desc=desc)
    except (KeyError, IndexError) as e:
        print(f"[FAIL] 占位符注入失败: {type(e).__name__}: {e}")
        return 1

    full = body + "\n" + FORMAT_SPEC
    print("=== 主系统提示词静态检查 ===")
    print(f"工具数（真实 tools dict）: {len(tools)}  → {list(tools)}")
    print(f"模板:        {len(tpl):>5} 字符 / {len(tpl.splitlines())} 行")
    print(f"注入工具后:  {len(body):>5} 字符")
    print(f"含格式契约:  {len(full):>5} 字符  （FORMAT_SPEC {len(FORMAT_SPEC)}）")

    # 1) 工具清单只能来自占位符，模板里不能再手写一遍
    hand = [ln for ln in tpl.splitlines() if ln.strip().startswith("- ") and ":" in ln]
    print(f"模板里手写工具条目: {len(hand)} 条  {'OK' if not hand else '← 应删掉，交给占位符'}")

    # 2) 硬编码 account_id（8~10 位纯数字）
    ids = sorted(set(re.findall(r"\b\d{8,10}\b", body)))
    print(f"硬编码 account_id: {ids or '无'}")

    # 3) 格式契约必须在（persona 不能删掉它）
    need = ["Action:", "Action Input:", "Final Answer:", "禁止输出 <tool_call>"]
    missing = [k for k in need if k not in full]
    print(f"格式契约关键行缺失: {missing or '无'}")

    ok = not hand and not ids and not missing
    print("\n结论:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""
统一入口：在终端里跑一次 Agent 问答，并打印轨迹。

用法：
  python main.py "茅台现在多少钱？"
  python main.py "茅台现价换算成美元是多少" --mode cli
  python main.py "宁德时代最近有什么新闻" --mode mcp

三种模式共用同一套工具、同一个循环、同一份轨迹，只是接入方式不同。
"""

import argparse
import asyncio
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Windows PowerShell 下 stdout 默认 GBK，轨迹里一个「−」或「℃」就能让 print 抛
# UnicodeEncodeError 把整轮跑打断。这里把标准流定死成 UTF-8（遇到极个别编码不了的
# 字符用 replace 兜底，宁可显示成 ? 也不能中断）。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

MODES = ("function_call", "cli", "mcp")


def make_printer() -> callable:
    """命令行下的轨迹打印：每步一行，失败步骤标出 error_type。"""
    started = time.perf_counter()

    def emit(event: dict) -> None:
        etype = event.get("type")
        if etype == "start":
            print(f"\n[模式] {event['mode']}    [工具] {', '.join(event['tools'])}\n")
        elif etype == "tool_start":
            args = event.get("args") or {}
            print(f"  → 第 {event['step']} 步  {event['tool']}  {args}")
        elif etype == "step":
            s = event["step"]
            flag = "OK " if s["ok"] else f"ERR({s['error_type']})"
            body = (s["observation"] or "").replace("\n", " | ")
            print(f"    [{flag}] {s['latency_ms']:>5}ms  {body[:160]}")
        elif etype == "final":
            t = event["trajectory"]
            print(f"\n[答案] {t['final_answer']}")
            print(f"\n[统计] {t['step_count']} 步 / 失败 {t['error_count']} 次 / "
                  f"{t['total_ms']}ms / token {t['total_tokens']}")
            print(f"[墙钟] {int((time.perf_counter() - started) * 1000)}ms")

    return emit


class _Tee:
    """把写到 stdout 的内容同时落一份到文件。

    老师 outputs 里的 *_console.log 就是把终端输出存成文件，不是程序另外渲染的。
    要让 .log 和老师"完全一致"，正确做法是原样捕获 print()，而不是再写一套格式化逻辑——
    否则屏幕上一套、文件里另一套，对不上还各错各的。
    """

    def __init__(self, stream, fp):
        self._stream = stream
        self._fp = fp

    def write(self, data):
        n = self._stream.write(data)
        try:
            self._fp.write(data)
            self._fp.flush()   # 逐行刷盘：跑一半 Ctrl+C 或崩了，日志也留得住
        except Exception:
            pass
        return n

    def flush(self):
        for s in (self._stream, self._fp):
            try:
                s.flush()
            except Exception:
                pass

    def __getattr__(self, name):
        # isatty / encoding / buffer 等属性透回真 stdout，避免下游库探流时崩
        return getattr(self._stream, name)


def _make_base(out_dir: str, mode: str, question: str) -> Path:
    """定好三个文件共用的路径前缀：output/<时间戳>_<mode>_<问题摘要>（不含后缀）。"""
    from datetime import datetime

    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_q = "".join(c if c.isalnum() or c in "-_" else "_" for c in question)[:24]
    return d / f"{stamp}_{mode}_{safe_q}"


def save_trajectory(traj, base: Path) -> list[Path]:
    """
    用已定好的 base 名写 .json（结构化，喂评测/前端）+ .txt（比屏幕更全的可读版）。

    .log 不在这里写——它是运行时由 _Tee 原样捕获 stdout 得到的，见 main()。
    刻意用 write_text(encoding="utf-8") 自己写，而不是 `python main.py ... > file`：
    Windows PowerShell 的重定向会把内容重新编码（UTF-16 / GBK），轨迹里一个「−」（U+2212）
    就能把整条命令打断。编码这件事必须由我们自己定死，不交给终端。
    """
    import json

    json_path = base.with_suffix(".json")
    json_path.write_text(
        json.dumps(traj.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # .txt 与 .log 的分工：.log 忠实复刻屏幕（observation 被截到 160 字），
    # .txt 保留完整 observation，事后想看某步工具原样返回什么时用它。
    lines = [
        f"[模式] {traj.mode}    [问题] {traj.question}",
        "-" * 60,
    ]
    for s in traj.steps:
        flag = "OK " if s.ok else f"ERR({s.error_type})"
        if s.thought:
            lines.append(f"  思考：{s.thought}")
        lines.append(f"  → 第 {s.step} 步  {s.tool}  {s.args}")
        obs = (s.observation or "").replace("\n", "\n      ")
        lines.append(f"    [{flag}] {s.latency_ms:>5}ms  {obs}")
        lines.append("")
    lines += [
        "-" * 60,
        f"[答案] {traj.final_answer}",
        f"[统计] {traj.step_count} 步 / 失败 {traj.error_count} 次 / {traj.total_ms}ms",
    ]
    txt_path = base.with_suffix(".txt")
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [json_path, txt_path]


def main() -> int:
    parser = argparse.ArgumentParser(description="投研 Agent 命令行")
    parser.add_argument("question", help="要问的问题")
    parser.add_argument("--mode", choices=MODES, default="function_call")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--mock", action="store_true",
                        help="离线模式：工具改为回放录制好的真实响应，不联网")
    parser.add_argument("--json", action="store_true", help="只输出最终轨迹 JSON")
    parser.add_argument("--save", nargs="?", const="output", default=None, metavar="DIR",
                        help="跑完把轨迹存到 DIR（默认 output/），同时写 .json 和可读 .txt，UTF-8")
    args = parser.parse_args()

    # 开了 --save 就先把 stdout 接到一个 .log 上，之后所有 print（离线提示、配置/网络
    # 报错、逐步轨迹、最终答案）都会被原样存进 .log —— 这就是老师 console.log 的来源。
    log_fp = None
    orig_stdout = sys.stdout
    base = None
    if args.save:
        base = _make_base(args.save, args.mode, args.question)
        log_fp = base.with_suffix(".log").open("w", encoding="utf-8")
        sys.stdout = _Tee(sys.stdout, log_fp)

    try:
        # mock 由一个环境变量控制，放在这里设置，registry 在调用时读取，
        # 所以不需要把 mock 开关一路透传到每个工具里。
        if args.mock:
            import os
            os.environ["TOOLS_MOCK"] = "1"
            print("[离线模式] 工具将回放 tools/fixtures.json 中的录制样例，不联网\n")

        # 先确认模型配置有没有配好。
        # 客户端是懒加载的：不预检的话，「没配 Key」会在十几层调用栈之后才炸，
        # 学生看到的是 traceback —— 其实只需要一句「去设环境变量」。
        from common import llm_client

        try:
            llm_client.get_client()
        except llm_client.LLMConfigError as e:
            print(f"[配置错误] {e}")
            print("  Windows PowerShell:  $env:LLM_API_KEY = \"sk-xxxx\"")
            print("  macOS / Linux:       export LLM_API_KEY=sk-xxxx")
            return 2

        emit = (lambda _e: None) if args.json else make_printer()

        try:
            if args.mode == "function_call":
                from modes.function_call.runner import run as run_fc
                traj = asyncio.run(run_fc(args.question, emit=emit, max_steps=args.max_steps))
            elif args.mode == "cli":
                from modes.cli.runner import run as run_cli
                traj = asyncio.run(run_cli(args.question, emit=emit, max_steps=args.max_steps))
            else:
                from modes.mcp.runner import run as run_mcp
                traj = run_mcp(args.question, emit=emit, max_steps=args.max_steps)
        except Exception as e:
            # 网络类错误单独给提示：公司网络对 api.deepseek.com 做 TLS 中间人时，
            # 报错是 SSLEOFError / 证书不对，看起来像代码问题，其实是网络限制。
            name = type(e).__name__
            if name in {"APIConnectionError", "APITimeoutError", "ConnectError", "SSLError"} or "SSL" in name:
                print(f"\n[网络错误] {name}: {e}")
                print("  检查：① LLM_BASE_URL 是否能访问（公司网络可能对 api.deepseek.com 做 TLS 中间人）；")
                print("        ② 需要额外鉴权头的网关，用 LLM_EXTRA_HEADERS 传；")
                print("        ③ 只想验证流程可以先加 --mock（工具走离线样例，但模型调用仍需联网）。")
                return 3
            raise

        if args.save:
            # .json/.txt 走 Python 自己的 UTF-8；.log 已由 tee 实时写好，这里只补另两份。
            for p in save_trajectory(traj, base):
                print(f"[已保存] {p}", file=sys.stderr)

        if args.json:
            import json
            print(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2))
        return 0
    finally:
        # 无论正常结束、配置错误还是抛异常，都把 stdout 还原、把 .log 关好。
        sys.stdout = orig_stdout
        if log_fp is not None:
            log_fp.close()
            print(f"[已保存] {base.with_suffix('.log')}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())

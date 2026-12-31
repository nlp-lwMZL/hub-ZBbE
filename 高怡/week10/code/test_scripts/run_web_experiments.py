"""联网 agent 的两类补充实验（不改变主评测口径）。

用法：
    # 1) 实时探针：5 道只有当天才知道的题
    python scripts/run_web_experiments.py live

    # 2) 检索消融：工具照常绑定，但每次调用都返回空结果
    python scripts/run_web_experiments.py ablation

    # 可选：--limit / --ids / --model
结果落 output/<eval_id>/dev/<run_id>/，trace 落 runs/<eval_id>/dev/<run_id>/，
与主评测的 web 目录互不覆盖。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.base import ROOT  # noqa: E402
from eval.web.web_eval import WebEval  # noqa: E402


class LiveProbeEval(WebEval):
    """实时探针：题集只含提问当天才有的事实。"""

    eval_id = "web_live"
    dataset = ROOT / "data" / "dev" / "questions_web_live.json"


class AblationEval(WebEval):
    """检索消融：工具仍在 schema 里、仍可调用，但每次都返回空结果。

    这样模型面对的环境是「有工具、但查不到东西」，
    如果答案仍然正确，说明它并没有依赖检索内容（即凭记忆作答）。
    """

    eval_id = "web_ablation"
    dataset = ROOT / "data" / "dev" / "questions_web.json"

    def run_one(self, case: dict[str, Any], exp: dict[str, Any], trace_dir: Path) -> Path:
        from tools import mock_injector

        mock_injector.set_for_case("empty_result", tool="web_search")
        try:
            return super().run_one(case, exp, trace_dir)
        finally:
            mock_injector.clear()


def main() -> None:
    parser = argparse.ArgumentParser(description="联网 agent 补充实验")
    parser.add_argument("mode", choices=["live", "ablation"])
    parser.add_argument("--split", default="dev")
    parser.add_argument("--ids", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--thinking", default="disabled", choices=["disabled", "enabled"])
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    cls = LiveProbeEval if args.mode == "live" else AblationEval
    ev = cls(
        split=args.split,
        out_dir=args.out_dir,
        limit=args.limit,
        ids=args.ids,
        exp="W1_builtin",
        model=args.model,
        thinking=args.thinking,
        max_steps=args.max_steps,
    )
    ev.run()


if __name__ == "__main__":
    main()

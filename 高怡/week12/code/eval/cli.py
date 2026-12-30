"""评测统一入口。

用法
----
python -m eval.cli --eval rag --split dev
python -m eval.cli --eval rag --exp E1_hybrid_rewrite --limit 3
python -m eval.cli --eval rag --reuse-trace --reuse-trace-from output/subagent --cache <cache.json>

一次运行 = 一个 run_id：trace 统一落 output/subagent/eval-<eval_id>-<split>-<exp_id>-<case_id>/main.jsonl
（子智能体 trace 与其同目录平铺为 sub-*.jsonl），结果落 output/<eval_id>/<split>/<run_id>/，跑多少遍都不会互相覆盖。

加新评测只有两步：
  1. 写一个 BaseEval 子类（声明 eval_id / dataset，实现 experiments/run_one/judge/aggregate/render）
  2. 在下面的 EVALS 里登记一行
"""
from __future__ import annotations

import argparse
import sys

from eval.base import BaseEval


def registry() -> dict[str, type[BaseEval]]:
    """评测注册表（懒加载，避免 import 一个评测就拉全部依赖）。"""
    from eval.rag.rag_eval import RagEval
    from eval.subagent.subagent_eval import SubagentEval
    from eval.web.web_eval import WebEval

    return {"rag": RagEval, "subagent": SubagentEval, "web": WebEval}


def build_parser(eval_id: str, cls: type[BaseEval],
                 choices: list[str] | None = None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=f"python -m eval.cli --eval {eval_id}",
                                description=f"{eval_id} 评测")
    p.add_argument("--eval", dest="eval_id", required=True, choices=choices or [eval_id])
    p.add_argument("--split", default="dev", choices=["dev", "validate"])
    p.add_argument("--limit", type=int, default=None, help="只跑前 N 题（冒烟用）")
    p.add_argument("--ids", default=None, help="逗号分隔的题号，如 R01,R12")
    p.add_argument("--reuse-trace", action="store_true", help="复用已有 trace，只重判")
    p.add_argument("--reuse-trace-from", default=None,
                   help="重判用哪个 trace 根目录（默认统一根 output/subagent）")
    p.add_argument("--out-dir", default=None,
                   help="结果输出目录（默认 output/<eval_id>/<split>/<run_id>，不覆盖历史）")
    cls.add_arguments(p)
    return p


def main() -> int:
    evals = registry()
    argv = sys.argv[1:]

    # 没指定 --eval 但想看帮助：先告诉他有哪些评测，再给一个的完整参数
    if "--eval" not in argv and any(a in ("-h", "--help") for a in argv):
        print(__doc__)
        print("可用评测：" + "、".join(sorted(evals)))
        print(f"\n下面是 {sorted(evals)[0]} 的全部参数：")
        build_parser(sorted(evals)[0], evals[sorted(evals)[0]], sorted(evals)).print_help()
        return 0

    # 第一遍只为了知道是哪个评测，第二遍才装上它的专属参数
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--eval", dest="eval_id", required=True, choices=sorted(evals))
    known, _ = pre.parse_known_args()

    cls = evals[known.eval_id]
    args = build_parser(known.eval_id, cls, sorted(evals)).parse_args()

    kwargs = vars(args)
    kwargs.pop("eval_id", None)
    evaluator = cls(**kwargs)
    evaluator.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())

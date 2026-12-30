"""检查 gold 数字在 trace 里的首次出现位置。

用途：判断「答案里的关键数字」是先从检索结果进入上下文，还是只出现在最终答案里。
不是因果证明，只是时序证据：如果数字只在 final/model_out 出现，说明它没经过检索。

用法：
    python eval/check_grounding_order.py --exp W1_builtin
    python eval/check_grounding_order.py --run 20261217_194958 --exp W1_builtin --out output/web/grounding_order.md

trace 查找顺序：指定 --run 时兼容旧目录 runs/web/dev/<run>/<exp>/<case>.jsonl；
否则读取统一目录 output/subagent/eval-web-dev-<exp>-<case>/main.jsonl。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.base import ROOT  # noqa: E402
from eval.judge.metrics import must_contain_ok  # noqa: E402
from subagent import trace_meta  # noqa: E402

RETRIEVAL_TYPES = {"tool_return", "retrieval"}
ANSWER_TYPES = {"final", "model_out"}


def load_trace(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def first_hit(rows: list[dict], group: list[str]) -> tuple[int | None, str | None]:
    for index, row in enumerate(rows):
        text = json.dumps(row, ensure_ascii=False)
        if must_contain_ok(text, [group])["ok"]:
            return index, row.get("type")
    return None, None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=None, help="旧布局 runs/web/dev/<run_id>/<exp>（可选）")
    parser.add_argument("--exp", default="W1_builtin")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    legacy_dir = (
        ROOT / "runs" / "web" / "dev" / args.run / args.exp
        if args.run else None
    )
    if legacy_dir is not None and not legacy_dir.exists():
        legacy_dir = None

    dataset = json.loads((ROOT / "data" / "dev" / "questions_web.json").read_text(encoding="utf-8"))
    cases = [q for q in dataset["questions"] if q["category"] in ("A", "B", "C")]

    rows_out = []
    for case in cases:
        if legacy_dir is not None:
            trace_path = legacy_dir / f"{case['id']}.jsonl"
        else:
            sid = trace_meta.safe_name(f"eval-web-dev-{args.exp}-{case['id']}")
            trace_path = trace_meta.TRACE_BASE / sid / "main.jsonl"
        if not trace_path.exists():
            rows_out.append({"id": case["id"], "status": "trace_missing"})
            continue
        rows = load_trace(trace_path)
        groups = (case.get("gold") or {}).get("must_contain") or []
        details = []
        for group in groups:
            index, mtype = first_hit(rows, group)
            details.append({"group": group, "index": index, "type": mtype,
                            "before_final": bool(index is not None and index < len(rows) - 1)})
        types = [d["type"] for d in details if d["type"]]
        if not types:
            status = "not_found"
        elif all(t in RETRIEVAL_TYPES for t in types):
            status = "retrieved_first"
        elif all(t in ANSWER_TYPES for t in types):
            status = "answer_only"
        else:
            status = "mixed"
        rows_out.append({
            "id": case["id"], "status": status,
            "n_messages": len(rows),
            "details": details,
            "first_types": types,
        })

    counts: dict[str, int] = {}
    for row in rows_out:
        counts[row["status"]] = counts.get(row["status"], 0) + 1

    lines = [
        "# gold 数字在 trace 中的首次出现位置",
        "",
        f"- run：`{args.run}` / `{args.exp}`",
        f"- 题数：A/B/C 共 {len(cases)} 题",
        f"- 统计：{counts}",
        "",
        "| 题号 | 消息数 | 首次出现位置 | 状态 |",
        "| --- | --- | --- | --- |",
    ]
    for row in rows_out:
        if row["status"] == "trace_missing":
            lines.append(f"| {row['id']} | - | - | trace 缺失 |")
            continue
        detail = "；".join(f"{d['type']}@{d['index']}" for d in row["details"])
        lines.append(f"| {row['id']} | {row['n_messages']} | {detail} | {row['status']} |")

    report = "\n".join(lines)
    print(report)
    if args.out:
        out_path = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report + "\n", encoding="utf-8")
        print(f"\n→ {out_path}")


if __name__ == "__main__":
    main()

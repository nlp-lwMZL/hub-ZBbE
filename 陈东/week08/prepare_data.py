"""
作业准备：把 LCQMC 组织成课程脚本要求的三文件结构。

课程 common/data.py 把文件名写死为 train.jsonl / validation.jsonl / test.jsonl，
而 data/lcqmc/ 里给的是 train_sample_30k.jsonl，所以复制 + 重命名到
homework/data/lcqmc/，不动课程原始 data/ 目录。

同时做一次数据体检（条数 / 正例率 / 字段 / 是否有 -1 标签），
这决定了后面阈值和指标怎么读。

用法：python homework/prepare_data.py
"""

import json
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from work8_common import HW_DATA, SRC_LCQMC

# (源文件名, 目标文件名)
FILES = [
    ("train_sample_30k.jsonl", "train.jsonl"),
    ("validation.jsonl", "validation.jsonl"),
    ("test.jsonl", "test.jsonl"),
]


def audit(path: Path) -> dict:
    rows = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    labels = Counter(r["label"] for r in rows)
    n = len(rows)
    pos = labels.get(1, 0)
    lens = [len(r["sentence1"]) + len(r["sentence2"]) for r in rows]
    lens.sort()
    return {
        "n": n,
        "pos": pos,
        "neg": labels.get(0, 0),
        "other": {k: v for k, v in labels.items() if k not in (0, 1)},
        "pos_ratio": round(pos / n, 4) if n else 0.0,
        "keys": sorted(rows[0].keys()) if rows else [],
        "len_p50": lens[len(lens) // 2] if lens else 0,
        "len_p95": lens[int(len(lens) * 0.95)] if lens else 0,
    }


def main():
    stats = {}
    for src_name, dst_name in FILES:
        src = SRC_LCQMC / src_name
        dst = HW_DATA / dst_name
        if not src.exists():
            raise SystemExit(f"[error] 缺源文件：{src}")
        shutil.copy2(src, dst)
        s = audit(dst)
        stats[dst_name] = s
        print(f"[ok] {src_name} → {dst.name}  "
              f"{s['n']:,} 条 | 正例 {s['pos']:,} ({s['pos_ratio']:.1%}) "
              f"| 字段 {s['keys']} | 句对长度 p50={s['len_p50']} p95={s['len_p95']}")

        bad = s["other"]
        if bad:
            print(f"  [warn] 存在非 0/1 标签：{bad}（课程脚本按二分类处理，需先确认）")

    (HW_DATA / "audit.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n数据体检 → {HW_DATA / 'audit.json'}")
    print(f"课程脚本数据目录：{HW_DATA}")


if __name__ == "__main__":
    main()

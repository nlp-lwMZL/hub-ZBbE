"""
作业基线：BM25（零污染版本）

为什么不直接跑 baseline/bm25.py：
  那个脚本把 method 名写死成 "bm25"，日志会覆盖项目 outputs/logs/bm25_eval.json，
  并且会把本次结果混进课程的 baseline_eval.json 汇总。作业要求产物独立，
  因此这里**复用课程同一套实现与评测函数**（BM25 类、search_threshold、binary_metrics），
  只把输出改写到 homework/outputs/logs。

口径与课程一致：
  - IDF 只用训练集句子统计（不看评估集）
  - 单字 + 相邻双字分词
  - 阈值用 search_threshold 在评估集上搜索（与课程 bm25.py 行为相同，报告中注明）

用法：python homework/run_bm25.py
"""

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from work8_common import HW_DATA, HW_LOG, ensure_course_on_path

ensure_course_on_path()

from baseline.bm25 import BM25, tokenize            # 复用课程实现
from common.data import load_jsonl
from common.metrics import binary_metrics
from common.threshold import search_threshold


def main(split: str = "validation", k1: float = 1.5, b: float = 0.75, limit: int = 0):
    t0 = time.time()

    train_rows = load_jsonl(HW_DATA / "train.jsonl")
    sents = set()
    for r in train_rows:
        sents.add(r["sentence1"])
        sents.add(r["sentence2"])
    corpus_tokens = [tokenize(s) for s in sents]
    bm25 = BM25(corpus_tokens, k1=k1, b=b)
    print(f"训练集 {len(train_rows):,} 对 → 去重句子 {len(sents):,} 句，"
          f"平均长度 {bm25.avgdl:.1f} token")

    rows = load_jsonl(HW_DATA / f"{split}.jsonl")
    if limit > 0:
        rows = rows[:limit]
    labels = [r["label"] for r in rows]

    t_score = time.time()
    tok1 = [tokenize(r["sentence1"]) for r in rows]
    tok2 = [tokenize(r["sentence2"]) for r in rows]
    scores = [bm25.score(a, b) for a, b in zip(tok1, tok2)]
    score_s = time.time() - t_score

    thr = search_threshold(scores, labels)
    met = binary_metrics(labels, [int(s >= thr) for s in scores])
    met["threshold"] = thr
    met["score_min"] = round(float(min(scores)), 4)
    met["score_max"] = round(float(max(scores)), 4)

    runtime = time.time() - t0
    print(f"\nBM25（LCQMC {split}，{len(rows):,} 条）")
    print(f"  最优阈值 : {thr:.4f}")
    print(f"  Accuracy : {met['accuracy']:.4f}")
    print(f"  F1(w)    : {met['f1']:.4f}")
    print(f"  F1(正例) : {met['f1_pos']:.4f}")

    out = {
        "method": "bm25",
        "dataset": f"lcqmc/{split}.jsonl",
        "metrics": met,
        "config": {"k1": k1, "b": b, "split": split, "n_samples": len(rows)},
        "runtime_s": round(runtime, 2),
        "score_ms_per_pair": round(score_s / max(len(rows), 1) * 1000, 3),
    }
    HW_LOG.mkdir(parents=True, exist_ok=True)
    (HW_LOG / "bm25_eval.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[log] → {HW_LOG / 'bm25_eval.json'}")


if __name__ == "__main__":
    main()

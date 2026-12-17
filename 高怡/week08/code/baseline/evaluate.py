"""
Baseline 统一评估入口 + 统一输出目录

用法：
    python baseline/evaluate.py
    python baseline/evaluate.py --methods bm25 edit_distance
"""

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common.utils import load_jsonl, set_seed  # noqa: E402
from common.metrics import evaluate  # noqa: E402
from common.output_manager import OutputManager  # noqa: E402
from common.plotting import plot_all_eval  # noqa: E402
from baseline.bm25_scorer import BM25Scorer  # noqa: E402
from baseline.edit_distance_scorer import EditDistanceScorer  # noqa: E402


def score_with_bm25(data, normalize=True):
    scorer = BM25Scorer()
    scorer.build_index([d["fund_text"] for d in data])
    scores = []
    for item in data:
        s = scorer.score(item["query"], item["fund_text"])
        if normalize:
            s = scorer.normalize_score(s, item["query"], item["fund_text"])
        scores.append(s)
    return scores


def score_with_edit_distance(data, mode="hybrid"):
    scorer = EditDistanceScorer(mode=mode)
    return [scorer.score(d["query"], d["fund_text"]) for d in data]


def run_one(method: str, data, scores, out_dir_name: str):
    """单个 baseline 方法的完整评估 + 输出"""
    out = OutputManager(out_dir_name)
    out.start_stdout_tee()

    labels = [d["label"] for d in data]
    result = evaluate(labels, scores, method_name=method, verbose=True)
    threshold = result["threshold"]
    y_pred = [1 if s >= threshold else 0 for s in scores]

    out.save_config({"method": method, "n_samples": len(data),
                     "pos_ratio": float(np.mean(labels))})
    out.save_report(result)
    out.save_predictions(data, scores, y_pred)
    plot_all_eval(labels, scores, y_pred, os.path.join(out.run_dir, "plots"))

    print(f"产物 → {out.run_dir}")
    out.close_stdout_tee()


def main():
    set_seed(42)
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/dataset/valid.jsonl")
    parser.add_argument("--methods", nargs="+", default=["bm25", "edit_distance"],
                        choices=["bm25", "edit_distance"])
    parser.add_argument("--edit-mode", default="hybrid",
                        choices=["char", "word", "hybrid"])
    parser.add_argument("--no-normalize", action="store_true")
    args = parser.parse_args()

    data = load_jsonl(os.path.join(ROOT, args.data))
    print(f"数据: {len(data)} 条, pos_ratio={np.mean([d['label'] for d in data]):.2%}\n")

    if "bm25" in args.methods:
        print(">>> BM25 评分中 ...")
        scores = score_with_bm25(data, normalize=not args.no_normalize)
        run_one("BM25", data, scores, "bm25")

    if "edit_distance" in args.methods:
        print(">>> 编辑距离评分中 ...")
        scores = score_with_edit_distance(data, mode=args.edit_mode)
        run_one(f"EditDistance({args.edit_mode})", data, scores, "edit_distance")


if __name__ == "__main__":
    main()

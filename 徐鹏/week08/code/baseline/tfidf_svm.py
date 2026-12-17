# -*- coding: utf-8 -*-
"""
TF-IDF + LinearSVC 基线 —— 传统机器学习做文本匹配的"标准答案"

为什么要有这个基线（教学价值）：
  在 BERT 之前，文本匹配的工业做法就是「把句对变成向量 + 训练一个线性分类器」。
  它比 BM25/编辑距离强（因为它**从数据里学**权重），但比 BERT 弱（因为它只看字面 n-gram，
  不懂语序之外的语义）。三者放一起，正好构成一条清晰的能力阶梯：
      编辑距离/Jaccard（0 训练） < BM25（0 训练，带 IDF） < TF-IDF+SVM（弱训练） < BERT（预训练+微调）

特征工程的三个关键决定（都在下面注释里）：
  1. **字符 n-gram（1~3）**而不是分词：中文不需要词典，且 n-gram 天然带一点语序信息。
  2. **把两句拼成一个文档**再向量化：这样"两句都有的词"在特征里出现两次，
     TF-IDF 权重自然更高 —— 是一种极简的"交互特征"，不需要手工造交叉项。
  3. **LinearSVC 的 decision_function 也要搜阈值**：很多人直接 `> 0` 判正类，
     但在不均衡数据上（正例 31%），最优切点几乎不会正好在 0。

使用方式（在项目根目录下执行）：
  python baseline/tfidf_svm.py
  python baseline/tfidf_svm.py --C 2.0 --ngram_max 2

产物：
  outputs/logs/tfidf_svm_eval.json       本次评测结果
  outputs/logs/tfidf_svm_console.log     本次运行的屏幕输出
  outputs/logs/baseline_eval.json        三个基线共用的汇总表

依赖：
  pip install scikit-learn
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import sys
import time
from pathlib import Path

# ── 让 `import common` 能找到项目根（本文件在 <项目>/baseline/xxx.py）──────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from common.data import load_jsonl
from common.log_utils import EvalLogger
from common.metrics import binary_metrics
from common.threshold import search_threshold

# ── 默认路径 ──────────────────────────────────────────────────────────────
ROOT     = Path(__file__).parent.parent
DATA_DIR = ROOT / "data" / "afqmc"
LOG_DIR  = ROOT / "outputs" / "logs"


def pair_text(row) -> str:
    """把句对变成一段文本：保留一句内的空格语义，并用分隔符隔开两句。"""
    return row["sentence1"] + " " + row["sentence2"]


def update_baseline_summary(method: str, metrics: dict, runtime_s: float, **extra) -> None:
    """把本次结果合并进 outputs/logs/baseline_eval.json（三个基线共用一个文件）。"""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = LOG_DIR / "baseline_eval.json"
    doc = {}
    if path.exists():
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            doc = {}
    doc.setdefault("dataset", "afqmc / validation.jsonl（全量 4,316 条）")
    doc.setdefault("note", "三个无训练/弱训练基线，与 BERT 三路同口径（Acc / F1 weighted / F1 正例）")
    methods = doc.setdefault("methods", {})
    methods[method] = {"metrics": metrics, "runtime_s": round(float(runtime_s), 2), **extra}
    doc["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[log] 基线汇总已更新 → {path.relative_to(ROOT)}")


def parse_args():
    parser = argparse.ArgumentParser(description="TF-IDF + LinearSVC 文本匹配基线")
    parser.add_argument("--data_dir", default=str(DATA_DIR), type=str)
    parser.add_argument("--split",    default="validation", choices=["validation", "test"])
    parser.add_argument("--C",        default=1.0, type=float, help="SVM 正则强度（越大越拟合训练集）")
    parser.add_argument("--ngram_min", default=1, type=int)
    parser.add_argument("--ngram_max", default=3, type=int,
                        help="n-gram 上界：3 已能覆盖大部分短语，再大只会变慢")
    parser.add_argument("--max_features", default=300000, type=int,
                        help="特征数上限：控制内存与训练时间（本机 34K 样本够用）")
    return parser.parse_args()


def main():
    args = parse_args()
    logger = EvalLogger(method="tfidf_svm", args=args, root=ROOT)
    t0 = time.time()

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC

    # ── 数据 ────────────────────────────────────────────────────────────
    train_rows = load_jsonl(Path(args.data_dir) / "train.jsonl")
    eval_rows  = load_jsonl(Path(args.data_dir) / f"{args.split}.jsonl")
    print(f"训练集 {len(train_rows):,} 对 | 评估集（{args.split}）{len(eval_rows):,} 对")
    print(f"训练集正例比例 {sum(r['label'] for r in train_rows)/len(train_rows)*100:.1f}%")

    # ── 特征：字符 n-gram TF-IDF ────────────────────────────────────────
    # analyzer="char_wb" 会先按空格切"词"，再在词内做字符 n-gram —— 对中文等价于整句字符 n-gram，
    # 但不会把跨句边界的字符拼成奇怪的 n-gram（我们的 pair_text 用了空格分隔）。
    vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(args.ngram_min, args.ngram_max),
        min_df=2,                       # 只出现 1 次的 n-gram 基本是噪声，丢掉又快又准
        max_features=args.max_features,
        sublinear_tf=True,              # 用 1+log(tf) 抑制高频词的统治力
    )
    t_vec = time.time()
    # 注意：**只在训练集上 fit**，评估集只 transform —— 否则就是把评估集的词表/IDF 泄漏进模型
    X_train = vec.fit_transform([pair_text(r) for r in train_rows])
    y_train = [r["label"] for r in train_rows]
    X_val   = vec.transform([pair_text(r) for r in eval_rows])
    y_val   = [r["label"] for r in eval_rows]
    print(f"特征维度 {X_train.shape[1]:,}，向量化耗时 {time.time()-t_vec:.1f}s")

    # ── 训练线性 SVM ────────────────────────────────────────────────────
    clf = LinearSVC(C=args.C, max_iter=5000, dual="auto")
    t_fit = time.time()
    clf.fit(X_train, y_train)
    fit_s = time.time() - t_fit
    print(f"LinearSVC 训练完成，耗时 {fit_s:.1f}s")

    # ── 打分 + 阈值搜索 ─────────────────────────────────────────────────
    # decision_function 是"到超平面的有符号距离"，>0 判正类只是它的**默认**切点。
    # 在不均衡数据上，最优切点通常偏离 0，所以这里和 BiEncoder 一样搜一遍。
    t_pred = time.time()
    scores = clf.decision_function(X_val).tolist()
    pred_s = time.time() - t_pred

    thr = search_threshold(scores, y_val)
    met = binary_metrics(y_val, [int(s >= thr) for s in scores])
    met["threshold"] = thr

    met_default = binary_metrics(y_val, [int(s >= 0.0) for s in scores])   # 默认切点 0 的对照

    print(f"\n{'='*70}")
    print(f"TF-IDF({args.ngram_min}-{args.ngram_max} gram) + LinearSVC（{args.split}，{len(eval_rows):,} 条）")
    print(f"  decision 区间   : {min(scores):.3f} ~ {max(scores):.3f}")
    print(f"  搜索到的最优阈值: {thr:.4f}")
    print(f"  Accuracy       : {met['accuracy']:.4f}")
    print(f"  F1 (weighted)  : {met['f1']:.4f}")
    print(f"  F1 (正例)      : {met['f1_pos']:.4f}")
    print(f"  [对照] 阈值=0 时: Acc {met_default['accuracy']:.4f} / F1(w) {met_default['f1']:.4f}")
    print(f"  推理耗时       : {pred_s:.1f}s（{pred_s/max(len(eval_rows),1)*1000:.3f} ms/对）")
    print("\n注：这个基线的特征是纯字面 n-gram，同义改写（换词不换意思）依然抓不住，")
    print("    所以它和 BERT 的差距就是「预训练语义表示」真正带来的收益。")

    runtime = time.time() - t0
    update_baseline_summary(
        "tfidf_svm", met, runtime,
        C=args.C, ngram=f"{args.ngram_min}-{args.ngram_max}",
        n_features=int(X_train.shape[1]), fit_s=round(fit_s, 1),
        n_samples=len(eval_rows),
        metrics_at_default_threshold=met_default,
    )
    logger.finalize(
        metrics=met,
        n_samples=len(eval_rows), split=args.split,
        C=args.C, ngram=f"{args.ngram_min}-{args.ngram_max}",
        n_features=int(X_train.shape[1]), fit_s=round(fit_s, 1),
        metrics_at_default_threshold=met_default,
    )


if __name__ == "__main__":
    main()

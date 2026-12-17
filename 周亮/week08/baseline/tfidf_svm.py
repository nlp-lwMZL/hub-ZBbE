# -*- coding: utf-8 -*-
"""TF-IDF + LinearSVC 基线 —— 弱训练、从数据里学权重的字面匹配。

设计决定（与本次作业约定一致）：
  * 字符 1~2 gram（单字 + 相邻双字），与 BM25 同一套切分口径；不依赖 jieba。
  * 句对拼成 "s1 s2" 一段文本；char_wb 保证双字不跨空格（不会把两句边界拼成一个 bigram）。
  * 词表与 IDF 只在 train_sample_10k.jsonl 上 fit，val/test 只 transform。
  * decision_function 的切点同样在 validation 上按 F1(正例) 搜，test 用冻结阈值。
  * 所有产物写到 <week8>/outputs/。

运行（本机默认 python3 没有 sklearn，请用 conda 环境）：
  /opt/miniconda3/envs/py312-tc/bin/python baseline/tfidf_svm.py
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "bq_corpus"
OUT_DIR = ROOT / "outputs"
SPLITS = (
    ("train", "train_sample_10k.jsonl"),
    ("validation", "validation.jsonl"),
    ("test", "test.jsonl"),
)


# ── 数据 ──────────────────────────────────────────────────────────────────
def load_jsonl(path):
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_all(data_dir, max_chars):
    out, trunc = {}, {}
    for split, filename in SPLITS:
        raw = load_jsonl(data_dir / filename)
        clipped_pairs = 0
        clipped_sentences = 0
        rows = []
        for r in raw:
            s1, s2 = r["sentence1"], r["sentence2"]
            n1 = len(s1) > max_chars
            n2 = len(s2) > max_chars
            clipped_pairs += int(n1 or n2)
            clipped_sentences += int(n1) + int(n2)
            rows.append({
                "sentence1": s1[:max_chars],
                "sentence2": s2[:max_chars],
                "label": int(r["label"]),
            })
        out[split] = rows
        trunc[split] = {
            "n": len(raw),
            "truncated_pairs": clipped_pairs,
            "truncated_sentences": clipped_sentences,
        }
    return out, trunc


def pair_text(row):
    return row["sentence1"] + " " + row["sentence2"]


# ── 指标：纯 numpy，不依赖 sklearn ────────────────────────────────────────
def roc_auc(y, scores):
    n_pos = int((y == 1).sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(y), dtype=float)
    i = 0
    while i < len(y):
        j = i
        while j + 1 < len(y) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def metrics(labels, scores, threshold):
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    pred = (s >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    den = 2 * tp + fp + fn
    return {
        "n": int(len(y)),
        "accuracy": float((pred == y).mean()),
        "f1_pos": float(2 * tp / den) if den else 0.0,
        "auc": roc_auc(y, s),
        "threshold": float(threshold),
    }


def search_threshold(labels, scores, n_candidates=201):
    """decision_function 量纲无关：min~max 等距搜 F1(正例) 最大。"""
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    lo, hi = float(s.min()), float(s.max())
    if hi <= lo:
        hi = lo + 1e-6
    candidates = np.linspace(lo, hi, n_candidates)
    pred = s[None, :] >= candidates[:, None]
    tp = (pred & (y == 1)[None, :]).sum(axis=1)
    fp = (pred & (y == 0)[None, :]).sum(axis=1)
    fn = ((~pred) & (y == 1)[None, :]).sum(axis=1)
    den = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, den, out=np.zeros_like(den, dtype=float), where=den > 0)
    best = int(np.argmax(f1))
    return float(candidates[best]), float(f1[best])


# ── 产物 ──────────────────────────────────────────────────────────────────
def write_result(method, result):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{method}_eval.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    summary_path = OUT_DIR / "baseline_eval.json"
    doc = {}
    if summary_path.exists():
        try:
            doc = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            doc = {}
    doc.setdefault("dataset", "bq_corpus: train_sample_10k / validation / test")
    doc.setdefault("protocol", {
        "idf_source": "train only",
        "threshold": "searched on validation by F1(pos), frozen on test",
        "metrics": ["accuracy", "f1_pos", "auc"],
        "max_chars_per_sentence": 200,
    })
    doc.setdefault("methods", {})[method] = result
    doc["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    summary_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[产物] {OUT_DIR / f'{method}_eval.json'}")
    print(f"[产物] {summary_path}")


def parse_args():
    p = argparse.ArgumentParser(description="TF-IDF + LinearSVC 基线（BQ 语料）")
    p.add_argument("--data_dir", default=str(DATA_DIR))
    p.add_argument("--out_dir", default=str(OUT_DIR))
    p.add_argument("--max_chars", type=int, default=200, help="每句截断长度，三方法统一")
    p.add_argument("--C", type=float, default=1.0, help="LinearSVC 正则强度")
    p.add_argument("--min_df", type=int, default=2)
    p.add_argument("--max_features", type=int, default=300000)
    p.add_argument("--limit", type=int, default=0, help="只评估前 N 条（调试用）")
    return p.parse_args()


def main():
    global OUT_DIR
    args = parse_args()
    OUT_DIR = Path(args.out_dir)
    t0 = time.time()

    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.svm import LinearSVC
    except ImportError as exc:
        raise SystemExit(
            "需要 scikit-learn。请用 /opt/miniconda3/envs/py312-tc/bin/python 运行，"
            "或执行 pip install scikit-learn"
        ) from exc

    data, trunc = load_all(Path(args.data_dir), args.max_chars)
    train = data["train"]
    val, test = data["validation"], data["test"]
    if args.limit > 0:
        val, test = val[:args.limit], test[:args.limit]
    y_train = [r["label"] for r in train]
    y_val = [r["label"] for r in val]
    y_test = [r["label"] for r in test]
    print(f"train {len(train):,} 对 | validation {len(val):,} 对 | test {len(test):,} 对")
    for split, st in trunc.items():
        print(f"  {split}: 截断 {st['truncated_pairs']:,} 对 / {st['truncated_sentences']:,} 句 "
              f"(每句上限 {args.max_chars} 字)")

    vec = TfidfVectorizer(
        analyzer="char_wb",              # 空格隔开两句，双字不会跨句边界
        ngram_range=(1, 2),              # 单字 + 相邻双字，与 BM25 一致
        min_df=args.min_df,
        max_features=args.max_features,
        sublinear_tf=True,
    )
    t_vec = time.time()
    X_train = vec.fit_transform([pair_text(r) for r in train])   # 只在 train 上 fit
    X_val = vec.transform([pair_text(r) for r in val])
    X_test = vec.transform([pair_text(r) for r in test])
    vec_s = time.time() - t_vec
    print(f"特征维度 {X_train.shape[1]:,} | 向量化 {vec_s:.1f}s")

    clf = LinearSVC(C=args.C, max_iter=5000, dual="auto")
    t_fit = time.time()
    clf.fit(X_train, y_train)
    fit_s = time.time() - t_fit
    print(f"LinearSVC 训练完成 {fit_s:.1f}s")

    s_val = clf.decision_function(X_val)
    s_test = clf.decision_function(X_test)
    thr, val_f1 = search_threshold(y_val, s_val)
    met_val = metrics(y_val, s_val, thr)
    met_test = metrics(y_test, s_test, thr)
    met_default = metrics(y_val, s_val, 0.0)   # 默认 0 切点对照

    result = {
        "method": "tfidf_svm",
        "params": {
            "C": args.C,
            "min_df": args.min_df,
            "ngram_range": [1, 2],
            "analyzer": "char_wb",
            "max_features": args.max_features,
            "n_features": int(X_train.shape[1]),
            "fit_time_s": round(fit_s, 2),
        },
        "data": trunc,
        "threshold_source": "validation: argmax F1(pos)",
        "val_search_f1_pos": val_f1,
        "validation": met_val,
        "test": met_test,
        "validation_at_default_threshold_0": met_default,
        "runtime_s": round(time.time() - t0, 2),
    }

    print("\n" + "=" * 72)
    print(f"TF-IDF(1-2gram) + LinearSVC (C={args.C})")
    print(f"validation decision 区间 {min(s_val):.3f} ~ {max(s_val):.3f} | "
          f"最优阈值 {thr:.4f} (F1 pos {val_f1:.4f})")
    print(f"{'split':<14}{'Acc':>9}{'F1(pos)':>10}{'AUC':>9}{'N':>8}")
    for name, m in (("validation", met_val), ("test", met_test)):
        print(f"{name:<14}{m['accuracy']:>9.4f}{m['f1_pos']:>10.4f}"
              f"{m['auc']:>9.4f}{m['n']:>8,}")
    print(f"[对照] 阈值=0: Acc {met_default['accuracy']:.4f} / "
          f"F1(pos) {met_default['f1_pos']:.4f}")
    print(f"耗时 {result['runtime_s']}s")
    write_result("tfidf_svm", result)


if __name__ == "__main__":
    main()

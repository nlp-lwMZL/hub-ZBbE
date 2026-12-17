# -*- coding: utf-8 -*-
"""编辑距离 / 字符 Jaccard 基线 —— 零训练、纯字面相似度。

设计决定（与本次作业约定一致）：
  * 同一个文件里做两个变体：归一化 Levenshtein 相似度、字符集合 Jaccard。
  * 每句先截到 200 字，避免 O(n*m) 的 DP 在极端长样本上爆时间。
  * 两个变体分别在 validation 上按 F1(正例) 最大搜阈值，test 用冻结阈值评估。
  * 所有产物写到 <week8>/outputs/。

运行：
  /opt/miniconda3/envs/py312-tc/bin/python baseline/edit_distance.py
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


# ── 两个相似度函数 ────────────────────────────────────────────────────────
def levenshtein_ratio(a, b):
    """1 - 编辑距离 / 较长串长度，值域 0~1。滚动数组，空间 O(min(n,m))。"""
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0.0
    if la < lb:                            # 让 b 是短串，省空间
        a, b, la, lb = b, a, lb, la
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ca == b[j - 1] else 1
            cur[j] = min(prev[j] + 1,        # 删除
                         cur[j - 1] + 1,     # 插入
                         prev[j - 1] + cost) # 替换
        prev = cur
    return 1.0 - prev[lb] / max(la, lb)


def char_jaccard(a, b):
    """字符集合的 Jaccard：|A∩B| / |A∪B|。"""
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    union = len(sa | sb)
    return len(sa & sb) / union if union else 0.0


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
    """0~1 相似度：等距枚举 201 个候选，按 F1(正例) 最大。"""
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    candidates = np.linspace(0.0, 1.0, n_candidates)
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
    p = argparse.ArgumentParser(description="编辑距离 / 字符 Jaccard 基线（BQ 语料）")
    p.add_argument("--data_dir", default=str(DATA_DIR))
    p.add_argument("--out_dir", default=str(OUT_DIR))
    p.add_argument("--max_chars", type=int, default=200, help="每句截断长度，三方法统一")
    p.add_argument("--limit", type=int, default=0, help="只评估前 N 条（调试用）")
    return p.parse_args()


def main():
    global OUT_DIR
    args = parse_args()
    OUT_DIR = Path(args.out_dir)
    t0 = time.time()

    data, trunc = load_all(Path(args.data_dir), args.max_chars)
    val, test = data["validation"], data["test"]
    if args.limit > 0:
        val, test = val[:args.limit], test[:args.limit]
    y_val = [r["label"] for r in val]
    y_test = [r["label"] for r in test]
    print(f"validation {len(val):,} 对 | test {len(test):,} 对")
    for split, st in trunc.items():
        print(f"  {split}: 截断 {st['truncated_pairs']:,} 对 / {st['truncated_sentences']:,} 句 "
              f"(每句上限 {args.max_chars} 字)")

    variants = {}
    for name, fn in (("levenshtein", levenshtein_ratio), ("char_jaccard", char_jaccard)):
        t_var = time.time()
        s_val = [fn(r["sentence1"], r["sentence2"]) for r in val]
        s_test = [fn(r["sentence1"], r["sentence2"]) for r in test]
        thr, val_f1 = search_threshold(y_val, s_val)
        variants[name] = {
            "threshold_source": "validation: argmax F1(pos)",
            "val_search_f1_pos": val_f1,
            "validation": metrics(y_val, s_val, thr),
            "test": metrics(y_test, s_test, thr),
            "score_time_s": round(time.time() - t_var, 2),
        }

    primary = max(variants, key=lambda k: variants[k]["validation"]["f1_pos"])
    result = {
        "method": "edit_distance",
        "params": {"max_chars": args.max_chars},
        "data": trunc,
        "primary_variant": primary,
        "variants": variants,
        "runtime_s": round(time.time() - t0, 2),
    }

    print("\n" + "=" * 78)
    print("编辑距离 / 字符 Jaccard 基线")
    print(f"{'变体':<18}{'split':<13}{'阈值':>7}{'Acc':>9}{'F1(pos)':>10}{'AUC':>9}{'N':>8}")
    print("-" * 78)
    for name, v in variants.items():
        for split in ("validation", "test"):
            m = v[split]
            print(f"{name if split == 'validation' else '':<18}{split:<13}"
                  f"{m['threshold']:>7.3f}{m['accuracy']:>9.4f}{m['f1_pos']:>10.4f}"
                  f"{m['auc']:>9.4f}{m['n']:>8,}")
    print(f"主变体（validation F1 pos 最高）: {primary}")
    print(f"耗时 {result['runtime_s']}s")
    write_result("edit_distance", result)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""BM25 句对匹配基线 —— 零训练、纯统计。

设计决定（与本次作业约定一致）：
  * 中文字元串按「单字 + 相邻双字」切分；同数据上已验证优于 jieba 分词。
  * IDF / avgdl 只用 train_sample_10k.jsonl 的句子统计，不碰评估集。
  * 句对匹配是对称任务：默认 score(s1,s2) 与 score(s2,s1) 取算术平均；
    --one_way 可切回老师的「s1 当 query、s2 当 doc」单向口径。
  * 阈值只在 validation 上按 F1(正例) 最大搜索，test 用冻结阈值评估。
  * 所有产物写到 <week8>/outputs/。

运行：
  /opt/miniconda3/envs/py312-tc/bin/python baseline/bm25.py
  /opt/miniconda3/envs/py312-tc/bin/python baseline/bm25.py --k1 1.2 --b 0.5 --one_way
"""

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "bq_corpus"
OUT_DIR = ROOT / "outputs" / "logs"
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
    """每个 split 的两句都截到 max_chars 字；train/val/test 同一口径。"""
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


# ── 分词：单字 + 相邻双字 ─────────────────────────────────────────────────
def tokenize(text):
    chars = list(text)
    bigrams = [text[i:i + 2] for i in range(len(text) - 1)]
    return chars + bigrams


# ── 手写 Okapi BM25 ───────────────────────────────────────────────────────
class BM25:
    """统计量只来自训练集；未登录词给 IDF 上界而不是 0（不丢信息）。"""

    def __init__(self, corpus_tokens, k1=1.5, b=0.75):
        if not corpus_tokens:
            raise ValueError("empty corpus")
        self.k1, self.b = k1, b
        self.N = len(corpus_tokens)
        self.avgdl = sum(len(t) for t in corpus_tokens) / self.N
        df = Counter()
        for tokens in corpus_tokens:
            df.update(set(tokens))          # 文档频率：同句重复只算一次
        self.idf = {
            t: math.log(1 + (self.N - n + 0.5) / (n + 0.5))
            for t, n in df.items()
        }
        self.unseen_idf = math.log(1 + (self.N + 0.5) / 0.5)

    def score(self, query_tokens, doc_tokens):
        if not query_tokens or not doc_tokens:
            return 0.0
        tf = Counter(doc_tokens)
        dl = len(doc_tokens)
        norm = self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1.0))
        total = 0.0
        for t in set(query_tokens):         # 查询词去重：重复问一次不该翻倍
            f = tf.get(t, 0)
            if f == 0:
                continue
            total += self.idf.get(t, self.unseen_idf) * f * (self.k1 + 1) / (f + norm)
        return total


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
    while i < len(y):                      # 并列分数给平均秩，AUC 才不被高估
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
    """validation 上按 F1(正例) 最大搜阈值；向量化，量纲无关。"""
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
    p = argparse.ArgumentParser(description="BM25 文本匹配基线（BQ 语料）")
    p.add_argument("--data_dir", default=str(DATA_DIR))
    p.add_argument("--out_dir", default=str(OUT_DIR))
    p.add_argument("--max_chars", type=int, default=200, help="每句截断长度，三方法统一")
    p.add_argument("--k1", type=float, default=1.5)
    p.add_argument("--b", type=float, default=0.75)
    p.add_argument("--one_way", action="store_true", help="只算 score(s1,s2)，默认双向平均")
    p.add_argument("--limit", type=int, default=0, help="只评估前 N 条（调试用）")
    return p.parse_args()


def main():
    global OUT_DIR
    args = parse_args()
    OUT_DIR = Path(args.out_dir)
    t0 = time.time()

    data, trunc = load_all(Path(args.data_dir), args.max_chars)
    train = data["train"]
    print(f"train {len(train):,} 对 | validation {len(data['validation']):,} 对 | "
          f"test {len(data['test']):,} 对")
    for split, st in trunc.items():
        print(f"  {split}: 截断 {st['truncated_pairs']:,} 对 / {st['truncated_sentences']:,} 句 "
              f"(每句上限 {args.max_chars} 字)")

    corpus_sents = set()
    for r in train:
        corpus_sents.add(r["sentence1"])
        corpus_sents.add(r["sentence2"])
    corpus_tokens = [tokenize(s) for s in corpus_sents]
    model = BM25(corpus_tokens, k1=args.k1, b=args.b)
    print(f"IDF 语料: 训练集去重后 {len(corpus_sents):,} 句，平均 {model.avgdl:.1f} token")

    def score_rows(rows):
        tok1 = [tokenize(r["sentence1"]) for r in rows]
        tok2 = [tokenize(r["sentence2"]) for r in rows]
        if args.one_way:
            return [model.score(a, b) for a, b in zip(tok1, tok2)]
        return [(model.score(a, b) + model.score(b, a)) / 2 for a, b in zip(tok1, tok2)]

    val = data["validation"]
    test = data["test"]
    if args.limit > 0:
        val, test = val[:args.limit], test[:args.limit]

    y_val = [r["label"] for r in val]
    y_test = [r["label"] for r in test]
    s_val = score_rows(val)
    s_test = score_rows(test)
    thr, val_f1 = search_threshold(y_val, s_val)
    met_val = metrics(y_val, s_val, thr)     # 同一阈值回看 validation
    met_test = metrics(y_test, s_test, thr)  # test 冻结阈值

    result = {
        "method": "bm25",
        "params": {
            "k1": args.k1,
            "b": args.b,
            "scoring": "one_way" if args.one_way else "bidirectional_average",
            "tokenizer": "char_uni+bigram",
            "idf_source": "train sentences (deduplicated)",
            "n_idf_sentences": len(corpus_sents),
        },
        "data": trunc,
        "threshold_source": "validation: argmax F1(pos)",
        "val_search_f1_pos": val_f1,
        "validation": met_val,
        "test": met_test,
        "runtime_s": round(time.time() - t0, 2),
    }

    print("\n" + "=" * 72)
    print(f"BM25 基线（k1={args.k1}, b={args.b}, "
          f"{'单向' if args.one_way else '双向平均'}）")
    print(f"validation 分数区间 {min(s_val):.3f} ~ {max(s_val):.3f} | "
          f"最优阈值 {thr:.4f} (F1 pos {val_f1:.4f})")
    print(f"{'split':<14}{'Acc':>9}{'F1(pos)':>10}{'AUC':>9}{'N':>8}")
    for name, m in (("validation", met_val), ("test", met_test)):
        print(f"{name:<14}{m['accuracy']:>9.4f}{m['f1_pos']:>10.4f}"
              f"{m['auc']:>9.4f}{m['n']:>8,}")
    print(f"耗时 {result['runtime_s']}s")
    write_result("bm25", result)


if __name__ == "__main__":
    main()

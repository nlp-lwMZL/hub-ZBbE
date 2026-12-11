# -*- coding: utf-8 -*-
"""
BM25 基线 —— 经典的"词袋检索"打分，不用训练也能当文本匹配基线

为什么用 BM25 做文本匹配基线（教学价值）：
  BM25 是搜索引擎几十年的事实标准（Elasticsearch/Lucene 默认就是它）。
  它只看"查询词在文档里出现多少、这个词有多稀有"，完全不懂语义。
  在 RAG 项目里 BM25 是向量检索最强的对照组；在文本匹配里同理：
  **先知道 BM25 能到多少分，才知道向量/交互模型到底赚了什么。**

为什么自己写而不直接 `rank_bm25.BM25Okapi`（本机已装）：
  1. BM25Okapi 的 `get_scores()` 只能对**整个语料库**打分，没法给"某一对句子"打分；
     本项目要的是 pair 级打分，硬套就得先把每句当语料、循环建索引，反而更绕。
  2. 教学上一个公式摊开写比调库清楚：IDF 从哪来、k1/b 各管什么，一眼能看到。
  （想用 rank_bm25 做全班文档检索的场景见 `service/match_service.py` 的 search()）

中文分词的选择（重要）：
  没有 jieba 词典分词，而是 **单字 + 相邻双字（char bigram）**。
  理由：中文单字的区分度太低（"的/了/吗"到处都有），而 bigram 已经能抓住
  "花呗 / 借呗 / 还款"这类关键短语；同时不依赖任何词典、不会因为切错词而失真。

打分公式（Okapi BM25）：
  score(q, d) = Σ_{t ∈ q} IDF(t) · f(t,d)·(k1+1) / ( f(t,d) + k1·(1 - b + b·|d|/avgdl) )
  IDF(t)      = ln( 1 + (N - df(t) + 0.5) / (df(t) + 0.5) )
  k1 控制"词频饱和"（出现 5 次不该是 1 次的 5 倍分），b 控制"长度归一化"力度。

使用方式（在项目根目录下执行）：
  python baseline/bm25.py
  python baseline/bm25.py --k1 1.2 --b 0.5      # 调参看看阈值/分数怎么变

产物：
  outputs/logs/bm25_eval.json       本次评测结果
  outputs/logs/bm25_console.log     本次运行的屏幕输出
  outputs/logs/baseline_eval.json   三个基线共用的汇总表
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import math
import sys
import time
from collections import Counter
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


# ── 分词：单字 + 双字 ─────────────────────────────────────────────────────

def tokenize(text: str) -> list[str]:
    """
    中文不用词典分词，改用「单字 + 相邻双字」。

    为什么不直接用 jieba：
      词典分词在"花呗/借呗"这类领域词上常常切错，而 BM25 对切错的惩罚很直接
      （词对不上 → df 变小 → IDF 变大 → 分数乱飞）。字 + bigram 不需要词典，
      离线、确定性、且对短句（AFQMC 均值 13 字）足够。
    """
    chars = list(text)
    bigrams = [text[i:i + 2] for i in range(len(text) - 1)]
    return chars + bigrams


# ── 手写 BM25 ─────────────────────────────────────────────────────────────

class BM25:
    """
    最小可读的 BM25 实现：先从语料统计 df / avgdl，再给任意 (query, doc) 打分。

    语料只用**训练集**的句子来统计 IDF：
      用 val/test 的句子统计 IDF 等于提前看了评估集的词分布（虽然影响很小，
      但这是不该开的口子，教学上要讲清楚"统计量只能来自训练集"）。
    """

    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b  = b
        self.N  = len(corpus_tokens)
        self.avgdl = (sum(len(t) for t in corpus_tokens) / self.N) if self.N else 0.0

        df = Counter()
        for tokens in corpus_tokens:
            df.update(set(tokens))          # 文档频率：同一句里重复只算 1 次
        # 加 1 的平滑版 IDF：永远不会出现负数（经典 BM25 在"高频词"上会算出负 IDF，
        # 那会让"出现得多"反而扣分，反直觉且难解释，教学场景不用）
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5))
                    for t, n in df.items()}
        # 没见过的词给一个"最稀有"的 IDF 上界，而不是 0：
        # 评估集里出现训练集没见过的词很常见，给 0 等于把这个词的信息全丢掉。
        self._unseen_idf = math.log(1 + (self.N + 0.5) / 0.5)

    def score(self, query_tokens: list[str], doc_tokens: list[str]) -> float:
        if not query_tokens or not doc_tokens:
            return 0.0
        tf = Counter(doc_tokens)
        dl = len(doc_tokens)
        denom_norm = self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1.0))

        s = 0.0
        for t in set(query_tokens):          # 查询词去重：问句里重复出现不该翻倍
            f = tf.get(t, 0)
            if f == 0:
                continue
            idf = self.idf.get(t, self._unseen_idf)
            s += idf * (f * (self.k1 + 1)) / (f + denom_norm)
        return s


# ── 汇总到 baseline_eval.json ─────────────────────────────────────────────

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
    parser = argparse.ArgumentParser(description="BM25 文本匹配基线")
    parser.add_argument("--data_dir", default=str(DATA_DIR), type=str)
    parser.add_argument("--split",    default="validation", choices=["validation", "test"])
    parser.add_argument("--k1",       default=1.5, type=float,
                        help="词频饱和参数：越大越奖励「多出现几次」；1.2~2.0 是常用区间")
    parser.add_argument("--b",        default=0.75, type=float,
                        help="长度归一化：0=不归一化，1=完全按长度归一化")
    parser.add_argument("--limit",    default=0, type=int, help="只评估前 N 条（0=全量）")
    return parser.parse_args()


def main():
    args = parse_args()
    logger = EvalLogger(method="bm25", args=args, root=ROOT)
    t0 = time.time()

    # ── 1) 用训练集句子统计 IDF（绝不用评估集）──────────────────────────
    print("统计训练集语料（IDF 只能来自训练集）...")
    t_corpus = time.time()
    train_rows = load_jsonl(Path(args.data_dir) / "train.jsonl")
    sents = set()
    for r in train_rows:
        sents.add(r["sentence1"])
        sents.add(r["sentence2"])
    corpus_tokens = [tokenize(s) for s in sents]
    bm25 = BM25(corpus_tokens, k1=args.k1, b=args.b)
    print(f"  训练集 {len(train_rows):,} 对 → 去重句子 {len(sents):,} 句，"
          f"平均长度 {bm25.avgdl:.1f} token，耗时 {time.time()-t_corpus:.1f}s")

    # ── 2) 对评估集逐对打分（s1 当 query，s2 当 doc）─────────────────────
    rows = load_jsonl(Path(args.data_dir) / f"{args.split}.jsonl")
    if args.limit > 0:
        rows = rows[: args.limit]
    labels = [r["label"] for r in rows]

    print(f"\n对 {len(rows):,} 对句子打分...")
    t_score = time.time()
    tok1 = [tokenize(r["sentence1"]) for r in rows]
    tok2 = [tokenize(r["sentence2"]) for r in rows]
    scores = [bm25.score(a, b) for a, b in zip(tok1, tok2)]
    score_s = time.time() - t_score

    # ── 3) 阈值搜索（BM25 分数没有界，用 search_threshold 自适应区间）───
    thr = search_threshold(scores, labels)
    met = binary_metrics(labels, [int(s >= thr) for s in scores])
    met["threshold"] = thr
    met["score_min"] = round(float(min(scores)), 4)
    met["score_max"] = round(float(max(scores)), 4)

    print(f"\n{'='*66}")
    print(f"BM25 基线（{args.split}，{len(rows):,} 条，k1={args.k1}, b={args.b}）")
    print(f"  分数区间      : {min(scores):.3f} ~ {max(scores):.3f}")
    print(f"  搜索到的最优阈值: {thr:.4f}")
    print(f"  Accuracy      : {met['accuracy']:.4f}")
    print(f"  F1 (weighted) : {met['f1']:.4f}")
    print(f"  F1 (正例)     : {met['f1_pos']:.4f}")
    print(f"  打分耗时      : {score_s:.1f}s（{score_s/max(len(rows),1)*1000:.2f} ms/对）")
    print("\n注：BM25 完全不懂语义 —— 同义改写句（'花呗能推迟还款吗' vs '借呗可以延后还吗'）")
    print("    只要关键词不重合分数就很低。这正是后面要上 BERT/向量模型的理由。")

    runtime = time.time() - t0
    update_baseline_summary(
        "bm25", met, runtime,
        k1=args.k1, b=args.b, n_samples=len(rows),
    )
    logger.finalize(metrics=met, n_samples=len(rows), split=args.split,
                    k1=args.k1, b=args.b, score_ms_per_pair=round(score_s / max(len(rows), 1) * 1000, 3))


if __name__ == "__main__":
    main()

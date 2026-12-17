# -*- coding: utf-8 -*-
"""Hard negative mining：BM25 top-10 ∪ BiEncoder-Cosine top-5。

数据口径：
  * anchor = train 中出现过正例的唯一 sentence1；
  * 候选池 = train 中唯一的 sentence2；
  * 排除该 anchor 的全部已知正例、anchor 自身、重复字符串。
  * 只使用 train，validation/test 不参与挖负。

产物：
  data/bq_corpus/hard_negatives/hard_pool.jsonl
  outputs/logs/hard_neg_mining.json

运行（Colab，需 BiEncoder-Cosine checkpoint）：
  python tools/mine_hard_negatives.py \
    --checkpoint outputs/checkpoints/biencoder_cosine_best.pt
"""

import argparse
import importlib.util
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from eval_utils import load_jsonl, resolve_device, save_json  # noqa: E402


# ── BM25 倒排索引 ─────────────────────────────────────────────────────────
class BM25Index:
    """与 baseline/bm25.py 同公式，但用倒排索引做 top-k，避免 A×C 次 Python 调用。"""

    def __init__(self, tokenized_docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.N = len(tokenized_docs)
        self.avgdl = sum(len(t) for t in tokenized_docs) / max(self.N, 1)
        df = Counter()
        for tokens in tokenized_docs:
            df.update(set(tokens))
        self.idf = {
            t: math.log(1 + (self.N - n + 0.5) / (n + 0.5))
            for t, n in df.items()
        }
        postings = defaultdict(lambda: ([], []))
        for doc_id, tokens in enumerate(tokenized_docs):
            tf = Counter(tokens)
            dl = len(tokens)
            norm = self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1.0))
            for t, f in tf.items():
                w = self.idf.get(t, math.log(1 + (self.N + 0.5) / 0.5))
                w = w * f * (self.k1 + 1) / (f + norm)
                postings[t][0].append(doc_id)
                postings[t][1].append(w)
        self.postings = {
            t: (np.asarray(ids, dtype=np.int32), np.asarray(weights, dtype=np.float32))
            for t, (ids, weights) in postings.items()
        }

    def topk(self, query_tokens, k):
        if k <= 0 or self.N == 0:
            return []
        scores = np.zeros(self.N, dtype=np.float32)
        for t in set(query_tokens):
            post = self.postings.get(t)
            if post is not None:
                scores[post[0]] += post[1]
        k = min(k, self.N)
        if k == self.N:
            idx = np.argsort(-scores)
        else:
            idx = np.argpartition(scores, -k)[-k:]
            idx = idx[np.argsort(-scores[idx])]
        return [(int(i), float(scores[i])) for i in idx if scores[i] > 0]


def tokenize(text):
    chars = list(text)
    bigrams = [text[i:i + 2] for i in range(len(text) - 1)]
    return chars + bigrams


def _load_bm25_module():
    path = ROOT / "baseline" / "bm25.py"
    spec = importlib.util.spec_from_file_location("_hard_neg_bm25", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── 模型加载与句向量 ──────────────────────────────────────────────────────
def load_scoring_bundle(ckpt_path, model_override, device):
    import torch
    from transformers import AutoTokenizer
    from biencoder.model import BiEncoder

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = ckpt.get("args", {})
    model_path = model_override or args.get("model_name_or_path")
    if not model_path:
        raise SystemExit(
            "checkpoint 未记录 model_name_or_path，请传 --model_name_or_path 指向基座目录"
        )
    model = BiEncoder(model_path)
    state = ckpt.get("model_state_dict") or ckpt.get("state_dict")
    if state is None:
        raise SystemExit("checkpoint 里没有 model_state_dict/state_dict")
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return {
        "model": model, "tokenizer": tokenizer,
        "max_length": int(args.get("max_length", 64)),
    }


def encode_texts(bundle, texts, batch_size, device):
    import torch
    from torch.utils.data import DataLoader

    tokenizer = bundle["tokenizer"]

    def collate(batch):
        return tokenizer(batch, truncation=True, max_length=bundle["max_length"],
                         padding=True, return_tensors="pt")

    loader = DataLoader(list(texts), batch_size=batch_size, shuffle=False,
                        collate_fn=collate)
    embs = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            embs.append(bundle["model"].encode(**batch).cpu().numpy())
    return np.concatenate(embs, axis=0)


# ── 挖负主流程 ────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="BM25 + BiEncoder hard negative mining")
    p.add_argument("--data_dir", default=str(ROOT / "data" / "bq_corpus"))
    p.add_argument("--train_file", default="train_sample_10k.jsonl")
    p.add_argument("--checkpoint", default=str(ROOT / "outputs" / "checkpoints" /
                                                "biencoder_cosine_best.pt"))
    p.add_argument("--model_name_or_path", default=None,
                   help="可选：覆盖 checkpoint 里记录的基座目录")
    p.add_argument("--output", default=str(ROOT / "data" / "bq_corpus" / "hard_negatives" /
                                           "hard_pool.jsonl"))
    p.add_argument("--report", default=str(ROOT / "outputs" / "logs" /
                                           "hard_neg_mining.json"))
    p.add_argument("--bm25_topk", type=int, default=10)
    p.add_argument("--model_topk", type=int, default=5)
    p.add_argument("--max_chars", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--limit_anchors", type=int, default=0, help="只挖前 N 个 anchor（冒烟）")
    p.add_argument("--skip_model_scores", action="store_true",
                   help="只做 BM25（无 checkpoint 时用于链路测试）")
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.time()
    device = resolve_device(args.device)
    rows = load_jsonl(Path(args.data_dir) / args.train_file)
    print(f"设备={device} | train={len(rows):,} 对")

    pos_by_anchor = defaultdict(set)
    neg_by_anchor = defaultdict(set)
    for r in rows:
        s1, s2 = r["sentence1"], r["sentence2"]
        if int(r["label"]) == 1:
            pos_by_anchor[s1].add(s2)
        else:
            neg_by_anchor[s1].add(s2)

    anchors = sorted(pos_by_anchor)
    if args.limit_anchors > 0:
        anchors = anchors[:args.limit_anchors]
    candidates = sorted({r["sentence2"] for r in rows})
    cand_index = {text: i for i, text in enumerate(candidates)}
    print(f"anchors={len(anchors):,}（带正例） | 候选池={len(candidates):,} 条唯一 sentence2")

    # BM25 索引只建一次；候选文本按 max_chars 截断，和 baseline 口径一致
    bm25_mod = _load_bm25_module()
    clipped_candidates = [c[:args.max_chars] for c in candidates]
    tokenized = [bm25_mod.tokenize(c) for c in clipped_candidates]
    bm25 = BM25Index(tokenized, k1=1.5, b=0.75)
    print(f"BM25 索引完成：avgdl={bm25.avgdl:.2f}，词表={len(bm25.postings):,}")

    bundle = None
    anchor_embs = cand_embs = None
    if not args.skip_model_scores:
        if not Path(args.checkpoint).exists():
            raise SystemExit(f"checkpoint 不存在: {args.checkpoint}；"
                             "请在 Colab 上运行，或加 --skip_model_scores 仅挖 BM25")
        bundle = load_scoring_bundle(args.checkpoint, args.model_name_or_path, device)
        print("编码 anchor / 候选句 ...")
        anchor_embs = encode_texts(bundle, anchors, args.batch_size, device)
        cand_embs = encode_texts(bundle, candidates, args.batch_size, device)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    source_counts = Counter()
    pool_sizes = []
    fallback_anchors = 0
    n_negatives = 0

    with out_path.open("w", encoding="utf-8") as fh:
        for ai, anchor in enumerate(anchors):
            pos_set = pos_by_anchor[anchor]
            # BM25：多取 n_positive+1 条，过滤正例后仍尽量留满 top-k
            raw_k = args.bm25_topk + len(pos_set) + 1
            bm25_hits = []
            seen = set()
            for idx, score in bm25.topk(bm25_mod.tokenize(anchor[:args.max_chars]), raw_k):
                text = candidates[idx]
                if text == anchor or text in pos_set or text in seen:
                    continue
                seen.add(text)
                bm25_hits.append((text, score))
                if len(bm25_hits) >= args.bm25_topk:
                    break

            # 模型候选 = BM25 top-k ∪ 该 anchor 的已有负例
            model_names = [t for t, _ in bm25_hits]
            model_names += [t for t in neg_by_anchor.get(anchor, [])
                            if t != anchor and t not in pos_set]
            model_names = list(dict.fromkeys(model_names))
            model_scores = {}
            if bundle is not None and model_names:
                idxs = [cand_index[t] for t in model_names if t in cand_index]
                valid_names = [t for t in model_names if t in cand_index]
                if idxs:
                    sims = anchor_embs[ai] @ cand_embs[idxs].T
                    model_scores = dict(zip(valid_names, sims.tolist()))
                    top_model = sorted(model_scores, key=model_scores.get, reverse=True)
                    top_model = [t for t in top_model if t not in pos_set and t != anchor]
                    top_model = top_model[:args.model_topk]
                else:
                    top_model = []
            else:
                top_model = []

            bm25_map = {t: (rank, score) for rank, (t, score) in enumerate(bm25_hits, 1)}
            final = []
            seen_final = set()
            for t, _ in bm25_hits:
                src = "both" if t in top_model else "bm25"
                final.append({"text": t, "source": src,
                              "bm25_rank": bm25_map[t][0],
                              "bm25_score": round(bm25_map[t][1], 6),
                              "model_score": round(model_scores[t], 6) if t in model_scores else None})
                seen_final.add(t)
            for t in top_model:
                if t in seen_final:
                    continue
                final.append({"text": t, "source": "model",
                              "bm25_rank": None, "bm25_score": None,
                              "model_score": round(model_scores[t], 6)})
                seen_final.add(t)

            if not final:
                fallback_anchors += 1
            for item in final:
                source_counts[item["source"]] += 1
            n_negatives += len(final)
            pool_sizes.append(len(final))

            fh.write(json.dumps({
                "anchor": anchor,
                "positives": sorted(pos_set),
                "negatives": final,
                "n_positive": len(pos_set),
                "n_negative": len(final),
            }, ensure_ascii=False) + "\n")

            if (ai + 1) % 200 == 0:
                print(f"  {ai + 1}/{len(anchors)} anchors ... "
                      f"pool_mean={np.mean(pool_sizes):.1f}")

    report = {
        "config": {
            "bm25_topk": args.bm25_topk, "model_topk": args.model_topk,
            "max_chars": args.max_chars, "k1": 1.5, "b": 0.75,
            "checkpoint": None if args.skip_model_scores else str(args.checkpoint),
            "skip_model_scores": args.skip_model_scores,
        },
        "data": {
            "n_train_pairs": len(rows),
            "n_anchors": len(anchors),
            "n_candidates": len(candidates),
            "n_positive_pairs": sum(len(v) for v in pos_by_anchor.values()),
        },
        "pool": {
            "mean": float(np.mean(pool_sizes)) if pool_sizes else 0.0,
            "min": int(np.min(pool_sizes)) if pool_sizes else 0,
            "max": int(np.max(pool_sizes)) if pool_sizes else 0,
            "empty_anchors": fallback_anchors,
            "n_negatives": n_negatives,
        },
        "sources": dict(source_counts),
        "output": str(out_path),
        "runtime_s": round(time.time() - t0, 1),
    }
    save_json(args.report, report)
    print(f"\n完成：{len(anchors):,} anchors，{n_negatives:,} 条 hard negative，"
          f"pool 均值 {report['pool']['mean']:.1f}，fallback {fallback_anchors}")
    print(f"[产物] {out_path}")
    print(f"[产物] {args.report}")


if __name__ == "__main__":
    main()

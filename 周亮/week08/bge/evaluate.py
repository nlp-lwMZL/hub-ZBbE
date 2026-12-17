# -*- coding: utf-8 -*-
"""BGE-base-zh-v1.5 零训练测评（句对匹配）。

与训练型模型的区别：不训练、不微调，直接拿预训练句向量算余弦相似度。
BGE 官方用法：
  * 非对称检索：query 加指令 "为这个句子生成表示以用于检索相关文章："，passage 不加；
  * 对称句对匹配（本作业的 BQ 同义改写判定）：**不加指令**。
  因此默认 instruction 为空；如需检索口径可用 --query_instruction 传入。

特征口径：CLS 池化 + L2 归一化（与 FlagEmbedding 的 BGE 实现一致），可用 --pooling mean 切换。

运行：
  python bge/evaluate.py --model_name_or_path /path/to/bge-base-zh-v1.5
  python bge/evaluate.py --model_name_or_path ... --split test --tag _smoke

产物（全部在 <week8>/outputs/）：
  logs/bge_eval<tag>.json
  predictions/bge<tag>_<split>_scores.json
  默认不写 baseline_eval.json；如需追加一行可加 --update_baseline_summary
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]


# ── 指标 ──────────────────────────────────────────────────────────────────
def roc_auc(y, s):
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    n_pos = int((y == 1).sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    ranks = np.empty(len(y), dtype=float)
    i = 0
    while i < len(y):
        j = i
        while j + 1 < len(y) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def binary_metrics(y, scores, threshold):
    y = np.asarray(y, dtype=int)
    s = np.asarray(scores, dtype=float)
    pred = (s >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    f1_pos = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    f1_neg = 2 * tn / (2 * tn + fp + fn) if (2 * tn + fp + fn) else 0.0
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    return {
        "n": int(len(y)),
        "accuracy": float((pred == y).mean()),
        "f1_pos": float(f1_pos),
        "f1_weighted": float((n_pos * f1_pos + n_neg * f1_neg) / len(y)),
        "auc": roc_auc(y, s),
        "threshold": float(threshold),
    }


def search_threshold(y, scores, n_candidates=201):
    y = np.asarray(y, dtype=int)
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


def resolve_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("请求 cuda 但当前不可用（不使用 MPS）")
    return torch.device(name)


def resolve_model_path(p):
    path = Path(p).expanduser()
    return str(path.resolve()) if path.exists() else p


def load_jsonl(path):
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ── BGE 句向量 ────────────────────────────────────────────────────────────
def encode(model, tokenizer, texts, batch_size, device, max_length, pooling, instruction):
    if instruction:
        texts = [instruction + t for t in texts]
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    def collate(batch):
        return tokenizer(batch, truncation=True, max_length=max_length,
                         padding=True, return_tensors="pt")

    loader = DataLoader(list(texts), batch_size=batch_size, shuffle=False, collate_fn=collate)
    embs = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            if pooling == "mean":
                mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            else:                                   # BGE 官方：CLS
                pooled = hidden[:, 0]
            embs.append(F.normalize(pooled.float(), p=2, dim=-1).cpu().numpy())
    return np.concatenate(embs, axis=0)


def parse_args():
    p = argparse.ArgumentParser(description="BGE-base-zh-v1.5 零训练句对匹配测评")
    p.add_argument("--model_name_or_path", required=True, help="BGE 模型目录或 hub id")
    p.add_argument("--data_dir", default=str(ROOT / "data" / "bq_corpus"))
    p.add_argument("--output_dir", default=str(ROOT / "outputs"))
    p.add_argument("--split", choices=["validation", "test", "both"], default="both")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--pooling", choices=["cls", "mean"], default="cls")
    p.add_argument("--query_instruction", default="", help="加到 sentence1 前的指令；对称任务默认空")
    p.add_argument("--passage_instruction", default="", help="加到 sentence2 前的指令；通常为空")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--tag", default="", help="产物后缀，如 _smoke")
    p.add_argument("--update_baseline_summary", action="store_true",
                   help="默认不写 baseline_eval.json，避免与统一对比汇总互相覆盖")
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.time()
    device = resolve_device(args.device)
    model_path = resolve_model_path(args.model_name_or_path)
    out = Path(args.output_dir)
    log_dir, pred_dir = out / "logs", out / "predictions"
    log_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    stem = f"bge{args.tag}"

    print(f"设备 {device} | 模型 {model_path} | pooling={args.pooling} | "
          f"instruction={'有' if args.query_instruction else '无'}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path).to(device)
    model.eval()

    splits = ["validation", "test"] if args.split == "both" else [args.split]
    # 阈值必须在 validation 上搜：即使只请求 test，也先静默算一遍 validation
    needed = set(splits) | {"validation"}
    sims_by_split = {}
    for split in needed:
        rows = load_jsonl(Path(args.data_dir) / f"{split}.jsonl")
        if args.limit > 0:
            rows = rows[:args.limit]
        y = np.array([r["label"] for r in rows], dtype=int)
        e1 = encode(model, tokenizer, [r["sentence1"] for r in rows], args.batch_size,
                    device, args.max_length, args.pooling, args.query_instruction)
        e2 = encode(model, tokenizer, [r["sentence2"] for r in rows], args.batch_size,
                    device, args.max_length, args.pooling, args.passage_instruction)
        sims_by_split[split] = (y, (e1 * e2).sum(axis=1))
    val_y, val_sims = sims_by_split["validation"]
    threshold, val_f1 = search_threshold(val_y, val_sims)

    result = {
        "method": "bge_base_zh_v1_5",
        "trained": False,
        "model": model_path,
        "pooling": args.pooling,
        "query_instruction": args.query_instruction,
        "passage_instruction": args.passage_instruction,
        "protocol": "validation argmax F1(pos) threshold, frozen on test",
        "val_search_f1_pos": val_f1,
        "threshold": threshold,
        "splits": {},
        "runtime_s": round(time.time() - t0, 1),
    }
    for split in splits:
        y, sims = sims_by_split[split]
        met = binary_metrics(y, sims, threshold)
        result["splits"][split] = met
        pred_path = pred_dir / f"{stem}_{split}_scores.json"
        pred_path.write_text(json.dumps({"scores": sims.tolist(), "labels": y.tolist()}),
                             encoding="utf-8")
        print(f"{split:<12} Acc={met['accuracy']:.4f} F1(pos)={met['f1_pos']:.4f} "
              f"AUC={met['auc']:.4f} thr={threshold:.4f} N={met['n']:,}")
        print(f"[产物] {pred_path}")

    eval_path = log_dir / f"bge_eval{args.tag}.json"
    eval_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[产物] {eval_path}")

    if args.update_baseline_summary:
        summary_path = log_dir / "baseline_eval.json"
        doc = {}
        if summary_path.exists():
            try:
                doc = json.loads(summary_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                doc = {}
        doc.setdefault("dataset", "bq_corpus: train_sample_10k / validation / test")
        doc.setdefault("methods", {})["bge_base_zh_v1_5"] = {
            "metrics": result["splits"].get("test", result["splits"].get("validation")),
            "trained": False,
            "checkpoint": model_path,
            "runtime_s": result["runtime_s"],
        }
        doc["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        summary_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[产物] {summary_path}")


if __name__ == "__main__":
    main()

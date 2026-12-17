# -*- coding: utf-8 -*-
"""BiEncoder 测评：加载 checkpoint，用训练时冻结的阈值评 validation / test。

设备策略：--device auto → CUDA 可用用 CUDA，否则 CPU（不使用 MPS）。
基座目录默认读 checkpoint 里记录的 --model_name_or_path，可用参数覆盖。

运行：
  python biencoder/evaluate.py --checkpoint outputs/checkpoints/biencoder_cosine_best.pt
  python biencoder/evaluate.py --checkpoint ... --split test --tag smoke

产物（全部在 --output_dir 下）：
  logs/biencoder_<loss><tag>_eval.json
  predictions/biencoder_<loss><tag>_<split>_scores.json
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import PairDataset, make_collate
from model import BiEncoder

ROOT = Path(__file__).resolve().parents[1]


def roc_auc(y, s):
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
    den = 2 * tp + fp + fn
    return {
        "n": int(len(y)),
        "accuracy": float((pred == y).mean()),
        "f1_pos": float(2 * tp / den) if den else 0.0,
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
        raise SystemExit("请求了 --device cuda，但当前环境 CUDA 不可用（已按要求不使用 MPS）")
    return torch.device(name)


def encode_pairs(model, loader, device):
    model.eval()
    sims, labels = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            a = {k: batch[f"{k}_a"] for k in ("input_ids", "attention_mask", "token_type_ids")}
            b = {k: batch[f"{k}_b"] for k in ("input_ids", "attention_mask", "token_type_ids")}
            ea, eb = model.forward_pair(a, b)
            sims.append((ea * eb).sum(dim=-1).cpu().numpy())
            labels.append(batch["label"].cpu().numpy())
    return np.concatenate(sims), np.concatenate(labels)


def load_jsonl(path):
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def resolve_model_path(p):
    path = Path(p).expanduser()
    return str(path.resolve()) if path.exists() else p


def parse_args():
    p = argparse.ArgumentParser(description="BiEncoder 测评")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--model_name_or_path", default=None, help="默认读 checkpoint 记录的路径")
    p.add_argument("--data_dir", default=str(ROOT / "data" / "bq_corpus"))
    p.add_argument("--output_dir", default=str(ROOT / "outputs"))
    p.add_argument("--split", choices=["validation", "test", "both"], default="both")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_length", type=int, default=None, help="默认读 checkpoint 记录的值")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--search_threshold", action="store_true",
                   help="在评测集上另搜阈值（仅作分析，正式口径用 checkpoint 阈值）")
    p.add_argument("--tag", default="")
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.time()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {})
    model_path = args.model_name_or_path or ckpt_args.get("model_name_or_path")
    if not model_path:
        raise SystemExit("checkpoint 里没有模型路径，请传 --model_name_or_path")
    model_path = resolve_model_path(model_path)
    max_length = args.max_length or ckpt_args.get("max_length", 64)
    threshold = float(ckpt["threshold"])
    loss = ckpt_args.get("loss", "cosine")

    device = resolve_device(args.device)
    out = Path(args.output_dir)
    log_dir = out / "logs"
    pred_dir = out / "predictions"
    log_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    stem = f"biencoder_{loss}{'_' + args.tag if args.tag else ''}"

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = BiEncoder(model_path).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"设备: {device} | 基座: {model_path} | loss={loss} | 冻结阈值={threshold:.4f}")

    splits = ["validation", "test"] if args.split == "both" else [args.split]
    result = {
        "method": stem,
        "checkpoint": args.checkpoint,
        "threshold_source": "checkpoint (searched on validation during training)",
        "threshold": threshold,
        "splits": {},
        "device": str(device),
        "runtime_s": round(time.time() - t0, 1),
    }
    for split in splits:
        rows = load_jsonl(Path(args.data_dir) / f"{split}.jsonl")
        if args.limit > 0:
            rows = rows[:args.limit]
        loader = DataLoader(PairDataset(rows, tokenizer, max_length), batch_size=args.batch_size,
                            shuffle=False, collate_fn=make_collate(tokenizer.pad_token_id or 0))
        s, y = encode_pairs(model, loader, device)
        met = binary_metrics(y, s, threshold)
        if args.search_threshold:
            thr2, _ = search_threshold(y, s)
            met["threshold_searched_on_this_split"] = binary_metrics(y, s, thr2)
        result["splits"][split] = met
        pred_path = pred_dir / f"{stem}_{split}_scores.json"
        pred_path.write_text(json.dumps({"scores": s.tolist(), "labels": y.tolist()}),
                             encoding="utf-8")
        print(f"{split:<12} Acc={met['accuracy']:.4f} F1(pos)={met['f1_pos']:.4f} "
              f"AUC={met['auc']:.4f} N={met['n']:,}")
        print(f"[产物] {pred_path}")

    eval_log = log_dir / f"{stem}_eval.json"
    eval_log.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[产物] {eval_log}")


if __name__ == "__main__":
    main()

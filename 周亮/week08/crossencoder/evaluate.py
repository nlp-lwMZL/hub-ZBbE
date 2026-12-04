# -*- coding: utf-8 -*-
"""CrossEncoder 测评：主口径 argmax，辅助口径为 checkpoint 里记录的阈值。

设备策略：--device auto → CUDA 可用用 CUDA，否则 CPU（不使用 MPS）。

运行：
  python crossencoder/evaluate.py --checkpoint outputs/checkpoints/crossencoder_best.pt

产物（全部在 --output_dir 下）：
  logs/crossencoder<tag>_eval.json
  predictions/crossencoder<tag>_<split>_scores.json
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import PairDataset, make_collate
from model import CrossEncoder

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


def binary_metrics(y, logits_or_diff, threshold=None):
    y = np.asarray(y, dtype=int)
    arr = np.asarray(logits_or_diff, dtype=float)
    if threshold is None:
        pred = np.argmax(arr, axis=-1).astype(int)
        diff = arr[:, 1] - arr[:, 0]
    else:
        diff = arr
        pred = (diff >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    den = 2 * tp + fp + fn
    out = {
        "n": int(len(y)),
        "accuracy": float((pred == y).mean()),
        "f1_pos": float(2 * tp / den) if den else 0.0,
        "auc": roc_auc(y, diff),
    }
    if threshold is not None:
        out["threshold"] = float(threshold)
    return out


def resolve_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("请求了 --device cuda，但当前环境 CUDA 不可用（已按要求不使用 MPS）")
    return torch.device(name)


def predict_logits(model, loader, device):
    model.eval()
    logits, labels = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(batch["input_ids"], batch["attention_mask"], batch["token_type_ids"])
            logits.append(out.cpu().numpy())
            labels.append(batch["label"].cpu().numpy())
    return np.concatenate(logits), np.concatenate(labels)


def load_jsonl(path):
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def resolve_model_path(p):
    path = Path(p).expanduser()
    return str(path.resolve()) if path.exists() else p


def parse_args():
    p = argparse.ArgumentParser(description="CrossEncoder 测评")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--model_name_or_path", default=None)
    p.add_argument("--data_dir", default=str(ROOT / "data" / "bq_corpus"))
    p.add_argument("--output_dir", default=str(ROOT / "outputs"))
    p.add_argument("--split", choices=["validation", "test", "both"], default="both")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_length", type=int, default=None)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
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
    threshold = float(ckpt.get("threshold", 0.0))

    device = resolve_device(args.device)
    out = Path(args.output_dir)
    log_dir, pred_dir = out / "logs", out / "predictions"
    log_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    stem = f"crossencoder{'_' + args.tag if args.tag else ''}"

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = CrossEncoder(model_path).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"设备: {device} | 基座: {model_path} | 辅助阈值={threshold:.4f}")

    splits = ["validation", "test"] if args.split == "both" else [args.split]
    result = {
        "method": "crossencoder",
        "checkpoint": args.checkpoint,
        "primary_protocol": "argmax (no threshold)",
        "aux_threshold": threshold,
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
        logits, y = predict_logits(model, loader, device)
        met = binary_metrics(y, logits)
        met_aux = binary_metrics(y, logits[:, 1] - logits[:, 0], threshold=threshold)
        result["splits"][split] = {"argmax": met, "aux_tuned_threshold": met_aux}
        pred_path = pred_dir / f"{stem}_{split}_scores.json"
        pred_path.write_text(json.dumps({"logits": logits.tolist(), "labels": y.tolist()}),
                             encoding="utf-8")
        print(f"{split:<12} [argmax] Acc={met['accuracy']:.4f} F1(pos)={met['f1_pos']:.4f} "
              f"AUC={met['auc']:.4f} N={met['n']:,} | "
              f"[辅助] Acc={met_aux['accuracy']:.4f} F1(pos)={met_aux['f1_pos']:.4f}")
        print(f"[产物] {pred_path}")

    eval_log = log_dir / f"{stem}_eval.json"
    eval_log.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[产物] {eval_log}")


if __name__ == "__main__":
    main()

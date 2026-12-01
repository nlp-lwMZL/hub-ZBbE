# -*- coding: utf-8 -*-
"""CrossEncoder 训练：句对拼接输入 + 交叉熵，argmax 即预测。

基座模型目录由 --model_name_or_path 传入（Colab / Compshare 各自下载后传入）。
设备策略：--device auto → CUDA 可用就 CUDA，否则 CPU；不使用 MPS。

主评测口径：argmax（无需阈值）；同时附带 validation 搜阈值的辅助数字，
阈值会写进 checkpoint 供 evaluate.py 报辅助结果。

运行：
  python crossencoder/train.py --model_name_or_path /path/to/chinese-roberta-wwm-ext

产物（全部在 --output_dir 下，默认 <week8>/outputs）：
  checkpoints/crossencoder<tag>_best.pt
  logs/crossencoder<tag>_train.json
  logs/crossencoder<tag>_steps.jsonl
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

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


def binary_metrics(y, scores, threshold=None):
    y = np.asarray(y, dtype=int)
    s = np.asarray(scores, dtype=float)
    if threshold is None:                       # argmax 口径
        pred = np.argmax(s, axis=-1).astype(int)
        score_for_auc = s[:, 1] - s[:, 0]
    else:
        pred = (score_for_auc := s) >= threshold
        pred = pred.astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    den = 2 * tp + fp + fn
    result = {
        "n": int(len(y)),
        "accuracy": float((pred == y).mean()),
        "f1_pos": float(2 * tp / den) if den else 0.0,
        "auc": roc_auc(y, score_for_auc),
    }
    if threshold is not None:
        result["threshold"] = float(threshold)
    return result


def search_threshold(y, scores, n_candidates=201):
    """scores 为 logits[:,1]-logits[:,0]；按 F1(pos) 搜阈值（辅助口径）。"""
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


def load_jsonl(path):
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def resolve_model_path(p):
    path = Path(p).expanduser()
    return str(path.resolve()) if path.exists() else p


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


def update_training_summary(result, out):
    """合并到 outputs/logs/training_summary.json（谁跑完谁更新自己那行）。"""
    path = out / "logs" / "training_summary.json"
    doc = {}
    if path.exists():
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            doc = {}
    doc.setdefault("dataset", "bq_corpus: train_sample_10k / validation / test")
    doc.setdefault("protocol", {
        "threshold": "validation argmax F1(pos), frozen on test",
        "metrics": ["accuracy", "f1_pos", "auc"],
        "device": "cuda if available else cpu",
    })
    doc.setdefault("methods", {})[result["method"]] = {
        "best": result["best"],
        "checkpoint": result["checkpoint"],
        "args": result["args"],
        "runtime_s": result["runtime_s"],
    }
    doc["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[产物] {path}")


def parse_args():
    p = argparse.ArgumentParser(description="CrossEncoder 训练")
    p.add_argument("--model_name_or_path", required=True)
    p.add_argument("--data_dir", default=str(ROOT / "data" / "bq_corpus"))
    p.add_argument("--output_dir", default=str(ROOT / "outputs"))
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max_length", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--limit_train", type=int, default=0)
    p.add_argument("--limit_eval", type=int, default=0)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--tag", default="")
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = resolve_device(args.device)
    out = Path(args.output_dir)
    ckpt_dir, log_dir = out / "checkpoints", out / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    stem = f"crossencoder{'_' + args.tag if args.tag else ''}"
    ckpt_path = ckpt_dir / f"{stem}_best.pt"
    steps_path = log_dir / f"{stem}_steps.jsonl"

    args.model_name_or_path = resolve_model_path(args.model_name_or_path)
    print(f"设备: {device} | 基座: {args.model_name_or_path} | seed: {args.seed}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    train_rows = load_jsonl(Path(args.data_dir) / "train_sample_10k.jsonl")
    val_rows = load_jsonl(Path(args.data_dir) / "validation.jsonl")
    if args.limit_train > 0:
        train_rows = train_rows[:args.limit_train]
    if args.limit_eval > 0:
        val_rows = val_rows[:args.limit_eval]
    print(f"train {len(train_rows):,} 对 | validation {len(val_rows):,} 对")

    train_loader = DataLoader(PairDataset(train_rows, tokenizer, args.max_length),
                              batch_size=args.batch_size, shuffle=True,
                              collate_fn=make_collate(tokenizer.pad_token_id or 0))
    val_loader = DataLoader(PairDataset(val_rows, tokenizer, args.max_length),
                            batch_size=max(args.batch_size, 32), shuffle=False,
                            collate_fn=make_collate(tokenizer.pad_token_id or 0))

    model = CrossEncoder(args.model_name_or_path).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"可训练参数: {n_params:,}")

    steps_per_epoch = max(1, len(train_loader) // args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    optimizer = AdamW(model.parameters(), lr=args.lr)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * args.warmup_ratio), total_steps)

    criterion = F.cross_entropy
    history, best_f1, best_epoch, best_threshold = [], -1.0, -1, 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss, total_correct, seen = 0.0, 0, 0
        optimizer.zero_grad()
        for step, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(batch["input_ids"], batch["attention_mask"], batch["token_type_ids"])
            loss = criterion(logits, batch["label"])
            (loss / args.grad_accum).backward()
            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            bs = batch["label"].size(0)
            running_loss += loss.item() * bs
            total_correct += (logits.argmax(-1) == batch["label"]).sum().item()
            seen += bs
            if args.log_every and (step + 1) % args.log_every == 0:
                with steps_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"epoch": epoch, "step": step + 1,
                                         "loss": round(loss.item(), 6),
                                         "lr": scheduler.get_last_lr()[0]}) + "\n")

        logits, y_val = predict_logits(model, val_loader, device)
        met = binary_metrics(y_val, logits)                  # 主口径：argmax
        diff = logits[:, 1] - logits[:, 0]
        thr, _ = search_threshold(y_val, diff)               # 辅助口径：搜阈值
        met_thr = binary_metrics(y_val, diff, threshold=thr)
        epoch_log = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(seen, 1), 6),
            "train_acc": round(total_correct / max(seen, 1), 6),
            "val_argmax": met,
            "val_tuned_threshold": met_thr,
            "elapsed_s": round(time.time() - t0, 1),
        }
        history.append(epoch_log)
        print(f"Epoch {epoch}/{args.epochs} | loss={epoch_log['train_loss']:.4f} | "
              f"val(argmax) Acc={met['accuracy']:.4f} F1(pos)={met['f1_pos']:.4f} "
              f"AUC={met['auc']:.4f} | [辅助] thr={thr:.3f} F1(pos)={met_thr['f1_pos']:.4f}")

        if met["f1_pos"] > best_f1:
            best_f1, best_epoch, best_threshold = met["f1_pos"], epoch, thr
            torch.save({
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "threshold": thr,
                "val_metrics": met,
                "epoch": epoch,
                "args": vars(args),
            }, ckpt_path)
            print(f"  ✓ 新最优 checkpoint → {ckpt_path}")

    result = {
        "method": "crossencoder",
        "args": vars(args),
        "device": str(device),
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "n_params": n_params,
        "history": history,
        "best": {"epoch": best_epoch, "val_f1_pos": best_f1, "aux_threshold": best_threshold},
        "checkpoint": str(ckpt_path),
        "runtime_s": round(time.time() - t0, 1),
    }
    train_log = log_dir / f"{stem}_train.json"
    train_log.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    update_training_summary(result, out)
    print(f"\n完成：最优 epoch={best_epoch}, val F1(pos)[argmax]={best_f1:.4f}")
    print(f"[产物] {ckpt_path}\n[产物] {train_log}\n[产物] {steps_path}")


if __name__ == "__main__":
    main()

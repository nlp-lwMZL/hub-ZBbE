# -*- coding: utf-8 -*-
"""BiEncoder 训练：CosineEmbeddingLoss 或 TripletMarginLoss。

基座模型目录由 --model_name_or_path 传入（ Colab / Compshare 上各自下载后传路径）。
设备策略：--device auto → CUDA 可用就用 CUDA，否则 CPU；不使用 MPS。

运行示例：
  python biencoder/train.py --model_name_or_path /path/to/chinese-roberta-wwm-ext --loss cosine
  python biencoder/train.py --model_name_or_path /path/to/chinese-roberta-wwm-ext --loss triplet

产物（全部在 --output_dir 下，默认 <week8>/outputs）：
  checkpoints/biencoder_<loss><tag>_best.pt
  logs/biencoder_<loss><tag>_train.json
  logs/biencoder_<loss><tag>_steps.jsonl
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

from dataset import HardTripletDataset, PairDataset, TripletDataset, make_collate
from model import BiEncoder

ROOT = Path(__file__).resolve().parents[1]


# ── 指标（纯 numpy，与 baseline 口径一致）─────────────────────────────────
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


def load_jsonl(path):
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def resolve_model_path(p):
    """本地目录（含相对路径/..）规范化；hub id 原样返回。"""
    path = Path(p).expanduser()
    return str(path.resolve()) if path.exists() else p


def encode_pairs(model, loader, device):
    """返回 (cosine_similarities, labels)。"""
    model.eval()
    sims, labels = [], []
    with torch.no_grad():
        for batch in loader:
            a = {k: batch[f"{k}_a"].to(device) for k in ("input_ids", "attention_mask", "token_type_ids")}
            b = {k: batch[f"{k}_b"].to(device) for k in ("input_ids", "attention_mask", "token_type_ids")}
            ea, eb = model.forward_pair(a, b)
            sims.append((ea * eb).sum(dim=-1).cpu().numpy())
            labels.append(batch["label"].cpu().numpy())
    return np.concatenate(sims), np.concatenate(labels)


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
    p = argparse.ArgumentParser(description="BiEncoder 训练（cosine / triplet）")
    p.add_argument("--model_name_or_path", required=True, help="基座模型目录（各平台自行下载后传入）")
    p.add_argument("--data_dir", default=str(ROOT / "data" / "bq_corpus"))
    p.add_argument("--output_dir", default=str(ROOT / "outputs"))
    p.add_argument("--loss", choices=["cosine", "triplet"], default="cosine")
    p.add_argument("--margin", type=float, default=0.3)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max_length", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--limit_train", type=int, default=0, help="只取前 N 条训练（冒烟测试）")
    p.add_argument("--limit_eval", type=int, default=0, help="只取前 N 条验证（冒烟测试）")
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--neg_strategy", default="random", choices=["random"],
                   help="随机负采样策略；hard pool 由 --hard_pool 启用")
    p.add_argument("--hard_pool", default=None,
                   help="hard_pool.jsonl；设置后使用 HardTripletDataset（hard/random=1:1）")
    p.add_argument("--tag", default="", help="产物文件名后缀，如 smoke")
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.hard_pool and args.loss != "triplet":
        raise SystemExit("--hard_pool 只支持 --loss triplet")
    method_name = "biencoder_triplet_hard" if args.hard_pool else f"biencoder_{args.loss}"
    device = resolve_device(args.device)
    out = Path(args.output_dir)
    ckpt_dir, log_dir = out / "checkpoints", out / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{method_name}{'_' + args.tag if args.tag else ''}"
    ckpt_path = ckpt_dir / f"{stem}_best.pt"
    steps_path = log_dir / f"{stem}_steps.jsonl"

    args.model_name_or_path = resolve_model_path(args.model_name_or_path)
    print(f"设备: {device} | 基座: {args.model_name_or_path} | loss: {args.loss} | "
          f"method: {method_name} | seed: {args.seed}")
    if args.hard_pool:
        print(f"hard pool: {args.hard_pool}（hard/random=1:1，按 epoch 动态采样）")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    train_rows = load_jsonl(Path(args.data_dir) / "train_sample_10k.jsonl")
    val_rows = load_jsonl(Path(args.data_dir) / "validation.jsonl")
    if args.limit_train > 0:
        train_rows = train_rows[:args.limit_train]
    if args.limit_eval > 0:
        val_rows = val_rows[:args.limit_eval]
    print(f"train {len(train_rows):,} 对 | validation {len(val_rows):,} 对")

    if args.loss == "cosine":
        train_ds = PairDataset(train_rows, tokenizer, args.max_length)
    elif args.hard_pool:
        train_ds = HardTripletDataset(train_rows, tokenizer, args.hard_pool,
                                      max_length=args.max_length, seed=args.seed)
    else:
        train_ds = TripletDataset(train_rows, tokenizer, args.max_length,
                                  seed=args.seed, neg_strategy=args.neg_strategy)
    val_ds = PairDataset(val_rows, tokenizer, args.max_length)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=make_collate(tokenizer.pad_token_id or 0))
    val_loader = DataLoader(val_ds, batch_size=max(args.batch_size, 32), shuffle=False,
                            collate_fn=make_collate(tokenizer.pad_token_id or 0))

    model = BiEncoder(args.model_name_or_path).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"可训练参数: {n_params:,}")

    steps_per_epoch = max(1, len(train_loader) // args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    optimizer = AdamW(model.parameters(), lr=args.lr)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * args.warmup_ratio), total_steps)

    history, best_f1, best_epoch, best_threshold = [], -1.0, -1, 0.0
    global_step = 0
    for epoch in range(1, args.epochs + 1):
        if hasattr(train_ds, "set_epoch"):
            train_ds.set_epoch(epoch)
        model.train()
        running_loss, seen = 0.0, 0
        epoch_hard, epoch_random = 0, 0
        optimizer.zero_grad()
        for step, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            if args.loss == "cosine":
                a = {k: batch[f"{k}_a"] for k in ("input_ids", "attention_mask", "token_type_ids")}
                b = {k: batch[f"{k}_b"] for k in ("input_ids", "attention_mask", "token_type_ids")}
                ea, eb = model.forward_pair(a, b)
                target = batch["label"].float() * 2 - 1          # 0→-1, 1→+1
                loss = F.cosine_embedding_loss(ea, eb, target, margin=args.margin)
            else:
                enc = lambda p: {k: batch[f"{k}_{p}"] for k in
                                 ("input_ids", "attention_mask", "token_type_ids")}
                ea, ep, en = model.encode(**enc("a")), model.encode(**enc("p")), model.encode(**enc("n"))
                loss = F.triplet_margin_loss(ea, ep, en, margin=args.margin)

            (loss / args.grad_accum).backward()
            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

            if "hard_flag" in batch:
                hf = batch["hard_flag"]
                epoch_hard += int(hf.sum().item())
                epoch_random += int(hf.numel() - hf.sum().item())
            bs = batch.get("label", next(iter(batch.values()))).size(0)
            running_loss += loss.item() * bs
            seen += bs
            if args.log_every and (step + 1) % args.log_every == 0:
                with steps_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"epoch": epoch, "step": step + 1,
                                         "loss": round(loss.item(), 6),
                                         "lr": scheduler.get_last_lr()[0]}) + "\n")

        s_val, y_val = encode_pairs(model, val_loader, device)
        thr, _ = search_threshold(y_val, s_val)
        met = binary_metrics(y_val, s_val, thr)
        met_default = binary_metrics(y_val, s_val, 0.0)
        epoch_log = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(seen, 1), 6),
            "hard_triplets": epoch_hard,
            "random_triplets": epoch_random,
            "val": met,
            "val_at_threshold_0": met_default,
            "elapsed_s": round(time.time() - t0, 1),
        }
        history.append(epoch_log)
        hard_txt = (f" | hard={epoch_hard} random={epoch_random}"
                    if args.hard_pool else "")
        print(f"Epoch {epoch}/{args.epochs} | loss={epoch_log['train_loss']:.4f}{hard_txt} | "
              f"val Acc={met['accuracy']:.4f} F1(pos)={met['f1_pos']:.4f} AUC={met['auc']:.4f} "
              f"thr={thr:.4f}")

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
        "method": method_name,
        "args": vars(args),
        "device": str(device),
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "n_params": n_params,
        "history": history,
        "best": {"epoch": best_epoch, "val_f1_pos": best_f1, "threshold": best_threshold},
        "checkpoint": str(ckpt_path),
        "runtime_s": round(time.time() - t0, 1),
    }
    train_log = log_dir / f"{stem}_train.json"
    train_log.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    update_training_summary(result, out)
    print(f"\n完成：最优 epoch={best_epoch}, val F1(pos)={best_f1:.4f}, 阈值={best_threshold:.4f}")
    print(f"[产物] {ckpt_path}\n[产物] {train_log}\n[产物] {steps_path}")


if __name__ == "__main__":
    main()

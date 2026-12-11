import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from common.data import build_crossencoder_loaders
from common.log_utils import TrainLogger, count_params, peak_gpu_mb, reset_gpu_peak
from common.metrics import eval_crossencoder

# 这里直接使用 HuggingFace 上的模型名称
MODEL_NAME = "BAAI/bge-reranker-v2-m3"

ROOT       = Path(__file__).parent.parent
DATA_DIR   = ROOT / "data" / "afqmc"
OUTPUT_DIR = ROOT / "outputs"
CKPT_DIR   = OUTPUT_DIR / "checkpoints"
LOG_DIR    = OUTPUT_DIR / "logs"


def train_one_epoch(model, loader, optimizer, scheduler, criterion,
                    device, epoch, total_epochs, grad_accum, logger=None):
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    optimizer.zero_grad()

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [BGE Reranker]", leave=False, disable=None)
    for step, batch in enumerate(pbar):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        # 【关键】XLM-R 不使用 token_type_ids，这里去掉了
        labels         = batch["label"].to(device).float().unsqueeze(-1)

        # 前向传播
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits  = outputs.logits
        loss    = criterion(logits, labels)

        (loss / grad_accum).backward()
        if (step + 1) % grad_accum == 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        # 预测
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).long().squeeze(-1)
        labels_squeeze = labels.squeeze(-1).long()

        total_loss    += loss.item() * labels_squeeze.size(0)
        total_correct += (preds == labels_squeeze).sum().item()
        total_samples += labels_squeeze.size(0)
        
        pbar.set_postfix(
            loss=f"{total_loss / total_samples:.4f}",
            acc=f"{total_correct / total_samples:.4f}",
        )

        if logger is not None:
            logger.log_step(epoch=epoch, step=step, loss=loss.item(),
                            lr=scheduler.get_last_lr()[0])

    return total_loss / total_samples, total_correct / total_samples


def main():
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    suffix = f"_{args.tag}" if args.tag else ""
    method = f"bge_reranker{suffix}"
    logger = TrainLogger(method=method, args=args, root=ROOT, log_every=args.log_every)
    reset_gpu_peak()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}  |  模型: {MODEL_NAME}")
    print(f"Epochs: {args.epochs}  Batch size: {args.batch_size}")

    # ── Tokenizer & DataLoader ────────────────────────────────────────────
    # BGE 使用 AutoTokenizer，且需开启 use_fast
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    print("\nDataLoader 构建中...")
    train_loader, val_loader, _ = build_crossencoder_loaders(
        args.data_dir, tokenizer,
        max_length=args.max_length, batch_size=args.batch_size,
        balance_train=args.balance_train,
    )

    # ── 模型 ─────────────────────────────────────────────────────────────
    print("\n构建模型...")
    # num_labels=1 是关键，输出单个 score
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=1,
    ).to(device)
    logger.params = count_params(model)

    # ── 优化器 ────────────────────────────────────────────────────────────
    # 统一学习率
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    total_steps  = len(train_loader) * args.epochs // args.grad_accum
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    print(f"总训练步数: {total_steps}  Warmup 步数: {warmup_steps}")

    # ── 损失函数 ──────────────────────────────────────────────────────────
    criterion = nn.BCEWithLogitsLoss()

    # ── 训练循环 ──────────────────────────────────────────────────────────
    ckpt_path    = CKPT_DIR / f"bge_reranker{suffix}_best.pt"
    best_val_f1  = 0.0
    best_epoch   = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, scheduler, criterion,
            device, epoch, args.epochs, args.grad_accum, logger=logger,
        )

        val_metrics = eval_crossencoder(model, val_loader, device)
        elapsed = time.time() - t0

        val_acc = val_metrics["accuracy"]
        val_f1  = val_metrics["f1"]
        val_f1p = val_metrics["f1_pos"]
        best_th = val_metrics["best_threshold"]
        
        print(f"Epoch {epoch}/{args.epochs} | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_acc={val_acc:.4f} val_f1={val_f1:.4f} val_f1_pos={val_f1p:.4f} (th={best_th:.2f}) | "
              f"{elapsed:.0f}s")

        logger.log_epoch(
            epoch=epoch, train_loss=train_loss, epoch_time_s=elapsed,
            val_acc=val_acc, val_f1_weighted=val_f1, val_f1_pos=val_f1p,
            extra={"train_acc": round(float(train_acc), 6),
                   "lr": scheduler.get_last_lr()[0]},
        )

        select_value = val_f1p if args.select_metric == "pos_f1" else val_f1
        if select_value > best_val_f1:
            best_val_f1 = select_value
            best_epoch  = epoch
            torch.save({
                "epoch":      epoch,
                "state_dict": model.state_dict(),
                "val_acc":    val_acc,
                "val_f1":     val_f1,
                "val_f1_pos": val_f1p,
                "best_threshold": best_th,
                "select_metric": args.select_metric,
                "args":       vars(args),
            }, ckpt_path)
            print(f"  ✓ 新最优模型已保存 → {ckpt_path}  "
                  f"({args.select_metric}={select_value:.4f})")

    train_s = sum(r["epoch_time_s"] for r in logger.epochs)
    logger.finalize(
        train_elapsed_s=round(train_s, 1),
        best_epoch=best_epoch,
        best_select_metric=args.select_metric,
        best_value=round(float(best_val_f1), 4),
        ckpt=str(ckpt_path),
        peak_gpu_mb=peak_gpu_mb(),
    )
    print(f"\n训练完成。最优 {args.select_metric}={best_val_f1:.4f}（epoch {best_epoch}）")
    print(f"最优 checkpoint → {ckpt_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="BGE Reranker 训练 (CrossEncoder)")
    parser.add_argument("--data_dir",          default=str(DATA_DIR),    type=str)
    parser.add_argument("--epochs",            default=3,    type=int)
    parser.add_argument("--batch_size",        default=16,   type=int, help="BGE v2 较大，建议 16 或 8")
    parser.add_argument("--max_length",        default=128,  type=int)
    parser.add_argument("--lr",                default=1e-5, type=float, help="BGE 推荐较小学习率")
    parser.add_argument("--warmup_ratio",      default=0.1,  type=float)
    parser.add_argument("--grad_accum",        default=1,    type=int)
    parser.add_argument("--balance_train",     default=0,    type=int)
    parser.add_argument("--tag",               default="",   type=str)
    parser.add_argument("--select_metric",     default="pos_f1",
                        choices=["weighted_f1", "pos_f1"],
                        help="默认使用少数类 F1 挑选最优模型")
    parser.add_argument("--seed",              default=42,   type=int)
    parser.add_argument("--log_every",         default=50,   type=int)
    return parser.parse_args()


if __name__ == "__main__":
    main()
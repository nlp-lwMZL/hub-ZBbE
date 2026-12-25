"""
BiEncoder 训练脚本（表示型文本匹配，Qwen3-Embedding-0.6B 骨干）

支持全量微调与 LoRA 微调：
  1. 全量微调：默认模式，学习率默认 2e-5。
  2. LoRA 微调：加 --use_lora，只更新极少参数，使用专属学习率 --lora_lr (默认 1e-4)。

使用方式：
  python biencoder/train.py --loss cosine
  python biencoder/train.py --loss cosine --use_lora --lora_r 16 --lora_lr 1e-4 --tag lora
"""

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
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from common.data import build_pair_loaders, build_triplet_loader
from common.log_utils import TrainLogger, count_params, peak_gpu_mb, reset_gpu_peak
from common.metrics import eval_biencoder
from common.model import build_biencoder
from common.model_paths import BERT_MODEL_DIR, resolve_model_path

ROOT       = Path(__file__).parent.parent
DATA_DIR   = ROOT / "data" / "afqmc"
BERT_PATH  = resolve_model_path(BERT_MODEL_DIR)
OUTPUT_DIR = ROOT / "outputs"
CKPT_DIR   = OUTPUT_DIR / "checkpoints"
LOG_DIR    = OUTPUT_DIR / "logs"


def train_one_epoch_cosine(model, loader, optimizer, scheduler, device,
                           epoch, total_epochs, margin, grad_accum, logger=None):
    model.train()
    total_loss, total_samples = 0.0, 0
    optimizer.zero_grad()

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [Cosine]", leave=False, disable=None)
    for step, batch in enumerate(pbar):
        batch_a = {
            "input_ids":      batch["input_ids_a"].to(device),
            "attention_mask": batch["attention_mask_a"].to(device),
        }
        batch_b = {
            "input_ids":      batch["input_ids_b"].to(device),
            "attention_mask": batch["attention_mask_b"].to(device),
        }
        labels = batch["label"].to(device)

        emb_a, emb_b = model(batch_a, batch_b)

        cos_target = (labels.float() * 2 - 1)
        loss = F.cosine_embedding_loss(emb_a, emb_b, cos_target, margin=margin)

        (loss / grad_accum).backward()
        if (step + 1) % grad_accum == 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        total_loss    += loss.item() * labels.size(0)
        total_samples += labels.size(0)
        pbar.set_postfix(loss=f"{total_loss / total_samples:.4f}")

        if logger is not None:
            logger.log_step(epoch=epoch, step=step, loss=loss.item(),
                            lr=scheduler.get_last_lr()[0])

    return total_loss / total_samples


def train_one_epoch_triplet(model, loader, optimizer, scheduler, device,
                            epoch, total_epochs, margin, grad_accum, logger=None):
    model.train()
    total_loss, total_samples = 0.0, 0
    optimizer.zero_grad()

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [Triplet]", leave=False, disable=None)
    for step, batch in enumerate(pbar):
        enc_a = {
            "input_ids":      batch["input_ids_a"].to(device),
            "attention_mask": batch["attention_mask_a"].to(device),
        }
        enc_p = {
            "input_ids":      batch["input_ids_p"].to(device),
            "attention_mask": batch["attention_mask_p"].to(device),
        }
        enc_n = {
            "input_ids":      batch["input_ids_n"].to(device),
            "attention_mask": batch["attention_mask_n"].to(device),
        }

        emb_a = model.encode(**enc_a)
        emb_p = model.encode(**enc_p)
        emb_n = model.encode(**enc_n)

        loss = F.triplet_margin_loss(emb_a, emb_p, emb_n, margin=margin)

        (loss / grad_accum).backward()
        if (step + 1) % grad_accum == 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        bs = emb_a.size(0)
        total_loss    += loss.item() * bs
        total_samples += bs
        pbar.set_postfix(loss=f"{total_loss / total_samples:.4f}")

        if logger is not None:
            logger.log_step(epoch=epoch, step=step, loss=loss.item(),
                            lr=scheduler.get_last_lr()[0])

    return total_loss / total_samples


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
    method = f"biencoder_{args.loss}{suffix}"
    logger = TrainLogger(method=method, args=args, root=ROOT, log_every=args.log_every)
    reset_gpu_peak()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    print(f"骨干: {args.bert_path}")
    print(f"Loss 类型: {args.loss}  Epochs: {args.epochs}")

    tokenizer = AutoTokenizer.from_pretrained(args.bert_path, padding_side="left")
    print("\nDataLoader 构建中...")

    if args.loss == "cosine":
        train_loader, val_loader, _ = build_pair_loaders(
            args.data_dir, tokenizer,
            max_length=args.max_length, batch_size=args.batch_size,
            balance_train=args.balance_train,
        )
    else:
        train_loader, val_loader = build_triplet_loader(
            args.data_dir, tokenizer,
            max_length=args.max_length, batch_size=args.batch_size,
            balance_train=args.balance_train,
        )

    print("\n构建模型...")
    model = build_biencoder(
        bert_path=args.bert_path,
        num_hidden_layers=args.num_hidden_layers,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    ).to(device)

    if args.use_lora:
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        all_params = sum(p.numel() for p in model.parameters())
        print(f"✓ LoRA 已启用 | 可训练参数: {trainable_params:,} / {all_params:,} ({100 * trainable_params / all_params:.2f}%)")
        logger.params = trainable_params
    else:
        print(f"✓ 全量微调 | 可训练参数: {count_params(model):,}")
        logger.params = count_params(model)

    # 优化器
    if args.use_lora:
        # LoRA 通常需要较大的学习率
        optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), 
                          lr=args.lora_lr, weight_decay=0.01)
        print(f"使用 LoRA 优化器, lr={args.lora_lr}")
    else:
        encoder_params = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
        other_params   = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
        param_groups = [{"params": encoder_params, "lr": args.lr}]
        if other_params:
            param_groups.append({"params": other_params, "lr": args.lr * args.head_lr_mult})
        optimizer = AdamW(param_groups, weight_decay=0.01)
        print(f"使用全量微调优化器, lr={args.lr}")

    total_steps  = len(train_loader) * args.epochs // args.grad_accum
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    print(f"总训练步数: {total_steps}  Warmup 步数: {warmup_steps}")

    ckpt_name = f"biencoder_{args.loss}{suffix}_best.pt"
    ckpt_path = CKPT_DIR / ckpt_name
    best_val_f1  = 0.0
    best_epoch   = 0
    best_thresh  = 0.5

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        if args.loss == "cosine":
            train_loss = train_one_epoch_cosine(
                model, train_loader, optimizer, scheduler, device,
                epoch, args.epochs, args.margin, args.grad_accum, logger=logger,
            )
        else:
            train_loss = train_one_epoch_triplet(
                model, train_loader, optimizer, scheduler, device,
                epoch, args.epochs, args.margin, args.grad_accum, logger=logger,
            )

        val_metrics = eval_biencoder(model, val_loader, device)
        elapsed = time.time() - t0

        val_acc = val_metrics["accuracy"]
        val_f1  = val_metrics["f1"]
        val_f1p = val_metrics["f1_pos"]
        val_thr = val_metrics["threshold"]
        print(f"Epoch {epoch}/{args.epochs} | "
              f"train_loss={train_loss:.4f} | "
              f"val_acc={val_acc:.4f} val_f1={val_f1:.4f} val_f1_pos={val_f1p:.4f} "
              f"threshold={val_thr:.2f} | "
              f"{elapsed:.0f}s")

        logger.log_epoch(
            epoch=epoch, train_loss=train_loss, epoch_time_s=elapsed,
            val_acc=val_acc, val_f1_weighted=val_f1, val_f1_pos=val_f1p,
            extra={"threshold": round(float(val_thr), 4),
                   "lr": scheduler.get_last_lr()[0]},
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch  = epoch
            best_thresh = val_thr
            
            # 根据是否使用 LoRA 选择保存格式
            if args.use_lora:
                from peft import get_peft_model_state_dict
                save_dict = {
                    "epoch": epoch,
                    "use_lora": True,
                    "lora_state_dict": get_peft_model_state_dict(model.encoder),
                    "threshold": val_thr,
                    "val_acc": val_acc,
                    "val_f1": val_f1,
                    "val_f1_pos": val_f1p,
                    "args": vars(args),
                }
            else:
                save_dict = {
                    "epoch": epoch,
                    "use_lora": False,
                    "state_dict": model.state_dict(),
                    "threshold": val_thr,
                    "val_acc": val_acc,
                    "val_f1": val_f1,
                    "val_f1_pos": val_f1p,
                    "args": vars(args),
                }
                
            torch.save(save_dict, ckpt_path)
            print(f"  ✓ 新最优模型已保存 → {ckpt_path}  (val_f1={val_f1:.4f})")

    train_s = sum(r["epoch_time_s"] for r in logger.epochs)
    logger.finalize(
        train_elapsed_s=round(train_s, 1),
        best_epoch=best_epoch,
        best_val_f1=round(best_val_f1, 4),
        threshold=round(float(best_thresh), 4),
        ckpt=str(ckpt_path),
        peak_gpu_mb=peak_gpu_mb(),
    )
    print(f"\n训练完成。最优 val_f1={best_val_f1:.4f}（epoch {best_epoch}）")
    print(f"最优 checkpoint → {ckpt_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="BiEncoder 训练（Qwen3-Embedding 骨干）")
    parser.add_argument("--bert_path",         default=str(BERT_PATH), type=str)
    parser.add_argument("--data_dir",          default=str(DATA_DIR),  type=str)
    parser.add_argument("--loss",              default="cosine", choices=["cosine", "triplet"])
    parser.add_argument("--num_hidden_layers", default=28, type=int)
    parser.add_argument("--epochs",            default=3,    type=int)
    parser.add_argument("--batch_size",        default=32,   type=int)
    parser.add_argument("--max_length",        default=64,   type=int)
    
    # 全量微调参数
    parser.add_argument("--lr",                default=2e-5, type=float)
    parser.add_argument("--head_lr_mult",      default=5.0,  type=float)
    
    # LoRA 参数
    parser.add_argument("--use_lora",          action="store_true", help="启用 LoRA 微调")
    parser.add_argument("--lora_r",            default=16,   type=int, help="LoRA rank")
    parser.add_argument("--lora_alpha",        default=32,   type=int, help="LoRA alpha")
    parser.add_argument("--lora_dropout",      default=0.1,  type=float, help="LoRA dropout")
    parser.add_argument("--lora_lr",           default=1e-4, type=float, help="LoRA 专属学习率")

    parser.add_argument("--warmup_ratio",      default=0.1,  type=float)
    parser.add_argument("--grad_accum",        default=1,    type=int)
    parser.add_argument("--margin",            default=0.3,  type=float)
    parser.add_argument("--balance_train",     default=0,    type=int)
    parser.add_argument("--tag",               default="",   type=str)
    parser.add_argument("--seed",              default=42,   type=int)
    parser.add_argument("--log_every",         default=50,   type=int)
    return parser.parse_args()


if __name__ == "__main__":
    main()
"""
BiEncoder 训练脚本（表示型文本匹配，Sentence-BERT 架构）

教学重点：
  1. CosineEmbeddingLoss — 直接优化余弦相似度：
       正例对 (label=1) → cosine_sim 趋向 +1
       负例对 (label=0) → cosine_sim 低于 margin（默认 0.3），超出才计入 loss
  2. TripletLoss — 约束三角关系：
       sim(anchor, positive) > sim(anchor, negative) + margin
       无需标签，只需正/负样本的相对关系
  3. 评估时的阈值搜索 — BiEncoder 输出连续相似度，需在 val 上搜最优分类阈值
  4. num_hidden_layers 限层 — 4 层约为全量的 1/3 时间，适合课堂快速演示

Loss 对比总结（供学生参考）：
  CosineEmbeddingLoss：
    - 直接用已有 (s1, s2, label) 对，无需额外构造
    - 负样本到一定距离后梯度归零（margin 起到边界作用）
  TripletLoss：
    - 需构造 (anchor, positive, negative) 三元组
    - 更明确地告诉模型"相对远近"关系，适合检索/排序场景
    - 负样本质量影响训练效果（随机 vs 难负样本）

使用方式（在项目根目录下执行，脚本自己会 sys.path 到项目根）：
  # CosineEmbeddingLoss（默认）
  python biencoder/train.py

  # TripletLoss
  python biencoder/train.py --loss triplet

  # 自定义参数（课堂标准配置：3 epoch / 4 层 BERT / batch 32 / seed 42）
  python biencoder/train.py --loss cosine --epochs 3 --num_hidden_layers 4 \
      --batch_size 32 --seed 42 --log_every 50

产物（都在 outputs/ 下）：
  outputs/checkpoints/biencoder_<loss>_best.pt    最优 checkpoint（含阈值与训练参数）
  outputs/logs/biencoder_<loss>_train.json        每 epoch 的 loss/验证指标/耗时 + 总结
  outputs/logs/biencoder_<loss>_steps.jsonl       每 --log_every 步一行，画 loss 曲线用
  outputs/logs/biencoder_<loss>_console.log       本次运行的全部屏幕输出

依赖：
  pip install torch transformers scikit-learn tqdm
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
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
from transformers import BertTokenizer, get_linear_schedule_with_warmup

# ── 把项目根加进 sys.path，才能 `import common` ────────────────────────────
# 为什么需要：脚本是 `python biencoder/train.py` 直接执行的，此时 sys.path[0]
# 是 biencoder/ 而不是项目根，`import common.data` 会 ModuleNotFoundError。
# parents[1] = <项目根>（本文件在 <项目根>/biencoder/train.py）。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from common.data import build_pair_loaders, build_triplet_loader
from common.log_utils import TrainLogger, count_params, peak_gpu_mb, reset_gpu_peak
from common.metrics import eval_biencoder
from common.model import build_biencoder
from common.model_paths import BERT_MODEL_DIR, resolve_model_path

# ── 默认路径 ──────────────────────────────────────────────────────────────
# 本文件与原来的 src/train_biencoder.py 处于同一层级（项目根的直接子目录），
# 所以 parent.parent 依旧等于项目根，下面这些路径照旧成立。
ROOT       = Path(__file__).parent.parent
DATA_DIR   = ROOT / "data" / "bq_corpus"
BERT_PATH  = resolve_model_path(BERT_MODEL_DIR)
OUTPUT_DIR = ROOT / "outputs"
CKPT_DIR   = OUTPUT_DIR / "checkpoints"
LOG_DIR    = OUTPUT_DIR / "logs"


# ── 训练一个 epoch ────────────────────────────────────────────────────────

def train_one_epoch_cosine(model, loader, optimizer, scheduler, device,
                           epoch, total_epochs, margin, grad_accum, logger=None):
    """CosineEmbeddingLoss 训练 loop（logger 只做日志，不参与任何计算）"""
    model.train()
    total_loss, total_samples = 0.0, 0
    optimizer.zero_grad()

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [Cosine]", leave=False, disable=None)
    for step, batch in enumerate(pbar):
        batch_a = {
            "input_ids":      batch["input_ids_a"].to(device),
            "attention_mask": batch["attention_mask_a"].to(device),
            "token_type_ids": batch["token_type_ids_a"].to(device),
        }
        batch_b = {
            "input_ids":      batch["input_ids_b"].to(device),
            "attention_mask": batch["attention_mask_b"].to(device),
            "token_type_ids": batch["token_type_ids_b"].to(device),
        }
        labels  = batch["label"].to(device)

        emb_a, emb_b = model(batch_a, batch_b)

        # label 0→-1，1→+1（cosine_embedding_loss 要求 target ∈ {-1, +1}）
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

        # 每 --log_every 步往 steps.jsonl 写一行（学生画 loss 曲线就读它）
        if logger is not None:
            logger.log_step(epoch=epoch, step=step, loss=loss.item(),
                            lr=scheduler.get_last_lr()[0])

    return total_loss / total_samples


def train_one_epoch_triplet(model, loader, optimizer, scheduler, device,
                            epoch, total_epochs, margin, grad_accum, logger=None):
    """TripletLoss 训练 loop（logger 只做日志，不参与任何计算）"""
    model.train()
    total_loss, total_samples = 0.0, 0
    optimizer.zero_grad()

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [Triplet]", leave=False, disable=None)
    for step, batch in enumerate(pbar):
        enc_a = {
            "input_ids":      batch["input_ids_a"].to(device),
            "attention_mask": batch["attention_mask_a"].to(device),
            "token_type_ids": batch["token_type_ids_a"].to(device),
        }
        enc_p = {
            "input_ids":      batch["input_ids_p"].to(device),
            "attention_mask": batch["attention_mask_p"].to(device),
            "token_type_ids": batch["token_type_ids_p"].to(device),
        }
        enc_n = {
            "input_ids":      batch["input_ids_n"].to(device),
            "attention_mask": batch["attention_mask_n"].to(device),
            "token_type_ids": batch["token_type_ids_n"].to(device),
        }

        emb_a = model.encode(**enc_a)
        emb_p = model.encode(**enc_p)
        emb_n = model.encode(**enc_n)

        # triplet_margin_loss 默认用欧氏距离；
        # 由于 encode() 已 L2 归一化，向量在单位球上，欧氏距离与余弦距离单调相关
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


# ── 主训练流程 ────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # ── 固定随机种子（--seed）────────────────────────────────────────────
    # 为什么必须固定：dropout、DataLoader 的 shuffle、TripletDataset 的负采样
    # 都要吃随机数。不固定时"同配置重跑"会得到不同 F1，就无法判断一次改动
    # 到底是真提升还是随机波动 —— 这是所有对比实验的前提。
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    # ── 日志三件套（从这一行起，所有 print 都会同步进 console.log）──────────
    suffix = f"_{args.tag}" if args.tag else ""
    method = f"biencoder_{args.loss}{suffix}"
    logger = TrainLogger(method=method, args=args, root=ROOT, log_every=args.log_every)
    # 峰值显存只统计"本脚本开跑之后"的分配，不吃无关进程的历史峰值
    reset_gpu_peak()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    print(f"Loss 类型: {args.loss}  池化策略: {args.pool}  "
          f"BERT 层数: {args.num_hidden_layers}  Epochs: {args.epochs}")

    # ── Tokenizer & DataLoader ────────────────────────────────────────────
    tokenizer = BertTokenizer.from_pretrained(args.bert_path)
    print("\nDataLoader 构建中...")

    if args.loss == "cosine":
        train_loader, val_loader, _ = build_pair_loaders(
            args.data_dir, tokenizer,
            max_length=args.max_length, batch_size=args.batch_size,
            balance_train=args.balance_train,
        )
    else:  # triplet
        train_loader, val_loader = build_triplet_loader(
            args.data_dir, tokenizer,
            max_length=args.max_length, batch_size=args.batch_size,
            balance_train=args.balance_train,
        )

    # ── 模型 ─────────────────────────────────────────────────────────────
    print("\n构建模型...")
    model = build_biencoder(
        bert_path=args.bert_path,
        pool=args.pool,
        num_hidden_layers=args.num_hidden_layers,
    ).to(device)
    logger.params = count_params(model)      # 可训练参数量写进 train.json

    # ── 分层学习率 ────────────────────────────────────────────────────────
    # BERT 骨干用较小 lr，防止预训练知识被过度破坏
    bert_params = list(model.bert.parameters())
    head_params = list(model.dropout.parameters())

    optimizer = AdamW([
        {"params": bert_params, "lr": args.lr},
        {"params": head_params, "lr": args.lr * args.head_lr_mult},
    ], weight_decay=0.01)

    total_steps  = len(train_loader) * args.epochs // args.grad_accum
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    print(f"总训练步数: {total_steps}  Warmup 步数: {warmup_steps}")

    # ── 训练循环 ──────────────────────────────────────────────────────────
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

        # 每个 epoch 末评估 val（BiEncoder：相似度 + 阈值搜索）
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

        # 五件套写进 <method>_train.json：每 epoch 一行，便于课后画曲线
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
            torch.save({
                "epoch":      epoch,
                "state_dict": model.state_dict(),
                "threshold":  val_thr,
                "val_acc":    val_acc,
                "val_f1":     val_f1,
                "val_f1_pos": val_f1p,
                "args":       vars(args),
            }, ckpt_path)
            print(f"  ✓ 新最优模型已保存 → {ckpt_path}  (val_f1={val_f1:.4f})")

    # ── 训练完成：写日志总结（总耗时/参数量/峰值显存）──────────────────────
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
    print(f"\n运行评估：python biencoder/evaluate.py --ckpt {ckpt_path}")


# ── 参数解析 ──────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="BiEncoder 训练（表示型文本匹配）")
    parser.add_argument("--bert_path",         default=str(BERT_PATH),   type=str)
    parser.add_argument("--data_dir",          default=str(DATA_DIR),    type=str)
    parser.add_argument("--loss",              default="cosine",
                        choices=["cosine", "triplet"],
                        help="训练损失类型：cosine（CosineEmbeddingLoss）或 triplet（TripletLoss）")
    parser.add_argument("--pool",              default="mean",
                        choices=["cls", "mean", "max"],
                        help="句向量池化策略（Sentence-BERT 论文推荐 mean）")
    parser.add_argument("--num_hidden_layers", default=4,    type=int,
                        help="BERT Transformer 层数（默认 4 层快速验证；全量 12 层留给学生）")
    parser.add_argument("--epochs",            default=3,    type=int)
    parser.add_argument("--batch_size",        default=32,   type=int)
    parser.add_argument("--max_length",        default=64,   type=int,  help="单句最大 token 数")
    parser.add_argument("--lr",                default=2e-5, type=float, help="BERT 层学习率")
    parser.add_argument("--head_lr_mult",      default=5.0,  type=float, help="dropout 层学习率倍数")
    parser.add_argument("--warmup_ratio",      default=0.1,  type=float)
    parser.add_argument("--grad_accum",        default=1,    type=int)
    parser.add_argument("--margin",            default=0.3,  type=float,
                        help="CosineEmbeddingLoss 的 margin；TripletLoss 的 margin 同参数")
    parser.add_argument("--balance_train",     default=0,    type=int,
                        help="训练集正负平衡采样（总数），0=用原始不均衡数据。"
                             "用于「类别配比 vs 训练范式」的对照消融，见 ARCHITECTURE §4.1 表三")
    parser.add_argument("--tag",               default="",   type=str,
                        help="输出后缀，避免覆盖默认配置的 checkpoint/日志")
    parser.add_argument("--seed",              default=42,   type=int,
                        help="随机种子（影响 dropout / shuffle / 三元组负采样）；默认 42")
    parser.add_argument("--log_every",         default=50,   type=int,
                        help="每 N 步往 <method>_steps.jsonl 写一行（画 loss 曲线用）")
    return parser.parse_args()


if __name__ == "__main__":
    main()

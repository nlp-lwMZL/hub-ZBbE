"""
CrossEncoder 训练脚本（交互型文本匹配）

教学重点：
  1. CrossEncoder vs BiEncoder 的关键差异：
       CrossEncoder 让两句在 BERT 每一层都充分交互（Self-Attention 跨句），
       表达能力更强但无法预计算，不适合向量检索；
       BiEncoder 两句独立编码，可预计算向量，适合大规模检索（如 RAG Recall）
  2. 输入格式：[CLS] s1 [SEP] s2 [SEP]，token_type_ids 区分两段
       这是 BERT 原始预训练任务（NSP，Next Sentence Prediction）的格式
  3. CrossEncoder 评估与普通分类完全相同，无需阈值搜索（argmax 即为预测）

使用方式（在项目根目录下执行，脚本自己会 sys.path 到项目根）：
  # 默认参数（4 层 BERT，3 epoch）
  python crossencoder/train.py

  # 课堂标准配置
  python crossencoder/train.py --epochs 3 --num_hidden_layers 4 \
      --batch_size 32 --seed 42 --log_every 50

产物（都在 outputs/ 下）：
  outputs/checkpoints/crossencoder_best.pt     最优 checkpoint
  outputs/logs/crossencoder_train.json         每 epoch 的 loss/验证指标/耗时 + 总结
  outputs/logs/crossencoder_steps.jsonl        每 --log_every 步一行，画 loss 曲线用
  outputs/logs/crossencoder_console.log        本次运行的全部屏幕输出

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
from torch.optim import AdamW
from tqdm import tqdm
from transformers import BertTokenizer, get_linear_schedule_with_warmup

# ── 把项目根加进 sys.path，才能 `import common` ────────────────────────────
# 脚本是 `python crossencoder/train.py` 直接执行的，此时 sys.path[0] 是
# crossencoder/ 而不是项目根，必须手动补上，否则 `import common.data` 会失败。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from common.data import build_crossencoder_loaders
from common.log_utils import TrainLogger, count_params, peak_gpu_mb, reset_gpu_peak
from common.metrics import eval_crossencoder
from common.model import build_crossencoder
from common.model_paths import BERT_MODEL_DIR, resolve_model_path

# ── 默认路径 ──────────────────────────────────────────────────────────────
# 本文件与原来的 src/train_crossencoder.py 同一层级，parent.parent 仍是项目根。
ROOT       = Path(__file__).parent.parent
DATA_DIR   = ROOT / "data" / "bq_corpus"
BERT_PATH  = resolve_model_path(BERT_MODEL_DIR)
OUTPUT_DIR = ROOT / "outputs"
CKPT_DIR   = OUTPUT_DIR / "checkpoints"
LOG_DIR    = OUTPUT_DIR / "logs"


# ── 训练一个 epoch ────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, scheduler, criterion,
                    device, epoch, total_epochs, grad_accum, logger=None):
    """一个 epoch 的 CrossEncoder 训练（logger 只做日志，不参与任何计算）"""
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    optimizer.zero_grad()

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [CrossEncoder]", leave=False, disable=None)
    for step, batch in enumerate(pbar):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        labels         = batch["label"].to(device)

        logits = model(input_ids, attention_mask, token_type_ids)
        loss   = criterion(logits, labels)

        (loss / grad_accum).backward()
        if (step + 1) % grad_accum == 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        preds = logits.argmax(dim=-1)
        total_loss    += loss.item() * labels.size(0)
        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)
        pbar.set_postfix(
            loss=f"{total_loss / total_samples:.4f}",
            acc=f"{total_correct / total_samples:.4f}",
        )

        # 每 --log_every 步往 steps.jsonl 写一行（学生画 loss 曲线就读它）
        if logger is not None:
            logger.log_step(epoch=epoch, step=step, loss=loss.item(),
                            lr=scheduler.get_last_lr()[0])

    return total_loss / total_samples, total_correct / total_samples


# ── 主训练流程 ────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # ── 固定随机种子（--seed）────────────────────────────────────────────
    # 固定的对象：dropout、DataLoader shuffle。CrossEncoder 的 batch 组成
    # 会直接影响"哪一批负例把模型教歪"，所以这一步对可复现性尤其要紧。
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    # ── 日志三件套（从这一行起，所有 print 都会同步进 console.log）──────────
    suffix = f"_{args.tag}" if args.tag else ""
    method = f"crossencoder{suffix}"
    logger = TrainLogger(method=method, args=args, root=ROOT, log_every=args.log_every)
    reset_gpu_peak()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    print(f"BERT 层数: {args.num_hidden_layers}  Epochs: {args.epochs}  "
          f"Batch size: {args.batch_size}")

    # ── Tokenizer & DataLoader ────────────────────────────────────────────
    tokenizer = BertTokenizer.from_pretrained(args.bert_path)
    print("\nDataLoader 构建中...")
    train_loader, val_loader, _ = build_crossencoder_loaders(
        args.data_dir, tokenizer,
        max_length=args.max_length, batch_size=args.batch_size,
        balance_train=args.balance_train,
    )

    # ── 模型 ─────────────────────────────────────────────────────────────
    print("\n构建模型...")
    model = build_crossencoder(
        bert_path=args.bert_path,
        num_hidden_layers=args.num_hidden_layers,
    ).to(device)
    logger.params = count_params(model)      # 可训练参数量写进 train.json

    # ── 分层学习率 ────────────────────────────────────────────────────────
    bert_params = list(model.bert.parameters())
    head_params = (list(model.dropout.parameters()) +
                   list(model.classifier.parameters()))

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

    # AFQMC 正负比约 31%:69%，CrossEntropyLoss 默认不加权
    # 如需加权，可参考 bert_text_classification 的 compute_class_weight 做法
    criterion = nn.CrossEntropyLoss()

    # ── 训练循环 ──────────────────────────────────────────────────────────
    ckpt_path    = CKPT_DIR / f"crossencoder{suffix}_best.pt"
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
        val_f1p = val_metrics.get("f1_pos", 0.0)
        print(f"Epoch {epoch}/{args.epochs} | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_acc={val_acc:.4f} val_f1={val_f1:.4f} val_f1_pos={val_f1p:.4f} | "
              f"{elapsed:.0f}s")

        # 五件套写进 <method>_train.json：每 epoch 一行，便于课后画曲线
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
                "select_metric": args.select_metric,
                "args":       vars(args),
            }, ckpt_path)
            print(f"  ✓ 新最优模型已保存 → {ckpt_path}  "
                  f"({args.select_metric}={select_value:.4f})")

    # ── 训练完成：写日志总结（总耗时/参数量/峰值显存）──────────────────────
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
    print(f"\n运行评估：python crossencoder/evaluate.py --ckpt {ckpt_path}")


# ── 参数解析 ──────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="CrossEncoder 训练（交互型文本匹配）")
    parser.add_argument("--bert_path",         default=str(BERT_PATH),   type=str)
    parser.add_argument("--data_dir",          default=str(DATA_DIR),    type=str)
    parser.add_argument("--num_hidden_layers", default=4,    type=int,
                        help="BERT Transformer 层数（默认 4 层；全量 12 层留给学生自行实验）")
    parser.add_argument("--epochs",            default=3,    type=int)
    parser.add_argument("--batch_size",        default=32,   type=int)
    parser.add_argument("--max_length",        default=128,  type=int,
                        help="句对总最大 token 数（两句拼接，建议 128）")
    parser.add_argument("--lr",                default=2e-5, type=float, help="BERT 层学习率")
    parser.add_argument("--head_lr_mult",      default=5.0,  type=float, help="分类头学习率倍数")
    parser.add_argument("--warmup_ratio",      default=0.1,  type=float)
    parser.add_argument("--grad_accum",        default=1,    type=int)
    parser.add_argument("--balance_train",     default=0,    type=int,
                        help="训练集正负平衡采样（总数），0=用原始不均衡数据。"
                             "用于「类别配比 vs 训练范式」的对照消融，见 ARCHITECTURE §4.1 表三")
    parser.add_argument("--tag",               default="",   type=str,
                        help="输出后缀，避免覆盖默认配置的 checkpoint/日志")
    parser.add_argument("--select_metric",     default="weighted_f1",
                        choices=["weighted_f1", "pos_f1"],
                        help="按哪个指标挑最优 checkpoint。默认 weighted_f1（与历史结果可比）；"
                             "pos_f1 = 按少数类（正例）F1 挑 —— 做「类别配比」消融时必须用它，"
                             "否则平衡采样训出来的模型会在 epoch 1（还没学出来）就被选中")
    parser.add_argument("--seed",              default=42,   type=int,
                        help="随机种子（影响 dropout / shuffle）；默认 42")
    parser.add_argument("--log_every",         default=50,   type=int,
                        help="每 N 步往 <method>_steps.jsonl 写一行（画 loss 曲线用）")
    return parser.parse_args()


if __name__ == "__main__":
    main()

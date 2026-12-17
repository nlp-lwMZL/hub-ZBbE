"""
BiEncoder（双塔编码）微调 + 统一输出

架构：
    Query BERT → <[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]> → MLP → L2 norm → query_emb
    Doc   BERT → <[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]> → MLP → L2 norm → doc_emb
    score = cosine(query_emb, doc_emb)

训练：
    pair    : BCE(cosine / temperature, label)
    triplet : TripletMarginLoss(q_emb, p_emb, n_emb, margin)，欧氏距离
              负例优先取 query 自身负例，没有则从全局负例池随机取
    in_batch: 批内负例（InfoNCE），batch 内其他样本的正例作为负例
输出：output/biencoder/run_{timestamp}/ 下完整的 config / train_log / checkpoint / plots / report / predictions
"""

import argparse
import csv
import os
import sys
import json
import math
import random
from collections import defaultdict
from typing import List, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import BertModel, BertTokenizer, get_linear_schedule_with_warmup

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common.utils import load_jsonl, set_seed  # noqa: E402
from common.metrics import (  # noqa: E402
    evaluate, select_best_threshold, sigmoid, cross_fit_platt,
)
from common.output_manager import OutputManager, derive_dataset_tag  # noqa: E402
from common.plotting import plot_all_with_loss  # noqa: E402


# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------
class PairDataset(Dataset):
    def __init__(self, data, tokenizer, max_len=256):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        q = self.tokenizer(item["query"], max_length=self.max_len,
                           truncation=True, padding="max_length", return_tensors="pt")
        d = self.tokenizer(item["fund_text"], max_length=self.max_len,
                           truncation=True, padding="max_length", return_tensors="pt")
        return {
            "q_input_ids": q["input_ids"].squeeze(0),
            "q_attention_mask": q["attention_mask"].squeeze(0),
            "d_input_ids": d["input_ids"].squeeze(0),
            "d_attention_mask": d["attention_mask"].squeeze(0),
            "label": torch.tensor(item["label"], dtype=torch.float32),
        }


def collate_fn(batch):
    return {
        "q_input_ids": torch.stack([b["q_input_ids"] for b in batch]),
        "q_attention_mask": torch.stack([b["q_attention_mask"] for b in batch]),
        "d_input_ids": torch.stack([b["d_input_ids"] for b in batch]),
        "d_attention_mask": torch.stack([b["d_attention_mask"] for b in batch]),
        "label": torch.stack([b["label"] for b in batch]),
    }


class TripletDataset(Dataset):
    """三元组 (query, 正例 fund_text, 负例 fund_text)"""

    def __init__(self, triplets, tokenizer, max_len=256):
        self.triplets = triplets
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.triplets)

    def _tok(self, text):
        enc = self.tokenizer(text, max_length=self.max_len,
                             truncation=True, padding="max_length",
                             return_tensors="pt")
        return enc["input_ids"].squeeze(0), enc["attention_mask"].squeeze(0)

    def __getitem__(self, idx):
        q, pos, neg = self.triplets[idx]
        q_ids, q_mask = self._tok(q)
        p_ids, p_mask = self._tok(pos)
        n_ids, n_mask = self._tok(neg)
        return {
            "q_input_ids": q_ids, "q_attention_mask": q_mask,
            "p_input_ids": p_ids, "p_attention_mask": p_mask,
            "n_input_ids": n_ids, "n_attention_mask": n_mask,
        }


def collate_triplet_fn(batch):
    keys = ["q_input_ids", "q_attention_mask",
            "p_input_ids", "p_attention_mask",
            "n_input_ids", "n_attention_mask"]
    return {k: torch.stack([b[k] for b in batch]) for k in keys}


class InBatchDataset(Dataset):
    """批内负例：(query, 正例 fund_text)，batch 内其他样本的正例即为负例"""

    def __init__(self, data, tokenizer, max_len=256):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        q = self.tokenizer(item["query"], max_length=self.max_len,
                           truncation=True, padding="max_length", return_tensors="pt")
        d = self.tokenizer(item["fund_text"], max_length=self.max_len,
                           truncation=True, padding="max_length", return_tensors="pt")
        return {
            "q_input_ids": q["input_ids"].squeeze(0),
            "q_attention_mask": q["attention_mask"].squeeze(0),
            "d_input_ids": d["input_ids"].squeeze(0),
            "d_attention_mask": d["attention_mask"].squeeze(0),
        }


def collate_inbatch_fn(batch):
    return {
        "q_input_ids": torch.stack([b["q_input_ids"] for b in batch]),
        "q_attention_mask": torch.stack([b["q_attention_mask"] for b in batch]),
        "d_input_ids": torch.stack([b["d_input_ids"] for b in batch]),
        "d_attention_mask": torch.stack([b["d_attention_mask"] for b in batch]),
    }


class UniqueQueryBatchSampler:
    """in_batch 专用批采样：保证同一 batch 内每个 query 最多出现一次。

    同一 query 携带多个正例 fund，若在一个 batch 里重复出现，InfoNCE 的对角线
    目标会出现"同一个 q 对应多个正确 d"的矛盾监督，容易导致表征坍塌。这里按
    query 分组后轮转取样，每个 batch 内不重复取同一 query。
    """

    def __init__(self, queries, batch_size, seed=42):
        self.batch_size = batch_size
        self.seed = seed
        self.groups = defaultdict(list)
        for i, q in enumerate(queries):
            self.groups[q].append(i)
        self.total = sum(len(v) for v in self.groups.values())
        self._epoch = 0

    def __len__(self):
        return math.ceil(self.total / self.batch_size)

    def __iter__(self):
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1

        queues = {}
        for q, idxs in self.groups.items():
            lst = idxs[:]
            rng.shuffle(lst)
            queues[q] = lst
        qlist = list(queues.keys())
        rng.shuffle(qlist)

        batches, cur, cur_q = [], [], set()

        def flush():
            nonlocal cur, cur_q
            if len(cur) >= 2:  # 单样本 batch 无法构成 InfoNCE，丢弃
                batches.append(cur)
            cur, cur_q = [], set()

        while True:
            progressed = False
            for q in qlist:
                if not queues[q] or q in cur_q:
                    continue
                cur.append(queues[q].pop())
                cur_q.add(q)
                progressed = True
                if len(cur) == self.batch_size:
                    flush()
            if not progressed:
                if cur:
                    flush()
                    continue
                break
        return iter(batches)


def build_triplets(data, seed=42):
    """
    构造三元组：每个 (query, 正例) 配一个负例。
    负例选择：优先从该 query 自身的负例中随机选；若没有，则从全局负例池随机选。
    抽样使用固定种子，保证可复现。
    """
    pos_by_q = defaultdict(list)
    neg_by_q = defaultdict(list)
    global_negs = []
    seen_global = set()

    for item in data:
        q, text, label = item["query"], item["fund_text"], int(item["label"])
        if label == 1:
            pos_by_q[q].append(text)
        else:
            neg_by_q[q].append(text)
            if text not in seen_global:
                seen_global.add(text)
                global_negs.append(text)

    if not global_negs:
        raise ValueError("训练集中没有负例，无法构造三元组")

    rng = random.Random(seed)
    triplets = []
    n_own_neg, n_global_neg = 0, 0
    for q, positives in pos_by_q.items():
        own_negs = neg_by_q.get(q, [])
        for pos in positives:
            if own_negs:
                neg = rng.choice(own_negs)
                n_own_neg += 1
            else:
                neg = rng.choice(global_negs)
                n_global_neg += 1
            triplets.append((q, pos, neg))

    print(f"    三元组构造完成: {len(triplets)} 条 "
          f"(query 自身负例 {n_own_neg} / 全局随机 {n_global_neg})")
    return triplets


def resolve_class_weight(value, labels):
    """--class-weight: none | auto | 正类权重(float)

    auto = 负例数 / 正例数
    """
    if value is None:
        return None
    v = str(value).strip().lower()
    if v in ("", "none", "false", "0"):
        return None
    if v == "auto":
        n_pos = sum(1 for x in labels if int(x) == 1)
        n_neg = len(labels) - n_pos
        return n_neg / max(n_pos, 1)
    return float(value)


# ---------------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------------
class BiEncoder(nn.Module):
    def __init__(self, model_path, embed_dim=256):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_path)
        hidden = self.bert.config.hidden_size
        self.proj_q = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, embed_dim))
        self.proj_d = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, embed_dim))

    def encode(self, input_ids, attention_mask, tower="q"):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0]
        proj = self.proj_q if tower == "q" else self.proj_d
        return F.normalize(proj(cls), p=2, dim=-1)

    def forward(self, q_input_ids, q_attention_mask, d_input_ids, d_attention_mask):
        q_emb = self.encode(q_input_ids, q_attention_mask, "q")
        d_emb = self.encode(d_input_ids, d_attention_mask, "d")
        return (q_emb * d_emb).sum(dim=-1)


# ---------------------------------------------------------------------------
# 训练
# ---------------------------------------------------------------------------
def train(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = os.path.join(ROOT, args.model_path)

    # --- OutputManager ---
    tag = derive_dataset_tag(args.train_path, args.tag)
    out = OutputManager("biencoder", tag=tag)
    out.start_stdout_tee()
    out.save_config(vars(args))
    print(f"\n>>> BiEncoder 训练开始")
    print(f"    run_dir:   {out.run_dir}")
    print(f"    device:    {device}")
    print(f"    train_mode: {args.train_mode}  (seed={args.seed})")
    print(f"    train_data: {args.train_path}  (dataset_tag={tag or '-'})")

    tokenizer = BertTokenizer.from_pretrained(model_path)
    model = BiEncoder(model_path, embed_dim=args.embed_dim).to(device)

    train_data = load_jsonl(os.path.join(ROOT, args.train_path))
    valid_data = load_jsonl(os.path.join(ROOT, "data/dataset/valid.jsonl"))
    if args.debug_max_samples:
        train_data = train_data[:args.debug_max_samples]
        valid_data = valid_data[:args.debug_max_samples]
        print(f"    [DEBUG] 数据截断到 {args.debug_max_samples}")
    print(f"    train={len(train_data)}, valid={len(valid_data)}")

    # --- 数据集 / 损失 ---
    loss_fn = None
    pos_weight = None
    cw_given = str(args.class_weight).strip().lower() not in ("", "none", "false", "0")
    if args.train_mode == "pair":
        train_ds = PairDataset(train_data, tokenizer, args.max_len)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                                  shuffle=True, collate_fn=collate_fn)
        cw = resolve_class_weight(args.class_weight,
                                  [d["label"] for d in train_data])
        if cw is not None:
            pos_weight = torch.tensor([cw], dtype=torch.float32)
            print(f"    类别加权: pos_weight={cw:.4f}")
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight).to(device)
    elif args.train_mode == "triplet":
        triplets = build_triplets(train_data, seed=args.seed)
        train_ds = TripletDataset(triplets, tokenizer, args.max_len)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                                  shuffle=True, collate_fn=collate_triplet_fn)
        loss_fn = nn.TripletMarginLoss(margin=args.margin, p=2).to(device)
        if cw_given:
            print("    [WARN] 类别加权仅在 pair 模式下生效，triplet 模式已忽略 --class-weight")
    else:  # in_batch
        pos_data = [d for d in train_data if int(d["label"]) == 1]
        if len(pos_data) < 2:
            raise ValueError("批内负例模式至少需要 2 条正例样本")
        train_ds = InBatchDataset(pos_data, tokenizer, args.max_len)
        batch_sampler = UniqueQueryBatchSampler(
            [d["query"] for d in pos_data], args.batch_size, seed=args.seed)
        train_loader = DataLoader(train_ds, batch_sampler=batch_sampler,
                                  collate_fn=collate_inbatch_fn)
        loss_fn = nn.CrossEntropyLoss().to(device)
        print(f"    批内负例: {len(pos_data)} 条正例，batch_size={args.batch_size}"
              f"（每 batch 负例数=batch_size-1），同 batch 内 query 去重")
        if cw_given:
            print("    [WARN] 类别加权仅在 pair 模式下生效，in_batch 模式已忽略 --class-weight")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * 0.05),
        num_training_steps=total_steps,
    )
    temperature = args.temperature

    # step 级日志
    out.init_train_log()

    # epoch 级指标日志：训练集与验证集使用同一套指标
    metric_keys = ["accuracy", "f1_pos", "f1_macro", "f1_weighted", "ece",
                   "precision_pos", "recall_pos", "auc_roc", "auc_pr",
                   "n_samples", "pos_ratio", "threshold",
                   "calib_a", "calib_b", "calib_T_eq",
                   "raw_ece", "raw_accuracy", "raw_f1_pos"]
    epoch_fields = (["epoch", "train_loss", "val_loss"]
                    + [f"train_{k}" for k in metric_keys]
                    + [f"val_{k}" for k in metric_keys])
    epoch_log_path = os.path.join(out.run_dir, "epoch_metrics.csv")
    with open(epoch_log_path, "w", encoding="utf-8", newline="") as f:
        csv.DictWriter(f, fieldnames=epoch_fields).writeheader()

    def log_epoch_metrics(row):
        with open(epoch_log_path, "a", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, fieldnames=epoch_fields).writerow(
                {k: row.get(k, "") for k in epoch_fields})

    def fmt(v):
        return f"{v:.4f}" if isinstance(v, (int, float)) else "N/A"

    best_f1 = -1.0
    best_epoch = -1
    global_step = 0
    val_epoch_stats = []
    epoch_avg_losses = []

    # --- 训练循环 ---
    for epoch in range(args.epochs):
        model.train()
        epoch_losses = []

        for step, batch in enumerate(train_loader):
            for k in batch:
                batch[k] = batch[k].to(device)

            if args.train_mode == "pair":
                cosine = model(batch["q_input_ids"], batch["q_attention_mask"],
                               batch["d_input_ids"], batch["d_attention_mask"])
                logits = cosine / temperature
                loss = loss_fn(logits, batch["label"])
            elif args.train_mode == "triplet":
                q_emb = model.encode(batch["q_input_ids"], batch["q_attention_mask"], "q")
                p_emb = model.encode(batch["p_input_ids"], batch["p_attention_mask"], "d")
                n_emb = model.encode(batch["n_input_ids"], batch["n_attention_mask"], "d")
                loss = loss_fn(q_emb, p_emb, n_emb)
            else:  # in_batch
                q_emb = model.encode(batch["q_input_ids"], batch["q_attention_mask"], "q")
                d_emb = model.encode(batch["d_input_ids"], batch["d_attention_mask"], "d")
                # batch 内相似度矩阵，对角线为正例，其余为批内负例
                sim = q_emb @ d_emb.t() / temperature
                targets = torch.arange(sim.size(0), device=device)
                loss = loss_fn(sim, targets)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            global_step += 1
            epoch_losses.append(loss.item())
            lr_now = optimizer.param_groups[0]["lr"]

            out.log_step({
                "epoch": epoch + 1,
                "step": step + 1,
                "global_step": global_step,
                "batch_loss": loss.item(),
                "avg_loss": sum(epoch_losses) / len(epoch_losses),
                "lr": lr_now,
            })

            if (step + 1) % args.log_interval == 0 or (step + 1) == len(train_loader):
                print(f"  [E{epoch+1} B{step+1}/{len(train_loader)}] "
                      f"loss={loss.item():.4f}  "
                      f"avg={sum(epoch_losses)/len(epoch_losses):.4f}  "
                      f"lr={lr_now:.6f}")

        avg_epoch_loss = sum(epoch_losses) / len(epoch_losses)
        epoch_avg_losses.append(avg_epoch_loss)

        # --- 每轮评估：验证集 + 训练集，使用同一套指标 ---
        val_result = validate(model, tokenizer, valid_data, device, temperature,
                              max_len=args.max_len)
        val_loss = val_result["val_loss"]
        val_report = val_result["report"]
        val_f1 = val_report["f1_pos"]

        # 训练集指标复用验证集拟合的标定参数与阈值，避免在训练集上自拟合导致偏乐观
        train_result = validate(model, tokenizer, train_data, device, temperature,
                                threshold=val_report["threshold"],
                                calibration=val_result["calibration"],
                                max_len=args.max_len)
        train_report = train_result["report"]

        epoch_row = {
            "epoch": epoch + 1,
            "train_loss": round(avg_epoch_loss, 6),
            "val_loss": round(val_loss, 6),
        }
        for k in metric_keys:
            epoch_row[f"train_{k}"] = train_report.get(k, "")
            epoch_row[f"val_{k}"] = val_report.get(k, "")
        log_epoch_metrics(epoch_row)

        val_epoch_stats.append({
            "epoch": epoch + 1,
            "val_loss": val_loss,
            "f1_pos": val_f1,
        })

        print(f"\n[Epoch {epoch+1}/{args.epochs}] "
              f"train_loss={avg_epoch_loss:.4f}  val_loss={val_loss:.4f}")
        print(f"  train : acc={fmt(train_report['accuracy'])}  "
              f"f1_pos={fmt(train_report['f1_pos'])}  "
              f"auc_roc={fmt(train_report['auc_roc'])}  "
              f"auc_pr={fmt(train_report['auc_pr'])}  ece={fmt(train_report['ece'])}")
        print(f"  valid : acc={fmt(val_report['accuracy'])}  "
              f"f1_pos={fmt(val_report['f1_pos'])}  "
              f"auc_roc={fmt(val_report['auc_roc'])}  "
              f"auc_pr={fmt(val_report['auc_pr'])}  "
              f"ece={fmt(val_report['ece'])}  "
              f"threshold={fmt(val_report['threshold'])}\n")

        # 每个 epoch 保存 step 日志里的补充列
        # 用追加一次空行不行，改为：epoch 级汇总写到独立字段已在 step 里体现

        # 保存 checkpoint
        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "epoch": epoch + 1,
            "val_loss": val_loss,
            "val_f1_pos": val_f1,
            "args": vars(args),
        }, out.ckpt_path(f"epoch_{epoch+1}.pt"))

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch + 1
            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "epoch": epoch + 1,
                "val_loss": val_loss,
                "val_f1_pos": val_f1,
                "args": vars(args),
            }, out.ckpt_path("best.pt"))
            print(f"  ★ 新 best → 已保存 best.pt (f1_pos={best_f1:.4f})")

    # --- 最终评估 ---
    print(f"\n训练完成！best epoch={best_epoch}, best f1_pos={best_f1:.4f}")
    print("加载 best.pt 做最终评估 + 画图 ...")

    ckpt = torch.load(out.ckpt_path("best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    final = validate(model, tokenizer, valid_data, device, temperature,
                     max_len=args.max_len)
    report = final["report"]
    y_true, scores = final["y_true"], final["scores"]
    threshold = report["threshold"]
    y_pred = [1 if s >= threshold else 0 for s in scores]

    # 保存 report / predictions
    out.save_report(report)
    out.save_predictions(valid_data, scores, y_pred)

    # 画图
    plot_all_with_loss(
        train_log_csv=out.train_log_path,
        val_epoch_stats=val_epoch_stats,
        y_true=y_true, scores=scores, y_pred=y_pred,
        plots_dir=os.path.join(out.run_dir, "plots"),
    )

    print(f"\n所有产物 → {out.run_dir}")
    print(f"report  → {out.report_path}")
    print(f"summary → {os.path.join(out.root, 'summary.csv')}")

    out.close_stdout_tee()


# ---------------------------------------------------------------------------
# 评估（返回 loss + common.metrics 报告；训练集/验证集共用）
# ---------------------------------------------------------------------------
@torch.no_grad()
def validate(model, tokenizer, data, device, temperature=0.1, threshold=None,
             max_len=256, calibrate=True, calibration=None,
             calib_splits=5, calib_seed=42):
    """返回 val_loss + 指标报告。

    calibrate=True 时对余弦做 Platt 标定 p = sigmoid(a*cos + b)：
      - calibration=None：在本次数据上做 K 折折外标定（用于验证集，避免乐观偏差）；
      - calibration 给定：沿用已拟合的 (a, b)（用于训练集复用验证集的标定）。
    calibrate=False 时退回原始 sigmoid(cos / temperature)。
    """
    model.eval()
    scores, labels, cosines = [], [], []
    total_loss, n_batches = 0.0, 0
    loss_fn = nn.BCEWithLogitsLoss()

    bs = 32
    for i in range(0, len(data), bs):
        chunk = data[i:i + bs]
        q_tokens = tokenizer([d["query"] for d in chunk], max_length=max_len,
                             truncation=True, padding=True, return_tensors="pt")
        d_tokens = tokenizer([d["fund_text"] for d in chunk], max_length=max_len,
                             truncation=True, padding=True, return_tensors="pt")
        for k in q_tokens: q_tokens[k] = q_tokens[k].to(device)
        for k in d_tokens: d_tokens[k] = d_tokens[k].to(device)

        cosine = model(q_tokens["input_ids"], q_tokens["attention_mask"],
                       d_tokens["input_ids"], d_tokens["attention_mask"])
        logits = cosine / temperature
        labels_t = torch.tensor([d["label"] for d in chunk], dtype=torch.float32).to(device)
        loss = loss_fn(logits, labels_t)

        total_loss += loss.item()
        n_batches += 1

        prob = torch.sigmoid(logits)
        scores.extend(prob.cpu().tolist())
        cosines.extend(cosine.cpu().tolist())
        labels.extend([d["label"] for d in chunk])

    # --- 概率标定 ---
    if calibrate:
        if calibration is None:
            cf = cross_fit_platt(cosines, labels, n_splits=calib_splits,
                                 seed=calib_seed)
            probs = cf["probs"]
            calib_a, calib_b = cf["a"], cf["b"]
            calib_thr = cf["threshold"]
        else:
            calib_a = float(calibration["a"])
            calib_b = float(calibration["b"])
            calib_thr = calibration.get("threshold")
            probs = sigmoid(calib_a * np.asarray(cosines) + calib_b)
        use_threshold = threshold if threshold is not None else calib_thr
    else:
        probs = np.asarray(scores)
        calib_a = calib_b = None
        use_threshold = threshold

    report = evaluate(labels, probs.tolist(), threshold=use_threshold,
                      method_name="BiEncoder", verbose=False)

    if calibrate:
        # 同时记录未标定口径，便于对照“饱和造成的假指标”
        raw_report = evaluate(labels, scores, threshold=None, verbose=False)
        report["calib_a"] = round(calib_a, 6)
        report["calib_b"] = round(calib_b, 6)
        report["calib_T_eq"] = round(1.0 / calib_a, 4) if calib_a else None
        report["raw_ece"] = raw_report["ece"]
        report["raw_accuracy"] = raw_report["accuracy"]
        report["raw_f1_pos"] = raw_report["f1_pos"]
        # AUC 是排序指标：折外标定各折 (a,b) 不同会扭曲跨折全局排名，
        # 因此统一用未标定原始分数计算，保证与历史 AUC 口径一致、可跨模型比较。
        report["auc_roc"] = raw_report["auc_roc"]
        report["auc_pr"] = raw_report["auc_pr"]

    return {
        "val_loss": total_loss / n_batches,
        "report": report,
        "y_true": labels,
        "scores": probs.tolist(),
        "raw_scores": scores,
        "cosines": cosines,
        "calibration": ({"a": calib_a, "b": calib_b,
                         "threshold": use_threshold} if calibrate else None),
    }


# ---------------------------------------------------------------------------
# eval-only（加载 best.pt 跑验证集）
# ---------------------------------------------------------------------------
def eval_only(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = os.path.join(ROOT, args.model_path)

    out = OutputManager("biencoder_eval", tag=args.tag)
    out.start_stdout_tee()

    # 找到最新的 train run 的 best.pt
    ckpt = torch.load(os.path.join(ROOT, args.ckpt_path),
                      map_location=device, weights_only=False)
    saved_args = ckpt["args"]

    tokenizer = BertTokenizer.from_pretrained(model_path)
    model = BiEncoder(model_path, embed_dim=saved_args["embed_dim"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    valid_data = load_jsonl(os.path.join(ROOT, "data/dataset/valid.jsonl"))
    result = validate(model, tokenizer, valid_data, device,
                      temperature=saved_args.get("temperature", 0.1),
                      max_len=saved_args.get("max_len", 256))

    report = result["report"]
    y_pred = [1 if s >= report["threshold"] else 0 for s in result["scores"]]

    calib = result.get("calibration") or {}
    out.save_config({**saved_args, "mode": "eval",
                     "calibrated": True,
                     "calib_a": calib.get("a"),
                     "calib_b": calib.get("b")})
    out.save_report(report)
    out.save_predictions(valid_data, result["scores"], y_pred)

    from common.plotting import plot_all_eval
    plot_all_eval(result["y_true"], result["scores"], y_pred,
                  os.path.join(out.run_dir, "plots"))

    print(f"评估完成 → {out.run_dir}")
    out.close_stdout_tee()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "eval"], default="train")
    parser.add_argument("--ckpt-path", type=str, default=None,
                        help="eval 模式下的 checkpoint 路径（相对 ROOT）")
    parser.add_argument("--model-path", default="pretrain_models/chinese-roberta-wwm-ext")
    parser.add_argument("--train-path", default="data/dataset/train.jsonl",
                        help="训练集路径（相对 ROOT）；换数据集时用于区分 run")
    parser.add_argument("--tag", default="",
                        help="run 标签（如 aug），会拼到 run 目录名并写入 config/report meta")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--train-mode", choices=["pair", "triplet", "in_batch"], default="pair",
                        help="pair=二元组BCE；triplet=三元组TripletMarginLoss；in_batch=批内负例InfoNCE")
    parser.add_argument("--margin", type=float, default=1.0,
                        help="三元组模式的 TripletMarginLoss margin（欧氏距离空间）")
    parser.add_argument("--class-weight", type=str, default="none",
                        help="类别加权，仅 pair 模式生效：none / auto(负例数/正例数) / 正类权重(float)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-interval", type=int, default=20,
                        help="每 N step 打印一次")
    parser.add_argument("--debug-max-samples", type=int, default=None)
    args = parser.parse_args()

    if args.mode == "train":
        train(args)
    else:
        if not args.ckpt_path:
            print("eval 模式必须指定 --ckpt-path")
            sys.exit(1)
        eval_only(args)


if __name__ == "__main__":
    main()

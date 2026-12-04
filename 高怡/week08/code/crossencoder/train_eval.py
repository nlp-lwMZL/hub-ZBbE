"""
CrossEncoder（交叉编码）微调 + 统一输出

架构：
    <[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]> query [SEP] fund_text [SEP] → BERT → <[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]> → MLP → 1 logit

训练：BCEWithLogitsLoss
输出：output/crossencoder/run_{timestamp}/ 下完整产物
"""

import argparse
import csv
import os
import sys
import json

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import BertModel, BertTokenizer, get_linear_schedule_with_warmup

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common.utils import load_jsonl, set_seed  # noqa: E402
from common.metrics import evaluate, sigmoid, cross_fit_platt  # noqa: E402
from common.output_manager import OutputManager, derive_dataset_tag  # noqa: E402
from common.plotting import plot_all_with_loss, plot_all_eval  # noqa: E402


# ---------------------------------------------------------------------------
class CrossPairDataset(Dataset):
    def __init__(self, data, tokenizer, max_len=512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        enc = self.tokenizer(item["query"], item["fund_text"],
                             max_length=self.max_len, truncation=True,
                             padding="max_length", return_tensors="pt")
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "token_type_ids": enc["token_type_ids"].squeeze(0),
            "label": torch.tensor(item["label"], dtype=torch.float32),
        }


def collate_fn(batch):
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "token_type_ids": torch.stack([b["token_type_ids"] for b in batch]),
        "label": torch.stack([b["label"] for b in batch]),
    }


# ---------------------------------------------------------------------------
class CrossEncoder(nn.Module):
    def __init__(self, model_path, dropout=0.1):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_path)
        hidden = self.bert.config.hidden_size
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask,
                        token_type_ids=token_type_ids)
        cls = out.last_hidden_state[:, 0]
        return self.classifier(cls).squeeze(-1)


# ---------------------------------------------------------------------------
def train(args):
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = os.path.join(ROOT, args.model_path)

    out = OutputManager("crossencoder", tag=derive_dataset_tag(args.train_path, args.tag))
    out.start_stdout_tee()
    out.save_config(vars(args))
    print(f"\n>>> CrossEncoder 训练开始")
    print(f"    run_dir: {out.run_dir}")
    print(f"    device:  {device}")
    print(f"    train_data: {args.train_path}  (dataset_tag={out.tag or '-'})")

    tokenizer = BertTokenizer.from_pretrained(model_path)
    model = CrossEncoder(model_path).to(device)

    train_data = load_jsonl(os.path.join(ROOT, args.train_path))
    valid_data = load_jsonl(os.path.join(ROOT, "data/dataset/valid.jsonl"))
    if args.debug_max_samples:
        train_data = train_data[:args.debug_max_samples]
        valid_data = valid_data[:args.debug_max_samples]
        print(f"    [DEBUG] 数据截断到 {args.debug_max_samples}")
    print(f"    train={len(train_data)}, valid={len(valid_data)}")

    train_ds = CrossPairDataset(train_data, tokenizer, args.max_len)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, collate_fn=collate_fn)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * 0.05),
        num_training_steps=total_steps,
    )
    loss_fn = nn.BCEWithLogitsLoss()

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

    for epoch in range(args.epochs):
        model.train()
        epoch_losses = []

        for step, batch in enumerate(train_loader):
            for k in batch:
                batch[k] = batch[k].to(device)

            logits = model(batch["input_ids"], batch["attention_mask"],
                           batch.get("token_type_ids"))
            loss = loss_fn(logits, batch["label"])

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

        # --- 每轮评估：验证集 + 训练集，使用同一套指标 ---
        val_result = validate(model, tokenizer, valid_data, device)
        val_loss = val_result["val_loss"]
        val_report = val_result["report"]
        # 选 best epoch 的判据可切换：默认用折外标定 F1；raw_f1 用未标定原始 F1，
        # 便于和“标定接入前”的历史 run 保持完全一致的模型选择口径。
        if args.select_by == "raw_f1":
            val_f1 = val_report.get("raw_f1_pos", val_report["f1_pos"])
        else:
            val_f1 = val_report["f1_pos"]

        # 训练集指标复用验证集拟合的标定参数与阈值
        train_result = validate(model, tokenizer, train_data, device,
                                threshold=val_report["threshold"],
                                calibration=val_result["calibration"])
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

        val_epoch_stats.append({"epoch": epoch + 1, "val_loss": val_loss,
                                "f1_pos": val_report["f1_pos"]})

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
            print(f"  ★ 新 best → 已保存 best.pt ({args.select_by}={best_f1:.4f})")

    # --- 最终评估 ---
    print(f"\n训练完成！best epoch={best_epoch}, best f1_pos={best_f1:.4f}")
    print("加载 best.pt 做最终评估 + 画图 ...")

    ckpt = torch.load(out.ckpt_path("best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    final = validate(model, tokenizer, valid_data, device)
    report = final["report"]
    y_true, scores = final["y_true"], final["scores"]
    y_pred = [1 if s >= report["threshold"] else 0 for s in scores]

    out.save_report(report)
    out.save_predictions(valid_data, scores, y_pred)

    plot_all_with_loss(
        train_log_csv=out.train_log_path,
        val_epoch_stats=val_epoch_stats,
        y_true=y_true, scores=scores, y_pred=y_pred,
        plots_dir=os.path.join(out.run_dir, "plots"),
    )

    print(f"\n所有产物 → {out.run_dir}")
    out.close_stdout_tee()


@torch.no_grad()
def validate(model, tokenizer, data, device, threshold=None,
             calibrate=True, calibration=None, calib_splits=5, calib_seed=42):
    """返回 val_loss + 指标报告。

    calibrate=True 时对 logit 做 Platt 标定 p = sigmoid(a*logit + b)：
      - calibration=None：K 折折外标定（验证集用，避免乐观偏差）；
      - calibration 给定：沿用已拟合参数（训练集复用验证集标定）。
    """
    model.eval()
    scores, raw_logits, labels = [], [], []
    total_loss, n_batches = 0.0, 0
    loss_fn = nn.BCEWithLogitsLoss()

    bs = 16  # CrossEncoder 更重
    for i in range(0, len(data), bs):
        chunk = data[i:i + bs]
        enc = tokenizer([d["query"] for d in chunk],
                        [d["fund_text"] for d in chunk],
                        max_length=512, truncation=True, padding=True,
                        return_tensors="pt")
        for k in enc: enc[k] = enc[k].to(device)

        logits = model(enc["input_ids"], enc["attention_mask"],
                       enc.get("token_type_ids"))
        labels_t = torch.tensor([d["label"] for d in chunk],
                                dtype=torch.float32).to(device)
        loss = loss_fn(logits, labels_t)
        total_loss += loss.item()
        n_batches += 1

        prob = torch.sigmoid(logits)
        scores.extend(prob.cpu().tolist())
        raw_logits.extend(logits.cpu().tolist())
        labels.extend([d["label"] for d in chunk])

    # --- 概率标定：p = sigmoid(a * logit + b) ---
    if calibrate:
        if calibration is None:
            cf = cross_fit_platt(raw_logits, labels, n_splits=calib_splits,
                                 seed=calib_seed)
            probs = cf["probs"]
            calib_a, calib_b = cf["a"], cf["b"]
            calib_thr = cf["threshold"]
        else:
            calib_a = float(calibration["a"])
            calib_b = float(calibration["b"])
            calib_thr = calibration.get("threshold")
            probs = sigmoid(calib_a * np.asarray(raw_logits) + calib_b)
        use_threshold = threshold if threshold is not None else calib_thr
    else:
        probs = np.asarray(scores)
        calib_a = calib_b = None
        use_threshold = threshold

    report = evaluate(labels, probs.tolist(), threshold=use_threshold,
                      method_name="CrossEncoder", verbose=False)

    if calibrate:
        raw_report = evaluate(labels, scores, threshold=None, verbose=False)
        report["calib_a"] = round(calib_a, 6)
        report["calib_b"] = round(calib_b, 6)
        report["calib_T_eq"] = round(1.0 / calib_a, 4) if calib_a else None
        report["raw_ece"] = raw_report["ece"]
        report["raw_accuracy"] = raw_report["accuracy"]
        report["raw_f1_pos"] = raw_report["f1_pos"]
        # AUC 用未标定原始分数（折外标定各折参数不同会扭曲跨折全局排名）
        report["auc_roc"] = raw_report["auc_roc"]
        report["auc_pr"] = raw_report["auc_pr"]

    return {
        "val_loss": total_loss / n_batches,
        "report": report,
        "y_true": labels,
        "scores": probs.tolist(),
        "raw_scores": scores,
        "logits": raw_logits,
        "calibration": ({"a": calib_a, "b": calib_b,
                         "threshold": use_threshold} if calibrate else None),
    }


def eval_only(args):
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = os.path.join(ROOT, args.model_path)

    out = OutputManager("crossencoder_eval", tag=args.tag)
    out.start_stdout_tee()

    ckpt = torch.load(os.path.join(ROOT, args.ckpt_path),
                      map_location=device, weights_only=False)
    saved_args = ckpt["args"]

    tokenizer = BertTokenizer.from_pretrained(model_path)
    model = CrossEncoder(model_path).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    valid_data = load_jsonl(os.path.join(ROOT, "data/dataset/valid.jsonl"))
    result = validate(model, tokenizer, valid_data, device)

    report = result["report"]
    y_pred = [1 if s >= report["threshold"] else 0 for s in result["scores"]]

    calib = result.get("calibration") or {}
    out.save_config({**saved_args, "mode": "eval",
                     "calibrated": True,
                     "calib_a": calib.get("a"),
                     "calib_b": calib.get("b")})
    out.save_report(report)
    out.save_predictions(valid_data, result["scores"], y_pred)
    plot_all_eval(result["y_true"], result["scores"], y_pred,
                  os.path.join(out.run_dir, "plots"))

    print(f"评估完成 → {out.run_dir}")
    out.close_stdout_tee()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "eval"], default="train")
    parser.add_argument("--ckpt-path", type=str, default=None)
    parser.add_argument("--model-path", default="pretrain_models/chinese-roberta-wwm-ext")
    parser.add_argument("--train-path", default="data/dataset/train.jsonl",
                        help="训练集路径（相对 ROOT）；换数据集时用于区分 run")
    parser.add_argument("--tag", default="",
                        help="run 标签（如 aug），会拼到 run 目录名并写入 config/report meta")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--select-by", choices=["calib_f1", "raw_f1"], default="calib_f1",
                        help="选 best epoch 的判据：calib_f1=折外标定F1（默认）；"
                             "raw_f1=未标定原始F1（与标定接入前的历史 run 口径一致）")
    parser.add_argument("--log-interval", type=int, default=20)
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

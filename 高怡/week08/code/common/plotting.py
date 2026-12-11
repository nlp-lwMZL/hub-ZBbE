"""
统一绘图模块 - 生成实验报告需要的所有图表

每张图保存到 output/.../plots/ 下，高 DPI，无中文字体依赖。
"""

import os
import csv
from typing import List, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")  # 无 GUI
import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_recall_curve,
    roc_curve,
    auc,
    confusion_matrix,
)

# 统一风格
plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


# ---------------------------------------------------------------------------
# 1. Loss 曲线（从 train_log.csv 读）
# ---------------------------------------------------------------------------
def plot_loss_curve(train_log_csv: str, save_path: str,
                    val_epoch_stats: List[dict] = None):
    """
    绘制 loss 曲线：
        - 训练：每个 step 的 batch_loss（x = global_step）
        - 验证：每个 epoch 的 val_loss（x = 该 epoch 最后一个 step，顶部坐标轴标注 epoch）

    val_epoch_stats: [{"epoch":1, "val_loss":0.5, "f1_pos":0.4}, ...]
    """
    steps, losses = [], []
    last_step_of_epoch = {}
    with open(train_log_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("batch_loss") and row["batch_loss"] != "":
                step = int(row["global_step"])
                steps.append(step)
                losses.append(float(row["batch_loss"]))
                if row.get("epoch") not in (None, ""):
                    last_step_of_epoch[int(float(row["epoch"]))] = step

    if not steps:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(steps, losses, alpha=0.35, color="#1f77b4", linewidth=1.2,
            label="train batch loss")

    if val_epoch_stats:
        val_x = [last_step_of_epoch.get(s["epoch"], s["epoch"])
                 for s in val_epoch_stats]
        val_y = [s["val_loss"] for s in val_epoch_stats]
        ax.plot(val_x, val_y, color="#d62728", linewidth=2.5,
                marker="s", markersize=6, label="val loss (epoch)")

        # 顶部坐标轴：epoch
        ax2 = ax.twiny()
        ax2.set_xlim(ax.get_xlim())
        ax2.set_xticks(val_x)
        ax2.set_xticklabels([f"E{s['epoch']}" for s in val_epoch_stats])
        ax2.set_xlabel("Epoch")

    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss Curve")
    ax.legend()
    fig.savefig(save_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. PR 曲线
# ---------------------------------------------------------------------------
def plot_pr_curve(y_true: List[int], scores: List[float], save_path: str):
    p, r, _ = precision_recall_curve(y_true, scores)
    auc_pr = auc(r, p)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(r, p, color="#1f77b4", linewidth=2,
            label=f"PR Curve (AUC={auc_pr:.4f})")

    # 基线：全部猜正类的 precision = pos_ratio
    pos_ratio = np.mean(y_true)
    ax.axhline(pos_ratio, color="gray", linestyle="--", alpha=0.5,
               label=f"baseline (pos_ratio={pos_ratio:.3f})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend(loc="upper right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.savefig(save_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. ROC 曲线
# ---------------------------------------------------------------------------
def plot_roc_curve(y_true: List[int], scores: List[float], save_path: str):
    fpr, tpr, _ = roc_curve(y_true, scores)
    auc_roc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color="#1f77b4", linewidth=2,
            label=f"ROC Curve (AUC={auc_roc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", alpha=0.5,
            label="random (AUC=0.5)")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.savefig(save_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Calibration (Reliability) 曲线
# ---------------------------------------------------------------------------
def plot_calibration_curve(y_true: List[int], scores: List[float],
                           save_path: str, n_bins: int = 10):
    """
    Reliability Diagram: 分箱后 "平均置信度" vs "实际正例比例"

    同时在标题里写 ECE
    """
    y_true = np.asarray(y_true, dtype=float)
    scores = np.asarray(scores, dtype=float)

    # 归一化到 [0, 1]
    p_min, p_max = scores.min(), scores.max()
    if p_max - p_min > 1e-8:
        scores_norm = (scores - p_min) / (p_max - p_min)
    else:
        scores_norm = np.full_like(scores, 0.5)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = []
    frac_pos = []
    avg_conf = []
    ece = 0.0
    total = len(y_true)

    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        if i == n_bins - 1:
            mask = (scores_norm >= lo) & (scores_norm <= hi)
        else:
            mask = (scores_norm >= lo) & (scores_norm < hi)

        if mask.sum() == 0:
            continue

        bin_centers.append((lo + hi) / 2)
        avg_conf.append(scores_norm[mask].mean())
        frac_pos.append(y_true[mask].mean())
        ece += (mask.sum() / total) * abs(avg_conf[-1] - frac_pos[-1])

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", alpha=0.5,
            label="perfect calibration")
    ax.plot(avg_conf, frac_pos, "o-", color="#d62728", linewidth=2,
            label=f"model (ECE={ece:.4f})", markersize=8)

    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title("Calibration (Reliability) Diagram")
    ax.legend(loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.savefig(save_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. 混淆矩阵
# ---------------------------------------------------------------------------
def plot_confusion_matrix(y_true: List[int], y_pred: List[int],
                          save_path: str, class_names: List[str] = None):
    cm = confusion_matrix(y_true, y_pred)
    class_names = class_names or ["neg (0)", "pos (1)"]

    # 归一化
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    cm_norm = np.nan_to_num(cm_norm)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap=plt.cm.Blues, vmin=0, vmax=1)
    fig.colorbar(im, ax=ax)

    ax.set_xticks(range(2))
    ax.set_yticks(range(2))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (Normalized)")

    # 标注数值
    thresh = cm_norm.max() / 2
    for i in range(2):
        for j in range(2):
            ax.text(j, i,
                    f"{cm_norm[i, j]:.2f}\n({cm[i, j]})",
                    ha="center", va="center",
                    color="white" if cm_norm[i, j] > thresh else "black",
                    fontsize=12)

    fig.savefig(save_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. 分数分布直方图（正负样本对比）
# ---------------------------------------------------------------------------
def plot_score_distribution(y_true: List[int], scores: List[float],
                            save_path: str, n_bins: int = 40):
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)

    pos_scores = scores[y_true == 1]
    neg_scores = scores[y_true == 0]

    fig, ax = plt.subplots(figsize=(9, 5))
    bins = np.linspace(scores.min() - 0.01, scores.max() + 0.01, n_bins)

    ax.hist(neg_scores, bins=bins, alpha=0.6, color="#1f77b4",
            label=f"neg (n={len(neg_scores)})", density=True)
    ax.hist(pos_scores, bins=bins, alpha=0.6, color="#d62728",
            label=f"pos (n={len(pos_scores)})", density=True)

    ax.set_xlabel("Model Score")
    ax.set_ylabel("Density")
    ax.set_title("Score Distribution by Label")
    ax.legend()
    fig.savefig(save_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 7. 一键生成所有评估图（给非训练类方法用：baseline / embedding_api）
# ---------------------------------------------------------------------------
def plot_all_eval(y_true: List[int], scores: List[float], y_pred: List[int],
                  plots_dir: str):
    os.makedirs(plots_dir, exist_ok=True)
    plot_pr_curve(y_true, scores, os.path.join(plots_dir, "pr_curve.png"))
    plot_roc_curve(y_true, scores, os.path.join(plots_dir, "roc_curve.png"))
    plot_calibration_curve(y_true, scores,
                           os.path.join(plots_dir, "calibration_curve.png"))
    plot_confusion_matrix(y_true, y_pred,
                          os.path.join(plots_dir, "confusion_matrix.png"))
    plot_score_distribution(y_true, scores,
                            os.path.join(plots_dir, "score_distribution.png"))


# ---------------------------------------------------------------------------
# 8. Loss + 所有评估图（给训练类方法用）
# ---------------------------------------------------------------------------
def plot_all_with_loss(train_log_csv: str, val_epoch_stats: List[dict],
                       y_true: List[int], scores: List[float], y_pred: List[int],
                       plots_dir: str):
    plot_loss_curve(train_log_csv, os.path.join(plots_dir, "loss_curve.png"),
                    val_epoch_stats=val_epoch_stats)
    plot_all_eval(y_true, scores, y_pred, plots_dir)

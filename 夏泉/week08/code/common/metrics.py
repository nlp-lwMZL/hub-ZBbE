# -*- coding: utf-8 -*-
"""
评估指标与评估循环 —— 所有方法共用同一把尺子

为什么评估要单独成模块（教学重点）：
  1. BiEncoder 和 CrossEncoder 的"评估"长得完全不一样：
       BiEncoder 输出连续相似度 → 必须先在 val 上搜阈值（common.threshold）才能算 F1；
       CrossEncoder 输出 2 维 logits → 直接 argmax 就是标签，跟普通分类一模一样。
     「两种范式的差别不只在模型结构，还在评估方式」——这本身就是要讲的知识点。
  2. 指标口径必须统一，否则跨方法对比无意义：
       Acc / F1(weighted) / F1(正例) 三个都会算，且**必须同时报**。
       AFQMC 正例只占 31%，加权 F1 会被 69% 的多数类"托底"，
       只报 weighted 会严重高估模型"找出相似句"的能力（实测同一模型
       weighted 0.6696，正例 F1 只有 0.4436）。
  3. 评估函数被 4 个地方复用：训练循环里的每 epoch 验证、biencoder/evaluate.py、
     crossencoder/evaluate.py、eval/compare_methods.py。写一处，全项目一致。

使用方式：
  from common.metrics import eval_biencoder, eval_crossencoder, binary_metrics
  metrics = eval_biencoder(model, val_loader, device)          # 自动搜阈值
  metrics = eval_crossencoder(model, val_loader, device)       # argmax

依赖：
  pip install torch scikit-learn matplotlib
"""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
)

from common.threshold import find_best_threshold


# ── 三个指标一起算（口径统一的关键） ──────────────────────────────────────

def binary_metrics(labels, preds) -> dict:
    """
    二分类三件套：Acc / F1(weighted) / F1(正例)。

    ⚠ 必须显式写 average：`f1_score(y, p)` 不传 average 时默认是 **binary**（只看正类），
      不是 weighted —— 本课程曾因此把 binary F1 和 weighted F1 并列进同一张表。
      两个口径都算出来、都写名字，就不会混。
    """
    return {
        "accuracy":      float(accuracy_score(labels, preds)),
        "f1":            float(f1_score(labels, preds, average="weighted", zero_division=0)),
        "f1_pos":        float(f1_score(labels, preds, average="binary",
                                       pos_label=1, zero_division=0)),
    }


# ── BiEncoder 评估（表示型：先算相似度，再搜阈值） ────────────────────────

@torch.no_grad()
def eval_biencoder(model, loader, device, find_threshold: bool = True,
                   threshold: float = 0.5) -> dict:
    """
    跑一遍 val/test，收集每对的余弦相似度，然后在 val 集上搜索最优阈值。

    参数：
      model          : BiEncoder
      loader         : DataLoader（PairDataset 的 batch 结构）
      device         : torch 设备
      find_threshold : True = 在当前数据上重新搜阈值（训练时每个 epoch 都搜）；
                       False = 用传入的 threshold（评测已有 checkpoint 时用，保证口径固定）
      threshold      : find_threshold=False 时使用的固定阈值

    返回 dict：
      similarities   : list[float]  每对余弦相似度（画分布图 / 分析 badcase 用）
      labels         : list[int]
      accuracy / f1 / f1_pos : 最优阈值下的三个指标
      threshold      : 使用的阈值
      auc            : ROC-AUC（不依赖阈值，衡量排序能力）
    """
    model.eval()
    all_sims, all_labels = [], []

    for batch in loader:
        batch_a = {
            "input_ids":      batch["input_ids_a"].to(device),
            "attention_mask": batch["attention_mask_a"].to(device),
            # "token_type_ids": batch["token_type_ids_a"].to(device),
        }
        batch_b = {
            "input_ids":      batch["input_ids_b"].to(device),
            "attention_mask": batch["attention_mask_b"].to(device),
            # "token_type_ids": batch["token_type_ids_b"].to(device),
        }
        emb_a, emb_b = model(batch_a, batch_b)
        all_sims.extend(F.cosine_similarity(emb_a, emb_b, dim=-1).cpu().tolist())
        all_labels.extend(batch["label"].tolist())

    sims   = np.array(all_sims)
    labels = np.array(all_labels)

    if find_threshold:
        threshold = find_best_threshold(sims, labels)

    preds  = (sims >= threshold).astype(int)
    result = binary_metrics(labels, preds)

    # AUC：若 labels 只有一类（如 AFQMC test 全为 0），roc_auc_score 会抛 ValueError
    try:
        result["auc"] = float(roc_auc_score(labels, sims))
    except ValueError:
        result["auc"] = float("nan")

    result.update({
        "similarities": all_sims,
        "labels":       all_labels,
        "threshold":    float(threshold),
    })
    return result


# ── CrossEncoder 评估（交互型：argmax 即预测） ────────────────────────────

# @torch.no_grad()
# def eval_crossencoder(model, loader, device) -> dict:
#     """
#     CrossEncoder 评估：与普通文本分类完全一致，取 argmax 得预测标签。

#     返回 dict：
#       logits   : list[list[float]]
#       labels   : list[int]
#       accuracy / f1 / f1_pos
#     """
#     model.eval()
#     all_logits, all_labels = [], []

#     for batch in loader:
#         logits = model(
#             batch["input_ids"].to(device),
#             batch["attention_mask"].to(device),
#             batch["token_type_ids"].to(device),
#         ).cpu()
#         all_logits.extend(logits.tolist())
#         all_labels.extend(batch["label"].tolist())

#     preds = np.argmax(all_logits, axis=1)
#     result = binary_metrics(all_labels, preds)
#     result.update({"logits": all_logits, "labels": all_labels})
#     return result
def eval_crossencoder(model, loader, device, default_threshold=0.5):
    model.eval()
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            
            # 1. 模型前向传播，返回 SequenceClassifierOutput 对象
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            
            # 2. 提取 logits (形状为 [batch_size, 1])
            logits = outputs.logits.squeeze(-1) 
            
            # 3. 转为概率值
            probs = torch.sigmoid(logits)
            
            # 4. 此时 probs 是一个 Tensor，可以安全地调用 .cpu().numpy()
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # 寻找最优阈值
    best_th = default_threshold
    best_f1_pos = 0.0
    for th in np.arange(0.1, 0.95, 0.05):
        preds = (all_probs >= th).astype(int)
        f1_p = f1_score(all_labels, preds, pos_label=1, zero_division=0)
        if f1_p > best_f1_pos:
            best_f1_pos = f1_p
            best_th = th

    # 使用最优阈值计算最终指标
    final_preds = (all_probs >= best_th).astype(int)
    acc = accuracy_score(all_labels, final_preds)
    f1_weighted = f1_score(all_labels, final_preds, average='weighted', zero_division=0)
    f1_pos = f1_score(all_labels, final_preds, pos_label=1, zero_division=0)
    
    return {
        "accuracy": acc,
        "f1": f1_weighted,
        "f1_pos": f1_pos,
        "best_threshold": best_th,
        "logits": all_probs,  # 返回的是 sigmoid 后的概率
        "labels": all_labels
    }


# ── 可视化：相似度分布（BiEncoder 专属） ──────────────────────────────────

def plot_similarity_distribution(sims, labels, threshold, save_path,
                                 title: str = "相似度分布"):
    """
    正/负样本的余弦相似度直方图 —— 一眼看出模型还差多少。

    教学价值：
      理想情况：正样本集中在 threshold 右侧、负样本集中在左侧，两个峰几乎不重叠。
      重叠区的面积越大，说明越多句子"长得像但意思不同"（或反过来），
      这部分就是 bad case 的主要来源，对应 eval/analyze_badcases.py 的分析。
    """
    import matplotlib
    matplotlib.use("Agg")            # 无界面后端：服务器/后台跑也不会报错
    import matplotlib.pyplot as plt
    from pathlib import Path

    sims   = np.array(sims)
    labels = np.array(labels)
    pos_sims = sims[labels == 1]
    neg_sims = sims[labels == 0]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(pos_sims, bins=50, alpha=0.6, label=f"正样本 (n={len(pos_sims)})",
            color="#2196F3", density=True)
    ax.hist(neg_sims, bins=50, alpha=0.6, label=f"负样本 (n={len(neg_sims)})",
            color="#F44336", density=True)
    ax.axvline(threshold, color="black", linestyle="--", linewidth=1.5,
               label=f"最优阈值 = {threshold:.2f}")
    ax.set_xlabel("余弦相似度")
    ax.set_ylabel("密度")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  图表已保存 → {save_path}")

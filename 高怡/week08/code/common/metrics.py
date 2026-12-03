"""
统一评估指标 - 成对判定（pairwise classification）任务

所有方法（BM25 / 编辑距离 / BiEncoder / CrossEncoder）共用这套指标。

核心指标：
    - Accuracy        : 整体准确率
    - F1_pos          : 正例（label=1）的 F1
    - F1_macro        : 各类 F1 简单平均
    - F1_weighted     : 按样本数加权的 F1
    - ECE             : Expected Calibration Error（置信度校准）
    - 最优阈值         : 在验证集上按 F1_pos 选出来的分类阈值

次要指标（一并计算但不作为主指标）：
    - Precision / Recall (pos)
    - AUC-ROC / AUC-PR
"""

from typing import List, Tuple, Optional, Dict, Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    precision_recall_curve,
    auc,
)


# ---------------------------------------------------------------------------
# 置信度校准：Expected Calibration Error (ECE)
# ---------------------------------------------------------------------------
def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    计算 ECE（分段等宽版本）。

    把预测置信度（y_prob）分成 n_bins 个区间，对每个 bin 比较
    "平均预测置信度" 和 "真实正例比例"，按样本量加权求和。

    Args:
        y_true: 真实标签 0/1
        y_prob: 模型给出的正类概率/置信度，应在 [0, 1]
        n_bins: 分箱数，默认 10

    Returns:
        ECE 值，越小越好；0 表示完美校准。
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)

    # 如果分数范围不是 [0,1]，先做 min-max 压到 [0,1]
    p_min, p_max = y_prob.min(), y_prob.max()
    if p_max - p_min < 1e-8:
        # 常数预测器：ECE 应等于 |置信度 - 正例率|，而不是 0
        # （否则“全判基率”的退化模型会得到虚假的完美校准）
        return float(abs(float(y_prob.mean()) - float(y_true.mean())))
    if not (0.0 - 1e-6 <= p_min and p_max <= 1.0 + 1e-6):
        y_prob = (y_prob - p_min) / (p_max - p_min)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = len(y_true)

    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)

        bin_count = mask.sum()
        if bin_count == 0:
            continue

        avg_conf = y_prob[mask].mean()
        frac_pos = y_true[mask].mean()
        ece += (bin_count / total) * abs(avg_conf - frac_pos)

    return float(ece)


# ---------------------------------------------------------------------------
# 阈值选择
# ---------------------------------------------------------------------------
def select_best_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    metric: str = "f1_pos",
) -> float:
    """
    在验证集上选择最优分类阈值。

    Args:
        y_true: 真实标签
        scores: 模型分数（越高越倾向正例）
        metric: 优化目标，目前支持 'f1_pos' | 'f1_macro' | 'f1_weighted'
    """
    # 用 PR 曲线的候选阈值
    precisions, recalls, thresholds_pr = precision_recall_curve(y_true, scores)

    best_thr = 0.5
    best_score = -1.0

    # 在候选阈值上搜索（排除边界，precision_recall_curve 比 thresholds 多一个端点）
    for thr in thresholds_pr:
        preds = (scores >= thr).astype(int)
        if metric == "f1_pos":
            s = f1_score(y_true, preds, average="binary", zero_division=0)
        elif metric == "f1_macro":
            s = f1_score(y_true, preds, average="macro", zero_division=0)
        elif metric == "f1_weighted":
            s = f1_score(y_true, preds, average="weighted", zero_division=0)
        else:
            raise ValueError(f"unknown metric: {metric}")

        if s > best_score:
            best_score = s
            best_thr = thr

    return float(best_thr)


# ---------------------------------------------------------------------------
# 概率标定（Platt scaling）：p = sigmoid(a * cosine + b)
# ---------------------------------------------------------------------------
def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def fit_platt(cosines: np.ndarray, y_true: np.ndarray) -> Tuple[float, float]:
    """在给定样本上拟合双参数 Platt 标定（等价于无正则逻辑回归的 MLE）。

    相比单参数温度 sigmoid(cos/T)，多出的偏置 b 能修正正例先验带来的系统性偏移，
    否则余弦恒为正时概率无法低于 0.5，ECE 会存在结构性下限。
    """
    from sklearn.linear_model import LogisticRegression

    cosines = np.asarray(cosines, dtype=float).reshape(-1, 1)
    y_true = np.asarray(y_true, dtype=int)
    lr = LogisticRegression(C=1e6, solver="liblinear", max_iter=2000)
    lr.fit(cosines, y_true)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def cross_fit_platt(
    cosines: List[float],
    y_true: List[int],
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """折外（out-of-fold）Platt 标定，避免“同一份数据既拟合又报告”的乐观偏差。

    每一折用其余折拟合 (a, b) 与分类阈值，再作用于留出折，拼接得到折外概率与预测。
    返回折外概率、折外预测、以及跨折中位数的 (a, b, 阈值)。
    """
    from sklearn.model_selection import StratifiedKFold

    cos = np.asarray(cosines, dtype=float)
    y = np.asarray(y_true, dtype=int)
    n = len(y)

    # 样本过少或单一类别时退化为全量拟合，避免折内只有一类导致拟合失败
    if n < n_splits * 2 or len(np.unique(y)) < 2:
        a, b = fit_platt(cos, y)
        probs = sigmoid(a * cos + b)
        thr = select_best_threshold(y, probs, metric="f1_pos")
        return {"probs": probs, "preds": (probs >= thr).astype(int),
                "a": a, "b": b, "threshold": float(thr)}

    oof_prob = np.zeros(n, dtype=float)
    oof_pred = np.zeros(n, dtype=int)
    a_list, b_list, thr_list = [], [], []

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr_idx, te_idx in skf.split(cos, y):
        a, b = fit_platt(cos[tr_idx], y[tr_idx])
        p_tr = sigmoid(a * cos[tr_idx] + b)
        thr = select_best_threshold(y[tr_idx], p_tr, metric="f1_pos")
        p_te = sigmoid(a * cos[te_idx] + b)
        oof_prob[te_idx] = p_te
        oof_pred[te_idx] = (p_te >= thr).astype(int)
        a_list.append(a)
        b_list.append(b)
        thr_list.append(thr)

    return {
        "probs": oof_prob,
        "preds": oof_pred,
        "a": float(np.median(a_list)),
        "b": float(np.median(b_list)),
        "threshold": float(np.median(thr_list)),
    }


# ---------------------------------------------------------------------------
# 主评估入口
# ---------------------------------------------------------------------------
def evaluate(
    y_true: List[int],
    scores: List[float],
    threshold: Optional[float] = None,
    threshold_search_metric: str = "f1_pos",
    verbose: bool = True,
    method_name: str = "",
) -> Dict[str, Any]:
    """
    统一评估入口。

    Args:
        y_true:      真实标签 0/1
        scores:      模型分数（越高越倾向正例，不一定是概率）
        threshold:    分类阈值；None 则在 scores 上自动搜索
        threshold_search_metric: 自动搜阈值时的优化目标
        verbose:      是否打印格式化报告
        method_name:  方法名（仅用于打印）

    Returns:
        指标 dict，key 见下方；可直接 json.dumps
    """
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)

    # --- 阈值 ---
    if threshold is None:
        threshold = select_best_threshold(y_true, scores, metric=threshold_search_metric)

    # --- 预测 ---
    y_pred = (scores >= threshold).astype(int)

    # --- 核心指标 ---
    acc = accuracy_score(y_true, y_pred)
    f1_pos = f1_score(y_true, y_pred, average="binary", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    # --- 次要指标 ---
    prec_pos = precision_score(y_true, y_pred, average="binary", zero_division=0)
    rec_pos = recall_score(y_true, y_pred, average="binary", zero_division=0)

    try:
        auc_roc = float(roc_auc_score(y_true, scores))
    except ValueError:
        auc_roc = float("nan")

    _p, _r, _ = precision_recall_curve(y_true, scores)
    auc_pr = float(auc(_r, _p))

    # --- 置信度校准 ---
    # ECE 需要 [0,1] 的置信度。不同方法的 score 量纲不同（概率 / logit / 相似度），
    # 这里不再统一做 sigmoid；expected_calibration_error 内部只在分数超出 [0,1]
    # 时做 min-max 归一化，已是概率的模型（BiEncoder / CrossEncoder）保持原值。
    ece = expected_calibration_error(y_true, scores)

    # --- 汇总 ---
    result: Dict[str, Any] = {
        # 核心
        "threshold": round(threshold, 6),
        "accuracy": round(float(acc), 6),
        "f1_pos": round(float(f1_pos), 6),
        "f1_macro": round(float(f1_macro), 6),
        "f1_weighted": round(float(f1_weighted), 6),
        "ece": round(float(ece), 6),
        # 次要
        "precision_pos": round(float(prec_pos), 6),
        "recall_pos": round(float(rec_pos), 6),
        "auc_roc": round(float(auc_roc), 6) if not np.isnan(auc_roc) else None,
        "auc_pr": round(float(auc_pr), 6),
        # 元信息
        "n_samples": int(len(y_true)),
        "pos_ratio": round(float(y_true.mean()), 6),
    }

    if verbose:
        _print_report(result, method_name)

    return result


# ---------------------------------------------------------------------------
# 打印格式化
# ---------------------------------------------------------------------------
def _print_report(result: Dict[str, Any], method_name: str = "") -> None:
    title = f" {method_name} " if method_name else ""
    header = f"=========={title}评估报告"
    # 自适应等号长度
    bar = "=" * max(len(header) + 2, 60)
    print()
    print(bar)
    print(f"  {header.ljust(len(bar) - 4)}")
    print(bar)
    print(f"  样本数          : {result['n_samples']}")
    print(f"  正例比例        : {result['pos_ratio']:.2%}")
    print(f"  最优阈值        : {result['threshold']:.4f}")
    print(bar)
    print(f"  [核心] Accuracy          : {result['accuracy']:.4f}")
    print(f"  [核心] F1 (正例)         : {result['f1_pos']:.4f}")
    print(f"  [核心] F1 (macro)        : {result['f1_macro']:.4f}")
    print(f"  [核心] F1 (weighted)     : {result['f1_weighted']:.4f}")
    print(f"  [核心] ECE  (校准误差)   : {result['ece']:.4f}")
    print(bar)
    print(f"  Precision (正例)         : {result['precision_pos']:.4f}")
    print(f"  Recall    (正例)         : {result['recall_pos']:.4f}")
    auc_roc_str = f"{result['auc_roc']:.4f}" if result['auc_roc'] is not None else "N/A"
    print(f"  AUC-ROC                  : {auc_roc_str}")
    print(f"  AUC-PR                   : {result['auc_pr']:.4f}")
    print(bar)
    print()


# ---------------------------------------------------------------------------
# 多个方法结果的对比表
# ---------------------------------------------------------------------------
def print_comparison(results: List[Dict[str, Any]], names: List[str]) -> None:
    """并排打印多个方法的关键指标对比"""
    assert len(results) == len(names)
    core_keys = ["accuracy", "f1_pos", "f1_macro", "f1_weighted", "ece"]
    header = f"  {'方法':<22}" + "".join(f"{k:>12}" for k in core_keys)
    bar = "-" * len(header)

    print()
    print("=" * len(header))
    print("  方法对比（核心指标）".ljust(len(header) - 2))
    print("=" * len(header))
    print(header)
    print(bar)
    for name, r in zip(names, results):
        row = f"  {name:<22}"
        for k in core_keys:
            row += f"{r[k]:>12.4f}"
        print(row)
    print("=" * len(header))
    print()

# -*- coding: utf-8 -*-
"""
阈值搜索 —— 把「连续打分」切成「0/1 判别」

为什么单独抽成一个模块（这是本项目最重要的口径之一）：
  BiEncoder 输出的是余弦相似度（-1~1）、BM25 输出的是相关性分数（0~几十）、
  编辑距离输出的是 0~1 相似度 —— 这些**都不是标签**。要想算 Accuracy / F1，
  必须先选一个切点（阈值）。同一个模型换一个切点，F1 能差好几个百分点，
  所以「阈值」本身就是一个必须被显式记录的超参，不能靠感觉拍一个 0.5。

本项目统一口径（所有方法都遵守）：
  1. **在 validation 集上**枚举候选阈值，取 weighted F1 最高的那个；
  2. 把选中的阈值**写进 checkpoint / 评测日志**，推理时直接读，
     杜绝「评估时搜一次、上线时再拍一次」的两套标准。

为什么用 weighted F1 而不是 Accuracy：
  AFQMC 正负比 31:69，Accuracy 会被占 69% 的多数类托高；weighted F1 至少考虑了类别权重。
  （但注意：weighted F1 仍然偏多类，少数类能力要看 F1(正例)，见 common/metrics.py 的说明。）
"""

import numpy as np
from sklearn.metrics import f1_score


def find_best_threshold(scores, labels, n_candidates: int = 101,
                        low: float = 0.0, high: float = 1.0) -> float:
    """
    在固定区间 [low, high] 上等距枚举阈值，返回 weighted F1 最高的那个。

    这是 BiEncoder 的默认做法：余弦相似度天然落在 -1~1，业务上我们只关心 0~1
    这一段（负相关在本任务里没有意义），所以枚举 0.0~1.0 共 101 个点（步长 0.01）。
    101 个点而不是 1000 个点：0.01 的精度已经远小于标注重叠带来的噪声，
    再细只会让曲线"抖"得更厉害，且更慢。

    参数：
      scores       : 每对句子的分数（list / np.ndarray）
      labels       : 真实标签（0/1）
      n_candidates : 候选阈值个数
      low, high    : 搜索区间

    返回：
      best_threshold : float
    """
    scores = np.asarray(scores)
    best_f1, best_thresh = -1.0, 0.5
    for t in np.linspace(low, high, n_candidates):
        preds = (scores >= t).astype(int)
        f1 = f1_score(labels, preds, average="weighted", zero_division=0)
        if f1 > best_f1:
            best_f1, best_thresh = f1, float(t)
    return best_thresh


def search_threshold(scores, labels, n_candidates: int = 101,
                     low: float | None = None, high: float | None = None,
                     return_f1: bool = False):
    """
    通用阈值搜索：**分数不在 0~1 区间时用这个**（BM25 就是典型）。

    做法：用实际得分的最小值/最大值当搜索区间（也可以用传入的 low/high 覆盖）。
    这样不管打分器的量纲是什么，都能在同一套流程里选出切点。

    参数：
      scores       : 打分器输出（越大越像正例）
      labels       : 真实标签
      n_candidates : 候选阈值个数
      low, high    : 手动指定搜索区间；None = 用 min/max(scores)
      return_f1    : True 时一并返回该阈值下的 weighted F1

    返回：
      阈值（float），或 (阈值, weighted_f1)
    """
    scores = np.asarray(scores, dtype=float)
    if len(scores) == 0:
        raise ValueError("scores 为空，无法搜索阈值")
    if low is None:
        low = float(np.min(scores))
    if high is None:
        high = float(np.max(scores))
    if high <= low:                       # 所有分数完全相同（如全 0）→ 退化为唯一候选
        high = low + 1e-6

    best_f1, best_thresh = -1.0, float(low)
    for t in np.linspace(low, high, n_candidates):
        preds = (scores >= t).astype(int)
        f1 = f1_score(labels, preds, average="weighted", zero_division=0)
        if f1 > best_f1:
            best_f1, best_thresh = f1, float(t)

    return (best_thresh, float(best_f1)) if return_f1 else best_thresh


if __name__ == "__main__":
    # 自检：构造一批"正例分数偏高"的假数据，确认搜到的阈值能把两类分开
    rng = np.random.default_rng(0)
    labels = np.array([1] * 100 + [0] * 200)
    scores = np.concatenate([rng.normal(0.75, 0.1, 100), rng.normal(0.35, 0.1, 200)])
    thr = find_best_threshold(scores, labels)
    preds = (scores >= thr).astype(int)
    acc = (preds == labels).mean()
    print(f"最优阈值={thr:.2f}  Acc={acc:.4f}")
    thr2, f1 = search_threshold(scores * 10 + 5, labels, return_f1=True)
    print(f"任意量纲（×10+5）下的阈值={thr2:.3f}  F1(w)={f1:.4f}")

"""
多方法效果对比脚本 — LCQMC 版

对比三种文本匹配方式在 LCQMC validation（或 test）集上的效果：
  1. BiEncoder + CosineEmbeddingLoss
  2. BiEncoder + TripletLoss
  3. CrossEncoder + CrossEntropyLoss

教学重点：
  1. 三种方式都用同样层数的 BERT、同样的训练轮数，控制变量对比 Loss 函数差异
  2. BiEncoder 需阈值搜索，CrossEncoder 直接 argmax——评估方式本身就是知识点
  3. 速度/精度权衡：CrossEncoder 精度最高但推理慢，BiEncoder 可向量化
  4. 输出对比图：正负样本相似度分布（BiEncoder × 2）+ 指标柱状图

使用方式：
  python compare_methods.py                              # 全量 validation
  python compare_methods.py --split test                 # 全量 test（LCQMC 的 test 有标签）
  python compare_methods.py --num_samples 500 --seed 42  # 固定 500 条子集

  --num_samples 的意义：SFT 只能跑几百条（生成式太慢），
  要和 BERT 做配对比较就必须把 BERT 也压到同一批样本上。
  同一个 seed + 同样的 num_samples，两边抽到的是同一批句子。

依赖：
  pip install torch transformers scikit-learn matplotlib
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from transformers import BertTokenizer

from dataset import PairDataset, CrossEncoderDataset
from evaluate import eval_biencoder, eval_crossencoder, plot_similarity_distribution
from model import build_biencoder, build_crossencoder

# ── 默认路径 ──────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent.parent
DATA_DIR   = ROOT.parent / "data" / "lcqmc"
BERT_PATH  = ROOT.parent.parent / "pretrain_models" / "bert-base-chinese"
CKPT_DIR   = ROOT / "outputs" / "checkpoints"
FIG_DIR    = ROOT / "outputs" / "figures"
LOG_DIR    = ROOT / "outputs" / "logs"

METHODS = [
    {
        "key":       "biencoder_cosine",
        "label":     "BiEncoder\n(CosineEmbeddingLoss)",
        "ckpt":      "biencoder_cosine_best.pt",
        "type":      "biencoder",
        "color":     "#2196F3",
    },
    {
        "key":       "biencoder_triplet",
        "label":     "BiEncoder\n(TripletLoss)",
        "ckpt":      "biencoder_triplet_best.pt",
        "type":      "biencoder",
        "color":     "#4CAF50",
    },
    {
        "key":       "crossencoder",
        "label":     "CrossEncoder\n(CrossEntropyLoss)",
        "ckpt":      "crossencoder_best.pt",
        "type":      "crossencoder",
        "color":     "#FF9800",
    },
]


# ── 加载并评估单个方法 ─────────────────────────────────────────────────────

def load_and_eval(method, tokenizer, device, split, batch_size,
                  num_samples=-1, seed=42, research_threshold=False):
    ckpt_path = CKPT_DIR / method["ckpt"]
    if not ckpt_path.exists():
        print(f"  [SKIP] checkpoint 不存在: {ckpt_path}")
        return None

    ckpt      = torch.load(ckpt_path, map_location=device, weights_only=False)
    saved     = ckpt.get("args", {})

    if method["type"] == "biencoder":
        model = build_biencoder(
            bert_path=str(BERT_PATH),
            pool=saved.get("pool", "mean"),
            num_hidden_layers=saved.get("num_hidden_layers"),
        ).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        data_path = DATA_DIR / f"{split}.jsonl"
        ds     = PairDataset(data_path, tokenizer, max_length=saved.get("max_length", 64))
        ds     = _maybe_subsample(ds, num_samples, seed)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        # 默认沿用 ckpt 里训练时搜好的阈值；评 test 时重搜 = 泄漏
        metrics = eval_biencoder(
            model, loader, device,
            find_threshold=research_threshold,
            threshold=ckpt.get("threshold", 0.5),
        )

    else:  # crossencoder
        model = build_crossencoder(
            bert_path=str(BERT_PATH),
            num_hidden_layers=saved.get("num_hidden_layers"),
        ).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        data_path = DATA_DIR / f"{split}.jsonl"
        ds     = CrossEncoderDataset(data_path, tokenizer,
                                     max_length=saved.get("max_length", 128))
        ds     = _maybe_subsample(ds, num_samples, seed)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        metrics = eval_crossencoder(model, loader, device)

    metrics["model"]  = model
    metrics["ckpt"]   = ckpt
    metrics["epoch"]  = ckpt.get("epoch")
    metrics["layers"] = saved.get("num_hidden_layers")
    return metrics


def _maybe_subsample(ds, num_samples, seed):
    """
    把数据集随机截到 num_samples 条（num_samples<=0 时原样返回）。

    用固定的 random.Random(seed) 而不是全局 random，
    这样调用顺序变化不会影响抽到的样本 —— 保证 BERT 和 SFT 抽到同一批。
    """
    if num_samples is None or num_samples <= 0 or num_samples >= len(ds.rows):
        return ds
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(ds.rows)), num_samples))
    ds.rows = [ds.rows[i] for i in idx]
    return ds


# ── 对比可视化 ────────────────────────────────────────────────────────────

def plot_comparison_bar(results, save_path, split="validation", n_samples=None):
    """
    准确率 / F1 对比柱状图

    标题里的层数/轮数从 checkpoint 里读，不写死 ——
    AFQMC 那版把 "1 epoch" 写死在标题里，后来改成 3 epoch 训练，
    图和标题就对不上了（图上是 3 epoch 的数字，标题还写着 1 epoch）。
    """
    names    = [f"{m['label']}\n{m['epoch']} epoch" if m.get("epoch") else m["label"]
                for m in results]
    accs     = [m["accuracy"] for m in results]
    f1s      = [m["f1"]       for m in results]
    colors   = [m["color"]    for m in results]

    x = np.arange(len(names))
    w = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - w/2, accs, w, label="Accuracy", color=colors, alpha=0.85)
    bars2 = ax.bar(x + w/2, f1s,  w, label="F1 (weighted)", color=colors, alpha=0.5,
                   hatch="//", edgecolor="white")

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.5)
    # 从 0 起会把 0.6~0.9 的差异压扁，所以下限给到 0.5
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Score")
    layers = results[0].get("layers") or "4"
    scope  = f"{n_samples} samples" if n_samples else "full split"
    ax.set_title(f"Method Comparison on LCQMC {split} "
                 f"({layers}-layer BERT, {scope})", fontsize=11)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  图表已保存 → {save_path}")


def plot_sim_distributions(biencoder_results, save_path):
    """所有 BiEncoder 方法的相似度分布叠放对比"""
    n = len(biencoder_results)
    if n == 0:
        return
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 4), sharey=False)
    if n == 1:
        axes = [axes]

    for ax, m in zip(axes, biencoder_results):
        sims   = np.array(m["similarities"])
        labels = np.array(m["labels"])
        ax.hist(sims[labels==1], bins=40, alpha=0.6, label="positive", color="#2196F3", density=True)
        ax.hist(sims[labels==0], bins=40, alpha=0.6, label="negative", color="#F44336", density=True)
        ax.axvline(m["threshold"], color="black", linestyle="--",
                   label=f"threshold={m['threshold']:.2f}")
        ax.set_title(m["label"].replace("\n", " "))
        ax.set_xlabel("Cosine Similarity")
        ax.legend(fontsize=8)

    fig.suptitle("BiEncoder Similarity Distribution (positive vs negative)", y=1.01)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  图表已保存 → {save_path}")


# ── 主流程 ────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="三种文本匹配方法效果对比")
    parser.add_argument("--split",      default="validation", choices=["validation", "test"])
    parser.add_argument("--batch_size", default=64, type=int)
    parser.add_argument("--num_samples", default=-1, type=int,
                        help="只评估随机 N 条（-1 = 全量）；要和 SFT 配对比较时用")
    parser.add_argument("--seed",       default=42, type=int,
                        help="子集抽样种子，必须和 evaluate_sft.py 的 --seed 一致")
    parser.add_argument("--research_threshold", action="store_true",
                        help="在当前评估集上重搜 BiEncoder 阈值（默认沿用 ckpt 里的）")
    return parser.parse_args()


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}  评估集: {args.split}")

    tokenizer = BertTokenizer.from_pretrained(str(BERT_PATH))
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # ── 逐方法评估 ────────────────────────────────────────────────────────
    all_results = []
    for m in METHODS:
        print(f"\n{'='*55}")
        print(f"加载 {m['key']} ...")
        metrics = load_and_eval(m, tokenizer, device, args.split, args.batch_size,
                                num_samples=args.num_samples, seed=args.seed,
                                research_threshold=args.research_threshold)
        if metrics is None:
            continue
        metrics.update({"label": m["label"], "color": m["color"], "key": m["key"],
                        "type": m["type"]})
        all_results.append(metrics)

    if not all_results:
        print("没有可用的 checkpoint，请先运行训练脚本。")
        return

    # ── 控制台对比表 ──────────────────────────────────────────────────────
    print(f"\n{'='*72}")
    print(f"{'方法':<26} {'epoch':>6} {'Accuracy':>9} {'F1(weighted)':>13} {'额外信息':>14}")
    print(f"{'-'*72}")
    for m in all_results:
        extra = (f"threshold={m['threshold']:.2f}"
                 if m["type"] == "biencoder" else "argmax")
        print(f"  {m['key']:<24} {str(m.get('epoch','?')):>6} {m['accuracy']:>9.4f} "
              f"{m['f1']:>13.4f} {extra:>14}")

    print(f"\n{'─'*65}")
    print("结论速览：")
    best_acc = max(all_results, key=lambda x: x["accuracy"])
    best_f1  = max(all_results, key=lambda x: x["f1"])
    print(f"  最高 Accuracy : {best_acc['key']} ({best_acc['accuracy']:.4f})")
    print(f"  最高 F1       : {best_f1['key']}  ({best_f1['f1']:.4f})")

    # 列出不同 Loss 的 BiEncoder 对比
    bi_results = [m for m in all_results if m["type"] == "biencoder"]
    if len(bi_results) == 2:
        a, b = bi_results
        delta_acc = b["accuracy"] - a["accuracy"]
        delta_f1  = b["f1"] - a["f1"]
        print(f"\n  Cosine vs Triplet (Δ):")
        print(f"    Accuracy: {delta_acc:+.4f}  F1: {delta_f1:+.4f}")
        if abs(delta_f1) < 0.01:
            print("    → 两种 Loss 差距不大（不到 1 个点，在噪声量级内）")
        elif delta_f1 > 0:
            print("    → TripletLoss 更优，三元组对语义距离的约束更精确")
        else:
            print("    → CosineEmbeddingLoss 更优，直接对标签优化更稳定")

    # ── 保存对比日志 ──────────────────────────────────────────────────────
    SKIP_KEYS = {"model", "similarities", "labels", "logits", "ckpt"}

    def _to_py(v):
        if hasattr(v, "item"):  # numpy scalar / torch scalar
            return v.item()
        return v

    log = [{k: _to_py(v) for k, v in m.items() if k not in SKIP_KEYS}
           for m in all_results]
    # 文件名带 split 后缀：否则先跑 validation 再跑 test 会把前一份结果覆盖掉
    # （week08 第一次跑就踩了这个坑，test 的 json 把 validation 的盖了）
    suffix = "" if args.split == "validation" else f"_{args.split}"
    log_path = LOG_DIR / f"method_comparison{suffix}.json"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
    print(f"\n对比日志 → {log_path}")

    # ── 可视化 ────────────────────────────────────────────────────────────
    n_used = args.num_samples if 0 < args.num_samples < 10**9 else None
    plot_comparison_bar(all_results, FIG_DIR / f"method_comparison_bar{suffix}.png",
                        split=args.split, n_samples=n_used)

    bi_with_sim = [m for m in all_results if m["type"] == "biencoder" and "similarities" in m]
    if bi_with_sim:
        plot_sim_distributions(bi_with_sim,
                               FIG_DIR / f"biencoder_sim_distributions{suffix}.png")


if __name__ == "__main__":
    main()

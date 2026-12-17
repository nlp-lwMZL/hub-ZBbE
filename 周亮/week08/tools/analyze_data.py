# -*- coding: utf-8 -*-
"""BQ 语料数据分析 —— 四张图，全部落到 outputs/figures/。

分析内容：
  1. label_distribution.png          三个 split 的标签分布
  2. char_length_distribution.png    train 单句字符长度（按正负例分色）
  3. token_length_distribution.png   train 单句 BERT token 数（不含 [CLS]/[SEP]）
  4. length_diff_distribution.png    train 句对长度差 |len(s1)-len(s2)|（length bias 检测）

口径说明：
  * 标签分布看全部三个 split；其余三张图看 train（评估集不参与数据观察的口径统一）。
  * token 数用本地 bert-base-chinese 的分词器，与后续 BERT 实验的 max_length 选择直接对应。
  * 图片用 Agg 后端，无需显示器；中文字体自动探测，找不到就退回默认字体。

运行：
  /opt/miniconda3/envs/py312-tc/bin/python tools/analyze_data.py
  /opt/miniconda3/envs/py312-tc/bin/python tools/analyze_data.py --data_dir ../data/bq_corpus --output_dir ../outputs/figures
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "bq_corpus"
OUTPUT_DIR = ROOT / "outputs" / "figures"
TOKENIZER_PATH = ROOT.parents[1] / "models" / "bert-base-chinese"
SPLITS = (
    ("train", "train_sample_10k.jsonl"),
    ("validation", "validation.jsonl"),
    ("test", "test.jsonl"),
)
COLORS = {"pos": "#2196F3", "neg": "#F44336"}


# ── 中文字体 ──────────────────────────────────────────────────────────────
def setup_chinese_font():
    keywords = ("pingfang", "heyiti", "heiti", "simhei", "msyh", "simsun",
                "notosanscjk", "noto sans cjk", "sourcehan", "wenquanyi", "arial unicode")
    candidates = [p for p in fm.findSystemFonts()
                  if any(k in Path(p).name.lower().replace(" ", "") for k in
                         [kw.replace(" ", "") for kw in keywords])]
    if candidates:
        font_path = sorted(candidates)[0]
        fm.fontManager.addfont(font_path)
        name = fm.FontProperties(fname=font_path).get_name()
        plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
        print(f"中文字体: {name} ({font_path})")
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        print("未找到中文字体，图中中文可能显示为方块（数据不受影响）")
    plt.rcParams["axes.unicode_minus"] = False


def load_jsonl(path):
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def save(fig, output_dir, filename):
    path = output_dir / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [图] {path}")


# ── 图 1：标签分布 ────────────────────────────────────────────────────────
def plot_label_distribution(splits_data, output_dir):
    fig, axes = plt.subplots(1, len(splits_data), figsize=(11, 4))
    if len(splits_data) == 1:
        axes = [axes]
    for ax, (name, rows) in zip(axes, splits_data.items()):
        cnt = Counter(r["label"] for r in rows)
        counts = [cnt.get(0, 0), cnt.get(1, 0)]
        bars = ax.bar(["不相似 (0)", "相似 (1)"], counts,
                      color=[COLORS["neg"], COLORS["pos"]], width=0.5)
        for bar, c in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{c:,}\n({c / len(rows) * 100:.1f}%)",
                    ha="center", va="bottom", fontsize=9)
        ax.set_title(f"{name}（{len(rows):,} 对）")
        ax.set_ylabel("数量")
        ax.set_ylim(0, max(counts) * 1.18)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("BQ 语料：标签分布（三个 split）", fontsize=13, y=1.02)
    fig.tight_layout()
    save(fig, output_dir, "label_distribution.png")


# ── 图 2：句子字符长度分布 ────────────────────────────────────────────────
def plot_char_length(rows, output_dir):
    def lens(label):
        return [len(r[k]) for r in rows if r["label"] == label
                for k in ("sentence1", "sentence2")]

    pos, neg = lens(1), lens(0)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bins = np.linspace(0, max(max(pos), max(neg)) + 1, 45)
    ax.hist(pos, bins=bins, alpha=0.55, density=True,
            label=f"正样本 (n={len(pos):,}, 均值={np.mean(pos):.1f})", color=COLORS["pos"])
    ax.hist(neg, bins=bins, alpha=0.55, density=True,
            label=f"负样本 (n={len(neg):,}, 均值={np.mean(neg):.1f})", color=COLORS["neg"])
    ax.axvline(np.median(pos + neg), color="black", linestyle="--", linewidth=1.2,
               label=f"中位数={np.median(pos + neg):.0f}")
    ax.set_xlabel("单句字符长度")
    ax.set_ylabel("密度")
    ax.set_title("单句字符长度分布（train，按标签分色）")
    ax.legend(fontsize=9)
    fig.tight_layout()
    save(fig, output_dir, "char_length_distribution.png")

    all_lens = np.array(pos + neg)
    print("  字符长度: 均值 %.1f / 中位数 %.0f / P95 %.0f / 最长 %d" %
          (all_lens.mean(), np.median(all_lens), np.percentile(all_lens, 95), all_lens.max()))
    for n in (32, 64, 128):
        print(f"    截断长度 {n:3d} 覆盖率: {(all_lens <= n).mean() * 100:.1f}%")


# ── 图 3：Token 长度分布（BERT tokenizer）────────────────────────────────
def plot_token_length(rows, tokenizer_path, output_dir):
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(tokenizer_path), use_fast=True)
    except Exception as exc:
        raise SystemExit(
            f"无法加载本地分词器 {tokenizer_path}: {exc}\n"
            "请用 --tokenizer_path 指定 bert-base-chinese 目录，或安装 transformers"
        ) from exc

    texts = [r[k] for r in rows for k in ("sentence1", "sentence2")]
    ids = tok(texts, add_special_tokens=False)["input_ids"]
    token_lens = np.array([len(x) for x in ids])  # 不含 [CLS]/[SEP]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(token_lens, bins=40, color="#4CAF50", alpha=0.85, density=True)
    ax.axvline(token_lens.mean(), color="red", linestyle="-",
               label=f"均值={token_lens.mean():.1f}")
    ax.axvline(np.percentile(token_lens, 95), color="orange", linestyle="--",
               label=f"P95={np.percentile(token_lens, 95):.0f}")
    ax.set_xlabel("单句 Token 数（BERT，不含特殊符）")
    ax.set_ylabel("密度")
    ax.set_title("单句 Token 数分布（train）")
    ax.legend()
    fig.tight_layout()
    save(fig, output_dir, "token_length_distribution.png")
    print("  Token 长度: 均值 %.1f / 中位数 %.0f / P95 %.0f / 最长 %d" %
          (token_lens.mean(), np.median(token_lens),
           np.percentile(token_lens, 95), token_lens.max()))
    for n in (32, 64, 128):
        print(f"    max_length={n:3d} 覆盖率: {(token_lens <= n).mean() * 100:.1f}%")


# ── 图 4：正负样本长度差 ──────────────────────────────────────────────────
def plot_length_diff(rows, output_dir):
    pos = [abs(len(r["sentence1"]) - len(r["sentence2"])) for r in rows if r["label"] == 1]
    neg = [abs(len(r["sentence1"]) - len(r["sentence2"])) for r in rows if r["label"] == 0]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bins = np.linspace(0, max(max(pos), max(neg)) + 1, 35)
    ax.hist(pos, bins=bins, alpha=0.55, density=True,
            label=f"正样本 均值={np.mean(pos):.1f} / 中位数={np.median(pos):.0f}",
            color=COLORS["pos"])
    ax.hist(neg, bins=bins, alpha=0.55, density=True,
            label=f"负样本 均值={np.mean(neg):.1f} / 中位数={np.median(neg):.0f}",
            color=COLORS["neg"])
    ax.set_xlabel("|len(sentence1) - len(sentence2)|（字符数）")
    ax.set_ylabel("密度")
    ax.set_title("正/负样本句对长度差分布（length bias 检测，train）")
    ax.legend(fontsize=9)
    fig.tight_layout()
    save(fig, output_dir, "length_diff_distribution.png")
    print(f"  长度差: 正样本均值={np.mean(pos):.1f} 中位数={np.median(pos):.0f} | "
          f"负样本均值={np.mean(neg):.1f} 中位数={np.median(neg):.0f}")
    if np.mean(pos) < np.mean(neg) * 0.7:
        print("  ⚠️ 正样本长度差明显更小，存在 length bias 风险")
    else:
        print("  ✓ 正/负样本长度差接近，无明显 length bias")


def parse_args():
    p = argparse.ArgumentParser(description="BQ 语料数据分析（四张图）")
    p.add_argument("--data_dir", default=str(DATA_DIR))
    p.add_argument("--output_dir", default=str(OUTPUT_DIR))
    p.add_argument("--tokenizer_path", default=str(TOKENIZER_PATH))
    return p.parse_args()


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    setup_chinese_font()
    data = {name: load_jsonl(data_dir / filename) for name, filename in SPLITS}
    for name, rows in data.items():
        cnt = Counter(r["label"] for r in rows)
        print(f"[{name}] {len(rows):,} 对 | 正例 {cnt.get(1, 0):,} "
              f"({cnt.get(1, 0) / len(rows) * 100:.1f}%) | 负例 {cnt.get(0, 0):,}")

    print("\n生成图表 →", output_dir)
    plot_label_distribution(data, output_dir)
    print("\n[字符长度]")
    plot_char_length(data["train"], output_dir)
    print("\n[Token 长度]")
    plot_token_length(data["train"], Path(args.tokenizer_path), output_dir)
    print("\n[长度差]")
    plot_length_diff(data["train"], output_dir)
    print("\n完成：4 张图已写入", output_dir)


if __name__ == "__main__":
    main()

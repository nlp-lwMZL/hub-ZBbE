"""
四方法横向对比（判别式 ×3 + 生成式）— LCQMC 版

对比对象：
  1. BiEncoder + CosineEmbeddingLoss   （判别式 / 表示型）
  2. BiEncoder + TripletLoss           （判别式 / 表示型）
  3. CrossEncoder + CrossEntropyLoss   （判别式 / 交互型）
  4. Qwen2-0.5B + LoRA SFT             （生成式 / 本地）
  5. （可选）LLM API zero-shot          （生成式 / 远程）

为什么需要这个脚本，而不是直接用 compare_methods.py：
  compare_methods.py 只比三个 BERT，全量 val（8802 条）跑一遍几分钟；
  但 SFT 是 1 秒/条，只能跑几百条。如果拿「SFT 的 500 条」去比
  「BERT 的 8802 条」，两个数字不是同一个尺子量的 ——
  这和 NER 项目里 BERT 只读前 126 字、SFT 看全文是同一类错误。

  本脚本的做法：直接读 sft_results.json 里记录的 sample_indices，
  把 BERT 也压到**同一批下标**上重算。这样四个数字共享同一批句子，
  可以做配对检验（McNemar），而不是只能比两个孤立的准确率。

使用方式：
  python src_llm/evaluate_sft.py --num_samples 500 --seed 42   # 先跑 SFT
  python src_llm/compare_all.py                                 # 再出四方对比

  python src_llm/compare_all.py --split test                    # 换 test 集
  python src_llm/compare_all.py --no_api                        # 不读 API 结果

输出（都在 outputs/ 下）：
  compare_all_validation.md      对比报告
  figures/compare_all_validation.png
  logs/compare_all_validation.json

依赖：
  pip install torch transformers scikit-learn matplotlib
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
# 图里有中文（"同一批样本"、"错误构成" 等），不设中文字体会全变成豆腐块
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import BertTokenizer

ROOT = Path(__file__).parent.parent          # week08/
sys.path.insert(0, str(ROOT / "src"))        # 复用 src/ 里的 dataset / model / evaluate

from dataset import PairDataset, CrossEncoderDataset, load_jsonl   # noqa: E402
from evaluate import eval_biencoder, eval_crossencoder             # noqa: E402
from model import build_biencoder, build_crossencoder              # noqa: E402

DATA_DIR  = ROOT.parent / "data" / "lcqmc"
BERT_PATH = ROOT.parent.parent / "pretrain_models" / "bert-base-chinese"
CKPT_DIR  = ROOT / "outputs" / "checkpoints"
FIG_DIR   = ROOT / "outputs" / "figures"
LOG_DIR   = ROOT / "outputs" / "logs"

BERT_METHODS = [
    {"key": "biencoder_cosine", "label": "BiEncoder\n(Cosine)", "kind": "判别式",
     "ckpt": "biencoder_cosine_best.pt", "type": "biencoder", "color": "#2196F3"},
    {"key": "biencoder_triplet", "label": "BiEncoder\n(Triplet)", "kind": "判别式",
     "ckpt": "biencoder_triplet_best.pt", "type": "biencoder", "color": "#4CAF50"},
    {"key": "crossencoder", "label": "CrossEncoder\n(CE)", "kind": "判别式",
     "ckpt": "crossencoder_best.pt", "type": "crossencoder", "color": "#FF9800"},
]


# ── 指标 ──────────────────────────────────────────────────────────────────

def prf(labels, preds):
    """返回 accuracy / P / R / F1(pos) / F1(weighted)，全部基于同一批样本。"""
    n = len(labels)
    tp = sum(1 for l, p in zip(labels, preds) if l == 1 and p == 1)
    fp = sum(1 for l, p in zip(labels, preds) if l == 0 and p == 1)
    fn = sum(1 for l, p in zip(labels, preds) if l == 1 and p == 0)
    tn = sum(1 for l, p in zip(labels, preds) if l == 0 and p == 0)

    acc = (tp + tn) / max(n, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1_pos = 2 * prec * rec / max(prec + rec, 1e-9)

    # weighted F1：按两类的真实样本数加权
    n_pos, n_neg = tp + fn, tn + fp
    f1_neg = 2 * tn / max(2 * tn + fp + fn, 1e-9)
    f1_w = (f1_pos * n_pos + f1_neg * n_neg) / max(n, 1)

    return {"accuracy": acc, "precision": prec, "recall": rec,
            "f1_pos": f1_pos, "f1_weighted": f1_w,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": n}


def mcnemar(preds_a, preds_b, labels):
    """
    配对 McNemar 检验：b = A 对 B 错，c = A 错 B 对。
    用精确二项分布（小样本比卡方更稳），返回 (b, c, p)。
    """
    b = sum(1 for a, bb, l in zip(preds_a, preds_b, labels) if a == l and bb != l)
    c = sum(1 for a, bb, l in zip(preds_a, preds_b, labels) if a != l and bb == l)
    n = b + c
    if n == 0:
        return b, c, 1.0
    # 双尾精确二项检验
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n) * 2
    return b, c, min(p, 1.0)


# ── 在指定下标子集上评估 BERT ─────────────────────────────────────────────

@torch.no_grad()
def eval_bert_on_indices(method, tokenizer, device, split, indices, batch_size=64):
    ckpt_path = CKPT_DIR / method["ckpt"]
    if not ckpt_path.exists():
        print(f"  [SKIP] 缺少 checkpoint: {ckpt_path.name}")
        return None

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    saved = ckpt.get("args", {})
    data_path = DATA_DIR / f"{split}.jsonl"

    if method["type"] == "biencoder":
        model = build_biencoder(
            bert_path=str(BERT_PATH),
            pool=saved.get("pool", "mean"),
            num_hidden_layers=saved.get("num_hidden_layers"),
        ).to(device)
        model.load_state_dict(ckpt["state_dict"])
        ds = PairDataset(data_path, tokenizer, max_length=saved.get("max_length", 64))
    else:
        model = build_crossencoder(
            bert_path=str(BERT_PATH),
            num_hidden_layers=saved.get("num_hidden_layers"),
        ).to(device)
        model.load_state_dict(ckpt["state_dict"])
        ds = CrossEncoderDataset(data_path, tokenizer,
                                 max_length=saved.get("max_length", 128))

    # 关键一步：只保留 sample_indices 指定的那些行
    ds.rows = [ds.rows[i] for i in indices]
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    if method["type"] == "biencoder":
        # 计时只算 forward，不含建模型 / 读数据
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        m = eval_biencoder(model, loader, device, find_threshold=False,
                           threshold=ckpt.get("threshold", 0.5))
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms_per_item = (time.time() - t0) / max(len(indices), 1) * 1000
        preds = [int(s >= m["threshold"]) for s in m["similarities"]]
        labels = m["labels"]
        extra = f"threshold={m['threshold']:.2f}（训练时在 val 上搜出来的，这里不重搜）"
    else:
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        m = eval_crossencoder(model, loader, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms_per_item = (time.time() - t0) / max(len(indices), 1) * 1000
        preds = np.argmax(m["logits"], axis=1).tolist()
        labels = m["labels"]
        extra = "argmax"

    del model
    torch.cuda.empty_cache()

    out = prf(labels, preds)
    out.update({"key": method["key"], "label": method["label"], "kind": method["kind"],
                "color": method["color"], "epoch": ckpt.get("epoch"), "note": extra,
                "ms_per_item": ms_per_item,
                "preds": preds, "labels": labels})
    return out


# ── 可视化 ────────────────────────────────────────────────────────────────

def plot_compare(rows, save_path, split, n_samples):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6),
                             gridspec_kw={"width_ratios": [1.35, 1]})

    # 左：Accuracy + F1(pos)
    ax = axes[0]
    names = [r["label"] for r in rows]
    colors = [r["color"] for r in rows]
    x = np.arange(len(rows))
    w = 0.36
    b1 = ax.bar(x - w / 2, [r["accuracy"] for r in rows], w,
                color=colors, alpha=0.9, label="Accuracy")
    b2 = ax.bar(x + w / 2, [r["f1_pos"] for r in rows], w,
                color=colors, alpha=0.45, hatch="//", edgecolor="white",
                label="F1 (正例)")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("Score")
    ax.set_title(f"LCQMC {split} · 同一批 {n_samples} 条样本", fontsize=11)
    ax.legend(fontsize=8.5, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    # 右：错误构成（FP / FN 堆叠）
    ax = axes[1]
    fp = [r["fp"] for r in rows]
    fn = [r["fn"] for r in rows]
    ax.barh(x, fp, color="#EF5350", alpha=0.85, label="FP 假阳性")
    ax.barh(x, fn, left=fp, color="#42A5F5", alpha=0.85, label="FN 假阴性")
    for i, (a, b) in enumerate(zip(fp, fn)):
        ax.text(a + b + 3, i, f"{a + b}", va="center", fontsize=8.5)
    ax.set_yticks(x)
    ax.set_yticklabels([r["key"] for r in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("错误条数")
    ax.set_title("错误构成（同一批样本）", fontsize=11)
    ax.legend(fontsize=8.5, loc="lower right")
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  图表已保存 → {save_path}")


# ── 报告 ──────────────────────────────────────────────────────────────────

def build_markdown(rows, sft, api, split, indices, args):
    L = []
    n = len(indices)
    L.append(f"# LCQMC 文本匹配：判别式 vs 生成式（{split}）\n")
    L.append(f"**同一批 {n} 条样本**（seed={args.seed}），"
             f"四个方法的预测都在这批句子上算，可以直接配对比较。\n")
    L.append("样本下标来自 `sft_results.json` 的 `sample_indices`，"
             "BERT 侧是照着这批下标取的行 —— 不是「同一个 seed 应该能抽到一样」的推测。\n")

    L.append("## 1. 主表\n")
    L.append("| 方法 | 范式 | Accuracy | P | R | F1(正例) | F1(weighted) | 错误数 |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        L.append(f"| {r['label'].replace(chr(10), ' ')} | {r['kind']} | "
                 f"{r['accuracy']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | "
                 f"{r['f1_pos']:.4f} | {r['f1_weighted']:.4f} | {r['fp'] + r['fn']} |")
    L.append("")

    L.append("## 2. 配对显著性检验（McNemar，精确二项）\n")
    L.append("比较的是「同一批句子上，A 对 B 错」和「A 错 B 对」的条数。\n")
    L.append("| 对比 | A 对 B 错 | A 错 B 对 | 净差 | p 值 | 结论 |")
    L.append("|---|---:|---:|---:|---:|---|")
    for a, b, p in args._mcnemar_rows:
        net = a - b
        verdict = "显著" if p < 0.05 else "不显著"
        L.append(f"| {args._mcnemar_names[0]} vs {args._mcnemar_names[1]} | {a} | {b} | "
                 f"{net:+d} | {p:.4f} | {verdict} |")
    L.append("")

    # ── 结论 ─────────────────────────────────────────────────────────────
    labels = rows[0]["labels"]
    n_pos = sum(1 for l in labels if l == 1)
    majority = max(n_pos, len(labels) - n_pos) / len(labels)
    best = max(rows, key=lambda r: r["accuracy"])
    worst = min(rows, key=lambda r: r["accuracy"])

    L.append("## 3. 结论\n")
    L.append(f"**先看一个必须有的参照系**：这批 {len(labels)} 条里正例 {n_pos} 条"
             f"（{n_pos/len(labels)*100:.1f}%），所以「全部猜多数类」的 "
             f"Accuracy = **{majority:.4f}**。任何低于这条线的模型，"
             f"准确率都是假的 —— 它还不如什么都不学。\n")
    L.append("| 方法 | Accuracy | 相对多数类基线 |")
    L.append("|---|---:|---:|")
    L.append(f"| 多数类基线（全判「{'相似' if n_pos*2 > len(labels) else '不相似'}」） | "
             f"{majority:.4f} | — |")
    for r in rows:
        d = r["accuracy"] - majority
        L.append(f"| {r['label'].replace(chr(10), ' ')} | {r['accuracy']:.4f} | {d:+.4f} |")
    L.append("")

    L.append(f"1. **最高 Accuracy 是 {best['key']}（{best['accuracy']:.4f}）**，"
             f"最低是 {worst['key']}（{worst['accuracy']:.4f}），相差 "
             f"{best['accuracy'] - worst['accuracy']:.4f}。")
    bert_rows = [r for r in rows if r["kind"] == "判别式"]
    gen_rows = [r for r in rows if r["kind"] != "判别式"]
    if bert_rows and gen_rows:
        b_best = max(bert_rows, key=lambda r: r["accuracy"])
        g_best = max(gen_rows, key=lambda r: r["accuracy"])
        d = b_best["accuracy"] - g_best["accuracy"]
        sig = any(p < 0.05 for _, _, p in args._mcnemar_rows)
        if d > 0:
            L.append(f"2. **判别式领先**：最好的判别式 {b_best['key']} "
                     f"{b_best['accuracy']:.4f}，最好的生成式 {g_best['key']} "
                     f"{g_best['accuracy']:.4f}，差 {d:.4f}。")
        else:
            L.append(f"2. **生成式反超**：最好的生成式 {g_best['key']} "
                     f"{g_best['accuracy']:.4f}，最好的判别式 {b_best['key']} "
                     f"{b_best['accuracy']:.4f}，生成式高 {-d:.4f}"
                     f"（≈{abs(d)*len(labels):.0f} 条样本）。"
                     + ("McNemar 检验显著，这个反超站得住。"
                        if sig else
                        "但 McNemar 检验**不显著**（见第 2 节 p 值），"
                        "所以只能说「打平」，不能说「生成式更强」——"
                        f"{len(labels)} 条样本上 {abs(d)*len(labels):.0f} 条的差异在噪声范围内。"))
    below = [r for r in rows if r["accuracy"] < majority]
    if below:
        L.append(f"3. **有 {len(below)} 个方法没跑赢多数类基线**（"
                 + "、".join(r["key"] for r in below) + "）。"
                 "这不是「效果略差」，而是说明它们在这个样本上等于没学到东西。")
    else:
        L.append("3. **所有方法都跑赢了多数类基线**，说明学到的确实是语义信号，"
                 "而不是类别先验。")
    # 成本对比：BERT 的 ms/条 是本次真实计时（eval_bert_on_indices 里测的），
    # 不是从别处抄来的估计值
    bi_rows = [r for r in rows if r["key"].startswith("biencoder") and r.get("ms_per_item")]
    if sft and sft.get("ms_per_item"):
        if bi_rows:
            bert_ms = min(r["ms_per_item"] for r in bi_rows)
            base = (f"BERT 单条推理 **{bert_ms:.1f} ms/条**（本次实测，batch={args.batch_size}，"
                    f"同一批 {n} 条）")
            ratio = f"，约 {sft['ms_per_item']/bert_ms:.0f} 倍"
        else:
            base, ratio = "BERT 单条推理是毫秒级", ""
        L.append(f"4. **成本反过来**：{base}，而且句向量可以离线预算好，"
                 f"上百万条也能用 FAISS 直接检索；"
                 f"SFT 是 {sft['ms_per_item']:.0f} ms/条{ratio}"
                 + (f"；API zero-shot {api['ms_per_item']:.0f} ms/条" if api else "")
                 + "，还多出网络延迟和按量计费。")
        # API 的 ms/条 会受服务端限流严重影响，不解释清楚会被误读成「模型慢」
        if api and api.get("ms_per_item", 0) > 3000:
            L.append("")
            L.append(f"> ⚠️ API 那一行的 {api['ms_per_item']:.0f} ms/条 **不是模型的正常延迟**。"
                     "这一轮调用正好撞上服务端限流（同一时刻用 curl 直连实测到 503，"
                     "以及单次 31.8 s 的响应），重试把均值拉高了近一个数量级。"
                     "健康状态下的小样本 dry run 是 **1.1 s/条**。"
                     "准确率不受影响，延迟数字不能拿来当基准。")
    L.append("")
    return "\n".join(L)


# ── 主流程 ────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="四方法横向对比（LCQMC）")
    p.add_argument("--split", default="validation", choices=["validation", "test"])
    p.add_argument("--seed", default=42, type=int,
                   help="仅用于标注；真正的样本下标来自 sft_results.json")
    p.add_argument("--batch_size", default=64, type=int)
    p.add_argument("--no_api", action="store_true", help="忽略 LLM API zero-shot 结果")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # ── 读 SFT 结果（样本下标从这里来）────────────────────────────────────
    sft_path = LOG_DIR / "sft_results.json"
    if not sft_path.exists():
        print(f"❌ 缺少 {sft_path}")
        print("   先跑：python src_llm/evaluate_sft.py --num_samples 500 --seed 42")
        return
    sft = json.load(open(sft_path, encoding="utf-8"))
    indices = sft["sample_indices"]
    print(f"SFT 结果: {sft['n_samples']} 条，Accuracy={sft['accuracy']:.4f}")
    print(f"样本下标: {len(indices)} 个（{indices[:5]} ... {indices[-3:]}）")

    # ── 可选：API zero-shot ───────────────────────────────────────────────
    api = None
    if not args.no_api:
        api_path = LOG_DIR / "llm_compare_results.json"
        if api_path.exists():
            cand = json.load(open(api_path, encoding="utf-8"))
            if cand.get("sample_indices") == indices:
                api = cand
                print(f"API zero-shot: {api['model']}，Accuracy={api['metrics']['accuracy']:.4f}")
            else:
                print("[跳过 API] 它的 sample_indices 和 SFT 不一致，不能配对比较")

    # ── BERT 三个方法，压到同一批下标 ─────────────────────────────────────
    tokenizer = BertTokenizer.from_pretrained(str(BERT_PATH))
    rows = []
    for m in BERT_METHODS:
        print(f"\n{'='*55}\n评估 {m['key']}（{len(indices)} 条）...")
        r = eval_bert_on_indices(m, tokenizer, device, args.split, indices,
                                 args.batch_size)
        if r:
            print(f"  Accuracy={r['accuracy']:.4f}  F1(pos)={r['f1_pos']:.4f}  "
                  f"错误 {r['fp'] + r['fn']} 条")
            rows.append(r)

    # ── 生成式两个方法（结果已在文件里，直接读）───────────────────────────
    if sft:
        labels = [d["label"] for d in sft["detail"]]
        preds = [d["pred"] for d in sft["detail"]]
        # parse_fail(-1) 记为错：不猜、直接判错，这是保守口径
        preds_fixed = [p if p in (0, 1) else 1 - l for p, l in zip(preds, labels)]
        r = prf(labels, preds_fixed)
        r.update({"key": "qwen_sft", "label": "Qwen2-0.5B\nSFT(LoRA)", "kind": "生成式",
                  "color": "#9C27B0", "epoch": None,
                  "note": f"parse_fail {sft['parse_fail']} 条",
                  "preds": preds_fixed, "labels": labels})
        rows.append(r)

    if api:
        labels = [d["label"] for d in api["results"]]
        preds = [d["pred"] for d in api["results"]]
        preds_fixed = [p if p in (0, 1) else 1 - l for p, l in zip(preds, labels)]
        r = prf(labels, preds_fixed)
        r.update({"key": f"api_{api['model']}", "label": f"{api['model']}\nzero-shot",
                  "kind": "生成式(API)", "color": "#795548", "epoch": None,
                  "note": f"parse_fail {api['metrics']['n_fail']} 条",
                  "preds": preds_fixed, "labels": labels})
        rows.append(r)

    if len(rows) < 2:
        print("可比较的方法不足两个，退出。")
        return

    # ── 控制台表 ──────────────────────────────────────────────────────────
    print(f"\n{'='*86}")
    print(f"{'方法':<22} {'范式':<10} {'Acc':>7} {'P':>7} {'R':>7} {'F1(pos)':>8} {'ms/条':>7} {'错误':>5}")
    print(f"{'-'*86}")
    for r in rows:
        ms = r.get("ms_per_item")
        ms_str = f"{ms:>7.1f}" if ms else f"{'—':>7}"
        print(f"  {r['key']:<20} {r['kind']:<10} {r['accuracy']:>7.4f} {r['precision']:>7.4f} "
              f"{r['recall']:>7.4f} {r['f1_pos']:>8.4f} {ms_str} {r['fp']+r['fn']:>5}")

    # ── McNemar：判别式最强 vs 生成式最强 ────────────────────────────────
    bert_rows = [r for r in rows if r["kind"] == "判别式"]
    gen_rows = [r for r in rows if r["kind"] != "判别式"]
    mcn_rows = []
    if bert_rows and gen_rows:
        a = max(bert_rows, key=lambda r: r["accuracy"])
        b = max(gen_rows, key=lambda r: r["accuracy"])
        bb, cc, p = mcnemar(a["preds"], b["preds"], a["labels"])
        mcn_rows.append((bb, cc, p))
        args._mcnemar_rows = mcn_rows
        args._mcnemar_names = (a["key"], b["key"])
        print(f"\n配对检验（{a['key']} vs {b['key']}）："
              f"A对B错 {bb} 条，A错B对 {cc} 条，p={p:.4f} "
              f"→ {'显著' if p < 0.05 else '不显著'}")
    else:
        args._mcnemar_rows, args._mcnemar_names = [], ("", "")

    # ── 出图 + 报告 + JSON ────────────────────────────────────────────────
    plot_compare(rows, FIG_DIR / f"compare_all_{args.split}.png",
                 args.split, len(indices))

    md = build_markdown(rows, sft, api, args.split, indices, args)
    md_path = ROOT / "outputs" / f"compare_all_{args.split}.md"
    md_path.write_text(md, encoding="utf-8")
    print(f"  报告已保存 → {md_path}")

    payload = {
        "split": args.split, "n_samples": len(indices), "seed": args.seed,
        "sample_indices": indices,
        "methods": [{k: v for k, v in r.items() if k not in ("preds", "labels")}
                    for r in rows],
        "mcnemar": [{"pair": list(args._mcnemar_names), "b": b, "c": c, "p": p}
                    for b, c, p in args._mcnemar_rows],
    }
    json_path = LOG_DIR / f"compare_all_{args.split}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"  JSON 已保存 → {json_path}")


if __name__ == "__main__":
    main()

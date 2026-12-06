# -*- coding: utf-8 -*-
"""
BiEncoder 评估入口（表示型文本匹配）—— 加载 checkpoint，在 val/test 上算 Acc / F1

它和 CrossEncoder 的评估方式**根本不同**（这是本项目的核心知识点之一）：
  BiEncoder 输出的是余弦相似度（连续值），要先用一个阈值切成 0/1 才能算 F1；
  CrossEncoder 输出 2 维 logits，argmax 直接就是标签。
  → 所以"两种范式"的差别不只在模型结构，还在**评估方式**与**推理成本**。

阈值口径（重要，别踩坑）：
  默认直接读 checkpoint 里存好的 threshold（训练时在 val 上搜出来的那个）。
  为什么不在评估时重新搜：**在评估集上搜阈值就是在偷看答案**，
  搜出来的 F1 会系统性偏高、不能拿去和别的方案比。
  想复现"搜阈值"的历史行为可以加 --search_threshold（脚本会同时打印两套数字）。

使用方式（在项目根目录下执行）：
  python biencoder/evaluate.py --ckpt outputs/checkpoints/biencoder_cosine_best.pt
  python biencoder/evaluate.py --ckpt outputs/checkpoints/biencoder_triplet_best.pt
  python biencoder/evaluate.py --ckpt outputs/checkpoints/biencoder_cosine_best.pt --search_threshold

产物：
  outputs/figures/biencoder_<split>_sim_dist.png  正/负样本相似度分布图
  outputs/logs/biencoder_<loss>_eval.json         评测结果（Acc / F1(w) / F1(pos) / 阈值 / AUC）
  outputs/logs/biencoder_<loss>_console.log       本次运行的屏幕输出

依赖：
  pip install torch transformers scikit-learn matplotlib
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader
from transformers import BertTokenizer

# ── 让 `import common` 能找到项目根 ───────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from common.data import PairDataset
from common.log_utils import EvalLogger
from common.metrics import eval_biencoder, plot_similarity_distribution
from common.model import build_biencoder
from common.model_paths import BERT_MODEL_DIR, resolve_model_path

# ── 默认路径 ──────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent.parent
DATA_DIR   = ROOT / "data" / "bq_corpus"
BERT_PATH  = resolve_model_path(BERT_MODEL_DIR)
CKPT_DIR   = ROOT / "outputs" / "checkpoints"
FIG_DIR    = ROOT / "outputs" / "figures"


def parse_args():
    parser = argparse.ArgumentParser(description="BiEncoder 评估（表示型文本匹配）")
    parser.add_argument("--ckpt",       required=True, type=str, help="checkpoint .pt 文件路径")
    parser.add_argument("--data_dir",   default=str(DATA_DIR), type=str)
    parser.add_argument("--bert_path",  default=str(BERT_PATH), type=str)
    parser.add_argument("--batch_size", default=64, type=int)
    parser.add_argument("--max_length", default=64, type=int, help="单句最大 token 数")
    parser.add_argument("--split",      default="validation", choices=["validation", "test"],
                        help="评估的数据集分割（AFQMC test 无正样本，建议用 validation）")
    parser.add_argument("--search_threshold", action="store_true",
                        help="在当前评估集上重新搜阈值（会偏乐观，仅用于复盘历史数字）")
    parser.add_argument("--tag",        default="", type=str,
                        help="日志名后缀，避免覆盖默认配置的评测日志")
    return parser.parse_args()


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    saved = ckpt.get("args", {})
    loss_name = saved.get("loss", Path(args.ckpt).stem)    # cosine / triplet
    method = f"biencoder_{loss_name}" + (f"_{args.tag}" if args.tag else "")

    # 评测日志：从这一行开始，print 会同时写进 <method>_console.log
    logger = EvalLogger(method=method, args=args, root=ROOT)

    print(f"设备: {device}")
    print(f"加载 checkpoint: {args.ckpt}")
    print(f"训练信息: {saved}")

    tokenizer = BertTokenizer.from_pretrained(args.bert_path)
    data_path = Path(args.data_dir) / f"{args.split}.jsonl"
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 模型结构参数从 checkpoint 的 args 里读 —— 不写死，否则换层数/池化后加载会 shape mismatch
    model = build_biencoder(
        bert_path=args.bert_path,
        pool=saved.get("pool", "mean"),
        num_hidden_layers=saved.get("num_hidden_layers"),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])

    ds     = PairDataset(data_path, tokenizer, args.max_length)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    saved_thr = float(ckpt.get("threshold", 0.5))
    find_thr  = bool(args.search_threshold)
    metrics = eval_biencoder(model, loader, device,
                             find_threshold=find_thr, threshold=saved_thr)

    print(f"\n{'='*58}")
    print(f"BiEncoder（{loss_name}）评估结果（{args.split}，{len(ds):,} 条）")
    print(f"  阈值          : {metrics['threshold']:.4f}"
          f"{'（本集重搜）' if find_thr else '（读自 checkpoint）'}")
    print(f"  Accuracy      : {metrics['accuracy']:.4f}")
    print(f"  F1 (weighted) : {metrics['f1']:.4f}")
    print(f"  F1 (正例)     : {metrics['f1_pos']:.4f}")
    print(f"  AUC           : {metrics['auc']:.4f}")

    # 如果只用了 ckpt 阈值，顺带把"在本集重搜"的阈值也打印出来做对照（只打印，不写进结果）
    if not find_thr:
        searched = eval_biencoder(model, loader, device, find_threshold=True)
        print(f"\n  [口径对照] 若在本集重搜阈值 {searched['threshold']:.2f}："
              f"Acc {searched['accuracy']:.4f} / F1(w) {searched['f1']:.4f}"
              f"（偏乐观，仅作参考，不要拿去做方案对比）")

    plot_similarity_distribution(
        metrics["similarities"], metrics["labels"], metrics["threshold"],
        save_path=FIG_DIR / f"biencoder_{args.split}_sim_dist.png",
        title=f"BiEncoder（{loss_name}）相似度分布（{args.split}）",
    )

    preds = (np.array(metrics["similarities"]) >= metrics["threshold"]).astype(int)
    print(f"\n{classification_report(metrics['labels'], preds, target_names=['不相似', '相似'])}")

    logger.finalize(
        metrics={
            "accuracy":     round(metrics["accuracy"], 6),
            "f1_weighted":  round(metrics["f1"], 6),
            "f1_pos":       round(metrics["f1_pos"], 6),
            "auc":          round(float(metrics["auc"]), 6),
            "threshold":    round(float(metrics["threshold"]), 4),
            "n_samples":    len(ds),
        },
        split=args.split,
        ckpt=str(Path(args.ckpt).resolve()),
        loss=loss_name,
        threshold_source=("searched_on_eval_set" if find_thr else "checkpoint"),
    )


if __name__ == "__main__":
    main()

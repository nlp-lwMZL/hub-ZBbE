"""
BiEncoder 评估入口（Qwen3-Embedding 骨干）
支持加载全量微调权重或 LoRA 微调权重。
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
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from common.data import PairDataset
from common.log_utils import EvalLogger
from common.metrics import eval_biencoder, plot_similarity_distribution
from common.model import build_biencoder
from common.model_paths import BERT_MODEL_DIR, resolve_model_path

ROOT       = Path(__file__).parent.parent
DATA_DIR   = ROOT / "data" / "afqmc"
BERT_PATH  = resolve_model_path(BERT_MODEL_DIR)
CKPT_DIR   = ROOT / "outputs" / "checkpoints"
FIG_DIR    = ROOT / "outputs" / "figures"


def parse_args():
    parser = argparse.ArgumentParser(description="BiEncoder 评估（Qwen3-Embedding 骨干）")
    parser.add_argument("--ckpt",       required=False, type=str)
    parser.add_argument("--data_dir",   default=str(DATA_DIR),  type=str)
    parser.add_argument("--bert_path",  default=str(BERT_PATH), type=str)
    parser.add_argument("--batch_size", default=64, type=int)
    parser.add_argument("--max_length", default=64, type=int)
    parser.add_argument("--split",      default="validation", choices=["validation", "test"])
    parser.add_argument("--search_threshold", action="store_true")
    parser.add_argument("--tag",        default="", type=str)
    return parser.parse_args()


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    saved = ckpt.get("args", {})
    loss_name = saved.get("loss", Path(args.ckpt).stem)
    method = f"biencoder_{loss_name}" + (f"_{args.tag}" if args.tag else "")

    logger = EvalLogger(method=method, args=args, root=ROOT)

    print(f"设备: {device}")
    print(f"加载 checkpoint: {args.ckpt}")
    
    # 是否使用 LoRA
    use_lora = ckpt.get("use_lora", False)
    if use_lora:
        print("检测到 LoRA 权重格式")

    tokenizer = AutoTokenizer.from_pretrained(args.bert_path, padding_side="left")
    data_path = Path(args.data_dir) / f"{args.split}.jsonl"
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 构建模型
    model = build_biencoder(
        bert_path=args.bert_path,
        num_hidden_layers=saved.get("num_hidden_layers"),
        use_lora=use_lora,
        lora_r=saved.get("lora_r", 16),
        lora_alpha=saved.get("lora_alpha", 32),
    ).to(device)
    
    # 加载权重
    if use_lora:
        from peft import set_peft_model_state_dict
        print("载入 LoRA adapter 权重...")
        set_peft_model_state_dict(model.encoder, ckpt["lora_state_dict"])
    else:
        print("载入全量微调权重...")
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
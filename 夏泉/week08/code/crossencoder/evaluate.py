import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from common.data import CrossEncoderDataset
from common.log_utils import EvalLogger
from common.metrics import eval_crossencoder

MODEL_NAME = "BAAI/bge-reranker-v2-m3"
ROOT      = Path(__file__).parent.parent
DATA_DIR  = ROOT / "data" / "afqmc"
CKPT_DIR  = ROOT / "outputs" / "checkpoints"


def parse_args():
    parser = argparse.ArgumentParser(description="BGE Reranker 评估")
    parser.add_argument("--load_ckpt",  action="store_true", help="是否加载 checkpoint")
    parser.add_argument("--ckpt",       required=False, type=str, help="checkpoint .pt 路径")
    parser.add_argument("--data_dir",   default=str(DATA_DIR), type=str)
    parser.add_argument("--batch_size", default=32,  type=int)
    parser.add_argument("--max_length", default=128, type=int)
    parser.add_argument("--split",      default="validation", choices=["validation", "test"])
    parser.add_argument("--tag",        default="", type=str)
    return parser.parse_args()


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    method = "bge_reranker" + (f"_{args.tag}" if args.tag else "")
    logger = EvalLogger(method=method, args=args, root=ROOT)

    print(f"设备: {device}")
    print(f"加载 checkpoint: {args.ckpt}")
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    data_path = Path(args.data_dir) / f"{args.split}.jsonl"

    # 加载模型与权重
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=1,
    ).to(device)
    if args.load_ckpt:
        ckpt  = torch.load(args.ckpt, map_location=device, weights_only=False)
        saved = ckpt.get("args", {})
        model.load_state_dict(ckpt["state_dict"])

    ds     = CrossEncoderDataset(data_path, tokenizer, max_length=args.max_length)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # 评估 (metrics 内部会自动寻找最优阈值)
    metrics = eval_crossencoder(model, loader, device)

    print(f"\n{'='*58}")
    print(f"BGE Reranker 评估结果（{args.split}，{len(ds):,} 条）")
    print(f"  决策方式      : Sigmoid 概率 >= {metrics['best_threshold']:.2f} (自动搜索最优)")
    print(f"  Accuracy      : {metrics['accuracy']:.4f}")
    print(f"  F1 (weighted) : {metrics['f1']:.4f}")
    print(f"  F1 (正例)     : {metrics['f1_pos']:.4f}")

    # 生成分类报告
    preds = (metrics["logits"] >= metrics['best_threshold']).astype(int)
    print(f"\n{classification_report(metrics['labels'], preds, target_names=['不相似', '相似'])}")

    logger.finalize(
        metrics={
            "accuracy":    round(metrics["accuracy"], 6),
            "f1_weighted": round(metrics["f1"], 6),
            "f1_pos":      round(metrics["f1_pos"], 6),
            "best_threshold": float(metrics['best_threshold']),
            "n_samples":   len(ds),
        },
        split=args.split,
        ckpt=str(Path(args.ckpt).resolve()),
        decision="sigmoid_threshold",
    )

if __name__ == "__main__":
    main()
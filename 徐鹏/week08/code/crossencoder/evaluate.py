# -*- coding: utf-8 -*-
"""
CrossEncoder 评估入口（交互型文本匹配）—— 加载 checkpoint，在 val/test 上算 Acc / F1

和 BiEncoder 的评估差在哪（教学对照点）：
  CrossEncoder 输出 2 维 logits，**argmax 直接就是预测标签**，不需要阈值搜索；
  代价是每对句子都要完整过一次 BERT，无法预计算向量 —— 所以它适合做 Reranker 精排，
  不适合做大规模召回（那个场景要用 biencoder/ 里的向量检索方式）。

指标口径：
  Acc / F1(weighted) / F1(正例) 三个一起报。AFQMC 正例只占 31%，
  只看 weighted F1 会把"多数类猜得准"误当成"相似句找得好"。

使用方式（在项目根目录下执行）：
  python crossencoder/evaluate.py --ckpt outputs/checkpoints/crossencoder_best.pt
  python crossencoder/evaluate.py --ckpt outputs/checkpoints/crossencoder_best.pt --split test

产物：
  outputs/logs/crossencoder_eval.json     评测结果
  outputs/logs/crossencoder_console.log   本次运行的屏幕输出

依赖：
  pip install torch transformers scikit-learn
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

from common.data import CrossEncoderDataset
from common.log_utils import EvalLogger
from common.metrics import eval_crossencoder
from common.model import build_crossencoder
from common.model_paths import BERT_MODEL_DIR, resolve_model_path

# ── 默认路径 ──────────────────────────────────────────────────────────────
ROOT      = Path(__file__).parent.parent
DATA_DIR  = ROOT / "data" / "bq_corpus"
BERT_PATH = resolve_model_path(BERT_MODEL_DIR)
CKPT_DIR  = ROOT / "outputs" / "checkpoints"


def parse_args():
    parser = argparse.ArgumentParser(description="CrossEncoder 评估（交互型文本匹配）")
    parser.add_argument("--ckpt",       required=True, type=str, help="checkpoint .pt 文件路径")
    parser.add_argument("--data_dir",   default=str(DATA_DIR), type=str)
    parser.add_argument("--bert_path",  default=str(BERT_PATH), type=str)
    parser.add_argument("--batch_size", default=64,  type=int)
    parser.add_argument("--max_length", default=128, type=int, help="句对拼接后的最大 token 数")
    parser.add_argument("--split",      default="validation", choices=["validation", "test"],
                        help="评估的数据集分割（AFQMC test 无正样本，建议用 validation）")
    parser.add_argument("--tag",        default="", type=str,
                        help="日志名后缀，避免覆盖默认配置的评测日志")
    return parser.parse_args()


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt  = torch.load(args.ckpt, map_location=device, weights_only=False)
    saved = ckpt.get("args", {})
    method = "crossencoder" + (f"_{args.tag}" if args.tag else "")

    logger = EvalLogger(method=method, args=args, root=ROOT)

    print(f"设备: {device}")
    print(f"加载 checkpoint: {args.ckpt}")
    print(f"训练信息: {saved}")

    tokenizer = BertTokenizer.from_pretrained(args.bert_path)
    data_path = Path(args.data_dir) / f"{args.split}.jsonl"

    # 层数从 checkpoint 读，保证结构一致（写死会在换了层数后 load_state_dict 报错）
    model = build_crossencoder(
        bert_path=args.bert_path,
        num_hidden_layers=saved.get("num_hidden_layers"),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])

    ds     = CrossEncoderDataset(data_path, tokenizer, max_length=args.max_length)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    metrics = eval_crossencoder(model, loader, device)

    print(f"\n{'='*58}")
    print(f"CrossEncoder 评估结果（{args.split}，{len(ds):,} 条）")
    print(f"  决策方式      : argmax（无需阈值）")
    print(f"  Accuracy      : {metrics['accuracy']:.4f}")
    print(f"  F1 (weighted) : {metrics['f1']:.4f}")
    print(f"  F1 (正例)     : {metrics['f1_pos']:.4f}")

    preds = np.argmax(metrics["logits"], axis=1)
    print(f"\n{classification_report(metrics['labels'], preds, target_names=['不相似', '相似'])}")

    logger.finalize(
        metrics={
            "accuracy":    round(metrics["accuracy"], 6),
            "f1_weighted": round(metrics["f1"], 6),
            "f1_pos":      round(metrics["f1_pos"], 6),
            "n_samples":   len(ds),
        },
        split=args.split,
        ckpt=str(Path(args.ckpt).resolve()),
        decision="argmax",
    )


if __name__ == "__main__":
    main()

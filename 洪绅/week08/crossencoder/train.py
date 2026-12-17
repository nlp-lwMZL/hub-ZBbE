"""在 BQ 银行问句上训练 CrossEncoder。"""

import sys
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import fit, parse_args, prepare_data
from common.data import CrossEncoderDataset
from common.metrics import eval_crossencoder
from common.model import CrossEncoder


def training_loss(model, batch, device):
    labels = batch["label"].to(device)
    # 分词器已拼好两句。分类头输出两个 logits，直接交给交叉熵。
    logits = model(**{key: batch[key].to(device)
                      for key in ("input_ids", "attention_mask", "token_type_ids")})
    return F.cross_entropy(logits, labels)


def evaluate(model, loader, device, threshold=None):
    metrics = eval_crossencoder(model, loader, device)
    return {key: metrics[key] for key in ("accuracy", "f1", "f1_pos")}


def main():
    args = parse_args("crossencoder")
    max_length = 64
    device, loaders = prepare_data(args, CrossEncoderDataset, max_length)
    model = CrossEncoder(args.base_model, num_hidden_layers=args.layers).to(device)
    # 分类头从随机权重开始，用比预训练骨干更大的学习率。
    groups = [{"params": model.bert.parameters()},
              {"params": model.classifier.parameters(), "lr": 1e-4}]
    optimizer = torch.optim.AdamW(groups, lr=2e-5, weight_decay=0.01)
    fit(args, "crossencoder", model, optimizer, loaders, device, max_length, training_loss, evaluate)


if __name__ == "__main__":
    main()

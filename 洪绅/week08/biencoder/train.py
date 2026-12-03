"""在 BQ 银行问句上训练 BiEncoder。"""

import sys
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import fit, parse_args, prepare_data
from common.data import PairDataset
from common.metrics import eval_biencoder
from common.model import BiEncoder


def training_loss(model, batch, device):
    labels = batch["label"].to(device)
    # 共享骨干独立编码两句。余弦损失要求正负标签分别为 +1 和 -1。
    def inputs(side):
        return {key: batch[f"{key}_{side}"].to(device)
                for key in ("input_ids", "attention_mask", "token_type_ids")}

    left, right = model(inputs("a"), inputs("b"))
    return F.cosine_embedding_loss(left, right, labels.float() * 2 - 1, margin=0.3)


def evaluate(model, loader, device, threshold=None):
    metrics = eval_biencoder(model, loader, device, find_threshold=threshold is None,
                             threshold=threshold)
    return {key: metrics[key] for key in ("accuracy", "f1", "f1_pos", "threshold")}


def main():
    args = parse_args("biencoder")
    max_length = 32
    device, loaders = prepare_data(args, PairDataset, max_length)
    model = BiEncoder(args.base_model, num_hidden_layers=args.layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    fit(args, "biencoder", model, optimizer, loaders, device, max_length, training_loss, evaluate)


if __name__ == "__main__":
    main()

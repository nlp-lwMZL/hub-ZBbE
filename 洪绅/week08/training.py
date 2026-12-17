"""在 BQ 银行问句上微调两种文本匹配模型，复用课件 code/common。"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader
from transformers import BertTokenizerFast, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parent
COURSE = ROOT.parents[1] / "00课件视频/第八周 匹配任务/week8-文本匹配/code"
COURSE = Path(os.environ.get("WEEK8_CODE", COURSE)).expanduser()
if not (COURSE / "common/model.py").is_file():
    raise SystemExit("请将 WEEK8_CODE 设置为课件 code 目录。")
sys.path.insert(0, str(COURSE))

from common.data import load_jsonl

BASE_MODEL = "hfl/chinese-roberta-wwm-ext"
SEED = 42


def make_loader(path, limit, dataset_type, tokenizer, max_length, batch_size, shuffle):
    rows = load_jsonl(path)
    # 在各自原始划分内分层抽样，两个模型使用完全相同的句对。
    if limit and limit < len(rows):
        rows, _ = train_test_split(
            rows, train_size=limit, stratify=[r["label"] for r in rows], random_state=SEED
        )
    dataset = dataset_type(path, tokenizer, max_length=max_length, rows=rows)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(SEED))


def parse_args(model):
    parser = argparse.ArgumentParser(description=f"在 BQ 问句对上训练 {model}")
    parser.add_argument("--base-model", default=BASE_MODEL, help="Hugging Face 模型名或本地目录")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--layers", type=int, default=2, help="从基模加载的前几层")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--full", action="store_true", help="使用课件 BQ 的全部三个划分")
    parser.add_argument("--output-dir", type=Path, default=ROOT / model / "outputs")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or not 1 <= args.layers <= 12:
        parser.error("epochs 和 batch-size 必须为正，layers 必须在 1 到 12 之间")

    return args


def prepare_data(args, dataset_type, max_length):
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and torch.backends.mps.is_available():
        device = "mps"
    tokenizer = BertTokenizerFast.from_pretrained(args.base_model)
    data_dir = COURSE / "data/bq_corpus"
    filenames = ("train_sample_10k.jsonl", "validation.jsonl", "test.jsonl")
    limits = (0, 0, 0) if args.full else (2048, 512, 1024)
    train, val, test = [
        make_loader(data_dir / name, limit, dataset_type, tokenizer, max_length,
                    args.batch_size, shuffle=i == 0)
        for i, (name, limit) in enumerate(zip(filenames, limits))
    ]
    return device, (train, val, test)


def fit(args, model_name, model, optimizer, loaders, device, max_length, training_loss, evaluate):
    train, val, test = loaders
    steps = len(train) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    sizes = {k: len(v.dataset) for k, v in zip(("train", "validation", "test"), (train, val, test))}
    config = {"model": model_name, "base_model": args.base_model, "dataset": "bq_corpus",
              "layers": args.layers, "max_length": max_length, "seed": SEED,
              "batch_size": args.batch_size, "epochs": args.epochs, "sizes": sizes}
    print(model_name, device, sizes, flush=True)
    best_f1 = -1
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0
        for batch in train:
            optimizer.zero_grad()
            loss = training_loss(model, batch, device)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item() * len(batch["label"])
        metrics = evaluate(model, val, device)
        row = {"epoch": epoch, "train_loss": total_loss / sizes["train"], "validation": metrics}
        history.append(row)
        print(row, flush=True)
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            torch.save({"weights": model.state_dict(), "config": config, "epoch": epoch,
                        "threshold": metrics.get("threshold")}, out / "best.pt")

    # 恢复验证集加权 F1 最优的权重和阈值，再在独立的测试集评估一次。
    checkpoint = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["weights"])
    scores = evaluate(model, test, device, checkpoint["threshold"])
    report = {**config, "device": device, "history": history,
              "best_epoch": checkpoint["epoch"], "test": scores}
    (out / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print("测试集", scores, flush=True)

import argparse
from datetime import datetime
import json
from pathlib import Path
import random
import sys
import unicodedata

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from models import BiEncoder


WEEK08 = Path(__file__).resolve().parent
COURSE_CODE = WEEK08.parents[1] / "courseware" / "week08" / "code"
sys.path.append(str(COURSE_CODE))

from common.data import load_jsonl
from common.metrics import binary_metrics
from common.threshold import find_best_threshold


DEFAULT_MODEL = "uer/chinese_roberta_L-4_H-256"


def pair_key(row):
    def normalize(text):
        return "".join(unicodedata.normalize("NFKC", text).casefold().split())

    return tuple(sorted((normalize(row["sentence1"]), normalize(row["sentence2"]))))


def load_splits(data_dir):
    splits = {
        "train": load_jsonl(data_dir / "train_sample_30k.jsonl"),
        "validation": load_jsonl(data_dir / "validation.jsonl"),
        "test": load_jsonl(data_dir / "test.jsonl"),
    }
    test_keys = {pair_key(row) for row in splits["test"]}
    validation_keys = {pair_key(row) for row in splits["validation"]}
    held_out_keys = test_keys | validation_keys
    splits["train"] = [row for row in splits["train"] if pair_key(row) not in held_out_keys]
    splits["validation"] = [row for row in splits["validation"] if pair_key(row) not in test_keys]
    return splits


def make_loader(rows, tokenizer, args, *, shuffle=False):
    def collate(batch):
        left = [row["sentence1"] for row in batch]
        right = [row["sentence2"] for row in batch]
        tokenizer_args = {
            "padding": "max_length",
            "truncation": True,
            "max_length": args.max_length,
            "return_tensors": "pt",
        }
        if args.model_type == "biencoder":
            inputs = tokenizer(left + right, **tokenizer_args)
        else:
            inputs = tokenizer(left, right, **tokenizer_args)
        labels = torch.tensor([row["label"] for row in batch], dtype=torch.long)
        return inputs, labels

    generator = torch.Generator().manual_seed(args.seed)
    return DataLoader(
        rows, batch_size=args.batch_size, shuffle=shuffle, generator=generator, collate_fn=collate,
    )


def train_epoch(model, model_type, loader, optimizer, scheduler, device):
    model.train()
    total_loss = torch.zeros((), device=device)
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        if model_type == "biencoder":
            left, right = model(**inputs)
            targets = labels.to(left.dtype) * 2 - 1
            loss = F.cosine_embedding_loss(left, right, targets, margin=0.3)
        else:
            loss = F.cross_entropy(model(**inputs).logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        total_loss += loss.detach() * len(labels)
    return total_loss.item() / len(loader.dataset)


@torch.inference_mode()
def evaluate(model, model_type, loader, device, threshold=None):
    model.eval()
    labels, scores = [], []
    for inputs, targets in loader:
        outputs = model(**inputs.to(device))
        if model_type == "biencoder":
            left, right = outputs
            batch_scores = F.cosine_similarity(left, right)
        else:
            batch_scores = outputs.logits.argmax(dim=-1)
        scores.extend(batch_scores.cpu().tolist())
        labels.extend(targets.tolist())

    if model_type == "crossencoder":
        return binary_metrics(labels, scores)
    if threshold is None:
        threshold = find_best_threshold(scores, labels, n_candidates=201, low=-1.0, high=1.0)
    predictions = np.asarray(scores) >= threshold
    return {**binary_metrics(labels, predictions), "threshold": threshold}


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description="微调 LCQMC 中文问句匹配模型")
    parser.add_argument("model_type", choices=("biencoder", "crossencoder"))
    parser.add_argument("--base-model", default=DEFAULT_MODEL, help="Hugging Face 模型 ID 或本地目录")
    parser.add_argument("--revision", help="Hugging Face 基模的版本或提交 ID")
    parser.add_argument("--data-dir", type=Path, default=COURSE_CODE / "data" / "lcqmc")
    parser.add_argument("--output-dir", type=Path, default=WEEK08 / "outputs", help="存放各次运行的目录")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=48)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-limit", type=int, default=0, help="训练抽样上限，0 为使用全部")
    parser.add_argument("--eval-limit", type=int, default=0, help="验证和测试各自的抽样上限，0 为使用全部")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.max_length) < 1 or args.learning_rate <= 0:
        parser.error("epochs、batch-size、max-length 和 learning-rate 必须为正")
    if min(args.train_limit, args.eval_limit) < 0:
        parser.error("train-limit 和 eval-limit 必须非负")
    return args


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device_name = args.device
    if device_name == "auto":
        if torch.cuda.is_available():
            device_name = "cuda"
        elif torch.backends.mps.is_available():
            device_name = "mps"
        else:
            device_name = "cpu"
    device = torch.device(device_name)

    splits = load_splits(args.data_dir)
    split_counts = {}
    for name, rows in splits.items():
        limit = args.train_limit if name == "train" else args.eval_limit
        if limit and limit < len(rows):
            rows = random.Random(args.seed).sample(rows, limit)
            splits[name] = rows
        if not rows or any(row["label"] not in (0, 1) for row in rows):
            raise ValueError(f"{name} 需要非空的 0/1 标注句对")
        split_counts[name] = {"total": len(rows), "positive": sum(row["label"] for row in rows)}

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, revision=args.revision)
    if args.model_type == "biencoder":
        model = BiEncoder.from_pretrained(args.base_model, revision=args.revision)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            args.base_model, revision=args.revision, num_labels=2,
        )
    model.to(device)
    loaders = {
        name: make_loader(splits[name], tokenizer, args, shuffle=(name == "train"))
        for name in ("train", "validation")
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    total_steps = args.epochs * len(loaders["train"])
    scheduler = get_linear_schedule_with_warmup(optimizer, total_steps // 10, total_steps)

    run_dir = args.output_dir / f"{args.model_type}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    run_dir.mkdir(parents=True, exist_ok=False)
    checkpoint = run_dir / "best"
    print(f"{args.model_type} | {args.base_model} | {device} | {split_counts}", flush=True)
    print(f"运行目录 {run_dir}", flush=True)

    history = []
    best = {"f1": -1.0}
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, args.model_type, loaders["train"], optimizer, scheduler, device)
        validation = evaluate(model, args.model_type, loaders["validation"], device)
        history.append({"epoch": epoch, "loss": loss, "validation": validation})
        print(f"epoch {epoch} | loss {loss:.4f} | validation {validation}", flush=True)
        if validation["f1"] > best["f1"]:
            best = {"epoch": epoch, **validation}
            trained_model = model.backbone if args.model_type == "biencoder" else model
            trained_model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
            write_json(checkpoint / "match_config.json", {
                "model_type": args.model_type, "max_length": args.max_length, "validation": best,
            })
            del trained_model

    del model, optimizer, scheduler
    model_class = BiEncoder if args.model_type == "biencoder" else AutoModelForSequenceClassification
    model = model_class.from_pretrained(checkpoint).to(device)
    saved_config = json.loads((checkpoint / "match_config.json").read_text(encoding="utf-8"))
    test_loader = make_loader(splits["test"], AutoTokenizer.from_pretrained(checkpoint), args)
    test = evaluate(
        model, args.model_type, test_loader, device,
        threshold=saved_config["validation"].get("threshold"),
    )
    report = {
        "config": vars(args) | {
            "device": str(device),
            "data_dir": str(args.data_dir),
            "output_dir": str(args.output_dir),
        },
        "splits": split_counts, "history": history, "best_validation": best, "test": test,
    }
    write_json(run_dir / "metrics.json", report)
    print(f"test (epoch {best['epoch']}) | {test}", flush=True)


if __name__ == "__main__":
    main()

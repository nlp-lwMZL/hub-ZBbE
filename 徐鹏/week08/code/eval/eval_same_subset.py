"""
同口径评估：把 BERT 三路放到**同一批 200 条采样**上评估。

为什么需要这个脚本（本项目最值钱的一条口径纪律）：
  BERT 三路默认在 **val 全量 4,316 条**评估；如果某个方案只在 200 条采样上
  评估过，直接和全量数字并列会误导。所以"可比"必须**显式构造**：
  固定 seed 抽同一批样本，三路都在这批样本上重评。

用法：
  python eval/eval_same_subset.py
  python eval/eval_same_subset.py --n_samples 200 --seed 42
  # 加入"类别平衡采样"消融的 checkpoint 一起比：
  python eval/eval_same_subset.py --extra_ckpt "CrossEncoder(平衡5000)=outputs/checkpoints/crossencoder_balanced_best.pt"

依赖：pip install torch transformers scikit-learn
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

# ── 让 `import common` 能找到项目根（本文件在 <项目>/eval/xxx.py）──────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from common.data import encode_single, load_jsonl
from common.model import build_biencoder, build_crossencoder
from common.model_paths import BERT_MODEL_DIR, resolve_model_path

ROOT      = Path(__file__).parent.parent
DATA_DIR  = ROOT / "data" / "afqmc"
CKPT_DIR  = ROOT / "outputs" / "checkpoints"
LOG_DIR   = ROOT / "outputs" / "logs"
BERT_PATH = resolve_model_path(BERT_MODEL_DIR)

# BERT 默认三路（与 compare_methods.py 一致）
DEFAULT_ARMS = [
    ("BiEncoder + CosineEmbeddingLoss", "biencoder_cosine_best.pt"),
    ("BiEncoder + TripletLoss",         "biencoder_triplet_best.pt"),
    ("CrossEncoder + CrossEntropyLoss", "crossencoder_best.pt"),
]

def metrics(labels, preds):
    """
    返回 (acc, F1_weighted, F1_pos)。

    ⚠ 必须显式传 average：`f1_score(y, p)` 不传时默认是 **binary**（只看正类），
      不是 weighted —— 不显式写就可能把 binary F1 当 weighted F1 报出去。
    """
    return (
        accuracy_score(labels, preds),
        f1_score(labels, preds, average="weighted", zero_division=0),
        f1_score(labels, preds, average="binary", pos_label=1, zero_division=0),
    )


class PairSubset(Dataset):
    def __init__(self, rows, tokenizer, max_length):
        self.rows, self.tok, self.ml = rows, tokenizer, max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return {
            "a": encode_single(self.tok, r["sentence1"], self.ml),
            "b": encode_single(self.tok, r["sentence2"], self.ml),
            "label": torch.tensor(r["label"], dtype=torch.long),
        }


class CrossSubset(Dataset):
    def __init__(self, rows, tokenizer, max_length=128):
        self.rows, self.tok, self.ml = rows, tokenizer, max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        e = self.tok(r["sentence1"], r["sentence2"], max_length=self.ml,
                     truncation=True, padding="max_length", return_tensors="pt")
        return {
            "input_ids": e["input_ids"].squeeze(0),
            "attention_mask": e["attention_mask"].squeeze(0),
            "token_type_ids": e["token_type_ids"].squeeze(0),
            "label": torch.tensor(r["label"], dtype=torch.long),
        }


def eval_biencoder(ckpt_path, rows, tokenizer, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    a    = ckpt.get("args", {})
    model = build_biencoder(bert_path=str(BERT_PATH), pool=a.get("pool", "mean"),
                            num_hidden_layers=a.get("num_hidden_layers")).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    ds = PairSubset(rows, tokenizer, a.get("max_length", 64))
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    sims, labels = [], []
    with torch.no_grad():
        for b in dl:
            ea, eb = model({k: v.to(device) for k, v in b["a"].items()},
                           {k: v.to(device) for k, v in b["b"].items()})
            sims += F.cosine_similarity(ea, eb, dim=-1).cpu().tolist()
            labels += b["label"].tolist()
    thr   = ckpt.get("threshold", 0.5)
    preds = [int(s >= thr) for s in sims]
    return (*metrics(labels, preds), f"threshold={thr:.2f}")


def eval_crossencoder(ckpt_path, rows, tokenizer, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    a    = ckpt.get("args", {})
    model = build_crossencoder(bert_path=str(BERT_PATH),
                               num_hidden_layers=a.get("num_hidden_layers")).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    ds = CrossSubset(rows, tokenizer)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    preds, labels = [], []
    with torch.no_grad():
        for b in dl:
            logits = model(b["input_ids"].to(device), b["attention_mask"].to(device),
                           b["token_type_ids"].to(device))
            preds += logits.argmax(-1).cpu().tolist()
            labels += b["label"].tolist()
    return (*metrics(labels, preds), "argmax")


def parse_args():
    p = argparse.ArgumentParser(description="同口径（同一批采样）评估 BERT 三路")
    p.add_argument("--n_samples", default=200, type=int)
    p.add_argument("--seed",      default=42,  type=int)
    p.add_argument("--split",     default="validation", choices=["validation", "test"])
    p.add_argument("--extra_ckpt", action="append", default=[],
                   help='额外对比的 checkpoint，形如 "标签=路径/xxx.pt"（可重复）')
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from transformers import BertTokenizer
    tokenizer = BertTokenizer.from_pretrained(str(BERT_PATH))

    all_rows = load_jsonl(DATA_DIR / f"{args.split}.jsonl")
    random.seed(args.seed)
    rows = random.sample(all_rows, min(args.n_samples, len(all_rows)))
    n_pos = sum(r["label"] for r in rows)

    print(f"数据集: {args.split}.jsonl  全量 {len(all_rows):,} 条")
    print(f"采样  : {len(rows)} 条（seed={args.seed}，正例 {n_pos}/{len(rows)} "
          f"= {n_pos/len(rows)*100:.1f}%）")
    print(f"设备  : {device}\n")

    arms = [(lbl, CKPT_DIR / fn) for lbl, fn in DEFAULT_ARMS]
    for spec in args.extra_ckpt:
        lbl, _, path = spec.partition("=")
        arms.append((lbl, Path(path) if path else Path(lbl)))

    print(f"{'方法（同一批样本）':<38}{'Acc':>9}{'F1(w)':>9}{'F1(pos)':>9}  备注")
    print("-" * 88)
    for label, path in arms:
        if not path.exists():
            print(f"{label:<38}{'—':>9}{'—':>9}{'—':>9}  缺文件 {path.name}")
            continue
        is_cross = "crossencoder" in path.name
        acc, f1w, f1p, note = (eval_crossencoder(path, rows, tokenizer, device) if is_cross
                               else eval_biencoder(path, rows, tokenizer, device))
        print(f"{label:<38}{acc:>9.4f}{f1w:>9.4f}{f1p:>9.4f}  {note}")

    print("\n注：三列口径分别为 Accuracy / F1(weighted) / F1(二进制·正例)。")
    print("    不均衡任务（正例 31%）**必须同时看 F1(正例)**：weighted F1 会被多数类托高。")


if __name__ == "__main__":
    main()

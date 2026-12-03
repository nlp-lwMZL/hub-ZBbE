"""
文本匹配数据集类（适配 Qwen/Qwen3-Embedding-0.6B）

教学重点：
  1. PairDataset — 句对数据集，用于 CosineEmbeddingLoss 训练和评估
  2. TripletDataset — 三元组数据集，用于 TripletLoss 训练
  3. CrossEncoderDataset — 交互型数据集，句对拼接为单序列送入模型

相比 BERT 版本的关键改动（Qwen3-Embedding 适配）：
  - `encode_single` 不再硬读 `enc["token_type_ids"]`：Qwen 的 AutoTokenizer
    不返回这个键，硬读会 KeyError。改成 `if "token_type_ids" in enc` 的兼容写法，
    这样换回 BERT 系也照样能用。
  - 各 Dataset 用 `_pack()` 统一给字段加后缀，产出的键集合由 tokenizer 决定，
    而不是写死。Qwen 下 batch 里只有 input_ids / attention_mask，没有 token_type_ids。
  - **tokenizer 的 padding_side 不在这里设置**：Qwen3-Embedding 的 last token pooling
    要求 `padding_side='left'`，必须由 train.py / evaluate.py 在构造 tokenizer 时显式传入：
        AutoTokenizer.from_pretrained(path, padding_side="left")
    CrossEncoder（XLM-R / bge-reranker）则保持默认 right padding，两者不要混。

使用方式（脚本里先 sys.path.insert 到项目根，再）：
  from common.data import PairDataset, TripletDataset, CrossEncoderDataset, build_pair_loaders

依赖：
  pip install torch transformers
"""

import json
import random
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

random.seed(42)


# ── 工具函数 ──────────────────────────────────────────────────────────────

def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def encode_single(tokenizer, text, max_length):
    """单句编码。

    返回的 dict 里包含哪些键由 tokenizer 决定：
      - Qwen3-Embedding / XLM-R：input_ids, attention_mask
      - BERT 系：input_ids, attention_mask, token_type_ids
    不再硬编码 token_type_ids，避免换模型后 KeyError。
    """
    enc = tokenizer(
        text,
        max_length=max_length,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )
    out = {
        "input_ids":      enc["input_ids"].squeeze(0),
        "attention_mask": enc["attention_mask"].squeeze(0),
    }
    if "token_type_ids" in enc:
        out["token_type_ids"] = enc["token_type_ids"].squeeze(0)
    return out


def _pack(prefix, enc):
    """把 encode_single 的输出加上字段后缀，例如 input_ids → input_ids_a。

    Qwen 下 enc 里没有 token_type_ids，_pack 自然就不会产出 token_type_ids_a，
    batch 里也就不会出现这个键 —— 这正是我们要的。
    """
    return {f"{k}_{prefix}": v for k, v in enc.items()}


# ── 训练集类别平衡采样（消融用）────────────────────────────────────────────

def balance_rows(rows, n_each, seed=42):
    """
    从 rows 里各取 n_each 条正例 / 负例，返回打乱后的新列表。

    为什么需要它（本项目实测的教学点）：
      AFQMC 正负比 31:69。直接用原始数据训练容易退化成"全预测负例"
      （Accuracy≈0.69、F1(正例)≈0），这是不均衡任务的典型陷阱。
      这个函数把正负各取 n_each 条做平衡，用来把"训练集配比"这个变量单独拎出来做对照实验
      （`--balance_train 5000` → 正 2500 + 负 2500）。
    """
    pos = [r for r in rows if r["label"] == 1]
    neg = [r for r in rows if r["label"] == 0]
    n_each = min(n_each, len(pos), len(neg))
    rng = random.Random(seed)
    picked = rng.sample(pos, n_each) + rng.sample(neg, n_each)
    rng.shuffle(picked)
    print(f"  [平衡采样] 正 {n_each} + 负 {n_each} = {len(picked)} 条"
          f"（原训练集正 {len(pos)} / 负 {len(neg)}）")
    return picked


# ── PairDataset ───────────────────────────────────────────────────────────

class PairDataset(Dataset):
    """
    句对数据集：每个样本是 (sentence1, sentence2, label)

    用途：
      - CosineEmbeddingLoss 训练（label 0/1 在训练脚本中转为 -1/+1）
      - 评估时计算余弦相似度分布

    参数：
      data_path  : JSONL 文件路径，字段 sentence1 / sentence2 / label
      tokenizer  : HuggingFace tokenizer（Qwen 需 padding_side='left'，由调用方设置）
      max_length : 单句最大 token 数
    """

    def __init__(self, data_path, tokenizer, max_length=64, rows=None):
        self.rows       = rows if rows is not None else load_jsonl(data_path)
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        enc_a = encode_single(self.tokenizer, r["sentence1"], self.max_length)
        enc_b = encode_single(self.tokenizer, r["sentence2"], self.max_length)
        item = {}
        item.update(_pack("a", enc_a))
        item.update(_pack("b", enc_b))
        item["label"] = torch.tensor(r["label"], dtype=torch.long)
        return item


# ── TripletDataset ────────────────────────────────────────────────────────

class TripletDataset(Dataset):
    """
    三元组数据集：每个样本是 (anchor, positive, negative)

    构建逻辑（离线静态构建）：
      1. 扫描所有正样本对 label=1，得到 (anchor=s1, positive=s2)
      2. 为每个 anchor 收集其配对的负样本（同一 s1 出现在 label=0 对中的 s2）
      3. 若 anchor 无自身负样本，从全局负样本池随机选取
      → 最终 triplet 数量 ≈ 正样本对数量（AFQMC 约 10K 条）

    教学说明：
      这是"离线随机负采样"策略，简单但效果基础。
      进阶做法是"在线难负样本挖掘"（Online Hard Negative Mining）：
      同一 batch 内，选余弦相似度最高的非正例对作为负样本。
    """

    def __init__(self, data_path, tokenizer, max_length=64, rows=None):
        self.tokenizer  = tokenizer
        self.max_length = max_length
        self.triplets   = self._build_triplets(rows if rows is not None else load_jsonl(data_path))

    def _build_triplets(self, rows):
        neg_by_sent = defaultdict(list)
        all_sents   = set()
        for r in rows:
            all_sents.add(r["sentence1"])
            all_sents.add(r["sentence2"])
            if r["label"] == 0:
                neg_by_sent[r["sentence1"]].append(r["sentence2"])
                neg_by_sent[r["sentence2"]].append(r["sentence1"])

        global_pool = list(all_sents)

        triplets = []
        for r in rows:
            if r["label"] != 1:
                continue
            anchor   = r["sentence1"]
            positive = r["sentence2"]

            negs = neg_by_sent.get(anchor, [])
            if negs:
                negative = random.choice(negs)
            else:
                negative = anchor
                while negative in (anchor, positive):
                    negative = random.choice(global_pool)

            triplets.append((anchor, positive, negative))

        print(f"  TripletDataset: 构建 {len(triplets):,} 个三元组")
        return triplets

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, idx):
        anchor, positive, negative = self.triplets[idx]
        enc_a = encode_single(self.tokenizer, anchor,   self.max_length)
        enc_p = encode_single(self.tokenizer, positive, self.max_length)
        enc_n = encode_single(self.tokenizer, negative, self.max_length)
        item = {}
        item.update(_pack("a", enc_a))
        item.update(_pack("p", enc_p))
        item.update(_pack("n", enc_n))
        return item


# ── CrossEncoderDataset ───────────────────────────────────────────────────

class CrossEncoderDataset(Dataset):
    """
    交互型数据集：sentence1 与 sentence2 拼接为单序列

    BERT tokenizer 自动生成：
      [CLS] sentence1 [SEP] sentence2 [SEP]
      token_type_ids: 0000...0  1111...1

    XLM-R / bge-reranker 生成：
      <s> sentence1 </s> </s> sentence2 </s>   （无 token_type_ids）

    教学对比：
      相比 BiEncoder（两路独立编码），CrossEncoder 让两句在每一层都交互，
      表达能力更强，但无法预计算句向量，推理时每对都要过一次模型。

    参数：
      data_path  : JSONL 文件路径
      tokenizer  : HuggingFace tokenizer（bge-reranker 保持默认 right padding）
      max_length : 句对总最大 token 数（两句拼接后）
    """

    def __init__(self, data_path, tokenizer, max_length=128, rows=None):
        self.rows       = rows if rows is not None else load_jsonl(data_path)
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        enc = self.tokenizer(
            r["sentence1"],
            r["sentence2"],
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        item = {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
        }
        # 只有 BERT 系 tokenizer 才产 token_type_ids；XLM-R 不产，不硬造全 0 张量
        if "token_type_ids" in enc:
            item["token_type_ids"] = enc["token_type_ids"].squeeze(0)
        item["label"] = torch.tensor(r["label"], dtype=torch.long)
        return item


# ── DataLoader 工厂函数 ───────────────────────────────────────────────────

def build_pair_loaders(data_dir, tokenizer, max_length=64, batch_size=32,
                       balance_train=0, seed=42):
    """为 BiEncoder（CosineEmbeddingLoss / 评估）构建 train/val/test DataLoader。"""
    data_dir = Path(data_dir)
    train_rows = None
    if balance_train:
        train_rows = balance_rows(load_jsonl(data_dir / "train.jsonl"),
                                  balance_train // 2, seed=seed)
    train_ds = PairDataset(data_dir / "train.jsonl",      tokenizer, max_length, rows=train_rows)
    val_ds   = PairDataset(data_dir / "validation.jsonl", tokenizer, max_length)
    test_ds  = PairDataset(data_dir / "test.jsonl",       tokenizer, max_length)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"  train : {len(train_ds):>7,} 条, {len(train_loader):>5} batch")
    print(f"  val   : {len(val_ds):>7,} 条, {len(val_loader):>5} batch")
    print(f"  test  : {len(test_ds):>7,} 条, {len(test_loader):>5} batch  (AFQMC test 无正样本，仅供参考)")
    return train_loader, val_loader, test_loader


def build_triplet_loader(data_dir, tokenizer, max_length=64, batch_size=32,
                         balance_train=0, seed=42):
    """为 TripletLoss 训练构建 DataLoader，val 仍用 PairDataset。"""
    data_dir = Path(data_dir)
    train_rows = None
    if balance_train:
        train_rows = balance_rows(load_jsonl(data_dir / "train.jsonl"),
                                  balance_train // 2, seed=seed)
    train_ds = TripletDataset(data_dir / "train.jsonl", tokenizer, max_length, rows=train_rows)
    val_ds   = PairDataset(data_dir / "validation.jsonl", tokenizer, max_length)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"  triplet train : {len(train_ds):>7,} 三元组, {len(train_loader):>5} batch")
    print(f"  val (pair)    : {len(val_ds):>7,} 对,     {len(val_loader):>5} batch")
    return train_loader, val_loader


def build_crossencoder_loaders(data_dir, tokenizer, max_length=128, batch_size=32,
                               balance_train=0, seed=42):
    """为 CrossEncoder 构建 train/val/test DataLoader。"""
    data_dir = Path(data_dir)
    train_rows = None
    if balance_train:
        train_rows = balance_rows(load_jsonl(data_dir / "train.jsonl"),
                                  balance_train // 2, seed=seed)
    train_ds = CrossEncoderDataset(data_dir / "train.jsonl",      tokenizer, max_length,
                                   rows=train_rows)
    val_ds   = CrossEncoderDataset(data_dir / "validation.jsonl", tokenizer, max_length)
    test_ds  = CrossEncoderDataset(data_dir / "test.jsonl",       tokenizer, max_length)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"  train : {len(train_ds):>7,} 条, {len(train_loader):>5} batch")
    print(f"  val   : {len(val_ds):>7,} 条, {len(val_loader):>5} batch")
    print(f"  test  : {len(test_ds):>7,} 条, {len(test_loader):>5} batch")
    return train_loader, val_loader, test_loader

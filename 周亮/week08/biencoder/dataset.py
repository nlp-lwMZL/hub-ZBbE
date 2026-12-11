# -*- coding: utf-8 -*-
"""BiEncoder 的数据集：句对（cosine）、随机三元组、hard-pool 三元组。

随机负采样口径：从 train 的 label=0 句子里均匀随机抽负句。
HardTripletDataset：每个 (anchor, positive) 每个 epoch 构造两条 triplet，
一条 hard（从 hard pool 采）、一条 random，严格 1:1；采样种子由 seed+epoch 派生。
"""

import json
import random
from collections import defaultdict

import torch
from torch.utils.data import Dataset


def _tensorize(enc):
    out = {k: torch.tensor(v, dtype=torch.long) for k, v in enc.items()}
    return out


def make_collate(pad_token_id):
    """动态 padding：input_ids 用 pad_token_id，mask / token_type_ids 补 0。"""
    def collate(batch):
        out = {}
        for k in batch[0].keys():
            tensors = [item[k] for item in batch]
            if k == "label" or tensors[0].dim() == 0:
                out[k] = torch.stack(tensors)
                continue
            max_len = max(t.size(0) for t in tensors)
            padded = []
            for t in tensors:
                if t.size(0) < max_len:
                    fill = pad_token_id if k.startswith("input_ids") else 0
                    t = torch.cat([t, torch.full((max_len - t.size(0),), fill, dtype=t.dtype)])
                padded.append(t)
            out[k] = torch.stack(padded)
        return out
    return collate


class PairDataset(Dataset):
    """(s1, s2, label) → 两句各自 tokenize。"""

    def __init__(self, rows, tokenizer, max_length=64):
        self.items = []
        for r in rows:
            a = tokenizer(r["sentence1"], truncation=True, max_length=max_length)
            b = tokenizer(r["sentence2"], truncation=True, max_length=max_length)
            self.items.append((_tensorize(a), _tensorize(b), int(r["label"])))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        a, b, label = self.items[i]
        return {
            "input_ids_a": a["input_ids"], "attention_mask_a": a["attention_mask"],
            "input_ids_b": b["input_ids"], "attention_mask_b": b["attention_mask"],
            "token_type_ids_a": a.get("token_type_ids", torch.zeros_like(a["input_ids"])),
            "token_type_ids_b": b.get("token_type_ids", torch.zeros_like(b["input_ids"])),
            "label": torch.tensor(label, dtype=torch.long),
        }


class TripletDataset(Dataset):
    """(anchor, positive, negative)：anchor/positive 来自正例对，negative 随机抽自负例句。"""

    def __init__(self, rows, tokenizer, max_length=64, seed=42, neg_strategy="random"):
        if neg_strategy != "random":
            raise ValueError("当前只实现 neg_strategy=random；hard 负例为预留扩展点")
        rng = random.Random(seed)
        positives = [r for r in rows if int(r["label"]) == 1]
        neg_pool = [r[k] for r in rows if int(r["label"]) == 0
                    for k in ("sentence1", "sentence2")]
        if not positives or not neg_pool:
            raise ValueError("train 里必须同时有正例对和负例句才能构造三元组")

        self.items = []
        for r in positives:
            anchor, positive = r["sentence1"], r["sentence2"]
            negative = rng.choice(neg_pool)
            for _ in range(10):                       # 避免抽到与锚/正例完全相同的句子
                if negative not in (anchor, positive):
                    break
                negative = rng.choice(neg_pool)
            a = tokenizer(anchor, truncation=True, max_length=max_length)
            p = tokenizer(positive, truncation=True, max_length=max_length)
            n = tokenizer(negative, truncation=True, max_length=max_length)
            self.items.append((_tensorize(a), _tensorize(p), _tensorize(n)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        a, p, n = self.items[i]
        item = {}
        for prefix, enc in (("a", a), ("p", p), ("n", n)):
            item[f"input_ids_{prefix}"] = enc["input_ids"]
            item[f"attention_mask_{prefix}"] = enc["attention_mask"]
            item[f"token_type_ids_{prefix}"] = enc.get(
                "token_type_ids", torch.zeros_like(enc["input_ids"]))
        return item


class HardTripletDataset(Dataset):
    """(anchor, positive, negative) 的 1:1 hard/random 数据集。

    - 每个 (anchor, positive) 每个 epoch 产两条 triplet：偶数下标 hard，奇数 random；
    - hard 从 hard_pool[anchor] 采；pool 为空时退回 random（训练日志可统计）；
    - 所有负例都排除 anchor 本身与该 anchor 的全部正例；
    - 采样 RNG 由 seed + epoch + item_index 派生，和数据加载顺序无关。
    """

    def __init__(self, rows, tokenizer, hard_pool_path, max_length=64, seed=42):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.seed = seed
        self.epoch = 0

        positives = [r for r in rows if int(r["label"]) == 1]
        if not positives:
            raise ValueError("train 里没有正例对")

        pos_by_anchor = defaultdict(set)
        for r in positives:
            pos_by_anchor[r["sentence1"]].add(r["sentence2"])

        # 与 TripletDataset 相同：随机负例池取 label=0 的 s1/s2
        self.neg_pool = sorted({r[k] for r in rows if int(r["label"]) == 0
                                for k in ("sentence1", "sentence2")})
        if not self.neg_pool:
            raise ValueError("train 里没有负例句，无法构造 random 负例")

        self.hard_pool = {}
        with open(hard_pool_path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                obj = json.loads(line)
                negs = [x["text"] if isinstance(x, dict) else x
                        for x in obj.get("negatives", [])]
                self.hard_pool[obj["anchor"]] = negs

        self.items = [
            (r["sentence1"], r["sentence2"], frozenset(pos_by_anchor[r["sentence1"]]))
            for r in positives
        ]

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return 2 * len(self.items)

    def _random_negative(self, anchor, positives, rng):
        for _ in range(20):
            neg = rng.choice(self.neg_pool)
            if neg != anchor and neg not in positives:
                return neg, "random"
        candidates = [n for n in self.neg_pool if n != anchor and n not in positives]
        if not candidates:
            raise ValueError(f"anchor 没有可用的随机负例: {anchor!r}")
        return rng.choice(candidates), "random"

    def _choose_negative(self, anchor, positives, is_hard, rng):
        if is_hard:
            pool = [n for n in self.hard_pool.get(anchor, [])
                    if n != anchor and n not in positives]
            if pool:
                return rng.choice(pool), "hard"
            return self._random_negative(anchor, positives, rng)[0], "random_fallback"
        return self._random_negative(anchor, positives, rng)

    def __getitem__(self, i):
        pair_idx = i // 2
        is_hard = (i % 2 == 0)
        anchor, positive, positives = self.items[pair_idx]
        rng = random.Random(self.seed + self.epoch * 100003 + i)
        negative, source = self._choose_negative(anchor, positives, is_hard, rng)

        a = _tensorize(self.tokenizer(anchor, truncation=True, max_length=self.max_length))
        p = _tensorize(self.tokenizer(positive, truncation=True, max_length=self.max_length))
        n = _tensorize(self.tokenizer(negative, truncation=True, max_length=self.max_length))
        item = {}
        for prefix, enc in (("a", a), ("p", p), ("n", n)):
            item[f"input_ids_{prefix}"] = enc["input_ids"]
            item[f"attention_mask_{prefix}"] = enc["attention_mask"]
            item[f"token_type_ids_{prefix}"] = enc.get(
                "token_type_ids", torch.zeros_like(enc["input_ids"]))
        item["hard_flag"] = torch.tensor(1 if source != "random" else 0, dtype=torch.long)
        return item

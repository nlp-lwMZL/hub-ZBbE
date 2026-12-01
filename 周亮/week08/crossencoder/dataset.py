# -*- coding: utf-8 -*-
"""CrossEncoder 句对 Dataset：把两句拼成一段输入，保留句边界 token_type_ids。"""

import torch
from torch.utils.data import Dataset


def make_collate(pad_token_id):
    """动态 padding：input_ids 补 pad_token_id，其余补 0。"""
    def collate(batch):
        out = {}
        for k in batch[0].keys():
            tensors = [item[k] for item in batch]
            if k == "label":
                out[k] = torch.stack(tensors)
                continue
            max_len = max(t.size(0) for t in tensors)
            padded = []
            for t in tensors:
                if t.size(0) < max_len:
                    fill = pad_token_id if k == "input_ids" else 0
                    t = torch.cat([t, torch.full((max_len - t.size(0),), fill, dtype=t.dtype)])
                padded.append(t)
            out[k] = torch.stack(padded)
        return out
    return collate


class PairDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length=64):
        self.items = []
        for r in rows:
            enc = tokenizer(
                r["sentence1"], r["sentence2"],
                truncation=True, max_length=max_length,
            )
            item = {
                "input_ids": torch.tensor(enc["input_ids"], dtype=torch.long),
                "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
                "token_type_ids": torch.tensor(
                    enc.get("token_type_ids", [0] * len(enc["input_ids"])), dtype=torch.long),
                "label": torch.tensor(int(r["label"]), dtype=torch.long),
            }
            self.items.append(item)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]

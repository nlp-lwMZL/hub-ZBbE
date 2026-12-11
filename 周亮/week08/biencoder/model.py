# -*- coding: utf-8 -*-
"""BiEncoder（表示型双塔）网络结构。

基座由 --model_name_or_path 传入本地目录（如 Colab/Compshare 上下载好的
chinese-roberta-wwm-ext），本文件不硬编码任何模型路径。

两句各自独立编码 → mask mean pooling → L2 归一化。
归一化后：内积即余弦相似度，可直接喂 CosineEmbeddingLoss / TripletMarginLoss。
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class BiEncoder(nn.Module):
    def __init__(self, model_name_or_path: str):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name_or_path)
        self.hidden_size = self.encoder.config.hidden_size

    def encode(self, input_ids, attention_mask, token_type_ids: Optional[torch.Tensor] = None):
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        out = self.encoder(**kwargs)
        # transformers 5.x 部分模型 forward 返回 tuple，取第 0 项即 last_hidden_state
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return F.normalize(pooled, p=2, dim=-1)             # 单位球上的句向量

    def forward_pair(self, batch_a, batch_b):
        return self.encode(**batch_a), self.encode(**batch_b)

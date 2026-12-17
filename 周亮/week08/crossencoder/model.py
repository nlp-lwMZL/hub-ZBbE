# -*- coding: utf-8 -*-
"""CrossEncoder（交互型）网络结构：基座 + 二分类头。

输入 [CLS] s1 [SEP] s2 [SEP]，两句在每一层 self-attention 里充分交互。
基座目录由 --model_name_or_path 传入，不在代码里硬编码。
"""

from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification


class CrossEncoder(nn.Module):
    def __init__(self, model_name_or_path: str):
        super().__init__()
        self.encoder = AutoModelForSequenceClassification.from_pretrained(
            model_name_or_path, num_labels=2)

    def forward(self, input_ids, attention_mask, token_type_ids: Optional[torch.Tensor] = None):
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        out = self.encoder(**kwargs)
        # transformers 5.x 部分模型 forward 返回 tuple，取第 0 项即 logits
        return out.logits if hasattr(out, "logits") else out[0]

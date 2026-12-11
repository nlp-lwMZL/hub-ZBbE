import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class BiEncoder(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    @classmethod
    def from_pretrained(cls, path, *, revision=None):
        return cls(AutoModel.from_pretrained(path, revision=revision))

    def encode(self, **inputs):
        hidden = self.backbone(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return F.normalize(pooled, p=2, dim=-1)

    def forward(self, **inputs):
        # The collator puts all first sentences before all second sentences.
        # Each sequence gets its own attention context in the shared encoder.
        return self.encode(**inputs).chunk(2, dim=0)

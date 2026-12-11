# -*- coding: utf-8 -*-
"""
文本匹配模型定义（通用 & 支持 Qwen3-Embedding / BGE Reranker / LoRA）

教学重点：
  1. BiEncoder（表示型）— 两句分别编码，计算余弦相似度
  2. CrossEncoder（交互型）— 两句拼接整体输入，直接输出匹配概率
  3. L2 归一化 — 输出归一化向量后，余弦相似度等价于点积（更高效）
  4. 现代模型适配 — 兼容 Qwen（Decoder-only, last token pooling, 无 token_type_ids）
     以及 BERT 系（Encoder-only, cls/mean pooling）。

使用方式（脚本里先 sys.path.insert 到项目根，再）：
  from common.model import build_biencoder, build_crossencoder

依赖：
  pip install torch transformers peft
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForSequenceClassification

# LoRA 依赖，如果在未安装 peft 的环境里运行，这里也不会立即报错，只有 use_lora=True 时才生效
try:
    from peft import LoraConfig, get_peft_model, TaskType
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False


# ── 工具函数：Qwen 专属的 Last Token Pooling ──────────────────────────────

def last_token_pool(last_hidden_states: torch.Tensor,
                    attention_mask: torch.Tensor) -> torch.Tensor:
    """Qwen3-Embedding 官方 last token pooling。
    要求 tokenizer 使用 left padding。"""
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device),
        sequence_lengths,
    ]


# ── BiEncoder ─────────────────────────────────────────────────────────────

class BiEncoder(nn.Module):
    """
    表示型文本匹配：Siamese Bi-Encoder（支持 LoRA 微调）

    结构：
      shared AutoModel → 池化 → Dropout → L2 归一化 → 句向量

    支持池化策略：
      - 'last_token': Qwen3-Embedding 默认（需配合 left padding）
      - 'cls' / 'mean' / 'max': BERT 等传统 Encoder 模型常用

    支持微调模式：
      - 全量微调（use_lora=False）
      - LoRA 微调（use_lora=True），仅更新注意力层低秩矩阵
    """

    def __init__(self, bert_path, pool="last_token", dropout=0.1,
                 num_hidden_layers=None, use_lora=False,
                 lora_r=16, lora_alpha=32, lora_dropout=0.1):
        super().__init__()
        assert pool in ("cls", "mean", "max", "last_token"), f"不支持的 pool 策略: {pool}"
        
        self.pool = pool
        base_model = AutoModel.from_pretrained(bert_path)
        
        # 限层（仅对支持 layers 属性的架构生效，如 Qwen/BERT）
        if num_hidden_layers is not None and hasattr(base_model, "layers"):
            if num_hidden_layers < len(base_model.layers):
                del base_model.layers[num_hidden_layers:]
                base_model.config.num_hidden_layers = num_hidden_layers

        # LoRA 注入
        self.use_lora = use_lora
        if use_lora:
            if not PEFT_AVAILABLE:
                raise ImportError("未安装 peft 库，无法使用 LoRA。请执行 `pip install peft`")
            
            # ⚡ 动态判断：如果是 BERT/RoBERTa 体系，用 ["query", "value"]；如果是 Qwen 体系，用 ["q_proj", "k_proj", "v_proj"]
            model_type = getattr(base_model.config, "model_type", "").lower()
            if "bert" in model_type or "roberta" in model_type:
                target_mods = ["query", "value"]
            else:
                target_mods = ["q_proj", "k_proj", "v_proj"]

            lora_config = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                target_modules=target_mods,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                bias="none",
            )
            self.encoder = get_peft_model(base_model, lora_config)
        else:
            self.encoder = base_model

        self.dropout = nn.Dropout(dropout)

    def encode(self, input_ids, attention_mask, **kwargs):
        """
        单句编码，返回 L2 归一化后的句向量 [B, H]
        """
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = out.last_hidden_state

        # 池化提取
        if self.pool == "last_token":
            vec = last_token_pool(last_hidden, attention_mask)
        elif self.pool == "cls":
            vec = last_hidden[:, 0, :]
        elif self.pool == "mean":
            mask = attention_mask.unsqueeze(-1).float()
            vec = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        elif self.pool == "max":
            mask = attention_mask.unsqueeze(-1).float()
            masked = last_hidden + (1 - mask) * (-1e9)
            vec = masked.max(dim=1).values

        vec = self.dropout(vec)
        return F.normalize(vec, p=2, dim=-1)

    def forward(self, batch_a, batch_b):
        """返回 (emb_a, emb_b)，各形状 [B, H]"""
        emb_a = self.encode(batch_a["input_ids"], batch_a["attention_mask"])
        emb_b = self.encode(batch_b["input_ids"], batch_b["attention_mask"])
        return emb_a, emb_b


# ── CrossEncoder ──────────────────────────────────────────────────────────

class CrossEncoder(nn.Module):
    """
    交互型文本匹配：Cross-Encoder（适配 BGE Reranker / BERT）

    结构：
      AutoModelForSequenceClassification → 直接输出 logits
      - 若 num_labels=1（如 BAAI/bge-reranker-v2-m3），返回形状 [B, 1]
      - 若 num_labels=2（如 bert-base），返回形状 [B, 2]
      
    优势：两句在每一层都充分交互，但无法预计算，只适合做精排（Rerank）。
    """

    def __init__(self, bert_path, dropout=0.1, num_hidden_layers=None, num_labels=1):
        super().__init__()
        # AutoModelForSequenceClassification 自动处理分类头（预训练有就加载，没有就随机初始化）
        self.encoder = AutoModelForSequenceClassification.from_pretrained(
            bert_path,
            num_labels=num_labels
        )
        
        # 限层截断
        if num_hidden_layers is not None and hasattr(self.encoder, "model") and hasattr(self.encoder.model, "layers"):
            if num_hidden_layers < len(self.encoder.model.layers):
                del self.encoder.model.layers[num_hidden_layers:]
                self.encoder.config.num_hidden_layers = num_hidden_layers

    def forward(self, input_ids, attention_mask, **kwargs):
        """
        返回 logits [B, num_labels]
        （内部不再传入 token_type_ids，兼容 XLM-R / Qwen 等不需要该字段的模型）
        """
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return out.logits


# ── 工厂函数 ──────────────────────────────────────────────────────────────

def build_biencoder(bert_path, pool="last_token", dropout=0.1, num_hidden_layers=None, **kwargs):
    """构建 BiEncoder，透传 LoRA 参数。"""
    use_lora = kwargs.get("use_lora", False)
    model = BiEncoder(
        bert_path, pool=pool, dropout=dropout,
        num_hidden_layers=num_hidden_layers,
        use_lora=use_lora,
        lora_r=kwargs.get("lora_r", 16),
        lora_alpha=kwargs.get("lora_alpha", 32),
        lora_dropout=kwargs.get("lora_dropout", 0.1),
    )
    _print_param_info(model, f"BiEncoder (pool={pool}, layers={num_hidden_layers or 'full'}, lora={use_lora})")
    return model


def build_crossencoder(bert_path, dropout=0.1, num_hidden_layers=None, num_labels=1):
    """构建 CrossEncoder。"""
    model = CrossEncoder(bert_path, dropout=dropout,
                         num_hidden_layers=num_hidden_layers,
                         num_labels=num_labels)
    _print_param_info(model, f"CrossEncoder (layers={num_hidden_layers or 'full'}, labels={num_labels})")
    return model


def _print_param_info(model, name):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"模型: {name}")
    print(f"总参数量: {total_params / 1e6:.1f}M  |  可训练参数: {trainable_params / 1e6:.1f}M")
    if trainable_params < total_params:
        print(f"  (可训练比例: {100 * trainable_params / total_params:.2f}%)")
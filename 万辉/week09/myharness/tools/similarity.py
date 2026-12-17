"""
文本相似度工具：加载 week08 微调的 roberta-base-chinese BiEncoder，算两句余弦相似度。

模型来源（week08 mycode/train_biencoder.py，best checkpoint）：
  biencoder_cosine_bq_corpus_best.pt  · pool=mean · num_hidden_layers=4 · max_length=64
  在 bq_corpus 验证集：Acc 0.765 / F1(pos) 0.778 / AUC 0.838，判相似阈值 0.61。
  权重与 tokenizer 已复制到 myharness/models/ 下，本文件不 import 任何 week08 代码。

和行情类工具的关键差别：**这是本地重模型推理，不是网络请求**。
  - torch / transformers 只在 _load() 里按需导入。若在模块顶层 import，
    一旦某个环境没装 torch，`from . import similarity` 会把整个 registry 拖崩，
    连带 calculator/行情 全用不了。工具可以缺依赖，注册表不能。
  - 模型用单例懒加载：import 时不读 182MB，第一次调用才 load。
  - 不需要 pytorch_model.bin：checkpoint 的 state_dict 已含全部 BERT 权重，
    用 config.json 现搭一个 4 层 BertModel 再 load_state_dict 即可，省 411MB。

返回值仍是五键结构，失败态和计算器一样只有 param / exec_error（没有「查不到」）：
  文本为空 → param_block（改文本）；依赖缺失/加载失败 → fail_block（换纯文本工具，别编分）。
"""

import os
import time
from pathlib import Path

from . import messages

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
CKPT_PATH = MODELS_DIR / "biencoder_cosine_bq_corpus_best.pt"
BERT_DIR = MODELS_DIR / "roberta-base-chinese"

# 训练时的口径兜底值（真实值以 checkpoint 内 args 为准，这里只在 args 缺字段时用）
_FALLBACK = {"pool": "mean", "num_hidden_layers": 4, "max_length": 64, "threshold": 0.61}

_loaded: dict = {}          # {"model","tokenizer","threshold","max_length","device"}
_load_error: str | None = None


def _load():
    """把模型读进显存/内存一次，之后复用。失败则记住原因，不反复重试 182MB 加载。"""
    global _load_error
    if _loaded:
        return _loaded
    if _load_error is not None:
        raise RuntimeError(_load_error)

    if not CKPT_PATH.exists():
        _load_error = f"找不到模型文件 {CKPT_PATH.name}（应放在 myharness/models/ 下）"
        raise RuntimeError(_load_error)

    try:
        import torch
        from transformers import BertConfig, BertModel, BertTokenizer
    except ModuleNotFoundError as e:
        _load_error = f"缺少依赖：{e.name}。相似度工具需要 torch 与 transformers。"
        raise RuntimeError(_load_error)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # weights_only=False：checkpoint 是含 args 的普通 dict，不是纯张量。
    ck = torch.load(str(CKPT_PATH), map_location=device, weights_only=False)
    saved = ck.get("args", {}) or {}
    pool = saved.get("pool", _FALLBACK["pool"])
    n_layers = saved.get("num_hidden_layers", _FALLBACK["num_hidden_layers"])
    max_len = saved.get("max_length", _FALLBACK["max_length"])
    threshold = float(ck.get("threshold", _FALLBACK["threshold"]))

    config = BertConfig.from_pretrained(str(BERT_DIR))
    config.num_hidden_layers = n_layers          # 必须和训练一致，否则 load_state_dict 形状对不上

    model = BertModel(config)                     # 现搭随机初始化的骨干，不用联网/不用 base 权重
    # checkpoint 是从 BiEncoder（里面有 self.bert）保存的，key 全带 "bert." 前缀；
    # 这里加载的是裸 BertModel（key 无前缀），所以先把前缀剥掉再严格 load。
    sd = { (k[len("bert."):] if k.startswith("bert.") else k): v
           for k, v in ck["state_dict"].items() }
    model.load_state_dict(sd)                     # 用微调权重整体覆盖
    model.to(device).eval()

    tokenizer = BertTokenizer.from_pretrained(str(BERT_DIR))

    _loaded.update(model=model, tokenizer=tokenizer, pool=pool,
                   threshold=threshold, max_length=max_len, device=device, torch=torch)
    return _loaded


def _encode(texts, S):
    """两句分别编码 → L2 归一化向量 [N, H]（照搬 week08 BiEncoder.encode 的 mean 池化口径）。"""
    torch = S["torch"]
    enc = S["tokenizer"](
        list(texts), padding=True, truncation=True,
        max_length=S["max_length"], return_tensors="pt",
    ).to(S["device"])
    with torch.no_grad():
        out = S["model"](
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            token_type_ids=enc.get("token_type_ids"),
            return_dict=True,
        )
        hidden = out.last_hidden_state
        if S["pool"] == "cls":
            vec = hidden[:, 0, :]
        else:  # mean
            mask = enc["attention_mask"].unsqueeze(-1).float()
            vec = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return torch.nn.functional.normalize(vec, p=2, dim=-1)


def text_similarity(text_a: str, text_b: str) -> dict:
    """
    计算两句中文的语义相似度（余弦，∈[-1,1]），并按模型自带阈值给出「相似/不相似」。

    返回给模型的 content 会同时给「分数」和「阈值判定」：分数是连续的，模型可自己排序；
    判定用的是训练时在验证集上标好的阈值（0.61），不是在评测集现搜——沿用 week08 的口径，
    避免「换评测集阈值就虚高」。
    """
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}
    t0 = time.perf_counter()

    a = (text_a or "").strip()
    b = (text_b or "").strip()
    if not a or not b:
        result["error_type"] = "exec_error"
        result["latency_ms"] = int((time.perf_counter() - t0) * 1000)
        result["content"] = messages.param_block(
            "text_similarity", "text_a / text_b",
            "两句都要是非空文本", f"text_a={text_a!r}, text_b={text_b!r}",
            example="text_a='余额宝怎么提现', text_b='余额宝的钱怎么取出'",
        )
        return result

    try:
        S = _load()
    except Exception as e:
        result["error_type"] = "exec_error"
        result["latency_ms"] = int((time.perf_counter() - t0) * 1000)
        result["content"] = messages.fail_block(
            "相似度", f"模型加载失败：{e}",
            next_steps=[
                "确认 myharness/models/ 下有 biencoder_cosine_bq_corpus_best.pt 和 roberta-base-chinese/",
                "确认当前 Python 环境装了 torch 与 transformers",
                "确实算不了就如实说明，不要凭感觉给一个相似度数字",
            ],
        )
        return result

    emb_a, emb_b = _encode([a, b], S)
    score = float((emb_a * emb_b).sum(dim=-1).item())
    thr = S["threshold"]
    similar = score >= thr

    result["ok"] = True
    result["latency_ms"] = int((time.perf_counter() - t0) * 1000)
    result["data"] = {
        "score": round(score, 4), "threshold": round(thr, 4),
        "similar": bool(similar), "device": str(S["device"]),
    }
    result["content"] = messages.ok_block(
        "相似度",
        f"两句语义相似度 {score:.4f}（阈值 {thr:.2f} 判定：{'相似' if similar else '不相似'}）",
        items=[f"分数区间 [-1,1]，越大越相似", f"骨干 roberta-base-chinese 4 层 · pool=mean · 设备 {S['device']}"],
        source="week08 微调 BiEncoder（bq_corpus）",
        note="分数是余弦相似度；判定阈值 0.61 是训练时验证集标定的，换领域/评测集不可沿用。"
             "只比语义相近程度，不代表事实相同。",
    )
    return result

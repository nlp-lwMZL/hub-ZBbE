# -*- coding: utf-8 -*-
"""
语种识别工具：把「语种分类小模型」包成一个 Agent 工具。

为什么这个工具值得单独讲：
  前面几个工具背后都是 HTTP 接口，这个工具背后是一个本地 PyTorch 模型。
  **工具层不关心背后是接口还是模型**，它只关心三件事：
    1. 输入输出能不能写成 schema —— text → 语种 + 置信度 + top3；
    2. 失败能不能变成结构化结果 —— 空文本、模型文件缺失、没装 torch；
    3. 返回值能不能直接进上下文 —— 必须带置信度、次选，还要写明能力边界。

能力边界（必须写进返回给模型的消息里）：
  这是一个 8 类**闭集**分类器，只认识 ar/en/es/hi/ja/pt/ru/zh。
  遇到没训练过的语言（法语、德语……）它不会说「不知道」，而是强行归到最像的一类，
  置信度甚至可能很高（实测德语短句被认成 en，置信度 0.98）。
  所以工具消息必须主动声明这一点，否则模型会拿着一个错答案继续往下算。

模型来源：课程早前「语种识别实战」训练出的 langid_rnn_v8.pt，
  结构是 Embedding → RNN → 掩码 MaxPool → LayerNorm → Linear。
  本文件只保留推理需要的部分，训练代码不在工具里重复实现。
"""

import os
import time
import unicodedata
from pathlib import Path

if __package__:
    from . import messages          # 作为 tools 包的成员被 registry 导入时
else:                               # 直接调试：python tools/langid.py "hello world"
    import messages

# 默认模型路径：项目根目录下的 models/langid_rnn_v8.pt（模型不在本作业目录里，
# 直接从语种识别实战拷过来；这个路径与工具被放在 tools/ 下的位置对应）。
# 用环境变量 LANGID_MODEL 可以覆盖，方便学生把模型放在别处。
DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "langid_rnn_v8.pt"

# 只用于兜底展示。真实标签以 checkpoint 里存的 labels 为准——
# 模型改了几类，工具就跟着变，不写死在这里。
FALLBACK_LABELS = ["ar", "en", "es", "hi", "ja", "pt", "ru", "zh"]

# 懒加载缓存：第一次调用才读模型，之后复用。
# 不放在模块顶层，是因为 registry 会 import 本模块；
# 如果 import 时就加载 torch，整个 Agent 启动都会变慢。
_CACHE: dict = {}


def _normalize(text: str) -> str:
    """NFKC + 转小写 + 只留字母(L)和组合符号(M)，必须和训练时完全一致。

    保留 M 类是为了印地语/泰语这类文字：它们的元音是组合标记，
    只留字母会把词砍成裸辅音，模型就分不出语种了。
    """
    t = unicodedata.normalize("NFKC", text).lower()
    return "".join(c for c in t if unicodedata.category(c)[0] in ("L", "M"))


def _encode(text: str, vocab: dict, maxlen: int) -> list[int]:
    """字符 → id；没见过的字符给 <UNK>(1)，超长截断，不足补 <PAD>(0)。"""
    ids = [vocab.get(ch, 1) for ch in _normalize(text)][:maxlen]
    return ids + [0] * (maxlen - len(ids))


def _load_model() -> dict:
    """读 checkpoint 并建模型。只在第一次调用时执行。

    失败时抛异常，由 detect_language() 统一转成结构化结果；
    这里不吞异常，是为了让「模型文件不存在」和「torch 没装」能被区分出来。
    """
    if _CACHE.get("model") is not None:
        return _CACHE

    try:
        import torch
        from torch import nn
    except ImportError as e:  # 没装 torch 时给出可执行的下一步，而不是裸 ImportError
        raise RuntimeError("需要 PyTorch 才能运行语种模型：pip install torch") from e

    path = Path(os.getenv("LANGID_MODEL") or DEFAULT_MODEL)
    if not path.exists():
        raise FileNotFoundError(
            f"模型文件不存在：{path}。"
            f"请把 langid_rnn_v8.pt 放到 models/ 目录，或设置环境变量 LANGID_MODEL 指向它。"
        )

    # 兼容 torch 2.6：默认 weights_only=True 后，旧写法会报错；
    # 这里显式写 True（本地可信文件），老版本 torch 不认识这个参数时再退回旧写法。
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        ckpt = torch.load(path, map_location="cpu")

    labels = list(ckpt.get("labels") or FALLBACK_LABELS)
    vocab = dict(ckpt["vocab"])
    maxlen = int(ckpt.get("maxlen", 40))
    embed_dim = int(ckpt.get("embed_dim", 64))
    hidden_dim = int(ckpt.get("hidden_dim", 64))

    # 只保留推理要用的结构；必须和训练时的 LangIDClassifier 完全一致，
    # 否则 state_dict 的键名对不上，load_state_dict 会直接报错。
    class _LangIDClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(len(vocab), embed_dim, padding_idx=0)
            self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
            self.norm = nn.LayerNorm(hidden_dim)
            self.dropout = nn.Dropout(0.3)
            self.fc = nn.Linear(hidden_dim, len(labels))

        def forward(self, x):
            mask = (x != 0).unsqueeze(-1)          # (B, L, 1)，补齐位为 False
            h, _ = self.rnn(self.embedding(x))     # (B, L, H)
            # 补齐位在池化前屏蔽掉：RNN 会把「一串 0」也读出一个状态，
            # 不屏蔽的话短句的表示会被补齐位稀释。
            h = h.masked_fill(~mask, -1e9)
            pooled = h.max(dim=1)[0]
            return self.fc(self.dropout(self.norm(pooled)))

    model = _LangIDClassifier()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    _CACHE.update(model=model, torch=torch, labels=labels, vocab=vocab,
                  maxlen=maxlen, path=str(path))
    return _CACHE


def warmup() -> None:
    """
    在主线程预加载模型。**必须在 mcp.run() / 启动服务之前调用。**

    实测坑：在 MCP 工具的 anyio 工作线程里首次 import torch / 加载模型会永久阻塞
    ——没有输出、不报错、也没有超时（客户端只看到调用一直不返回）。
    这不是模型的问题，也不是 MCP 的问题，而是「首次加载 torch 的线程环境」问题。
    解决方式不是加超时，而是把加载提到主线程：工具线程里只做推理。

    失败时吞掉异常：语种工具不可用，不应拖垮其他工具和整个 Agent。
    """
    try:
        _load_model()
    except Exception:
        pass


def detect_language(text: str) -> dict:
    """
    判断一段文本的语种。返回 {ok, content, error_type, latency_ms, data}。

    统一返回结构是这套工具层的约定：dispatch() 不认识具体工具，
    只知道「ok / content / error_type / latency_ms」四个字段。
    """
    started = time.perf_counter()
    result = {"ok": False, "content": "", "error_type": None,
              "latency_ms": 0, "data": None}

    text = str(text or "").strip()
    if len(text) < 3:
        result["content"] = messages.param_block(
            "detect_language", "text", "至少 3 个字符的原文", text,
            example='detect_language(text="El Banco Central elevó las tasas de interés.")',
        )
        return result

    try:
        ctx = _load_model()
    except FileNotFoundError as e:
        result.update(error_type="exec_error", content=messages.fail_block(
            "语种", str(e), next_steps=[
                "确认项目根目录下有 models/langid_rnn_v8.pt",
                "或设置环境变量 LANGID_MODEL 指向模型文件",
                "语种工具不可用不影响其他工具，先用别的工具回答",
            ]))
        return result
    except Exception as e:  # torch 没装 / checkpoint 损坏 / 版本不兼容
        result.update(error_type="exec_error", content=messages.fail_block(
            "语种", f"语种模型加载失败：{type(e).__name__}: {e}", next_steps=[
                "先单独运行 python tools/langid.py \"hello world\" 看真实报错",
                "确认 PyTorch 版本与 checkpoint 匹配",
                "仍失败就告知用户当前无法判断语种",
            ]))
        return result

    torch = ctx["torch"]
    labels, vocab, maxlen = ctx["labels"], ctx["vocab"], ctx["maxlen"]
    chars = _normalize(text)
    if not chars:
        result["content"] = messages.param_block(
            "detect_language", "text", "含字母的文本（当前只有数字/标点）", text,
            example='detect_language(text="Le prix des actions a augmenté.")',
        )
        return result

    ids = torch.tensor([_encode(text, vocab, maxlen)])
    with torch.no_grad():
        probs = torch.softmax(ctx["model"](ids), dim=1)[0]

    k = min(3, len(labels))
    top = probs.topk(k)
    top3 = [(labels[i], float(p)) for p, i in zip(top.values.tolist(), top.indices.tolist())]
    lang, conf = top3[0]
    truncated = len(chars) > maxlen

    notes = [
        "只支持 ar/en/es/hi/ja/pt/ru/zh 八种语言：法语、德语等不在表里的语言也会被"
        "强行归到最接近的一类，置信度可能很高，不能当成「它说是 en 就真是英语」。",
        "只判断语种，不翻译；也不代表文本内容真实。",
    ]
    if truncated:
        notes.append(f"文本超过 {maxlen} 个字符，只用前 {maxlen} 个字符判断，长文请分段。")
    if conf < 0.6:
        notes.append("置信度偏低：可能是短文本、混合语种，或不在支持列表里的语言。")

    result.update(
        ok=True,
        latency_ms=int((time.perf_counter() - started) * 1000),
        data={"lang": lang, "confidence": round(conf, 4),
              "top3": [[lab, round(p, 4)] for lab, p in top3],
              "model": Path(ctx["path"]).name, "truncated": truncated},
        content=messages.ok_block(
            "语种",
            f"{lang}（置信度 {conf:.3f}）",
            items=[
                "次选：" + " | ".join(f"{lab} {p:.3f}" for lab, p in top3[1:]) if k > 1 else "",
                f"判断依据：{len(chars)} 个字符"
                + (f"（超过 {maxlen}，已截断）" if truncated else ""),
            ],
            source=f"本地字符级 RNN 分类器 {Path(ctx['path']).name}（CPU 推理，无网络）",
            note="\n".join(notes),
        ),
    )
    return result


if __name__ == "__main__":  # 单独调试：python tools/langid.py "要判断的文本"
    import sys

    print(detect_language(" ".join(sys.argv[1:]) or "Hello world")["content"])

# -*- coding: utf-8 -*-
"""
文本匹配服务层 —— 把「模型」包装成「业务能调的三个接口」

为什么要单独做 service（教学价值）：
  训练脚本回答"模型能到多少分"，但业务方真正要的是三个动作：
    1. `match(a, b)`   两句话是不是同一个意思（**判重、意图归并**）
    2. `search(q, k)`  给一批文档，找出最像的 k 条（**召回**，这才是向量模型的杀手场景）
    3. `merge(events)` 一批事件里哪些其实是同一件事（**事件去重/聚类**，用并查集）
  这三件事恰好把"表示型模型可预计算向量"的优势讲透：
  只有 BiEncoder 能预先把文档编码成向量、然后毫秒级排序；CrossEncoder 做不到。

第四个教学点：**优雅降级**。
  课堂/学生机器上 checkpoint 不存在、CUDA 不可用、甚至没装 torch 都是常态。
  服务层绝不能因此崩掉 —— 它会退回"字符 Jaccard"这种零依赖算法继续给出答案，
  同时在返回值里显式标记 `degraded: true`，让调用方知道"这不是模型的真实水平"。
  **静默降级比崩溃更危险**：一份看起来正常但其实是基线分数的结果会被当成模型效果。

使用方式（作为库）：
  from service.match_service import MatchService
  svc = MatchService()                      # 自动找 checkpoint；找不到就降级
  svc.match("花呗可以推迟还款吗", "花呗能延后还款吗")
  svc.set_documents([{"id": "d1", "text": "..."}, ...])
  svc.search("花呗还款", k=3)
  svc.merge([{"id": "e1", "text": "..."}, ...], threshold_high=0.85, threshold_low=0.6)

命令行自检（在项目根目录下执行）：
  python service/match_service.py

依赖：
  pip install torch transformers      # 缺失时自动降级，不报错
  pip install faiss-cpu               # 可选：文档量大时用 FAISS 加速
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# ── 默认路径 ──────────────────────────────────────────────────────────────
ROOT        = Path(__file__).parent.parent
CKPT_DIR    = ROOT / "outputs" / "checkpoints"
DEFAULT_CKPT = CKPT_DIR / "biencoder_cosine_best.pt"

# 降级模式下使用的阈值（字符 Jaccard 的量纲与余弦不同，不能共用 0.53）
DEGRADED_THRESHOLD = 0.5


# ── 降级算法：字符 Jaccard（零依赖，一定能跑）────────────────────────────
def _char_jaccard(a: str, b: str) -> float:
    """
    字符集合的 Jaccard 系数。只在模型不可用时使用。

    为什么选它当兜底：
      纯 Python 实现、不需要任何库、对"只差几个字"的句子有一定判别力。
      它当然不懂语义 —— 这正是 `degraded: true` 要提醒调用方的事。
    """
    sa, sb = set(a or ""), set(b or "")
    if not sa and not sb:
        return 1.0
    union = len(sa | sb)
    return len(sa & sb) / union if union else 0.0


class MatchService:
    """
    文本匹配服务：match / search / merge 三接口 + 自动降级。

    参数：
      ckpt_path : BiEncoder checkpoint（默认 outputs/checkpoints/biencoder_cosine_best.pt）
      bert_path : 预训练 BERT 目录；None = 用 common.model_paths 自动解析
      device    : "cuda" / "cpu" / None（自动）
      use_faiss : True/False/None（None = 装了就用）
    """

    def __init__(self, ckpt_path=None, bert_path=None, device=None, use_faiss=None):
        self.ckpt_path = Path(ckpt_path) if ckpt_path else DEFAULT_CKPT
        self.bert_path = Path(bert_path) if bert_path else None
        self.device = device
        self.use_faiss = use_faiss

        self._model = None
        self._tokenizer = None
        self._torch = None
        self.max_length = 64
        self.threshold = 0.5
        self.model_name = "unavailable"

        # 降级状态（对外可查，也写进每个返回值）
        self.degraded = False
        self.degrade_reason = ""

        # 文档向量缓存：search() 的第一次调用会编码，之后复用
        self._docs = []
        self._doc_embs = None
        self._faiss_index = None

        self._load()

    # ══════════════════════════════════════════════════════════════════
    # 初始化 / 降级
    # ══════════════════════════════════════════════════════════════════
    def _load(self):
        """
        尝试加载模型；任何一步失败都**降级而不是抛异常**。

        故意用一个大 try 包住：
          真实部署里"模型文件坏了/版本不匹配/显存不够"都可能发生，
          业务方需要的是"降级但可用"，而不是 500 错误。
        """
        try:
            import torch                                    # noqa: F401
            from transformers import BertTokenizer

            from common.model import build_biencoder
            from common.model_paths import BERT_MODEL_DIR, resolve_model_path

            self._torch = torch
            if not self.ckpt_path.exists():
                raise FileNotFoundError(f"checkpoint 不存在：{self.ckpt_path}")

            bert_dir = self.bert_path or resolve_model_path(BERT_MODEL_DIR)
            device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.device = torch.device(device)

            # checkpoint 里存着训练时的结构参数（池化方式 / 层数）与最优阈值，
            # 一律读出来用 —— 写死会导致 load_state_dict 失败或阈值错配
            ckpt = torch.load(self.ckpt_path, map_location=self.device, weights_only=False)
            saved = ckpt.get("args", {})
            self.max_length = int(saved.get("max_length", 64))
            self.threshold  = float(ckpt.get("threshold", 0.5))

            self._tokenizer = BertTokenizer.from_pretrained(str(bert_dir))
            model = build_biencoder(
                bert_path=str(bert_dir),
                pool=saved.get("pool", "mean"),
                num_hidden_layers=saved.get("num_hidden_layers"),
            ).to(self.device)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            self._model = model
            self.model_name = (f"biencoder_{saved.get('loss', 'cosine')}"
                               f"(pool={saved.get('pool', 'mean')},"
                               f"layers={saved.get('num_hidden_layers', 12)})")
        except Exception as e:                              # 任何异常都降级
            self.degraded = True
            self.degrade_reason = f"{type(e).__name__}: {e}"
            self.model_name = "char_jaccard(fallback)"
            self.threshold = DEGRADED_THRESHOLD
            self._model = None

    def info(self) -> dict:
        """服务状态自检：谁在提供服务、有没有降级、阈值多少。"""
        return {
            "model": self.model_name,
            "degraded": self.degraded,
            "degrade_reason": self.degrade_reason,
            "threshold": round(self.threshold, 4),
            "device": str(self.device) if self.device else "n/a",
            "max_length": self.max_length,
            "n_documents": len(self._docs),
        }

    # ══════════════════════════════════════════════════════════════════
    # 向量编码
    # ══════════════════════════════════════════════════════════════════
    def _encode(self, texts: list[str]):
        """
        批量编码成 L2 归一化向量 [N, H]。

        归一化之后余弦相似度 == 点积，所以后面统一用矩阵乘算相似度，
        这也是 FAISS 用 IndexFlatIP（内积）就等价于余弦检索的原因。
        """
        if self._model is None:
            raise RuntimeError("模型未加载（已降级），不应调用 _encode")
        enc = self._tokenizer(
            list(texts),
            max_length=self.max_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        enc = {k: v.to(self.device) for k, v in enc.items() if k in
               ("input_ids", "attention_mask", "token_type_ids")}
        with self._torch.no_grad():
            return self._model.encode(**enc)      # [N, H]，已 L2 归一化

    # ══════════════════════════════════════════════════════════════════
    # 接口 1：match —— 两句话是否同义
    # ══════════════════════════════════════════════════════════════════
    def match(self, a: str, b: str, threshold: float | None = None) -> dict:
        """
        判断两句是否语义相同。

        返回：
          score    : 相似度（模型=余弦 0~1；降级=字符 Jaccard 0~1）
          label    : 1=相似 / 0=不相似（= score >= 阈值）
          model    : 本次实际用的方法名（一眼看出是不是降级了）
          threshold: 用的阈值
          degraded : 是否处于降级状态
        """
        thr = self.threshold if threshold is None else float(threshold)

        if self._model is not None:
            embs = self._encode([a, b])
            score = float((embs[0] * embs[1]).sum().item())   # 归一化后点积 = 余弦
        else:
            score = _char_jaccard(a, b)

        return {
            "score": round(score, 4),
            "label": int(score >= thr),
            "model": self.model_name,
            "threshold": round(thr, 4),
            "degraded": self.degraded,
        }

    # ══════════════════════════════════════════════════════════════════
    # 接口 2：search —— 从一批文档里找最像的 k 条
    # ══════════════════════════════════════════════════════════════════
    def set_documents(self, documents: list[dict]) -> None:
        """
        设置检索用的文档库。documents 形如 [{"id": "d1", "text": "..."}]。

        为什么单独一个方法而不是每次 search 都传：
          向量要**预先编码并缓存** —— 这正是 BiEncoder 相对 CrossEncoder 的核心优势。
          N 条文档只编码一次，之后每次查询只编码 query（1 次前向），
          复杂度从 O(N·L) 降到 O(L) + O(N) 的点积。
        """
        self._docs = [{"id": str(d.get("id", i)), "text": str(d.get("text", ""))}
                      for i, d in enumerate(documents)]
        self._doc_embs = None
        self._faiss_index = None
        if self._model is not None and self._docs:
            self._doc_embs = self._encode([d["text"] for d in self._docs])
            if self.use_faiss is not False:
                self._build_faiss()

    def _build_faiss(self):
        """可选：把文档向量塞进 FAISS 内积索引（归一化后内积=余弦）。装不上就跳过。"""
        try:
            import faiss
            index = faiss.IndexFlatIP(self._doc_embs.shape[1])
            index.add(self._doc_embs.cpu().numpy())
            self._faiss_index = index
        except Exception:
            self._faiss_index = None      # 没装 faiss 就走 numpy，功能完全一样只是慢一点

    def search(self, query: str, k: int = 5) -> list[dict]:
        """
        返回与 query 最相似的 k 条文档：`[{"id","score","rank"}, ...]`（rank 从 1 开始）。

        没有设置文档（或文档为空）时返回空列表而不是报错 —— 服务层对空输入要宽容。
        """
        if not self._docs:
            return []
        k = max(1, min(int(k), len(self._docs)))

        if self._doc_embs is None:        # 降级模式：没有向量，退回字面相似度
            scored = [(_char_jaccard(query, d["text"]), d["id"]) for d in self._docs]
        elif self._faiss_index is not None:
            q = self._encode([query]).cpu().numpy()
            sims, idx = self._faiss_index.search(q, k)
            scored = [(float(sims[0][i]), self._docs[int(idx[0][i])]["id"])
                      for i in range(len(idx[0]))]
        else:
            q = self._encode([query])                      # [1, H]
            sims = (self._doc_embs @ q[0]).cpu().tolist()  # 归一化后点积 = 余弦
            pairs = sorted(zip(sims, [d["id"] for d in self._docs]),
                           key=lambda x: x[0], reverse=True)
            scored = pairs[:k]

        return [{"id": doc_id, "score": round(float(s), 4), "rank": i + 1,
                 "degraded": self.degraded}
                for i, (s, doc_id) in enumerate(scored)]

    # ══════════════════════════════════════════════════════════════════
    # 接口 3：merge —— 事件去重（两两相似 + 并查集）
    # ══════════════════════════════════════════════════════════════════
    def merge(self, events: list[dict], threshold_high: float = 0.85,
              threshold_low: float = 0.60) -> dict:
        """
        把一批事件里"其实是同一件事"的合并成组。

        为什么要两个阈值（这是本接口最重要的设计）：
          自动合并**错一次代价很高**（两条不同公告被并成一条，信息就丢了）。
          所以分三档：
            score >= threshold_high           → 直接合并（自动）
            threshold_low <= score < high     → 不进组，但进 needs_review（人工过一眼）
            score < threshold_low             → 无关，忽略
          这就是工业上常见的「自动 + 人工复核」两段式，而不是一刀切。

        为什么用并查集（Union-Find）而不是两两配对后简单分组：
          "相似"不传递（A像B、B像C，但A不像C），两两配对会产生重复成员；
          并查集天然处理传递闭包，每条事件只会出现在一个组里，O(α(n)) 近乎常数。

        返回：
          groups       : [{"group_id", "members":[id...], "size"}]
          needs_review : [{"a","b","score"}]  需要人工确认的候选对
          thresholds   : 本次使用的两个阈值（写进结果，避免事后不知道用的哪档）
          degraded     : 是否降级
        """
        events = [{"id": str(e.get("id", i)), "text": str(e.get("text", ""))}
                  for i, e in enumerate(events)]
        n = len(events)
        result = {"groups": [], "needs_review": [], "degraded": self.degraded,
                  "thresholds": {"high": float(threshold_high), "low": float(threshold_low)}}
        if n == 0:
            return result

        # ── 一次性编码所有事件（不要在两重循环里反复编码，那是 N² 次前向）──
        if self._model is not None:
            embs = self._encode([e["text"] for e in events])
            sim_mat = (embs @ embs.T).cpu().numpy()      # [N, N] 余弦相似度矩阵
        else:
            sim_mat = None

        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]        # 路径压缩
                x = parent[x]
            return x

        def union(x: int, y: int) -> None:
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[ry] = rx

        for i in range(n):
            for j in range(i + 1, n):
                sim = (float(sim_mat[i][j]) if sim_mat is not None
                       else _char_jaccard(events[i]["text"], events[j]["text"]))
                if sim >= threshold_high:
                    union(i, j)                       # 足够像 → 直接合并
                elif sim >= threshold_low:
                    result["needs_review"].append({   # 中间地带 → 人工看
                        "a": events[i]["id"], "b": events[j]["id"],
                        "score": round(sim, 4),
                    })

        # 收集并查集的分组结果（组的顺序按"最小成员下标"排，保证输出稳定可复现）
        buckets: dict[int, list[int]] = {}
        for i in range(n):
            buckets.setdefault(find(i), []).append(i)
        groups = []
        for gid, members in enumerate(sorted(buckets.values(), key=lambda m: m[0]), 1):
            groups.append({
                "group_id": f"g{gid}",
                "members": [events[i]["id"] for i in members],
                "size": len(members),
            })
        result["groups"] = groups
        result["needs_review"].sort(key=lambda x: x["score"], reverse=True)
        return result


# ── 直接运行时做一次最小自检 ──────────────────────────────────────────────
if __name__ == "__main__":
    svc = MatchService()
    print("服务状态:", svc.info())
    print("match:", svc.match("花呗可以推迟一天还款", "花呗可以推迟还款期吗"))
    svc.set_documents([
        {"id": "d1", "text": "花呗可以分期还款吗"},
        {"id": "d2", "text": "借呗逾期了会有什么影响"},
    ])
    print("search:", svc.search("花呗分期", k=2))

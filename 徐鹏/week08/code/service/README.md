# service/ —— 把模型包装成业务能调的三个接口

**一句话定位**：`match(a, b)` / `search(query, k)` / `merge(events)` 三个接口 + **优雅降级**。

训练脚本回答"模型能到多少分"，业务方要的是"这两句是不是同一件事""从库里召回最像的 k 条"。
本目录就是把模型能力翻成业务语言的那一层。

## 怎么跑

```bash
# CLI demo：用 4 组同义对 + 2 条无关句，把 match / search / merge 全部跑一遍
python service/demo.py
python service/demo.py --k 3 --high 0.85 --low 0.60
python service/demo.py --ckpt outputs/checkpoints/biencoder_triplet_best.pt

# 作为库使用
python -c "from service.match_service import MatchService; s=MatchService(); print(s.info())"
```

## 三个接口

| 接口 | 签名 | 用途 | 返回 |
|---|---|---|---|
| `match` | `match(a, b) -> dict` | 判重 / 意图归并 | `{"score", "label", "model", "threshold", "degraded"}` |
| `search` | `search(query, k=5) -> list` | 向量召回 | `[{"id", "score", "rank", "degraded"}, ...]` |
| `merge` | `merge(events, threshold_high, threshold_low) -> dict` | 事件去重 / 聚类 | `{"groups": [...], "needs_review": [...], "thresholds", "degraded"}` |

`search` 需要先 `set_documents([{"id": ..., "text": ...}, ...])` —— 文档向量会被**缓存**，
之后每次查询只编码 query 一次。这正是 BiEncoder 相对 CrossEncoder 的核心优势：
**N 条文档只编码一次**（复杂度 O(L) 前向 + O(N) 点积，而不是 N 次前向）。

`merge` 用**并查集**处理"相似不传递"的问题（A≈B、B≈C 但 A≉C），保证每条事件只属于一个组；
并分三档处理：

```
score >= threshold_high        → 自动合并进同一组
threshold_low <= score < high  → 不合并，进 needs_review（人工过一眼）
score < threshold_low          → 忽略
```

为什么不一刀切：**自动合并错一次代价很高**（两条不同公告被并成一条，信息就丢了）。
"自动 + 人工复核"两段式是工业上的常见做法。

## 优雅降级（本目录最重要的工程点）

`MatchService` 在启动时尝试加载 checkpoint + BERT，任何一步失败都**不崩**：

| 触发条件 | 行为 |
|---|---|
| checkpoint 不存在 | 退回字符 Jaccard，`degraded=true` |
| `torch` / `transformers` 没装 | 同上 |
| CUDA 不可用 | 自动用 CPU（不算降级） |
| `faiss` 没装 | `search` 改用 numpy 点积（不算降级，只是慢一点） |

降级时 `match()` 返回 `"degraded": true`，`info()` 里能查到 `degrade_reason`。
**为什么要显式标记而不是静默降级**：一份看起来正常、实际是字符基线分数的结果，
会被当成"模型效果"写进汇报——这比直接报错危险得多。

## 文件

| 文件 | 职责 |
|---|---|
| `match_service.py` | 服务类：模型加载/降级、`match` / `search` / `merge` |
| `demo.py` | CLI demo：AFQMC 真实样本跑通三个接口并打印结果 |

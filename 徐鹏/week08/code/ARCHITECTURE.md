# ARCHITECTURE.md —— 文本匹配教学项目技术方案

## 一、项目定位

**场景：** 中文语义文本匹配（Semantic Text Matching）。

> 给定两句话，判断是否表达相同意思——搜索、FAQ、意图识别、去重、RAG 向量召回的核心子问题。

**教学目标：** 对比「表示型」与「交互型」两种 BERT 匹配范式，理解 **O(1) 预计算 vs O(N) 逐对前向** 的工程后果，
并建立一套可复现的评估口径（Acc / F1(weighted) / F1(正例) / 阈值）。

### 1.1 方案对比

| 维度 | BiEncoder（表示型） | CrossEncoder（交互型） | BM25（词面） | LLM API zero-shot |
|---|---|---|---|---|
| 输入 | A、B 各自编码 | `[CLS] A [SEP] B [SEP]` 联合编码 | 词频统计 | prompt 文本 |
| 输出 | 两向量 + 余弦 | 相关性 logits | 相似度分数 | 文本「是/否」 |
| 能否预计算 | **能**（离线建索引） | 不能 | 能（倒排索引） | 不能 |
| 在线复杂度 | O(1) ANN 检索 | O(N) 次前向 | O(候选) 打分 | O(N) 次 API 调用 |
| 精度（AFQMC） | F1(w) 0.6685 | F1(w) 0.6620 / Acc 0.6863 | F1(w) 0.6252 | 未在本机实测 |
| 训练成本 | 约 9~13 分钟（4 层） | 约 14 分钟（4 层） | 0 | 0 |
| 典型用途 | 大规模召回 | Top-100 精排 | 混合检索的一路 / 冷启动 | 冷启动、造标注数据 |

> 结论：**不是替代关系，是接力关系**。生产默认「BM25 + Bi 召回 + Cross 精排 + 阈值」。

---

## 二、整体流水线

```
原始数据（AFQMC JSONL）
   │
   ├─▶ baseline/  ── 编辑距离 / BM25 / TF-IDF+LinearSVC ──▶ outputs/logs/*_eval.json
   │
   ├─▶ biencoder/train.py  ── Cosine / Triplet ──▶ outputs/checkpoints/biencoder_*_best.pt
   │        │
   │        └─▶ biencoder/evaluate.py ──▶ 阈值搜索 + Acc/F1 ──▶ *_eval.json
   │
   ├─▶ crossencoder/train.py ── 二分类 CE ──▶ outputs/checkpoints/crossencoder_best.pt
   │        │
   │        └─▶ crossencoder/evaluate.py ──▶ argmax + Acc/F1 ──▶ crossencoder_eval.json
   │
   ├─▶ eval/compare_methods.py     ── 三路同 val 对比 ──▶ method_comparison.json + 图
   ├─▶ eval/eval_same_subset.py    ── 同一批 200 条复评 ──▶ 三列指标并列
   └─▶ eval/analyze_badcases.py    ── FP/FN × 高置信/临界 ──▶ badcase 图 + 样例
```

服务层 `service/match_service.py` 把训练好的模型包成 `match()` / `search()` / `merge()` 三个接口，
模型缺失时显式降级（`degraded: true`），不静默失败。

---

## 三、数据

| 项 | 数值 |
|---|---|
| 来源 | CLUE AFQMC（蚂蚁金融语义相似度，公开数据，课程学习用） |
| train / val / test | 34,334 / 4,316 / 3,861 |
| 正例占比 | train 30.8% / val 31.0% |
| 句对总长 | p50 25 / p95 46（单句 `max_length=64` 够用） |
| 泄漏检查 | train ∩ val 的 pair 级重叠 **0**；单句重叠 2.0%（不同配对，正常） |

**标签口径：** `label=1` 表示两句话语义相同（同一问题的两种问法），`label=0` 表示不同问题。
AFQMC 是众包标注，边界样本有噪声（见 Bad Case 一节），这本身是教学点。

---

## 四、BiEncoder（表示型）

### 4.1 结构

```
A ─▶ shared BERT(4 层) ─▶ mean pooling ─▶ dropout ─▶ L2 normalize ─▶ u
B ─▶ shared BERT(4 层) ─▶ mean pooling ─▶ dropout ─▶ L2 normalize ─▶ v
score = u · v          （归一化后内积 = 余弦）
```

- 共享权重（Siamese），参数 45.6M（4 层）。
- `pool` 支持 cls / mean / max；本任务默认 mean。
- `encode()` 内做 L2 归一化，因此 `cosine = dot`，FAISS 可用 `IndexFlatIP`。

### 4.2 训练目标

**CosineEmbeddingLoss**

```
正例（label=1）：loss = 1 − cos(u, v)
负例（label=0）：loss = max(0, cos(u, v) − margin)
```

**TripletLoss**

```
(a, p, n) → loss = max(0, d(a,p) − d(a,n) + margin)
d(x,y) = 欧氏距离（向量已 L2 归一化，与余弦单调相关）
```

负例构造（`common/data.py` 的 `TripletDataset`）：
1. 优先用「同一 anchor 在 label=0 对里的负例」；
2. 没有则从全局句池随机抽。

> 这是**离线随机/任务负例**，不是 BM25 难负例，也不是 in-batch 负例。
> 在本数据上实测：离线 BM25 难负例会使模型塌缩；in-batch 负例稳定 +1.5pp（见第六节与课后作业）。

### 4.3 训练配置

| 项 | 值 |
|---|---|
| 层数 | 4（课堂加速，约为 12 层的 1/3 时间） |
| batch / lr | 32 / 2e-5（头 1e-4，分层） |
| epochs | 3 |
| warmup | 10% |
| max_length | 64 |
| 阈值 | 验证集枚举 101 点，取 F1(w) 最高，存入 checkpoint |

---

## 五、CrossEncoder（交互型）

### 5.1 结构

```
[CLS] A [SEP] B [SEP] ─▶ BERT(4 层，全层跨文本 attention) ─▶ h[CLS] ─▶ Linear(768→2) ─▶ logits
```

- 每对样本一次完整前向；不能预计算。
- 输出二分类 logits，`argmax` 即预测，不需要阈值搜索。

### 5.2 训练配置

| 项 | 值 |
|---|---|
| 层数 / batch / lr | 4 / 32 / 2e-5（头 ×5） |
| epochs | 3 |
| max_length | 128（A+B 拼接） |
| 选点 | 默认按 F1(w) 选 checkpoint（可换 `--select_metric pos_f1`） |

> **1 epoch 会退化**：F1(w) 只有 0.5649，Acc 0.6905——模型先学会「全判负例」。
> 3 epoch 后 F1(w) 0.6620。用 1 epoch 下结论会得出方向性错误。

---

## 六、实验结果

> 条件：AFQMC val 4,316 条全量；4 层 BERT；3 epoch；seed 42；阈值在 val 上搜。

### 6.1 主表

| 方法 | Acc | F1(w) | F1(正例) | 决策方式 | 训练时间 |
|---|---:|---:|---:|---|---:|
| BiEncoder + CosineEmbeddingLoss | 0.6830 | **0.6685** | 0.4144 | threshold=0.55 | 791 s |
| BiEncoder + TripletLoss | 0.6571 | 0.6581 | **0.4527** | threshold=0.80 | 516 s |
| CrossEncoder + CrossEntropyLoss | **0.6863** | 0.6620 | 0.3760 | argmax | 836 s |
| BM25（词面基线） | 0.6307 | 0.6252 | 0.3739 | threshold=30.54 | 0 |
| TF-IDF + LinearSVC | 0.6490 | 0.6305 | 0.3404 | decision>−0.066 | 31 s |
| 编辑距离 | 0.6569 | 0.6210 | 0.2786 | threshold=0.45 | 0.7 s |
| 字符 Jaccard | 0.6374 | 0.6257 | 0.3536 | threshold=0.46 | 0.1 s |

**读法：**
- CrossEncoder Acc 最高，但 F1(w) 不是最高（0.6620 < 0.6685）——它守多数类更稳，Bi 的阈值切点更优。
- Triplet 的 F1(正例) 最高，但最优阈值 0.80（它只约束相对距离，不约束绝对量级）。
- BM25 只比 BERT 低约 4 个点（F1 正例 0.374 vs 0.414）——本任务的天花板更多在数据/标注。

### 6.2 逐 epoch（F1(w)）

| epoch | Cosine | Triplet | Cross |
|---|---|---|---|
| 1 | 0.6530 | 0.6466 | 0.5649 |
| 2 | 0.6682 | 0.6555 | 0.6620 |
| 3 | **0.6685** | **0.6581** | 0.6606 |

### 6.3 同批 200 条（seed=42，正例 31%）

| 方法 | Acc | F1(w) | F1(正例) |
|---|---:|---:|---:|
| BiEncoder-Cosine | 0.6450 | 0.6367 | 0.3826 |
| BiEncoder-Triplet | 0.6050 | 0.6104 | 0.3969 |
| CrossEncoder | **0.7000** | **0.6731** | 0.3878 |

### 6.4 配比与选点消融（CrossEncoder）

| 设置 | Acc | F1(w) | F1(正例) |
|---|---:|---:|---:|
| 默认·不均衡·按 F1(w) 选 | **0.7000** | **0.6731** | 0.3878 |
| 平衡 2500+2500 · 按 F1(正例) 选 | 0.6050 | 0.6173 | **0.4552** |
| 平衡 2500+2500 · 按 F1(w) 选 | 0.6450 | 0.5688 | 0.1013 |
| BiEncoder-Cosine · 平衡 2500+2500 | 0.6200 | 0.6076 | 0.3214 |

> **选点口径是巨大杠杆**：同一份平衡训练，按 F1(w) 选得 0.1013，按 F1(正例) 选得 0.4552。
> 不均衡任务报结论时必须写明「按什么指标选 checkpoint」。

---

## 七、Bad Case 分析

> BiEncoder-Cosine，threshold=0.55，val 全量 4,316 条。

| 错误类型 | 数量 | 占比 | 高置信（Δ>0.15） | 临界（Δ≤0.15） |
|---|---:|---:|---:|---:|
| FP 假阳性（判相似，实为不同） | 514 | 37.6% | 96 | 418 |
| FN 假阴性（判不同，实为相似） | 854 | 62.4% | 257 | 597 |
| 合计 | 1,368 | 31.7% | 353 | 1,015 |

**语言特征：**

| 特征 | FP | FN |
|---|---:|---:|
| 字符 Jaccard 均值 | 0.509 | 0.392 |

- FP 共性：词面高度重叠但语义不同（模板化句子、只差账号/数字）。
- FN 共性：换了说法、词面不重叠；临界 FN 占 597 条，调阈值可救一部分。
- 高置信错误（353 条）只能靠难负例、域内数据、更强模型，阈值救不了。

**典型样例：**
- FP 0.958：两条「蚂蚁借呗申请未通过」只差账号，标注为不相似——数据本身可疑。
- FP 0.927：「花呗能参加优惠活动吗」vs「花呗能参加购物优惠活动吗」——边界模糊。
- FN 0.47：「怎么提额」vs「额度怎么提高」——词面不重叠，语义相同。

---

## 八、优化方向

| 层面 | 方向 | 预期 |
|---|---|---|
| 数据 | 清洗边界标注噪声；同义改写增强 | 提升 F1(正例) 上限 |
| 负例 | in-batch 负例（batch 32/64） | F1(w) +1.5pp（实测，两个 seed 一致） |
| 模型 | 4→12 层；换 chinese-roberta-wwm-ext | 未实测，需学生自行对照 |
| 训练 | 平衡采样 + 按 F1(正例) 选点 | F1(正例) 0.3878 → 0.4552 |
| 检索 | Bi 召回 Top-100 → Cross 精排 → 阈值 | 兼顾规模与精度 |
| 工程 | 量化 / 蒸馏 CrossEncoder；FAISS 索引 | 降低在线延迟 |

---

## 九、关键工程决策与踩坑

| 问题 | 根因 | 解法 |
|---|---|---|
| 不均衡任务只报 weighted F1 | 负例占 69%，多数类托底 | 同时报 F1(正例)；`f1_score` 必须显式写 `average=` |
| 1 epoch 下结论 | 模型先学「全判负例」 | 至少 3 epoch，并交代训练预算 |
| 阈值写死 0.5 | BiEncoder 分数分布随模型/数据漂移 | 验证集搜 101 点，存进 checkpoint |
| checkpoint 选点未交代 | 同一训练按不同指标选，F1 差 35pp | 写明 `weighted_f1` 还是 `pos_f1` |
| Triplet 阈值偏高 | 只约束相对距离 | 阈值单独搜；不要套用 Cosine 的 0.55 |
| 换模型后维度不一致 | 不同 embedding 维度不同 | 索引与模型绑定；换模型重建索引 |
| offset/长度口径混乱 | 截断、padding 影响 | 统一 `max_length`，评估用同一 split |
| 模型目录不存在时报错含糊 | 相对路径层级不一致 | `common/model_paths.py` 向上逐级查找，报错列出候选路径 |

---

## 十、目录结构

```
code/
├── common/                  # 公共底座（数据/模型/阈值/评估/日志/路径）
├── baseline/                # 编辑距离、BM25、TF-IDF+LinearSVC
├── biencoder/               # BiEncoder 训练 + 评估
├── crossencoder/            # CrossEncoder 训练 + 评估
├── llm_api_zero_shot/       # LLM API zero-shot 对比（可选，需 API Key）
├── service/                 # match / search / merge + demo
├── eval/                    # 对比、同口径复评、Bad Case
├── tools/                   # 数据下载与探索
├── data/                    # AFQMC 数据
└── outputs/
    ├── checkpoints/         # 训练产物（本地生成，不随包发）
    ├── figures/             # 对比图 / 分布图
    └── logs/                # 训练日志三件套 + 评测 JSON
```

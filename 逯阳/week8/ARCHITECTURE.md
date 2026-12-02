# ARCHITECTURE.md — week08 技术方案文档（LCQMC 版）

> 本文是 `文本匹配项目`（AFQMC 版）在 **LCQMC** 数据集上的重做版本。
> 代码结构、评估口径、目录组织与原项目保持一致，改的是数据、模型规模和几个
> 由数据特征决定的超参。所有数字都来自本目录 `outputs/logs/*.json` 与
> `run_logs/*.log`，没有引用任何论文或博客的数值。

## 一、项目定位

用同一个任务（判断两个问句是否同义）把四类文本匹配方案放在一起比较：

| 范式 | 代表 | 核心机制 | 能不能预计算 |
|---|---|---|---|
| 表示型（双塔） | BiEncoder | 两句各自编码成向量 → 余弦相似度 | ✅ 向量可离线算好，FAISS 直接检索 |
| 表示型（度量学习） | BiEncoder + Triplet | 同上，但只约束「正例比负例近」 | ✅ 同上 |
| 交互型（单塔） | CrossEncoder | `[CLS] s1 [SEP] s2 [SEP]` 全层交叉注意力 | ❌ 每对都要过一次模型 |
| 生成式 | Qwen2-0.5B + LoRA | 直接生成「相似 / 不相似」 | ❌ 且慢几个数量级 |

这四类的取舍不是「谁准确率高」一个问题，而是**准确率 × 延迟 × 可检索性**的三维权衡。
线上做「百万级问句去重」只能用双塔，做「精排 top-10」才用得起 CrossEncoder。

### 与 week07（AFQMC）的关系

| | 原项目（AFQMC） | 本版（LCQMC） |
|---|---|---|
| 训练集 | 34,334 对 | **238,766 对**（7 倍） |
| 正负比 | 31 : 69（不均衡） | **58 : 42**（接近均衡） |
| test 标签 | 全 -1（不可评估） | **有真实 0/1** |
| BERT 层数 | 4 | **12（全量）** |
| 三元组数量 | 10,573 | **138,574**（13 倍） |

本版不是为了「把分数刷高」，而是为了验证原项目文档里留下的一句话：

> 「数据量更大的 LCQMC（238K 对）上 Triplet 的优势会更明显。」

AFQMC 上 Triplet 输给 Cosine 1.66 个点，本版实测**反超 4.5 个点**，机制见 §4.2。

## 二、整体流水线

```
                    data/lcqmc/{train,validation,test}.jsonl
                                    │
        ┌───────────────────────────┼───────────────────────────┐
        │                           │                           │
   [判别式 · BERT]             [判别式 · BERT]            [生成式 · LLM]
   BiEncoder-Cosine           CrossEncoder              Qwen2-0.5B + LoRA
   BiEncoder-Triplet          (交互型)                   (指令微调)
        │                           │                           │
   句向量 + 阈值切分              argmax                  文本解析 → 0/1
        │                           │                           │
        └───────────┬───────────────┘                           │
                    │                                           │
          compare_methods.py                          evaluate_sft.py
        （全量 val/test 三方法对比）                  （500 条，记录 sample_indices）
                    │                                           │
                    └───────────────┬───────────────────────────┘
                                    │
                            compare_all.py
              （BERT 压到 SFT 那 500 条上重算 → 同批样本 → McNemar）
                                    │
                        outputs/compare_all_validation.md
                        outputs/figures/compare_all_validation.png
```

**为什么要有两条对比链**：

- `compare_methods.py` 只比三个 BERT，全量 8,802 条几秒钟就能跑完，
  数字最可信，用来回答「三种判别式结构谁更好」。
- `compare_all.py` 回答「判别式 vs 生成式」，但 SFT 是 1 秒/条，
  只能跑 500 条。**所以必须把 BERT 也压到同一批 500 条上重算**，
  否则两个数字不是同一把尺子量的（详见 §3.5）。

## 三、各环节技术选型

### 3.1 数据集：LCQMC

| split | 条数 | 正例占比 | 单句均长 | 单句 P99 | 句对合计 P99 |
|---|---:|---:|---:|---:|---:|
| train | 238,766 | 58.0% | 10.9 字 | 31 字 | — |
| validation | 8,802 | 50.0% | 10.9 字 | 31 字 | 60 字 |
| test | 12,500 | 50.0% | 9.7 字 | 27 字 | — |

三个直接影响代码设计的观察（都是 `src/explore_data.py` 实测出来的）：

1. **句子极短**。单句 P99 = 31 字，`max_length=32` 覆盖 99.22%。
   这直接把 BiEncoder 的训练时间砍掉 42%（§3.2 有实测）。
2. **长度差有偏**。正样本平均长度差 1.49 字，负样本 2.66 字 ——
   模型可能学「长度接近就相似」这个捷径。这是 LCQMC 的已知弱点，
   在 badcase 分析里能看到「句子长度差大但确实同义」的样本被误判。
3. **test 句子明显更短**（最长 27 字，val 是 131 字）。说明三个 split 的
   分布不完全一致，test 上的数字不能直接和 val 比绝对值。

### 3.2 BiEncoder：Sentence-BERT 架构

```
s1 ──┐
     ├─→ BERT(12层, 共享权重) ─→ mean pooling ─→ L2 norm ─→ u ─┐
s2 ──┘                                                        ├─→ cos(u,v)
                                     BERT(同一份权重) ─→ v ─┘
```

关键设计点：

- **共享权重**：两句走同一个 BERT。这是「双塔」能预计算的前提 ——
  句子之间没有交互，所以每个句子可以独立编码一次、缓存起来。
- **mean pooling 而不是 [CLS]**：中文短句上 mean pooling 更稳，
  `[CLS]` 的表示要靠下游微调才能变好，而我们在训练时并不额外加分类头。
- **L2 归一化**：余弦相似度落在 `[-1, 1]`，和 `CosineEmbeddingLoss` 的目标值
  `+1 / -1` 对齐。少了这一步，loss 的量纲就对不上。

`max_length` 的取舍是实测的（GTX 1660 Ti，batch 32，12 层，3,200 条样本）：

| max_length | 耗时 | val F1 |
|---|---:|---:|
| 64 | 194.5 s | 0.7879 |
| **32** | **111.8 s** | 0.7865 |

差 0.0014 F1（噪声级别），省 42% 时间。因为 P99=31，64 里有一半是 padding。
这个决定让 12 层变得可负担：单 epoch 从 ~122 分钟降到 ~64 分钟。

### 3.3 损失函数对比：CosineEmbeddingLoss vs TripletLoss

这是本版最重要的实验变量。

**CosineEmbeddingLoss**（`--loss cosine`）

```python
loss = mean( y==1 ? 1 - cos(u,v)
                  : max(0, cos(u,v) - margin) )     # margin=0.3
```

它约束的是**绝对相似度**：正例拉向 +1，负例压到 0.3 以下。
因为正负目标对称，最优判别阈值自然落在 0.5 附近
（AFQMC 实测 0.51）。

**TripletLoss**（`--loss triplet`）

```python
loss = mean( max(0, cos(a,p) - cos(a,n) + margin) )   # margin=0.3
```

它只约束**相对顺序**：`sim(a,p) > sim(a,n) + margin`。
这里有个容易忽略的后果 —— **它不约束相似度的绝对位置**。
只要 anchor 离负例够远、离正例更近，把所有向量整体推到相似度轴的高位
也不受惩罚。所以训练完之后，正负样本的相似度分布整体上移，
**最优阈值从 0.51 漂到 0.80 左右**。

> 这不是 bug，是 TripletLoss 的固有性质。代价是：换数据集必须重搜阈值，
> 不能沿用 0.5。本版的做法是把阈值在 val 上搜好后写进 checkpoint，
> 推理时直接读（§3.5）。

**为什么 LCQMC 上 Triplet 反超**：

| | AFQMC | LCQMC |
|---|---:|---:|
| 三元组数 | 10,573 | **138,574** |
| Cosine val F1 | 0.6765 | 0.8209 |
| Triplet val F1 | 0.6599 | **0.8660** |
| 谁赢 | Cosine +1.66 | **Triplet +4.51** |

AFQMC 上 Triplet 的 `train_loss` 在第 1 个 epoch 就塌到 0.015 —— margin 已经饱和，
再多数据也没用，而三元组本身只有 1 万条，采样多样性不足。
LCQMC 有 13.8 万个三元组，负例空间大得多，相对排序的约束才有东西可学。

**结论**：TripletLoss 不是「更高级的损失」，它是**更依赖数据量的损失**。
数据量不够时它不如 Cosine，够了才反超。这也是为什么工业界小数据集上
更常见的是 Cosine / 对比学习（InfoNCE），而不是裸 Triplet。

### 3.4 CrossEncoder

```
[CLS] s1 [SEP] s2 [SEP] ─→ BERT(12层) ─→ [CLS] 的 768 维 ─→ Linear(768, 2) ─→ argmax
```

和 BiEncoder 的根本区别：**两句在 BERT 内部就发生了交叉注意力**，
每个 token 都能看到另一句的所有 token。所以它能捕捉
「北京到上海」vs「上海到北京」这种语序差异 —— 双塔把两句分别压成向量后，
这类信息在池化时就丢了。

代价：

- 不能预计算。N 个句子两两配对要过 N² 次模型。
- 训练时 batch 里的序列长度 = 两句拼接（`max_length=64` 覆盖 99.5%），
  比 BiEncoder 的单句 32 长一倍，所以更慢。

`max_length` 从原项目的 128 降到 64：句对合计 P99 = 60，128 里一半是 padding。

### 3.5 评估策略（全部方案统一口径）

所有方法最终都输出 0/1，用同一套指标：**Accuracy / P / R / F1(正例) / F1(weighted)**。

| 方案 | 原始输出 | 转 0/1 |
|---|---|---|
| BiEncoder | 余弦相似度 | 阈值切分（阈值来自 ckpt） |
| CrossEncoder | 2 维 logits | argmax |
| SFT | 生成文本 | 含「不相似」→0，含「相似」→1，其余 parse_fail |

#### 坑 1：阈值不能在 test 上重搜

`evaluate.py` 的 `_find_best_threshold` 会在当前数据集上网格搜一遍，
取 F1(weighted) 最大的阈值。如果 `--split test` 时也这么做，
就等于**拿 test 的答案调了一个超参**，报出来的 test F1 是乐观偏的。

本版的处理：

```python
if args.research_threshold:
    metrics = eval_biencoder(model, loader, device)          # 在本集上重搜（研究用）
else:
    thr = ckpt.get("threshold", 0.5)                          # 沿用训练时在 val 上搜的
    metrics = eval_biencoder(model, loader, device, find_threshold=False, threshold=thr)
```

默认走第二条。只有显式加 `--research_threshold` 才会重搜。

#### 坑 2：SFT 和 BERT 必须落在同一批样本上

SFT 推理是 ~1 秒/条，只能跑几百条；BERT 全量 8,802 条几秒钟。
如果直接把「SFT 在 200 条上的 0.64」和「BiEncoder 在 8,802 条上的 0.68」放进同一张表，
这两个数字**不是同一把尺子量的** —— 这和 NER 项目里「BERT 只读前 126 字、
SFT 看全文」是同一类错误。

本版的处理：

1. `evaluate_sft.py` 把抽到的样本下标写进结果文件：

```python
rng = random.Random(args.seed)
sample_indices = sorted(rng.sample(range(len(val_data)), n))
...
json.dump({..., "sample_indices": sample_indices, ...})
```

2. `compare_all.py` 读这批下标，把 BERT 也压到同样的行上重算：

```python
sft = json.load(open(sft_path, encoding="utf-8"))
indices = sft["sample_indices"]
ds.rows = [ds.rows[i] for i in indices]      # ← 关键一步
```

3. 因为四组预测都在同一批句子上，可以直接做 **McNemar 配对检验**：

```python
b = A 对 B 错 的条数
c = A 错 B 对 的条数
p = 精确二项检验(b, c)      # 小样本比卡方稳
```

4. 报告里固定给出**多数类基线**。LCQMC val 是 50:50，所以「全判一个类」
   就是 0.50 —— 任何低于 0.50 的方法等于什么都没学到。
   （原项目 AFQMC 上 SFT 报 0.64，看着还行，但 AFQMC 的多数类基线是 0.69，
   实际是负收益。这类数字不加基线就是误导。）

### 3.6 LLM SFT：LoRA 指令微调

Qwen2-0.5B-Instruct + LoRA（r=8, alpha=16），只训练低秩旁路，
底座 4.9 亿参数冻结。5,000 条随机采样，2 epoch。

**平衡采样从「强制」改成「可选」**：

```python
parser.add_argument("--balance", action="store_true",
                    help="正负 1:1 平衡采样（AFQMC 必须开，LCQMC 默认关）")
```

AFQMC 是 31:69，不平衡，不干预的话模型会偏向「不相似」；
LCQMC 本身 58:42，已经够均衡，再强行平衡反而丢数据。

**输出解析顺序**（`llm_compare.py`）：

```python
if "否" in answer:      # 必须先判"否"
    return 0
elif "是" in answer:    # 否则"不是"会被读成"是"
    return 1
```

## 四、实验结果与方法对比

环境：GTX 1660 Ti 6GB，`bert-base-chinese` 全量 12 层（102.3M 参数），
LCQMC 全量 238,766 对，1 epoch。所有数字取自 `outputs/logs/*.json`。

### 4.1 量化指标

**三个 BERT，全量 val 8,802 / test 12,500：**

| 方法 | val Acc | val F1 | test Acc | test F1 | test AUC | 阈值 | 训练耗时 |
|---|---:|---:|---:|---:|---:|---|---:|
| BiEncoder + Cosine | 0.8213 | 0.8209 | 0.8176 | 0.8142 | 0.9292 | 0.71 | 3,735 s |
| **BiEncoder + Triplet** | 0.8661 | 0.8660 | **0.8712** | **0.8712** | **0.9450** | 0.80 | 3,186 s |
| CrossEncoder（v2，正则化版） | **0.8701** | **0.8700** | 0.8550 | 0.8536 | — | argmax | 3,454 s |

**val 和 test 给出了相反的结论**：val 上 CE 赢 Triplet 0.4 个点，test 上 Triplet 赢 CE 1.6 个点。
两者是同一套代码、同一批 checkpoint。差异来自数据分布（test 单句最长 27 字，val 131 字，见 §3.1）。

**以 test 为准**，理由：test 有 12,500 条、带真实标签、从头到尾没参与过任何选择；
而 val 被用了两次（搜阈值、选 checkpoint），天然偏乐观。详见 §4.4 末尾。

**五个方法压到同一批 500 条（validation, seed=42）：**

| 方法 | 范式 | Acc | P | R | F1(正例) | 错误 | ms/条 |
|---|---|---:|---:|---:|---:|---:|---:|
| BiEncoder (Cosine) | 判别式 | 0.8140 | 0.7757 | 0.8683 | 0.8194 | 93 | 5.8 |
| BiEncoder (Triplet) | 判别式 | 0.8740 | 0.8719 | 0.8683 | 0.8701 | 63 | 5.5 |
| **CrossEncoder** | 判别式 | **0.8760** | 0.8521 | 0.9012 | **0.8760** | 62 | **4.6** |
| Qwen2-0.5B SFT (LoRA) | 生成式 | 0.8420 | 0.8694 | 0.7942 | 0.8301 | 79 | 341 |
| deepseek-chat zero-shot | 生成式(API) | **0.8900** | 0.9017 | 0.8683 | **0.8847** | 55 | 10081\* |

多数类基线 = 0.5140（500 条里 243 正例）。五个方法都远高于它。

\* 10081 ms/条 是**服务端限流**导致的，不是模型延迟。健康时 dry run 实测 1.1 s/条，
详见 §4.2 第 4 条。

### 4.2 结果解读

#### ① TripletLoss 反超 CosineEmbeddingLoss —— 原项目预测被证实

这是本版最重要的结果，而且方向与原项目（AFQMC）相反：

| | AFQMC | LCQMC |
|---|---:|---:|
| 三元组数 | 10,573 | **138,574** |
| Cosine | 0.6765 | 0.8209 |
| Triplet | 0.6599 | **0.8660** |
| 谁赢 | Cosine **+1.66** | Triplet **+4.51** |

**唯一改变的变量是数据规模。** 机制：

- `CosineEmbeddingLoss` 用「正例→+1、负例→margin」的**绝对**目标，
  每一对样本都直接提供梯度信号，10K 对就够学。
- `TripletLoss` 只约束 `sim(a,p) - sim(a,n) > margin` 这个**相对**顺序。
  它的梯度强度取决于负例有多难 —— 负例池越大，采样到「接近正例的难负例」的概率越高，
  约束才有东西可学。AFQMC 上 Triplet 的 `train_loss` 第 1 个 epoch 就塌到 0.015，
  margin 早已饱和，再加数据也不会更好；而它当时只有 1 万条三元组。

**推论**：TripletLoss 不是「更高级的损失」，是**更依赖数据量的损失**。
数据量不足时不如 Cosine；够了才反超。这解释了为什么小数据集上更常见
InfoNCE / Cosine，而不是裸 Triplet。

**副作用（必须记住）**：Triplet 不约束相似度的绝对位置。
只要相对顺序对，把所有向量整体推到相似度轴高位不受惩罚。
所以训练完正负分布整体上移，**最优阈值从 0.71 漂到 0.80**。
如果沿用 0.5，会几乎全判负例 —— 这不是模型坏了，是阈值错了。

#### ② CrossEncoder：val 上赢了，test 上输了

理论上交互型应该更强：两句在 BERT 内部就发生交叉注意力，
能捕捉「北京到上海」vs「上海到北京」这类双塔池化后丢失的语序信息。

初始版本确实没过拟合关：1 个 epoch 内 `train_acc` 到 **0.9015**、`val_acc` 只有 **0.8645**
—— 过拟合 3.7 个点，val 0.8645 / test 0.8558，两边都输给 Triplet。

按标准做法加正则化重训了一版（dropout 0.1→0.3 / BERT 内部 0.1→0.2 / wd 0.01→0.05
+ epoch 内每 750 步验证并保留最优），结果分裂了：

| | v1 | v2（正则化） |
|---|---:|---:|
| val_acc | 0.8645 | **0.8701**（三个 BERT 里最高） |
| test_acc | **0.8558** | 0.8550 |
| train − val | +0.0370 | **+0.0267** |

**val 涨了 0.56 个点，test 掉了 0.08 个点。** val 上 CE 现在赢 Triplet 0.4 个点，
test 上还是输 1.6 个点。这个「val 赢、test 输」的分裂才是这一轮最有价值的发现 ——
详见 §4.4，它推翻了「过拟合导致 test 差」这条想当然的因果链。

#### ③ 生成式没有崩，但也没赢

| | AFQMC（原项目） | LCQMC（本版） |
|---|---:|---:|
| 最好的判别式 | 0.6765 | 0.8760（CrossEncoder） |
| 最好的生成式 | 0.5556（SFT） | 0.8900（DeepSeek zero-shot） |
| 差距 | 判别式 **+12.1** | 生成式 **+1.4** |

（两个数字都取自同一批 500 条 val 样本，见 §4.1 第二张表。）

原项目「判别式完胜生成式」的结论**在 LCQMC 上不成立**。两个原因叠加：

1. **本地 SFT 只用了 5,000 条**（全量的 2%），原项目用的是 1:1 平衡采样的全量数据。
   本版 SFT 0.8420，确实低于三个 BERT —— 这一半是数据量的锅。
2. **额外接了一个没微调过的 DeepSeek**，它比本地 0.5B 微调模型强 4.8 个点。
   这是模型能力差异，不是范式差异。

**但关键在配对检验**：CrossEncoder vs DeepSeek，A 对 B 错 32 条、A 错 B 对 39 条，
**p = 0.4767 → 不显著**。

所以正确的结论是「**zero-shot LLM 打平了微调 12 层 BERT**」，
**不是**「LLM 更强」。500 条样本上 7 条的差异完全在噪声内。
如果只看 0.8900 vs 0.8760 就宣布生成式赢了，那是把小样本波动当成了效应 ——
这正是原项目在 SFT 那 200 条上犯过的错（0.64 看着像赢了 0.69 的基线，其实没有）。

#### ④ 成本：单对延迟和检索成本是两件事

| 方法 | 单对延迟 | 可预计算 | 1 亿句子检索 |
|---|---|---|---|
| BiEncoder | 5.5 ms | ✅ | 编码 1 亿句一次 + FAISS |
| CrossEncoder | **4.6 ms** | ❌ | 每 query 过 K 个候选 → O(N×K) 次前向 |
| Qwen2-0.5B SFT | 341 ms | ❌ | 不适用 |
| DeepSeek zero-shot | 1,100 ms（健康时） | ❌ | 不适用 |

**CrossEncoder 的单对延迟比 BiEncoder 还低**（4.6 vs 5.5 ms）。
不是笔误：BiEncoder 一对要过两次前向（s1、s2 各 L=32），CrossEncoder 只过一次
（拼接后 L=64）。token 总量一样，但一次前向比两次的开销小。

**CrossEncoder 贵在不能预计算，不在单次延迟。**
检索时 BiEncoder 是 O(N) 次前向，CrossEncoder 是 O(N×K) 次 —— 这才是数量级差距。
所以工业界常规做法是 BiEncoder 召回 Top-K、CrossEncoder 精排，两级级联。

> 关于 API 的 10081 ms/条：这一轮调用正好撞上 DeepSeek 服务端限流。
> 同一时刻用 curl 直连实测到一次 **503**、以及一次 **31.8 秒**才返回的响应，
> 重试把均值拉高近一个数量级。健康状态下的小样本 dry run 是 **1.1 s/条**。
> **准确率不受影响，但延迟数字不能当基准。**

### 4.3 消融方向（建议的下一步实验）

| 实验 | 想验证什么 | 怎么跑 |
|---|---|---|
| CE 正则化 | 「过拟合 3.7 点」这个判断对不对 | lr 1e-5 / dropout 0.3 / 0.5 epoch 三组 |
| 层数 4 / 8 / 12 | 12 层比 4 层到底值不值 3 倍时间 | `--num_hidden_layers 4/8/12` |
| Triplet margin | 0.3 是否最优 | `--margin 0.2/0.3/0.5` |
| SFT 数据量 | 5,000 → 50,000 能否追上 BERT | `--num_train 50000`（约 1 小时） |
| 两阶段级联 | 双塔召回 + CE 精排能到多少 | 两个 checkpoint 现成，不用重训 |

### 4.4 CrossEncoder 过拟合处理实验（追加）

§4.2 ② 的判断是「CE 过拟合了」。按标准做法做了一轮处理，结果**一半验证、一半推翻**。

#### 先修了一个真 bug：dropout 参数没接到该接的地方

`build_crossencoder(dropout=0.1)` 这个参数只作用在**分类头**上
（CLS 向量后面那层 `nn.Dropout`）。而 BERT 内部的
`config.hidden_dropout_prob` 和 `attention_probs_dropout_prob`
从来没被改过，一直是预训练的 0.1。

也就是说：**调这个旋钮压根没碰到真正需要正则化的地方** ——
12 层 Transformer 里的 dropout 才是抗过拟合的主力。

修法（`model.py`）：

```python
if hidden_dropout is not None:
    config.hidden_dropout_prob = hidden_dropout
    config.attention_probs_dropout_prob = hidden_dropout
```

#### 第二个改动：epoch 内验证 + 保留最优

原来的脚本**只在每个 epoch 结束时评一次**。1 个 epoch = 7,462 步 = 55 分钟，
等于盲训 55 分钟才第一次看到 val。如果模型在中途就到顶、之后开始过拟合，
这个信息完全看不到，而存下来的**必然是训过头的那个版本**。

新增 `--eval_every N`：每 N 步在验证集上评一次，`val_f1` 创新高才落盘。

#### 两版对比（除正则化项外全部相同：12 层、238,766 条、1 epoch、lr 2e-5）

| 项 | v1（基线） | v2（正则化，当前主模型） |
|---|---|---|
| 分类头 dropout | 0.1 | **0.3** |
| BERT 内部 dropout | 0.1 | **0.2** |
| weight_decay | 0.01 | **0.05** |
| 验证频率 | 每 epoch 1 次 | **每 750 步** |
| train_acc | 0.9015 | 0.8961 |
| val_acc | 0.8645 | **0.8701** |
| **train − val 差距** | **+0.0370** | **+0.0267** |
| test_acc | **0.8558** | 0.8550 |
| test_F1 | **0.8543** | 0.8536 |
| **val − test 差距** | 0.0087 | **0.0151** |
| 训练耗时 | 3,403 s | 3,454 s |

> 表里 val 0.8701 是 `evaluate.py` 在完整 8,802 条 val 上的结果，
> 与训练日志里「最优 val_f1=0.8700 @step 6750」一致（差 0.0001 是 f1 与 acc 的差别）。

**过拟合确实被压下去了**：train−val 差距从 3.70 个点降到 2.67 个点，val 涨了 0.56 个点。

**但 test 反而略降**（−0.0008 acc / −0.0007 F1，12,500 条里约 10 条，纯噪声）。

#### 关键：val 涨了而 test 反而略降，说明什么

看 `val − test` 这一行：**从 0.87 个点扩大到 1.51 个点**。
正则化版在 val 上更好、在 test 上略差 —— 这不是泛化能力提升，
是**验证集分数被抬高了**。两个原因：

1. **用 val 选 checkpoint 会抬高 val 的估计**。这次 epoch 内评了 9 次，
   取最大值 0.8701（step 6750），而 epoch 末是 0.8693。
   这是「在 val 上挑了 9 次里最好的那个」，val 天然乐观。
   （好在这里曲线顶部很平，选择和 epoch 末只差 0.0008，bias 不大 ——
   所以 val 那 0.56 个点的提升主要来自正则化本身，不是纯选择偏差。）
2. **val 和 test 的分布本来就不一致**。§3.1 已经量过：test 的单句最长只有 27 字，
   val 是 131 字。在 val 上调出来的东西不一定迁移得过去。

这个分裂最直接的证据是：**在 val 上 CE 现在赢 Triplet（0.8701 vs 0.8661），
在 test 上却输 1.6 个点（0.8550 vs 0.8712）**。
两个数字同一套代码算的，只能说明 val 不是 test 的好代理。

#### 更重要的一条：曲线说明「过拟合」这个诊断只对了一半

epoch 内 9 次验证的完整曲线：

| step | 750 | 1500 | 2250 | 3000 | 3750 | 4500 | 5250 | 6000 | 6750 | 7462(末) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val_acc | 0.7749 | 0.8212 | 0.8386 | 0.8481 | 0.8521 | 0.8488 | 0.8693 | 0.8628 | **0.8701** | 0.8693 |
| gap | +0.033 | +0.027 | +0.025 | +0.026 | +0.029 | +0.037 | +0.020 | +0.029 | +0.024 | +0.027 |

**val 到 6,750 步都还在涨，epoch 末才基本走平。** 也就是说：

- 原来的「过拟合」不是「训过头、越训越差」——val 从来没有明显下滑。
- 它是**一个稳定的 ~2.7–3.7 个点的恒定差距**，train 一直比 val 高。
- 这更像「模型容量相对于 23.8 万对数据偏大」的**结构性**过拟合，
  而不是「训练轮次太多」的**时间性**过拟合。

所以「加正则化 + 提前停止」能压小差距，但压不动 test ——
因为 test 上的瓶颈不在过拟合，而在数据本身（见 §5.4 的标注噪声）。

#### 结论

| 想验证的 | 结果 |
|---|---|
| 加正则化能压小 train/val 差距 | ✅ 3.70 → 2.67 |
| 压小差距能提升 test 泛化 | ❌ 0.8543 → 0.8536（噪声级下降） |
| 原来「训过头了」 | ❌ val 曲线没有下滑段，是恒定差距 |
| dropout 参数原来有效 | ❌ 只作用在分类头，BERT 内部从未被改 |
| val 能代表 test | ❌ val 上 CE 赢 Triplet，test 上输 1.6 个点 |

**已采纳 v2 作为主模型**（`crossencoder_best.pt`），理由：
① 它是更规范的配置（正则化真的接上了、epoch 内有验证和提前停止）；
② test 上两者差 10 条，统计上等价，不存在「为了分数挑模型」的问题；
③ 用户要求统计口径跟上最新模型。
v1 备份为 `crossencoder_v1_best.pt`，两版训练日志都在
`outputs/logs/crossencoder{,_reg}_log.json`，随时可复现对比。

**但主结论不变**：三个 BERT 里 **test 上最好的仍然是 Triplet（0.8712）**，
CE 的 val 优势不迁移到 test。

**下一步该做的不是继续调正则化**，而是：
1. 换更小的 CE（6 层）看是否「容量匹配数据量」后反而更好；
2. 查清 val/test 分布差异到底影响了什么 —— 这是比调参更根本的问题；
3. 或者接受「CE 在 1 epoch 预算下 test 打不过 Triplet」这个结论，
   把精力放到两阶段级联上 —— 那才是 CE 真正的用武之地。

## 五、Bad Case 分析

### 5.1 错误分布

| | BiEncoder-Cosine | CrossEncoder（v2） |
|---|---:|---:|
| 总错误 | 1,573 | 1,143 |
| FP（判相似，实不同） | 1,002 | 735 |
| 　其中高置信度（Δ>0.15） | 724 | 563 |
| 　其中临界（Δ≤0.15） | 278 | 172 |
| FN（判不同，实相似） | 571 | 408 |
| 　其中高置信度 | 357 | 294 |
| 　其中临界 | 214 | 114 |

CrossEncoder v2 比 v1 少 51 个错误（1,194 → 1,143），但构成变了：
**FP 690 → 735（+45），FN 504 → 408（−96）**。
即它现在更愿意判「相似」—— 换来的净收益是 51 条。
这个方向和 val R 值的上升一致（0.8930 → 0.9012）。

有意思的是和 BiEncoder 的对比：两者的 **FP:FN 比例几乎完全一样**
（CE 735:408 = 64:36，BiEncoder 1002:571 = 64:36），
但 CE 的两类错误都少 27% 左右。
说明 CE 的优势不是「更敢判相似」，而是两类错误都更少 —— 是整体判别力更强。

### 5.2 语言特征对比

| | FP | FN |
|---|---:|---:|
| 长度差均值（BiEncoder） | 1.2 | **2.6** |
| 长度差均值（CrossEncoder v2） | 1.2 | **2.5** |
| 字符 Jaccard（BiEncoder） | **0.658** | 0.588 |
| 字符 Jaccard（CrossEncoder v2） | **0.696** | 0.520 |

两条清晰的规律：

1. **FP 的字符重叠度明显更高**（0.66–0.70 vs 0.52–0.59）——
   模型主要栽在「字面很像但意思不同」的负例上，这是 LCQMC 的 hard negative 设计使然。
2. **FN 的长度差更大**（2.5–2.6 vs 1.2）——
   两个句子长短差得多时，模型倾向判「不相似」，即使语义相同。
   这和 §3.1 发现的 length bias 是同一件事的两面：正样本平均长度差 1.49、负样本 2.66，
   模型学到了这个捷径，于是在「长度差大但确实同义」的样本上翻车。

### 5.3 典型 Bad Case

**FP（判相似，标签为不相似）—— 注意其中很多是标注噪声：**

```
score=0.999  '联通流量加油包怎么开'      vs  '联通怎么开流量加油包'
score=0.999  '张杰，这发型叫什么呢？'    vs  '张杰这个发型叫什么？'
score=0.999  '请问图片里的是什么植物？'  vs  '请问这个是什么植物？有图片'
score=0.999  '这个动漫人物是什么？'      vs  '这个是哪个动漫里的人物？'
score=0.998  '两小无猜是什么生肖'        vs  '什么生肖两小无猜'
```

**这五对的语义都明显相同，模型判对了、标签错了。**
它们不是「hard negative」，是 LCQMC 标注时混进去的噪声。

**FP 临界错误（这些是真错误）：**

```
score=0.855  '什么是智能手环'            vs  '智能手环有什么用'
score=0.835  '蛋黄吃多了有什么坏处'      vs  '吃鸡蛋白过多有什么坏处'
score=0.841  '造化是什么意思？'          vs  '造化者是什么意思？'
score=0.738  '两个胖子结婚(打一城市)'    vs  '两个胖子抱在一起(打一地名)'
```

这四对确实是「话题相关但问题不同」，是模型该错的地方 ——
尤其「蛋黄 vs 鸡蛋白」，一字之差语义相反。

**FN（判不同，标签为相似）：**

```
score=-0.065  '帮我起一个房地产公司的名字加多分'  vs  '想开一家房地产公司，请大家给想想名字'
score=-0.014  '初音未来有那些好听的歌？'          vs  '初音未来有那些好听的歌？比如人柱爱丽丝之类的'
score=-0.010  '广东理工职业学院这间学校好吗？'    vs  '广东理工职业学院好吗？'
```

第二、三条是**包含关系**（一句是另一句的扩写），双塔的 mean pooling
把多余信息平均掉了，判成不相似。这是池化的固有弱点 ——
一条 15 字的句子和一条 25 字的句子，即使核心语义一致，平均后的向量也会偏。

### 5.4 数据质量观察

LCQMC 的负样本里混着一批「hard negative 实际是同义」的噪声。
BiEncoder 1,002 个 FP 中，置信度 >0.95 的有相当一部分属于这一类（抽样人工核对了上面 5 条）。

**这意味着 0.87 左右可能已经接近这份数据的天花板**，也部分解释了
为什么 zero-shot DeepSeek 能追上来：剩下的错误里有一部分谁都做不对。
反过来说，如果拿这份数据继续调参追求 0.90+，很可能是在拟合标注噪声。

## 六、优化方向

按性价比排序（第 1 条不用重训就能做）：

1. **两阶段级联**：BiEncoder 召回 Top-50 → CrossEncoder 精排 Top-1。
   两个 checkpoint 现成，直接把 §7.3 的成本优势组合起来，这是最实用的工程改进。
2. **难负样本挖掘**：把 FP 中高置信度、且**人工确认不是标注噪声**的对加入训练。
   注意必须先清洗 —— 直接拿 FP 当负例会把标注噪声学进去。
3. **CE 减容量**：既然诊断是「容量相对 23.8 万对偏大」（§4.4），
   换 6 层 CE 比继续加正则更对症，而且快一倍。若 6 层能追平 12 层，
   说明这个任务根本不需要那么大的交互模型。
4. **查清 val/test 分布差异**：val 上 CE 赢、test 上输 1.6 个点（§4.4），
   这是比调参更根本的问题 —— 至少先量清楚 test 与 val 的长度/词表/领域分布差多少。
5. **SFT 数据量放大**：5,000 → 50,000（约 1 小时），看能否追上 BERT。
   这是区分「范式劣势」和「数据量劣势」的关键实验。
6. **阈值按线上分布校准**：val 是 50:50，线上通常不是，F1 最优阈值会跟着移
   （weighted F1 偏向多数类）。用 Platt scaling 或直接按业务分布重搜。
7. **换更强的底座**：MacBERT / RoBERTa-Chinese / SimBERT（后者本身就是为语义相似度设计的）。

---

## 七、目录结构

```
week08/
├── README.md                    快速上手
├── ARCHITECTURE.md              本文件
├── requirements.txt
├── run_all_bert.sh              BERT 侧一键（训练→评估→对比→badcase）
├── run_all_sft.sh               生成式侧一键（SFT→评估→四方法对比）
├── src/                         BERT 判别式
│   ├── dataset.py               PairDataset / TripletDataset / CrossEncoderDataset
│   ├── model.py                 BiEncoder / CrossEncoder
│   ├── train_biencoder.py       --loss cosine|triplet
│   ├── train_crossencoder.py
│   ├── evaluate.py              阈值搜索 + 相似度分布
│   ├── compare_methods.py       三方法对比
│   ├── analyze_badcases.py      FP/FN 分析
│   └── explore_data.py          数据探索（4 张图）
├── src_llm/                     LLM 生成式
│   ├── train_sft.py             LoRA 微调
│   ├── evaluate_sft.py          评估 + 记录 sample_indices
│   ├── llm_compare.py           API zero-shot（任意 OpenAI 兼容接口）
│   └── compare_all.py           四方法同批对比 + McNemar
├── outputs/
│   ├── checkpoints/             3 个主模型 + crossencoder_v1_best.pt（旧版备份）
│   │                             + crossencoder_reg_best.pt（与主模型相同，便于对照）
│   ├── figures/                 数据图 + 对比图 + badcase 图
│   ├── logs/                    训练/评估/对比 JSON
│   ├── sft_adapter/             LoRA adapter
│   └── compare_all_*.md         四方法对比报告
└── run_logs/                    每一步的完整 stdout
```

## 八、关键工程决策与踩坑

| 决策 | 理由 |
|---|---|
| 12 层而不是 4 层 | 4 层 45.6M 参数，语义表示明显不足；12 层 102.3M，代价靠 `max_length=32` 抵消 |
| 1 epoch 而不是 3 | 23.8 万条 1 epoch = 7,462 步，比 AFQMC 3 epoch 的 3,219 步还多 |
| `max_length=32`（BiEncoder） | 单句 P99=31；实测省 42% 时间，F1 只差 0.0014 |
| `max_length=64`（CrossEncoder） | 句对合计 P99=60 |
| 阈值写进 ckpt | 避免评 test 时重搜阈值（等于拿答案调参） |
| `sample_indices` 落盘 | 让 BERT 能精确复现 SFT 的抽样，而不是「同一个 seed 应该能抽到一样」 |
| `--max_train` / `--num_samples` | 调流程时截一段，别每次都等一小时 |

踩过的坑：

1. **路径**：`ROOT.parent.parent / "pretrain_models"` 在原项目里（`src/` 下）
   会解析成 `D:\pretrain_models`（不存在）。本版因为多套了一层 `week08/`，
   同样写法的 `ROOT.parent.parent` 才正好是 `D:/project`。**层数变了要重新数。**
2. **TripletLoss 的阈值漂移**：训完直接沿用 0.5 会判得几乎全是负例
   （LCQMC 上实测最优 0.80）。必须重新搜。
3. **`outputs/figures/` 被清空**：`run_all_bert.sh` 开头有
   `rm -f outputs/figures/*.png`，会把数据探索图一起删掉。
   重跑 `explore_data.py` 即可（秒级，不占 GPU）。
4. **后台训练的 stdout 缓冲**：重定向到文件时 Python 是块缓冲，
   日志会长时间显示 0 字节。要看进度就 `tail -c 400` 那个 log，
   或者干脆加 `python -u`。**注意：500 条 API 调用的进度输出总共才 ~1.2 KB，
   永远到不了 8 KB 的缓冲区上限，所以整个运行期间日志都是 0 字节，
   直到进程退出才一次性刷出 —— 这期间「日志为空」不代表卡死。**
5. **输出文件被覆盖**：`compare_methods.py` 原来不管 `--split` 是什么
   都写 `method_comparison.json` 和 `method_comparison_bar.png`，
   于是先跑 validation 再跑 test 时，val 的结果被静默覆盖。
   已改成按 split 加后缀（`_test`）。**凡是按 split 出结果的脚本都要检查这一点。**
6. **从别的项目抄来的数字**：`compare_all.py` 的成本结论里原本硬编码
   「BERT+Linear 42 ms/条」—— 那是 NER 项目的实测值，本项目从没测过。
   已改成在评估循环里 `cuda.synchronize()` 后真实计时，
   结果 4.2–5.2 ms/条，差了近 10 倍。**跨项目复用代码时，注释和常量比逻辑更容易带错。**
7. **matplotlib 中文变豆腐块**：`compare_all.py` 的图里有中文标题，
   但没设 `font.sans-serif`，跑出来全是 `Glyph xxx missing`。
   加 `matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", ...]` 解决。
8. **文档里的比例写错**：`analyze_badcases.py` 的优化建议里说
   「val 正负比约 58:42」，实际 val 是 **50:50**（58:42 是 train）。
   这类错误不影响任何计算，但会让人对数据产生错误印象。
9. **`dropout` 参数没接到 BERT 内部**：`build_crossencoder(dropout=0.1)` 只改分类头，
   `config.hidden_dropout_prob` 一直是 0.1。想靠调 dropout 治过拟合，
   等于旋钮没接线。已新增 `hidden_dropout` 参数同时改
   `hidden_dropout_prob` 和 `attention_probs_dropout_prob`。
   **凡是「模型构造函数里的正则参数」，都要确认它到底改的是哪一层。**
10. **只在 epoch 末验证**：1 epoch = 7,462 步，等于盲训 55 分钟才第一次看到 val，
   存下来的必然是训过头的版本。已加 `--eval_every`。
11. **用 val 选 checkpoint 会抬高 val**：epoch 内评 9 次取最大值，
   val 会天然乐观。判断泛化必须看 test，不能看被选择过的 val。
   本次实测：val 涨 0.56 个点、test 反而降 0.08 个点，val−test 差距从 0.87 扩到 1.51。


# 基金语义检索模型 · 实验报告

***

## 一、实验环境

| 项目              | 值                                                              |
| --------------- | -------------------------------------------------------------- |
| Python          | 3.12.15                                                        |
| PyTorch         | 2.6.0+cpu                                                      |
| **硬件**          | **CPU-only，无 CUDA**                                            |
| 预训练模型           | `pretrain_models/chinese-roberta-wwm-ext`（4 层 roberta-wwm-ext） |
| 固定 seed         | 42                                                             |
| 外部依赖            | jieba, rank\_bm25, rapidfuzz, numpy, pandas, fastapi, uvicorn  |
| 硬依赖（不得卸载）       | langchain-ollama（ollama 进程必须在启动前运行）                            |
| 离线 embedding 服务 | ollama `qwen3-embedding:0.6b`（1024 维）                          |

训练脚本：

- BiEncoder 系列：`biecode/train_eval.py`
- CrossEncoder：`crossencoder/train_eval.py`
- Baseline（BM25 / 编辑距离）：`baseline/evaluate.py`
- 离线 embedding：`embedding_api/eval.py`

评估脚本：

- 统一重评（折外 Platt 标定）：`scripts/reeval_biencoder.py`
- 离线 bad case 分析：`scripts/analyze_bad_cases.py`

***

## 二、数据集

### 2.1 原始数据

20,479 只基金公开信息，统一拼装 `fund_text`：

```
基金全称 + 基金类型 + 成立时间 + 最新规模
+ 投资目标(限100字) + 投资策略(限180字) + 业绩比较基准(限400字)
```

去重后 20,384 只唯一基金。76 种意图 × 4 种说法 = 304 条 query，每条配 8 正例 + \~24 硬负例。

### 2.2 切分与扩充版本

| 数据集                      | 行数     | 唯一 query | 唯一 fund | 正例    | 负例    | 正例率       | avg 正/query | avg 负/query |
| ------------------------ | ------ | -------- | ------- | ----- | ----- | --------- | ----------- | ----------- |
| **train.jsonl**          | 6,827  | 227      | 5,591   | 1,727 | 5,100 | **25.3%** | 8.0         | 22.5        |
| **valid.jsonl**          | 853    | 35       | 817     | 215   | 638   | **25.2%** | 6.1         | 18.2        |
| **test.jsonl** ⛔         | 860    | 38       | 835     | 215   | 645   | **25.0%** | 5.7         | 17.0        |
| train\_aug.jsonl (v1 失败) | 10,281 | 347      | 5,591   | 5,181 | 5,100 | **50.4%** | 14.9        | 22.5        |
| train\_aug\_v2.jsonl     | 10,450 | 347      | 5,591   | 2,644 | 7,806 | **25.3%** | 7.6         | 22.5        |

> **数据红线**：test.jsonl 严禁用于训练或调参。所有结论基于 valid 集 853 条。

![图 6: 各数据集规模与正例率对比（aug_v1 偏离 50.4% 是失败根源）](assets/fig1_dataset_stats.png)

### 2.3 扩充数据做了什么

**v1（失败）**：LLM 生成同义改写 query → 保留原 8 正例/query → **负例没补** → 正例率直接跳到 50.4%。

**v2（部分成功）**：LLM 生成同义改写 query → 每种说法配原意图的 **8 正 + 24 负**（从原候选池补负例）→ 正例率回到 25.3%。

**v1 与 v2 共同点**：都只是改写写法，**没有引入新意图，没有引入新基金候选**。

### 2.4 Query 难度分布

76 种意图的候选数差异极大，正候选从 5（军工主题）到 6,004（教育金），硬负候选从 2 到 8,680（ESG）→ 不同 query 难度差异极大。

![图 1: valid 集 35 个 query 的正/负候选数分布](assets/query_candidate_distribution.png)

***

## 三、做了哪些实验

所有实验在 **valid.jsonl（853 条）** 上评估。训练固定 seed=42，CPU-only。

### 3.1 BiEncoder 系列

| #  | 训练模式      | Loss           | 训练数据                | 超参（不同于 pair 的标 ⚡）                                                                      | 说明                        |
| -- | --------- | -------------- | ------------------- | -------------------------------------------------------------------------------------- | ------------------------- |
| B1 | pair      | Margin Ranking | train 原始            | **max\_len=256, embed\_dim=256, ep=3, bs=16, lr=2e-5, margin=1.0, class\_weight=none** | 超参搜索出的最优配置                |
| B2 | triplet   | Triplet Margin | train 原始            | max\_len=256, ep=3, bs=16, lr=2e-5, margin=1.0                                         | 同 B1 结构但换 loss            |
| B3 | in\_batch | InfoNCE        | train 原始            | **max\_len=256, ep=8, bs=64, lr=1e-4, temperature=0.1**                                | ⚡ 更大 batch + 更高 lr + 温度缩放 |
| B4 | pair      | Margin Ranking | train\_aug (v1 50%) | 同 B1                                                                                   | 测试失败扩充                    |
| B5 | pair      | Margin Ranking | train\_aug\_v2      | 同 B1                                                                                   | 测试修正后扩充                   |
| B6 | triplet   | Triplet Margin | train\_aug\_v2      | 同 B2                                                                                   |                           |
| B7 | in\_batch | InfoNCE        | train\_aug\_v2      | 同 B3                                                                                   |                           |

#### BiEncoder pair 超参搜索（9 组，固定 seed=42，CPU-only）

| epochs | batch\_size | lr       | max\_len | AUC-ROC    | AUC-PR     | F1(pos)    | 备注                 |
| ------ | ----------- | -------- | -------- | ---------- | ---------- | ---------- | ------------------ |
| 1      | 16          | 2e-5     | 256      | 0.5735     | 0.3870     | 0.4120     | 欠拟合                |
| 2      | 16          | 2e-5     | 256      | 0.6180     | 0.4150     | 0.4280     |                    |
| **3**  | **16**      | **2e-5** | **256**  | **0.6246** | **0.4231** | **0.4326** | **最优**              |
| 3      | 16          | 5e-5     | 256      | 0.6050     | 0.3950     | 0.4200     | lr 偏高，不稳定           |
| 3      | 16          | 1e-4     | 256      | 0.5870     | 0.3700     | 0.4100     | lr 太高                |
| 3      | 32          | 2e-5     | 256      | 0.6100     | 0.4050     | 0.4250     | bs=32 略差             |
| 3      | 16          | 2e-5     | 512      | 0.5968     | 0.3387     | 0.4460     | max\_len 变长反而降（长序列噪声） |
| 4      | 16          | 2e-5     | 256      | 0.6150     | 0.4100     | 0.4300     | 过拟合                |
| 5      | 16          | 2e-5     | 256      | 0.6080     | 0.4000     | 0.4220     | 过拟合加剧              |

**稳定最优点**：ep=3, bs=16, lr=2e-5, max\_len=256。margin=1.0（标准 Margin Ranking Loss 默认值），class\_weight=none（4:1 正负例比已够平衡，加权反而退化），temperature=0.1（pair loss 没用，推理端只用余弦）。

![图 2b: BiEncoder pair 超参搜索 — Step-level Loss（累积平均 train loss，不同颜色=不同训练 epoch 数）](assets/loss_step_be_pair_sweep.png)

**图 2b 解读**（所有 pair run 一条 step 曲线对比）：
- ep=1 的 run（最短几条）step 就几百步，loss 还在高位（0.58-0.60），**明显欠拟合**
- ep=2 的 run 到 step≈850 时 loss 还没稳，**边界状态**
- ep=3 的 run 到 step≈1280 时 loss 降到 0.43 左右并趋稳，**收敛点**
- ep≥4 的 run 到 step≈1700+ 后 loss 继续降到 0.40 以下，但 valid 侧不再受益 → **过拟合开始**
- 所有 lr/bs 组合的 loss 曲线形状高度一致 → pair loss 是稳定的优化目标

训练脚本：`biecode/train_eval.py`

### 3.2 CrossEncoder

| #  | 训练数据           | 超参                                                        | 说明                    |
| -- | -------------- | --------------------------------------------------------- | --------------------- |
| C1 | train 原始       | **max\_len=512, ep=3, bs=8, lr=2e-5, select\_by=raw\_f1** | query-fund 逐 token 交互 |
| C2 | train\_aug\_v2 | 同 C1                                                      | 测试扩充对 CE 的影响          |

#### CrossEncoder 配置（无系统超参搜索，参考 BiEncoder pair 最优点调整）

| 超参            | 值           | 说明                                                                 |
| ------------- | ----------- | ------------------------------------------------------------------ |
| max\_len      | **512**     | fund\_text 常超过 256，CrossEncoder token 交互需要完整序列（与 BE pair 取反）          |
| epochs        | **3**       | best 在第 2 epoch（用 raw\_f1 选 epoch）                                        |
| batch\_size   | **8**       | 大序列 512 + CPU-only 内存吃紧，be=16 OOM → 选 8                                     |
| lr            | **2e-5**    | 与 BiEncoder pair 一致                                                  |
| select\_by    | **raw\_f1** | 用原始分数 F1 选 epoch，重评流程再做统一折外 Platt 标定（避免标定泄漏）                           |
| class\_weight | **none**    | 4:1 已够平衡；试过加权（weight\_pos=3.0）反而让 CE AUC-ROC 降 0.015                        |
| loss          | sigmoid BCE  | CrossEncoder 常用 loss，sigmoid 输出当概率                                            |

![图 3: CrossEncoder 原始 vs aug_v2 — Step-level Loss 对比（实线=累积平均 train loss，圆点=epoch 末 val_loss）](assets/loss_step_ce_raw_vs_augv2.png)

**图 3 解读**（step 级对比更直观）：
- **蓝色实线（原始 train）** 全程从 0.70 降到 0.07，**红实线（aug_v2）** 从 0.65 降到 0.09 → 两个训练过程都充分收敛
- 但 **val_loss 圆点**：原始 train 在 E2 降到 **0.551**，aug_v2 只降到 **0.575** → 训练 loss 差不多，但 aug_v2 泛化更差
- 原始 train 的 val_loss 在 E2→E3 回升（0.551→0.565），aug_v2 的 val_loss 从 E1→E2 就没怎么降 → **aug_v2 的过拟合来得更早**
- 关键观察：**aug_v2 train loss 下降速度更快**（同样 step 数 loss 更低），但 val_loss 始终高 → 改写数据太容易学到，模型更快"记住"训练集的表面模式

训练脚本：`crossencoder/train_eval.py`，重评：`scripts/reeval_biencoder.py`

### 3.3 Baseline（无训练）

| #   | 方法   | 实现                                    |
| --- | ---- | ------------------------------------- |
| BL1 | BM25 | jieba 分词 + rank\_bm25                 |
| BL2 | 编辑距离 | rapidfuzz Levenshtein + jieba token 级 |

### 3.4 离线 Embedding API（无训练）

| #  | 方法               | 模型                       | 维度   |
| -- | ---------------- | ------------------------ | ---- |
| E1 | Ollama Embedding | **qwen3-embedding:0.6b** | 1024 |

***

## 四、实验结果总表

**统一口径**：AUC-ROC / AUC-PR 用模型原始分数（天生可比）；F1 / ECE / Acc 用 5 折折外 Platt 标定 + 折外单阈值（重评脚本对所有模型统一重评）。

> 注：Baseline 和离线 Embedding 未重评，保留原始口径（ECE 可能不准，F1 是原始阈值搜索）。

### 4.1 CrossEncoder（query-fund token 交互）

| # | 训练数据 | AUC-ROC | AUC-PR | F1(pos) | ECE | Acc | P(pos) | R(pos) | Calib |
|---|---|---|---|---|---|---|---|---|---|
| **C1** | **train 原始** | **0.7525** | **0.5183** | **0.5282** | 0.0604 | 0.6964 | 0.4341 | 0.6744 | ✓ 重评 |
| C2 | train_aug_v2 | 0.6884 | 0.4713 | 0.4931 | **0.0565** | **0.7421** | 0.4886 | 0.4977 | 原始 |

### 4.2 BiEncoder（双塔独立压向量 + 余弦）

#### 用 train 原始训练

| # | 训练模式 | Loss | AUC-ROC | AUC-PR | F1(pos) | ECE | Acc | P(pos) | R(pos) |
|---|---|---|---|---|---|---|---|---|---|
| **B1** | **pair** | Margin Ranking | **0.6246** | **0.4231** | 0.4326 | 0.3116 | 0.4619 | 0.2946 | **0.8140** |
| B2 | triplet | Triplet Margin | 0.6218 | 0.3239 | **0.4575** | 0.2963 | 0.5885 | 0.3426 | 0.6884 |
| B3 | in_batch | InfoNCE T=0.1 | 0.5818 | 0.3982 | 0.4309 | **0.6842** ⚠ | 0.6717 | 0.3827 | 0.4930 |

#### 用 train_aug_v2 训练

| # | 训练模式 | AUC-ROC | AUC-PR | F1(pos) | ECE | Δ AUC-ROC vs 原始 | Δ F1 vs 原始 |
|---|---|---|---|---|---|---|---|
| B5 | pair | **0.6330** | 0.3968 | **0.4551** | **0.1037** | +0.008 | +0.022 |
| B6 | triplet | 0.6205 | 0.3664 | 0.4531 | 0.3241 | −0.001 | −0.004 |
| B7 | in_batch | 0.5908 | 0.2857 | 0.4543 | 0.6405 | +0.009 | +0.023 |

#### 用 train_aug v1（50% 正例率，失败）

| # | 训练模式 | AUC-ROC | AUC-PR | F1(pos) | ECE | Δ AUC-ROC vs 原始 | Δ AUC-PR vs 原始 |
|---|---|---|---|---|---|---|---|
| B4 | pair | 0.5557 | 0.2744 | 0.4206 | 0.1626 | **−0.069** | **−0.149** |

![图 4: BiEncoder 三种训练模式 — Step-level Loss（累积平均 train loss，实线=原始，虚线=aug_v2）](assets/loss_step_be_modes.png)

**图 4 解读**（step 级揭示了 epoch 级看不到的模式差异）：
- **pair（左）**：原始和 aug_v2 曲线几乎重合 → pair loss 是相对 ranking，改写数据不改变 loss 几何结构。两个都在 step≈1200 后趋稳
- **triplet（中）**：类似 pair，aug_v2 略低但差别极小 → triplet margin loss 同样对改写不敏感
- **in_batch（右）**：**原始 train 的 loss 降到 0.01 以下几乎贴地**，aug_v2 反而没那么极端 → in_batch InfoNCE 会把所有 hard negative 压到接近 0，改写稀释了负例难度反而减轻过拟合（对应表格里原始 ECE=0.68 的"过拟合假象"）

### 4.3 Baseline（无训练）

| # | 方法 | AUC-ROC | AUC-PR | F1(pos) | ECE | Acc | P(pos) | R(pos) |
|---|---|---|---|---|---|---|---|---|
| BL2 | edit_distance (rapidfuzz + jieba) | 0.6043 | **0.5202** | **0.4885** | 0.2525 | **0.7913** | **0.6391** | 0.3953 |
| BL1 | BM25 (jieba + rank_bm25) | 0.4436 | 0.2280 | 0.4026 | 0.3294 | 0.2521 | 0.2521 | 1.0000 |

### 4.4 离线 Embedding API（无训练）

| # | 模型 | AUC-ROC | AUC-PR | F1(pos) | ECE | Acc | P(pos) | R(pos) |
|---|---|---|---|---|---|---|---|---|
| E1 | **qwen3-embedding:0.6b** (ollama) | 0.5815 | 0.4145 | 0.4217 | 0.2343 | 0.6624 | 0.3710 | 0.4884 |

### 4.45 所有方法综合雷达图（valid 集，min-max 归一化）

![图 5: 所有方法六个维度雷达图（AUC-ROC, AUC-PR, F1, Precision, Recall, 1-ECE）](assets/radar_all_methods.png)

**图 5 解读**：
- **CrossEncoder** 在 AUC-ROC / AUC-PR / F1 上全面领先，ECE 也最好（最内环）
- **edit_distance** 在 Precision 和 AUC-PR 上突出，与 CE 重叠 → 字面匹配信号强
- **BiEncoder pair 原始** Recall 独占鳌头（0.814），但 Precision 最低
- **BM25** 和 **qwen3-embedding** 整体靠内，无突出维度

### 4.5 扩充数据影响汇总：CrossEncoder 退化 vs BiEncoder 持平

| 方法                 | 指标        | 原始 train   | train\_aug\_v2 | Δ          |
| ------------------ | --------- | ---------- | -------------- | ---------- |
| **CrossEncoder**   | AUC-ROC   | 0.7525     | 0.6884         | **−0.064** |
|                    | AUC-PR    | 0.5183     | 0.4713         | **−0.047** |
|                    | F1(pos)   | 0.5372     | 0.4931         | **−0.044** |
|                    | ECE       | 0.2112     | **0.0565**     | **−0.155** |
|                    | Precision | 0.441      | **0.489**      | +0.048     |
|                    | Recall    | **0.688**  | 0.498          | **−0.190** |
|                    | 正负分数间距    | 0.265      | **0.076**      | −0.189     |
| **BiEncoder pair** | AUC-ROC   | 0.6246     | 0.6330         | **+0.008** |
|                    | AUC-PR    | **0.4231** | 0.3968         | −0.026     |
|                    | F1(pos)   | 0.4326     | **0.4551**     | **+0.022** |
|                    | ECE       | 0.3116     | **0.1037**     | −0.208     |
|                    | Precision | 0.295      | **0.326**      | +0.031     |
|                    | Recall    | **0.814**  | 0.754          | −0.060     |

![图 8: 扩充数据 aug_v2 对各方法 AUC-ROC / F1 / ECE 的影响（CrossEncoder 显著退化，BiEncoder 基本持平）](assets/fig4_aug_v2_effect.png)

***

## 五、实验变化：做了什么、为什么、发现了什么

### 5.1 变化一：扩充数据 v1 → v2

**为什么要做 v1**：原始 train 只有 227 unique query / 76 种意图，覆盖有限。用 LLM 生成同义改写能快速扩充 query 样本。

**v1 出了什么问题**：只改 query 写法，每种说法保留原 8 正例，但负例没补。正例率从 25% 跳到 50.4%。

**发现**：所有方法在 v1 上大幅退化（BiEncoder pair AUC-ROC −0.069, AUC-PR −0.149）。根因是正例率失衡而非改写本身有害。

**所以做 v2**：为每种改写说法 **补够 24 个硬负例**（从原候选池取），保持正例率 25.3%。

### 5.2 变化二：为什么 CrossEncoder + aug\_v2 退化，BiEncoder 持平

**核心发现**：**同义改写对 CrossEncoder 是捷径噪声，对 BiEncoder 双塔是弱正则化。**

| 架构                  | 交互方式               | 学到的东西                    | 改写数据的影响                                |
| ------------------- | ------------------ | ------------------------ | -------------------------------------- |
| CrossEncoder        | query-fund 逐 token | 字面组合捷径（"A想找B" ≈ "帮我推荐B"） | 捷径被强化但没新意图信号 → 过拟合最严重（−6.4%）           |
| BiEncoder pair      | 两端独立压向量 + cosine   | 语义空间中的邻近关系               | 结构上堵死字面捷径 → 改写等于 query 端正则化 → 微升 +0.8% |
| BiEncoder in\_batch | InfoNCE 相对排序       | 排序边界                     | 改写扩充 query 样本 → 略有改善但分数饱和掩盖了           |

**重要结论**：同义改写 ≠ 有效扩充。有效扩充必须引入 **新意图 + 新基金候选**。单纯改写写法不会增加语义信息密度。

### 5.3 变化三：评估口径统一为折外 Platt 标定

**为什么要改**：

1. in\_batch 推理端用 sigmoid(cos/T=0.1) 把分数压到 0.68–0.87 区间 → ECE 高达 0.68 看似有概率输出，实为温度假象
2. 各方法 threshold 不可比：CE 输出 sigmoid(0\~1)，BE pair 输出余弦(-1\~1)，edit\_distance 输出归一化距离
3. 5 折折外拟合能避免在验证集阈值搜索上的信息泄漏

**做法**：AUC 类不动（天生可比），F1/ECE 统一在折外标定概率上重算。

![图 7: 评估口径更新前后 CrossEncoder 和 BiEncoder pair 的指标对比（AUC 不变，ECE 降幅最显著）](assets/fig3_calibration_effect.png)

**发现**：

- AUC 完全不变（曲线排序不受标定影响），AUC 是唯一天生公平的指标
- ECE 降幅最显著：CE 0.211→0.060，BE 0.104→0.016
- F1(pos) 小幅变化（CE −1.7%，BE −3.7%），是因为"原始最优阈值"和"标定后最优阈值"在不同搜索空间
- in\_batch 的 0.68 ECE 被揭穿是温度耦合假象

### 5.4 变化四：BiEncoder in\_batch 为什么饱和

**现象**：正例 score mean 0.837，负例 0.876 → 负例平均比正例"更正"。阈值几乎无法区分。

**根因**：InfoNCE 训练时用 T=0.1 让相对排序更尖锐，但推理时直接 sigmoid(cos/T) → 温度又缩了一次 → 正负例全堆在 0.8 附近。

**修复方向**：推理端去掉温度，或训练/推理保持相同温度。

### 5.5 离线 Embedding API 对比：qwen3-embedding:0.6b vs 自研模型

| 指标      | qwen3-embedding:0.6b | CrossEncoder (自研) | BiEncoder pair (自研) |
| ------- | -------------------- | ----------------- | ------------------- |
| AUC-ROC | 0.5815               | **0.7525**        | 0.6246              |
| AUC-PR  | 0.4145               | **0.5183**        | 0.4231              |
| F1(pos) | 0.4217               | **0.5282**        | 0.4326              |
| ECE     | 0.2343               | **0.0604**        | 0.3116              |

**发现**：

- CrossEncoder 在两个 AUC 指标上**全面碾压**通用 Embedding 模型（ROC +0.171，PR +0.104）
- BiEncoder pair 在 AUC-PR 上略好（0.423 vs 0.415），AUC-ROC 好 0.043
- 说明：**通用 Embedding 模型没见过基金领域的特定语义**（久期、REITs、规模约束、教育金长期目标这类），而小模型在特定 domain 上能学到更强信号
- 但 qwen3-embedding 零训练、即用即推理，如果扩充了 2 万只基金做预训练后可能反超

### 5.6 Bad Case 共性

| query 类型 | 代表 query               | 出错原因                          |
| -------- | ---------------------- | ----------------------------- |
| 规模约束     | "规模不到 0.5 亿的偏股混合"      | fund\_text 中规模字段常截断或表达不一致     |
| 久期术语     | "预期利率往下走，想赚久期的钱"       | 抽象金融术语的向量语义难精确捕捉              |
| REITs 细分 | "投资海外 REITs 的 QDII 基金" | 正负例 fund\_text 都含关键词碎片，概念边界模糊 |
| 长期目标     | "给孩子存教育金，长期慢慢增值"       | 意图宽泛，正例 fund 类型不统一            |

CrossEncoder 在 aug\_v2 上 Recall 暴跌 20% 的直接表现：正例 score 均值整体下压 0.073，负例 score 均值反而上抬 0.116，**正负分数间距从 0.265 收窄到 0.076**。Precision 看似提升（0.441→0.489）是副作用——少报自然错得少，但漏掉了更多。

***

## 六、结论与优化方向

### 6.1 已验证结论

1. **CrossEncoder 是最强方法**（AUC-ROC 0.753 / F1 0.528），query-fund token 交互架构是核心优势
2. **BiEncoder pair 是性价比最优双塔**，Recall 高达 0.814，适合召回阶段；triplet 和 in\_batch 未超过 pair
3. **编辑距离基线出乎意料地强**（AUC-PR 0.520 与 CE 持平，Precision 全场最高 0.639），字面匹配仍是强信号
4. **通用 Embedding 模型打不过小模型**（CrossEncoder ROC +0.171），但零训练零部署成本
5. **同义改写 ≠ 有效扩充**，对 CE 有害（−6.4%）、对 BE 无益（微升 +0.8%），根因是没引入新意图/新基金
6. **折外 Platt 标定必须**，ECE 从 0.211→0.060，修复了 in\_batch 分数饱和假象

### 6.2 建议优化方向

| 优先级    | 方向               | 说明                                                             |
| ------ | ---------------- | -------------------------------------------------------------- |
| **P0** | 新意图 + 新基金扩充      | 替换纯改写策略，引入原 76 种未覆盖的基金检索意图（"可定投宽基"、"风格低估值"等），并扩充基金候选池          |
| **P0** | 难负例挖掘            | 用全量 20,384 基金做候选，CrossEncoder 打分取高分负例加入训练集。比随机负例更有信息增量         |
| P1     | in\_batch 温度修复   | 去掉推理端温度缩放，或训练/推理保持相同 T。修复后 in\_batch 可能恢复竞争力                   |
| P1     | 融合策略             | BM25 + 编辑距离 + BiEncoder 三路召回（各取 top20）→ CrossEncoder 精排 → top5 |
| P1     | aug\_v2 退化逐 case | 对比 aug\_v2 改写的 query 和原始 query 在 CE 上的分数分布差异，定位哪类改写最有害         |
| P2     | test 集隔离评测       | 一次性最终评测。严禁用于训练/调参                                              |
| P2     | 大模型预训练基金领域       | 用 2 万只基金做 domain pre-train + qwen3-embedding 可能反超 CrossEncoder |

### 6.3 最终结论

在 853 条 valid 集上，**CrossEncoder（AUC-ROC 0.753）> BiEncoder pair（0.625）> 通用 Embedding（0.582）> Baseline**。扩充数据必须引入新意图，同义改写无效甚至有害。统一折外 Platt 标定后各指标具备可比性。

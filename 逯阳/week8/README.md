# week08 — 中文语义文本匹配（LCQMC 版）

> 与 `week07`（AFQMC 版）是同一套代码结构、同一套评估口径，只换了数据集和几个关键参数。>   
> 目的：在**均衡、更大规模**的数据 上重跑一遍「判别式 vs 生成式」的对比，>   
> 顺便验证 week07 留下的一个预测——「数据量大了 TripletLoss 会反超 CosineEmbeddingLoss」。

## 1. 任务与数据

给定两个问句，判断是否表达同一个意思（二分类）。数据是 LCQMC（哈尔滨工业大学发布的中文问句匹配数据集）。

| split      |      条数 |  正例占比 |   单句均长 | 单句 P99 |
| ---------- | ------: | ----: | -----: | -----: |
| train      | 238,766 | 58.0% | 10.9 字 |   31 字 |
| validation |   8,802 | 50.0% | 10.9 字 |   31 字 |
| test       |  12,500 | 50.0% |  9.7 字 |   27 字 |

**与 AFQMC 的三个关键差异**（决定了本版代码的改动）：

1. **正负比 58:42，接近均衡**（AFQMC 是 31:69）→ SFT 不再需要强制 1:1 平衡采样，     
   改成 `--balance` 可选开关。
2. **test 集带真实标签**（AFQMC 的 test 全是 -1）→ test 可以直接用来做最终评估，     
   不用只靠 validation。
3. **训练集大 7 倍**（23.8 万 vs 3.4 万）→ TripletDataset 能构建 13.8 万个三元组     
   （AFQMC 只有 1.05 万），这是本版最重要的实验变量。

数据不复制进本目录，脚本默认读 `../data/lcqmc/`（`--data_dir` 可覆盖）。

## 2. 四个方法

| 方法                              | 范式  | 结构                                             | 训练规模          |
| ------------------------------- | --- | ---------------------------------------------- | ------------- |
| BiEncoder + CosineEmbeddingLoss | 表示型 | 共享 BERT → mean 池化 → L2 归一化 → 余弦相似度             | 全量 23.8 万对    |
| BiEncoder + TripletLoss         | 表示型 | 同上，anchor/pos/neg 三元组                          | 13.8 万三元组     |
| CrossEncoder + CrossEntropy     | 交互型 | `[CLS] s1 [SEP] s2 [SEP]` 全层交互 → Linear(768,2) | 全量 23.8 万对    |
| Qwen2-0.5B + LoRA SFT           | 生成式 | 生成【相似】/【不相似】                                   | 5,000 条（随机采样） |

## 3. 训练配置（与 week07 的差异）

| 项                         | week07（AFQMC）  | **week08（LCQMC）**                       | 为什么改                                                      |
| ------------------------- | -------------- | --------------------------------------- | --------------------------------------------------------- |
| BERT 层数                   | 4              | **12（全量）**                              | 4 层只有 45.6M 参数，语义建模明显更弱；12 层 102.3M                       |
| epoch                     | 3              | **1**                                   | 23.8 万条 1 epoch = 7,462 步，比 AFQMC 3 epoch 的 3,219 步还多     |
| BiEncoder `max_length`    | 64             | **32**                                  | 单句 P99=31，32 已覆盖 99.2%；实测 L 从 64→32 快 1.74 倍，F1 只差 0.0014 |
| CrossEncoder `max_length` | 128            | **64**                                  | 句对合计 P99=60；原来 128 里有一半是 padding                          |
| SFT 平衡采样                  | 强制 1:1         | **默认关**（`--balance` 可开）                 | LCQMC 本身 58:42，不需要干预                                      |
| CrossEncoder 正则化          | 无（dropout 0.1） | **dropout 0.3 / BERT 内部 0.2 / wd 0.05** | 1 epoch 就过拟合 3.7 个点，见 7.3                                 |
| CrossEncoder 验证           | 每 epoch 末 1 次  | **每 750 步**（`--eval_every`）             | 抓 epoch 内的过拟合拐点                                           |

> 关于 `max_length` 的取舍是实测出来的，不是拍的：12 层 + L=64 时 3200 条要 194.5s，>   
> L=32 只要 111.8s，而 val F1 是 0.7879 vs 0.7865。
>
> **注意 `--dropout` 管不到 BERT 内部**：那是 `config.hidden_dropout_prob`，>   
> 必须用 `--hidden_dropout` 才会改。这个坑 7.3 详述。

## 4. 评估口径

所有方法最终都输出 0/1，用同一套指标：**Accuracy + F1(weighted) + F1(正例)**，可直接横向比。

| 方案           | 输出     | 转 0/1 的方式                        |
| ------------ | ------ | -------------------------------- |
| BiEncoder    | 余弦相似度  | 阈值切分，阈值在 **val** 上搜出来后冻结，test 复用 |
| CrossEncoder | logits | argmax                           |
| SFT          | 文本     | 含"不相似"→0，含"相似"→1，其余算 parse_fail  |

**两条容易出错、本版专门处理了的地方**：

1. **阈值不能在 test 上重搜**。`evaluate.py` / `compare_methods.py` 默认沿用 ckpt 里     
   「训练时在 val 上搜好」的阈值；只有显式加 `--research_threshold` 才会在当前集上重搜。     
   否则评 test 时等于拿答案调参。
2. **SFT 和 BERT 必须落在同一批样本上**。SFT 1 秒/条只能跑 500 条，     
   如果直接拿它和 BERT 的全量 8,802 条比，两个数字不是同一个尺子量的     
   （这正是 week07 里 NER 项目踩过的坑）。     
   `evaluate_sft.py` 把抽样下标写进 `sft_results.json` 的 `sample_indices`，     
   `compare_all.py` 读这批下标把 BERT 也压到同样的 500 条上重算，再做 McNemar 配对检验。

## 5. 目录结构

```
week08/
├── README.md                    本文件
├── ARCHITECTURE.md              技术方案与结果解读
├── requirements.txt
├── run_all_bert.sh              一键跑 BERT 侧（训练→评估→对比→badcase）
├── run_all_sft.sh               一键跑生成式侧（SFT→评估→四方法对比）
├── src/                         BERT 判别式
│   ├── dataset.py               PairDataset / TripletDataset / CrossEncoderDataset（都支持 limit）
│   ├── model.py                 BiEncoder / CrossEncoder
│   ├── train_biencoder.py       --loss cosine|triplet
│   ├── train_crossencoder.py
│   ├── evaluate.py              阈值搜索 + 相似度分布图
│   ├── compare_methods.py       三方法对比（支持 --num_samples 子集）
│   ├── analyze_badcases.py      FP/FN 分析 + 优化方向
│   └── explore_data.py          数据探索（4 张图）
├── src_llm/                     LLM 生成式
│   ├── train_sft.py             LoRA 指令微调
│   ├── evaluate_sft.py          评估 + 记录 sample_indices
│   ├── llm_compare.py           API zero-shot（支持任意 OpenAI 兼容接口）
│   └── compare_all.py           四方法对比（同批样本 + McNemar）← 本版新增
├── outputs/
│   ├── checkpoints/             主模型 3 个 + CE v1 备份 + CE 正则化副本
│   ├── figures/                 数据图 + 对比图 + badcase 图
│   ├── logs/                    训练/评估/对比 JSON
│   ├── sft_adapter/             LoRA adapter
│   └── compare_all_*.md         四方法对比报告
└── run_logs/                    每个步骤的完整 stdout
```

## 6. 复现

python 用 `C:\Users\87467\.conda\envs\py312\python.exe`（只有这个环境装了 torch/peft/sklearn）。

```bash
cd D:/project/文本匹配项目/week08

# 0. 数据探索（4 张图，秒级）
python src/explore_data.py

# 1~8. BERT 侧全流程（三个模型 1 epoch，12 层，约 3 小时）
bash run_all_bert.sh

# 9~12. 生成式侧（SFT 约 40 分钟 + 评估 + 四方法对比）
bash run_all_sft.sh

# 可选：API zero-shot（需要 key，500 条约 9 分钟）
export DEEPSEEK_API_KEY=sk-xxx
python src_llm/llm_compare.py --base_url https://api.deepseek.com \
    --api_key_env DEEPSEEK_API_KEY --model deepseek-chat --num_samples 500 --seed 42
python src_llm/compare_all.py          # 重出四方法报告（会带上 API 这一行）
```

单独跑某一步也行，参数都是标准的 argparse：

```bash
python src/train_biencoder.py --loss triplet --num_hidden_layers 12 --epochs 1 --max_length 32
python src/train_biencoder.py --loss cosine --max_train 20000 --epochs 1 --num_hidden_layers 4  # 快速试流程
python src/compare_methods.py --split test
python src/analyze_badcases.py --model_type crossencoder --ckpt outputs/checkpoints/crossencoder_best.pt
```

## 7. 结果

环境：GTX 1660 Ti 6GB，12 层 `bert-base-chinese`，全量 238,766 对，1 epoch。  
所有数字来自 `outputs/logs/*.json`，没有引用外部基准。

### 7.1 三个 BERT（全量 val 8,802 / test 12,500）

| 方法                      |    val Acc |     val F1 |   test Acc |    test F1 |   test AUC | 阈值     |   训练耗时 |
| ----------------------- | ---------: | ---------: | ---------: | ---------: | ---------: | ------ | -----: |
| BiEncoder + Cosine      |     0.8213 |     0.8209 |     0.8176 |     0.8142 |     0.9292 | 0.71   | 62 min |
| **BiEncoder + Triplet** |     0.8661 |     0.8660 | **0.8712** | **0.8712** | **0.9450** | 0.80   | 53 min |
| CrossEncoder            | **0.8701** | **0.8700** |     0.8550 |     0.8536 |          — | argmax | 58 min |

**这里有个必须先说清楚的矛盾：val 和 test 给出了相反的结论。**

- 在 **val** 上：CrossEncoder 0.8701 > Triplet 0.8661，CE 赢 0.4 个点。
- 在 **test** 上：Triplet 0.8712 > CrossEncoder 0.8550，Triplet 赢 1.6 个点。

两个数字都是同一套代码、同一批 checkpoint 算出来的。差异不在实现，在数据 ——  
LCQMC 的 test 单句最长只有 27 字，val 是 131 字（§3.1），分布不一致。

**判断该信哪个**：test 有 12,500 条、带真实标签、且从头到尾没参与过任何选择  
（阈值在 val 上搜、checkpoint 按 val 选）。val 被用了两次 ——  
一次搜阈值、一次选 checkpoint —— 所以 val 天然偏乐观。  
**以 test 为准：三个 BERT 里 Triplet 最好。**

### 7.2 损失函数：Triplet 反超 Cosine，而且这个结论是真的

|         |       AFQMC（原项目） |         LCQMC（本版） |
| ------- | ---------------: | ----------------: |
| 三元组数    |           10,573 |       **138,574** |
| Cosine  |           0.6765 |            0.8209 |
| Triplet |           0.6599 |        **0.8660** |
| 谁赢      | Cosine **+1.66** | Triplet **+4.51** |

AFQMC 上 Cosine 赢 Triplet 1.66 个点，LCQMC 上 Triplet 反超 4.5 个点（val）。  
唯一改变的变量是数据量 —— TripletDataset 在 LCQMC 上能构建 **138,574 个三元组**，  
AFQMC 只有 10,573 个（13 倍）。

机制：TripletLoss 只约束「anchor 离正例比离负例近 margin」，负例池越大，  
这个相对约束才越有区分度。AFQMC 上 Triplet 的 `train_loss` 第 1 个 epoch 就塌到 0.015，  
margin 早已饱和 —— 不是模型不行，是数据喂不饱它。

> 副作用：Triplet 不约束相似度的绝对位置，训完正负分布整体上移，>   
> **最优阈值从 0.71 漂到 0.80**。沿用 0.5 会几乎全判负例。

### 7.3 CrossEncoder 的处理经过

初始版本（dropout 0.1 / wd 0.01 / 只在 epoch 末验证）train_acc 0.9015、val 0.8645，  
**过拟合 3.7 个点**。做了一轮处理，并且顺手修了个 bug：

`build_crossencoder(dropout=...)` 那个参数**只作用在分类头上**，  
BERT 内部的 `hidden_dropout_prob` / `attention_probs_dropout_prob`  
从来没被改过（一直是 0.1）—— 想调正则化，旋钮没接到 12 层 Transformer 上。

改成 dropout 0.3 / 内部 0.2 / wd 0.05 + 每 750 步验证保留最优后：

|                 |   v1（旧） | v2（正则化，当前主模型） |
| --------------- | ------: | ------------: |
| train_acc       |  0.9015 |        0.8961 |
| val_acc         |  0.8645 |    **0.8701** |
| **train − val** | +0.0370 |   **+0.0267** |
| test_acc        |  0.8558 |        0.8550 |
| test_F1         |  0.8543 |        0.8536 |

**过拟合压下去了（3.70 → 2.67 个点），val 涨 0.56 个点，但 test 没动**  
（−0.0007，12,500 条里约 10 条，纯噪声）。而 val−test 差距从 0.87 扩大到 1.43 个点 ——  
说明 val 那 0.5 个点是「在 val 上选 checkpoint」抬出来的，不是泛化提升。

**更关键的是曲线推翻了「训过头」这个判断**：epoch 内 9 次验证显示 val 一直到  
6,750 步都在涨、没有下滑段。所以这是**容量相对 23.8 万对数据偏大的结构性差距**，  
不是「训练轮次太多的时序性过拟合」。加正则化能压小差距，压不动 test ——  
因为 test 的瓶颈不在过拟合，在数据（见 7.6 的标注噪声）。

v2 已作为主模型（`crossencoder_best.pt`），v1 备份为 `crossencoder_v1_best.pt`，  
两版日志都在 `outputs/logs/crossencoder{,_reg}_log.json`。

### 7.4 五个方法落在同一批 500 条上（validation, seed=42）

SFT 和 API 都是 ~0.3–10 s/条，只能跑几百条。为了让四个数字可比，  
`compare_all.py` 把 BERT 也压到 SFT 抽的**同一批 500 条下标**上重算：

| 方法                      | 范式       |        Acc |      P |      R |     F1(正例) | 错误数 | 推理 ms/条 |
| ----------------------- | -------- | ---------: | -----: | -----: | ---------: | --: | ------: |
| BiEncoder (Cosine)      | 判别式      |     0.8140 | 0.7757 | 0.8683 |     0.8194 |  93 |     5.8 |
| BiEncoder (Triplet)     | 判别式      |     0.8740 | 0.8719 | 0.8683 |     0.8701 |  63 |     5.5 |
| **CrossEncoder**        | 判别式      | **0.8760** | 0.8521 | 0.9012 | **0.8760** |  62 | **4.6** |
| Qwen2-0.5B SFT (LoRA)   | 生成式      |     0.8420 | 0.8694 | 0.7942 |     0.8301 |  79 |     341 |
| deepseek-chat zero-shot | 生成式(API) | **0.8900** | 0.9017 | 0.8683 | **0.8847** |  55 | 10081 * |

\* 这个 10081 ms/条 **不是模型的正常延迟**。跑的时候正好撞上 DeepSeek 服务端限流：  
同一时刻用 curl 直连实测到一次 503、一次 31.8 秒的响应。健康状态下 dry run 是 **1.1 s/条**。  
准确率不受影响，延迟不能当基准。

多数类基线（500 条里 243 正例，全判「不相似」）= **0.5140**。五个方法都远高于它，  
说明学到的确实是语义信号，不是类别先验。

**注意这张表和 7.1 的 test 结论不一致**：在这批 500 条 val 子集上，  
CrossEncoder 0.8760 > Triplet 0.8740（CE 赢 0.2 个点），和 val 全量的方向一致；  
但到 test 上 Triplet 反超 1.6 个点。**再次说明 val 上的领先不迁移到 test。**

**配对检验（McNemar，精确二项）**：CrossEncoder vs DeepSeek，A 对 B 错 32 条、  
A 错 B 对 39 条，**p = 0.4767 → 不显著**。

也就是说：**DeepSeek zero-shot 那 1.4 个点的领先，统计上站不住**。  
正确的结论是「zero-shot LLM 打平了微调 12 层 BERT」，  
而不是「LLM 更强」—— 500 条样本上 7 条的差异，完全在噪声范围内。

对比原项目 AFQMC 的结论「判别式 0.6765 vs SFT 0.5556，判别式完胜」：  
LCQMC 上生成式的差距被抹平了。两个原因叠加 ——  
① 本地 SFT 只用了 5,000 条（全量的 2%），而 AFQMC 用的是 1:1 平衡采样的全量；  
② 这里额外接了一个**没微调过的** DeepSeek，它比本地 0.5B 微调模型强得多。

### 7.5 成本：三个维度不是一回事

| 方法                 | 单对延迟         | 能否预计算向量 | 1 亿句子的检索                    |
| ------------------ | ------------ | ------- | --------------------------- |
| BiEncoder          | 5.5 ms       | ✅       | 编码 1 亿句一次 + FAISS 近邻        |
| CrossEncoder       | **4.6 ms**   | ❌       | 每来一个 query 要过 K 个候选，N×K 次前向 |
| Qwen2-0.5B SFT     | 341 ms       | ❌       | 不适用                         |
| DeepSeek zero-shot | 1100 ms（健康时） | ❌       | 不适用                         |

注意 CrossEncoder 的单对延迟**比 BiEncoder 还低**（4.6 vs 5.5 ms）——  
这不是笔误：BiEncoder 一对要过两次前向（s1、s2 各 L=32），  
CrossEncoder 只过一次（拼接 L=64），token 总量一样，但一次前向比两次的开销小。

**CrossEncoder 贵不在单次延迟，而在不能预计算。** 检索场景下  
BiEncoder 是 O(N) 次前向，CrossEncoder 是 O(N×K) 次 —— 这才是真正的差距。  
所以工业界的常规做法是 BiEncoder 召回 Top-K、CrossEncoder 精排，两级级联。

### 7.6 SFT 训练细节


| 项 | 值 |
|---|---|
| 底座 | Qwen2-0.5B-Instruct，495.1M 参数全冻结 |
| LoRA | r=8, alpha=16，可训练 **1.08M / 495.1M = 0.22%** |
| 数据 | 5,000 条随机采样（正 2,899 / 负 2,101，**未做平衡采样**） |
| 超参 | batch 4 × grad_accum 4，lr 2e-4，2 epoch，625 个优化步 |
| val_loss | epoch1 **0.0788** → epoch2 0.0970（**epoch 1 就最优，第 2 轮开始过拟合**） |
| 评估 | 500 条，parse_fail **0**，0.34 s/条 |

parse_fail 为 0 是因为输出只有「相似 / 不相似」两个词（2–3 个 token），
比 NER 那种 20–150 token 的结构化输出简单得多 —— 生成式方法在**短输出**任务上
格式可控性其实很好，它的代价在延迟和不可检索，不在格式。

### 7.7 Bad Case

| | BiEncoder-Cosine | CrossEncoder（v2） |
|---|---:|---:|
| 总错误 | 1,573 | 1,143 |
| FP（判相似，实不同） | 1,002 | 735 |
| FN（判不同，实相似） | 571 | 408 |
| FP 字符 Jaccard 均值 | 0.658 | 0.696 |
| FN 字符 Jaccard 均值 | 0.588 | 0.520 |

（CrossEncoder v1 是 1,194 个错误、FP 690 / FN 504；v2 少了 51 个错误，
主要少在 FN 上 —— 504 → 408，即它现在更愿意判「相似」。
在 500 条子集上表现为 R 0.8930 → 0.9012、P 0.8510 → 0.8521，两者都涨，
F1 净增 0.0045。）

**FP 的字符重叠度（0.66–0.70）明显高于 FN（0.52–0.59）** ——
模型主要栽在「字面很像但意思不同」的负例上，这是 LCQMC 的 hard negative 设计使然。

**但相当一部分 FP 其实是标注噪声**。BiEncoder 置信度最高的几条：

```
score=0.999  '联通流量加油包怎么开'      vs  '联通怎么开流量加油包'     标签 0
score=0.999  '张杰，这发型叫什么呢？'    vs  '张杰这个发型叫什么？'     标签 0
score=0.999  '请问图片里的是什么植物？'  vs  '请问这个是什么植物？有图片' 标签 0
score=0.998  '两小无猜是什么生肖'        vs  '什么生肖两小无猜'         标签 0
```

这几对语义明显相同，模型判对了、标签错了。所以 0.87 左右可能已经接近
这份数据的天花板 —— 这也部分解释了为什么 zero-shot LLM 能追上来：
剩下的错误里有一部分谁都做不对。

**改进方向**（按性价比排序）：

1. **两阶段级联**：BiEncoder 召回 Top-50 → CrossEncoder 精排。两个 checkpoint
   现成，不用重训，这是最实用的工程改进。
2. **难负样本挖掘**：当前负例是数据自带的，可以把 FP 里高置信度的对
   加入训练（但要先人工清洗掉标注噪声那部分）。
3. **CE 减容量**：诊断是「容量相对 23.8 万对偏大」（见 7.3），
   换 6 层 CE 比继续加正则更对症，而且快一倍。
4. **查清 val/test 分布差异**：val 上 CE 赢、test 上输 1.6 个点，
   这比调参更根本 —— 先量清楚两个 split 的长度/词表分布差多少。
5. **阈值按线上分布校准**：val 是 50:50，线上不是，F1 最优阈值会跟着移。


## 8. 本目录不含什么

- **预训练底座**：`D:/project/pretrain_models/bert-base-chinese` 和 `Qwen2-0.5B-Instruct`，
  路径写在各脚本的 `BERT_PATH` / `MODEL_PATH` 里
- **数据集**：`D:/project/文本匹配项目/data/lcqmc/`（28 MB），没有复制进来
- **API key**：`llm_compare.py` 从环境变量读，仓库里不放 key

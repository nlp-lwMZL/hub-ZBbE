# data/ 说明（week8 交付包）

本目录只放**跑通流程与做作业所需的最小数据**，不放大模型权重与向量索引。

## 1. AFQMC（成对判定主线，全量）

| 文件 | 条数 | 说明 |
|---|---:|---|
| `afqmc/train.jsonl` | 34,334 | 训练集（正例 30.8%） |
| `afqmc/validation.jsonl` | 4,316 | 验证/评测集（正例 31.0%） |
| `afqmc/test.jsonl` | 3,861 | CLUE 官方 test，**标签全为 -1**，只用于跑通推理，不用于评测 |

字段：`{"sentence1","sentence2","label"}`；label=1 相似、0 不相似。
来源：CLUE AFQMC（蚂蚁金融语义相似度），公开数据，仅限课程学习。

## 2. LCQMC / BQ（作业「通用→金融域迁移」用采样）

| 文件 | 条数 | 说明 |
|---|---:|---|
| `lcqmc/train_sample_30k.jsonl` | 30,000 | LCQMC 训练集采样（全量 238,766，太大未打包） |
| `lcqmc/validation.jsonl` | 8,802 | 全量验证集 |
| `lcqmc/test.jsonl` | 12,500 | 全量测试集 |
| `bq_corpus/train_sample_10k.jsonl` | 10,000 | BQ 训练集采样（全量 68,960） |
| `bq_corpus/validation.jsonl` / `test.jsonl` | 8,620 / 8,620 | 全量 |

作业用法：用 `lcqmc/train_sample_30k.jsonl` 训练，用 `afqmc/validation.jsonl` 评测，对比「通用域 vs 金融域」的 F1(正例)。

## 3. 数据口径

- 训练/评测统一用 **validation**，不用 test（CLUE test 无标签）。
- 不均衡任务必须同时报 `Acc / F1(weighted) / F1(正例)`。
- 换 embedding / 换分块策略后，**阈值必须重标**，不能沿用旧值。

# week8 文本匹配（AFQMC）教学项目

一句话：**给两句话，判断它们是不是同一个意思** —— 这是搜索、FAQ、去重、RAG 向量召回的核心子问题。

本项目用同一份数据、同一套评估口径，横向对比：

| 路线 | 代表方法 | 是否训练 | 能否预计算向量 |
|---|---|---|---|
| 表示型 | **BiEncoder** + CosineEmbeddingLoss / TripletLoss | 是（4 层 BERT，约 9~13 分钟） | **能**（离线编码，ANN 检索） |
| 交互型 | **CrossEncoder** + CrossEntropyLoss | 是（4 层 BERT，约 14 分钟） | 不能（每对一次前向） |
| 词面基线 | BM25 / 编辑距离 / TF-IDF + 线性分类器 | 否（秒级） | 能（BM25 倒排） |
| 生成式（可选） | **LLM API zero-shot**（DeepSeek，OpenAI 兼容） | 否 | 不能 |

> 生成式只保留 **API 方式**，不作为主线；匹配任务的生产形态是「Bi 召回 + Cross 精排 + 阈值」。

---

## 一、快速开始

```bash
# 0) 依赖
pip install torch transformers scikit-learn matplotlib tqdm datasets requests openai

# 1) 基线（秒级，先定锚）
python baseline/bm25.py
python baseline/edit_distance.py
python baseline/tfidf_svm.py

# 2) 表示型：BiEncoder（两种 Loss）
python biencoder/train.py --loss cosine  --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42
python biencoder/train.py --loss triplet --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42

# 3) 交互型：CrossEncoder
python crossencoder/train.py --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42

# 4) 三路同口径复评 + 对比图
python eval/compare_methods.py
python eval/eval_same_subset.py --n_samples 200 --seed 42

# 5) Bad case
python eval/analyze_badcases.py

# 6) 服务 demo（match / search / merge）
python service/demo.py

# 7) 可选：LLM API zero-shot（需要 DEEPSEEK_API_KEY 与外网）
#    Windows: set DEEPSEEK_API_KEY=sk-xxx
python llm_api_zero_shot/llm_compare.py --num_samples 100
```

训练完成后 checkpoint 在 `outputs/checkpoints/`，日志三件套在 `outputs/logs/`。

---

## 二、目录

| 目录 | 内容 | 文档 |
|---|---|---|
| `common/` | 公共底座：数据、模型、阈值、评估、日志、模型路径 | — |
| `baseline/` | 编辑距离 / BM25 / TF-IDF + 线性分类器 | [README](baseline/README.md) |
| `biencoder/` | BiEncoder 训练 + 评估（Cosine / Triplet） | [README](biencoder/README.md) |
| `crossencoder/` | CrossEncoder 训练 + 评估 | [README](crossencoder/README.md) |
| `llm_api_zero_shot/` | LLM API zero-shot 对比（不训练） | [README](llm_api_zero_shot/README.md) |
| `service/` | `match()` / `search()` / `merge()` + demo | [README](service/README.md) |
| `eval/` | 横向对比、同口径复评、Bad Case | [README](eval/README.md) |
| `tools/` | 数据下载与探索 | [README](tools/README.md) |
| `data/` | AFQMC 数据（train / validation / test） | [README](data/README.md) |
| `outputs/` | checkpoints / logs / figures | [logs README](outputs/logs/README.md) |

---

## 三、数据

AFQMC（CLUE 金融语义相似度）：

| 文件 | 条数 | 用途 |
|---|---:|---|
| `data/afqmc/train.jsonl` | 34,334 | 训练（正例 30.8%） |
| `data/afqmc/validation.jsonl` | 4,316 | 训练中验证 + 最终评测（正例 31.0%） |
| `data/afqmc/test.jsonl` | 3,861 | 官方 test，**标签为 -1**，只用于跑通推理 |

字段：`{"sentence1","sentence2","label"}`，label=1 相似 / 0 不相似。

---

## 四、四个关键结论

1. **BiEncoder 训的是 embedding**：训练时成对、推理时分开；文档可离线编码成向量，所以能上百万级检索。
2. **CrossEncoder 是精排**：全层交互更准，但每个候选一次前向，只能对 Top-100 精排。
3. **不均衡任务必须看 F1(正例)**：AFQMC 负例占 69%，全判「不相似」也有 0.69 Acc。
4. **阈值随模型/域漂移**：BiEncoder 阈值要在验证集上搜 101 个点；换 checkpoint / 换数据都要重标。

---

## 五、模型放哪

本项目需要本地 `bert-base-chinese`（约 400 MB，课程提供）。放到以下任一位置即可：

- 项目根目录 `pretrain_models/bert-base-chinese/`
- 项目内 `models/bert-base-chinese/`
- 任意上层的 `pretrain_models/bert-base-chinese/`

`common/model_paths.py` 会从脚本所在目录向上逐级查找，找不到时给出明确报错与放置说明。

---

## 六、文档

- [ARCHITECTURE.md](ARCHITECTURE.md)：方案选型、流水线、实验结果、Bad Case、踩坑
- [USAGE_GUIDE.md](USAGE_GUIDE.md)：每个脚本的命令、参数、产物
- [RESUME_GUIDE.md](RESUME_GUIDE.md)：可量化数据、简历写法、面试题

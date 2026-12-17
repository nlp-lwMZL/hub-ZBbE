# USAGE_GUIDE.md —— 代码调用与测试指南

> 所有命令都在**项目根目录**（即本文件所在目录）执行。

## 一、环境准备

```bash
pip install torch transformers scikit-learn matplotlib tqdm datasets requests openai
```

- 训练需要 GPU（CPU 也能跑，只是慢）；本项目按 RTX 4060 Laptop 实测。
- 本地模型：课程提供的 `bert-base-chinese/`，放到 `pretrain_models/` 或 `models/` 下（见 `common/model_paths.py`）。
- LLM API 可选：`llm_api_zero_shot/` 需要 `DEEPSEEK_API_KEY` 与外网；没有 Key 不影响其他脚本。

---

## 二、数据

```bash
python tools/download_data.py      # 已自带 data/afqmc/ 时可跳过
python tools/explore_data.py       # 数据分布与长度统计，出图到 outputs/figures/
```

数据契约：`{"sentence1","sentence2","label"}`，1 相似 / 0 不相似；**评测统一用 validation**（test 标签为 -1）。

---

## 三、基线（秒级，先定锚）

```bash
python baseline/bm25.py
python baseline/edit_distance.py
python baseline/tfidf_svm.py
```

产物：`outputs/logs/bm25_eval.json`、`edit_distance_eval.json`、`tfidf_svm_eval.json`，
并合并更新 `baseline_eval.json`。

---

## 四、BiEncoder（表示型）

### 4.1 训练

```bash
# CosineEmbeddingLoss（默认）
python biencoder/train.py --loss cosine --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42

# TripletLoss
python biencoder/train.py --loss triplet --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42
```

| 参数 | 说明 |
|---|---|
| `--loss` | `cosine` / `triplet` |
| `--pool` | `cls` / `mean` / `max`（默认 mean） |
| `--num_hidden_layers` | 4 = 课堂加速；不填 = 12 层 |
| `--epochs` / `--batch_size` / `--lr` | 默认 3 / 32 / 2e-5 |
| `--balance_train N` | 正负各取 N/2 条做平衡采样（消融用） |
| `--seed` / `--log_every` | 随机种子 / 每 N 步写一次 steps.jsonl |

产物：
- `outputs/checkpoints/biencoder_cosine_best.pt`（含 `threshold` / `args` / 指标）
- `outputs/logs/biencoder_cosine_train.json` / `_steps.jsonl` / `_console.log`

### 4.2 评估

```bash
python biencoder/evaluate.py --ckpt outputs/checkpoints/biencoder_cosine_best.pt
```

默认读 checkpoint 里的阈值；加 `--search_threshold` 在验证集上重搜（会标注"偏乐观，仅参考"）。

---

## 五、CrossEncoder（交互型）

```bash
python crossencoder/train.py --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42
python crossencoder/evaluate.py --ckpt outputs/checkpoints/crossencoder_best.pt
```

- 默认按 F1(w) 选 checkpoint；`--select_metric pos_f1` 改为按正例 F1 选。
- 产物：`crossencoder_best.pt` + `crossencoder_train.json` / `_steps.jsonl` / `_console.log` / `crossencoder_eval.json`。

---

## 六、横向对比与同口径复评

```bash
python eval/compare_methods.py                  # 三路同一 val + 柱状图/分布图
python eval/eval_same_subset.py --n_samples 200 --seed 42   # 同一批 200 条三列指标
```

- `compare_methods.py` 从 checkpoint 的 `args.epochs` 读训练轮数，不写死。
- `eval_same_subset.py` 固定 seed 采样，三路 BERT 都在同一批样本上重评，避免"全量 val vs 200 条"混比。

---

## 七、Bad Case 分析

```bash
python eval/analyze_badcases.py
python eval/analyze_badcases.py --model_type crossencoder \
    --ckpt outputs/checkpoints/crossencoder_best.pt --n_cases 20
```

输出：FP/FN × 高置信/临界的四格统计、字符 Jaccard 与长度差、典型样例、优化建议。

---

## 八、LLM API zero-shot（可选）

```bash
# Windows
set DEEPSEEK_API_KEY=sk-xxx
# Linux / macOS
export DEEPSEEK_API_KEY="sk-xxx"

python llm_api_zero_shot/llm_compare.py --num_samples 100 --model deepseek-v4-flash
```

- 只做**采样对比**（默认 100 条），不跑全量：API 调用有成本。
- 断网 / 无 Key 时会给出明确报错或 `dry-run` 提示，不会崩。
- 产物：`outputs/logs/llm_compare_results.json`。
- **不推荐上线**：没有阈值、每个候选一次调用、慢且贵；只适合冷启动与造标注数据。

---

## 九、服务 demo

```bash
python service/demo.py
```

三个接口：

```python
from service.match_service import MatchService
svc = MatchService()                 # 自动找 outputs/checkpoints/biencoder_cosine_best.pt
svc.match("今天天气不错", "天气真好")   # {"score", "label", "model", "degraded"}
svc.search("怎么提额", k=5)            # [{"id", "score", "rank"}]
svc.merge(events, high=0.85, low=0.60)  # {"groups", "needs_review"}
```

模型缺失时 `degraded=True`，`match/search/merge` 仍可用字符 Jaccard 返回，不崩。

---

## 十、FAQ

**Q: 报 `FileNotFoundError: 未找到本地模型：bert-base-chinese`**
> 把课程提供的 `bert-base-chinese/` 放到 `pretrain_models/` 或 `models/`；报错信息会列出所有已尝试路径。

**Q: 训练 loss 降但 F1 不动**
> 先看 `outputs/logs/<method>_train.json` 的 `val_f1_weighted` / `val_f1_pos`。AFQMC 负例 69%，可能退化成全判负例；用 `--balance_train 5000` 或按正例 F1 选点。

**Q: 阈值到底用多少**
> 不要写死。BiEncoder 用验证集搜 101 点（训练脚本自动做，存进 checkpoint）；换数据/换模型重新搜。

**Q: 为什么 CrossEncoder 只跑 1 epoch 指标很差**
> 欠训练：Acc 0.6905 但 F1(w) 0.5649，模型还在「全判负例」阶段；至少 3 epoch。

**Q: 显存不够**
> 降 `--batch_size`（16 或 8）、降 `--num_hidden_layers`（4）、缩短 `--max_length`。

**Q: 没有 API Key 能跑吗**
> 能。除 `llm_api_zero_shot/` 外，其余脚本全部离线可跑。

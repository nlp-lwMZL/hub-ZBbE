# experiments_lcqmc — LCQMC 数据集实验

LCQMC（Large-scale Chinese Question Matching Corpus，哈工大社会计算与信息检索研究中心）：开放域问句匹配，覆盖电商、医疗、生活等多领域。

## 数据规模

| split | 条数 |
|------|----:|
| train | 238,766 |
| validation | 8,802 |
| test | 12,500 |

> AFQMC 仅 34K，LCQMC 是其 7 倍，更适合数据量更大才能体现优势的方法（如 TripletLoss 难负样本）。

## 与 src/ 的关系

本目录只包含**薄封装**入口，所有训练/数据/评估逻辑全部复用 `../src/` 下的模块：

| 文件 | 作用 |
|------|------|
| `train_biencoder.py` | 复用 `src/train_biencoder.py`，劫持输出路径到 `outputs/` |
| `train_crossencoder.py` | 复用 `src/train_crossencoder.py` |
| `evaluate.py` | 复用 `src/evaluate.py` |
| `run_all.py` | 一键依次跑 cosine / triplet / cross 三方法 |

封装实现：通过 `sys.path` 注入 + 模块级路径变量赋值（`DATA_DIR / CKPT_DIR / LOG_DIR`），无需改原代码。

## 用法

```bash
cd experiments_lcqmc

# 单独跑某一方法（与 src/ 的 train_biencoder.py 命令完全一致）
python train_biencoder.py --loss cosine
python train_biencoder.py --loss triplet
python train_crossencoder.py

# 评估
python evaluate.py --model_type biencoder \
  --ckpt outputs/checkpoints/biencoder_cosine_best.pt
python evaluate.py --model_type crossencoder \
  --ckpt outputs/checkpoints/crossencoder_best.pt

# 一键全套（cosine → triplet → cross，3 epoch）
python run_all.py

# 1 epoch 快速冒烟
python run_all.py --epochs 1

# 只跑某些方法
python run_all.py --skip triplet
```

默认参数与 AFQMC 一致：`--num_hidden_layers 4 --epochs 3 --batch_size 32 --lr 2e-5 --margin 0.3`，确保**横向可比**。

## 输出

```
outputs/
├── checkpoints/
│   ├── biencoder_cosine_best.pt
│   ├── biencoder_triplet_best.pt
│   └── crossencoder_best.pt
├── logs/
│   ├── biencoder_cosine_log.json
│   ├── biencoder_triplet_log.json
│   └── crossencoder_log.json
└── figures/
    └── biencoder_validation_sim_dist.png
```

跑完后用 `python ../experiments_summary/aggregate.py` 汇总到统一对比表。

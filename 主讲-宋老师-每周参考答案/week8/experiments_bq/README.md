# experiments_bq — BQ Corpus 数据集实验

BQ Corpus（Bank Question Corpus，哈工大与微众银行联合发布）：银行金融领域问句匹配，与 AFQMC 同属金融场景但来源不同。

## 数据规模

| split | 条数 |
|------|----:|
| train | 68,960 |
| validation | 8,620 |
| test | 8,620 |

> AFQMC 34K，BQ Corpus 69K（约 2 倍）；与 AFQMC 同为金融领域，可直接横向对比"同领域不同来源"的差异。

## 与 src/ 的关系

本目录只包含**薄封装**入口，所有训练/数据/评估逻辑全部复用 `../src/` 下的模块。详见 `experiments_lcqmc/README.md`，结构完全一致，仅 DATA_DIR 不同。

## 用法

```bash
cd experiments_bq

# 单独方法
python train_biencoder.py --loss cosine
python train_biencoder.py --loss triplet
python train_crossencoder.py

# 评估
python evaluate.py --model_type biencoder \
  --ckpt outputs/checkpoints/biencoder_cosine_best.pt
python evaluate.py --model_type crossencoder \
  --ckpt outputs/checkpoints/crossencoder_best.pt

# 一键全套
python run_all.py
```

参数与 AFQMC / LCQMC 实验完全对齐，确保横向可比。

## 输出

```
outputs/
├── checkpoints/
├── logs/
└── figures/
```

跑完后用 `python ../experiments_summary/aggregate.py` 生成横向对比表。

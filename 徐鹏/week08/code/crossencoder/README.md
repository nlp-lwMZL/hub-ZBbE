# crossencoder/ —— 交互型文本匹配（Cross-Encoder）

**一句话定位**：把两句拼成 `[CLS] s1 [SEP] s2 [SEP]` **一起**送进 BERT，让它们在每一层
都通过 Self-Attention 交互，最后用 `[CLS]` 接一个二分类头。

## 怎么跑

```bash
# 训练（课堂标准配置）
python crossencoder/train.py --epochs 3 --num_hidden_layers 4 \
    --batch_size 32 --seed 42 --log_every 50

# 评测
python crossencoder/evaluate.py --ckpt outputs/checkpoints/crossencoder_best.pt
```

## 和 BiEncoder 的取舍（这是本项目的主线对比之一）

| 维度 | CrossEncoder（本文件夹） | BiEncoder（`biencoder/`） |
|---|---|---|
| 精度 | **更高**（两句全层交互，表达能力最强） | 中（把句子压成一个向量，有信息损失） |
| 能否预计算 | **不能**，每对都要完整过一次 BERT | 能，文档向量可离线算好 |
| 适用场景 | **Reranker 精排**（对召回的 Top-K 重排） | **向量召回**（百万级文档里找候选） |
| 生产组合 | 通常和 BiEncoder 级联：BiEncoder 召回 → CrossEncoder 精排 | |

## 产物

| 路径 | 内容 |
|---|---|
| `outputs/checkpoints/crossencoder_best.pt` | 最优 checkpoint（含 `args`、`select_metric`） |
| `outputs/logs/crossencoder_train.json` | 每 epoch 的 loss / val_acc / val_f1_weighted / val_f1_pos / epoch_time_s + 总结 |
| `outputs/logs/crossencoder_steps.jsonl` | 每 `--log_every` 步一行，画 loss 曲线用 |
| `outputs/logs/crossencoder_console.log` | 本次运行的完整屏幕输出 |
| `outputs/logs/crossencoder_eval.json` | 评测结果 |

## 两个必须知道的口径问题

1. **1 epoch 会严重欠训练。** 实测 1 epoch 时 `val_f1_weighted` 只有 ~0.57（Accuracy 却接近 0.69），
   原因是类别不均衡 + 训练不足：模型还在"全预测多数类"。3 epoch 后 F1 才跳到 ~0.66。
   拿 1 epoch 的结果和别人的 3 epoch 比，会得出"生成式打赢判别式"的**方向性错误**结论。
2. **`--select_metric` 决定挑哪个 checkpoint。** 默认按 `weighted_f1` 挑（与历史结果可比）；
   做「类别平衡采样」消融时**必须**用 `--select_metric pos_f1`，否则会选中 epoch 1（还没学出来、
   但已经偏向多数类）的那个模型，少数类 F1 会离谱地低（实测同一份训练：0.1013 vs 0.4552）。

## 代码结构

- `train.py`：交叉熵训练，分层学习率（BERT 2e-5 / 分类头 ×5），每 epoch 评估并保存最优。
- `evaluate.py`：argmax 直接得标签（**不需要阈值搜索** —— 这就是它和 BiEncoder 评估方式的根本差别）。
- 公共部分在 `common/`。

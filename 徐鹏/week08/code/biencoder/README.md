# biencoder/ —— 表示型文本匹配（Bi-Encoder / Sentence-BERT）

**一句话定位**：两句**各自独立**过同一个 BERT 编码成向量，用余弦相似度判断是否同义。
训练一次后可以**预计算句向量**，所以它既能做判重，也能做大规模向量召回（`service/search`）。

## 怎么跑

```bash
# 训练（课堂标准配置：3 epoch / 4 层 BERT / batch 32 / seed 42）
python biencoder/train.py --loss cosine --epochs 3 --num_hidden_layers 4 \
    --batch_size 32 --seed 42 --log_every 50

# 换 Loss 再训一版（TripletLoss 需要三元组，Dataset 会自动构造）
python biencoder/train.py --loss triplet --epochs 3 --num_hidden_layers 4 \
    --batch_size 32 --seed 42 --log_every 50

# 评测（默认读 checkpoint 里存的阈值，不偷看评估集）
python biencoder/evaluate.py --ckpt outputs/checkpoints/biencoder_cosine_best.pt
```

## 两个 Loss 的区别（本文件夹唯一的"算法选择"）

| Loss | 输入 | 优化目标 | 特点 |
|---|---|---|---|
| `--loss cosine` | (s1, s2, label) | 正例余弦→+1；负例低于 margin=0.3 就无梯度 | 直接吃现成标签，**本项目实测更优** |
| `--loss triplet` | (anchor, pos, neg) | sim(a,p) − sim(a,n) > margin | 约束"相对远近"，但负样本是离线随机采的，信号偏少 |

> Triplet 的最优阈值会明显偏高（实测 0.80 vs Cosine 0.53）：它只约束相对距离，
> 不约束绝对量级，所有向量在相似度轴上整体向高值偏移。**换 Loss 必须重搜阈值。**

## 产物

| 路径 | 内容 |
|---|---|
| `outputs/checkpoints/biencoder_<loss>_best.pt` | 最优 checkpoint（含 `threshold`、`val_*`、完整 `args`） |
| `outputs/logs/biencoder_<loss>_train.json` | 每 epoch 的 loss / val_acc / val_f1_weighted / val_f1_pos / epoch_time_s + 总结 |
| `outputs/logs/biencoder_<loss>_steps.jsonl` | 每 `--log_every` 步一行，学生画 loss 曲线用 |
| `outputs/logs/biencoder_<loss>_console.log` | 本次运行的完整屏幕输出 |
| `outputs/logs/biencoder_<loss>_eval.json` | 评测结果（Acc / F1(w) / F1(pos) / AUC / 阈值） |
| `outputs/figures/biencoder_validation_sim_dist.png` | 正负样本相似度分布图 |

## 代码结构

- `train.py`：训练入口。分层学习率（BERT `lr=2e-5`，head 层 ×5）、线性 warmup、梯度裁剪 1.0、
  每个 epoch 在 val 上**搜阈值**并保存最优 checkpoint。
- `evaluate.py`：评测入口。**默认用 checkpoint 里的阈值**（在评估集上重搜阈值会偏乐观，
  加 `--search_threshold` 才能复现那种行为，脚本会把两套数字都打出来做对照）。
- 公共部分（Dataset / 模型 / 阈值 / 指标 / 日志）全部在 `common/`，本文件夹只写"表示型特有的东西"。

## 关键实现细节（学生最容易踩的三个坑）

1. `encode()` 输出**已 L2 归一化**，所以余弦相似度 == 点积，可以直接塞进 FAISS 的 `IndexFlatIP`。
2. `num_hidden_layers=4` 是**只加载前 4 层权重**，参数量 45.6M（全量 12 层的 38%），课堂跑得快。
   想看全量效果就传 `--num_hidden_layers 12`（或干脆不传，但要自己确认默认值）。
3. `TripletDataset` 是**离线静态构建**（从正样本对 + 负样本池配三元组），
   不是"在线难负样本挖掘"。后者效果更好，留给学生当练习。

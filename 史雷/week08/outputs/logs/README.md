# outputs/logs/ —— 训练日志三件套（学生课后复看的唯一入口）

课上没有时间现场演示训练，所以**每个训练方法都会留下三个文件**，学生课后照着这三个文件
就能把「训练过程」重新看一遍：loss 怎么降、每个 epoch 多久、验证指标什么时候最好、
峰值显存吃了多少。出了问题（loss 不降 / NaN / 显存爆）第一件事也是翻这里。

---

## 一、三件套是什么

| 文件 | 内容 | 怎么用 |
|---|---|---|
| `<method>_train.json` | **结构化总结**：本次运行的命令行参数（`argv`/`args`）、环境（GPU/torch/transformers 版本）、每个 epoch 的 5 个指标、总耗时、参数量、峰值显存、最优 epoch | 想知道"这份结果是用哪组超参跑出来的" → 看 `args`；想画 epoch 级曲线 → 读 `epochs` |
| `<method>_steps.jsonl` | **每 N 步一行的明细**（N 由 `--log_every` 控制，默认 50）：`epoch / step / loss / lr / elapsed_s` | **画 loss 曲线就读这个**。一行一个 JSON，`pandas.read_json(path, lines=True)` 直接变 DataFrame |
| `<method>_console.log` | 这一次运行的**全部屏幕输出**（stdout + stderr 同步 tee） | 想看完整训练过程（包括 DataLoader 规模、模型参数量、每轮保存 checkpoint 的提示）时看它 |

纯评测方法（规则基线、`evaluate.py`）不训练，只写两个：

| 文件 | 内容 |
|---|---|
| `<method>_eval.json` | 评测结果：`metrics`（Acc / F1(weighted) / F1(正例) / 阈值）+ `argv` + `env` + `runtime_s` |
| `<method>_console.log` | 本次评测的完整屏幕输出 |

> **为什么 steps.jsonl 不是每步都写**：一次训练上万步，每步一行会变成几十 MB，学生反而打不开。
> 默认每 50 步够画出光滑曲线；要更细就加 `--log_every 10`。

> **为什么 console.log 里有时看不到进度条**：`tqdm` 在**非终端环境**（重定向/后台/日志捕获）
> 会自动关闭，避免几万行 `\r` 刷屏把日志撑爆。你在自己的终端里直接跑脚本时进度条是正常的。

---

## 二、本目录的文件清单

### 训练类（三件套齐全）

| 方法 | 命令 | 三件套前缀 |
|---|---|---|
| BiEncoder + CosineEmbeddingLoss | `python biencoder/train.py --loss cosine --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42 --log_every 50` | `biencoder_cosine_` |
| BiEncoder + TripletLoss | `python biencoder/train.py --loss triplet --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42 --log_every 50` | `biencoder_triplet_` |
| CrossEncoder | `python crossencoder/train.py --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42 --log_every 50` | `crossencoder_` |

### 评测类（`_eval.json` + `_console.log`）

| 方法 | 命令 | 产物 |
|---|---|---|
| BiEncoder-Cosine 评测 | `python biencoder/evaluate.py --ckpt outputs/checkpoints/biencoder_cosine_best.pt` | `biencoder_cosine_eval.json` |
| BiEncoder-Triplet 评测 | `python biencoder/evaluate.py --ckpt outputs/checkpoints/biencoder_triplet_best.pt` | `biencoder_triplet_eval.json` |
| CrossEncoder 评测 | `python crossencoder/evaluate.py --ckpt outputs/checkpoints/crossencoder_best.pt` | `crossencoder_eval.json` |
| 编辑距离 / 字符 Jaccard | `python baseline/edit_distance.py` | `edit_distance_eval.json` |
| BM25 | `python baseline/bm25.py` | `bm25_eval.json` |
| TF-IDF + LinearSVC | `python baseline/tfidf_svm.py` | `tfidf_svm_eval.json` |

三个基线还会**合并写一份** `baseline_eval.json`（谁跑就更新自己那行），方便一张表看全。

---

## 三、学生课后怎么用（三个可直接跑的例子）

### 1. 画 loss 曲线（最常用）

```python
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_json("outputs/logs/biencoder_cosine_steps.jsonl", lines=True)

for ep, g in df.groupby("epoch"):
    plt.plot(g["step"], g["loss"], label=f"epoch {ep}")
plt.xlabel("step"); plt.ylabel("train loss")
plt.title("BiEncoder-Cosine training loss")
plt.legend(); plt.grid(alpha=.3)
plt.show()
```

### 2. 看每个 epoch 的验证指标（判断收敛/过拟合）

```python
import json
doc = json.load(open("outputs/logs/biencoder_cosine_train.json", encoding="utf-8"))
print("命令行:", doc["argv"])
print("参数量:", doc["params"], " 峰值显存(MiB):", doc["peak_gpu_mb"])
for e in doc["epochs"]:
    print(e["epoch"], e["train_loss"], e["val_acc"], e["val_f1_weighted"], e["epoch_time_s"])
```

### 3. 横向对比四个方法（一张表）

```python
import json, pathlib
for name in ["biencoder_cosine", "biencoder_triplet", "crossencoder"]:
    d = json.load(open(f"outputs/logs/{name}_train.json", encoding="utf-8"))
    best = max(d["epochs"], key=lambda e: e["val_f1_weighted"])
    print(f"{name:<20} Acc={best['val_acc']:.4f} F1(w)={best['val_f1_weighted']:.4f} "
          f"F1(pos)={best['val_f1_pos']:.4f} 用时={d['total_elapsed_s']}s")
```

---

## 四、读日志时必须注意的三个口径（否则会得出错误结论）

1. **`val_f1_weighted` 与 `val_f1_pos` 不是一回事。** AFQMC 正例只占 31%，加权 F1 会被 69% 的
   多数类"托底"：实测同一模型 `F1(weighted)=0.6696` 而 `F1(正例)=0.4436`。
   **只报加权 F1 等于夸大了"找出相似句"的能力**，两个都要看。
2. **训练预算要一起看。** BERT 三路统一 3 epoch；只跑 1 epoch 会欠训练，结论会反过来。
   拿 1 epoch 的 CrossEncoder（F1 0.5689）去对 3 epoch 的 Cosine（0.6696）比，只会得出"欠训练"的假结论。
3. **`threshold` 是搜出来的，不是拍出来的。** BiEncoder 的 `val_f1_weighted` 是"在 val 上搜完阈值后"的分数；
   拿它去和"在评估集上重搜阈值"的分数比会系统性偏高。

---

## 五、`_full_rerun_master.log`

`_full_rerun_master.log` 是**本次（重构后）全量重跑**的总控日志，只记录每步的开始/结束时间与退出码，
用来核对「4 个训练 + 4 个评测」的整体耗时。它不是三件套的一部分，日常看指标不用管它。
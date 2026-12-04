# 第 8 周作业 · LCQMC 中文问句匹配

将[课件的 AFQMC 实验](../../courseware/week08/code/README.md)换成通用中文问句匹配。使用课件已附带的 LCQMC 数据，标签 `1` 表示两句询问意图相同，`0` 表示意图不同。[LCQMC 原论文](https://aclanthology.org/C18-1166/)

两种模型共用划分、随机种子和评价指标。保留测试集，从验证集和训练集中移除与后续划分重复的句对。查重时忽略句对顺序，并归一化 Unicode、大小写和空白。分词仍使用原文。每个 epoch 用验证集加权 F1 选择最优权重，测试时重新加载该权重。

| 划分 | 原始条数 | 去除跨划分重复后 | 正例数 |
| --- | ---: | ---: | ---: |
| 训练 | 30,000 | 29,939 | 17,475 |
| 验证 | 8,802 | 8,795 | 4,398 |
| 测试 | 12,500 | 12,500 | 6,250 |

| 模型 | 输入与训练目标 | 判定方式 |
| --- | --- | --- |
| BiEncoder | 共享基模分别编码两句，对非 padding token 做平均池化并归一化。用 `CosineEmbeddingLoss` 训练，标签 `0/1` 转成 `−1/+1` | 在验证集上以 `0.01` 为步长搜索余弦阈值，测试时用保存的阈值 |
| CrossEncoder | 将两句作为句对联合分词和编码，接二分类头，用交叉熵训练 | 取 logits 最大的类别 |

## 运行

在当前 `week08` 作业目录运行。默认使用 [UER 中文 RoBERTa 4 层基模](https://huggingface.co/uer/chinese_roberta_L-4_H-256)，首次运行下载权重。设备按 CUDA、MPS、CPU 的顺序自动选择，可通过 `--device` 指定。

```bash
uv run --python 3.12 --with-requirements requirements.txt python train.py biencoder
uv run --python 3.12 --with-requirements requirements.txt python train.py crossencoder
```

默认训练 3 轮，使用去除跨划分重复句对后的全部数据。可加 `--train-limit 4000` 在相同种子下抽取较小训练集，验证和测试仍使用完整划分。只检查流程时，可加 `--epochs 1 --train-limit 128 --eval-limit 128`。

可以给两个命令分别传 `--base-model`，参数接受兼容的 Hugging Face 编码器模型 ID 或完整的本地模型目录。使用 Hugging Face 模型 ID 时可加 `--revision` 固定版本。例如给 CrossEncoder 换用 [HFL RBT3](https://huggingface.co/hfl/rbt3)。使用相同基模可以控制基模这一变量。`--max-length` 对 BiEncoder 指单句的 token 上限，对 CrossEncoder 指合并句对的 token 上限。

```bash
uv run --python 3.12 --with-requirements requirements.txt python train.py crossencoder --base-model hfl/rbt3
```

`--data-dir` 可指向另一份兼容数据目录，需包含 `train_sample_30k.jsonl`、`validation.jsonl`、`test.jsonl`，每行提供 `sentence1`、`sentence2` 和 `label`（`0` 或 `1`）。

## 实测结果

在 Apple Silicon MPS 上，从训练集抽取同一批 4,000 条样本，各训练 3 轮。用全部 8,795 条验证样本选出第 3 轮 checkpoint，两种模型都在全部 12,500 条测试样本上评估。复现时在两个训练命令上加 `--train-limit 4000 --revision 68d674689f3c9d425e5436149c8acece077187f1`。

| 模型 | 准确率 | 加权 F1 | 正例 F1 |
| --- | ---: | ---: | ---: |
| BiEncoder | 0.7775 | 0.7754 | 0.7971 |
| CrossEncoder | 0.6583 | 0.6307 | 0.7317 |

BiEncoder 的验证集阈值为 `0.91`。在这一组训练样本和参数下，BiEncoder 的三项测试指标均较高。

## 训练产物

- `outputs/<模型类型>-<时间>/best/` 保存最优模型、分词器及 `match_config.json`。BiEncoder 的余弦阈值记录在 `validation.threshold`。
- 同目录的 `metrics.json` 记录数据条数、参数、各轮损失、验证指标和最终测试指标。`f1` 表示加权 F1，`f1_pos` 表示正例 F1。

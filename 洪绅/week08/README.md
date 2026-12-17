# 第八周作业 · 中文问句匹配

给定两条银行业务问句，判断用户表达的意图是否相同。使用课件自带的 BQ Corpus 和预训练模型 `hfl/chinese-roberta-wwm-ext`。这个模型的配置为 `model_type=bert`，可以直接复用课件的 `BertModel` 实现。两个模型分别从同一份预训练权重的前两层开始微调。

## 运行训练

在本作业目录运行以下命令。本机的 `py312` 环境已有 PyTorch、Transformers 和 scikit-learn，基模也已缓存。

```bash
conda activate py312
export HF_HUB_OFFLINE=1
python biencoder/train.py
python crossencoder/train.py
```

脚本按课程目录结构读取 `code/common` 和 `code/data/bq_corpus`。移动作业后，可用 `WEEK8_CODE` 指向课件的 `code` 目录。在其他机器上可安装课件的 `requirements.txt`，首次下载基模时取消 `HF_HUB_OFFLINE`，或用 `--base-model 本地模型目录` 指定权重。

## 两种模型怎样学习

| | BiEncoder | CrossEncoder |
|---|---|---|
| 输入 | 分别对两个问句分词，单句最多 32 个 token | 拼成 `[CLS] 问句一 [SEP] 问句二 [SEP]`，整对最多 64 个 token |
| 前向计算 | 两句通过同一个编码器，对有效 token 做均值池化并归一化，得到两个句向量 | 两句话在同一序列中交互，将最后一层的 `[CLS]` 向量送入二分类头 |
| 损失 | `CosineEmbeddingLoss(margin=0.3)`。正例拉近两个向量，负例的余弦相似度超过 0.3 时才产生惩罚 | `CrossEntropyLoss`。直接用 0、1 标签监督两个类别的 logits |
| 判定 | 验证集上选择加权 F1 最高的余弦阈值。训练损失的 margin 和预测阈值用途不同 | 取两个 logits 中较大者对应的类别 |

## 数据与评估

以 42 为随机种子，在 BQ 的训练、验证、测试文件内分别按标签比例抽样。两种模型共用 2,048 对训练样本、512 对验证样本和 1,024 对测试样本，其中正例分别为 1,021、257 和 521 对。忽略两句话的先后顺序后，三个抽样集合之间也没有重复句对。

默认 batch size 为 32，训练 2 轮。AdamW 对骨干使用 2e-5 学习率，对 CrossEncoder 新增的分类头使用 1e-4。每轮在验证集上计算指标并按加权 F1 保存最佳权重，训练结束后加载该权重评估测试集。BiEncoder 的测试预测沿用对应轮次的验证阈值。

每个模型的权重保存在 `<模型名>/outputs/best.pt`，逐轮训练损失、验证指标和最终测试指标在同目录的 `metrics.json` 中，其中 `f1` 表示加权 F1，`f1_pos` 表示相似问句这一类的 F1。

若要使用课件打包的全部 BQ 数据，在对应命令末尾加上 `--full --output-dir biencoder/outputs-full` 或 `--full --output-dir crossencoder/outputs-full`，即可使用 10,000 对训练样本、8,620 对验证样本和 8,620 对测试样本。

## 本次测试结果

| 模型 | 选中轮次 | Accuracy | 加权 F1 | 正例 F1 |
|---|---:|---:|---:|---:|
| biencoder | 2 | 68.26% | 0.6826 | 0.6804 |
| crossencoder | 2 | 53.61% | 0.4677 | 0.6605 |

BiEncoder 的验证集阈值为 0.75。CrossEncoder 第一轮验证集正例 F1 为 0，第二轮开始识别正例，但测试准确率仅为 53.61%。这次小样本、两层骨干的实验中，BiEncoder 的三项测试指标都更高。

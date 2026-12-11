# baseline/ —— 三个「不训 BERT」的基线

**一句话定位**：先用最传统的方法把地板量出来，后面的 BERT 提升才有参照系。

为什么必须做基线（面试/汇报时最容易被问的一句）：
你说"我的模型 F1 0.67"，面试官会问"**基线多少？**"。答不出来，这个数字就没有意义。
这三个基线给出了一条清晰的能力阶梯：

```
编辑距离/字符 Jaccard（0 训练、纯字面）
        <  BM25（0 训练，带 IDF 与长度归一化）
        <  TF-IDF + LinearSVC（弱训练，从数据学权重）
        <  BERT（预训练 + 微调，懂语义）
```

## 三个脚本

| 脚本 | 方法 | 是否训练 | 阈值来源 |
|---|---|---|---|
| `edit_distance.py` | 归一化编辑距离 + 字符 Jaccard（两个变体） | 否 | 在 val 上搜 101 个阈值点 |
| `bm25.py` | 手写 Okapi BM25（单字 + 双字 token，IDF 来自**训练集**） | 否 | 在 val 上用 `search_threshold` 自适应区间搜索 |
| `tfidf_svm.py` | 字符 1~3 gram TF-IDF + LinearSVC | 是（秒级~分钟级） | `decision_function` 上也搜阈值 |

```bash
python baseline/edit_distance.py
python baseline/bm25.py
python baseline/tfidf_svm.py
```

## 产物

每个脚本写自己的 `<method>_eval.json` + `<method>_console.log`，
并**合并**写一份 `outputs/logs/baseline_eval.json`（谁跑就更新自己那行），方便一张表看全。

```json
{
  "dataset": "afqmc / validation.jsonl（全量 4,316 条）",
  "methods": {
    "edit_distance": {"metrics": {...}, "variants": {...}},
    "bm25":          {"metrics": {...}, "k1": 1.5, "b": 0.75},
    "tfidf_svm":     {"metrics": {...}, "n_features": 300000}
  }
}
```

## 三个实现选择的原因（学生常问）

1. **为什么 BM25 自己写、不用 `rank_bm25`？**
   `BM25Okapi.get_scores(q)` 只能对**整个语料库**打分，没法给"某一对句子"打分。
   本项目要 pair 级打分，手写公式反而更短更清楚（还能讲清 k1/b 各管什么）。
   本机装了 `rank_bm25`，但用在这里会绕。
2. **为什么中文不分词、用「单字 + 双字」？**
   词典分词在"花呗/借呗"这类领域词上常切错，而 BM25 对切错很敏感（词对不上 → IDF 失真）。
   单字 + bigram 不需要词典、离线确定、对 13 字短句足够。
3. **为什么 SVM 也要搜阈值？**
   `LinearSVC` 的 `decision_function` 默认切点是 0，但在正例只占 31% 的不均衡数据上，
   0 几乎从来不是最优切点。脚本会同时打印"阈值=0 时"的分数做对照，差多少一目了然。

## 注意

- 阈值只能在 **validation** 上搜（`--split` 默认就是 validation）。
- AFQMC 的 `test.jsonl` 标签全是 -1（CLUE 竞赛未公开），拿它算指标没有意义。
- 这三个脚本**纯 CPU**，不占显存，可以边训 BERT 边跑。

# eval/ —— 横向对比、同口径复评与 Bad Case 分析

**一句话定位**：训练完不是结束——怎么比、比什么口径、错在哪，全在这个目录。

三个脚本各解决一个"结论会不会被搞错"的问题：

| 脚本 | 解决什么问题 | 命令 |
|---|---|---|
| `compare_methods.py` | 三种 BERT 方案在同一 val 上到底谁高谁低？出对比图 | `python eval/compare_methods.py` |
| `eval_same_subset.py` | 全量 val 与 200 条采样**口径不同**，怎么真正可比？ | `python eval/eval_same_subset.py --n_samples 200 --seed 42` |
| `analyze_badcases.py` | 错的是 FP 还是 FN？错在高置信还是临界？ | `python eval/analyze_badcases.py` |

## 1）`compare_methods.py` —— 三路 BERT 横向对比

```bash
python eval/compare_methods.py --split validation --batch_size 64
```

- 读 `outputs/checkpoints/` 下三个 checkpoint（BiEncoder-Cosine / BiEncoder-Triplet / CrossEncoder），
  在**同一个 val** 上重评，输出控制台对比表 + 柱状图 + 相似度分布图。
- **训练轮数从 checkpoint 的 `args.epochs` 读**，不写死。写死会留下"图标题说 1 epoch、实际跑了 3 epoch"
  的自相矛盾结论（本项目真实踩过）。
- 对比结论要小心：BiEncoder 需要阈值搜索、CrossEncoder 是 argmax，**决策方式本身不同**，
  表里会标注每行的决策方式。

## 2）`eval_same_subset.py` —— 同口径复评（本项目最有价值的一条口径纪律）

```bash
python eval/eval_same_subset.py --n_samples 200 --seed 42
# 把"类别平衡采样"消融的 checkpoint 也拉进来比
python eval/eval_same_subset.py --extra_ckpt "CrossEncoder(平衡)=outputs/checkpoints/crossencoder_balanced_best.pt"
```

**为什么需要它**：BERT 三路默认在 val **全量 4,316 条**评估；如果某次结论只在
**200 条随机采样（seed=42）**上算过，直接和全量数字并列会误导。

更隐蔽的是：**即使两处都写 `seed=42`，采样函数不同也会让样本几乎不重叠**。
所以"可比"必须**显式构造**：本脚本固定 seed 取同一批 200 条，把三路 BERT 都放上去重评，
三列指标（Acc / F1(w) / F1(正例)）逐行可比。

## 3）`analyze_badcases.py` —— 错在哪

```bash
python eval/analyze_badcases.py                               # 默认分析 BiEncoder-Cosine
python eval/analyze_badcases.py --model_type crossencoder \
    --ckpt outputs/checkpoints/crossencoder_best.pt --n_cases 20
```

- 把错误拆成 **FP（假阳性）/ FN（假阴性）** × **高置信（|Δscore|>0.15）/ 临界** 四个格子。
- 统计两类错误的**字符 Jaccard 均值 / 句子长度差**，直接指向不同根因：
  FP 往往是"词汇高度重叠但语义不同"，FN 往往是"换了说法但意思一样"。
- 输出典型样例 + 优化方向建议。
- **建议文案里的超参从 checkpoint `args` 读**，不硬编码（避免"建议文案说 4 层 × 1 epoch、实际 3 epoch"）。

## 产物

| 路径 | 内容 |
|---|---|
| `outputs/logs/method_comparison.json` | 三路对比结果 |
| `outputs/figures/method_comparison_bar.png` | Acc / F1 柱状图 |
| `outputs/figures/biencoder_sim_distributions.png` | 两种 Loss 的相似度分布对照 |
| `outputs/figures/<model>_badcase_dist.png` | FP/FN 的分数分布（bad case 分析） |

## 依赖

```bash
pip install torch transformers scikit-learn matplotlib
```

三个脚本都是**纯评测**（不训练），只读已有 checkpoint，所以跑得很快（分钟级）。

# week8 文本匹配作业：更换数据集（AFQMC → LCQMC）

## 一、实验设置

- 唯一变量：数据集。课堂主线 AFQMC（金融域）→ 本次 LCQMC（通用域）
- 锁定项：4 层 BERT、3 epoch、batch 32、seed 42、max_length 单句 64 / 句对 128，与课堂一致
- 数据：LCQMC train 30,000（正例 58.4%）/ validation 8,802（正例 50.0%）
- 课堂对照：AFQMC train 34,334（正例 30.8%）/ val 4,316（正例 31.0%）
- 产物隔离：全部训练/评测输出重定向到 `homework/outputs/`，项目 `outputs/` 零写入

## 二、LCQMC 主结果（validation 8,802 条）

| 方法 | Acc | F1(weighted) | F1(正例) | 阈值 | AUC | 训练(s) | 参数量(M) | 峰值显存(MB) |
|---|---|---|---|---|---|---|---|---|
| BiEncoder-Cosine（LCQMC） | 0.7299 | 0.7283 | 0.7494 | 0.82 | 0.8054 | 195.0 | 45.6 | 1406 |
| BiEncoder-Triplet（LCQMC） | 0.7197 | 0.7192 | 0.7070 | 0.88 | 0.8031 | 166.8 | 45.6 | 1820 |
| CrossEncoder（LCQMC） | 0.7949 | 0.7945 | 0.8043 | - | - | 184.2 | 45.6 | 1451 |
| BM25（LCQMC） | 0.7213 | 0.7202 | 0.7376 | 67.76 | - | - | - | - |

## 三、与课堂 AFQMC 对照（不同数据集，只比趋势不比绝对值）

| 方法 | AFQMC Acc | LCQMC Acc | 差 | AFQMC F1(正例) | LCQMC F1(正例) | 差 |
|---|---|---|---|---|---|---|
| BiEncoder-Cosine | 0.6830 | 0.7299 | 0.0469 | 0.4144 | 0.7494 | 0.3350 |
| BiEncoder-Triplet | 0.6571 | 0.7197 | 0.0626 | 0.4527 | 0.7070 | 0.2543 |
| CrossEncoder | 0.6863 | 0.7949 | 0.1086 | 0.3760 | 0.8043 | 0.4283 |
| BM25 | 0.6307 | 0.7213 | 0.0906 | 0.3739 | 0.7376 | 0.3637 |

## 四、结论

- **交互型 vs 表示型的相对关系被数据集反转了**：LCQMC 上 CrossEncoder 明显领先，F1(w) 0.7945 vs Bi-Cosine 0.7283（+0.0662）；而课堂 AFQMC 上 CrossEncoder 的 F1(w) 实际略低于 Bi-Cosine（0.6620 vs 0.6685）。说明「CrossEncoder 一定更准」并不普适：LCQMC 正负均衡、句面重叠强，全层交互的优势才充分体现；AFQMC 负例多且语义边界模糊，单塔阈值切分反而更占优。
- **Triplet 与 Cosine 的正例 F1 关系**：LCQMC 上 Triplet 0.7070 vs Cosine 0.7494（-0.0424）；课堂 AFQMC 上 Triplet 更高（0.4527 vs 0.4144）。本次未复现，说明负例构造方式比损失函数本身影响更大。
- **词面基线的相对位置变化**：BM25 在 LCQMC 上 F1(正例) 0.7376，与 Bi-Cosine 0.7494 相差 0.0118；课堂 AFQMC 上 BM25 只比 BERT 低约 4 个点。LCQMC 是通用域、句面重叠更强，BM25 天然占优——**域的「字面可分性」直接决定基线能到什么水平**。
- **阈值必须重标**：LCQMC 上各模型最优阈值见上表，与课堂 AFQMC 的 0.55（Cosine）/ 0.80（Triplet）明显不同；沿用旧阈值会系统性掉点。
- **训练集配比差异**：LCQMC train 正例 58.4%，AFQMC 只有 30.8%。在 LCQMC 上 F1(w) 与 F1(正例) 的差距远小于 AFQMC，说明课堂「不均衡任务必须单独看 F1(正例)」的教训在均衡数据上会被掩盖——换数据后要重新判断该看哪个指标。

## 五、复现方式

```bash
python homework/prepare_data.py     # 组织 LCQMC 成课程脚本要求的三文件
python homework/run_bm25.py         # 词面基线
python homework/run_compare.py      # 3 个模型训练 + 评测
python homework/analysis.py         # 生成本报告
```

产物目录：`homework/outputs/`（checkpoints / logs / figures），数据：`homework/data/lcqmc/`

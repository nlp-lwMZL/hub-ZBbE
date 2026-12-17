# -*- coding: utf-8 -*-
"""
common —— 所有方法共用的底座（数据 / 模型 / 评估 / 阈值 / 日志）

为什么要有这个包（教学点）：
  项目里有 4 个训练方法和 3 个规则基线，它们**必须共用同一份数据加载、同一份模型定义、
  同一套评估口径**。否则「BiEncoder 的 F1」和「CrossEncoder 的 F1」就不是在同一把尺子上量的，
  对比表会失去意义。把这些东西放进 `common/`，任何一个方法文件夹里的脚本都只写自己的
  训练/推理差异部分，公共逻辑永远只有一处实现。

模块一览：
  common/data.py         句对 / 三元组 / 交互型三套 Dataset 与 DataLoader 工厂
  common/model.py        BiEncoder（表示型）、CrossEncoder（交互型）模型定义
  common/model_paths.py  本地预训练模型路径解析（向上逐级查找 pretrain_models/）
  common/threshold.py    阈值搜索：把连续相似度变成 0/1 标签
  common/metrics.py      Acc / F1(weighted) / F1(正例) 与 BiEncoder/CrossEncoder 评估循环
  common/log_utils.py    训练/评测日志三件套（train.json / steps.jsonl / console.log）

使用方式（项目里每个方法文件夹的脚本都这么写）：
  import sys
  from pathlib import Path
  PROJECT_ROOT = Path(__file__).resolve().parents[1]   # 本文件在 <项目>/<方法>/xxx.py
  sys.path.insert(0, str(PROJECT_ROOT))                # 让 `import common` 能找到

  from common.data import build_pair_loaders
  from common.model import build_biencoder
  from common.metrics import eval_biencoder
  from common.log_utils import TrainLogger
"""

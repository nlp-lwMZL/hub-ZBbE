# -*- coding: utf-8 -*-
"""
编辑距离 / 字符 Jaccard 基线 —— 「一个模型都不训」能到多少分？

为什么要先做这个基线（教学价值，别跳过）：
  学生做完 BERT 看到 F1 ~0.66 会以为"这就是深度学习的力量"，但其实**字面相似度**在
  中文句对上已经能拿到相当高的分数（AFQMC 里很多句子只改了几个字）。
  先量化"零训练基线"，后面 BERT 的提升才是可解释的净收益。
  这是简历/汇报里非常有用的一句话：「相比字符级基线提升 +X 个百分点」。

两个基线（都不用训练，纯手工算法）：
  1. 归一化编辑距离（Levenshtein ratio）：把 s1 改成 s2 最少要几步，再归一化到 0~1。
     优点：直观；缺点：对词序/同义替换完全无感。
  2. 字符 Jaccard：两个句子**字符集合**的交集/并集。
     优点：对"多几个字/少几个字"不敏感；缺点：完全丢失语序，短句容易虚高。

两者都需要一个阈值把 0~1 相似度切成 0/1 标签 —— 用 common.threshold 统一口径。

使用方式（在项目根目录下执行）：
  python baseline/edit_distance.py
  python baseline/edit_distance.py --split validation

产物：
  outputs/logs/edit_distance_eval.json    本次评测结果（含两个变体）
  outputs/logs/edit_distance_console.log  本次运行的屏幕输出
  outputs/logs/baseline_eval.json         三个基线共用的汇总表（其它脚本会往里追加）

依赖：
  pip install scikit-learn     # 只用 sklearn 算 F1（无 torch，纯 CPU，秒级）
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import sys
import time
from pathlib import Path

# ── 让 `import common` 能找到项目根（本文件在 <项目>/baseline/xxx.py）──────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from common.data import load_jsonl
from common.log_utils import EvalLogger
from common.metrics import binary_metrics
from common.threshold import find_best_threshold

# ── 默认路径 ──────────────────────────────────────────────────────────────
ROOT     = Path(__file__).parent.parent
DATA_DIR = ROOT / "data" / "afqmc"
LOG_DIR  = ROOT / "outputs" / "logs"


# ── 两个相似度函数 ────────────────────────────────────────────────────────

def levenshtein_ratio(a: str, b: str) -> float:
    """
    归一化编辑距离：1 - 编辑距离 / 较长串长度（值域 0~1，越大越像）。

    为什么用滚动数组而不是二维表：
      二维 DP 在长句上内存是 O(n*m)；这里只留上一行，O(min(n,m))，且代码更短。
      句子均值 13 字，其实怎么都够快，但这是面试常考的写法，顺便教掉。

    边界：两句都为空时定义为 1.0（完全一样）；一句为空时按长度归一化。
    """
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0.0

    # 让 b 是较短的那个，节省空间
    if la < lb:
        a, b, la, lb = b, a, lb, la

    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ca == b[j - 1] else 1
            cur[j] = min(prev[j] + 1,        # 删除
                         cur[j - 1] + 1,     # 插入
                         prev[j - 1] + cost) # 替换
        prev = cur
    return 1.0 - prev[lb] / max(la, lb)


def char_jaccard(a: str, b: str) -> float:
    """
    字符集合的 Jaccard 系数 = |A∩B| / |A∪B|（值域 0~1）。

    为什么用"集合"而不是"多重集"：
      集合完全忽略字频与语序，是最糙的字面相似度；正因为糙，它才能当"下限基线"。
      想更细可以换 n-gram 集合（2-gram 会开始带一点语序信息），留给学生自己试。
    """
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / union if union else 0.0


# ── 汇总到 baseline_eval.json（三个基线共用一个文件）──────────────────────

def update_baseline_summary(method: str, metrics: dict, runtime_s: float, **extra) -> None:
    """
    把本次结果合并进 outputs/logs/baseline_eval.json。

    为什么三个基线写同一个文件：
      老师/学生期末对比"规则基线 vs BERT"时最想看的是一张表，
      分成三个文件就得自己拼；合并写既能单独更新（谁跑了谁覆盖自己那行），
      又不会互相冲掉（读-改-写）。
    """
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = LOG_DIR / "baseline_eval.json"
    doc = {}
    if path.exists():
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            doc = {}          # 文件损坏就重建，不让一个坏文件把三个基线全卡住
    doc.setdefault("dataset", "afqmc / validation.jsonl（全量 4,316 条）")
    doc.setdefault("note", "三个无训练/弱训练基线，与 BERT 三路同口径（Acc / F1 weighted / F1 正例）")
    methods = doc.setdefault("methods", {})
    methods[method] = {"metrics": metrics, "runtime_s": round(float(runtime_s), 2), **extra}
    doc["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[log] 基线汇总已更新 → {path.relative_to(ROOT)}")


# ── 主流程 ────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="编辑距离 / 字符 Jaccard 基线")
    parser.add_argument("--data_dir", default=str(DATA_DIR), type=str)
    parser.add_argument("--split",    default="validation", choices=["validation", "test"],
                        help="评估集（test 无 positives，建议用 validation）")
    parser.add_argument("--limit",    default=0, type=int,
                        help="只评估前 N 条（0=全量；调试时可设 500 秒出结果）")
    return parser.parse_args()


def main():
    args = parse_args()
    logger = EvalLogger(method="edit_distance", args=args, root=ROOT)

    t0 = time.time()
    rows = load_jsonl(Path(args.data_dir) / f"{args.split}.jsonl")
    if args.limit > 0:
        rows = rows[: args.limit]
    labels = [r["label"] for r in rows]
    print(f"数据集: {args.split}.jsonl  样本数 {len(rows):,}  "
          f"正例 {sum(labels)}/{len(labels)} = {sum(labels)/max(len(labels),1)*100:.1f}%")

    # ── 1) 归一化编辑距离 ────────────────────────────────────────────────
    t_lev = time.time()
    lev_scores = [levenshtein_ratio(r["sentence1"], r["sentence2"]) for r in rows]
    lev_cost = time.time() - t_lev

    # 相似度天然落在 0~1 → 直接用 101 点等距搜索（与 BiEncoder 完全同一口径）
    lev_thr = find_best_threshold(lev_scores, labels)
    lev_met = binary_metrics(labels, [int(s >= lev_thr) for s in lev_scores])
    lev_met["threshold"] = lev_thr

    # ── 2) 字符 Jaccard ─────────────────────────────────────────────────
    t_jac = time.time()
    jac_scores = [char_jaccard(r["sentence1"], r["sentence2"]) for r in rows]
    jac_cost = time.time() - t_jac

    jac_thr = find_best_threshold(jac_scores, labels)
    jac_met = binary_metrics(labels, [int(s >= jac_thr) for s in jac_scores])
    jac_met["threshold"] = jac_thr

    # ── 结果表 ──────────────────────────────────────────────────────────
    print(f"\n{'='*72}")
    print(f"编辑距离 / 字符 Jaccard 基线（{args.split}，{len(rows):,} 条）")
    print(f"{'方法':<22}{'阈值':>8}{'Acc':>9}{'F1(w)':>9}{'F1(pos)':>9}{'耗时':>9}")
    print("-" * 72)
    print(f"{'归一化编辑距离':<22}{lev_thr:>8.2f}{lev_met['accuracy']:>9.4f}"
          f"{lev_met['f1']:>9.4f}{lev_met['f1_pos']:>9.4f}{lev_cost:>8.1f}s")
    print(f"{'字符 Jaccard':<22}{jac_thr:>8.2f}{jac_met['accuracy']:>9.4f}"
          f"{jac_met['f1']:>9.4f}{jac_met['f1_pos']:>9.4f}{jac_cost:>8.1f}s")
    print("\n注：两个分数都在 validation 上搜阈值（101 个候选点，取 weighted F1 最高）。")
    print("    这两个基线完全不用训练，却已经不低 —— 说明 AFQMC 里大量样本靠字面就能判对，")
    print("    BERT 的收益要从这个基线往上算净提升，而不是从 0 开始算。")

    runtime = time.time() - t0
    # 主结果取两者中 weighted F1 更高的那个（一般是编辑距离）
    if lev_met["f1"] >= jac_met["f1"]:
        primary_name, primary = "levenshtein", lev_met
    else:
        primary_name, primary = "char_jaccard", jac_met

    update_baseline_summary(
        "edit_distance", primary, runtime,
        primary_variant=primary_name,
        variants={"levenshtein": lev_met, "char_jaccard": jac_met},
        n_samples=len(rows),
    )
    logger.finalize(
        metrics=primary,
        primary_variant=primary_name,
        variants={"levenshtein": lev_met, "char_jaccard": jac_met},
        n_samples=len(rows),
        split=args.split,
    )


if __name__ == "__main__":
    main()

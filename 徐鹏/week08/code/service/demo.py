# -*- coding: utf-8 -*-
"""
服务层 Demo —— 用 5~10 条 AFQMC 真实样本把 match / search / merge 三个接口跑通

为什么单独写 demo（教学价值）：
  训练脚本的输出是"指标"，业务方看不懂 0.6696 意味着什么；而 demo 的输出是
  「这两句话被判为相似、得分 0.93」「查询'花呗分期'召回 3 条，第 1 条是…」——
  **同样的模型，换成业务语言**。课上演示、面试讲项目时说的就是这些例子。

三个接口各自演示什么：
  1. match  ：拿真实标注的对子（有 gold label）跑，能直接看到"对/错"
  2. search ：8 条文档一次编码，然后查询排序 —— 体现 BiEncoder「向量可预计算」的优势
  3. merge  ：把 4 组同义对 + 2 条无关句混在一起，看并查集怎么分组、
              中间地带的候选对怎么进 needs_review

使用方式（在项目根目录下执行）：
  python service/demo.py
  python service/demo.py --k 3 --high 0.85 --low 0.60
  python service/demo.py --ckpt outputs/checkpoints/biencoder_triplet_best.pt

产物：
  只打印到屏幕（demo 不产出日志文件；训练/评测日志在 outputs/logs/ 下）

依赖：
  pip install torch transformers        # 缺了就自动降级，仍然能跑通
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from common.data import load_jsonl
from service.match_service import MatchService

ROOT     = Path(__file__).parent.parent
DATA_DIR = ROOT / "data" / "afqmc"


def parse_args():
    parser = argparse.ArgumentParser(description="文本匹配服务 Demo（match / search / merge）")
    parser.add_argument("--ckpt",  default=None, type=str,
                        help="BiEncoder checkpoint；默认 outputs/checkpoints/biencoder_cosine_best.pt")
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    parser.add_argument("--seed",  default=42, type=int)
    parser.add_argument("--k",     default=3, type=int, help="search 返回条数")
    parser.add_argument("--high",  default=0.85, type=float, help="merge 的自动合并阈值")
    parser.add_argument("--low",   default=0.60, type=float, help="merge 的人工复核阈值")
    return parser.parse_args()


def main():
    args = parse_args()
    print("=" * 78)
    print("文本匹配服务 Demo（AFQMC 样本）")
    print("=" * 78)

    # ── 0) 加载服务 ──────────────────────────────────────────────────────
    svc = MatchService(ckpt_path=args.ckpt)
    info = svc.info()
    print(f"服务状态 : {info}")
    if svc.degraded:
        print("\n⚠ 当前为**降级模式**（模型没加载成功），下面的分数来自字符 Jaccard，不是模型水平。")
        print(f"  原因：{svc.degrade_reason}")
        print("  修复：先跑 python biencoder/train.py --loss cosine，再重跑本 demo。")
    print()

    # ── 1) 取样：正例对 4 组 + 负例对 2 组（固定 seed，结果可复现）────────
    rows = load_jsonl(DATA_DIR / f"{args.split}.jsonl")
    rng = random.Random(args.seed)
    pos_rows = [r for r in rows if r["label"] == 1]
    neg_rows = [r for r in rows if r["label"] == 0]
    pos_samples = rng.sample(pos_rows, min(4, len(pos_rows)))
    neg_samples = rng.sample(neg_rows, min(2, len(neg_rows)))

    # ══════════════════════════════════════════════════════════════════
    # 【1】match：判断两句话是否同义
    # ══════════════════════════════════════════════════════════════════
    print("=" * 78)
    print("【1】match(a, b) —— 两句话是不是同一个意思（括号内为真实标签，用来判对错）")
    print("=" * 78)
    n_correct = 0
    for i, r in enumerate(pos_samples + neg_samples, 1):
        res = svc.match(r["sentence1"], r["sentence2"])
        ok = (res["label"] == r["label"])
        n_correct += int(ok)
        mark = "✓" if ok else "✗"
        gold = "相似" if r["label"] == 1 else "不相似"
        print(f"[{i}] {mark} gold={gold:<3} pred={res['label']} "
              f"score={res['score']:.4f} (阈值 {res['threshold']:.2f})")
        print(f"      A: {r['sentence1']}")
        print(f"      B: {r['sentence2']}")
    print(f"\n小样本命中率：{n_correct}/{len(pos_samples) + len(neg_samples)}"
          f"（样本太少，不代表整体指标；整体指标看 outputs/logs/*_eval.json）")

    # ══════════════════════════════════════════════════════════════════
    # 【2】search：从一批文档里召回最像的 k 条
    # ══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 78)
    print("【2】search(query, k) —— 文档向量预编码后按余弦排序（BiEncoder 的核心优势）")
    print("=" * 78)
    docs = [{"id": f"d{i:02d}", "text": r["sentence2"]}
            for i, r in enumerate(pos_samples + neg_samples, 1)]
    svc.set_documents(docs)
    print(f"文档库（{len(docs)} 条）：")
    for d in docs:
        print(f"  {d['id']}: {d['text']}")

    query = pos_samples[0]["sentence1"]
    print(f"\n查询 : {query}")
    print(f"Top-{args.k}：")
    for hit in svc.search(query, k=args.k):
        text = next(d["text"] for d in docs if d["id"] == hit["id"])
        print(f"  rank={hit['rank']}  id={hit['id']}  score={hit['score']:.4f}  {text}")

    # ══════════════════════════════════════════════════════════════════
    # 【3】merge：一批事件里哪些其实是同一件事
    # ══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 78)
    print(f"【3】merge(events, high={args.high}, low={args.low}) —— 事件去重 + 人工复核")
    print("=" * 78)
    # 构造：4 组"同义对"各拆成两条事件（应当被合并），再加 2 条互不相关的事件
    events, expect_pairs = [], []
    for i, r in enumerate(pos_samples, 1):
        a_id, b_id = f"e{i}a", f"e{i}b"
        events.append({"id": a_id, "text": r["sentence1"]})
        events.append({"id": b_id, "text": r["sentence2"]})
        expect_pairs.append((a_id, b_id))
    for j, r in enumerate(neg_samples, 1):
        events.append({"id": f"n{j}", "text": r["sentence1"]})

    print(f"输入 {len(events)} 条事件（其中 {len(expect_pairs)} 组是已知同义对）：")
    for e in events:
        print(f"  {e['id']}: {e['text']}")

    merged = svc.merge(events, threshold_high=args.high, threshold_low=args.low)
    print(f"\n分组结果（{len(merged['groups'])} 组，degraded={merged['degraded']}）：")
    for g in merged["groups"]:
        members = ", ".join(g["members"])
        print(f"  {g['group_id']}（{g['size']} 条）: {members}")

    print(f"\n需要人工复核的候选对（{len(merged['needs_review'])} 对，"
          f"{args.low} <= score < {args.high}）：")
    if merged["needs_review"]:
        for p in merged["needs_review"]:
            print(f"  {p['a']} ~ {p['b']}  score={p['score']:.4f}")
    else:
        print("  （无：所有对子要么足够像被自动合并，要么足够不像被忽略）")

    # 简单核对：已知同义对是否落在同一组
    group_of = {m: g["group_id"] for g in merged["groups"] for m in g["members"]}
    hit = sum(1 for a, b in expect_pairs if group_of.get(a) == group_of.get(b))
    print(f"\n已知同义对被正确分到同组：{hit}/{len(expect_pairs)}")
    print("\n" + "=" * 78)
    print("Demo 结束：match / search / merge 三个接口均已跑通")
    print("=" * 78)


if __name__ == "__main__":
    main()

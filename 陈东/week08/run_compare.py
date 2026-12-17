"""
作业编排：在 LCQMC 上训练 BiEncoder(cosine/triplet) + CrossEncoder，并各自评测。

产物隔离方式：
  不再"先写项目 outputs/ 再搬运"，而是在 import 课程模块后把
  ROOT / OUTPUT_DIR / CKPT_DIR / LOG_DIR / DATA_DIR / BERT_PATH 全部重定向到
  homework/outputs，训练和评测直接落作业目录，项目 outputs/ 零写入。

唯一变量是数据集（AFQMC → LCQMC）；层数/epoch/batch/seed 与课堂主线一致。

用法：
  python homework/run_compare.py               # 3 训练 + 3 评测
  python homework/run_compare.py --skip-done   # 已有 ckpt 则跳过训练
  python homework/run_compare.py --only crossencoder
"""

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from work8_common import (COMMON_TRAIN, HW_CKPT, HW_DATA, HW_OUTPUT, TAG,
                          ensure_course_on_path, redirect)

import argparse

ensure_course_on_path()


def _run_module_argv(module, argv):
    """把 sys.argv 伪装成命令行，然后调用课程模块的 main()（模块常量已重定向）。"""
    old = sys.argv
    sys.argv = argv
    try:
        module.main()
    finally:
        sys.argv = old


def train_biencoder(loss: str):
    import biencoder.train as bt
    redirect(bt)
    ckpt = HW_CKPT / f"biencoder_{loss}_{TAG}_best.pt"
    print(f"\n{'='*70}\n>>> BiEncoder-{loss} 训练（LCQMC）\n{'='*70}", flush=True)
    _run_module_argv(bt, [
        "biencoder/train.py",
        "--loss", loss,
        "--data_dir", str(HW_DATA),
        "--bert_path", str(bt.BERT_PATH),
        "--tag", TAG,
        "--num_hidden_layers", str(COMMON_TRAIN["num_hidden_layers"]),
        "--epochs", str(COMMON_TRAIN["epochs"]),
        "--batch_size", str(COMMON_TRAIN["batch_size"]),
        "--seed", str(COMMON_TRAIN["seed"]),
    ])
    return ckpt


def eval_biencoder(loss: str):
    import biencoder.evaluate as be
    redirect(be)
    ckpt = HW_CKPT / f"biencoder_{loss}_{TAG}_best.pt"
    if not ckpt.exists():
        print(f"[warn] 缺 ckpt {ckpt}，跳过评测")
        return
    print(f"\n{'='*70}\n>>> BiEncoder-{loss} 评测\n{'='*70}", flush=True)
    _run_module_argv(be, [
        "biencoder/evaluate.py",
        "--ckpt", str(ckpt),
        "--data_dir", str(HW_DATA),
        "--bert_path", str(be.BERT_PATH),
        "--tag", TAG,
    ])


def train_crossencoder():
    import crossencoder.train as ct
    redirect(ct)
    print(f"\n{'='*70}\n>>> CrossEncoder 训练（LCQMC）\n{'='*70}", flush=True)
    _run_module_argv(ct, [
        "crossencoder/train.py",
        "--data_dir", str(HW_DATA),
        "--bert_path", str(ct.BERT_PATH),
        "--tag", TAG,
        "--num_hidden_layers", str(COMMON_TRAIN["num_hidden_layers"]),
        "--epochs", str(COMMON_TRAIN["epochs"]),
        "--batch_size", str(COMMON_TRAIN["batch_size"]),
        "--seed", str(COMMON_TRAIN["seed"]),
    ])
    return HW_CKPT / f"crossencoder_{TAG}_best.pt"


def eval_crossencoder():
    import crossencoder.evaluate as ce
    redirect(ce)
    ckpt = HW_CKPT / f"crossencoder_{TAG}_best.pt"
    if not ckpt.exists():
        print(f"[warn] 缺 ckpt {ckpt}，跳过评测")
        return
    print(f"\n{'='*70}\n>>> CrossEncoder 评测\n{'='*70}", flush=True)
    _run_module_argv(ce, [
        "crossencoder/evaluate.py",
        "--ckpt", str(ckpt),
        "--data_dir", str(HW_DATA),
        "--bert_path", str(ce.BERT_PATH),
        "--tag", TAG,
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-done", action="store_true", help="已有 ckpt 则跳过训练")
    ap.add_argument("--only", choices=["biencoder", "crossencoder"], default=None)
    args = ap.parse_args()

    print(f"作业输出目录：{HW_OUTPUT}")
    print(f"数据目录    ：{HW_DATA}")
    t_all = time.time()

    if args.only in (None, "biencoder"):
        for loss in ("cosine", "triplet"):
            ckpt = HW_CKPT / f"biencoder_{loss}_{TAG}_best.pt"
            if not (args.skip_done and ckpt.exists()):
                train_biencoder(loss)

    if args.only in (None, "crossencoder"):
        ckpt = HW_CKPT / f"crossencoder_{TAG}_best.pt"
        if not (args.skip_done and ckpt.exists()):
            train_crossencoder()

    if args.only in (None, "biencoder"):
        for loss in ("cosine", "triplet"):
            eval_biencoder(loss)

    if args.only in (None, "crossencoder"):
        eval_crossencoder()

    print(f"\n全部完成，总耗时 {(time.time()-t_all)/60:.1f} 分钟")
    print("下一步：python homework/analysis.py")


if __name__ == "__main__":
    main()

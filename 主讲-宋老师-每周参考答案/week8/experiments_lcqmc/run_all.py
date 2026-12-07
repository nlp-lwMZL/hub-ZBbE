"""
LCQMC 一键跑全套 BERT 三方法。

执行顺序（在当前进程内）：
  1) BiEncoder + CosineEmbeddingLoss
  2) BiEncoder + TripletLoss
  3) CrossEncoder + CrossEntropyLoss

运行：
  python run_all.py
  python run_all.py --epochs 1   # 透传给三个训练脚本

输出：
  outputs/checkpoints/  outputs/logs/  outputs/figures/
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import importlib
import shlex
import sys
import time
from pathlib import Path

HERE     = Path(__file__).resolve().parent
PROJ     = HERE.parent
DATA_DIR = PROJ / "data" / "lcqmc"
EXP_OUT  = HERE / "outputs"
SRC_DIR  = PROJ / "src"

sys.path.insert(0, str(SRC_DIR))


def patch_paths(mod):
    mod.DATA_DIR   = DATA_DIR
    mod.OUTPUT_DIR = EXP_OUT
    mod.CKPT_DIR   = EXP_OUT / "checkpoints"
    mod.LOG_DIR    = EXP_OUT / "logs"


def run(label, module_name, extra_argv):
    print(f"\n{'='*60}\n[{label}] 开始\n{'='*60}")
    t0 = time.time()
    # 重置 argv：模块的 parse_args 会读它
    sys.argv = [module_name] + extra_argv + ["--data_dir", str(DATA_DIR)]
    # 每次 reload，避免训练状态污染
    if module_name in sys.modules:
        mod = importlib.reload(sys.modules[module_name])
    else:
        mod = importlib.import_module(module_name)
    patch_paths(mod)
    mod.main()
    print(f"\n[{label}] 完成，耗时 {time.time()-t0:.0f}s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",            type=int, default=3)
    parser.add_argument("--batch_size",        type=int, default=32)
    parser.add_argument("--num_hidden_layers", type=int, default=4)
    parser.add_argument("--skip", nargs="*", default=[],
                        choices=["cosine", "triplet", "cross"])
    args = parser.parse_args()

    common = ["--epochs", str(args.epochs),
              "--batch_size", str(args.batch_size),
              "--num_hidden_layers", str(args.num_hidden_layers)]

    overall_t0 = time.time()

    if "cosine" not in args.skip:
        run("BiEncoder Cosine", "train_biencoder",
            extra_argv=common + ["--loss", "cosine"])

    if "triplet" not in args.skip:
        run("BiEncoder Triplet", "train_biencoder",
            extra_argv=common + ["--loss", "triplet"])

    if "cross" not in args.skip:
        run("CrossEncoder", "train_crossencoder",
            extra_argv=common)

    print(f"\n全部完成，总耗时 {time.time()-overall_t0:.0f}s")


if __name__ == "__main__":
    main()

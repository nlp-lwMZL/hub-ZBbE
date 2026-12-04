"""
BQ Corpus BiEncoder 训练入口（薄封装，复用 src/ 训练逻辑）

使用方式：
  python train_biencoder.py --loss cosine
  python train_biencoder.py --loss triplet
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
from pathlib import Path

HERE     = Path(__file__).resolve().parent
PROJ     = HERE.parent
DATA_DIR = PROJ / "data" / "bq_corpus"
EXP_OUT  = HERE / "outputs"

sys.path.insert(0, str(PROJ / "src"))

import train_biencoder as tb  # noqa: E402

tb.DATA_DIR   = DATA_DIR
tb.OUTPUT_DIR = EXP_OUT
tb.CKPT_DIR   = EXP_OUT / "checkpoints"
tb.LOG_DIR    = EXP_OUT / "logs"

if not any(a == "--data_dir" or a.startswith("--data_dir=") for a in sys.argv[1:]):
    sys.argv += ["--data_dir", str(DATA_DIR)]

if __name__ == "__main__":
    tb.main()

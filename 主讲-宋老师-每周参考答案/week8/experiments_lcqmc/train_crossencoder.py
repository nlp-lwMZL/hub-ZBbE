"""
LCQMC CrossEncoder 训练入口（薄封装，复用 src/ 训练逻辑）

使用方式：
  python train_crossencoder.py
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
from pathlib import Path

HERE     = Path(__file__).resolve().parent
PROJ     = HERE.parent
DATA_DIR = PROJ / "data" / "lcqmc"
EXP_OUT  = HERE / "outputs"

sys.path.insert(0, str(PROJ / "src"))

import train_crossencoder as tc  # noqa: E402

tc.DATA_DIR   = DATA_DIR
tc.OUTPUT_DIR = EXP_OUT
tc.CKPT_DIR   = EXP_OUT / "checkpoints"
tc.LOG_DIR    = EXP_OUT / "logs"

if not any(a == "--data_dir" or a.startswith("--data_dir=") for a in sys.argv[1:]):
    sys.argv += ["--data_dir", str(DATA_DIR)]

if __name__ == "__main__":
    tc.main()

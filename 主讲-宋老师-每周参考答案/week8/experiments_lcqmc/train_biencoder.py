"""
LCQMC BiEncoder 训练入口（薄封装，复用 src/ 训练逻辑）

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
DATA_DIR = PROJ / "data" / "lcqmc"
EXP_OUT  = HERE / "outputs"

# 让 wrapper 能 import src 下的模块
sys.path.insert(0, str(PROJ / "src"))

import train_biencoder as tb  # noqa: E402

# 劫持原模块的输出路径与默认数据路径
tb.DATA_DIR   = DATA_DIR
tb.OUTPUT_DIR = EXP_OUT
tb.CKPT_DIR   = EXP_OUT / "checkpoints"
tb.LOG_DIR    = EXP_OUT / "logs"

# 注入默认 --data_dir（只在用户未显式指定时）
if not any(a == "--data_dir" or a.startswith("--data_dir=") for a in sys.argv[1:]):
    sys.argv += ["--data_dir", str(DATA_DIR)]

if __name__ == "__main__":
    tb.main()

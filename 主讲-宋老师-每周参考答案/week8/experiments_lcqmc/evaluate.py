"""
LCQMC 评估入口（薄封装，复用 src/evaluate.py）

使用方式：
  python evaluate.py --model_type biencoder --ckpt outputs/checkpoints/biencoder_cosine_best.pt
  python evaluate.py --model_type crossencoder --ckpt outputs/checkpoints/crossencoder_best.pt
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

import evaluate as ev  # noqa: E402

ev.DATA_DIR   = DATA_DIR
ev.OUTPUT_DIR = EXP_OUT
ev.CKPT_DIR   = EXP_OUT / "checkpoints"
ev.FIG_DIR    = EXP_OUT / "figures"

if not any(a == "--data_dir" or a.startswith("--data_dir=") for a in sys.argv[1:]):
    sys.argv += ["--data_dir", str(DATA_DIR)]

if __name__ == "__main__":
    ev.main()

"""
week8 文本匹配作业 —— 公共配置与模块重定向工具

作业主题：把课堂主线数据集 AFQMC（金融域）换成 LCQMC（通用域），
用课程原脚本重新训练 BiEncoder / CrossEncoder，横向对比。

产物隔离方式（重点）：
  课程脚本把 ROOT / DATA_DIR / OUTPUT_DIR / CKPT_DIR / LOG_DIR 写成模块级常量，
  logger 又用 root/"outputs"/"logs" 派生路径。因此本作业不修改课程源码，
  而是在导入模块后**重定向这些常量**指向 homework/outputs，
  让全部产物直接落在作业目录，项目 outputs/ 零污染。
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent          # .../week8-文本匹配/code/homework
CODE_ROOT = HERE.parent                          # .../week8-文本匹配/code
COURSE = CODE_ROOT.parents[2]                    # .../badou/course

# ── 作业产物目录（全部独立于项目 outputs/）───────────────────────────────
HW_OUTPUT = HERE / "outputs"
HW_CKPT = HW_OUTPUT / "checkpoints"
HW_LOG = HW_OUTPUT / "logs"
HW_FIG = HW_OUTPUT / "figures"
HW_DATA = HERE / "data" / "lcqmc"
HW_METRIC = HERE / "metrics"

for _d in (HW_OUTPUT, HW_CKPT, HW_LOG, HW_FIG, HW_DATA, HW_METRIC):
    _d.mkdir(parents=True, exist_ok=True)

# ── 源数据（课程随包提供，只读）──────────────────────────────────────────
SRC_DATA = CODE_ROOT / "data"
SRC_LCQMC = SRC_DATA / "lcqmc"

# ── 预训练 backbone ─────────────────────────────────────────────────────
# 课程 common/model_paths.py 只会在 pretrain_models/ 下找 bert-base-chinese，
# 而本机这份在 week4 目录，因此显式传绝对路径，不走自动解析。
BERT_PATH = COURSE / "week4-大语言模型" / "bert-base-chinese"

# 统一训练配置：与课堂主线完全一致，唯一变量是数据集
TAG = "lcqmc"                      # 产物名后缀，避免与课堂 AFQMC 结果混淆
COMMON_TRAIN = {
    "num_hidden_layers": 4,
    "epochs": 3,
    "batch_size": 32,
    "seed": 42,
}

# 课堂 AFQMC 原始结果（来自 ARCHITECTURE.md §6.1，仅作跨数据集对照，不比绝对值）
AFQMC_REF = {
    "BiEncoder-Cosine": {"acc": 0.6830, "f1": 0.6685, "f1_pos": 0.4144, "threshold": 0.55, "train_s": 791},
    "BiEncoder-Triplet": {"acc": 0.6571, "f1": 0.6581, "f1_pos": 0.4527, "threshold": 0.80, "train_s": 516},
    "CrossEncoder": {"acc": 0.6863, "f1": 0.6620, "f1_pos": 0.3760, "threshold": None, "train_s": 836},
    "BM25": {"acc": 0.6307, "f1": 0.6252, "f1_pos": 0.3739, "threshold": 30.54, "train_s": 0},
}
AFQMC_META = {"n_val": 4316, "pos_ratio": 0.310}


def ensure_course_on_path():
    """把项目根加入 sys.path，并让模型解析直接命中本机 bert-base-chinese。

    为什么必须在这里 patch（而不是靠 redirect）：
        课程模块在 **import 时**就执行 `BERT_PATH = resolve_model_path(...)`，
        而 resolve_model_path 只会在 pretrain_models/ 下找 bert-base-chinese。
        本机这份放在 week4 目录，路径解析会直接抛 FileNotFoundError，
        连 import 都过不去，所以要在导入课程模块前替换掉解析函数。
        这样既不改课程源码，也不用往项目里塞 pretrain_models/ 目录。
    """
    p = str(CODE_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

    import common.model_paths as mp
    _orig = getattr(mp, "resolve_model_path", None)
    if _orig is not None and not getattr(mp, "_hw_patched", False):
        def _resolve(dir_name=None, extra_roots=None, _p=BERT_PATH):
            return _p
        mp.resolve_model_path = _resolve
        mp._hw_patched = True


def redirect(module, **overrides):
    """把课程模块的路径常量重定向到作业目录。

    用法：
        import biencoder.train as bt
        redirect(bt)                      # ROOT/OUTPUT_DIR/CKPT_DIR/LOG_DIR → homework/outputs
        bt.main()

    logger 通过 root 参数派生 logs 目录，所以 ROOT 必须一起改。
    """
    from pathlib import Path as _P

    mapping = {
        "ROOT": HERE,
        "OUTPUT_DIR": HW_OUTPUT,
        "CKPT_DIR": HW_CKPT,
        "LOG_DIR": HW_LOG,
        "FIG_DIR": HW_FIG,
        "DATA_DIR": HW_DATA,
        "BERT_PATH": _P(BERT_PATH),
    }
    for k, v in mapping.items():
        if hasattr(module, k):
            setattr(module, k, v)
    for k, v in overrides.items():
        setattr(module, k, v)

    # logger 是延迟到 main() 里实例化的，重定向模块常量即可覆盖；这里只做自检
    assert not hasattr(module, "CKPT_DIR") or str(module.CKPT_DIR).startswith(str(HERE)), \
        "CKPT_DIR 未成功重定向到 homework，产物会写进项目 outputs/"

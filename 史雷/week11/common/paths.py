"""
定位 pretrain_models/ 下的模型目录，并加载 tokenizer。

为什么要「向上逐级查找」：
  同一份代码有两种目录树——构建时的「项目材料准备/<项目>/」和交付时的
  「课程目录/weekN-<主题>/code/」，两者的层级深度不同。
  写死「往上一层找」只会在其中一种下成立；在另一种下找不到，页面和评测就会
  悄悄退回按字数估算，数字和文档对不上，却不会报任何错。
  embedding 模型（knowledge/local_embedding.py）一直是逐级向上找的，
  这里让 tokenizer 走同一套规则。

查找顺序：
  1. 环境变量 TOKENIZER_PATH（指到具体目录，最高优先级）；
  2. 环境变量 PRETRAIN_ROOT 下的 <目录名>（可以写多个，用路径分隔符隔开）；
  3. 从本文件所在位置逐级向上，找 pretrain_models/<目录名>。
"""

from __future__ import annotations

import os
from pathlib import Path

# 页面、评测、技能自测共用的计数口径：都用这一个模型的 tokenizer。
TOKENIZER_DIR_NAME = "Qwen3-0.6B"


def pretrain_roots() -> list[Path]:
    """环境变量 PRETRAIN_ROOT 里列出的模型根目录（可以为空）。"""
    raw = os.getenv("PRETRAIN_ROOT", "")
    return [Path(p) for p in raw.split(os.pathsep) if p.strip()]


def find_model_dir(dir_name: str) -> Path | None:
    """在 pretrain_models/ 下定位模型目录。找不到返回 None，由调用方决定怎么降级。"""
    for root in pretrain_roots():
        cand = root / dir_name
        if cand.is_dir():
            return cand
    for parent in Path(__file__).resolve().parents:
        cand = parent / "pretrain_models" / dir_name
        if cand.is_dir():
            return cand
    return None


def tokenizer_dir(dir_name: str = TOKENIZER_DIR_NAME) -> str:
    """tokenizer 所在目录；找不到时返回空串（表示只能按字数估算）。"""
    explicit = os.getenv("TOKENIZER_PATH", "").strip()
    if explicit:
        return explicit
    found = find_model_dir(dir_name)
    return str(found) if found else ""


def load_tokenizer(dir_name: str = TOKENIZER_DIR_NAME):
    """加载本地 tokenizer；拿不到就返回 None。

    拿不到有两种情况：目录不存在，或者没装 transformers。两种都不该让程序中断——
    调用方会退回估算计数，并在界面上把口径标成「估算」。

    优先直接读 tokenizer.json（用 tokenizers 库），而不是 AutoTokenizer：
    两者数出来的 token 数完全一致（同一份词表与合并规则），但导入 transformers
    在本机要二十多秒——服务启动、自测、评测脚本都要等它，没有必要。
    """
    path = tokenizer_dir(dir_name)
    if not path:
        return None
    try:
        fast = Path(path) / "tokenizer.json"
        if fast.exists():
            from tokenizers import Tokenizer
            return Tokenizer.from_file(str(fast))
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(path)
    except Exception as e:                      # 权重不全、依赖缺失都走这里
        print(f"[warn] tokenizer 载入失败（{type(e).__name__}），改用估算计数")
        return None

"""
唯一的路径与参数来源。

为什么集中一处：分块参数、top-k、模型名如果散落在各脚本里，
消融实验时你一定会漏改某处，然后对着一个「参数没生效」的结果调半天。
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"
PARSED = DATA / "parsed"
CHUNKS = DATA / "chunks"
EVAL = DATA / "eval"
OUTPUTS = ROOT / "outputs"

# 9 类原始数据的目录名，01_fetch.py 按这个建目录
SOURCE_TYPES = [
    "pdf_digital",
    "pdf_twocol",
    "pdf_scan",
    "docx",
    "xlsx",
    "html",
    "md",
    "json",
    "csv",
]

# ---------------------------------------------------------------- embedding
# 换模型必须重建索引：维度和相似度分布都变了，旧索引对不上。
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-base-zh-v1.5")
EMBED_DIM = 768
# bge 是「非对称」训练的：查询侧要加指令，文档侧不加。只改一边会静默掉点。
QUERY_INSTRUCT = "为这个句子生成表示以用于检索相关文章："

# ---------------------------------------------------------------- 分块
# 中文按字符切，1 汉字 ≈ 1.5 token，别直接套英文的 token 参数
CHUNK_SIZES = {"fixed": 500, "semantic": 500, "hierarchical": 300}
CHUNK_OVERLAP = 80
HIERARCHICAL_PARENT = 1200  # 父块：检索用小块（准），喂模型用父块（全）

# 采样上限：xlsx 全量切完 18 万块，CPU 上 bge 编码要几小时，3 天预算做不到。
# 每类限 2000 块（随机固定 seed 保证可复现），够跑通链路和消融实验。
# 这是工程取舍，不是数据丢失——README 要写清采样策略。
MAX_CHUNKS_PER_TYPE = 2000
SAMPLE_SEED = 42

# ---------------------------------------------------------------- 检索
TOP_K_RECALL = 20  # 两路各召回多少
TOP_K_FINAL = 5  # 融合后喂给模型多少
RRF_K = 60  # RRF 公式 score = Σ 1/(RRF_K + rank_i)
# 阈值必须读原始向量相似度，不能读 RRF 融合分——两者量纲完全不同
# （余弦 0~1，RRF 约 0.016）。用错会导致系统永远拒答。
SIM_THRESHOLD = 0.35

# ---------------------------------------------------------------- LLM
LLM_API_KEY = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")

# ---------------------------------------------------------------- web search
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
WEB_MAX_CHARS = 2000  # web 结果限长：外部不可信内容，越短越难注入

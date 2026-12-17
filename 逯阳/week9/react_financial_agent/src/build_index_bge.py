"""
用本地 bge-small-zh-v1.5 重建 rag_search 的向量索引（一次性脚本）。

为什么需要它
------------
原来的 `vectorstore/faiss_index.bin` 是用 DashScope text-embedding-v3（1024 维）
建的，查询时也必须用同一个模型编码，于是 rag_search 强依赖 DASHSCOPE_API_KEY。
而本地已经有一份 bge-small-zh-v1.5（512 维，`models/` 目录下），用它重建索引
就能彻底离线，不再需要任何 embedding API。

**两套向量不能混用**：拿 512 维的查询向量去搜 1024 维的索引，FAISS 会直接
报 `assert d == self.d`。这就是本项目 ARCHITECTURE 里记过的那个坑。

口径（与 rag_annual_report 的 LangChain 版保持一致）
--------------------------------------------------
  · 向量 L2 归一化，索引类型 IndexFlatIP（内积 == 余弦相似度）
  · 只编码 meta 里的 `content` 字段，不拼接标题/页码
  · 模型按 max_seq_length=512 截断（bge 的默认上限）

用法
----
  python build_index_bge.py                  # 自动选 cuda，没有就用 cpu
  python build_index_bge.py --device cpu
  python build_index_bge.py --batch-size 128

产物
----
  vectorstore/faiss_index_bge.bin    512 维索引，供 tools.py 加载
  vectorstore/faiss_meta.json        沿用原有文件，不重新生成
"""

import os
import sys
import json
import time
import argparse
import logging
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import faiss

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR        = Path(__file__).parent.parent
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
MODELS_DIR      = BASE_DIR / "models"
META_PATH       = VECTORSTORE_DIR / "faiss_meta.json"
OUT_PATH        = VECTORSTORE_DIR / "faiss_index_bge.bin"
BGE_MODEL_PATH  = MODELS_DIR / "bge-small-zh-v1.5"

EMBED_DIM = 512          # bge-small-zh-v1.5 的输出维度


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device",     default="auto", help="auto / cuda / cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    if not META_PATH.exists():
        logger.error(f"找不到 {META_PATH}")
        return 1
    if not BGE_MODEL_PATH.exists():
        logger.error(
            f"找不到本地模型 {BGE_MODEL_PATH}\n"
            "  可以从 rag_annual_report/models/ 复制过来，"
            "或运行 python src_langchain/download_model.py"
        )
        return 1

    logger.info(f"读取元数据: {META_PATH}")
    with open(META_PATH, encoding="utf-8") as f:
        meta = json.load(f)
    texts = [m.get("content", "") for m in meta]
    logger.info(f"共 {len(texts)} 条 chunk")

    device = pick_device(args.device)
    logger.info(f"加载模型: {BGE_MODEL_PATH}（device={device}）")

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(BGE_MODEL_PATH), device=device)
    model.max_seq_length = 512

    t0 = time.time()
    embeddings = model.encode(
        texts,
        batch_size=args.batch_size,
        normalize_embeddings=True,     # L2 归一化，配合 IndexFlatIP
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype("float32")
    elapsed = time.time() - t0
    logger.info(f"编码完成，{embeddings.shape}，耗时 {elapsed:.1f}s")

    if embeddings.shape[1] != EMBED_DIM:
        logger.error(f"维度不符：期望 {EMBED_DIM}，实际 {embeddings.shape[1]}")
        return 1

    logger.info(f"构建 FAISS IndexFlatIP，维度={EMBED_DIM}")
    index = faiss.IndexFlatIP(EMBED_DIM)
    index.add(embeddings)

    # 自检：拿第一条向量搜自己，应该得分 ~1.0 且排第一
    scores, idxs = index.search(embeddings[:1], 1)
    logger.info(f"自检：score={scores[0][0]:.4f}  idx={idxs[0][0]}（应为 0）")
    if idxs[0][0] != 0 or scores[0][0] < 0.99:
        logger.warning("自检未通过，索引可能有问题")

    faiss.write_index(index, str(OUT_PATH))
    size_mb = OUT_PATH.stat().st_size / 1024 / 1024
    logger.info(f"已写入 {OUT_PATH}（{size_mb:.1f} MB，{index.ntotal} 条，{index.d} 维）")
    return 0


if __name__ == "__main__":
    sys.exit(main())

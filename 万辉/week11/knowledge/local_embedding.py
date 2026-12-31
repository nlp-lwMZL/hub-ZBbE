"""
本地 Embedding 封装（离线推理，替代云端 Embedding API）

教学重点：
  1. 为什么改成本地：无需 API Key、无网络依赖、零调用成本、数据不出本机
     —— 代价是要下载模型权重 + 占用本机算力（CPU 也能跑，只是慢）
  2. 两种规模的本地模型对比（同一份代码切换）：
       qwen3      Qwen3-Embedding-0.6B   1024 维   质量优先（权重约 1.2GB）
       bge-small  bge-small-zh-v1.5       512 维   速度优先（权重约 95MB）
     —— 维度不同意味着 FAISS 索引不能混用，换模型必须重建索引
  3. 非对称编码（asymmetric encoding）：查询侧拼「任务指令」，文档侧不拼。
     Qwen3-Embedding 与 BGE-zh 都是 instruction-aware 模型，查询加指令能提升检索质量
  4. L2 归一化后「内积 = 余弦相似度」，与 FAISS IndexFlatIP 配套
     —— 相似度分布随模型改变，阈值（如 RAG 的拒绝回答阈值）必须重新标定
  5. 设备选择：默认自动（有 CUDA 用 GPU，否则 CPU）；GPU 加载失败（显存被别的
     进程占满）时自动降级到 CPU 继续跑，不让一整个索引构建任务因为显存而失败

使用方式（在项目根目录下）：
  from knowledge.local_embedding import get_embedder
  emb  = get_embedder()                          # 默认 qwen3
  docs = emb.embed_documents(["文本1", "文本2"])  # (N, dim) 已归一化
  q    = emb.embed_query("萤石网络2024年营收")     # (1, dim) 已归一化

  命令行自检（不需要任何 API Key）：
  python knowledge/local_embedding.py                     # 默认 qwen3
  python knowledge/local_embedding.py --model bge-small

依赖：
  pip install sentence-transformers numpy
"""

import os

# Windows 上 torch 与 numpy 各自链接 OpenMP 会冲突，必须打开此开关
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# ── 模型注册表 ────────────────────────────────────────────────────────────────
# query_instruction：查询侧指令前缀；文档侧不加（非对称编码）
EMBEDDING_MODELS: dict[str, dict] = {
    "qwen3": {
        "dir_name": "Qwen3-Embedding-0.6B",
        "hf_id": "Qwen/Qwen3-Embedding-0.6B",
        "dim": 1024,
        "query_instruction": "给定一个中文检索问题，找出能够回答该问题的文档段落",
        "display_name": "Qwen3-Embedding-0.6B (1024维)",
    },
    "bge-small": {
        "dir_name": "bge-small-zh-v1.5",
        "hf_id": "BAAI/bge-small-zh-v1.5",
        "dim": 512,
        "query_instruction": "为这个句子生成表示以用于检索相关文章：",
        "display_name": "bge-small-zh-v1.5 (512维)",
    },
}

DEFAULT_MODEL_KEY = "qwen3"
DEFAULT_MAX_SEQ_LENGTH = 512   # 年报语义块普遍 < 500 字；限制长度可显著提速


# ── 模型路径解析 ──────────────────────────────────────────────────────────────

def _is_model_dir(path: Path) -> bool:
    """目录里必须有真实权重文件才算模型（避免拿到半下载的空目录）"""
    if not path.is_dir():
        return False
    if any(path.glob("*.safetensors")):
        return True
    return (path / "pytorch_model.bin").exists()


def resolve_model_path(dir_name: str, extra_roots: list[Path] | None = None) -> Path:
    """
    按优先级定位本地模型目录：
      1. 调用方显式给的目录（extra_roots）
      2. 项目内 models/<dir_name>
      3. 向上逐级查找 pretrain_models/<dir_name>
         —— 兼容两种目录树：项目材料准备/<项目>/ 与 八斗课程/weekN/<项目>/
      4. 报错并给出下载命令（不静默回退到联网下载，保证课堂离线可用）

    注意：不能依赖相对路径 ../pretrain_models，因为两种目录树的层级深度不同。
    """
    here = Path(__file__).resolve()

    candidates: list[Path] = []
    for root in (extra_roots or []):
        candidates.append(Path(root) / dir_name)

    # 项目内 models/（从本文件所在目录向上找到项目根）
    for parent in here.parents:
        candidates.append(parent / "models" / dir_name)
        if (parent / "ARCHITECTURE.md").exists() or (parent / "requirements.txt").exists():
            break

    # 向上逐级查找 pretrain_models/
    for parent in here.parents:
        candidates.append(parent / "pretrain_models" / dir_name)

    for path in candidates:
        if _is_model_dir(path):
            return path

    model_info = EMBEDDING_MODELS.get(
        next((k for k, v in EMBEDDING_MODELS.items() if v["dir_name"] == dir_name), ""), {}
    )
    hf_id = model_info.get("hf_id", dir_name)
    raise FileNotFoundError(
        f"未找到本地 embedding 模型：{dir_name}\n"
        f"已尝试的路径：\n  " + "\n  ".join(str(c) for c in candidates) + "\n\n"
        f"请先下载（任选其一）：\n"
        f"  modelscope download --model {hf_id} --local_dir <pretrain_models>/{dir_name}\n"
        f"  或放置到项目的 models/{dir_name}/\n"
    )


# ── Embedder ──────────────────────────────────────────────────────────────────

class LocalEmbedder:
    """
    本地 embedding 封装。首次构造时加载模型（约 1~5 秒），之后复用。

    线程安全性：sentence-transformers 的 encode 在多线程下可用，但同一实例
    并发调用会争抢显存；教学项目里按「一个进程一个实例」使用即可。
    """

    def __init__(
        self,
        model_key: str = DEFAULT_MODEL_KEY,
        *,
        device: str | None = None,
        max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH,
        batch_size: int = 32,
        extra_roots: list[Path] | None = None,
    ):
        if model_key not in EMBEDDING_MODELS:
            raise ValueError(
                f"未知 embedding 模型 '{model_key}'，可选：{list(EMBEDDING_MODELS)}"
            )
        cfg = EMBEDDING_MODELS[model_key]
        self.model_key = model_key
        self.cfg = cfg
        self.dim = cfg["dim"]
        self.query_instruction = cfg["query_instruction"]
        self.batch_size = batch_size
        self.model_path = resolve_model_path(cfg["dir_name"], extra_roots)
        self._device = device or self._auto_device()
        self._model = None
        self._max_seq_length = max_seq_length

    # ── 内部 ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _auto_device() -> str:
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        return "cpu"

    @property
    def model(self):
        """
        懒加载：避免仅 import 就占显存。

        显存不足时优雅降级到 CPU：
        8GB 笔记本上很容易遇到 GPU 被其它进程（另开的训练/推理任务）占满的情况。
        此时「能跑，只是慢」比直接抛 OutOfMemoryError 更符合课堂需要。
        注意这只会让原本会**崩溃**的路径变成可用，不会改变任何正常路径的行为。
        """
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info(f"加载本地 embedding 模型：{self.model_path}（device={self._device}）")
            try:
                self._model = SentenceTransformer(
                    str(self.model_path), device=self._device
                )
            except Exception as e:
                if self._device != "cuda":
                    raise
                logger.warning(
                    f"GPU 加载失败（{type(e).__name__}: {e}），自动降级到 CPU 推理。\n"
                    f"  · 若显存被其它进程占用，可先释放显存再重试；\n"
                    f"  · 或调小 --batch-size；也可显式指定 --device cpu。"
                )
                self._device = "cpu"
                self._model = SentenceTransformer(
                    str(self.model_path), device="cpu"
                )
            if self._max_seq_length:
                self._model.max_seq_length = self._max_seq_length
        return self._model

    def _encode(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,    # 归一化 → 内积等于余弦相似度
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        vecs = np.asarray(vecs, dtype="float32")
        if vecs.ndim == 1:
            vecs = vecs.reshape(1, -1)
        if vecs.shape[1] != self.dim:
            raise ValueError(
                f"embedding 维度不符：期望 {self.dim}，实际 {vecs.shape[1]}。"
                f"请检查模型目录 {self.model_path} 是否与注册表一致。"
            )
        return vecs

    # ── 对外接口 ──────────────────────────────────────────────────────────────

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """文档侧编码（不加指令），返回 (N, dim) 已归一化"""
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        return self._encode(list(texts))

    def embed_query(self, text: str) -> np.ndarray:
        """查询侧编码（加任务指令），返回 (1, dim) 已归一化"""
        if self.query_instruction:
            text = f"Instruct: {self.query_instruction}\nQuery: {text}"
        return self._encode([text])

    def describe(self) -> str:
        # 只记录模型名，不记录本机绝对路径：这份字符串会被写进索引元数据，
        # 而索引是交付物 —— 带上 `D:\...` 到了学生机器上必然失效，还会暴露目录结构。
        return (
            f"{self.cfg['display_name']} | dim={self.dim} | device={self._device} | "
            f"model={self.cfg['dir_name']}"
        )


# ── 模块级便捷函数（默认模型，进程内单例）──────────────────────────────────────

_DEFAULT_EMBEDDER: LocalEmbedder | None = None


def get_embedder(model_key: str = DEFAULT_MODEL_KEY, **kwargs) -> LocalEmbedder:
    """获取默认 embedder（进程内缓存单例，避免重复加载模型）"""
    global _DEFAULT_EMBEDDER
    if _DEFAULT_EMBEDDER is None or _DEFAULT_EMBEDDER.model_key != model_key:
        _DEFAULT_EMBEDDER = LocalEmbedder(model_key, **kwargs)
    return _DEFAULT_EMBEDDER


# ── 自检入口 ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="本地 embedding 自检")
    parser.add_argument("--model", default=DEFAULT_MODEL_KEY, choices=list(EMBEDDING_MODELS))
    parser.add_argument("--max-seq-length", type=int, default=DEFAULT_MAX_SEQ_LENGTH)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    emb = LocalEmbedder(args.model, max_seq_length=args.max_seq_length)
    print(f"\n模型：{emb.describe()}\n")

    # 语义相似度健全性检查：相关句子应比不相关句子更接近
    query = "贵州茅台2023年的营业收入是多少"
    docs = [
        "贵州茅台2023年年报显示，公司实现营业总收入1505.60亿元，同比增长18.04%。",
        "宁德时代2023年研发投入总额为183.56亿元，同比大幅增长。",
        "今天天气不错，适合外出散步。",
    ]
    q_vec = emb.embed_query(query)
    d_vec = emb.embed_documents(docs)

    print(f"查询：{query}")
    print(f"查询向量 shape={q_vec.shape}  L2范数={np.linalg.norm(q_vec):.4f}")
    print(f"文档向量 shape={d_vec.shape}\n")
    print("余弦相似度（应递减：相关 > 同领域不相关 > 完全无关）：")
    sims = (d_vec @ q_vec.T).ravel()
    for doc, sim in zip(docs, sims):
        print(f"  {sim:+.4f}  {doc[:38]}...")

    assert sims[0] > sims[1] > sims[2], "相似度排序异常，embedding 可能未正确加载！"
    print("\n✓ 自检通过：相似度排序符合预期")


if __name__ == "__main__":
    main()

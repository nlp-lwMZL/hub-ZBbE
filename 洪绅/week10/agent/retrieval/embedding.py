"""用本地 BGE 模型生成归一化的中文语义向量。"""

from functools import lru_cache

import numpy as np

MODEL = "Xenova/bge-small-zh-v1.5"
REVISION = "75c43b069aac4d136ba6bc1122f995fedcfd2781"
WEIGHTS = "onnx/model_quantized.onnx"


@lru_cache(maxsize=1)
def load_model():
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    def download(name):
        return hf_hub_download(
            MODEL, name, revision=REVISION, token=False, cache_dir=".agent-data/models"
        )

    tokenizer = Tokenizer.from_file(download("tokenizer.json"))
    tokenizer.enable_truncation(max_length=512)
    tokenizer.enable_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        download(WEIGHTS), options, providers=["CPUExecutionProvider"]
    )
    return tokenizer, session


def embed(texts: list[str]) -> np.ndarray:
    tokenizer, session = load_model()
    inputs = {item.name for item in session.get_inputs()}
    batches = []
    for start in range(0, len(texts), 16):
        tokens = tokenizer.encode_batch(texts[start : start + 16])
        fields = {
            "input_ids": [t.ids for t in tokens],
            "attention_mask": [t.attention_mask for t in tokens],
            "token_type_ids": [t.type_ids for t in tokens],
        }
        feed = {key: np.asarray(fields[key], dtype=np.int64) for key in inputs}
        # BGE 使用首个 token（CLS）的隐藏状态表示整段文本。
        hidden = session.run(["last_hidden_state"], feed)[0]
        batches.append(hidden[:, 0, :])
    vectors = np.ascontiguousarray(np.vstack(batches), dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Embedding 模型返回了无效向量")
    return vectors / norms

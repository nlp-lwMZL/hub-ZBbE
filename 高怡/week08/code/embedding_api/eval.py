"""
Embedding API（本地 Ollama via langchain-ollama）+ 统一输出

调用本地 Ollama 的 qwen3-embedding:0.6b 做 cosine 打分，
输出到 output/embedding_api/run_{timestamp}/
"""

import argparse
import os
import sys
import time

import numpy as np
from langchain_ollama import OllamaEmbeddings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common.utils import load_jsonl, set_seed  # noqa: E402
from common.metrics import evaluate  # noqa: E402
from common.output_manager import OutputManager  # noqa: E402
from common.plotting import plot_all_eval  # noqa: E402


def get_embeddings(texts, model="qwen3-embedding:0.6b", batch_size=32):
    emb = OllamaEmbeddings(model=model)
    all_embs = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        all_embs.extend(emb.embed_documents(chunk))
        if (i + batch_size) % 128 == 0:
            print(f"  进度 {min(i + batch_size, len(texts))}/{len(texts)}")
    return np.array(all_embs)


def cosine_pair(q_emb, d_emb):
    q_n = q_emb / (np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-10)
    d_n = d_emb / (np.linalg.norm(d_emb, axis=1, keepdims=True) + 1e-10)
    return np.sum(q_n * d_n, axis=1)


def main():
    set_seed(42)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3-embedding:0.6b")
    parser.add_argument("--data", default="data/dataset/valid.jsonl")
    args = parser.parse_args()

    out = OutputManager("embedding_api")
    out.start_stdout_tee()
    out.save_config({"model": args.model, "data": args.data})

    data = load_jsonl(os.path.join(ROOT, args.data))
    print(f"\n>>> Ollama Embedding 评估")
    print(f"    run_dir: {out.run_dir}")
    print(f"    model:   {args.model}")
    print(f"    数据:    {len(data)} 条\n")

    queries = [d["query"] for d in data]
    docs = [d["fund_text"] for d in data]
    labels = [d["label"] for d in data]

    t0 = time.time()
    print("→ 生成 query embeddings ...")
    q_emb = get_embeddings(queries, args.model)
    print("→ 生成 doc embeddings ...")
    d_emb = get_embeddings(docs, args.model)
    print(f"完成，耗时 {time.time() - t0:.1f}s\n")

    scores = cosine_pair(q_emb, d_emb).tolist()

    result = evaluate(labels, scores, method_name=f"Ollama[{args.model}]", verbose=True)
    y_pred = [1 if s >= result["threshold"] else 0 for s in scores]

    out.save_report(result)
    out.save_predictions(data, scores, y_pred)
    plot_all_eval(labels, scores, y_pred, os.path.join(out.run_dir, "plots"))

    print(f"\n所有产物 → {out.run_dir}")
    out.close_stdout_tee()


if __name__ == "__main__":
    main()

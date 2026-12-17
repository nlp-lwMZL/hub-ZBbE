"""
LLM API 文本匹配对比（zero-shot）— LCQMC 版

教学重点：
  1. Zero-shot prompt 做文本匹配 vs Fine-tuned BERT 的对比
  2. LLM 的优势：无需训练，直接泛化；劣势：慢、贵、无法批量检索
  3. 为什么不跑全部验证集：LLM 调用有成本，几百条足以说明效果差异
  4. 如何设计 prompt：让模型只输出"是"或"否"，降低解析难度

与 AFQMC 版的两处修改：
  1. **样本对齐**：原版用「正例 1/3 + 负例 2/3」分层抽样 + shuffle，
     和 evaluate_sft.py 的 random.sample 抽的根本不是同一批句子，
     结果没法配对比较。这里改成和 evaluate_sft.py 完全相同的抽样方式
     （random.Random(seed).sample(range(n), k)），并把下标写进结果文件。
  2. **可换服务商**：不再写死 DashScope，用 --base_url / --api_key_env
     就能指向任何 OpenAI 兼容接口（DeepSeek、Moonshot、vLLM 等）。

使用方式：
  # 默认 DashScope
  export DASHSCOPE_API_KEY="sk-xxx"
  python llm_compare.py --num_samples 500 --seed 42

  # 换 DeepSeek
  export DEEPSEEK_API_KEY="sk-xxx"
  python llm_compare.py --base_url https://api.deepseek.com \
      --api_key_env DEEPSEEK_API_KEY --model deepseek-chat \
      --num_samples 500 --seed 42

依赖：
  pip install openai
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

ROOT     = Path(__file__).parent.parent
DATA_DIR = ROOT.parent / "data" / "lcqmc"

DASHSCOPE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

PROMPT_TEMPLATE = """请判断以下两个问题是否表达相同的意思。只回答"是"或"否"，不要有任何其他内容。

问题1：{s1}
问题2：{s2}

回答："""


# ── 单次 LLM 调用 ─────────────────────────────────────────────────────────

def call_llm(client, s1, s2, model):
    prompt = PROMPT_TEMPLATE.format(s1=s1, s2=s2)
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=5,
            temperature=0.0,
        )
        answer = (resp.choices[0].message.content or "").strip()
        # 解析：含"否"要先判断，否则"不是"这类回答会被误判成"是"
        if "否" in answer:
            return 0, answer
        elif "是" in answer:
            return 1, answer
        else:
            return -1, answer  # 解析失败
    except Exception as e:
        return -1, str(e)


# ── 批量评估 ─────────────────────────────────────────────────────────────

def evaluate_llm(samples, client, model, sleep_sec=0.2):
    results = []
    parse_fail = 0

    for i, r in enumerate(samples):
        pred, raw = call_llm(client, r["sentence1"], r["sentence2"], model)
        if pred == -1:
            parse_fail += 1
        results.append({
            "sentence1": r["sentence1"],
            "sentence2": r["sentence2"],
            "label":     r["label"],
            "pred":      pred,
            "raw":       raw,
        })
        if (i + 1) % 20 == 0:
            done = [x for x in results if x["pred"] != -1]
            if done:
                acc_so_far = sum(1 for x in done if x["pred"] == x["label"]) / len(done)
                print(f"  [{i+1}/{len(samples)}] 当前准确率（有效预测）: {acc_so_far:.3f}  "
                      f"解析失败: {parse_fail}")
        time.sleep(sleep_sec)

    return results, parse_fail


# ── 统计指标 ──────────────────────────────────────────────────────────────

def compute_metrics(results):
    valid = [r for r in results if r["pred"] != -1]
    if not valid:
        return {"accuracy": 0.0, "f1_pos": 0.0, "n_valid": 0, "n_fail": len(results)}

    labels = [r["label"] for r in valid]
    preds  = [r["pred"]  for r in valid]

    tp = sum(1 for l, p in zip(labels, preds) if l == 1 and p == 1)
    fp = sum(1 for l, p in zip(labels, preds) if l == 0 and p == 1)
    fn = sum(1 for l, p in zip(labels, preds) if l == 1 and p == 0)
    acc = sum(1 for l, p in zip(labels, preds) if l == p) / len(valid)
    prec = tp / max(tp + fp, 1)
    rec  = tp / max(tp + fn, 1)
    f1   = 2 * prec * rec / max(prec + rec, 1e-9)

    return {
        "accuracy": acc,
        "precision_pos": prec,
        "recall_pos":    rec,
        "f1_pos":        f1,
        "n_valid":       len(valid),
        "n_fail":        len(results) - len(valid),
    }


# ── 主流程 ────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="LLM zero-shot 文本匹配评估")
    parser.add_argument("--data_dir",    default=str(DATA_DIR), type=str)
    parser.add_argument("--split",       default="validation",
                        choices=["validation", "test"])
    parser.add_argument("--num_samples", default=500, type=int,
                        help="评估样本数（默认 500；全量 8802 条要花几十块钱）")
    parser.add_argument("--seed",        default=42, type=int,
                        help="抽样种子，必须和 evaluate_sft.py 一致才能配对比较")
    parser.add_argument("--model",       default="qwen-plus", type=str)
    parser.add_argument("--base_url",    default=DASHSCOPE_URL, type=str,
                        help="OpenAI 兼容接口地址，换服务商时改这个")
    parser.add_argument("--api_key_env", default="DASHSCOPE_API_KEY", type=str,
                        help="从哪个环境变量读 key")
    parser.add_argument("--sleep_sec",   default=0.2, type=float,
                        help="每次调用后等待时间（秒），避免触发限流")
    return parser.parse_args()


def main():
    args = parse_args()

    api_key = os.getenv(args.api_key_env)
    if not api_key:
        print(f"❌ 未设置 {args.api_key_env} 环境变量")
        print(f"   请运行：export {args.api_key_env}='sk-xxx'")
        print("   换服务商：--base_url https://api.deepseek.com "
              "--api_key_env DEEPSEEK_API_KEY --model deepseek-chat")
        return

    # ── 读取数据 ──────────────────────────────────────────────────────────
    data_path = Path(args.data_dir) / f"{args.split}.jsonl"
    rows = [json.loads(l) for l in open(data_path, encoding="utf-8") if l.strip()]

    # ── 抽样：和 evaluate_sft.py 用同一套逻辑，保证是同一批句子 ────────────
    n = min(args.num_samples, len(rows))
    rng = random.Random(args.seed)
    sample_indices = sorted(rng.sample(range(len(rows)), n))
    samples = [rows[i] for i in sample_indices]

    n_pos = sum(1 for r in samples if r["label"] == 1)
    print(f"数据集: {data_path.name}  样本数: {len(samples)}"
          f"（正 {n_pos} / 负 {len(samples)-n_pos}）")
    print(f"抽样: seed={args.seed}，下标已记录，与 SFT 评估对齐")
    print(f"模型: {args.model}  @ {args.base_url}")
    print(f"\nPrompt 示例：")
    ex = samples[0]
    print(PROMPT_TEMPLATE.format(s1=ex["sentence1"], s2=ex["sentence2"]))
    print("─" * 50)

    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url=args.base_url)

    print(f"\n开始评估（共 {len(samples)} 条，预计 {len(samples) * (0.5 + args.sleep_sec):.0f}s）...")
    t0 = time.time()
    results, parse_fail = evaluate_llm(samples, client, args.model, args.sleep_sec)
    elapsed = time.time() - t0

    metrics = compute_metrics(results)

    print(f"\n{'='*55}")
    print(f"LLM 评估结果（{args.model}，{len(samples)} 条样本）")
    print(f"  准确率 (Accuracy)  : {metrics['accuracy']:.4f}")
    print(f"  正例精确率         : {metrics['precision_pos']:.4f}")
    print(f"  正例召回率         : {metrics['recall_pos']:.4f}")
    print(f"  正例 F1            : {metrics['f1_pos']:.4f}")
    print(f"  有效预测数         : {metrics['n_valid']}")
    print(f"  解析失败数         : {metrics['n_fail']}")
    print(f"  均值耗时           : {elapsed/len(samples)*1000:.0f} ms/条")

    print(f"\n{'─'*55}")
    print("对比参考（来自 BiEncoder/CrossEncoder 训练结果，val 集全量）：")
    print("  指标            | BiEncoder | CrossEncoder | LLM zero-shot")
    print("  Accuracy        |  (见训练日志)  |  (见训练日志)  | "
          f"{metrics['accuracy']:.4f} ({len(samples)} 样本)")
    print("  推理速度        |   毫秒级       |   秒级         |  秒级+网络延迟")
    print("  可检索（向量）  |    ✓           |    ✗           |   ✗")
    print("  需要训练        |    ✓           |    ✓           |   ✗")

    # ── 保存失败案例 ──────────────────────────────────────────────────────
    fail_cases = [r for r in results if r["pred"] != r["label"]][:10]
    if fail_cases:
        print(f"\n前 {len(fail_cases)} 条预测错误样本：")
        for r in fail_cases:
            label_str = "相似" if r["label"] == 1 else "不相似"
            pred_str  = "相似" if r["pred"] == 1 else ("不相似" if r["pred"] == 0 else "解析失败")
            print(f"  [真:{label_str} | 预:{pred_str}]")
            print(f"    {r['sentence1']!r}  ||  {r['sentence2']!r}")

    # ── 保存结果 ──────────────────────────────────────────────────────────
    log_dir = ROOT / "outputs" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    out_path = log_dir / "llm_compare_results.json"
    save_data = {
        "model": args.model,
        "base_url": args.base_url,
        "split": args.split,
        "seed": args.seed,
        "n_samples": len(samples),
        "sample_indices": sample_indices,
        "ms_per_item": elapsed / len(samples) * 1000,
        "metrics": {k: float(v) if isinstance(v, float) else v
                    for k, v in metrics.items()},
        "results": results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(save_data, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存 → {out_path}")


if __name__ == "__main__":
    main()

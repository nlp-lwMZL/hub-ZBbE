# llm_api_zero_shot/ —— LLM API zero-shot 文本匹配（不训练）

**一句话定位**：把两句话塞进一个 prompt，让 DeepSeek 直接回答「是/否」。
它是「**不训练就能干活**」的那条路线，用来和微调 BERT 对比，以及给冷启动/造数据提供思路。

## 怎么跑

```bash
# Windows
set DEEPSEEK_API_KEY=sk-xxx
# Linux / macOS
export DEEPSEEK_API_KEY="sk-xxx"

python llm_api_zero_shot/llm_compare.py --num_samples 100 --model deepseek-v4-flash
```

> **默认只跑 100 条**（不是全量 4,316 条）：API 调用有成本、有延迟，100 条足够说明方向。
> 采样时保持约 1/3 正例，避免评估集正负比失真。

## 产物

| 路径 | 内容 |
|---|---|
| `outputs/logs/llm_compare_results.json` | 逐条结果（sentence1/2、gold、pred、原始输出）+ 汇总指标（Acc / 正例 P/R/F1 / 解析失败数） |

## 为什么保留它（教学价值）

1. **成本对比**：一次 API 调用 vs 一次 BERT 前向，差 3~4 个数量级。
2. **解析失败率**：LLM 输出是自然语言，`含"是"→1 / 含"否"→0 / 其他→parse_fail`。
   这个 `parse_fail` 就是生成式方案的固有工程成本，判别式模型不存在。
3. **不可检索**：LLM 没法给每个句子产出可预计算的向量，替代不了 BiEncoder 的召回能力。
4. **没有阈值**：生成式给的是 token 概率，不是「相似度」；无法像 BiEncoder 那样在验证集上标定切点。

## 依赖与网络（重要）

```bash
pip install openai
```

- 只保留 **DeepSeek**（`https://api.deepseek.com`，模型 `deepseek-v4-flash`），OpenAI 兼容接口。
- 想换服务商（含本地 vLLM）用环境变量覆盖：`LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY`，代码不用改。
- **没有设置 `DEEPSEEK_API_KEY` 时脚本会打印提示并退出（不崩、不静默）**；
  公司/学校网络若对 `api.deepseek.com` 做 TLS 中间人，请求会失败，这属于网络问题不是代码问题。
- 本目录的脚本不参与训练实验，也不在主指标表里；它是可选的对比/演示路线。

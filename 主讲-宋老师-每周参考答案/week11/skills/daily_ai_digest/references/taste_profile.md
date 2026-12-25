# 个人口味档案（长期偏好 · 人与脚本共用这一份）

> **这份文件是什么**：这是你的**长期偏好记忆**（属于「事实：用户想要什么」），不是流程规范（「怎么做」在 `SKILL.md`）。
> 想改口味，直接改下面 `json` 代码块里的值并保存即可，下次跑日报自动生效。
> **为什么用 `json` 代码块嵌在 Markdown 里**：Markdown 人和模型都爱读；脚本（`curate_candidates.py`）用正则提取这段 `json` 解析成字典。
> 这样**只有一份真相源**——不会出现「模型读的是 md、脚本读的是另一个 json，两边不一样」的问题。
> 注意：改 JSON 时不要加注释（标准 JSON 不支持 `//`）、不要留尾随逗号，否则脚本解析失败会退回默认配置并打印警告。

```json
{
  "focus_directions": {
    "大模型与推理": 3,
    "Agent 与工具链": 3,
    "工程落地与开源框架": 2,
    "多模态与具身智能": 2
  },
  "boost_keywords": {
    "reasoning": 3, "推理": 3, "agent": 3, "agentic": 3, "tool use": 2,
    "llm": 2, "大模型": 2, "multimodal": 2, "多模态": 2, "embodied": 2,
    "robot": 2, "具身": 2, "open source": 2, "开源": 2, "benchmark": 1,
    "inference": 2, "agent framework": 2, "mcp": 2, "rag": 1, "vllm": 2
  },
  "penalty_keywords": {
    "crypto": 8, "web3": 8, "blockchain": 6, "nft": 8, "airdrop": 8,
    "mining": 4, "token sale": 8, "量子计算": 2, "quantum computing": 2
  },
  "block_keywords": [],
  "direction_keywords": {
    "大模型与推理": ["llm", "reasoning", "推理", "pretrain", "post-training", "rlhf", "grpo", "reinforcement learning", "quantization", "distillation", "speculative decoding", "context window", "attention", "benchmark", "language model"],
    "Agent 与工具链": ["agent", "agentic", "tool use", "tool calling", "mcp", "multi-agent", "multiagent", "computer use", "browser", "function calling", "workflow"],
    "工程落地与开源框架": ["open source", "开源", "inference", "vllm", "serving", "framework", "github", "rag", "vector", "fine-tuning", "lora", "latency", "deployment", "sdk", "cli"],
    "多模态与具身智能": ["multimodal", "多模态", "vision", "video", "image", "audio", "speech", "tts", "embodied", "robot", "具身", "vla", "diffusion"]
  },
  "section_order": ["大模型与推理", "Agent 与工具链", "工程落地与开源框架", "多模态与具身智能"],
  "top_picks": 5,
  "quick_briefs_per_section": 3,
  "paper_to_news_ratio": "论文与工程/产品新闻大约各半，纯理论数学推导的论文少推"
}
```

---

## 字段怎么改（给用户和 Agent 的说明）

| 字段 | 含义 | 修改建议 |
|---|---|---|
| `focus_directions` | 关注方向与权重（权重越高越优先，但只影响排序倾向） | 只想看某几个方向，就删掉不看的行，权重建议 1~5 |
| `boost_keywords` | 加分关键词与加分值（**标题命中按 2 倍计**，摘要命中按 1 倍计） | 英文小写即可，匹配时不区分大小写；一次加 3~10 个你最关心的技术词最准 |
| `penalty_keywords` | 降权关键词与扣分值（扣分 > 加分） | 用来「少推一点」，不是完全不看（比如 `quantum computing` 扣 2 分） |
| `block_keywords` | **硬性屏蔽词**：标题或摘要里出现就直接过滤掉，不进候选池 | 默认留空 `[]`！只放你百分之百不想看到的词（如 `"crypto"`、`"airdrop"`） |
| `direction_keywords` | 方向归类词表：粗筛脚本据此给每条候选标一个 `direction_hint`（提示模型该放进哪个速览小节） | 名字要和 `section_order` 里的小节名一致；关键词建议用具体短语 |
| `section_order` | 日报「分方向速览」的小节顺序与名称 | 改了 `focus_directions` 后最好同步改这里，名字保持一致 |
| `top_picks` | 「今日重点」默认条数 | 建议 3~8 条，太多等于没筛选 |
| `quick_briefs_per_section` | 每个方向速览小节最多几条 | 建议 2~5 条 |
| `paper_to_news_ratio` | 论文与产品/工程新闻的比例偏好（给人和模型看的文字说明，脚本不解析） | 用大白话写，例如「只看开源工程和模型发布，少看纯理论论文」 |

## 三条调口味的经验（也是常见坑）

1. **屏蔽词千万别用 AI 多义词**：不要往 `block_keywords` 或高分 `penalty_keywords` 里写 `token`、`agent`、`model`、`transformer`——`token` 在 LLM 论文里指词元，写进去会把 90% 的大模型论文误杀。想屏蔽币圈项目请写 `crypto`、`web3`、`nft`、`token sale`。
2. **关键词越具体越准**：写 `tool use` 比写 `tool` 准（`tool` 会命中工具包、刀具营销号）；写 `llm` 比写 `model` 准（`model` 会命中气象模型、3D 建模）。
3. **改完跑一次验证**：改完 `taste_profile.md` 后，下次粗筛脚本输出里会打印本次加载的关键词个数（`loaded_boost: N`），瞄一眼确认脚本读到了新配置。

# 信源说明与补源策略（用到才读）

> 默认什么时候不用读本文件：三个免费源正常抓到足够候选（≥ 8 条），直接按 `SKILL.md` 第 2~5 步跑完即可。
> 什么时候读：① 想搞清楚某个源的时间字段为什么这样算；② 免费源全失败或候选太少，要决定怎么补；③ 用户点名要「DeepSeek / OpenAI / Anthropic / 阿里 Qwen 官方今天发布了什么」。

---

## 一、三个内置免费信源（`scripts/fetch_feeds.py` 默认全抓，无需 API Key）

| 信源 | 接口 | 数据类型 | 时间字段口径（重要） | 热度/辅助字段 | 覆盖盲区 |
|---|---|---|---|---|---|
| **arXiv** | `https://export.arxiv.org/api/query`（Atom XML，标准库解析） | 一手论文（默认分类 `cs.AI` / `cs.CL` / `cs.LG` / `cs.CV`） | **`published`（首次提交时间）** 用于窗口过滤；`updated`（最后修订时间）只作参考字段保留 | 分类 `category`、作者 `authors` | 偏学术，新发布的闭源商业模型往往不发 arXiv；**周末/节假日不发布新批次** |
| **Hugging Face Daily Papers** | `https://huggingface.co/api/daily_papers`（JSON） | 社区精选论文（每天人工+社区票选一批） | **`paper.submittedOnDailyAt`（入选 Daily Papers 的日期）** 用于窗口判断；顶层 `publishedAt` 与 `paper.publishedAt` 是论文相关时间，**不要拿顶层 `publishedAt` 当上榜时间**（实测它会比 `submittedOnDailyAt` 早 1~2 天，按它过滤会把今天的 Daily 好文全滤掉） | `upvotes`（社区点赞）、`githubRepo`、`githubStars`（配套代码仓库与星数） | 只收论文，不覆盖产品新闻；入选 Daily 的论文首发时间可能是几天前，**这是正常现象，不算旧闻冒充** |
| **Hacker News (Algolia)** | `https://hn.algolia.com/api/v1/search_by_date`（JSON） | 工程、开源框架、模型发布、行业动态讨论帖 | `created_at`（发帖时间）用于窗口过滤；服务端用 `numericFilters=created_at_i><unix秒>` 先粗滤 | `points`（积分）、`num_comments`（评论数）、`hn_url`（HN 讨论页） | 噪声较大（标题蹭 AI 词、重复转载、自推广帖多），**必须靠粗筛打分和模型精选两道过滤** |

### 为什么不能把三个源简单拼在一起就输出？

1. **同一篇论文会在三个源同时出现**：一篇热门论文今天上了 HN 首页、被顶上 HF Daily Papers、早上刚发在 arXiv——如果不去重，你的日报会用三个不同标题把同一篇论文讲三遍。
   - `curate_candidates.py` 的做法：优先提取 **arXiv ID**（从 `arxiv.org/abs/<id>`、`/pdf/<id>` 或 HF 的 `paper.id` 提取，例如 `2612.12345`），有 arXiv ID 的一律合并成同一个 `canonical_key = "arxiv:<id>"`；没有 arXiv ID 的网页新闻按「去掉 `utm_*` 追踪参数后的规范化 URL」合并。
   - 合并后热度字段都保留（`upvotes` 和 `points` 同时挂在一条候选上），讨论链接保留在 `hn_url`，并给「多源共振」加分。
2. **arXiv 的 `updated` 陷阱**：一篇 2025 年发表的论文今天修订了 v2，`updated` 是今天，但**它不是今天的新论文**！如果按 `updated` 抓「今日新论文」，日报里会混入大量一两年前的老论文修订版。所以 arXiv 时间窗一律卡 `published`。
3. **HN 没有 `url` 的帖子**：Ask HN、Show HN 文字帖可能 `url` 字段缺失（直接读 `h["url"]` 会 `KeyError`）。脚本统一回退成 `https://news.ycombinator.com/item?id=<objectID>`，保证每条都有可点的出处。

---

## 二、补源：联网搜索 / 网页抓取（可选，需 API Key）

当免费源不够、或要追「厂商官方博客发布」（很多官方发布只在自家 blog 和 X 上发，不进 arXiv 也不上 HF Daily）时，用联网搜索补充。

### 补源方式 A：宿主自带的搜索工具（如本作业 `main.py` 里的 `web_search`）
- `main.py` 会自动把每次 `web_search` 搜到的结果落盘合并到 `outputs/web_extra_sources.json`（文件里每条含 `url`、`title`、`summary`、`published_at`）。
- 在 `SKILL.md` 第 5 步跑审计时，把它一并传给审计脚本，这样搜索补进来的条目也算「合法来源」，`audit_digest.py` 不会把它误判为编造链接：
  ```bash
  python scripts/audit_digest.py --digest <日报路径> --candidates <候选池路径> --extra-sources outputs/web_extra_sources.json
  ```
  （`mark_published.py` 同样支持 `--extra-sources`，补进来的条目一样会记入已推库，明天不重复推。）
- **注意时效**：搜索引擎返回的 `date` 字段有时是网页最后修改时间、有时为空。对搜索补进来的条目，审计脚本遇到缺日期的会给 **WARN**（提醒模型自己核对正文或换来源），超窗的给 **FAIL**（除非 `--allow-outside-window`）。

### 补源方式 B：DeepSeek Search / Fetch HTTP 接口（独立写代码时用）
- `POST https://api.deepseek.com/v1/tools/search`，Header `Authorization: Bearer <DEEPSEEK_API_KEY>`，Body `{"query": "...", "count": 5}`；抓正文用 `/v1/tools/fetch`。
- 计费按成功次数（Search 5 元 / 1000 次），所以**每天固定补源建议控制在 2~4 个查询以内**，不要拿它代替免费 API 全量抓。
- 推荐查询词（把 `<日期>` 换成真实日期，用英文更容易命中官方英文博客）：
  - `OpenAI OR Anthropic OR DeepSeek OR Qwen announcement after:<YYYY-MM-DD>`（注意 `OR` 并非所有引擎都严格支持，更稳的做法是拆成 `DeepSeek new model release`、`OpenAI new model announcement` 两次短查询）
  - `site:openai.com/index <日期或月份>`、`site:qwen.ai blog`
- 网络与证书报错排查（公司/学校网络最常见）：若报 `SSLError: certificate verify failed`，是网络 HTTPS 代理拦截，换直连网络或设置 `REQUESTS_CA_BUNDLE` 指向可信根证书；**不要使用 `verify=False` 关闭证书校验**。

---

## 三、信源故障时的降级顺序

1. **单个源失败**（如 arXiv 超时，HF 和 HN 正常）→ 继续跑粗筛与写日报，在日报开头的「覆盖说明」里明确写「本次 arXiv 源抓取失败（超时），未覆盖最新 arXiv 投稿」。
2. **arXiv 正常但内容太泛** → 不要试图自己手写正则抓 arXiv 网页 HTML（HTML 结构常变、易触发反爬），优先用 `--sources arxiv,hf` 或加 `--arxiv-cats cs.CL,cs.AI` 收窄分类，或在 `taste_profile.md` 里把不关心的方向加分去掉。
3. **全部外网不通** → 停在这里，向用户报告网络错误。仅用于演示/自检时才加 `--mock` 跑 `examples/mock_feeds.json`，且日报与回复必须显著标注「离线样例数据，非真实今日新闻」。

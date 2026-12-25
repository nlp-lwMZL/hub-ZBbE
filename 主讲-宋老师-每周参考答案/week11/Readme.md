# 课后作业参考答案 · 制作一个「每日跟进 AI 前沿」的 Skill

> **作业要求（课上口头布置复述）**：制作一个每日帮助自己跟进 AI 领域前沿知识的 **Skill**。
>
> **这份参考答案做的不是一个「新闻爬虫脚本」，而是一个标准的、能整目录拷走的 Skill 包**（`skills/daily_ai_digest/`），外加一个**能直接把它跑起来的最小宿主 Agent**（`main.py`）。

---

## 零、先想清楚：这个作业考的到底是「技能」，还是「工具」？

「每日跟进 AI 前沿」听起来像写一个新闻聚合程序，但它的内核正好串起三样东西的分工（这也是「记忆与技能」这一讲的主线）：

| 概念 | 一句话定义 | 在本作业里对应什么 | 存在哪 |
|---|---|---|---|
| **工具（Tool）** | 一个**原子动作**：给参数、做一件事、返回结果 | 采集信源、粗筛去重、机器审计、读写文件、联网搜索 | `skills/daily_ai_digest/scripts/*.py` + 宿主工具层 `agent_tools.py` |
| **技能（Skill）** | 一整套**「怎么做」的做法（SOP）**：步骤、口径、红线、验收、踩坑 | 「先读口味 → 抓哪三个源 → 怎么合并去重 → 怎么挑与写 → **先审计过了再写已推记忆**」 | `skills/daily_ai_digest/SKILL.md` + `references/` |
| **记忆（Memory）** | 需要跨轮/跨天保留的**「事实」** | ① **用户口味偏好**（爱看什么方向、雷区词）：长期偏好；② **已推条目记录**（过去几天推过哪些）：历史事实 | `references/taste_profile.md`（人可读的 Markdown 真相源）+ `data/seen_items.json` |

**一句话总结这个作业的核心立意**：
> 第 9 周练的是「给 Agent 加工具」，上一讲练的是「把联网搜索做成工具」，本周要跨的一步是：**工具只有动作、没有流程；把「如何持续做好一件重复的事」写成一份模型按需读取的 `SKILL.md`，再给它配上需要的工具与记忆文件，这件事就变成可复现、可修改、可迁移的技能。**

---

## 一、30 秒跑通（不需要 Key、不联网、不花钱）

```powershell
cd 课后作业/week11_ai_digest_skill
pip install -r requirements.txt        # requests / openai / tokenizers（都有的话秒过）

# ① 39 项离线自检：结构、三层披露、安全边界、去重合并、跨天记忆、审计闭环、假模型跑真循环（约 6 秒）
python offline_selfcheck.py

# ② 纯离线全流程演示：用本地样例数据按 SKILL.md 五步顺序跑一遍（约 3 秒）
python main.py --offline
```

运行 ② 后，日报写在 `outputs/digest_<日期>.md`。
**注意**：离线模式不调大模型，「讲了什么」栏是直接截取原始摘要片段（文件头会明确标注「由 Python 模板脚本拼装，未调用大模型润色」），**它演示的是「脚本链路 + 机器审计 + 已推记忆回写」这套骨架，不冒充模型写作效果**。
另外离线演示的已推记录写在与正式库隔离的 `outputs/offline_demo_mock_state/` 里，**不会污染技能正式的 `data/seen_items.json`**。

### 想不花模型钱、但看「真实今天的数据」？

```powershell
# 不调用大模型，但真实联网抓 arXiv / Hugging Face Daily Papers / Hacker News（免费免 Key），再模板拼装
python main.py --offline --fetch-real
```

本机实测（公司外网/直连均可时）：抓取 **arXiv 120 条 + HF Daily 50 条 + HN 84 条 = 254 条原始数据**，跨源合并去重后 **243 条独立候选**，粗筛进候选池 **40 条**，模板拼装后审计全过、回写 18 条进独立演示库，**全程约 12.3 秒，搜索/抓取费用 0 元**。演示已推库写在 `outputs/offline_demo_live_state/`。

> 懒得自己跑也想先看成品：`sample_output/` 里放了本参考答案**已经实跑好的真实日报、对比实验数据与轨迹 JSON**，可以直接打开看（目录内容说明见 `sample_output/README.md`）。

---

## 二、技能包本身：三层渐进式披露，一层不多塞

把 `skills/daily_ai_digest/` 整个目录拷给任何支持 Skill 的 Agent，它的目录结构是标准的：

```
skills/daily_ai_digest/
├── SKILL.md                          # 第 1 层 frontmatter（索引）+ 第 2 层正文（五步流程/红线/自检/坑）
├── references/                       # 第 3 层：用到才读的参考文档（日常完全不占 token）
│   ├── taste_profile.md              #   个人口味档案（内嵌 ```json 配置块，人与脚本共用一份真相源）
│   ├── sources.md                    #   信源字段口径、时间陷阱、补源策略与降级顺序
│   └── digest_template.md            #   日报模板 + 好/差条目对照 + 为什么要按格式写链接
├── scripts/                          # 执行层：被模型运行，而不是被全文读进上下文！
│   ├── fetch_feeds.py                #   采集：arXiv / HF Daily Papers / HN，支持 --mock 离线样例与 --fail-source 故障演练
│   ├── curate_candidates.py          #   粗筛：精确时间窗 + 跨源合并 + 跨天已推排除 + 口味打分排序
│   ├── audit_digest.py               #   机器审计：链接防编造 / 时间窗 / 重复条目 / 最少条数（能自动查的不靠眼睛）
│   ├── mark_published.py             #   回写：内置审计闸，只把「写进日报且过审」的条目记入已推库
│   └── digest_utils.py               #   内部共用库（URL 归一化、时间解析、原子写 JSON；不允许被当脚本直接运行）
└── data/
    └── seen_items.json               # 已推记忆库（初始为空，随使用积累；跨天去重的依据）
```

### 三层各放什么、实测多少 token（本地 `Qwen3-0.6B` tokenizer 计数）

```
第 1 层 · 索引常驻（每轮对话都带）                       173 tokens
  - name + description + when_to_use（一行简介，只够判断「该不该用它」）
        │  命中判断：① 模型看索引自主决定调 read_skill；② harness 用 triggers 规则匹配直接注入
        ▼
第 2 层 · 正文按需（只有决定用日报时才读）             3,046 tokens
  - SKILL.md 正文：五步流程 + 5 条硬红线 + 自检清单 + 常见坑
        │  第 4 步写稿/第 1 步读口味时才去翻（信源正常时 sources.md 根本不用读）
        ▼
第 3 层 · 引用按需（references/ 三份）                  合计 4,877 tokens
  - taste_profile.md  1,538 tokens
  - digest_template.md 1,404 tokens
  - sources.md         1,935 tokens  ← 只有信源出状况或要补源时才读

第 4 层 · 脚本源码（scripts/*.py，只运行不阅读）       22,651 tokens（5 个文件 / 1,791 行）
  - 由 run_script 调用解释器执行，stdout 只回传「统计 + 产物绝对路径 + Top 15 预览」，源码从不进窗口。
```

### frontmatter 为什么写五个字段（两种读者，两种需求）

```markdown
---
name: daily_ai_digest
description: 生成每日 AI 前沿情报日报的完整做法（多信源采集、跨源合并去重、按个人口味筛选、机器审计、已推记忆回写），当用户要跟进近期 AI 动态、做每日 AI 日报/早报/简报时使用
when_to_use: 用户想跟进最近一段时间（今天、这几天）的 AI 前沿动态，例如「今天 AI 圈有什么新东西」「帮我做份 AI 日报」「最近有哪些值得看的新模型或论文」；或用户要调整日报的关注方向与口味偏好时使用。不用于解释 AI 概念原理、改写单篇文章或查公司财报。
triggers: 日报,早报,晚报,AI圈,ai圈,AI前沿,ai前沿,AI新闻,ai新闻,AI动态,ai动态,AI资讯,ai资讯,前沿动态,跟进AI,跟进ai,情报简报,口味偏好
version: 1
---
```

- **`description` / `when_to_use` 是写给「模型」看的一句人话**：模型做路由决策时读它们（通用 Agent 甚至只读 `description`，所以我们把「做什么 + 何时用」都浓缩进了 `description` 一句话里）。它们**不能整句拿去和用户问题做子串匹配**——整句匹配永远命中不了。
- **`triggers` 是写给「机器」做规则匹配的短词列表**：逗号分隔，不用整句。这里**刻意没有放裸的 `AI`、`新闻`、`论文`、`模型`**——实测放了它们，「AI 怎么发音」「帮我翻译这篇新闻稿」「什么是模型蒸馏」都会被误判成「要生成日报」（见第五节表 2 的实测对比）。

---

## 三、三种运行方式与完整参数说明

### 方式 A：模型自主路由（`--mode tool`，默认，通用 Agent 的标准做法）

系统提示里只放【可用技能】索引，工具里提供 `read_skill`；模型自己判断该不该用、读完正文照着做。

```powershell
$env:LLM_API_KEY = "sk-xxxx"          # 或直接沿用已设置的 DEEPSEEK_API_KEY

# 1. 真模型 + 真实联网信源（免费源不要 Key，LLM 才花 token）
python main.py "帮我生成今天的 AI 前沿日报"

# 2. 带具体口径的自然语言提问（模型会改本次脚本参数，不改长期档案）
python main.py "帮我做一份近 72 小时的 AI 日报，我只看多模态和具身智能方向"

# 3. 真模型 + 本地离线样例数据（排除外网抓取波动，适合调试提示词和技能步骤；已推库走独立 outputs/mock_state/）
python main.py --mock --no-web-search "帮我生成今天的 AI 日报"

# 4. 更新长期口味记忆（模型会改 references/taste_profile.md 里的 JSON 块并写回，下次自动生效）
python main.py "以后多给我推点具身智能和机器人方向的，少推点纯理论的"

# 5. 明确规则禁止项：不给模型挂载付费 web_search 工具，只用免费信源
python main.py --no-web-search "生成今日 AI 日报"
```

### 方式 B：规则命中注入（`--mode rule`，复刻课上投研工作台的做法）

课上投研工作台 `service/app.py` 的做法是：harness 先用 `triggers` 匹配用户问题，命中后直接把 `SKILL.md` 正文拼进 system 的 `skills_index` 区域，**工具列表里没有 `read_skill`**，省一次工具往返。

```powershell
python main.py --mode rule "帮我生成今天的 AI 日报"                    # 命中「日报」→ 直接注入正文，照常跑通
python main.py --mode rule "帮我汇总一下过去两天大模型圈发生的大事"     # 不含触发词 → 不注入正文，观察会发生什么
```

`rule` 模式非常适合用来给学生演示「省一次模型往返」与「漏触发就没正文可遵循」之间的取舍（实测见第五节表 3）。

### 方式 C：纯离线脚本演示（`--offline`）

```powershell
python main.py --offline                       # 本地样例 mock 全流程（不联网、不要 Key）
python main.py --offline --fetch-real          # 真联网抓免费源 + 模板拼装（不调 LLM，已推库独立）
```

常用参数速查（`python main.py --help` 看全部）：

| 参数 | 作用 | 默认值 |
|---|---|---|
| `--mode {tool,rule}` | `tool` 模型调 `read_skill`；`rule` harness 按 `triggers` 注入 | `tool` |
| `--mock` | 真模型模式下采集走 `--mock` 本地样例 | 关闭 |
| `--offline` | 不调 LLM，脚本按五步顺序执行并用模板拼装 | 关闭 |
| `--fetch-real` | 配 `--offline` 用：不调用 LLM，但真实联网抓免费源 | 关闭 |
| `--no-web-search` | 不挂 `web_search` 工具，彻底零搜索接口费 | 挂（模型按需调用） |
| `--max-steps` / `--max-tokens` | 最大工具往返轮数 / 单次模型输出 max_tokens（推理模型思考也占这个额度！） | `24` / `8192` |
| `--state-dir` | 指定已推库目录 | 真实运行写 `skills/.../data/`；`--mock` 写 `outputs/mock_state/` |
| `--out-dir` | 日报、候选池、轨迹输出目录 | 本作业 `outputs/` |

### 模型与环境变量（标准 OpenAI 兼容，换服务商不改代码）

| 环境变量 | 作用 | 默认值 |
|---|---|---|
| `LLM_API_KEY` / `DEEPSEEK_API_KEY` | 模型鉴权 Key（配任一即可） | 无（不配则只能跑 `--offline` 和自检） |
| `LLM_BASE_URL` | OpenAI 兼容服务地址 | `https://api.deepseek.com` |
| `LLM_MODEL` | 模型名 | `deepseek-v4-flash` |
| `LLM_EXTRA_HEADERS` | 可选额外请求头（JSON 字符串） | 无 |
| `LLM_DISABLE_THINKING` | 设 `1` 传 `enable_thinking=False` 关推理模型思考 | 默认关此开关（保持服务默认行为） |
| `DEEPSEEK_SEARCH_API_KEY` | `web_search` 工具单独指定搜索 Key（不设置则共用 `DEEPSEEK_API_KEY`/`LLM_API_KEY`） | 共用模型 Key |
| `REQUESTS_CA_BUNDLE` | 若所在网络有合规 HTTPS 代理，指向 IT 提供的根证书路径 | 无 |

**网络红线**：公司/学校网络若报 `SSLError: certificate verify failed`，是 HTTPS 代理证书拦截，请换直连网络或用 `REQUESTS_CA_BUNDLE` 指向可信根证书；**代码全程不使用 `verify=False`**（那会放弃 TLS 保护）。

---

## 四、为什么这套 Skill 这样设计（5 个值得在课堂上展开的点）

### 4.1 为什么「每日跟进」不能等同于「每天搜一次新闻」

上一讲「联网搜索」已经讲清楚：**联网搜索也是 RAG，只是把检索器换成搜索引擎**。本技能把这句话又往前推了一步——
- **检索器换成三个固定的结构化信源 API**：arXiv（一手论文流）、Hugging Face Daily Papers（社区票选精选论文，带 `upvotes` 点赞与 `githubRepo`/`githubStars`）、Hacker News（工程与产品动态，带 `points` 与评论数）。它们的召回口径是稳定的，不像通用搜索那样换句话排序就大变。
- **RAG 骨架一模一样**：检索（三源抓取）→ 过滤与去重（时间窗 + 跨源合并 + 跨天记忆）→ 重排（口味关键词 + 热度分档）→ 拼上下文（只放候选池精简摘要）→ 生成（模型按模板写日报）→ 给引用（URL + 机器核对）。
- **联网搜索降级为「补盲工具」而非主力**：厂商官方博客发布不一定上 arXiv/HN，或免费源当天结果太少时，`web_search` 才出场。而且搜索结果同样落盘进 `web_extra_sources.json` 作为审计白名单来源——**补源也不给「编造链接」开口子**。

### 4.2 三个信源拼在一起，不去重就是灾难（跨源合并与字段口径）

一篇热门论文今天经常同时出现在三个源里。`curate_candidates.py` 的处理是：

1. **先按源的正确时间字段过滤窗口**：
   - `arxiv`：卡 **`<published>`（首次提交）**，不卡 `<updated>`。一篇 16 个月前的论文今天改个 typo 发 v3，`updated` 是今天但绝不是「今日新论文」。
   - `hf`：卡 **`paper.submittedOnDailyAt`（入选当天 Daily Papers 的日期）**，而不是接口顶层 `publishedAt`（实测顶层 `publishedAt` 是 `2026-12-22`，而当天 Daily 的 `submittedOnDailyAt` 是 `2026-12-24`，拿前者过滤直接把今天上榜的 35 篇精选滤光！）。
   - `hn`：卡 `created_at`（服务端 `numericFilters=created_at_i>...` 先粗滤）。
2. **再按 `canonical_key` 合并同一篇内容**：
   - 只要能提取到 arXiv ID（来自 arXiv 条目、HF `paper.id`，或 HN 的外链 URL `arxiv.org/abs/xxxx`），统一用 `arxiv:<编号>`（**去掉 `v1/v2` 后缀**）。
   - 普通网页新闻用去掉 `utm_*`/`ref` 等追踪参数、统一域名与尾斜杠后的 URL 做键。
   - 合并后：热度字段**取各源最大值而不是相加**（避免一篇论文靠重复转载刷出虚假热度），`all_urls` 保留所有合法链接（arXiv abs 页、HF 论文页、HN 讨论页都算合法引用），并给「跨 ≥2 源共振」加分。

### 4.3 记忆的两块分工：口味偏好 vs 已推历史

- **口味偏好（长期事实）写在 `references/taste_profile.md`**：
  - 人读 Markdown，脚本读里面那一段 ` ```json ` 块——**单一真相源，不会出现 md 和 json 两份配置不一致**。
  - 用户说「以后多推具身智能」→ 这是长期偏好，模型改文件写回，下次自动生效；用户说「今天只看具身智能」→ 这是临时要求，模型传 `--include embodied,具身` 给本次粗筛，不改档案。`SKILL.md` 把「本次 > 档案 > 默认」的优先级写死了。
  - **写坏自动回滚**：`write_file` 写 `taste_profile.md` 时，会先备份原文件、写完立即用 `load_taste()` 试解析；模型万一多打个逗号或写了 `//` 注释导致 JSON 不合法，**立刻恢复备份并返回错误让模型重写**，绝不让用户下次跑到「口味莫名失效」才发现文件坏了。
- **已推历史写在 `data/seen_items.json`**：
  - **跨天去重**：默认排除最近 7 天已推条目；**同日重跑日报**加 `--include-today`（放行今天推过的，继续排除昨天推过的——否则同一天早上跑过一遍、晚上想更新一版，会发现新闻全没了！）。
  - **只记「最终写进日报的」，不记「候选池全部」**：候选池有 40 条、日报只选了 10 条，如果只推过的 10 条落库，剩下 30 条里明天发酵成重大新闻的还能被推荐；如果偷懒把 40 条全标已推，就等于把没推给用户的新闻也销毁了。

### 4.4 窗口账本：为什么原始数据绝不直接进模型上下文

`curate_candidates.py` 的真实输出分两半：
- **落盘**：完整候选池 JSON（40 条完整摘要、打分理由、被排除原因样本）写进文件，返回 `candidates_file` 绝对路径（这就是「句柄」）。
- **stdout 给模型**：漏斗统计（原始 → 窗内 → 合并 → 排除已推 → 池内多少条）+ `candidates_file` 路径 + **前 15 条精简预览**（标题、来源、热度、分数、摘要前 260 字）。
模型日常读 `SKILL.md`（2.5k tokens）+ 前 15 条预览（约 2k tokens）就够挑重点了；觉得不够再按需 `read_file` 读候选池 JSON。**先把体量收下来，再让模型做判断，这就是「上下文窗口进出管理」在技能里的落地**。

### 4.5 机器审计与「先过审、后落库」铁闸

模型写完日报自我感觉良好，但机器 0.1 秒就能查出它查不准的硬伤（照课上 `audit_deck.py` 的思路：`audit_digest.py`）：
1. `url_grounding`：抽出全文每个 URL 与候选池/补充搜索源比对，出现候选外链接（编造的 arXiv 号、拼错的 URL）直接 **FAIL**；
2. `out_of_window_items`：引用条目超时间窗直接 **FAIL**（用户明确要补往期时加 `--allow-outside-window`，但日报标题旁得注明补遗）；搜索补充源缺日期给 **WARN** 提醒人工核对；
3. `duplicate_items`：按 `### 重点块` 和 `- [速览块]` 切块，同一篇 `canonical_key` 出现在两个块里（哪怕一个写 arXiv 链接、另一个写 HN 讨论链接）判 **FAIL**；
4. `min_items`：去重后真实条目数少于 `--min-items` 判 **FAIL**（防止拿一堆文末「参考链接」凑数）。

**最关键的一条顺序铁律**：
```
写日报草稿 → 跑 audit_digest.py →（FAIL 就改了重审，最多修 3 轮）→ 全部 PASS 才跑 mark_published.py
```
为什么不能反过来？因为一旦先把条目写进「已推库」，再发现格式或引用错了要重跑，刚才那批新闻已经被粗筛脚本当成「已推过」筛掉了！所以我们在**工具层加了两道硬保险**：
- `mark_published.py` 内部先自动调一遍 `run_audit` 硬红线检查，不过直接拒绝写库（除非人类在命令行显式加 `--force`）；
- 宿主的 `run_script` 工具白名单里**根本不给模型开放 `--force` 参数**（模型传了会被 `agent_tools.py` 直接拦截并教育「请先修日报过审」）。

---

## 五、实测结果（全部在本机实跑，附计数口径）

### 5.1 离线自检：39/39 通过（不联网、不要 Key）

运行 `python offline_selfcheck.py`（本机实测约 5.6 秒）：

| 分组 | 覆盖内容 | 实测结果 |
|---|---|---|
| A 组（8 项） | frontmatter 解析、三层字段分离、路径穿越/脚本源码拒绝、CRLF+BOM 兼容 | 8/8 通过 |
| B 组（7 项） | 触发词命中与负例不触发、`run_script`/`read_file`/`write_file` 白名单与越界拦截、**未开启工具在执行层硬拦截**、口味 JSON 写坏自动回滚 | 7/7 通过 |
| C 组（11 项） | 时间窗过滤与 `--hours 72` 放宽、三源合并同一论文、utm/尾斜杠归一化、旧论文修订排除、币圈降权、`--include` 临时加权、**同秒多次粗筛不覆盖旧文件**、跨天已推排除与 `--include-today`、单源失败降级与全源失败退出码 2 | 11/11 通过 |
| D 组（8 项） | 合法日报过审、编造 URL/重复条目/少写/超窗拦截、`--allow-outside-window` 放行、**未过审计拒绝写库且文件字节不变**、只记进日报的条目、HN 链接映射回 arXiv 键 | 8/8 通过 |
| E 组（5 项） | 假模型驱动真实 `main.run_agent` 走完六步工具序列并正常收尾、离线强制 `--mock` 保护、参数来自上一步观察、审计与回写成功、**正式记忆库与口味档案 sha256 前后不变** | 5/5 通过 |

自检所有文件读写都在系统临时目录里进行，跑完自动清理；最后断言正式 `data/seen_items.json` 与 `references/taste_profile.md` 的 SHA256 与测试前完全一致。

### 5.2 渐进式披露 token 对比（`python compare_loading.py` 表 1）

计数口径：本地 `tokenizers` 直接读取 `pretrain_models/Qwen3-0.6B/tokenizer.json`（如找不到本地词表会自动降级估算并在输出里标明 `estimated`）。

| 加载层 / 文本块 | 实测 tokens |
|---|---:|
| 第 1 层：技能索引（常驻） | **173** |
| 第 2 层：`SKILL.md` 正文（命中才读） | **3,046** |
| 第 3 层：`taste_profile.md` / `digest_template.md` / `sources.md` | 1,538 / 1,404 / 1,935（合计 **4,877**） |
| **对照组：全量规范文本常驻**（索引 + 正文 + 三份 references） | **8,096** |
| 旁证：5 个脚本源码全文（1,791 行）——只执行不进窗口 | **22,651** |

模拟 10 轮多轮对话（只统计**每轮技能规范注入部分**的累计 token，不含模型回答与用户消息）：

| 场景 | 全量规范常驻（累计 10 轮） | 渐进式披露（累计 10 轮） | 节省 |
|---|---:|---:|---:|
| **场景 A**：10 轮全是无关问题（如问 AI 概念、写代码），日报 0 次触发 | 80,960 | **1,730**（10×173） | **79,230（省 97.9%）** |
| **场景 B**：其中 1 轮做日报（读正文 + 口味档案 + 模板；信源正常未读 `sources.md`），9 轮无关 | 80,960 | **7,718** | **73,242（省 90.5%）** |

> 数字背后的道理和课上 3 个投研技能完全一致：单个技能全量文本看着才几千 token，但**它是「每轮都付」的固定开销**——用户跟 Agent 聊了 50 句别的事，你就白付了 50 次。渐进式披露让「技能数量变多」几乎不涨常驻成本。

### 5.3 触发词消融与匹配器差异（`python compare_loading.py` 表 2）

同一套 20 道题（10 条该触发的日报需求 + 10 条含 `AI/模型/论文/新闻` 字样但不该触发的概念/翻译题），三组配置做控制变量对比：

| 配置 | 方案说明 | 精确率 P | 召回率 R | F1 | 误触（FP） | 漏触（FN） |
|---|---|---:|---:|---:|---|---|
| **C1** | 新手常见宽触发词 `AI,新闻,论文,模型,前沿,简报,日报` + 严格子串 | 64.3% | 90.0% | 75.0% | N1（AI发音）、N3（这篇论文）、N4（上下文窗口）、N8（模型蒸馏）、N9（新闻稿翻译） | P10（`Ai 圈` 大小写） |
| **C2** | 本技能精选 `triggers` + **课上严格子串匹配**（不去空格、区分大小写） | **100.0%** | **50.0%** | 66.7% | 无 | P2、P4（`AI 圈`/`AI 新闻` 带空格）、P7、P8（换说法）、P10 |
| **C3** | 本技能精选 `triggers` + **本作业归一化匹配**（去空格、忽略大小写） | **100.0%** | **80.0%** | **88.9%** | 无 | P7、P8（纯语义换说法，无任何触发词） |

**这张表能直接读出三条结论**：
1. **C1 → C3 比的是「选词」**：把裸 `AI`、`新闻`、`论文`、`模型` 换成具体短语（`AI新闻`、`情报简报`、`口味偏好`），误触题从 5 道降到 **0 道**，精确率从 64.3% 升到 100%。
2. **C2 → C3 只改「匹配器」，选词一字不动**：召回率从 50% 直接跳到 80%！多捞回来的 P2、P4、P10 只是「**中英之间打了个空格**」「`AI` 写成了 `Ai`」。这说明规则子串匹配看似简单，**光空格和大小写就能吃掉三成召回**。
3. **剩下的 P7、P8 是规则匹配的天花板**：用户说「帮我汇总一下过去两天大模型圈发生的大事」，句子里既没有「日报」也没有「AI新闻」等任何触发短语，纯子串规则**逻辑上就不可能匹配出来**（除非把词放宽到重新误触 N1~N9）。这时候就需要模型看 `description` 自己判断——见下面表 3 的真模型对照。

### 5.4 真模型路由对比：`--mode tool` vs `--mode rule`（`compare_loading.py --live` 表 3）

**实验设置**（严格控制变量）：模型 `deepseek-v4-flash`（`temperature=0`），两组统一走 `--mock` 本地离线样例数据（排除实时抓取波动），关闭付费 `web_search`；唯一改变的是**技能正文如何进入模型窗口**：
- `tool` 模式：system 只放索引，工具开启 `read_skill`（靠模型看 `description` 自主判断加载）；
- `rule` 模式：harness 用 `triggers` 规则匹配问题，命中才把正文注入 system；**不开 `read_skill`**（schema 与执行层同时禁用）。

下表为本机 2026-12-24 实跑数据（完整数据在 `sample_output/compare_tool_vs_rule/compare_live.json`；单模型单轮 4×2 共 8 次运行，用于说明机制差异，不做统计显著性外推）：

| 题号与问法 | 模式 | 正文加载方式 | 采集 / 审计有 PASS / 写出日报 | 工具数 / 轮数 | prompt tokens（缓存命中率） | 耗时 |
|---|---|---|---|---:|---:|---:|
| L1 帮我生成今天的 AI 日报 | `tool` | `read_skill` 主动读 | 是 / 是 / 是 | 9 / 8 | 102,263（86.1%） | 40.7s |
| L1（同上） | `rule` | 规则命中注入（`日报`） | 是 / 是* / 是 | 11 / 10 | 173,638（90.5%） | 47.9s |
| L2 今天 AI 圈有什么新东西？帮我整理一下 | `tool` | `read_skill` 主动读 | 是 / 是 / 是 | 9 / 8 | 99,877（85.1%） | 28.1s |
| L2（同上） | `rule` | 规则命中注入（`AI圈`） | 是 / 是 / 是 | **8 / 6** | **86,451（84.1%）** | **24.8s** |
| L3 帮我汇总一下过去两天大模型圈发生的大事 | `tool` | `read_skill` 主动读 | 是 / 是 / 是 | 9 / 8 | 101,732（85.4%） | 27.9s |
| L3（同上） | `rule` | **未加载正文（`none`）** | 是 / 是 / 是（但口径与模板走样，见下） | 9 / 8 | 92,243（89.2%） | 33.0s |
| L4 我想跟进一下最近几天的 AI 前沿资讯，帮我跑一份看看 | `tool` | `read_skill` 主动读 | 是 / 是 / 是 | 9 / 8 | 99,883（84.5%） | 29.3s |
| L4（同上） | `rule` | 规则命中注入（沾边命中 `ai前沿`） | 是 / 是 / 是 | 8 / 7 | 98,797（84.9%） | 32.2s |

> 注：「审计有 PASS」指本次运行至少一次 `audit_digest.py` 返回 `returncode=0`。
> 带 `*` 的 L1_rule：第 6 步第一次审计返回 `returncode=1`（未过审），模型随后改写了两次日报，第 9 轮重审 `returncode=0` 后才回写记忆——多出的改写轮次也是它本轮工具数和 prompt 偏高（173,638）的原因。这也顺带演示了**「审计不过 → 模型改稿 → 复审 → 过了才回写记忆」的闭环真实生效了**。

**这组数据有 4 个结论，每一个都能和轨迹/落盘文件对上：**

1. **正文加载率：`tool` 4/4，`rule` 3/4。**
   模型路由在 4 种说法下都先看索引、主动调 `read_skill` 读到了正文；规则注入在 L3 漏触（`how_loaded = none`，执行层拦截了未开启的 `read_skill`，模型没能偷读正文）。
2. **规则命中时，`rule` 确实能省一次模型往返。**
   看双方都一次过审的 L2：`rule` 只需 6 轮 8 次工具调用（正文已直接在 system 里，读完参考文档与抓取就能在同一轮并行发出），`tool` 要 8 轮 9 次；`rule` 的 prompt 总量少 **13.4%**（86,451 vs 99,877），耗时 24.8s vs 28.1s。这就是课上说的「命中后由 harness 直接注入正文，省一次工具往返」的真实量化收益。
3. **子串规则匹配同时暴露了「漏触」和「沾边命中」。**
   - L3「过去两天大模型圈发生的大事」不含任何 `triggers` 短语 → 漏触；
   - L4「AI 前沿资讯」本意测「没有触发词」——结果 `ai前沿` 恰好是归一化后 `ai前沿资讯` 的**开头连续子串**，居然命中了！子串匹配不懂词组边界，只看字面是否包含。
4. **最值得讲透的一点：L3 没注入正文，`rule` 怎么也写出了过审日报？——「跑通脚本」不等于「做法没走样」。**
   - **为什么它没崩**：本宿主 `run_script` 工具的 description 里列出了四个脚本名及职责（采集/粗筛/审计/回写），模型看着工具说明书就猜出了大致流水线骨架。如果脚本名字不那么直白、或流程参数藏得更深，没读 `SKILL.md` 连跑通都难。
   - **但核对两组的落盘产物（`candidates_*.json` 与 `digest_*.md`）后，能清楚看到「没有技能正文」导致的口径偏离**：
     - **时间窗缩错**：用户说「过去两天」，有正文的 `L3_tool` 按 `SKILL.md` 规则显式传了 `--hours 48`（落盘候选池 `meta.hours = 48`）；无正文的 `L3_rule` 没传 `--hours`，落回脚本默认值 **36 小时**（`meta.hours = 36`）——**用户要的 48 小时被悄悄砍掉 12 小时**！
     - **输出模板偏离**：`L3_tool` 严格使用模板标题 `# 每日 AI 前沿情报日报 · 2026-12-24`（读过了 `digest_template.md`）；`L3_rule` 没读模板，标题写成了 `# AI 前沿情报日报 · 2026-12-24`（少了「每日」，风格自成一套）。
     - `L3_rule` 的 prompt 比 `L3_tool` 少 9,489 tokens（因为没读正文和模板），**省下的 token 换来的是窗口口径缩水和格式不统一**。
   - **一句话总结**：强模型能靠通用智能把工具「凑合跑通」，但「用什么参数口径、按什么格式交付、遵循什么硬红线」靠的是加载技能正文。这也是为什么课上强调「索引常驻、正文按需」之外，**还得保证该命中的时候别漏**。

### 5.5 真实联网信源 + 真模型跑出的日报样例（本目录已实跑保留）

**样例位置**：`sample_output/real_live_digest/digest_2026-12-24.md`（配套轨迹 `traj_*.json`、原始 `raw_*.json`、候选池 `candidates_*.json` 都在同一目录）。

- **运行时间与模式**：2026-12-24 20:09（北京时间），模型 `deepseek-v4-flash`，`--mode tool` 默认路由；**真实联网抓取**（非 mock），用户要求「关注大模型、Agent 和多模态，信源正常的话不用额外联网搜索」。
- **工具调用序列（11 次工具调用 / 10 轮模型往返，总耗时 85.7s）**：
  `read_skill(SKILL.md)` → 同轮并行 `read_skill(taste_profile.md)` + `read_skill(digest_template.md)`（**`sources.md` 全程未读**，按需读取实锤） → `fetch_feeds.py` → `curate_candidates.py` ×2 → `read_file(候选池)` → `write_file`（第 1 次 JSON 截断，见踩坑 #7） → `write_file`（成功） → `audit_digest.py`（`returncode=0`） → `mark_published.py`（`returncode=0`） → 模型收尾汇报。
- **数据漏斗（全部为当次真实抓取统计）**：

  | 阶段 | 数量 | 说明 |
  |---|---:|---|
  | 原始抓取 | **239 条** | arXiv 120 + HuggingFace Daily Papers 35 + Hacker News 84；三个源全部成功、0 失败 |
  | 跨源合并去重 | **228 条** | 合并掉 arXiv / HF / HN 同时出现的同一篇论文 |
  | 口味粗筛候选池 | **40 条** | 时间窗 36h、排除已推库（初始为空）与打分粗筛 |
  | 最终日报收录 | **17 条** | 5 条今日重点 + 12 条分方向速览；机器审计全 PASS 后 17 条全部记入已推库 |

  > 口径诚实说明：arXiv 36 小时窗口内全分类总投稿实测约 **480 篇**，采集脚本按 `--arxiv-max` 上限取最新 120 篇，这一点模型在日报开头的「口径说明」里**主动写明了**，没有隐瞒样本覆盖边界。
- **Token 与前缀缓存（DeepSeek 官方接口 usage 实测）**：
  - 常驻技能索引 **173 tokens**，含索引的 system **637 tokens**（`Qwen3-0.6B` tokenizer）；
  - 10 轮累计 API prompt **211,894 tokens**，其中 **`prompt_cache_hit_tokens` = 182,784（前缀缓存命中率 86.3%）**，未命中 29,110；completion **14,358 tokens**（其中推理模型的思考 token 8,833）。

**内容质量与诚实红线抽查（人工核对）**：
- **数字不越界**：重点第 2 条 WebsiteBench 摘录了「70 个全栈网站、16 小时、46,916 条隐藏测试、通过率 7.3%~26.1%、单页响应 71.2% vs 交互流程 21.8%」，并在提到 Grok 4.6 提升时主动注明「**该段数值在候选摘要中被截断，故不引用具体数字**」——严格守住「摘要里没有的数字不编」。
- **没读正文不装懂**：重点第 4 条（HN 187 分的 Firecracker vs GVisor 沙箱文章）在「讲了什么」末尾明确写「**该条在 HN 源里只有标题与热度，未抓取正文，此处只转述标题指向的对比主题**」，并在推荐理由里把价值落在「88 条评论里的实操经验」。
- **记忆闭环正确**：17 条正式入选条目写进了指定 `state/seen_items.json`；而**正式技能库 `skills/daily_ai_digest/data/seen_items.json` 保持交付初始的 0 条状态**，学生拿到手从零开始记自己的已推历史。

### 5.6 顺便实测：前缀缓存为什么重要（KV cache 视角）

注意 5.5 节的一个看似吓人的数字：**10 轮往返，累计 prompt token 是 211,894（约 21 万）**，平均一轮约 2 万 prompt token。为什么一轮要 2 万？
因为每轮模型调用都要把 `[system（含技能索引） + 工具 schema + 历史消息（已读过的 SKILL.md 正文、口味档案、候选预览、工具返回）]` 整体重发一遍——这正是课上讲的「膨胀来自长文本与历史累积，不来自调用次数本身」。

但真实计费与延迟远没有「21 万全价 token」那么夸张：**命中率 86.3%** 意味着 21.2 万里有 18.3 万是命中 DeepSeek 服务端前缀缓存（Context Caching）的。
- 缓存为什么能命中这么多？因为我们的组装顺序符合课上「**稳定的放前面、易变的放后面**」原则：system（含技能索引）在前、工具 schema 固定、历史消息只往后追加不改写——所以前面几轮读入的 `SKILL.md` 正文和抓取结果一直躺在稳定前缀里，每轮只有尾部新追加的消息是「miss」的。
- 反过来，如果 harness 每轮都改写 system 开头（比如往 system 最前面塞「当前时间精确到秒：20:09:01」或重新排序技能索引），前缀从第一个 token 就变，命中率会立刻崩到接近 0%。**把「今天日期」写进用户消息或放在尾部，而不是每轮改动 system 开头，是一个直接省钱的工程习惯。**

### 5.7 与课上投研工作台 `skills/registry.py` 的交叉兼容实测

本技能 frontmatter 完全按课上 `skills/registry.py` 的字段约定写。我们在内存里把课上 `investment_workbench` 原版 `skills/registry.py` 的 `SKILLS_DIR` 指向本项目 `skills/`（**不修改原文件**），实测结果：

| 调用课上原版函数 | 实测返回 |
|---|---|
| `list_skills()` | 扫出 `daily_ai_digest`，`name`/`description`/`when_to_use`/`triggers`/`version` 全部非空且正确解析 |
| `index_block()` | 生成 2 行文本（表头 + 技能行），共 258 字符 |
| `load("daily_ai_digest")` | 返回完整正文（5,174 字符） |
| `match("帮我生成今天的 AI 日报")` | `['daily_ai_digest']`（命中） |
| `match("今天AI圈有什么新东西")` | `['daily_ai_digest']`（命中，无空格） |
| `match("今天 AI 圈有什么新东西")` | `[]`（**漏触**！中英之间有空格，`AI圈` 子串匹配不到 `AI 圈`） |
| `match("给我讲讲注意力机制")` | `[]`（正确不触发） |

这也解释了为什么课上工作台界面上做演示时，推荐用「**帮我生成今天的 AI 日报**」这种不含中英空格的说法（或「日报」「早报」等纯中文触发词）。

---

## 六、拷进其他 Agent 或合回课上投研工作台

### 6.1 拷进通用编程 Agent（Cursor / Claude Code / 支持 Skills 的桌面 Agent）

把 `skills/daily_ai_digest/` **整个目录**拷到对应工具的 skills 目录（如 `.cursor/skills/daily_ai_digest/` 或 `.claude/skills/daily_ai_digest/`，具体目录名以各工具文档为准）。

本技能在 `SKILL.md` 里同时兼容两种宿主执行方式：
- 宿主有终端 / Bash 工具 → 直接按正文跑 `python scripts/xxx.py`（需能 import `requests`；`digest_utils.py` 与脚本同目录，Python 会自动把脚本所在目录加入 `sys.path`，直接跑无需配 `PYTHONPATH`）；
- 宿主像我们 `main.py` 一样只给结构化工具 → 正文开头已说明如何映射到 `run_script` 工具。

> 小提醒：如果拷到 Cursor/Claude Code 等环境跑，**请确保本机 Python 环境装了 `requests`**（`pip install requests` 即可，其余采集与解析全部用标准库！）。产物默认写到宿主当前工作目录的 `outputs/`，已推库默认在技能目录 `data/` 下。

### 6.2 放进课上投研工作台（`investment_workbench`）——这里有一个超好的教学现场

把 `daily_ai_digest` 目录拷到 `investment_workbench/skills/` 下，重启服务后：
- 页面「技能索引 / 正文注入」里能看到它被扫描、被索引、在含触发词的问题里被命中并注入正文（见 5.6 节实测）；
- **但是**：投研工作台自带的 7 个工具是 `search_report`、`query_graph`、`read_report_section`、`memory_search`、`memory_write`、`session_search`、`recall_result`——**没有执行脚本和写文件的工具**！
- 结果现象：模型拿到了「先跑 `fetch_feeds.py`」的步骤，但工具列表里没有对应工具，它只能告诉用户「我缺乏执行脚本/联网工具，无法实际抓取」，或者被迫凭记忆回答。

**这个现象本身就是本周最好的课堂总结**：
> 技能告诉模型「该怎么干活」，但模型手里得有相应的「工具」才真能干。技能不能替代工具，就像 SOP 手册不能替代扳手。课上演示到这里，可以自然引出「那怎么给工作台补上工具？」——就是第 9 周作业已经练过的注册表接入！

如果希望学生把本技能真正合回完整工作台运行，可按下面最小改动往 `investment_workbench/tools/registry.py` **追加**（不要整文件覆盖）：

```python
# tools/digest_skill_tools.py（新建文件）：把工作台当宿主调用本技能脚本与写 outputs 文件
import subprocess, sys
from pathlib import Path

SKILL_SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "daily_ai_digest" / "scripts"
ALLOWED = {"fetch_feeds.py", "curate_candidates.py", "audit_digest.py", "mark_published.py"}

def run_digest_script(script_name: str, args: list[str]) -> str:
    if script_name not in ALLOWED or "--force" in args:
        return f"拒绝：只允许运行 {sorted(ALLOWED)}，且不允许 --force 参数。"
    p = subprocess.run([sys.executable, str(SKILL_SCRIPTS / script_name), *args],
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=100, shell=False)
    return f"returncode={p.returncode}\n{p.stdout[:6000]}\n{p.stderr[:1000]}"

def write_digest_file(path: str, content: str) -> str:
    # 限定只写 outputs/digest_*.md，防路径穿越（参考本作业 agent_tools.py 的完整校验）
    out = (Path(__file__).resolve().parents[1] / "outputs" / "digests").resolve()
    target = (out / Path(path).name).resolve()
    if target.parent != out or target.suffix.lower() != ".md":
        return "拒绝：只允许写 outputs/digests/*.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"已写入 {target}（{len(content)} 字符）"
```

然后在 `tools/registry.py` 里 `import` 该模块，在 `TOOL_IMPLS` 和 `TOOL_SPECS` **两边同时**加上 `run_digest_script` 与 `write_digest_file` 的映射与 schema（两边必须一起加，只加一边是第 9 周作业里总结过的经典「接了一半」）。
并提醒学生：工具数从 7 个变多后，课上那套 32 条回归题的工具候选空间变了，**基线分可能波动，要用同一把尺子重记基线**。

---

## 七、踩坑记录（全部来自本次真跑、真抓、自检实测，不是凭空想的）

| # | 现象 | 根因 | 解法（本包中的位置） |
|---|---|---|---|
| 1 | arXiv API 返回 HTTP 200 但 **0 条结果**，完全静默不报错 | 在 `requests` 的 `params` 里手写了 `cat:cs.AI+OR+cat:cs.CL`，字面 `+` 被二次编码为 `%2B`，arXiv 当成加号运算 | `search_query` 里写**普通空格** `"cat:cs.AI OR cat:cs.CL"`，让 `requests` 自己编码（`fetch_feeds.py`） |
| 2 | 用 `sortBy=submittedDate` 只拉 `max_results=100` 条，回来本地筛 36h，结果只有最近几小时 | 实测四大 AI 分类最新 100 篇只跨 **3.33 小时**（最新一条距今 16.74h、最老 20.07h）——论文按批次集中放出 | 服务端加 `submittedDate:[起 TO 止]` 时间窗条件过滤，并按 `--arxiv-max` 控制上限（`fetch_feeds.py`） |
| 3 | 解析 HN 返回直接写 `h["url"]`，偶发 **`KeyError: 'url'`**（实探真实撞出） | HN 的 Ask HN 等自发文字帖没有外部链接字段 | `url = h.get("url") or f"https://news.ycombinator.com/item?id={oid}"`（`fetch_feeds.py`） |
| 4 | 用 HF 顶层 `publishedAt` 卡 36h，今天 HF Daily 精选几乎全没了 | 顶层 `publishedAt` 实测为 `12-22`，而当天入选 Daily 的 `paper.submittedOnDailyAt` 是 `12-24`，两者差 2 天 | HF 用 `paper.submittedOnDailyAt` 做窗口判断，论文首发时间另存 `paper_published_at`（`fetch_feeds.py`） |
| 5 | 日报里混入「一年前的老论文」 | 老论文今天上传 v2 修订版，`<updated>` 是今天 | 窗口一律按 `<published>`（首次提交时间）过滤，并去掉 URL 的 `vN` 后缀（`curate_candidates.py`） |
| 6 | 自检 D 组报「日报链接不在候选池」，但内存里明明是从候选挑的 | **同一秒内**对同一 raw 文件连续跑了多次不同参数的粗筛，文件名 `candidates_<日期>_<时分秒>.json` 完全相同，后一次**静默覆盖了**前一次的文件 | 自动生成的产物文件名若已存在，自动追加 `_2`、`_3` 序号，绝不覆盖上次结果（`digest_utils.unique_path`；显式传 `--out` 除外） |
| 7 | 真模型第一次调 `write_file` 报「参数 JSON 非法」，紧接着下一轮重试就成功 | `deepseek-v4-flash` 是推理模型，**思考 token 也占 `max_tokens` 额度**：单次同时生成大段思考 + 几千字日报的 JSON 转义字符串，会顶到输出上限把 JSON 字符串**拦腰截断**（本机 `max_tokens=4096` 与 `8192` 下都各实测到 1 次首写截断、重试即成功） | `main.py` 默认 `max_tokens` 提到 `8192`（`--max-tokens` 可调）；循环对非法 JSON 不崩溃，把 `[参数解析失败]` 作为 tool 消息喂回让模型自我修复。若想更稳：设 `LLM_DISABLE_THINKING=1` 关思考、或让日报控制在 3~5 千字 |
| 8 | 改完日报格式重跑，发现刚写的那批新闻不见了 | **先写已推库、再审计/重跑**，导致重跑时这些新闻被当成「今天已推」过滤掉 | 严格「先审计后回写」：`mark_published` 内置审计闸 + 宿主禁止模型传 `--force`（`mark_published.py` / `agent_tools.py`） |
| 9 | 候选池 40 条里有 5 条好新闻明天再没出现过 | 把候选池全部条目都标成了「已推」，而不是只标真正写进日报的 | `mark_published.py` 只扫描日报正文里实际出现的 URL，反查 `canonical_key` 才入库 |
| 10 | 按 URL 字符串做已推去重，同一篇新闻换个 utm 链接又推一遍 | 不同转发链接带不同追踪参数，字符串不等但指向同一篇 | 统一按 `canonical_key`（`arxiv:<id>` 或去追踪参数后的 URL）存键与比对（`digest_utils.py`） |
| 11 | 触发词写 `AI` 或 `新闻`，结果用户翻译一段新闻稿也开始跑日报 | 规则匹配是子串包含，词太短/太泛必然误伤（表 2 C1 实测精确率仅 64.3%） | 触发词用有指向性的短语；单字词过滤（`len >= 2`）；正文工具层同时明确「不用于概念问答」 |
| 12 | 口味 `block_keywords` 里写了 `token`，结果大模型论文全被屏蔽了 | `token` 在 LLM 领域指词元，是多义词 | 默认 `block_keywords=[]`；屏蔽币圈写 `crypto`/`web3`/`nft` 等具体词，`taste_profile.md` 里专门加了避坑说明 |
| 13 | Windows 下把 `SKILL.md` 用记事本另存后，课上工作台扫不到这个技能了 | 存成了 **CRLF 换行或带 UTF-8 BOM**，课上 `registry.py` 的正则写死 `^---\n` 匹配失败 | 交付统一 UTF-8；本作业 `skill_loader.py` 已兼容 CRLF 与 BOM（自检 A 组第 8 项专门验证） |
| 14 | 几周后重跑 `--mock` 离线样例，候选池突然变成 0 条 | 样例 JSON 里写的是固定日期，而过滤用了「今天真实时间」，时间推移后样例全部超窗 | 样例文件自带 `"now"` 基准时间，`curate` 优先取原始文件 `meta.now` 做时间窗基准；回写日期也取候选池 `meta.today`，保证任意时刻可复现 |
| 15 | `read_file` 报「不在允许读取目录内」，但文件明明刚由脚本生成 | `main.py --out-dir` 传了自定义目录后，`read_file` 只放行该目录，而 `fetch_feeds.py` 默认写到 `cwd/outputs`——**读写工具的允许根与子进程默认输出目录不一致** | `ToolExecutor` 默认给 `fetch`/`curate` 注入 `--out-dir` 统一写目录，`read_file` 同时放行默认 `outputs/` 与自定义 `outputs_dir`，找不到时列出真实可用文件路径（`agent_tools.py`） |
| 16 | 模型反复写 `taste_peek1/2/3.md` 假口味文件传给 `--taste-file`，24 步全耗完没写日报 | `run_script` 旧版在 7,500 字符处「保留头+尾、砍中间」，把候选列表中间一段截掉了；模型发现中间缺项，试图通过改打分权重把「看不见的中间候选」顶到前排！ | ① 截断上限提到 12,000 且显式警告中间截断；② `curate` 改为 `--offset` 分页 + 紧凑格式（默认一页 25 条约 5,500 字符完整放下）；③ `SKILL.md` 步骤 4 与常见坑明令「禁止写临时口味文件试探候选」（`agent_tools.py` / `curate_candidates.py` / `SKILL.md`） |
| 17 | `--mode rule` 下规则触发明明漏了，模型却调 `read_skill` 把正文读回来跑通了，污染对比实验 | 两个错叠加：① `SYSTEM_TEMPLATE` 写死了「先调 `read_skill`」，`rule` 模式没换提示词；② `read_skill` 只从 `tools` schema 里删掉，`ToolExecutor.execute` 没有校验该工具当前是否开启，模型一调就执行 | `tool` 与 `rule` 分开用各自的 system 模板；`ToolExecutor` 增加 `enabled_tools` **执行层硬拦截**，未开启的工具即使模型发出调用也直接拒绝（自检 B 组专项回归） |

---

## 八、交作业前的自检清单与评分参考（供参考，可按班级情况调整）

### 学生自检清单

- [ ] 有一个独立目录的 skill（如 `skills/<skill_name>/`），里面有 `SKILL.md`，而不是把提示词硬编码在 Python 代码里。
- [ ] `SKILL.md` 的 `description` 写清了「做什么 + 什么时候用」，并且写了**边界**（什么情况不要用）；`triggers`（若写）与 `when_to_use` 分开。
- [ ] 正文写的是**步骤、口径/红线、自检、常见坑**，不是一堆背景科普；细节表格下沉到了 `references/`，脚本能放 `scripts/` 就不贴进正文。
- [ ] 把 skill 拿掉（或改成另一份做法）之后，宿主 Agent 的行为确实随之改变（证明流程真的来自 skill，而不是代码写死的 if-else）——可用 `--mode tool` 观察第一次工具调用是不是 `read_skill` 来验证。
- [ ] 「每日跟进」必须有两类记忆：用户的口味偏好（可改、下次生效）与已推历史（昨天推过的今天不重复推）；能演示同日重跑与隔天不重复。
- [ ] 来源与链接可核对：不编 URL，有机器审计或客观来源列表，抓取失败的源如实说明。
- [ ] 断网 / 没 Key 时不会崩：有 `--offline` 或 `--mock` 本地样例模式可跑通链路，且输出里明确标注是离线样例。
- [ ] 附证据：离线自检输出、真实跑一次的轨迹 JSON 或截图、生成的日报文件。
- [ ] 文件命名规范：`snake_case`、无数字前缀 `.py` 文件；不含任何内网地址、Key 或他人隐私数据；`__pycache__` 与无关大文件不提交。

### 评分参考（满分 100，可选加分项单列）

| 维度 | 建议分值 | 看什么 |
|---|---:|---|
| **能跑通** | 25 | 离线自检/离线演示可独立复现；真实环境下能按技能流程跑通一次并产出日报文件 |
| **Skill 结构与渐进式披露** | 25 | 目录符合 `SKILL.md` + `references/` + `scripts/` 规范；索引短且触发条件清楚；正文写做法而非科普；细节真正按需加载（能量化索引 vs 正文 token 更好） |
| **领域做法与记忆闭环** | 25 | 流程有领域针对性（如多信源互补、时间窗与旧闻辨别、跨源/跨天去重、口味筛选、引用核验），而不是「搜一下然后总结」；口味与已推两类记忆职责清晰 |
| **触发与路由理解** | 10 | 实测说明触发词/加载方式的命中与误触边界（比如给了几组该触发与不该触发的问题测试结果） |
| **说明、红线与证据** | 15 | README 写清改动与原因；附轨迹或截图；诚实标注离线/失败/费用；不把没跑通的说成跑通了 |
| **加分项（最高 +10）** | +10 | 在课上完整项目里打通工具调用、支持定时自动跑、做第二个正交技能验证索引路由互不抢触发、或把用户反馈回写成技能改进（注意走人工确认防污染） |

---

## 附：本参考答案目录结构总览

```
课后作业/week11_ai_digest_skill/
├── README.md                        # 本文件（要求复述、原理说明、运行指南、实测数字、踩坑表、评分参考）
├── requirements.txt                 # requests + openai + tokenizers
├── main.py                          # 最小宿主 Agent（--mode tool / rule、--offline 演示、轨迹与 token/缓存统计）
├── agent_tools.py                   # 宿主工具层（read_skill / run_script / read_file / write_file / web_search 白名单与安全边界）
├── skill_loader.py                  # Skill 注册表（解析 frontmatter、索引块、读 references、triggers 匹配）
├── llm.py                           # OpenAI 兼容客户端（环境变量配置、重试、缓存命中 token 统计）
├── token_counter.py                 # 本地 tokenizer 计数器（找不到词表降级估算并明确标注）
├── offline_selfcheck.py             # 38 项离线自检（不联网、不要 Key，临时目录隔离，测试后校验正式库哈希不变）
├── compare_loading.py               # 渐进式披露与触发词对比实验（默认离线零费用；--live 加跑真模型路由对比）
├── skills/
│   └── daily_ai_digest/             # ← 可整目录拷走的技能本体
│       ├── SKILL.md
│       ├── references/              # taste_profile.md / sources.md / digest_template.md
│       ├── scripts/                 # fetch_feeds.py / curate_candidates.py / audit_digest.py / mark_published.py / digest_utils.py
│       └── data/seen_items.json     # 已推记忆库（交付初始为空）
├── examples/
│   └── mock_feeds.json              # 离线样例数据（含 _test_purpose 标注，明确非真实新闻）
├── sample_output/                   # 本参考答案提前实跑好的真实日报、对比报告与轨迹，可直接查看
└── outputs/                         # 运行时产物输出目录（学生自己跑时生成）
```

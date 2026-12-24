# 八斗投研工作台 · 记忆与技能

> **窗口是一块固定大小的缓冲区，记忆系统就是它的进出管理**：
> 短期把装不下的搬出去，长期把用得上的搬回来，技能把「怎么做」也写成可搬回的文件。

一个投研 Agent 的三层：**工具与循环**（能做动作）→ **知识**（能查到）→ **记忆与技能**（能记住、能复用）。
这一层要看的是：每一轮到底把什么放进了上下文、装不下时压掉什么、哪里能找回来。

---

## 这套代码在证明什么

- **钱花在哪可以逐块报账**：每轮固定开销 system 320 + 7 个工具 schema **2,146** + 技能索引 152 = **2,618 tokens**；
  加记忆块后 2,778~2,941。64k 预算下占 4%~5%，但 8k 预算下是 **35%~37%**——窗口越小，工具描述越贵。
- **膨胀来自长文本，不来自调用次数**：一次整节通读 **6,200~7,300 tokens**，一次单点检索只有 1,000~1,800。
  读五家年报的同一节，窗口就到了 4 万左右；上下文管理的对手是「少量很重的消息」，不是「很多很轻的调用」。
- **压缩策略必须放在同一条轨迹上比**：同一份录制的 16 次组装，累计 tokens 全量 **717,339** →
  直接丢掉旧内容的三种策略（窗口 / 截断 / 摘要）累计都是 44 万左右（−38%）；
  外置只把最早的几条换成句柄、装得下就停，累计 **545,428**（−24.0%），省得最少，但被移出的原文可以取回。
  四种策略的峰值都是 43,998，只看峰值会得出「没差别」的错误结论。
- **压缩后的消息序列必须仍然合法**：一次工具调用和它的结果同进同退，用户原话不丢。
  不守这条规则的压缩，接上真实模型后会出现「模型只答了一家公司」这种不报错的错误。
  刚返回、模型还没读过的结果也不会被提前拿掉——只要总量没超过「预算 − 4,000」。
- **偏好不能走检索**：按相关度召回时「金额用万元」在问「五家营业收入是多少」时不会被召回，遵循率直接掉到 0；
  改成「偏好无条件带 + 命中条目填预算」后才稳定生效。
- **规模决定技术**：条目几十到几百，`LIKE` + Python 打分就够；不上向量库，也不上 FTS5（`trigram` 要求查询 ≥3 字，
  「万元」「太极」两字词直接 0 命中；`unicode61` 不切中文）。

三份文档：[`ARCHITECTURE.md`](ARCHITECTURE.md)（技术方案与全部踩坑）、
[`USAGE_GUIDE.md`](USAGE_GUIDE.md)（命令与调试）、[`RESUME_GUIDE.md`](RESUME_GUIDE.md)（简历与面试）。

---

## 快速开始

### 1. 环境

```powershell
pip install -r requirements.txt
```

### 2. 配置模型（只认环境变量，代码里不写死）

```powershell
$env:LLM_API_KEY  = "sk-xxxx"                    # 必填；也接受 DEEPSEEK_API_KEY
$env:LLM_BASE_URL = "https://api.deepseek.com"   # 默认值，可省略
$env:LLM_MODEL    = "deepseek-v4-flash"          # 默认值，可省略
```

任意 OpenAI 兼容服务都行（含本地 vLLM），只改 `LLM_BASE_URL` / `LLM_MODEL`。
个别网关要额外请求头时用 JSON 传：`$env:LLM_EXTRA_HEADERS = '{"X-Key":"..."}'`。

**Embedding 一律本地推理**，不调用云端 API。模型放在 `pretrain_models/` 下，
代码会从项目目录**逐级向上**查找（与项目并列、或放在课程共用目录都可以）；
要指到别处时，embedding 设 `PRETRAIN_ROOT`，tokenizer 设 `TOKENIZER_PATH`。

需要的模型：

| 模型 | 维度 | 用途 |
|---|---|---|
| `Qwen3-0.6B` | — | 只用它的 tokenizer 来数 token（页面、评测、自测同一口径） |
| `Qwen3-Embedding-0.6B` | 1024 | 默认 embedding |
| `bge-small-zh-v1.5` | 512 | 轻量备选（`--model bge-small`）；RAGAS 内部相似度也用它 |
| `bge-reranker-base` | — | 可选精排；**本包未附带、也未启用**（缺失时自动降级为不精排） |

### 3. 索引（交付包已带，可直接用）

`data/cetc/index_qwen3/` 已建好（FAISS + BM25 + 分块元数据，约 84 MB），拿到就能跑。
需要重建时：

```powershell
python knowledge/index.py --corpus data/cetc --model qwen3
```

> 换了 embedding 模型必须重建：维度与相似度分布都变了，旧索引对不上。
> 想从头走一遍：`parse.py` → `chunk.py` → `index.py`（原始 PDF 已随包提供）。

### 4. 检索一条试试

```powershell
python knowledge/retrieve.py --query "萤石网络2024年的营业收入是多少" --company 萤石网络 --year 2024 --mode vector
python knowledge/retrieve.py --query "主要会计数据" --mode hybrid --top_k 3
```

### 5. 跑评测

```powershell
# 检索层（不调 LLM；加载模型后很快）
python eval/rag_eval.py --mode vector --skip-generate
python eval/rag_eval.py --mode bm25   --skip-generate
python eval/rag_eval.py --mode hybrid --skip-generate

# 生成层（每题一次 LLM）
python eval/rag_eval.py --mode vector

# 图题（四类，含向量对照）
python eval/graph_eval.py --compare-rag

# RAGAS 对照（需额外 pip install ragas，慢、花钱）
python eval/ragas_compare.py --limit 3
```

### 6. 基准（讲「要不要上向量库」「优化该往哪放」时用）

```powershell
python knowledge/bench_index.py     # Flat / IVF / HNSW / PQ
python knowledge/bench_chroma.py    # Chroma 嵌入式（无需服务）
python eval/bench_latency.py        # 一次查询的时间花在哪
```

---

## 语料

中电科系 5 家 × 2023–2025 = **15 份年报，3,525 页**。

| 公司 | 代码 |
|---|---|
| 太极股份 | 002368 |
| 海康威视 | 002415 |
| 国睿科技 | 600562 |
| 四创电子 | 600990 |
| 萤石网络 | 688475 |

选这 5 家的理由：**同一实控人**，有真实的三层控股链与逐年关联交易。
换成互不相干的公司，多跳题一条都做不出来。

---

## 主要模块

| 模块 | 作用 | 这一层的考点 |
|---|---|---|
| `harness/context.py` | 预算、五块账本、五种策略、逐条快照 | 一次调用和它的结果同进同退；用户原话不丢 |
| `harness/react.py` | 主循环：每轮向 ContextManager 要一份「这一轮放什么」 | 循环只负责「问 → 执行 → 回填」 |
| `memory/` | 长期记忆：md 真相源 + SQLite 派生视图 + 四道闸 | 偏好无条件注入；写入可追溯、可取代、可清空 |
| `skills/` | 技能：索引常驻、正文按需 | `when_to_use` 给模型看，`triggers` 给规则用 |
| `knowledge/parse.py` | PyMuPDF 文字层 + pdfplumber 表格层 | 每个块必须带页码与章节路径，否则引用无法核验 |
| `knowledge/chunk.py` | 表格独立成块 + 按行分段 + 数字修复 | 截断 872 → 0 块、拆断数字 394 → 0 处 |
| `knowledge/index.py` | FAISS 内积索引 + BM25 | 向量已 L2 归一化，内积即余弦 |
| `knowledge/retrieve.py` | 向量 / BM25 / RRF + 元数据前置过滤 + 查询改写 | 改写让单题目标页从 top-10 外进到第 4 名 |
| `knowledge/extract_graph.py` | 规则抽控股链 / 名单 / 关联交易 | 26 节点 / 110 边，规则抽取 96% |
| `knowledge/graph_query.py` | 内存图查询 + Cypher 导出 | 不依赖 Neo4j 服务也能跑 |
| `eval/compare_strategies.py` | 同一轨迹五种策略重放 | 策略之间只差在 token，不掺「今天返回多长」的噪声 |
| `eval/rag_eval.py` | 检索层 + 生成层 + 2×2 归因 | 两层分开打分，才知道该改哪一层 |
| `eval/graph_eval.py` | 图题四类判定（答案 / 路径 / 否证） | 判定语义必须分 all / any |

---

## Agent 的工具：三类查询 + 两把记忆 + 一条取回

工具描述是**给模型看的路由信号**：每个描述都点名「什么时候别用我、去用另一个」。

| 工具 | 覆盖的问题 | 明确「不用于」 |
|---|---|---|
| `search_report` | 单点事实：某个数、某个指标、某句表述 | 多跳 / 聚合 / 按年比对 / 否证 → 用 `query_graph` |
| `query_graph` | 多跳 / 聚合 / 时序 / **否证** | 找单个数字 → 用 `search_report` |
| `read_report_section` | 通读一整节原文（一次 6~7k tokens） | 找单个数字 → 检索更快；行情/预测 → 年报里没有 |
| `memory_search` | 想起「以前记过某件事」，去仓库里翻 | 查年报（用检索）；没命中 **不等于** 用户没说过 |
| `memory_write` | 用户明确要求记住，或说出一条长期有效的口径/决定 | 自己推出来的、能随时重查的数字、一次性上下文 |
| `session_search` | 翻**过去所有会话的原始历史**（用户原话、助手回答、工具原文都在） | 查年报（用检索）；没命中不等于没讨论过 |
| `recall_result` | 按句柄取回被外置的工具原文 | 还没被外置的结果——它们本来就完整地在上下文里 |

`query_graph` 用 `op` 枚举（`chain` / `listed` / `related` / `exists`）而不是拆成四个工具：
它们共享同一张图，差别只在「怎么走」，所以把「选工具」降级成「选参数」。

> 代价也很直接：7 个工具的 schema 实测 **2,146 tokens**，每轮都付，是窗口里最大的固定块。

记忆的两个工具和自动注入是**互补的两条路**：自动注入每轮都付、只装得下几百 token；
`memory_search` 花一次工具往返换长尾条目；`memory_write` 让「记住这句话」发生在当下，
而不是等会话结束再提炼。`memory_write` 的 `source` 由运行环境注入（哪一轮的哪条消息），
不让模型填——它最常见的写法是把数据来源（`tool:年报`）当来源，会被第一道闸拦下。

`session_search` 是第三条路，也是最粗的一条：**原始历史全量落盘、按需翻**。
记忆（几百 token 的结论）→ 会话历史（几十 MB 的原文）是同一件事的两个极端：
前者每轮都进上下文，后者进来一次就可能撑爆窗口，所以只能靠工具按需取。
检索不做向量、也不建 FTS5，就是 `LIKE` + 打分（中文长句切成相邻二字组合再匹配），
理由和「不上向量库」一致：条目量级下够用，且少一个依赖少一层错。

`recall_result` 是外置策略的另一半：外置把工具原文换成一行句柄，省下窗口；
取回让模型在需要时能把原文拿回来。没有它，外置就只剩「省」——模型读过的内容一去不返。
外置结果存在 Agent 所在进程的内存里，所以只有进程内的接法（Function Call、网页服务）提供这个工具。

---

## 演示界面：上下文窗口观察台

```powershell
uvicorn service.app:app --host 127.0.0.1 --port 8000
# 浏览器打开 http://127.0.0.1:8000
```

页面的主体是一条**执行轨迹**，读起来和 Agent 的运行日志一样：

```
Q   第 1 轮提问  把中电系五家年报的管理层讨论各读一遍 …
M   注入记忆 6 条
L1  第 1 次组装  system + 用户问题            2,957   5%   ▓▒▒▒▒▒
T1  read_report_section  太极股份 2024 …     成功 7,251 tokens
L2  第 2 次组装  我来逐家读…先读太极         10,247  16%  ▓▓▒▒▒
T2  read_report_section  海康威视 2024 …     成功 7,294 tokens
…
A   回答
```

- **默认全部折叠**。不点开也能看到每行右侧的「总 token / 占预算百分比」；
- **`L` 行（模型的每一次组装）右边的小条**是这一轮窗口里五块的占比（system / 工具 schema / 技能索引 / 记忆块 / 历史）；
- **点开 `L` 行**：五段各自的 token 与占比、这一次的压缩动作（拿掉几条、外置几条、省了多少）、
  这一轮的完整消息清单（每条的角色、token、占比、预览，点一行看全文）；
- **点开 `T` 行**：工具参数与返回原文——窗口涨得最快的就是这一步；
- **`M` 行**：这一轮注入了哪几条记忆（kind / key / 来源 / 置信 / 日期），以及为什么偏好是无条件带的；
- **`M+` 行**：点「提炼记忆」后出现，列出这次从对话里提了哪些候选、四道闸怎么判的（通过 / 取代 / 拦下 + 原因）；
- **句柄**：外置后消息清单里出现「[已外置 r007] …」的行，点句柄可查看原文；
- **右上「记忆库」**：全库条目 + 写入记录（含被拦下的），底下列出真相源 `entries.md` 的路径；
  面板里有「清空记忆」（二次确认，连 `entries.md` 与审计一起清，不可撤销），清空后可以「播种示例条目」恢复演示数据；
- **右上「会话」**：DB 里的会话历史——会话数 / 消息数 / 原文大小，点开会话看逐条消息（role / 工具名 / token / 时间），
  顶部有检索框（和模型调 `session_search` 走同一套匹配），以及「清空会话」（**只清会话，不动记忆条目**）；
- **右上「工具」**：模型每轮看到的 7 个工具原文——描述、每个参数的类型与可选值、各自占多少 token；
  面板顶上写明 schema 合计多少 tokens、每轮都付，工具描述是窗口里最大的固定块；
- 顶栏可以换预算（64k / 32k / 8k / 自定义）、换压缩策略、开关记忆与技能——**改完立即对下一轮生效**，
  不用重开会话，也不会丢当前轨迹（每轮组装时现读会话参数）；
- **「写入并开新会话」**：先把当前这段对话完整写进「会话」记录（某一轮还在跑时，会等它跑完），
  然后清空上下文、开始一段新对话；旧对话可以在「会话」抽屉里查看。顶栏的「开新会话前提炼记忆」
  打开时（默认打开），还会先把这段对话提炼成长期记忆——要调一次模型，提炼结果出现在「记忆库」的写入记录里；
- 轨迹上方的曲线是每次组装的窗口占用，带预算线与**压缩起点**线（=（预算 − 4,000）× 80%，跟着顶栏预算一起变）。

检索与图谱的中间结果不上页面——它们是工具背后的事。服务也不预热检索索引：
只有模型真的调用 `search_report` 时才懒加载 embedding 与索引（本机实测冷启动约 40~100 秒）；
整章通读走 `read_report_section`，读本地解析好的 JSON，不碰 embedding。

接口：`POST /session`（开会话）、`POST /session/config`（改预算/策略，下一轮生效）、
`POST /session/close`（结束会话：补全会话记录、可选提炼记忆、清空上下文）、
`POST /turn`（SSE 推每次组装）、`POST /recall`（按句柄取回）、
`POST /flush`（把当前会话提炼成记忆条目）、`GET /memory`（记忆库 + 写入记录）、
`POST /memory/clear`、`POST /memory/seed`、`GET /sessions`（会话列表 + 统计）、
`GET /sessions/{id}/messages`、`POST /sessions/search`、`POST /sessions/clear`、
`GET /skills`、`GET /meta`、`GET /health`，共 17 个。

记忆是「读写两条路」都接上的：**读**在每一轮开始时按问题召回、按 800 token 裁、拼进 system 末尾；
**写**由「提炼记忆」触发（LLM 提取候选 → 四道闸 → 落库 / 审计），也可以由模型调用 `memory_write` 当场写入。
写进去的条目下一轮就会出现在 `M` 行里。

会话是**每轮结束自动落盘**的：这一轮新增的消息写进 `memory.db` 的 `sessions` / `messages` 两张表，
包括用户问题、助手的每次发言、**工具调用的参数**、工具返回原文，以及**最终回答**（system 跳过）。
某一轮中途出错时，模型已经产生的消息也会写入，并标明停在哪里；结束会话时服务端会再补写一次，保证这段对话是完整的。
同库不同表：会话可清、可重建；记忆条目是策展过的结论，两者在界面上分开摆。

计数口径：启动时加载 `pretrain_models/Qwen3-0.6B` 的 tokenizer，成功就在页面上标
「精确计数」，找不到退回按字数估算并标「估算计数」——**不要拿估算的数去和实测数据对比**。

界面是单文件、无外部 CDN、离线可用；不给模型配置 Key 时页面其余部分照常可看，
只有「跑一轮」会报「模型没配置」。

---

## 图数据库（可选）：单独演示 Neo4j 时用

**演示页面本身不连 Neo4j**，图查询走内存图（`knowledge/graph_query.py`），
所以不起 Neo4j 也能跑完全部功能。下面这套命令是给「想单独演示图数据库」用的。

Neo4j 5.x 需要 Java 17。两个脚本默认按本机的安装位置找，换机器时用参数或环境变量指过去
（`-Neo4jHome` / `-JdkHome`，或事先设好 `NEO4J_HOME` / `JAVA_HOME`）：

```powershell
$neo4j = '<你的 neo4j 解压目录>'
$jdk   = '<你的 JDK 17 目录>'

# ① 启动（免安装版用 console；加 -Background 可后台运行）
.\tools\start_neo4j.ps1 -Neo4jHome $neo4j -JdkHome $jdk

# ② 注入图数据（重新抽边 → 导出 Cypher → 导入，一条命令走完）
.\tools\load_graph.ps1 -Neo4jHome $neo4j -JdkHome $jdk -Password <你的数据库密码>

# ③ 核对（应为 26 节点 / 110 边）
$cs = "$neo4j\bin\cypher-shell.bat"
& $cs -u neo4j -p <密码> "MATCH (n) RETURN count(n) AS nodes;"
& $cs -u neo4j -p <密码> "MATCH ()-[r]->() RETURN count(r) AS edges;"

# ④ 打开 Browser：http://localhost:7474

# ⑤ 停止
& "$neo4j\bin\neo4j.bat" stop
```

> 导出的 `data/cetc/graph/graph.cypher` 第一句就是清空图库（`MATCH (n) DETACH DELETE n;`），
> 所以重新导入不会出现「新旧数据混在一起」。

`query_graph` 工具的返回里带有等价的 Cypher 语句（`tools/kg.py` 里按 `op` 拼出来的模板），**不执行**；
复制到 Browser 里跑才是真执行。两条路必须给出一致结果——这一步抓到过属性名写错（`amount` vs `amount_yuan`）。
完整说明、四类查询的 Cypher、JDK 版本对照见 [`knowledge/NEO4J_SETUP.md`](knowledge/NEO4J_SETUP.md)。

---

## 本次实测数字（都可用上面的命令复现）

| 项 | 数值 |
|---|---|
| 语料 | 15 份 / 3,525 页 |
| 解析 | 26,533 块 / 5,972 表格块；OCR 分支命中 1 页（见「已知限制」） |
| 缺表 | 495 页含财报关键词，195 页缺表（**39.4%**） |
| 分块 | **10,997 块**，表格块 6,616（**60%**） |
| 检索（20 题：14 检索 + 6 拒答） | 向量 Hit@5 **71%** / Ev@5 **93%**；BM25 50% / 79%；混合 57% / 93% |
| 生成 | 答案准确率 向量 **100%** / 混合 **93%** / BM25 79%；溯源率 100%，拒答 100% |
| 归因 | 「靠记忆蒙对」向量 4 / BM25 4 / 混合 6 |
| 索引基准（11k × 1024） | Flat 8.12 ms / IVF 0.57 ms（93%）/ HNSW 0.42 ms（100%）/ PQ 1.75 ms（**65%**，1.7 MB） |
| 端到端延迟 | 混合检索 328 ms，其中**编码 277 ms（84%）**；图查询 0.22 ms |
| 图谱 | 26 节点 / **110 边**（规则抽取 106 = 96%，人工核对 4）；带页码 52（47%） |
| 图题 | **10/10**，同样 10 题交给检索 **3/10** |
| RAGAS（3 题，仅口径对照） | Faithfulness 55.6% vs 我们溯源率 100%——判的对象不同，不是谁错 |
| 固定开销 | system 320 + 工具 schema 2,146（7 个）+ 技能索引 152 = 2,618；记忆块 160~323 |
| 技能 | 索引 152；三个正文合计 1,500（438 / 575 / 487） |
| 五策略重放 | 全量累计 717,339；窗口 / 截断 / 摘要 44 万左右（−38%）；外置 545,428（−24.0%），移出的原文可取回 |

---

## 目录

```
code/
├── main.py                     # 命令行入口（三种工具接法）
├── requirements.txt
├── README.md / ARCHITECTURE.md / USAGE_GUIDE.md / RESUME_GUIDE.md
├── common/
│   ├── llm_client.py           # 统一 OpenAI 兼容客户端，配置全走环境变量
│   ├── paths.py                # 定位 pretrain_models/、加载 tokenizer
│   └── trajectory.py           # Trajectory / Step：轨迹与账本的容器
├── harness/
│   ├── context.py              # ★ 预算、五块账本、五种策略、逐条快照
│   ├── react.py                # 主循环：每轮向 ContextManager 要一份「这一轮放什么」
│   ├── test_context.py         # 55 项
│   └── test_react.py           # 22 项
├── memory/                     # ★ 长期记忆：md 真相源 + SQLite 派生视图 + 四道闸
│   ├── schemas.py / md_store.py / store.py / write.py / read.py / seed_demo.py
│   └── selftest.py / test_write.py / test_read.py    # 15 / 16 / 15 项
├── skills/                     # ★ 技能：索引常驻、正文按需
│   ├── registry.py
│   ├── company_compare/ · annual_report_check/ · risk_scan/   # 各一个 SKILL.md
│   └── test_registry.py        # 13 项
├── tools/
│   ├── registry.py             # 7 个工具：一处定义、三种接法共用
│   ├── rag.py                  # search_report
│   ├── kg.py                   # query_graph（图谱 + Cypher 模板）
│   ├── report_reader.py        # read_report_section（整节原文）
│   ├── memory_tools.py         # memory_search / memory_write（四道闸在这里被调用）
│   ├── session_tools.py        # session_search
│   ├── recall_tools.py         # recall_result（取回外置的原文）
│   ├── test_memory_tools.py / test_session_tools.py / test_recall_tools.py   # 13 / 16 / 19 项
│   ├── download_corpus.py      # 下载年报 PDF（按股票代码）
│   ├── gen_gold_pages.py       # 按数值机械生成 gold 页
│   ├── probe_pages.py          # 关键词 → 页码反查（标 gold 用）
│   └── start_neo4j.ps1 / load_graph.ps1     # 可选：启动 Neo4j、抽边 → 导出 → 导入
├── modes/                      # 三种接入方式（循环不变，只换 Provider）
│   ├── function_call/          # 进程内函数调用；唯一提供 recall_result 的接法
│   ├── cli/                    # 子进程 + 白名单；toolcli.py 可单独使用
│   └── mcp/                    # MCP server + 客户端
├── knowledge/                  # 上一讲的知识层（本讲复用）
│   ├── parse.py / chunk.py / index.py / retrieve.py / pipeline.py
│   ├── local_embedding.py / summarize.py / extract_graph.py / graph_query.py
│   ├── bench_index.py / bench_chroma.py
│   └── NEO4J_SETUP.md          # 可选：Neo4j 启动与导入命令
├── service/                    # ★ 演示界面：FastAPI + SSE + 单文件前端
│   ├── app.py                  # 17 个接口
│   └── static/index.html
├── eval/
│   ├── compare_strategies.py   # ★ 同一轨迹五种策略重放
│   ├── record_session.py       # 录一条可回放的轨迹
│   ├── rag_eval.py / graph_eval.py / ragas_compare.py / bench_latency.py
│   ├── questions_rag.json      # 20 题（14 检索 + 6 拒答）
│   ├── questions_graph.json    # 10 题（A/B/C/D 四类）
│   ├── scenarios/ · traces/    # 录制场景与两份轨迹
│   └── *_DESIGN.md 等          # 评测与表格处理的设计说明
├── data/cetc/
│   ├── manifest.json           # 语料清单
│   ├── raw_pdf/                # 15 份原始 PDF（94 MB）
│   ├── parsed/                 # 解析产物（26,533 块）
│   ├── chunks/                 # 分块结果（10,997 块）
│   ├── graph/                  # nodes.jsonl / edges.jsonl / graph.cypher
│   └── index_qwen3/            # 索引（已建好，约 84 MB）
└── outputs/                    # 记忆库、评测结果与基准数据（可重跑生成）
```

---

## 已知限制

- **索引与解析产物都已就绪**，拿到包直接能跑检索与评测；四步链路（parse → chunk → index → eval）
  都可以单独重跑，`parse.py` 单份约 2–3.5 分钟、15 份约 40 分钟。
- **压缩策略在真实模型上的表现分三档**（64k 预算、两轮各读五节，每档实测一次）：
  滑动窗口与硬截断压缩后仍能答全五家；外置把最早读过的几节换成句柄、最近读过的保留，模型按需取回或重新检索，
  回答基本完整、缺的明细会如实说明；摘要每压一次多一次模型调用，丢的细节也最多，
  实测第二轮步数用尽、回答不完整。重放表里的 token 账只说明「省了多少」，不等于「答得好不好」。
- **窗口与硬截断在随包的轨迹上结果相同**：模型把五次阅读放在同一轮调用里，
  而「一次调用 + 它的结果」是不可拆的单元，「只留最近 3 轮调用」等于全留。
  只有模型逐轮单独调用、轮数超过 3 时，两者才会拉开。
- **OCR 分支命中 1 页**（海康 2023 封面：文字极少且有图），本机未装 `pytesseract`，
  于是产出了一个占位块（`[扫描页，OCR 不可用…]`）。它被并进了该页的正文块，不影响检索，
  但严格说索引里有 1 处这种提示文本。装上 tesseract 后重跑解析可消除。
- **表格块占 60%**（6,616 / 10,997），markdown 竖线占表格字符 15.9%，都是结构开销。
- **精排（reranker）只实现了代码，没有做过实验。** `knowledge/retrieve.py` 里 CrossEncoder 的调用、
  降级、`eval/rag_eval.py --rerank` 开关都是通的，但 `bge-reranker-base` 没下载，
  所以**从未真正启用过**：所有评测产物的 `"rerank"` 字段都是 `false`，文档里也没有任何
  「加了精排涨多少」的数字。要补这次实验，把模型放到 `pretrain_models/bge-reranker-base/`，
  再用同一批题与同一套 gold 开/关各跑一次（口径见 `eval/RAG_EVAL_DESIGN.md`）。
- **「开新会话前提炼记忆」每结束一个会话调一次模型**，提炼出的条目（包括可以用工具重查的数字类事实）会写进长期记忆，
  并随会话数累积；不需要时关掉这个开关，或在「记忆库」里清空。
- **`--mode cli` 每次调用都起新进程**：检索类工具要在新进程里重新加载模型与索引，单次几十秒到一分多钟；
  `query-graph` 与 `read-section` 读本地文件，很快。
- **免费数据源与本地模型都会变**：换 embedding 模型要重建索引，任何相似度阈值都要重新标定。
- **数字随重跑会小幅漂移**（已观测到索引基准有 ±15% 波动；生成层的数字随模型输出变化）：写进文档的数字以当次产物为准。
- **RAGAS 每次跑分数会漂**、要联网、要花钱，只适合阶段性体检，不要挂进回归。
- **Agent 级的批量评测不在本包内**：它依赖的工具集（行情 / 新闻）已随工具调整一并移除。
  知识层自己的评测是 `eval/rag_eval.py` 与 `eval/graph_eval.py`，两者都只依赖本包的代码与数据。

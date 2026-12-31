# USAGE_GUIDE · 八斗投研工作台（记忆与技能）

> 从「装依赖」到「看着窗口一块一块涨起来」的完整操作手册。
> 所有命令都在项目根目录（含 `main.py` 的那一层）执行，不写绝对路径。
> 输出示例里的 token 数来自本机实测（Qwen3-0.6B tokenizer），换 tokenizer 会变。

---

## 一、环境准备

### 1.1 依赖

```powershell
pip install -r requirements.txt
```

| 依赖 | 本讲用在哪 |
|---|---|
| `openai` | 唯一的模型调用通道（OpenAI 兼容） |
| `fastapi` / `uvicorn` | 演示界面与 SSE |
| `tokenizers` + `pretrain_models/Qwen3-0.6B` | **只用来数 token**（页面、评测、自测同一套口径） |
| `faiss-cpu` / `sentence-transformers` / `jieba` / `rank-bm25` | 知识层：检索工具背后 |
| `pymupdf` / `pdfplumber` | 只在重跑解析时用 |
| `mcp` | 只有 MCP 接入方式需要 |
| `chromadb` | 只有 `knowledge/bench_chroma.py` 用 |

> 记忆、技能、上下文管理**不依赖**任何索引或向量库，只依赖 `openai`；
> tokenizer 缺了会自动退回按字数估算（页面会标「估算」）。

### 1.2 模型配置（只认环境变量）

```powershell
$env:LLM_API_KEY  = "sk-xxxx"                    # 必填；也接受 DEEPSEEK_API_KEY
$env:LLM_BASE_URL = "https://api.deepseek.com"   # 默认值，可省略
$env:LLM_MODEL    = "deepseek-v4-flash"          # 默认值，可省略
```

任意 OpenAI 兼容服务都行（含本地 vLLM），只改 `LLM_BASE_URL` / `LLM_MODEL`。

| 场景 | 额外设置 |
|---|---|
| 网关要额外请求头 | `$env:LLM_EXTRA_HEADERS = '{"X-Key":"..."}'`（JSON） |
| 推理模型思考 token 吃掉了正文 | `$env:LLM_DISABLE_THINKING = "1"`，并把 `max_tokens` 给到 256 以上 |
| 模型目录不在默认位置 | embedding：`$env:PRETRAIN_ROOT = "<含各模型目录的根目录>"`；tokenizer：`$env:TOKENIZER_PATH = "<Qwen3-0.6B 的目录>"` |

> 模型目录的默认查找方式是**从项目目录逐级向上**找 `pretrain_models/<目录名>`，
> 所以放在课程共用目录、或与项目并列都可以，不必设置上面的变量。
>
> **不要**把 Key 写进代码。客户端是懒加载的，`main.py` 会在启动时先预检一次，
> 没配 Key 直接给一句「去设环境变量」，而不是在十几层调用栈之后炸。

### 1.3 不联网能做什么

模型调用必须联网；除此之外，下面这些都不需要网络：

- 演示页面的全部结构、记忆库、会话抽屉、工具清单（只有「跑一轮」「提炼记忆」要调模型）；
- 全部自测（见 §3.6）与上下文策略重放（见 §3.4）；
- 检索层评测（`eval/rag_eval.py --skip-generate`）与图题评测。

工具本身都是本地计算：检索与图谱读本地索引，读章节读本地解析产物，记忆与会话读写本地 SQLite。

---

## 二、五分钟跑一遍

```powershell
# ① 起服务（这是本讲的主界面；启动约 5 秒）
uvicorn service.app:app --host 127.0.0.1 --port 8000
# 浏览器打开 http://127.0.0.1:8000
```

页面顶栏五个开关：预算（64k / 32k / 8k / 自定义）、压缩策略、自动注入记忆、带技能索引、命中后加载技能正文。
底部四个示例问题，按顺序点一遍就能看到窗口怎么涨、记忆怎么生效：

| 示例问题 | 看什么 |
|---|---|
| 把中电科系这五家 2024 年报的「管理层讨论与分析」各读一遍 | 5 次整节通读，每次 6~7k tokens，`L` 行的占比条一路涨到 4 万左右 |
| 再把五家的「重要事项」各读一遍 | 接上一轮，窗口越过压缩起点 |
| 用两列表格对比五家 2024 年营业收入，金额用万元 | `M` 行注入的偏好生效（万元 / 两列表格） |
| 这五家里谁的研发投入占营收比例最高 | 轻量单点题：只走检索，窗口几乎不涨 |

**默认策略是「不压缩」**：第二问之后窗口会超过 64k 的预算线，但不会有任何压缩动作。
想看压缩，先在顶栏换一种策略（滑动窗口 / 硬截断 / 摘要 / 外置），**下一轮起生效，不用重开会话**。
换好后 `L` 行会出现「已压缩」标记，点开能看到这次压缩拿掉了什么、省了多少。

**不配 Key 也能看**：页面全部结构、记忆库、会话抽屉、工具列表都能打开，只有「跑一轮」会提示模型没配置。

---

## 三、各步骤流程

### 3.1 命令行跑一轮（不给界面）

```powershell
python main.py "萤石网络2024年的营业收入是多少"
python main.py "萤石网络的间接控股股东是谁" --mode cli
python main.py "五家的研发投入占比" --mode mcp
python main.py "..." --max-steps 4
python main.py "..." --json > traj.json
```

**内部流程**：预检 Key → 建 Provider → `harness.react.run_agent()` → 每步打印一行轨迹 → 结束打印步数 / 失败次数 / 耗时 / 末次调用的 token。

**预期输出**：

```
[模式] function_call    [工具] search_report, query_graph, read_report_section, memory_search, memory_write, session_search, recall_result

  → 第 1 步  search_report  {'query': '2024年营业收入是多少', 'company': '萤石网络', 'year': '2024'}
    [OK ]   101898ms  检索到 5 段（mode=hybrid）：…

[答案] 萤石网络 2024 年营业收入为 54.42 亿元（5,441,939,939.51 元）…
[统计] 1 步 / 失败 0 次 / 102100ms / 末次调用 token {'prompt': 3761, 'completion': 293}
```

（第一次检索要加载 embedding 模型与索引，所以耗时上百秒；之后再检索只要几百毫秒。）

三种接入方式（`--mode`）共用同一个循环、同一份轨迹，差别只在「工具怎么暴露给模型」：

| 模式 | 工具怎么给模型 | 工具怎么执行 | 这一种的特点 |
|---|---|---|---|
| `function_call` | 完整 OpenAI schema 随请求发出 | 进程内函数 | 最短路径，参数结构化；索引只加载一次；**唯一提供 `recall_result` 的接法** |
| `cli` | 一段「怎么用命令行」的说明 | 子进程 | 换工具不用重启，但要防命令注入；每次调用都是新进程，检索类工具要重新加载模型（几十秒到一分多钟） |
| `mcp` | MCP 的 tool 列表 | 跨进程协议 | 工具可以来自别的服务，多一层协议开销；server 进程里索引只加载一次 |

> `recall_result` 用来取回被外置的工具原文，那些原文存在 Agent 所在进程的内存里。
> CLI 与 MCP 的工具跑在别的进程中，拿不到它，所以这两种接法各提供 6 个工具。

命令行工具本体可以脱离 Agent 单独使用，先确认工具真能返回数据：

```powershell
python modes/cli/toolcli.py query-graph --op chain --company 萤石网络
python modes/cli/toolcli.py read-section --company 太极股份 --year 2024 --section 管理层讨论
```

命令行只跑「不压缩、不注入记忆」的最简循环；要看上下文管理，请用网页服务。

### 3.2 记忆：读、写、清

**自动注入**（不需要命令）：每轮开始时 `memory.read.recall()` 按问题召回 → 全部偏好无条件带 → 命中条目填到 800 tokens → 拼进 system 末尾。页面上就是那条 `M` 行。

**显式写**（模型自己调，或你直接调接口）：

```powershell
# 让 Agent 记住一条（它会走四道闸，被拦会说明原因）
python main.py "记住：以后金额一律用万元，对比类问题给两列表格"

# 或者直接看库
Invoke-RestMethod http://127.0.0.1:8000/memory | ConvertTo-Json -Depth 4
```

**会话结束提炼**（页面上的「提炼记忆」按钮；打开「开新会话前提炼记忆」时，点「写入并开新会话」也会自动做一次），等价于：

```powershell
$body = @{ session_id = "<页面上的会话 id>" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/flush `
  -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 4
```

返回里每条候选都有 `verdict`（accepted / superseded / rejected）、`gate`（source / confidence / sensitive / conflict）、`reason`。
**被拒不是错误**：它只说明这条没进上下文，原因写在审计日志里。实测一次提炼提出 7 条候选，其中 4 条的来源被写成「数据出自哪里」而不是「哪一次调用」，被第一道闸拦下。

**清空 / 恢复示例条目**：

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8000/memory/clear   # 不可撤销：md 与库一起清
Invoke-RestMethod -Method Post http://127.0.0.1:8000/memory/seed    # 清完想恢复演示数据
```

**直接看真相源**：`outputs/memory/entries.md`（人可读、可手改）；改完让它重建视图：

```python
from memory.store import MemoryStore
print(MemoryStore().rebuild())      # 返回重放出来的条数
```

> 顺序永远是「md 先落、库后跟」。反过来做，进程在两步之间挂掉，库里会有一条 md 里没有的记忆——不可重建。

交付包里的记忆库带有 6 条示例条目（偏好 3 / 事实 1 / 决定 1 / 任务 1），会话历史为空；跑过的每一轮都会自动落盘，越积越多。

### 3.3 技能

```powershell
# 看索引与正文各占多少
Invoke-RestMethod http://127.0.0.1:8000/skills | ConvertTo-Json -Depth 4

# 本地验证：索引、触发、加载
python -m skills.test_registry
```

三个内置技能在 `skills/<name>/SKILL.md`，加一个技能只要新建目录 + 一个 `SKILL.md`，不改任何代码：

```markdown
---
name: company_compare
description: 多家公司同一指标的横向对比，输出对齐年份的表格与排序结论
when_to_use: 用户要求对比、排序、找出最高/最低，且涉及两家以上公司的同一指标
triggers: 对比,排序,谁更高,比较,横向,高还是低
version: 1
---
（正文：步骤 / 口径 / 输出格式 / 自检 / 坑）
```

- `when_to_use` 是**写给模型看的一句人话**；`triggers` 是**给规则匹配用的词**，只放用户真的会说的字眼。
- 页面上勾「命中后加载技能正文」，才会把正文拼进 system（三个技能合计约 1,500 tokens，每个 440~575）；不勾就只有 152 tokens 的索引。
- 技能正文里提到的工具必须是工具清单里真实存在的名字——技能是写给模型看的操作说明，让它调一个不存在的工具，这一步就会失败。

### 3.4 上下文策略对比（离线、不调模型）

```powershell
# 同一份录制轨迹，五种策略重放
python eval/compare_strategies.py --trace eval/traces/deep_read.json

# 换一份轨迹再看一次（模型把多次阅读放在同一轮调用里的那种）
python eval/compare_strategies.py --trace eval/traces/deep_read_parallel.json

# 换预算
python eval/compare_strategies.py --trace eval/traces/deep_read.json --budget 32000

# 摘要策略接真模型（默认用等长占位文本，不调模型）
python eval/compare_strategies.py --trace eval/traces/deep_read.json --summarizer real
```

**产物**：`eval/traces/strategy_compare_<轨迹名>.json`，字段 `peak` / `final` / `total` / `over_budget` / `compactions` / `prompts[]`（每一轮的实际输入 tokens）。

**预期输出**（`deep_read.json`，预算 64,000）：

```
策略                 峰值       末轮        累计       超预算轮数      压缩次数
----------------------------------------------------------------
none           84,505   84,505  717,339           4         0
window         43,998   16,537  443,487           0         7
truncate       43,998   16,537  443,487           0         7
summary        43,998   16,782  444,222           0         7
externalize    43,998   43,695  545,428           0         7
```

> **窗口与截断在这份轨迹上结果相同**：模型把五次阅读放在同一轮调用里，而「一次调用 + 它的结果」是不可拆的单元。
> 「只留最近 3 轮调用」等于全留，之后同样按「装得下就留」从最早开始拿。只有模型逐轮单独调用、轮数超过 3 时，两者才会拉开。

要录一份新的轨迹（需要模型）：

```powershell
python eval/record_session.py --scenario deep_read_session            # 产物在 eval/traces/ 下
python eval/record_session.py --scenario deep_read_session --turns 1  # 只跑第一轮，先看通不通
```

`--scenario` 可以指定 `eval/scenarios/*.json` 里的多轮场景；`--turns` 控制跑几轮；`--out` 指定产物路径。

### 3.5 知识层（上一讲的内容，本讲复用）

```powershell
# 索引已随包提供（data/cetc/index_qwen3，约 84 MB）；要重建：
python knowledge/index.py --corpus data/cetc --model qwen3

# 单条检索
python knowledge/retrieve.py --query "萤石网络2024年的营业收入是多少" --company 萤石网络 --year 2024 --mode vector
python knowledge/retrieve.py --query "主要会计数据" --mode hybrid --top_k 3

# 评测
python eval/rag_eval.py --mode vector --skip-generate      # 只评检索层，秒级（加载模型后）
python eval/rag_eval.py --mode vector                      # 加生成层，每题一次调用
python eval/graph_eval.py --compare-rag                    # 图题 + 检索对照
```

> 换了 embedding 模型必须重建索引：维度与相似度分布都变了，旧索引对不上。

### 3.6 自测（不联网，二十秒左右跑完）

```powershell
python -m memory.selftest             # 15 项：md 与库一致、supersede、重放还原、检索与遗忘
python -m memory.test_write           # 16 项：四道闸、JSON 围栏、提取失败不崩
python -m memory.test_read            # 15 项：偏好全带、按 token 裁、至少留一条
python -m harness.test_context        # 62 项：五种策略、压缩起点、消息序列合法、刚返回的结果不提前拿、句柄稳定、录制轨迹的形状
python -m harness.test_react          # 22 项：循环、多工具回填、坏 JSON、强制收尾、最终回答进历史、模型调用出错时已产生的消息不丢
python -m skills.test_registry        # 13 项：索引、triggers 优先、同名拒绝
python -m tools.test_memory_tools     # 14 项：不重复注入偏好、被拦不算错误、不碰真实记忆库
python -m tools.test_session_tools    # 16 项：二字组合切词、OR 匹配、打分
python -m tools.test_recall_tools     # 19 项：取回工具、清单与实现对得上、CLI 与 MCP 的工具真实存在
```

共 192 项。每个脚本最后一行是 `结果：N 通过 / M 失败`，失败会打印具体断言。

### 3.7 服务接口一览

| 方法 | 路径 | 用途 |
|---|---|---|
| GET | `/` | 演示页面 |
| GET | `/health` | 存活 + 是否精确计数 + 会话数 + 记忆条数 |
| GET | `/meta` | 7 个工具的原文与各自 token、schema 合计、技能索引 token、示例问题、默认参数（预算 / 预留 / 阈值） |
| GET | `/skills` | 技能索引 / 正文 / 每个技能的 token |
| GET | `/memory` | 记忆库（active 条目 + 写入审计 + 注入预算） |
| POST | `/memory/clear` | 清空全部记忆（md + 库 + 审计），不可撤销 |
| POST | `/memory/seed` | 播种 6 条示例条目（库非空时不重复） |
| POST | `/session` | 开会话（预算 / 策略 / 记忆 / 技能开关） |
| POST | `/session/config` | 改会话参数，**下一轮生效，不丢历史** |
| POST | `/session/close` | 结束会话：等本轮跑完、补全会话记录、（可选）提炼成长期记忆，然后清空上下文 |
| POST | `/turn` | 跑一轮，SSE 推 `prep` / `start` / `context` / `compaction` / `tool_start` / `step` / `final` / `summary`，出错推 `error`，最后推 `end` |
| POST | `/recall` | 按句柄取回外置的工具原文（句柄只在本次会话有效） |
| POST | `/flush` | 把当前会话提炼成记忆条目 |
| GET | `/sessions` | 会话列表 + 消息数 + 原文大小 |
| GET | `/sessions/{id}/messages` | 某个会话的逐条消息（含工具名与参数） |
| POST | `/sessions/search` | 按词检索历史消息（和 `session_search` 走同一套匹配） |
| POST | `/sessions/clear` | 清空会话与消息（**不动记忆条目**） |

---

## 四、作为模块调用

### 4.1 组一次上下文，看账本

```python
from harness.context import ContextManager, Turn, TokenCounter

counter = TokenCounter()                       # 传 tokenizer 就是精确计数
cm = ContextManager(budget=64_000, strategy="externalize", counter=counter,
                    results=None)              # results 不给就现建一个

turns = [Turn(role="user", content="把五家年报的管理层讨论各读一遍"),
         Turn(role="assistant", content="我来读", tool_calls=[{"id": "c1"}]),
         Turn(role="tool", content="【年报章节】…" * 500,
              kind="tool_result", tool_name="read_report_section", tool_call_id="c1")]

messages, ledger = cm.build(system="你是投研助手", tools=[], skills_index="",
                            memory_block="", history=turns)

print(cm.trigger)                             # 48,000 = (64,000 - 4,000) × 0.8
print(ledger.total, ledger.budget, ledger.compacted)
print([(b.name, b.tokens) for b in ledger.blocks])   # system / tools / skills / memory / history 五块
print(ledger.actions)                          # 拿掉几条、外置几条、省了多少
for item in cm.explain(messages):              # 逐条：角色 / token / 预览 / 句柄
    print(item["role"], item["tokens"], item.get("handle"))
```

### 4.2 写一条记忆（走四道闸）

```python
from memory.schemas import Candidate
from memory.store import MemoryStore
from memory.write import MemoryWriter

store = MemoryStore()                     # 默认 outputs/memory/
writer = MemoryWriter(store)

results = writer.write([
    Candidate(kind="preference", key="pref.unit", text="金额一律用万元",
              scope="global", source="msg:3", confidence=0.95),
])
for r in results:
    print(r.verdict, r.gate, r.reason)     # accepted / ok / ''
```

同 `key` 再写一条，旧条目会变成 `superseded` 而不是被删——「它为什么记过这个」还能回答。

### 4.3 读一次记忆

```python
from memory.read import recall
from memory.store import MemoryStore

entries, block = recall(MemoryStore(), "对比五家 2024 年营业收入，金额用万元", budget=800)
print(len(entries), [e.kind for e in entries])
print(block)
```

输出大致：

```
【长期记忆】（6 条，约 323 tokens）
- [preference] 金额一律用万元，不要用亿元（记于 2026-12-14，来源 msg:2）
…
（以上为历史记录；若与本次工具查到的结果冲突，以工具结果为准，并明确告诉用户「记忆已更正」。）
```

### 4.4 查一条旧会话

```python
from memory.store import MemoryStore

store = MemoryStore()
print(store.session_stats())                      # 刚拿到包时是 {'sessions': 0, 'messages': 0, 'chars': 0}
for h in store.search_messages("毛利率", limit=5):
    print(h["session_id"], h["role"], h["tool_name"], h["content"][:80])
```

### 4.5 加载一个技能

```python
from skills import registry

print(registry.index_block())          # 常驻的那 152 tokens
hits = registry.match("对比五家 2024 年的营业收入")   # 规则命中 → ['company_compare']
print(registry.load(hits[0]))          # 按需加载正文
```

### 4.6 取回一个句柄

```python
from harness.context import ContextManager, ResultStore, Turn
from tools import recall_tools

store = ResultStore()
recall_tools.bind_results(store)       # 服务在跑一轮之前做的就是这一步
hid = store.put("read_report_section", "【年报章节】…完整原文…")
print(recall_tools.recall_result(hid)["content"][:40])
recall_tools.unbind_results()          # 跑完解绑
```

---

## 五、调试与常见问题

**Q0：点了「写入并开新会话」为什么要等一会儿？**
服务端先等当前这一轮跑完（否则会话记录里会缺最后一轮），把这段对话补写完整；如果打开了「开新会话前提炼记忆」，
还要再调一次模型来提炼，通常十几秒到一分钟。完成后页面上的轨迹会清空，顶部出现一行提示，说明写入了多少条消息、提炼了多少条记忆。
想只换预算或策略、不结束对话，直接改顶栏的设置就行，不必点这个按钮。

**Q1：页面点了「跑一轮」没反应？**
先看浏览器控制台和 `uvicorn` 的窗口。最常见的两个原因：① 没配 `LLM_API_KEY`（页面会提示「模型没配置」）；② 上一轮还没跑完（后端返回 409，页面会显示「这个会话上一轮还没跑完」）。

**Q2：token 数和我自己算的差很多？**
看页面顶栏的计数口径。找到 `pretrain_models/Qwen3-0.6B` 时标「精确计数」，否则标「估算计数」。**不要拿估算的数去和实测对比**——`CJK_PER_TOKEN=1.39` 只是给预算水位用的。目录不在默认位置时用 `TOKENIZER_PATH` 指过去。

**Q3：整节通读一次吃掉 7k，能不能只读一段？**
用 `page_from` / `page_to` 分段读。或者先 `search_report` 定位，再只读那一节。工具描述里已经写了「能用 `search_report` 定位的，不要用它」。

**Q4：`read_report_section` 说找不到章节？**
章节名支持别名：管理层讨论 / 重要事项 / 公司治理 / 财务报告 / 股东情况。原始章节名见 `data/cetc/parsed/`。

**Q5：第一次调 `search_report` 要等很久？**
索引是**懒加载**的：服务启动不预热，第一次真调检索时才加载 embedding 与 FAISS。本机实测冷启动约 40~100 秒，之后每次检索几百毫秒。只调 `read_report_section` 不会触发。

**Q6：改了预算，曲线没变？**
曲线画的是**已经跑过的**每一轮。改预算只影响**下一轮**，`/session/config` 会返回 `"applies_to": "下一轮"`。已经跑过的 `L` 行按当时的预算显示占比，不会跟着变。

**Q7：窗口上那条「压缩起点」线是怎么来的？**
压缩起点 =（预算 − 预留 4,000）× 80%。64k 预算下是 48,000，不是 51,200——预留的 4,000 是留给模型输出的，不算输入预算。页面通过 `/meta` 拿到这两个参数，和后端用的是同一份。
起点之下留出的这段空间是给刚返回的工具结果用的：它们可以让窗口暂时高于起点，下一轮再压。

**Q8：换了策略以后，第二轮的 `L` 行里少了好多消息？**
那是压缩在起作用。点开这一行可以看到「拿掉了几条、外置了几条、省了多少」。无论哪种策略，**你的问题都会留在窗口里**，一次工具调用和它的结果也总是同进同退；
刚返回、模型还没读过的结果也不会被提前拿掉——只要总量没超过「预算 − 4,000」这个硬上限。

**Q9：外置策略下，模型读过的内容去哪了？**
最早的一部分换成了形如「[已外置 r007] …」的一行句柄（换到装得下为止，最近读过的仍是原文），原文还在进程内存里。点消息清单里的句柄可以查看；模型需要时会调 `recall_result` 把它取回窗口。**刚返回、模型还没看过的结果不会被外置**——否则模型请求了一次工具，拿回来的只是一行句柄。

**Q10：换会话后句柄取不回来？**
句柄存在 `Session.results` 里，跟着会话走。换会话就取不回来——这是刻意的，否则句柄会变成全局状态。

**Q11：清空记忆后重启，示例条目又回来了？**
不会：清空会写一个 `.cleared` 标记，重启时据此跳过自动播种。想恢复就点「播种示例条目」（它会把标记删掉）。

**Q12：`entries.md` 与库条数不一致？**
md 是真相源。跑一次 `MemoryStore().rebuild()` 让库跟着文件走。服务启动时也会打印一行提示。

**Q13：为什么 `session_search` 搜不到我刚才说的话？**
看它是「这一轮还没落盘」还是「真的没有」。工具的空结果会区分这两种情况；另外中文长句会被切成二字组合，换个说法再试。

**Q14：模型返回空正文？**
推理模型会先输出一大段思考 token，`max_tokens` 给小了就被吃光。设 `LLM_DISABLE_THINKING=1`，并把 `max_tokens` 给到 256 以上。

**Q15：有的网络里 `api.deepseek.com` 连不上？**
那不是代码问题（网络拦截）。换 `LLM_BASE_URL` 指向可达的 OpenAI 兼容网关，额外请求头用 `LLM_EXTRA_HEADERS` 传。

**Q16：`--mode cli` 为什么很慢？**
每次工具调用都起一个新进程。检索类工具要在新进程里重新加载 embedding 模型与索引（几十秒到一分多钟）；`query-graph` 与 `read-section` 读本地文件，很快。这是「工具放在别的进程里」固有的开销，可以和 `function_call` 模式对比。

**Q17：`python -m harness.test_react` 报 `AttributeError: 'Trajectory' object has no attribute 'context_rounds'`？**
`common/trajectory.py` 被旧版本覆盖了。本讲的 `Trajectory` 必须带 `ledger` / `context_rounds` / `raw_turns` 三个字段，从交付包重新取这一份。

**Q18：端口被占？**
```powershell
Get-NetTCPConnection -LocalPort 8000 -State Listen | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }
```
然后再起。别用 `$pid` 当变量名（PowerShell 保留）。

---

## 六、目录速查

| 想看什么 | 去哪 |
|---|---|
| 窗口怎么组装的 | `harness/context.py` |
| 记忆条目存在哪 | `outputs/memory/entries.md`（真相源）、`memory.db`（视图） |
| 写入为什么被拒 | `outputs/memory/audit.jsonl` |
| 技能长什么样 | `skills/*/SKILL.md` |
| 工具描述原文与 token | 页面「工具」抽屉，或 `GET /meta` |
| 会话历史 | 页面「会话」抽屉，或 `GET /sessions` |
| 五策略对比的原始数据 | `eval/traces/strategy_compare_deep_read.json` |
| 压缩规则的三条底线 | `harness/context.py` 里 `_compact` 上方的说明 |
| 精排为什么没生效 | `knowledge/retrieve.py` 开头关于 `RERANK_MODEL_NAME` 的说明 |

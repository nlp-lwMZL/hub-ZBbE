# ARCHITECTURE — LangGraph 投研小组技术方案

## 1. 项目定位

一个独立的小项目，只演示一件事：**用 LangGraph 搭一个多智能体（multi-agent）投研小组**。
六个节点共用一份状态，谁读完谁接着跑由图上的边决定；撰稿不通过审查会退回重写，退回次数有上限。
问题可以任意输入，小组只回答演示材料覆盖得了的问题，覆盖不到就拒答并说明原因。
配一个单文件网页，离线不用 API Key 就能跑，也可以切到真模型。

为什么不放进投研工作台：

| 理由 | 说明 |
|---|---|
| 依赖少 | 工作台要 Neo4j、本地 embedding、PDF 解析；这里只要 Python + openai + langgraph |
| 启动快 | 工作台向量检索冷启动 20 秒以上；这里切片检索首次调用约 40 ms、热调用中位数 1 ms |
| 课堂稳 | 离线模式不依赖外网、结果完全确定；真模型模式用来演示「任意问题」 |

### 核心方案对比

| 环节 | 选型 | 备选 | 为什么这么选 |
|---|---|---|---|
| 流程编排 | LangGraph `StateGraph` | 手写调度循环 | 状态合并、并行汇合、条件边、`MemorySaver` 检查点都是框架现成的能力 |
| 数字来源 | 行项目菜单 + 代码精确取数 + 计算器 | 让模型自己写数字 | 模型只能从菜单里挑行项目名，数值由代码从切片里取、派生值由计算器算 |
| 检索 | 纯 Python 四步关键词排序 | FAISS + 本地 embedding | 不用装 torch、不用加载向量模型，结果可复现 |
| 语料 | 从投研工作台解析产物切出 4 份年报的相关章节 | 合成数据 | 真数据，文件头保留巨潮原始 PDF 的 `source_url` |
| 审查 | 规则核对（4 条） | 模型自审（LLM-as-Judge） | 规则零成本、可复现；模型审查适合做对照实验 |
| 拒答 | 规划标范围 + 分析取菜单 + 撰稿输出拒答 + 审查核对 | 只靠在提示词里叮嘱 | 判据写在代码里，学生能指着代码说出「为什么拒答」 |
| 页面与服务 | 标准库 `http.server` + 单文件 `index.html` | FastAPI + 前端框架 | 不用额外装 Web 框架，一条命令启动 |

## 2. 整体流水线

```
一次性准备（产物已随项目提供）：
投研工作台 data/cetc/parsed ──data/build_slice.py──▶ data/corpus/*.json（4 份，571 块）
投研工作台 data/cetc/graph  ──复制───────────────▶ data/graph/{nodes,edges}.jsonl

运行时：
                         ┌─ tools/report_tools.py（search_report）── common/corpus.py（关键词检索）
                         │
multi_agent/graph.py ────┤
  六个节点读/写 state ────┼─ multi_agent/nodes.py 内部调用 common/corpus.py（lookup_item 精确取数）
                         │       └─ tools/calc_tool.py（calculate 安全计算派生值）
                         └─ tools/graph_tools.py（query_graph）─── common/corpus.py（图谱一跳查询）

对外两种用法：
  命令行：python multi_agent/run_team.py [--live] [--question "..."] [--json]
  页面：  python serve.py ──▶ /team/（multi_agent/page/index.html）── fetch ──▶ /api/team/run
```

## 3. 各环节设计与代码对应

### 3.1 共享状态（`multi_agent/state.py`）

`TeamState` 是 `TypedDict`。节点返回一个普通 `dict`，只写自己要改的字段，LangGraph 负责合并。

| 字段 | 初始值 | 谁写 | 合并方式 | 内容 |
|---|---|---|---|---|
| `question` | 入口传入 | 入口 | 覆盖 | 用户问题原文 |
| `scope` | `{}` | `planner` | 覆盖 | `{"companies": [...], "years": [...], "unsupported": [...]}` |
| `plan` | `[]` | `planner` | 覆盖 | 子问题列表（0–3 个） |
| `evidence` | `[]` | 两路检索 + 分析 | **`Annotated[list, operator.add]`（拼接）** | 每条证据是 `{source, company, year, page, section, text}` |
| `analysis` | `{}` | `analyst` | 覆盖 | `{"items": [...], "how": "...", "missing": [...]}`（范围不符时无 `missing` 键） |
| `numbers` | `{"items": [], "calcs": []}` | `analyst` | 覆盖 | `items` 是取到的年报行项目，`calcs` 是算出的派生值 |
| `draft` | `""` | `writer` | 覆盖 | 最终稿或「无法回答：…」 |
| `review` | `{}` | `reviewer` | 覆盖 | `{"passed": bool, "issues": [...]}` |
| `loop_count` | `0` | `reviewer` | 覆盖 | **累计退回次数**（通过不加，退回加 1） |
| `log` | `[]` | 每个节点 | **`Annotated[list, operator.add]`（拼接）** | 每步给人看的一两句话 |

`evidence` 和 `log` 必须加 `operator.add`：两路检索在同一并行层各写各的，默认「后者覆盖前者」会让后完成的一路把先完成的一路整个抹掉。

### 3.2 图结构（`multi_agent/graph.py`）

```
START → planner → ┌ retriever_rag ┐ → analyst → writer → reviewer ─通过/达上限→ END
                  └ retriever_kg  ┘              ↑          │
                                      writer ←──┴──────────┘（条件边退回）
```

边（`build_graph` 里）：

- `START → planner`；
- `planner → retriever_rag` 与 `planner → retriever_kg`（**无条件静态边**：规划后两路一定都会跑）；
- `retriever_rag → analyst` 与 `retriever_kg → analyst`：分析节点有两条入边，框架等两路都完成才跑它；
- `analyst → writer → reviewer`；
- `reviewer` 后的条件边 `add_conditional_edges("reviewer", route_after_review, {"end": END, "writer": "writer"})`：
  `route_after_review` 在 `review.passed` 为真**或** `loop_count >= MAX_LOOPS`（`MAX_LOOPS = 2`）时返回 `"end"`，否则返回 `"writer"`。

由此推出**步数与稿数的公式**（实测一致）：

- 没退回（第 1 稿就通过，或拒答稿通过）：`updates` = 4（规划+两路检索+分析）+ 2（撰稿+审查）= **6 步**，`loop_count` = 0；
- 退回 1 次：8 步，`loop_count` = 1；
- 最多退回 2 次（最多写 3 稿）：**10 步**封顶，`loop_count` = 2，最后一稿审查可能仍未通过。

检查点与流式：

- `g.compile(checkpointer=MemorySaver())`：每个节点执行后存一份快照。`get_state(config).values` 取当前状态，`get_state_history(config)` 取历史快照（含初始输入快照，比执行步数多 1）。
- `run_team()` 每次调用**新建一张图**（含新的 `MemorySaver`），`thread_id` 固定 `"demo-1"`，因此不同次运行互不串状态；想跨多次 `invoke` 复用状态，要自己复用同一个 `graph` 对象（见 `USAGE_GUIDE.md` 3.1）。
- `stream(inputs, config, stream_mode="updates")` 按节点产出的增量逐条收集为 `record["updates"]`（每项含 `node`、`delta`、当时的完整 `state`），`record["final"]` 是最后的状态。两路检索是并行分支，节点被收集/打印到的先后顺序以及 `evidence` 列表里两路条目的先后都可能随完成顺序互换——所以**两次独立运行的 `team_run.json` 字节不一定相同（哈希不同）**，但各来源证据计数、取数结果和最终离线稿是一致的（本切片实测并行顺序多次都是 `retriever_kg` 先完成）。

`GRAPH_SPEC` 是给页面画 SVG 图用的节点/边说明字典，与 `add_node` 的名字一一对应。

### 3.3 六个节点（`multi_agent/nodes.py`）

模块顶部常量：`MAX_LOOPS = 2`、`MAX_ITEMS = 5`（一次最多挑 5 个行项目）、`MAX_EVIDENCE = 12`（每路检索最多留 12 条证据）。

| 节点 | 离线（`offline=True`） | 真模型（`offline=False`） | 写回状态的字段 |
|---|---|---|---|
| `planner`（工厂 `make_planner`） | `_detect_scope` + `_heuristic_plan` | 模型拆子问题并给公司/年份（`PLAN_PROMPT`），再与 `_detect_scope` 合并 | `scope`、`plan`、`log` |
| `retriever_rag` | 同左（纯代码） | 同左（纯代码） | `evidence`、`log` |
| `retriever_kg` | 同左（纯代码） | 同左（纯代码） | `evidence`、`log` |
| `analyst`（工厂 `make_analyst`） | 按 `ITEM_KEYWORDS` 关键词挑行项目 | 模型按 `ITEMS_PROMPT` 从菜单挑行项目 | `analysis`、`numbers`、`evidence`（无新增证据时不写此键）、`log` |
| `writer`（工厂 `make_writer`） | 命中拒答规则→固定拒答文本；否则 `_offline_draft` 套模板 | 先判 `_refusal_reason`（不调模型）；正常时模型按 `WRITER_PROMPT` 写 | `draft`、`log` |
| `reviewer` | 4 条规则核对 | 同左（纯代码） | `review`、`loop_count`、`log` |

#### （1）规划：`scope` 与「覆盖不到」的判据

`_detect_scope(question)` 先用确定性规则认公司与年份：

- 公司：`corpus.detect_companies` 认公司全名（太极股份、海康威视）、股票代码（002368、002415）、前两字简称（太极、海康）；都没提到时默认两家全要。
- 年份：`detect_years` 只保留语料里的四位年份（2023、2024）；都没提到时用最新一年（2024）。
- `unsupported`（材料覆盖不到的原因列表）四类：
  1. 问句里出现 `20\d{2}` 年份但不在语料里 → `"2025 年"`；
  2. 问句里出现六位连续数字但不在股票代码里 → `"600519（材料里没有）"`；
  3. 没认出公司、且不含泛指词（`公司、两家、各自、它们、双方、哪家`）→ `"问题没有点名材料里的公司"`；
  4. 含前瞻性词 `FORWARD_WORDS`（`预计、预测、明年、未来、将会、有望`）→ `"前瞻性判断（材料只有历史数据）"`。

真模型模式下 `_merge_scope` 再叠加模型给的范围：模型点名的公司若对不上语料（全名、代码、前缀匹配，如「太极」对「太极股份」），追加到 `unsupported` 并显示 `"{名称}（材料里没有）"`；模型给的年份不在语料里也追加。

`plan`：真模型用模型给的 `subquestions`（最多 3 条），为空或解析失败时用启发式 `_heuristic_plan`；启发式按关键词挑出的行项目生成最多 2 个「各自的 X 是多少？」，若 `_wants_relation` 为真再加一个关系子问题（`_wants_relation`：问题含 `RELATION_HINTS`（关系/控股/实际控制/集团/背景/母公司/股东/谁控制），或范围内公司数 > 1 且含 `COMPARE_HINTS`（对比/比较/相比/哪家/谁））。菜单一个行项目都没命中时 `plan` 可以是 `[]`（此时年报检索拿到 0 条）。

#### （2）两路检索：只把「结论 + 出处」写进状态

- `retriever_rag`：对 `plan` 里每个子问题 × 范围内每家公司 × 每个年份调 `report_tools.search_report(..., top_k=3)`，每次最多看前 2 个命中块。用 `_best_line` 从块里挑一行：词组（长度 ≥ 2 的双字/英文数字串）命中少于 2 个、或覆盖率低于 30% 的直接丢弃；留下的行截到 90 字。按 `(company, year, page, text)` 去重，最多保留 `MAX_EVIDENCE = 12` 条。`source` 记为 `"rag"`。
- `retriever_kg`：把 `scope["companies"]` 拼到问句后面（问题只说「两家公司」时也能认出图谱实体），对每个 `scope` 年份调 `graph_tools.query_graph`（只走一跳），按 `(src, rel, dst, year)` 去重，最多保留 12 条。`source` 记为 `"graph"`，`text` 形如 `"中国电科 -[ULTIMATE_CONTROL]-> 太极股份；证据：…"`。
- 两路检索**不检查 `unsupported`**：因为 `planner → 两路检索` 是静态边，范围不符时两路仍会跑，由后面的分析和撰稿节点在内部短路——这样图拓扑保持「六节点、一条退回边」不变，适合课堂讲解。

#### （3）分析：菜单、精确取数、派生值

`LINE_ITEMS`（`common/corpus.py`）是 11 项全局菜单（显示名 → 年报标签），`ITEM_KEYWORDS`（`nodes.py`）是离线挑项用的 `(命中词, 排除词)` 表：

| 显示名 | 年报标签 | 离线关键词（排除词） |
|---|---|---|
| 营业收入 | 营业收入（元） | 营业收入 / 营收 / 收入 |
| 归母净利润 | 归属于上市公司股东的净利润（元） | 净利润 / 盈利 |
| 扣非归母净利润 | 归属于上市公司股东的扣除非经常性损益的净利润（元） | 扣非 |
| 总资产 | 总资产（元） | 总资产 / 资产规模 |
| 归母净资产 | 归属于上市公司股东的净资产（元） | 净资产（排除「净资产收益率」） |
| 经营活动现金流净额 | 经营活动产生的现金流量净额（元） | 现金流 / 经营活动 |
| 研发投入金额 | 研发投入金额（元） | 研发投入 / 研发 |
| 研发投入占营业收入比例 | 研发投入占营业收入比例 | 研发 / 占比 / 比例 |
| 研发投入资本化金额 | 研发投入资本化的金额（元） | 资本化 |
| 基本每股收益 | 基本每股收益（元/股） | 每股收益 / EPS |
| 加权平均净资产收益率 | 加权平均净资产收益率 | 净资产收益率 / ROE |

挑项细节：

- 给模型看的菜单 `_menu(scope)` 是**范围内各公司、各年份可取行项目的并集**（按 `LINE_ITEMS` 顺序排列）。
- 真模型返回 `{"items": [...]}` 时，只接受菜单里有的名字（模型给的是年报标签原文也能通过 `by_label` 映射回来），去重并截到 `MAX_ITEMS = 5`。**模型返回空列表 `[]` 是合法答案，不会退回关键词兜底**；只有 JSON 解析失败或 `items` 不是列表时才退回关键词。
- 精确取数 `corpus.lookup_item(company, year, name)` 按页码顺序找标签**第一次出现**的块，取标签后的第一个数字。两处规则（`common/corpus.py`）：
  - 标签每个字之间允许空白（`\s*`）——容忍 PDF 把标签拆成「归属于上市公 司股东的净利 润（元）」；
  - 数字取标签后 120 字符内的值：前段 `(-?[\d,]+%?)` 与后段 `(\d*\.\d+%?)` 之间允许空白/竖线；**只当结果里含小数点或 `%` 才接受**（避免把「2024 年」这种整数年份当成数值）。前段没小数点、后段以小数点开头时会拼起来（容忍 `9,194,617,31 8.65`）。
- 每个取到的数字写进 `numbers["items"]`：`{company, year, name, label, value, unit, page}`（`unit` 由标签括号决定：`元` / `元/股` / `%` 数值自带百分号时 `unit` 为空），同时作为 `source="lookup"` 证据追加到 `evidence`（`text` 为 `"{label}：{value}"`）。
- 取不到的组合（菜单里的名字在该 `company/year` 没找到）写进 `analysis["missing"]`，不伪造值。
- 派生值 `_derived` 全部调用 `calc_tool.calculate`（算失败的表达式跳过），写进 `numbers["calcs"]`：`{desc, expr, value（保留两位小数的字符串）, unit, sources}`：
  1. **同公司同年比率**（`RATIOS` 三组）：研发投入金额/营业收入、归母净利润/营业收入、研发投入资本化金额/研发投入金额，乘 100 得 `%`；
  2. **两家公司同年比较**：比例类算差值（单位「个百分点」），金额类算倍数（「倍」，任一方为 0 时不算倍数）；
  3. **同公司跨年变化**：比例类算两年差值（「个百分点」），金额类算同比增减 `%`（任一年值 ≤ 0 时不算同比）。`scope["years"]` 保持升序，用首末两年计算。

#### （4）撰稿与拒答：判在 `writer` 开头，拒答稿照常过 `reviewer`

`_refusal_reason(state)` 两条规则按顺序判：

1. `scope["unsupported"]` 非空 → `"无法回答：演示材料只有 太极股份、海康威视 的 2023、2024 年年报，覆盖不到：{原因}。"`
2. `numbers["items"]` 为空（菜单没挑到项，或挑到的项在语料里全没取到）→ `"无法回答：材料里没有能回答这个问题的行项目（能取的只有：{菜单}）。"`

命中任意一条时，`writer` **不调模型、不走模板**，直接返回 `{"draft": 该文本, "log": ["撰稿：材料答不了这个问题，按规则拒答"]}`，随后照常进入 `reviewer`。

正常撰稿：

- 离线 `_offline_draft`：第 1 稿（`loop_count == 0`）**故意注入两类错误**演示退回——第一条行项目结论故意删掉出处，再加一行编造的「毛利率为 30.00%（两家公司时加 与 25.00%）」且不带出处；第 2 稿（`loop_count > 0`）去掉编造内容、补齐出处，按 `_wants_relation` 决定是否加「关系」行，并附上全部 `calcs` 与「缺口」行。
- 真模型 `_model_draft`：把全部 `evidence`、取到的 `numbers.items`、算出的 `calcs`（含算式 `expr`）、`missing`（提示「如实说明，不要补数字」）以及上一稿 `review.issues` 一起放进 user 消息，交给模型写。撰稿模型本身遇到材料答不了的问题时也被提示只输出 `无法回答：<原因>`（该文本同样会经过 `reviewer`）。

#### （5）审查：四条规则，全部确定性

`reviewer`（规则实现在 `nodes.py`）：

1. **数值核对**：正则 `_NUMBER = re.compile(r"-?\d[\d,]*\.\d+%?")` 匹配稿子里所有带小数的数（金额、EPS `1.297`、百分比 `30.00%`、负数 `-207,207,629.40`），必须都能在 `known` 里找到。`known` 由 `evidence` 各条 `text`、`numbers.items` 的 `value`、`numbers.calcs` 的 `value`（单位是 `%` 时补上 `%`）用同一正则提取。整数（如年份 `2024`）不在核对正则内，避免把出处里的年份误判为编造数字。
2. **出处核对**：每一行以 `- ` 开头的结论都必须含「来源」二字。
3. **公司覆盖核对**：仅当稿子不是以「无法回答」开头（去首尾空白后）时，检查 `scope.companies` 中**已在 `numbers.items` 里取到数字的公司**是否在稿子里被提到。
4. **前瞻性词核对**：稿子不能含 `FORWARD_WORDS`（拒答稿的固定话术不含这些词，所以拒答稿能正常通过）。

通过则 `loop_count` 不变，`issues` 为空；不通过则 `loop_count + 1`，`route_after_review` 决定退回或结束。

### 3.4 工具层（`tools/`）

三个函数共用 `tools/base.py` 的返回结构：`{ok: bool, content: str, error_type: str | None, latency_ms: int}`（成功时 `extra` 里的 `data` 等字段也带上）。

| 函数（文件） | 作用 | 边界 |
|---|---|---|
| `search_report`（`report_tools.py`） | 关键词检索，返回带 `company/year/page/section/literal/score/text` 的 `data` 列表 | `top_k` 截在 1–10；单条 `text` 截到 400 字符；无命中时 `ok=True`、`data=[]`、`content` 提示「查不到…请如实说明」 |
| `query_graph`（`graph_tools.py`） | 一跳控股/关联关系查询，`data` 为匹配边列表 | 只认图谱节点的 `name` 与 `aliases`；`year` 非空时过滤掉年份标注不符的边；`page=0` 在 `content` 里写作「页码未定位」 |
| `calculate`（`calc_tool.py`） | `ast` 白名单四则/乘方/取余运算 | 只允许数字常量与 `+ - * / // % **` 及一元正负号；除零或非法表达式返回 `ok=False`，不抛异常 |

注意：节点里只有「年报检索」「图谱检索」两路是通过 `tools/` 的两个检索函数调用的；分析师精确取数直接调 `common.corpus.lookup_item`，算派生值调 `tools/calc_tool.calculate`。

### 3.5 演示语料、检索与图谱（`common/corpus.py`、`data/`）

`data/corpus/` 由一次性脚本 `data/build_slice.py` 从投研工作台 `data/cetc/parsed` 切出：
保留章节路径含「主要会计数据、主要财务指标、主营业务分析、研发投入、关联交易、关联方、控股股东、实际控制人」的块，或正文含「营业收入（元）、研发投入金额、研发投入占营业收入比例」的块。

| 文件（`data/corpus/`） | 原解析块数 | 保留块数 | 正文字符数 | 文件字节数 |
|---|---:|---:|---:|---:|
| 002368_2023_太极股份.json | 1,327 | 113 | 60,340 | 152,471 |
| 002368_2024_太极股份.json | 1,273 | 89 | 53,690 | 132,877 |
| 002415_2023_海康威视.json | 2,116 | 177 | 47,961 | 128,185 |
| 002415_2024_海康威视.json | 2,023 | 192 | 51,775 | 145,577 |
| 合计 | 6,739 | 571 | 213,766 | 559,110（546.0 KB） |

每份文件带 `meta`（公司、代码、年份、`source_url` 等），块保留 `block_type/content/page_num/section_path`。
`data/graph/` 是 `nodes.jsonl`（26 个节点）与 `edges.jsonl`（110 条边，其中 **58 条 `page` 为 0**）。

检索四步排序（`corpus.search`）：① 原样命中（问句整串在块里）优先；② 覆盖率（查询切出的词组有多少在块里出现）；③ 稀有度（命中词组的 idf 加权和）；④ 同分短的块优先。切词 `tokenize` 把英文数字连续串（含点号）作为 token、中文取单字和相邻双字（bigram），不装分词库。

`available_items(company, year)` 用 `lru_cache(maxsize=32)` 缓存（`corpus.load_corpus`、`load_graph` 也有缓存）：
本切片各「公司 × 年份」实际可取的行项目数为：

| 公司 | 年份 | 可取数 | 取不到的项 |
|---|---|---:|---|
| 太极股份 | 2023 | 7 / 11 | 归母净利润、扣非归母净利润、归母净资产、经营活动现金流净额 |
| 太极股份 | 2024 | 10 / 11 | 加权平均净资产收益率 |
| 海康威视 | 2023 | 11 / 11 | — |
| 海康威视 | 2024 | 11 / 11 | — |

### 3.6 模型客户端（`common/llm_client.py`）

只用 `openai.OpenAI` 的 `chat.completions.create`（标准 OpenAI 兼容）：

- API Key：`os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")`（**`LLM_API_KEY` 优先**，都没设抛 `LLMConfigError`）；
- `LLM_BASE_URL`（默认 `https://api.deepseek.com`）、`LLM_MODEL`（默认 `deepseek-v4-flash`）；
- `LLM_EXTRA_HEADERS`：非空时解析为 JSON 对象作为 `default_headers`（非法 JSON 抛 `LLMConfigError`）；
- `LLM_DISABLE_THINKING`：值为 `1/true/yes/on`（不区分大小写）时传 `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`（模型服务是否支持该参数由服务端决定）；
- `chat(messages, tools=None, temperature=0.0, timeout=None)` 返回 `(message, {"prompt": int, "completion": int})`；`temperature` 默认 0。`client` 用 `@lru_cache(maxsize=1)` 缓存，环境变量修改后需重启进程才生效。
- 本项目的 `planner / 挑行项目 / 撰稿` 三处调用都没传 `tools` 和 `timeout`，也未把 `usage` 写进图状态（只做 API 请求时由 `llm_client` 内部读出来返回给调用方）。

### 3.7 页面服务（`serve.py`）与单文件页面（`multi_agent/page/index.html`）

服务只用标准库 `ThreadingHTTPServer`，**只监听 `127.0.0.1`**（默认端口 `8000`，`--port` 可改）。接口：

| 方法 | 路径 | 返回 | 说明 |
|---|---|---|---|
| GET | `/` | 302 → `/team/` | 根路径跳转 |
| GET | `/team/`、`/team/index.html` | HTML | 路径越界或文件不存在返回 404 |
| GET | `/api/health` | `{"ok": true}` | 健康检查 |
| GET | `/api/samples` | `{"samples": SAMPLE_QUESTIONS}` | 从 `run_team` 读示例；不 import LangGraph |
| POST | `/api/team/run` | 完整 `record` JSON | `body` 为 `{"live": false, "question": "..."}` |

`POST /api/team/run` 的边界行为（均已实测）：

- 非法 JSON、或 JSON 顶层不是对象（数字/数组/字符串）→ 400；`question` 键存在但为空白字符串 → 400；
- **不写 `question` 键**（如 `body` 为 `{}`）时才用默认题 `DEFAULT_QUESTION`；写了 `question` 但值为空串或纯空格会触发 400（`serve.py` 先判 `"question" in body` 并检查非空白，`run_team` 里另有空串落回默认题的兜底）。
- 运行或模型异常 → 502 `{"error": "<异常类名>: ..."}`，其中 URL 用正则 `https?://\S+` 抹成 `<地址已隐去>`，总长截到 240 字符。

模块加载时机：`serve.py` 启动时不 import `run_team` 也不 import `langgraph`；第一次 `/api/samples` 只 import `run_team`（含示例问题，毫秒级，实测约 0.4 秒）；第一次 `/api/team/run` 才在 `run_team()` 内部 import `multi_agent.graph`（加载 `langgraph`）。改 Python 代码后需重启 `serve.py` 进程才生效（HTML 每次请求现读磁盘，不用重启）。

页面行为（单文件，无外部 CDN）：

- 打开自动请求 `/api/samples` 渲染 7 个示例按钮（`expect === "refuse"` 的 3 个画虚线红字框），把第 1 题填入文本框并自动运行一次（离线模式）。
- 每次运行 `POST /api/team/run`；结果回放按每步 **650 ms** 间隔点亮节点与状态，支持「立即显示全部」和系统「减少动态效果」（`prefers-reduced-motion: reduce` 时直接显示最终态）。
- 图上节点徽章数字取自 `order[node.id]`（**该节点最后一次执行的序号**，所以退回时撰稿显示 7、审查显示 8）；右下角账本依次展示「范围、计划、证据（每路前 3 条）、数字（取数+派生表）、稿子、审查」；无页码证据显示「页码未定位」。
- 运行记录统一写盘到 `outputs/logs/team_run.json`（每次运行覆盖），单人课堂演示够用，多人并发请求时该文件会被后一次运行覆盖（接口返回值互不影响，各在内存里生成）。

## 4. 实验结果（均在正式课目录的 `code/` 实测，2026-12-23）

### 4.1 离线默认题

运行 `python multi_agent/run_team.py`：

| 指标 | 实测值 |
|---|---:|
| 节点执行次数（`updates` 长度） | 8（退回 1 次） |
| 证据总数 | 20（年报 `rag` 5、图谱 `graph` 9、取数 `lookup` 6） |
| 取到的数字 `numbers.items` | 6 |
| 派生值 `numbers.calcs` | 5 |
| `loop_count` | 1 |
| 最终审查 | `passed=True` |

第 1 稿被退回的 4 条 `issues` 原文（新数值正则）：

```
数字 30.00% 在证据里找不到
数字 25.00% 在证据里找不到
这条结论没有出处：- 营业收入：太极股份 2024 年 7,836…
这条结论没有出处：- 补充结论：太极股份、海康威视的毛利率为30.…
```

6 个取自年报的数字与页码：

| 公司 | 营业收入（元） | 研发投入金额（元） | 研发投入占营业收入比例 |
|---|---:|---:|---:|
| 太极股份 | 7,836,223,365.82（年报第 7 页） | 590,390,855.68（年报第 21 页） | 7.53%（年报第 21 页） |
| 海康威视 | 92,495,525,118.30（年报第 9 页） | 11,864,013,392.27（年报第 94 页） | 12.83%（年报第 94 页） |

5 个派生值：研发投入占比（计算）7.53% / 12.83%（与披露值一致，交叉验证通过）、营业收入倍数 11.80 倍、研发投入金额倍数 20.10 倍、研发投入占比差值 5.30 个百分点。

### 4.2 七个示例问题：离线 vs 真模型对照

离线结果（关键词挑项 + 模板撰稿，完全确定）：

| 示例（`label`） | 预期 | 离线 `updates` | 离线证据（年报+图谱+取数） | 离线数字/派生 | 离线退回 | 离线最终输出要点 |
|---|---|---:|---|---|---:|---|
| 营收与研发占比 | 答 | 8 | 5+9+6 = 20 | 6 / 5 | 1 | 第 2 稿通过 |
| 跨年研发投入 | 答 | 8 | 12+12+8 = 32 | 8 / 8 | 1 | 算出同比：太极 -18.72%、海康 +4.13% |
| 单家资产与每股收益 | 答 | 8 | 0+7+3 = 10 | 3 / 0 | 1 | 3 项数值均带年报第 9 页 |
| 研发资本化 | 答 | 8 | 6+9+6 = 21 | 6 / 4 | 1 | 资本化率：太极 38.90%、海康 0.00% |
| 应拒答：2025 年 | 拒 | 6 | 1+2+0 = 3 | 0 / 0 | 0 | 覆盖不到：2025 年 |
| 应拒答：预测明年 | 拒 | 6 | 2+9+0 = 11 | 0 / 0 | 0 | 覆盖不到：前瞻性判断 |
| 应拒答：市盈率 | 拒 | 6 | 0+7+0 = 7 | 0 / 0 | 0 | 材料里没有能回答的行项目 |

真模型实测（官方 DeepSeek 端点，模型 `deepseek-v4-flash`，未设 `LLM_EXTRA_HEADERS` 与 `LLM_DISABLE_THINKING`；进程内包裹 `llm_client.chat` 统计调用次数与 token）：

| 示例 | 耗时（秒） | 模型调用次数 | prompt / completion / 总 token | `updates` | 模型挑到的行项目 | 数字/派生 | 结果 |
|---|---:|---:|---|---:|---|---|---|
| 营收与研发占比 | 13.39 | 3 | 1361 / 673 / 2034 | 6 | 营业收入、研发投入占营业收入比例 | 4 / 2 | 第 1 稿通过 |
| 跨年研发投入 | 4.92 | 3 | 1672 / 867 / 2539 | 6 | 研发投入金额 | 4 / 4 | 第 1 稿通过 |
| 单家资产与每股收益 | 2.86 | 3 | 1230 / 323 / 1553 | 6 | 总资产、归母净资产、基本每股收益 | 3 / 0 | 第 1 稿通过 |
| 研发资本化 | 7.06 | 3 | 1374 / 735 / 2109 | 6 | 研发投入资本化金额、研发投入金额 | 4 / 3 | 第 1 稿通过 |
| 应拒答：2025 年 | 2.46 | 1 | 159 / 210 / 369 | 6 | （未进入挑项） | 0 / 0 | 拒答 |
| 应拒答：预测明年 | 5.67 | 1 | 157 / 676 / 833 | 6 | （未进入挑项） | 0 / 0 | 拒答 |
| 应拒答：市盈率 | 3.31 | 2 | 319 / 565 / 884 | 6 | `[]`（模型返回空清单） | 0 / 0 | 拒答 |

模型调用次数规律（实测与代码分支完全一致）：

- 正常作答：规划 1 次 + 挑行项目 1 次 + 撰稿 1 次 = **3 次**（若被退回，每多写一稿多 1 次）；
- 规划判出 `unsupported` 的拒答：只有规划 **1 次**模型调用（分析跳过挑项，撰稿拒答不调模型）；
- 菜单没项的拒答：规划 1 次 + 挑行项目 1 次 = **2 次**模型调用。

补充两次真模型抽查：

- 手写「太极股份 2024 年的经营活动现金流净额是多少？是正是负？」→ 模型挑「经营活动现金流净额」，输出 `-207,207,629.40 元，为负值（来源：太极股份 2024 年报第7页）`，负号被新数值正则核对通过。
- 模型挑项可能少于离线：如「跨年研发投入」模型只挑了「研发投入金额」（4 个数字、4 个同比派生值），没挑占比——回答已能覆盖问题，但与离线挑 2 项的结果不同。

### 4.3 正式课目录里的服务验证（HTTP + 浏览器）

启动方式：在正式课 `code/` 下运行 `python serve.py --port 8010`（环境变量 `LLM_API_KEY` 取官方 DeepSeek Key，其余 `LLM_*` 不设，用默认官方地址与模型）。

| 验证项 | 实测结果 |
|---|---|
| `GET /api/health` | 200 `{"ok": true}` |
| `GET /` | 302 跳转 `/team/` |
| `GET /team/` | 200，返回 18,700 字节的单文件 HTML |
| `GET /api/samples` | 200，7 条示例（4 答 3 拒） |
| 非法路径 `/hooks/`、`/api/nope`、路径穿越 `/team/../../serve.py` 与编码穿越 | 全部 404 |
| 非法请求体：非 JSON、数字 `123`、数组 `[1,2]`、字符串 `"hi"` | 全部 400 JSON 报错 |
| `question` 为空串或纯空格 | 400 `{"error": "问题不能为空"}`；`body={}`（无 `question` 键）跑默认题 |
| `POST /api/team/run`（`live=false`） | 7 个示例 + 1 个任意问题全部 200，结果与离线表一致 |
| `POST /api/team/run`（`live=true`） | 7 个示例 + 1 个负数现金流问题全部 200：4 个能答的均正常作答、3 个应拒答的全部拒答，单题 HTTP 往返 1.34–7.66 秒 |
| Playwright 浏览器端到端（桌面 1280×900 与手机 390×844） | 自动离线运行时间线 8 项、退回 1 次；点拒答按钮出拒答文本；切真模型手写负数现金流题出 `-207,207,629.40`；真模型拒答题正常拒答；**控制台零报错** |

## 5. Bad Case 分析（都对照真实语料核过原因）

| 问题 | 具体表现 | 根因 | 当前处理与建议 |
|---|---|---|---|
| 太极股份 2023 的 4 个行项目取不到 | 归母净利润、扣非归母净利润、归母净资产、经营活动现金流净额不在该年菜单里 | PDF 解析把数值小数点与后半截拆开（年报第 7 页文本为 `375,240,784. 377,661,062.39`），把标签拆进多个跨列单元格（如 `经营活动产生 ... 数值 ... 的现金流`），标签连续匹配不上或数字不含小数点被拒 | `available_items` 按公司-年份分别计算；问到就在稿子里写「缺口」，不补数 |
| 太极股份 2024 的加权平均净资产收益率取不到 | 年报第 7 页文本为 `加权平均净资产收益 | | 3.66% ... | 率`，「率」排在数值单元格之后 | 标签字符在块文本里的顺序被版面拆散 | 已知缺口；要支持需引入按单元格重组的表格解析（工作台那套更重） |
| 随意加宽泛标签会取错行 | 实测把标签设成「净利润」时，在年报第 8 页分季度表取到 `27,435,216.55`（2023 一季度数）；「营业总收入」在海康取到 `893.40`（年报第 90 页以亿元为单位的表） | `lookup_item` 是「页码升序、标签首次出现、取后第一个小数」的启发式，不判断表的单位和行列结构 | 现有 11 项标签都人工核对过年报页码与数值；自行加标签时务必核对页码（见 `USAGE_GUIDE.md` 3.5） |
| 口径混淆：费用表「研发费用」≠「研发投入金额」 | 太极股份 2024 费用表「研发费用」为 356,130,230.37 元（年报第 18 页，费用化口径），「研发投入金额」为 590,390,855.68 元（年报第 21 页，含资本化） | 两个标签含义接近但会计口径不同；若模型把「研发费用」映射成标签字符串靠近别的项，可能取错 | 菜单里统一用「研发投入金额」对应标签 `研发投入金额（元）`；挑项提示词要求从菜单原样选名 |
| 菜单是范围并集，个别公司-年份缺项 | 跨年问研发占比时，太极 2024 可取、部分指标别的年份缺，会有「缺口」行 | 菜单取各年公司可取项的并集，不是交集 | 缺项如实写「缺口」、不补数；审查只要求有数字的公司被提到 |
| 检索片段偏少或命中表头流水 | 默认题年报只留 5 条，单家资产题年报留 0 条 | `_best_line` 要求 ≥2 个词组且覆盖 ≥30%；表头流水被切词后常是整串大词 | 精确数字不靠这一路，由 `lookup_item` 保证；关系由图谱一路补充 |
| 离线模式认不出无后缀陌生公司 | 离线问「贵州茅台 2024 年营业收入」时，`detect_companies` 认不出「贵州茅台」，退回语料两家公司 | 离线只认全名、代码、两字简称，且问题含「公司」二字（`GENERIC_COMPANY`）时不触发「没点名公司」 | 真模型模式下模型会点名「贵州茅台（材料里没有）」从而拒答；离线演示拒答请用页面上的示例题 |
| 图谱部分边没有页码 | 110 条边里 58 条 `page=0`（默认题 9 条证据里 1 条 `page=0`） | 该批边来自股权名单枚举，没有单页定位 | 页面证据栏显示「页码未定位」，不伪造页码 |
| 数值正则只查小数、不查整数 | 稿子里若写错整数（如「3 大板块」）不会被数值规则拦 | `_NUMBER` 故意要求小数点，避免误伤出处年份 | 需要查整数时可在审查里加白名单整数规则（排除年份） |

## 6. 优化方向

- **数据**：把语料扩到 15 份年报，或换成向量/BM25 混合检索，比较同一张图下证据数量的变化。
- **模型**：把审查换成模型审查（LLM-as-Judge），与现在的规则审查做对照实验（看漏检率与误杀率）。
- **工程**：检查点换成 `SqliteSaver` 做断点续跑演示；多人同时访问时把 `team_run.json` 改成按 `thread_id` 或时间戳分文件。
- **教学**：把 `ITEMS_PROMPT` 加一句「把能相互印证的分母项也一并挑上」，观察模型挑项变化与派生值数量的关系。

## 7. 关键工程决策与踩坑

| 问题 | 根因 | 解法 |
|---|---|---|
| 页面一打开就卡 10 秒以上 | `/api/samples` import `run_team`，而 `run_team` 顶层 import `multi_agent.graph`（连带 `langgraph`） | `run_team.py` 把 `from multi_agent.graph import ...` 放进 `run_team()` 函数内部懒加载；示例接口实测 415 ms |
| 非对象 JSON 请求把连接弄崩 | `body` 为数字时 `"question" in body` 抛 `TypeError`（在 `try` 外） | `serve.py` 先判 `isinstance(body, dict)`，否则返回 400 |
| 两位小数正则误截三位小数、漏负号 | 旧 `_NUMBER` 是 `\d[\d,]*\.\d{2}|\d+\.\d+%`：把 `1.297` 截成 `1.29`、漏掉 `-` 号 | 改为 `-?\d[\d,]*\.\d+%?`：三位小数完整核对，正负号也核对，默认离线结果步数与退回次数不变 |
| 图谱 `page=0` 在页面上显示成「第0页」（页码字段为 0） | 页面模板直接拼 `第${e.page}页` | 改为 `e.page ? '第'+... : '页码未定位'` |
| 两路检索证据互相覆盖 | LangGraph 默认合并策略是覆盖 | `evidence`、`log` 加 `Annotated[list, operator.add]` |
| 关键词串把不该带的项带进来 | 「归母」同时命中归母净利润与归母净资产；「净资产」命中净资产收益率 | `ITEM_KEYWORDS` 配排除词，`归母净利润` 命中词只写「净利润 / 盈利」 |
| 算出「0.00 倍」或亏损同比 | 分母或一方为 0、或基数为负 | 倍数与同比加非零/正值判断，比例类跨年改算百分点差值 |
| 拒答稿被「没提到某公司」退回 | 拒答稿本来就不写公司数字 | 审查第 3 条只对非拒答稿、且只查有数字进状态的公司 |
| 状态里有元组写 JSON 报错 | 节点/框架返回元组 | `run_team` 的 `_jsonable` 把 `tuple` 递归转 `list` 再落盘 |
| 工作目录不一样找不到文件 | 脚本用当前目录相对路径 | `common/paths.py` 用 `__file__` 反推项目根目录，在 `code/` 下任意位置启动都对 |
| 改代码后页面行为没变 | Python 模块缓存在 `serve.py` 进程里 | 重启 `serve.py`（HTML 静态页每次现读，不用重启） |

## 8. 目录结构

以下以正式课目录 `code/` 为根（母版目录叫 `harness_lab/`，结构完全相同；`common`、`multi_agent`、`tools` 下各有 `__init__.py`）：

```
code/
├── common/
│   ├── paths.py            项目内所有路径（由 __file__ 反推项目根）
│   ├── llm_client.py       OpenAI 兼容客户端，全部走环境变量
│   └── corpus.py           语料加载、四步关键词检索、图谱查询、LINE_ITEMS 与 lookup_item
├── multi_agent/
│   ├── state.py            TeamState 共享状态与合并规则
│   ├── nodes.py            六个节点、ITEM_KEYWORDS、拒答与审查规则
│   ├── graph.py            build_graph 与页面用的 GRAPH_SPEC
│   ├── run_team.py         CLI 入口、SAMPLE_QUESTIONS、run_team()
│   └── page/
│       └── index.html      单文件网页（无 CDN）
├── tools/
│   ├── base.py             ok / err 返回结构助手
│   ├── report_tools.py     search_report
│   ├── graph_tools.py      query_graph
│   └── calc_tool.py        calculate（ast 白名单）
├── data/
│   ├── build_slice.py      一次性切片脚本（需手动传 --src，产物已随项目提供）
│   ├── corpus/             四份年报切片（4 个 .json）
│   └── graph/              nodes.jsonl、edges.jsonl
├── outputs/
│   └── logs/
│       └── team_run.json   最近一次运行记录（每次运行覆盖）
├── serve.py                标准库页面服务（127.0.0.1，默认端口 8000）
├── requirements.txt        openai>=1.40、langgraph>=1.0
├── README.md
├── ARCHITECTURE.md         本文件
├── USAGE_GUIDE.md          代码调用与测试指南
└── RESUME_GUIDE.md         求职简历指导
```

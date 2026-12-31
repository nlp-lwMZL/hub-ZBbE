# USAGE_GUIDE — 代码调用与测试指南

## 1. 环境准备

| 项 | 要求 |
|---|---|
| Python | 3.10 及以上（本机实测 3.12.7，Windows 11） |
| 依赖 | `pip install -r requirements.txt`（声明 `openai>=1.40`、`langgraph>=1.0`） |
| 本机已验证版本 | openai 2.32.0、langgraph 1.1.6、langchain-core 1.2.30 |
| API Key | 离线模式**不需要**；真模型模式见 1.2 |
| 执行目录 | 所有命令都在**项目根目录**执行：正式课目录下是 `八斗课程/week12-开源Harness横评/code/`，母版目录下是 `项目材料准备/harness_lab/` |

### 1.1 环境变量（`common/llm_client.py`）

只有 `llm_client` 读环境变量，图谱、检索、审查都不读。

| 变量 | 必填 | 默认值 | 说明 |
|---|---|---|---|
| `LLM_API_KEY` | 真模型必填其一 | — | **优先级高于** `DEEPSEEK_API_KEY`；都没设抛 `LLMConfigError` |
| `DEEPSEEK_API_KEY` | 同上（别名） | — | 只在 `LLM_API_KEY` 为空时读取 |
| `LLM_BASE_URL` | 否 | `https://api.deepseek.com` | 任意 OpenAI 兼容服务的根地址（写到 `/v1` 一级，不带 `/chat/completions`） |
| `LLM_MODEL` | 否 | `deepseek-v4-flash` | 模型名 |
| `LLM_EXTRA_HEADERS` | 否 | 空（不加额外请求头） | JSON 对象字符串，如 `'{"X-Custom":"1"}'`；必须是合法 JSON |
| `LLM_DISABLE_THINKING` | 否 | 关（不传额外参数） | 设为 `1` / `true` / `yes` / `on`（不区分大小写）时，请求里带 `chat_template_kwargs.enable_thinking=False`（服务端是否支持由模型服务决定） |

注意：`llm_client.get_client()` 带 `@lru_cache`——在**同一个 Python 进程里**改了环境变量不会重建客户端，改环境变量后要重启命令行或 `serve.py`。

### 1.2 配置真模型 Key

```powershell
# 方式 A：直接给当前进程设置
$env:LLM_API_KEY = "sk-你的Key"

# 方式 B（本机）：Key 已存在用户级 DEEPSEEK_API_KEY，但启动脚本看不到时，显式读出来赋给 LLM_API_KEY
$env:LLM_API_KEY = [Environment]::GetEnvironmentVariable('DEEPSEEK_API_KEY','User')
```

换其他 OpenAI 兼容服务时再按需设 `$env:LLM_BASE_URL` 与 `$env:LLM_MODEL`。走公司网关若网关故障或办公网拦截外网，页面切回「离线脚本」即可正常演示。

## 2. 命令行与网页

### 2.1 命令行跑投研小组（`multi_agent/run_team.py`）

参数：

| 参数 | 作用 |
|---|---|
| 不带参数 | 跑默认题（`DEFAULT_QUESTION`），离线模式 |
| `--question "..."` | 换成任意问题 |
| `--live` | 用真模型（默认离线） |
| `--json` | 标准输出改为打印整份 JSON 记录（仍会写 `outputs/logs/team_run.json`） |

```bash
python multi_agent/run_team.py
python multi_agent/run_team.py --question "海康威视 2024 年的总资产是多少？"
python multi_agent/run_team.py --live --question "两家公司 2024 年的营业收入分别是多少？"
```

默认题离线运行的**真实输出原文**（实测逐字如下）：

```
问题：对比太极股份与海康威视 2024 年的营业收入与研发投入占营业收入比例，给出结论并标注出处。
模式：offline

第 1 步  [planner]
    规划：太极股份、海康威视 2024 年，拆成 3 个子问题
第 2 步  [retriever_kg]
    图谱检索：拿到 9 条关系边
第 3 步  [retriever_rag]
    年报检索：拿到 5 条片段（只留结论与出处）
第 4 步  [analyst]
    分析：按关键词挑行项目，取到 6 个数字，算出 5 个派生值
第 5 步  [writer]
    撰稿：第 1 稿
第 6 步  [reviewer]
    审查：退回（4 条问题）
第 7 步  [writer]
    撰稿：第 2 稿
第 8 步  [reviewer]
    审查：通过

退回次数：1  审查：通过

----- 最终稿 -----
# 太极股份、海康威视 2024 年报数据
...
记录已写入 outputs/logs/team_run.json
```

两点说明：

- 两路检索并行，`retriever_kg` 与 `retriever_rag` 这两步的打印先后顺序可能互换，都是正常的。
- 产物：`outputs/logs/team_run.json`（`question`、`mode`、`graph` 拓扑、`updates` 逐步增量与快照、`final` 最终状态）。每次运行覆盖同一个文件。

### 2.2 启动页面服务（`serve.py`）

```bash
python serve.py                 # 默认端口 8000
python serve.py --port 8010     # 端口被占时换一个
```

- 服务**只监听本机 `127.0.0.1`**。浏览器打开 `http://127.0.0.1:8000/team/`（访问 `http://127.0.0.1:8000/` 会自动跳转过去）。
- **本机端口提示**：本机 `8000` 端口已被另一个 uvicorn 服务占用，所以在本机测请用 `--port 8010`（例如 `http://127.0.0.1:8010/team/`）。
- 停止服务：在服务所在终端按 `Ctrl + C`（后台启动则结束对应 python 进程）。

页面操作：

1. **问题输入框**：随便输入问题。输入纯空格点「运行」会在页面上方提示「先写一个问题，或点下面任意一个示例。」，不发请求。
2. **示例按钮（7 个）**：前 4 个是正常问题（实线框），后 3 个是应拒答问题（红字虚线框）。点任一按钮会自动填入问题并运行。示例内容只由后端 `SAMPLE_QUESTIONS` 定义，页面通过 `GET /api/samples` 获取。
3. **模式切换**：`离线脚本`（默认）与 `真模型`。页面打开时会自动用离线模式跑一遍默认题。
4. **回放动画**：每 650 ms 推进一步。运行中会多出「立即显示全部」按钮可跳到最后；操作系统开了「减少动态效果」时直接显示最终结果。
5. **图上与右侧的含义**：
   - 节点上的数字是该节点最后一次执行的序号（退回一次时撰稿显示 7、审查显示 8）；
   - 左边「执行顺序」按真实执行顺序列出每个节点写的一句 `log`；
   - 右边「共享状态」展示当前回放步的状态：范围（含「材料覆盖不到」红字）、计划、证据（年报/图谱/取数各显示前 3 条，无页码显示「页码未定位」）、数字（含页码）、稿子、审查（通过绿字 / 退回红字及问题清单）。
6. **真模型失败时**：页面上方红框显示原因并提示「把模式切回『离线脚本』再运行」。失败原因里的 `http(s)://...` 地址已被服务端替换成 `<地址已隐去>`。

### 2.3 HTTP 接口（前端与服务联调、写自动化脚本时用）

| 方法 | 路径 | 请求体 | 成功返回 | 失败状态码 |
|---|---|---|---|---|
| GET | `/` | — | 302 跳 `/team/` | — |
| GET | `/team/` | — | HTML | 404（路径不存在或越界） |
| GET | `/api/health` | — | `{"ok": true}` | — |
| GET | `/api/samples` | — | `{"samples": [...]}` | — |
| POST | `/api/team/run` | `{"live": false, "question": "..."}` | 200，完整运行记录 `record` | 400 请求体非 JSON / 非对象 / `question` 为空白；404 路径不对；502 运行异常 |

`POST /api/team/run` 细节：

- `live` 省略默认 `false`；`question` **省略**时跑默认题，但传了空串 `""` 或纯空格会返回 400 `{"error": "问题不能为空"}`。
- 返回的 `record` 顶层字段：`question`、`mode`（`"offline"` 或 `"live"`）、`graph`（`GRAPH_SPEC`）、`updates`（数组，每项 `{node, delta, state}`）、`final`（最终状态，取 `final["draft"]` 拿最终稿，`final["review"]` 拿审查结果）。

PowerShell 调用示例（中文 JSON 按 UTF-8 字节发送，避免中文乱码）：

```powershell
$body = @{ live = $false; question = "海康威视 2024 年的总资产是多少？" } | ConvertTo-Json
$r = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8010/api/team/run" `
     -ContentType "application/json; charset=utf-8" -Body ([System.Text.Encoding]::UTF8.GetBytes($body))
$r.final.draft
```

用 curl（Windows 自带 `curl.exe`）：

```bash
curl.exe -X POST http://127.0.0.1:8010/api/team/run -H "Content-Type: application/json" -d "{\"question\": \"海康威视 2024 年的总资产是多少？\"}"
```

## 3. 作为模块调用（以下代码都在本机实测通过）

### 3.1 自己建图、跨多次调用保留状态与检查点

`run_team()` 每次新建图；如果想在同一个 `thread_id` 下查看每一步快照，自己保留一个 `graph`：

```python
from multi_agent.graph import build_graph

graph = build_graph(offline=True)            # 离线：返回编译好的 CompiledStateGraph
config = {"configurable": {"thread_id": "my-thread-1"}}

graph.invoke({"question": "对比两家公司的营业收入", "scope": {}, "analysis": {}, "plan": [],
              "evidence": [], "numbers": {"items": [], "calcs": []}, "draft": "",
              "review": {}, "loop_count": 0, "log": []}, config)

state = graph.get_state(config).values            # 最终完整状态 dict
history = list(graph.get_state_history(config))   # 快照列表：最新在前
print(len(history), state["loop_count"])          # 默认离线执行 8 步 → 9 条快照（含初始输入）、loop_count=1
```

在 `Code` 环境导入时：若代码文件在别的目录，先把项目根加入 `sys.path`：

```python
import sys
sys.path.insert(0, r"<项目根目录绝对路径>")   # 例如 .../code
```

### 3.2 用 `run_team` 快速拿结果与示例

```python
from multi_agent.run_team import run_team, SAMPLE_QUESTIONS

record = run_team(question="海康威视 2024 年的总资产是多少？")   # live=True 走真模型
print(record["mode"], record["question"])
print("执行步数：", len(record["updates"]), "退回：", record["final"]["loop_count"])
print(record["final"]["draft"])
for u in record["updates"]:
    print(u["node"], u["delta"].get("log", []))

for s in SAMPLE_QUESTIONS:       # 每个元素 {"label", "expect" ("answer"/"refuse"), "question"}
    print(s["expect"], s["label"], s["question"])
```

### 3.3 直接检索、查图谱、精确取行项目、算表达式

```python
from common import corpus
from tools import report_tools, graph_tools, calc_tool

corpus.companies()                       # ['太极股份', '海康威视']
corpus.years()                           # ['2023', '2024']
corpus.available_items("太极股份", "2023")
# ('营业收入', '总资产', '研发投入金额', '研发投入占营业收入比例', '研发投入资本化金额', '基本每股收益', '加权平均净资产收益率')

corpus.lookup_item("太极股份", "2024", "营业收入")
# {'name': '营业收入', 'label': '营业收入（元）', 'value': '7,836,223,365.82', 'page': 7, 'block_type': 'table'}

res = report_tools.search_report(query="研发投入占营业收入比例", company="海康威视", year="2024", top_k=2)
print(res["ok"], res["data"][0]["page"], res["data"][0]["text"][:60])

g = graph_tools.query_graph(question="太极股份的控股股东是谁", year="2024")
print(g["ok"], len(g["data"]), g["content"][:80])

c = calc_tool.calculate("(590390855.68 / 7836223365.82) * 100")
print(c["ok"], c["content"])             # True 7.53412（保留 6 位有效数字；nodes.py 里再格式化成 .2f）
```

### 3.4 扩展一：给图加一个节点（可运行的完整示例）

下面这段代码不改项目文件，直接用 `multi_agent/nodes.py` 的节点在内存里拼一张**七节点图**（在撰稿前插一个「证据统计」节点），实测可运行：

```python
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from multi_agent.state import TeamState
from multi_agent.nodes import (make_analyst, make_planner, make_writer,
                               retriever_kg, retriever_rag, reviewer, route_after_review)

def evidence_counter(state: dict) -> dict:
    # 只返回自己改的字段；log 会自动拼接到原有 log 后面
    return {"log": [f"统计：当前证据共 {len(state['evidence'])} 条"]}

g = StateGraph(TeamState)
g.add_node("planner", make_planner(offline=True))
g.add_node("retriever_rag", retriever_rag)
g.add_node("retriever_kg", retriever_kg)
g.add_node("analyst", make_analyst(offline=True))
g.add_node("counter", evidence_counter)          # 新增节点
g.add_node("writer", make_writer(offline=True))
g.add_node("reviewer", reviewer)

g.add_edge(START, "planner")
g.add_edge("planner", "retriever_rag")
g.add_edge("planner", "retriever_kg")
g.add_edge("retriever_rag", "analyst")
g.add_edge("retriever_kg", "analyst")
g.add_edge("analyst", "counter")                 # analyst 原来连 writer，改为先连 counter
g.add_edge("counter", "writer")
g.add_edge("writer", "reviewer")
g.add_conditional_edges("reviewer", route_after_review, {"end": END, "writer": "writer"})

app = g.compile(checkpointer=MemorySaver())
out = app.invoke({"question": "太极股份 2024 年营业收入是多少？", "scope": {}, "analysis": {},
                  "plan": [], "evidence": [], "numbers": {"items": [], "calcs": []},
                  "draft": "", "review": {}, "loop_count": 0, "log": []},
                 config={"configurable": {"thread_id": "t7"}})
print([line for line in out["log"] if line.startswith("统计")])   # ['统计：当前证据共 4 条']
```

要把新增节点**固化到项目里并让网页画出来**，除了改 `multi_agent/graph.py` 的 `build_graph` 外，还要同步三处给页面用的配置（它们都是为固定六节点写的）：

1. `multi_agent/graph.py` 的 `GRAPH_SPEC`：在 `nodes` 里加节点、`edges` 里加对应边（否则网页图上没有它的框和连线）。
2. `multi_agent/page/index.html` 里的 `POS` 坐标表：给新节点加一组 `[x, y]` 坐标（页面 `drawGraph` 只按 `POS` 画节点）。
3. `multi_agent/page/index.html` 里的 `timelineHtml` 标签映射：把新节点 id 映射成中文名（不加也能跑，左边执行顺序里会显示英文节点 id）。

### 3.5 扩展二：往行项目菜单里加一项

1. 在 `common/corpus.py` 的 `LINE_ITEMS` 字典末尾加一项：`"显示名": "年报里的行标签"`；
2. 若希望离线模式也能自动挑到它，在 `multi_agent/nodes.py` 的 `ITEM_KEYWORDS` 里加一行 `"显示名": (("命中词", ...), ("排除词", ...))`；
3. **务必先单独验证取到的页码和数值对不对**再跑全图。

实测可取的示例（给太极股份 2024 加「管理费用」）：

```python
from common import corpus

corpus.LINE_ITEMS["管理费用"] = "管理费用"

from multi_agent import nodes
nodes.ITEM_KEYWORDS["管理费用"] = (("管理费用",), ())

print(corpus.lookup_item("太极股份", "2024", "管理费用"))
# {'name': '管理费用', 'label': '管理费用', 'value': '715,154,896.81', 'page': 18, 'block_type': 'table'}
```

加标签的坑（实测踩过）：

- **标签别太宽泛**：比如加 `"净利润": "净利润"`，会命中年报第 8 页「分季度主要财务指标」里的「净利润」，取到第一季度的数字而不是全年。带单位后缀的完整表头标签（如 `xxx（元）`）比光秃秃的名字稳得多。
- **加完必须核对页码**：用上面的 `lookup_item` 打印 `page` 和 `value`，人工对一下年报那一页是不是你要的那一行、单位是不是「元」（有的表单位是万元/亿元，`value` 不换算单位，只按标签括号里的 `(元)` 判断单位显示）。
- `available_items` 有缓存：在**同一进程里**往 `LINE_ITEMS` 加项后，若之前已调过 `available_items(company, year)`，需调用 `corpus.available_items.cache_clear()` 清缓存再重跑，否则菜单里可能还是旧结果（重启进程或重开服务也会自动刷新）。

## 4. 调试与常见问题

**Q1：运行报 `ModuleNotFoundError: No module named 'multi_agent'`（或 `common`、`tools`）**
A：命令要在项目根目录（`code/` 或 `harness_lab/`）下执行。CLI 入口 `run_team.py` 会把自己上级目录加进 `sys.path`，但如果从别的目录直接 `python -c "import multi_agent..."` 就不会自动加，按 3.1 手动加 `sys.path` 或先 `cd` 到项目根。

**Q2：页面第一次点「运行」慢，打开页面或点示例按钮却很快**
A：这是懒加载设计。打开页面只调 `/api/samples` 拿示例（不 import LangGraph，实测约 0.4 秒）；第一次调 `/api/team/run`（或第一次运行 CLI）才在 `run_team()` 里 import `multi_agent.graph`（连带 `langgraph`），首次几秒到几十秒不等，之后内存里加载好了就快了。

**Q3：端口被占用（`OSError: [WinError 10048] 通常每个套接字地址...只允许使用一次`）**
A：默认 `8000` 可能已被别的服务占用（本机就有一个别的 uvicorn 服务在跑）。加 `--port 8010`（或 8080 等空闲端口）重新启动，浏览器地址里的端口也一起改。

**Q4：真模型报 `LLMConfigError: 未配置 API Key`**
A：`LLM_API_KEY` 和 `DEEPSEEK_API_KEY` 在当前进程里都没读到。若 Key 设在 Windows 用户级环境变量里，当前终端（或后台启动器）未必继承，显式执行：
`$env:LLM_API_KEY = [Environment]::GetEnvironmentVariable('DEEPSEEK_API_KEY','User')`，再启动 `python serve.py --port 8010`（注意：已经启动的 `serve.py` 进程改不了自己的环境变量，必须重启它）。另外若同时设了 `LLM_API_KEY` 和 `DEEPSEEK_API_KEY`，`LLM_API_KEY` 生效——检查它是不是旧值。

**Q5：真模型报 502、`InternalServerError` 或 SSL 证书错误**
A：模型端点或网络问题，不是图逻辑问题。页面的红框提示和接口返回的 `{"error": ...}` 都会给出原因。换一个可用的 `LLM_BASE_URL`（代码标准 OpenAI 兼容，不用改），或者切回「离线脚本」。

**Q6：拒答题在左侧「执行顺序」里怎么还是跑了年报检索和图谱检索？而且真模型拒答花了 1–2 次模型调用？**
A：这是设计决定的（详见 `ARCHITECTURE.md` 3.2、3.3）：
- 图上的 `planner → 两路检索` 是固定边，两路检索一定都会执行；只有到分析节点（跳过取数）和撰稿节点（直接输出拒答文本、不调撰稿模型）才按 `unsupported` 短路；
- 拒答稿也照常进入审查节点核对，所以拒答题的 `updates` 是 **6** 步、`review.passed` 是 **True**（表示「拒答稿本身格式合规、审查通过」），不是「审查否决了回答」；
- 真模型下规划节点已经调了 1 次模型；如果是菜单没项导致的拒答，分析节点还要调 1 次模型挑项，所以实测拒答共 1–2 次模型调用（离线模式拒答为 0 次）。

**Q7：为什么有的行项目取不到、稿子里出现「缺口」？**
A：本项目 11 项菜单中，太极股份 2023 有 4 项取不到（归母净利润、扣非归母净利润、归母净资产、经营活动现金流净额），太极股份 2024 有 1 项取不到（加权平均净资产收益率）——都是年报 PDF 解析时标签或数字被拆散所致。`lookup_item` 取不到就返回 `None`，分析师把缺项写进 `analysis["missing"]`，离线撰稿写出「- 缺口：…」行，真模型撰稿也被提示如实说明，不会编数。

**Q8：稿子里的数字审查都查吗？**
A：查所有**带小数点**的数字（含负数、百分号、三位小数如 `1.297`），正则不匹配纯整数（如年份 `2024`），所以整数写错不会被数值规则抓住。

**Q9：改了 `nodes.py` 或示例问题，网页没变？**
A：改 Python 代码要**重启 `serve.py`**；只改 `multi_agent/page/index.html` 的话刷新浏览器即可（HTML 每次请求现读磁盘）。另外浏览器刷新会重新打开离线默认题，要测之前的状态需重新点一次运行。

**Q10：两个人同时访问页面会串数据吗？**
A：接口返回的图状态不会串（每次 `run_team()` 新建图、新建内存检查点）。但**落盘的日志文件**都是同一个 `outputs/logs/team_run.json`，后完成的会覆盖先完成的。多人同时用建议只把它当日志预览、以接口返回值为准；要留档多份可自行按时间戳另存。

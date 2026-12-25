# 本分支相对原项目的改动：新增 DeepSeek 联网搜索

原项目 `code_agent_rag_graph` 把 Agent 工具收敛到 2 个（`search_report` / `query_graph`），
语料固定为 15 份中电科系年报。本分支在它基础上新增第三个工具 `web_search`，
让 Agent 能回答**年报覆盖不到的时效性问题**。

## 1. 项目是自包含的（数据在项目内，模型在项目外）

本项目是**完整独立的项目**：`data/`（约 222MB）与 `outputs/` 都是**真实目录**，
包含全部年报 PDF、解析/分块产物、FAISS+BM25 索引、图谱与评测结果，
不依赖任何其它项目目录，可整个拷走独立运行。

**唯一放项目外的是 embedding 模型**（约 1.2GB，避免随项目拷贝）：
由 `.env` 的 `PRETRAIN_ROOT=D:\project\pretrain_models` 指向，
模型在该目录下的 `Qwen3-Embedding-0.6B/` 子目录。详见 README「模型放在项目外」。

> 早期版本用 Windows junction 复用数据，现已改为真实目录，拷走项目即可运行。

## 2. 联网搜索用的是什么 API

**DeepSeek 原生 Search API**（`POST https://api.deepseek.com/v1/tools/search`），
两阶段链路（见 `tools/web_search.py`）：

**阶段① 搜索**（原生 Search API，DeepSeek 自研搜索引擎）：
```json
POST /v1/tools/search
{ "query": "DeepSeek V4 模型 发布", "count": 5, "need_content": true }
```
返回 `results[]`，每项含 `rerank_score / title / url / snippet / summary / content /
site_name / date / authority`。`query` 支持搜索语法：`site:` `-site:` `""` `lang:` `after:` `before:` 等。

**阶段② 生成**（Chat Completions + `deepseek-flash`）：把编号后的搜索结果作为上下文，
让模型生成答案并用 `[n]` 标注引用来源。

计费差异（重要）：
- 原生 Search API：**按成功请求次数计费，5 元 / 1000 次**（搜索失败/无结果不计费），`count` 不影响单价
- 模型生成：按 token 计费
- 相比之下，之前用的 `deepseek_web_search` 服务端工具搜索**不计费**，只算 token

参考官方文档：<https://api-docs.deepseek.com/zh-cn/guides/search/>、<https://api-docs.deepseek.com/zh-cn/api/search/>

> 为什么换成原生 Search API：用户指定；返回结构化字段（`rerank_score`/`authority`/`summary`）
> 可观测性更好，也更适合 Agent/RAG 对接。代价是搜索开始按次计费。
>
> 另外做了个小优化：纯日期类问题（"今天几号"）跳过搜索阶段，直接用 system 消息里的本机日期生成答案——
> 搜索给不出可靠的当前日期，且按次计费，搜了是白花钱。

## 3. 三个工具的分工

| 工具 | 数据来源 | 覆盖 | 不覆盖 |
|---|---|---|---|
| `search_report` | 15 份年报（2023-2025） | 单点事实：某数字、某指标、某原文 | 多跳/聚合/时序/否证、年报外的事 |
| `query_graph` | 从年报规则抽的图（26 节点/110 边） | 控股链、关联交易、聚合/时序/否证 | 单个数字、读整段原文 |
| `web_search` | DeepSeek 服务端联网 | 最新新闻、产品更新、宏观动态、实时事实 | 年报里就有的数字/关系（优先用前两个） |

`tools/registry.py` 里每个工具的 description 都写明了「什么时候别用我、去用另一个」，
因为模型完全靠 description 决定调谁。

## 4. 新增/改动的文件

```
tools/web_search.py        # 新增：两阶段联网搜索（/v1/tools/search 取结果 + /chat/completions 生成）
tools/registry.py          # 注册 web_search 作为第三个工具 + schema/描述
harness/react.py           # 系统提示词加三工具分工规则
service/app.py             # 新增 /web_search 接口；/meta 加 web 示例
service/static/index.html  # 新增「③ 联网搜索」页签；Agent 页改为三个工具
WEB_SEARCH.md              # 本说明
```

## 5. 运行

```powershell
# 方式一（推荐）：直接运行 start.bat，自动从 .env 读 Key，双击即可
.\start.bat

# 方式二：手动设环境变量再启动
$env:LLM_API_KEY  = "sk-xxxx"        # 或把 Key 写进 .env 的 DEEPSEEK_API_KEY
$env:LLM_BASE_URL = "https://api.deepseek.com"   # 可省略，这是默认值
python -m uvicorn service.app:app --host 127.0.0.1 --port 8000
```

> 本机已配好 `.env`（Key 复制自 `D:/project/序列标注项目/.env`），直接 `start.bat` 即可联网搜索。
> `web_search` 与原有生成功能共用这一个 Key。依赖已全部安装（pip 包走中科大 USTC 源、
> embedding 模型走 hf-mirror，已放在 `D:/project/pretrain_models/Qwen3-Embedding-0.6B`）。

浏览器打开 <http://127.0.0.1:8000>：

- 「③ 联网搜索」页签：直接调 `/web_search`，看答案与来源链接
- 「④ Agent 选工具」页签：三个工具都在，看模型把哪类问题交给 `web_search`

命令行自检（不需要 Web 服务）：

```powershell
python tools/web_search.py --query "DeepSeek V4.1 有哪些更新？"
python tools/web_search.py --query "2026 年中国 GDP 增长目标是多少？" --json
```

## 6. 「今天几号」为什么曾经答不了 / 现在怎么解决的

问题分两层，都已修复：

1. **API Key 写错**：早期手抄 Key 时抄错了一位（后缀 `47b482`，正确是 `4d0b1f`），
   导致 401。现已从源 `.env` 直接复制修正。
2. **模型拒答日期**：`deepseek-flash` 对"今天几号"这类问题，即使开了联网工具也会拒答
   （搜索引擎的万年历页面互相矛盾，给不出可靠的当前日期）；实测 `latest_reminder`
   角色也不生效。**解决**：在请求的 `messages` 前插一条 `system` 消息，写入本地真实日期与星期，
   模型即可正确回答（见 `tools/web_search.py` 的 `date_note`）。日期由本机 `datetime.now()` 提供，
   不依赖联网——这本来就是最可靠的日期来源。

> 顺带说明：`harness/react.py` 的 Agent 系统提示词里也注入了日期（"今天是 ..."），
> 所以 Agent 模式下同样能回答日期类问题。

## 7. 已知限制

- 依赖 DeepSeek 的 `/v1/tools/search` 端点；若换第三方网关或自建服务，需确认实现该端点，
  否则 Search 阶段返回 404/400（响应里有明确错误）。
- Search API 按次计费（5 元/千次），高频调用要留意成本；`count` 只控制条数，不影响单价。
- 联网答案带引用，但来源真伪仍需点开 URL 核验；本项目不对搜索结果做事实二次校验。
- 返回字段可能随官方 API 调整，`tools/web_search.py` 的解析做了容错，字段缺失时降级为空值。

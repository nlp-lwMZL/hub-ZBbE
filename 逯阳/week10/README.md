# 投研问答工作台 · 年报检索 + 图谱 + 联网搜索

> 同一批年报做两套索引（检索 / 图谱），再加一条联网搜索通道，让 Agent 按问题的数据来源分流。

这是一个**自包含的可运行项目**：年报数据、索引、评测产物都在项目内；**模型放在项目外**（约 1.2GB，不随项目拷贝）。

---

## 一句话在做什么

| 问题类型 | 走哪条路 | 工具 |
|---|---|---|
| 单点事实（某个数、某指标、某原文） | 15 份年报 → FAISS + BM25 混合检索 | `search_report` |
| 多跳 / 聚合 / 时序 / 否证（「有没有」） | 从年报规则抽的图 → 内存图遍历 | `query_graph` |
| 年报之外的时效性事实（最新新闻、产品更新、今天几号） | DeepSeek 原生 Search API + 模型生成 | `web_search` |

核心结论（原项目实测）：**不是图比检索强，是两类问题需要两种索引**——图题 10/10，同样 10 题交给检索只有 3/10；检索层 Ev@5 93%。联网工具补的是年报之外那一块。

---

## 快速开始

### 1. 环境

Python 3.10+，先装依赖：

```powershell
pip install -r requirements.txt
```

### 2. 配置 `.env`

复制 `.env.example` 为 `.env`，填两项：

```env
DEEPSEEK_API_KEY=sk-你的key                 # 联网搜索与生成共用
PRETRAIN_ROOT=D:\project\pretrain_models    # 模型目录（项目外）
```

### 3. 模型放在项目外（重要）

Embedding 模型**不在项目内**，放在 `PRETRAIN_ROOT` 指定的目录，结构为：

```
D:\project\pretrain_models\          <- PRETRAIN_ROOT
└── Qwen3-Embedding-0.6B\            <- 约 1.2GB
    ├── model.safetensors
    ├── config.json
    ├── modules.json
    └── tokenizer.json ...
```

本机已下载在该位置。换机器时用 hf-mirror 下载：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-Embedding-0.6B', local_dir=r'D:\project\pretrain_models\Qwen3-Embedding-0.6B')"
```

> 若未设 `PRETRAIN_ROOT`，代码会向上逐级查找 `pretrain_models/`，或读项目内 `models/`。换 embedding 模型必须重建索引（维度不同）。

### 4. 启动

```powershell
.\start.bat
```

或手动：

```powershell
$env:DEEPSEEK_API_KEY = "sk-你的key"
$env:PRETRAIN_ROOT = "D:\project\pretrain_models"
python -m uvicorn service.app:app --host 127.0.0.1 --port 8000
```

浏览器打开 <http://127.0.0.1:8000>。首次启动会预热（加载 embedding 模型 + FAISS + BM25），约 20–120 秒，等页面顶部徽标变绿再操作。

---

## 演示界面（四个页签）

| 页签 | 看什么 | 接口 |
|---|---|---|
| ① 检索与生成 | 改写 → 过滤 → 编码 → 两路召回 → RRF → 拼上下文 → 注入文本 → 生成回答 | `/retrieve`、`/ask` |
| ② 图谱查询 | 自然语言提问 → 路由依据 → 等价 Cypher → 结构化边 → 总结 | `/graph`、`/graph/summarize` |
| ③ 联网搜索 | 原生 Search API 取结果 → 模型生成带 `[n]` 引用的回答 → 来源清单 | `/web_search` |
| ④ Agent 选工具 | 三个工具都给模型，流式看它把哪类问题交给谁 | `/agent` |

其它接口：`/health`（就绪状态与预热耗时）、`/meta`（语料范围、示例问题、工具清单）。

---

## 目录结构

```
code_agent_rag_graph_websearch/
├── .env                       # 本机配置（Key + 模型路径），不提交
├── .env.example               # 配置模板
├── start.bat                  # 一键启动（自动读 .env）
├── README.md                  # 本说明
├── WEB_SEARCH.md              # 联网搜索的实现与排障细节
├── ARCHITECTURE.md            # 检索/图谱的设计取舍与实测数据
├── USAGE_GUIDE.md             # 各脚本的详细用法
├── main.py                    # 命令行入口（三种工具接法 + 离线开关）
├── requirements.txt
├── common/
│   ├── llm_client.py          # OpenAI 兼容客户端，配置走环境变量
│   └── trajectory.py          # 统一轨迹格式
├── tools/
│   ├── registry.py            # 工具注册表（3 个工具，schema 一处定义）
│   ├── rag.py                 # search_report：年报检索
│   ├── kg.py                  # query_graph：图谱查询 + 自然语言路由
│   ├── web_search.py          # web_search：原生 Search API + 生成（★本分支新增）
│   ├── mock_store.py          # 离线回放（registry 依赖）
│   ├── messages.py            # 工具返回结构（mock_store 依赖）
│   ├── fixtures.json          # 离线回放样例
│   ├── record_fixtures.py     # 录制回放样例
│   └── *.ps1                  # 可选：Neo4j 启动与导入
├── harness/react.py           # ReAct 主循环（三工具分工写进系统提示词）
├── modes/                     # function_call / cli / mcp 三种接入
├── knowledge/                 # 知识层：解析、分块、索引、检索、图谱、embedding
│   └── local_embedding.py     # 本地 embedding（从 PRETRAIN_ROOT 找模型）
├── service/
│   ├── app.py                 # FastAPI：/retrieve /ask /graph /web_search /agent ...
│   └── static/index.html      # 单文件前端（4 页签，离线可用）
├── eval/                      # 检索/生成/图谱评测与基准
├── data/cetc/                 # ★项目内真实数据（非目录联接）
│   ├── raw_pdf/               # 15 份原始年报 PDF
│   ├── parsed/ chunks/        # 解析与分块产物
│   ├── graph/                 # nodes.jsonl / edges.jsonl / graph.cypher
│   └── index_qwen3/           # FAISS + BM25 索引（约 84MB）
└── outputs/                   # ★项目内真实产物（评测结果与基准 JSON）
```

**模型不在项目内**：`Qwen3-Embedding-0.6B` 位于 `D:\project\pretrain_models\`（由 `.env` 的 `PRETRAIN_ROOT` 指向）。

---

## 命令行用法

```powershell
# 单条检索
python knowledge/retrieve.py --query "萤石网络2024年的营业收入是多少" --company 萤石网络 --year 2024 --mode vector

# 联网搜索自检（需 API Key）
python tools/web_search.py --query "DeepSeek V4.1 有哪些更新？"

# 图谱查询演示
python knowledge/graph_query.py

# 评测
python eval/rag_eval.py --mode vector --skip-generate
python eval/graph_eval.py --compare-rag
```

---

## 联网搜索的实现要点

两阶段链路（`tools/web_search.py`）：

1. **搜索**：`POST https://api.deepseek.com/v1/tools/search`，body `{"query", "count", "need_content"}`，返回 `results[]`（title/url/snippet/summary/content/date/authority）。
2. **生成**：`POST /chat/completions`（`deepseek-flash`），把编号结果作为上下文，让模型生成带 `[n]` 引用的答案。
3. **日期**：纯日期问题跳过搜索，直接用 system 消息里的本机日期回答（搜索给不出可靠的「今天几号」）。

**计费**：原生 Search API 按成功请求次数计费（5 元/1000 次，`count` 不影响单价），模型 token 另算。详见 `WEB_SEARCH.md`。

---

## 数据与规模

中电科系 5 家 × 2023–2025 = 15 份年报（3,525 页）。选这 5 家的理由：同一实控人，有真实的三层控股链与逐年关联交易。

| 项 | 数值 |
|---|---|
| 分块 | 10,997 块，表格块 6,616（60%） |
| 检索（20 题） | 向量 Hit@5 71% / Ev@5 93% |
| 生成 | 答案准确率 93%，溯源率 100%，拒答 100% |
| 图谱 | 26 节点 / 110 边（规则抽取 96%） |
| 图题 | 10/10（同样 10 题交给检索 3/10） |

---

## 已知限制

- 模型需单独下载到项目外，换 embedding 模型必须重建索引。
- OCR 分支命中 1 页但本机无 tesseract，实际识别 0 页（产出占位块，不影响检索）。
- 精排（reranker）代码在但未启用（`bge-reranker-base` 未下载）。
- Neo4j 可选：图查询走内存图，不起 Neo4j 也能跑全部功能。
- 联网搜索结果真伪需点开 URL 核验；Search API 按次计费。

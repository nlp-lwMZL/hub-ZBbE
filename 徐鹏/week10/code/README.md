# 联网搜索 Agent

一个基于 ReAct 循环的联网搜索 Agent：模型根据用户问题自主选择并调用工具，获取实时信息、读取网页正文、完成计算，最后给出带来源的回答。

## 功能

| 工具 | 说明 |
|---|---|
| `web_search` | 联网搜索，返回标题、URL 与摘要；默认解析 Bing 结果页，配置 `TAVILY_API_KEY` 时优先使用 Tavily |
| `fetch_webpage` | 抓取网页并提取可读正文，自动识别 UTF-8/GBK 编码，搜索摘要不够或需要核对原文时使用 |
| `calculate` | 精确数学计算，基于 AST 白名单求值，支持四则运算、幂与常用数学函数 |
| `get_weather` | 城市实时天气与 1~7 天预报，数据来自 Open-Meteo 公共接口 |

## 工作流程

```
用户问题
   ↓
LLM 判断需要哪些工具（可多步、可并行）
   ↓
执行工具 → 观察结果回填 → 再问 LLM
   ↓
汇总信息并输出带来源的回答
```

- 工具调用与结果记录在统一的轨迹（`Trajectory`）中，包含思考、参数、观察、耗时与 token 用量。
- 工具失败分为 `timeout`、`exec_error`、`empty` 三类，返回内容会告诉模型原因与下一步处理方式。
- 达到最大步数时自动触发一次不带工具的收尾总结，避免已查到的信息浪费。

## 项目结构

```
code/
├── main.py           # 命令行入口（转发到 web_agent/main.py）
├── README.md
├── requirements.txt  # openai、requests
├── common/           # LLM 客户端与轨迹结构
├── harness/          # ReAct 主循环
└── web_agent/
    ├── tools.py      # web_search / fetch_webpage / calculate / get_weather
    ├── registry.py   # 工具 schema 与 dispatch
    ├── runner.py     # WebToolProvider 与系统提示词
    ├── main.py       # Agent 命令行入口
    └── smoke_test.py # 不调 LLM 的工具冒烟测试
```

## 运行

```bash
pip install -r requirements.txt

# 配置模型：环境变量或项目根目录 .env
export LLM_API_KEY=sk-xxxx

# 工具冒烟测试（不调用 LLM）
python web_agent/smoke_test.py

# 运行 Agent
python main.py "杭州今天天气怎么样？今天最高气温换算成华氏度是多少？"
python main.py "DeepSeek 最近发布了什么新模型？请给出主要信息来源链接"
python main.py --list-tools
python main.py "..." --json
```

## 示例

**天气 + 计算**

```
→ get_weather {'city': '杭州', 'days': 1}
→ calculate   {'expression': '7.0*9/5+32'}
→ 最高气温 7.0°C，换算为 44.6°F，来源 Open-Meteo
```

**联网搜索 + 读取正文**

```
→ web_search    {'query': 'DeepSeek 发布 新模型', 'limit': 10}
→ fetch_webpage {'url': 'https://api-docs.deepseek.com/zh-cn/news/news261214/'}
→ 综合网页正文输出要点，并附来源链接与检索时间
```

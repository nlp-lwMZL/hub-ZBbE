# 第 10 周作业 · 联网搜索 Agent

用 Python 和 Function Calling 实现一个能查询网页、检索本地年报的助手，支持 Web 聊天和命令行两种入口。模型根据问题选择工具，读到结果后可以换关键词补查，最后用编号引用网页或年报页码。

## 安装依赖

在本目录使用 Python 3.10 或更新版本。也可直接用下方的 uv 命令启动 Web 服务。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Web 聊天

安装依赖后运行 `python web.py`。如果使用 uv，可在本目录直接运行以下命令。

```bash
uv run --with-requirements requirements.txt python web.py
```

打开 [本地聊天页面](http://127.0.0.1:8010/)。按 Enter 发送，Shift + Enter 换行。

- **联网搜索**和**年报查询**都可以直接使用。选择年报时，指定公司、年份，再输入「营业收入」等关键词。
- **智能问答**需要在启动服务前设置 `LLM_API_KEY` 或 `DEEPSEEK_API_KEY`，模型设置与下方命令行相同。每次追问会带上本页最近四轮智能问答，刷新或新建对话会清空记录。
- 调用过程中可以查看工具名和参数，结束后可查看耗时、结果数量和片段。点击工具栏展开或折叠结果，点击回答中的引用编号定位原文。停止接收会断开当前响应，已经发出的外部请求可能仍会执行。

[web.py](web.py) 用 FastAPI 提供页面和 `POST /api/chat` 接口。前端逐行读取 JSON 事件，依次展示 `tool_start`、`tool_end` 和 `final`，异常时显示 `error`。服务默认只监听本机，模型密钥保留在服务端。

## 命令行

无需模型密钥即可测试联网搜索。

```bash
python main.py --search-only 'Python asyncio 中文文档'
```

完整问答默认使用 [DeepSeek 的 deepseek-flash](https://api-docs.deepseek.com/zh-cn/)。已设置 `LLM_API_KEY` 或 `DEEPSEEK_API_KEY` 时可跳过第一行。使用其他支持工具调用的 Chat Completions 服务时，同时设置 `LLM_BASE_URL`、`LLM_MODEL` 和对应的 `LLM_API_KEY`。

```bash
export LLM_API_KEY='替换为你的模型密钥'
python main.py '联网查找 Python 官方文档，解释 asyncio 适合什么任务，附上出处。'
python main.py '先查课件年报中萤石网络 2024 年的营业收入，再联网核对，统一用亿元表示。'
```

第二个例子可以用来检查两种工具是否都被调用。标准错误会显示 `[工具]` 和调用参数，最终回答写到标准输出。年报原文可在 [萤石网络 2024 年年报第 7 页](../../courseware/week10/code/data/cetc/raw_pdf/688475_2024_萤石网络.pdf#page=7) 核对，营业收入为 5,441,939,939.51 元，约 54.42 亿元。

## 实现

- [search_tools.py](search_tools.py) 参照[课件的工具注册表](../../courseware/week10/code/tools/registry.py)，集中定义工具、参数和校验逻辑。
  - `web_search` 用 DDGS 搜索公开网页，优先查询 Yahoo，失败时再尝试 DuckDuckGo 和 Startpage。按链接去重，最多返回 4 条标题、链接和摘要。搜索引擎可能限流，摘要也可能省略上下文。
  - `search_report` 读取课件的[年报分块](../../courseware/week10/code/data/cetc/chunks/chunks_target500.json)，先按公司和年份过滤，再按原文短语匹配，最多返回 3 个片段。覆盖太极股份、海康威视、国睿科技、四创电子和萤石网络的 2023 至 2025 年年报，无需另建向量索引。
- [main.py](main.py) 参照[课件的 ReAct 循环](../../courseware/week10/code/harness/react.py)，把每次工具结果按 `tool_call_id` 回填。同一问题最多执行 5 次工具调用，次数用完后再让模型总结一次。
- 程序为来源编号，按模型引用的 `[1]` 等编号附上检索片段和链接或页码。模型没标注有效来源时只展示检索片段。如果模型跳过检索，会提醒一次。仍未调用工具或所有检索都失败时，程序会明确报错。编号校验只能确认来源存在，具体结论仍需核对原文。

完整模式会把问题和检索片段发给配置的模型服务。联网工具会把关键词发给公开搜索引擎，请勿输入敏感信息。

## 离线测试

```bash
python -m unittest -v
```

测试模拟模型和搜索引擎响应，实际读取课件年报，覆盖搜索失败切换、结果过滤、参数校验、同轮多次调用、引用编号和调用上限。

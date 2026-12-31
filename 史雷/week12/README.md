# harness_lab — LangGraph 投研小组

一个打开就能跑的多智能体演示，配一个单文件网页。问题可以任意输入，材料答不了时会拒答并说明原因；离线与真模型两种模式都已实测通过。

在项目根目录（正式课目录的 `code/` 或母版的 `harness_lab/`）下执行：

```bash
pip install -r requirements.txt
python multi_agent/run_team.py      # 离线默认题，逐节点打印
python serve.py                     # 网页：http://127.0.0.1:8000/team/（端口占用加 --port 8010）
```

离线模式不需要 API Key；真模型模式设置 `LLM_API_KEY`（或在 `DEEPSEEK_API_KEY` 里设置）并在页面切到「真模型」，详见 `USAGE_GUIDE.md`。

## 它演示什么

- 六个节点各管一段，共用一份状态；谁读完谁接着跑由图上的边决定。
- 年报检索与图谱检索两路并行，分析节点等两路都完成才跑。
- 数字不由模型写：模型只能从 11 项行项目菜单里挑名字，数值由代码按表头从年报里取、派生值由安全计算器算。
- 规则审查不通过会退回重写，最多退回 2 次（最多写 3 稿、最多执行 10 步），图不会无限循环。
- 材料答不了就拒答：年份/股票代码不在语料、要前瞻性预测、菜单里没有能回答的行项目，都会给出明确原因；拒答稿也照常过审查。

## 目录

```
code/（母版为 harness_lab/）
├── common/        路径、LLM 客户端（OpenAI 兼容）、语料检索 / 图谱查询 / 行项目取数
├── multi_agent/   LangGraph 投研小组：状态、六个节点、图、入口与示例问题、单文件页面
├── tools/         检索、图谱、安全计算器（统一 {ok, content, error_type, latency_ms} 返回）
├── data/          演示语料（4 份年报切片，571 块）与本地图谱（26 节点、110 边）
├── outputs/logs/  最近一次运行记录 team_run.json（每次运行覆盖）
├── serve.py       页面服务（Python 标准库，只监听 127.0.0.1）
├── requirements.txt
├── README.md
├── ARCHITECTURE.md / USAGE_GUIDE.md / RESUME_GUIDE.md
```

## 从哪里读起

1. `multi_agent/state.py`：共享状态长什么样，哪两个字段是拼接合并而不是覆盖。
2. `multi_agent/graph.py`：六个节点怎么连成图，退回条件边在哪里。
3. `multi_agent/nodes.py`：每个节点读什么、写什么；离线第 1 稿为什么故意写错；拒答的判据在哪里生效。
4. `common/corpus.py` 的 `LINE_ITEMS` 与 `lookup_item`：数字是怎么从年报切片里取出来的。
5. `serve.py` 与 `multi_agent/page/index.html`：接口与页面回放是怎么串起来的。

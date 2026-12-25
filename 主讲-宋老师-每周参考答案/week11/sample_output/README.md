# sample_output — 本参考答案提前实跑好的样例产物

这里放的是本作业参考答案**在本机实际运行后保留的产物**，方便老师与学生不用先配环境、先花 token，就能直接查看效果与数据。
**所有文件都是真实跑出来的**（真实数据来自 arXiv / Hugging Face Daily Papers / Hacker News 三个免费公开信源；离线样例对比统一标注了 mock）。

---

## 目录里有什么

### 1. `real_live_digest/` —— 真实联网信源 + 真模型生成的日报（推荐使用本模式）

- `digest_2026-12-24.md`：**正式样例日报**。由模型自主阅读 `SKILL.md`、抓取当天真实公开信源、粗筛后按个人口味档案精选写成，并经 `audit_digest.py` 机器审计通过后回写了已推记忆（回写目录在 `state/`，不污染技能正式库）。
- `traj_*.json`：本次运行的完整轨迹（每一步工具名、参数、返回摘要、工具调用次数与轮数、索引与 system token 数、API 累计 prompt/completion token 与**前缀缓存命中数**、总耗时）。
- 其余 `raw_*.json` / `candidates_*.json`：本次抓取的原始数据与粗筛候选池（可拿来自行核对日报里每个数字与链接的来源）。

**复现命令**（在项目根目录 `课后作业/week11_ai_digest_skill/` 下运行）：

```powershell
$env:LLM_API_KEY = "sk-xxxx"      # 或已配置 DEEPSEEK_API_KEY
python main.py --out-dir "sample_output/real_live_digest" --state-dir "sample_output/real_live_digest/state" `
  "帮我生成今天的 AI 前沿日报（关注大模型、Agent 和多模态，信源正常的话不用额外联网搜索）"
```

> 注意：真实联网抓取的内容随当天时间变化，重跑得到的具体条目与模型措辞不会与这份样例逐字相同（这正是「每日跟进」的特性；审计脚本保证的是引用不编造、口径不超窗）。

---

### 2. `compare_tool_vs_rule/` —— 加载与触发方式对比实验数据

由 `python compare_loading.py --live --out-dir sample_output/compare_tool_vs_rule` 生成：

- `compare_live.json`：包含三组实验的完整结构化结果——
  - `progressive_disclosure`：渐进式披露各层 token 实测与多轮累计对比（**表 1**，离线零费用）；
  - `trigger_ablation`：20 道题上三组触发词/匹配器配置的精确率、召回率、F1 与误触漏触明细（**表 2**，离线零费用）；
  - `live_tool_vs_rule`：`--mode tool`（模型自主调 `read_skill`）vs `--mode rule`（harness 按 `triggers` 规则注入正文、执行层禁用 `read_skill`）在 4 个问题上的真模型端到端表现（**表 3**；两组统一走 `--mock` 本地离线样例数据且不挂 `web_search`，排除抓取波动与检索费用）。
- `compare_report.md`：表格化打印版报告。
- `compare_live_runs/`：表 3 每一道题、每一种模式各自的运行输出目录（内含当次生成的日报与状态文件）。

**复现命令**：

```powershell
# 只跑表 1 和表 2（完全离线、不要 Key、零费用）
python compare_loading.py

# 连表 3 一起跑（需要 LLM_API_KEY / DEEPSEEK_API_KEY，消耗模型 token）
python compare_loading.py --live --out-dir sample_output/compare_tool_vs_rule
```

---

## 为什么表 3 的对比要走 `--mock` 数据

做「模型路由 vs 规则注入」对比时，我们要控制变量：**唯一改变的是「技能正文怎么进入模型窗口」**。
如果两组各自去实时联网抓取，某组恰好网络超时或当天实时新内容分布不同，步数和耗时就混入了噪声。
统一用同一份本地样例数据（`--mock`）后，两组看到的候选内容完全一致，测出来的工具调用差异、正文加载差异与完成率差异才干净。

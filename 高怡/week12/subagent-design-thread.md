# Fund Agent 子智能体设计文档（线程方案）

- 文档状态：设计稿（已按审查意见修订）
- 编写日期：2026-12-28
- 方案定位：主进程内通过 daemon 线程执行子智能体；子智能体核心（`subagent/` + `harness/` + `tools/`）与运行环境解耦；**CLI/评测走无头适配器，直接调用 Agent 核心并消费 trace，不依赖 UI**；`service/` 只是 demo 可视化适配层，内存子会话注册表、自动唤醒推送、`/api` 路由均为 UI 专属能力，不属于评测链路
- 关联代码：`harness/agent.py`、`harness/agents/fund_agent.py`、`harness/trace.py`、`service/runtime.py`、`service/app.py`、`service/static/app.js`、`tools/schemas.json`、`tools/registry.py`、`tools/tool_result.py`、`harness/tool_context.py`、`context/manager.py`

---

## 1. 背景与目标

主智能体处理复杂基金问题时，往往需要并行查询多只基金、多个报告期或多个数据源。本设计增加子智能体能力：主智能体通过 `subagent` 工具派发自包含的数据查询任务，立即返回并继续当前流程；子智能体在后台线程执行；完成后无论成功失败都以统一 JSON 信封通知主智能体。UI demo 适配器下子智能体作为独立子会话显示在左侧主会话下方，并在主会话空闲时自动唤醒主智能体回复；CLI/评测走无头适配器，等待子任务收敛后汇总最终回答并输出可用于评测的 trace。二者共享同一套核心子智能体能力，但评测不依赖 UI。

### 1.1 需求清单

| 编号 | 需求 | 设计落点 |
| --- | --- | --- |
| R1 | 用名为 `subagent` 的工具派发子智能体 | `tools/subagent/impl.py` + `SubagentManager`，见第 4、5、8 章 |
| R2 | 同一时间单 session 最多 5 个子智能体，同一用户名下所有 session 最多 8 个 | 管理器锁内两级配额 + 子任务线程全局上限，超限立即拒绝，见第 6 章 |
| R3 | 主智能体派发后继续和用户交流，不阻塞等待 | 派发只登记任务并启动后台 daemon 线程，立即返回 `accepted`，见第 5 章 |
| R4 | 子智能体不能再派发子智能体，只有主智能体能派发 | schema 归属隔离 + 运行期角色/深度校验，见第 8、9 章 |
| R5 | 成功或失败都要向主智能体返回 JSON 信息，结构参考其它工具，失败要具体原因和下一步建议 | 复用统一信封 `{status, content, error_type, tool}`，见第 8 章 |
| R6 | 设计文档放在 `output/subagent` 目录下 | 本文档 `output/subagent/subagent-design-thread.md` |
| R7 | 子智能体相当于新会话，UI 左侧主会话下展示子会话，点击可查看内容 | 内存子会话注册表 + UI 会话树/只读子会话视图，见第 7 章 |
| R8 | 子智能体完成后主动通知主智能体，由主智能体返回结果，不需要主智能体查询 | 核心完成通知 + **统一聚合门控**：所有活跃子任务终态后一次性消费全部未消费通知，由一次子任务汇总运行统一答复；UI 空闲自动唤醒、CLI/评测 headless 同步等待，行为一致，见第 5.4、7.4 节 |
| R9 | 子智能体核心代码放在项目根目录 `subagent/` 下 | 包结构见第 9、10 章 |
| R10 | 子智能体工具由 tool schema 配置，不写死；暂不支持 web_search | `tools/schemas.json` 的 `agents` 矩阵，见第 8、9 章 |
| R11 | 正确处理死锁、线程饥饿、注册表异常清理 | 见第 6.4 节、第 7.2 节 |
| R12 | 子智能体必须输出可用于评测的 trace，并能归属到父会话 | 独立 trace 文件 + 父子关联字段/事件，见第 5.6 节 |

### 1.2 核心边界

- **子智能体会话不落库**：子智能体（`FundSubagent`，`session=False`）不写 `sessions.db` 任何行、不建子智能体表；UI demo 下子会话只存在于服务进程内存注册表中，CLI/评测不创建 UI 子会话投影。
- **主智能体会话必须落库**：主智能体所有运行（用户运行、UI 自动唤醒触发的子任务汇总运行、CLI/评测 headless 汇总运行）都必须按主会话轮次写入 `session_turns`；为此仅为主会话表增加 `turn_kind`、`source_task_ids_json` 两列（向后兼容），不做其他表结构修改。
- **不写 UI 状态文件**：不生成 `live.json`、`events.jsonl`、`result.json`；UI 右侧上下文与交互流只读主进程内存。
- **trace 独立留档**：主智能体与子智能体 trace 都写入 `output/subagent/<safe_parent_session_id>/`（主 trace `main.jsonl`，子 trace `<subagent_session_id>.jsonl` 同目录平铺）；trace 路径和归属只依赖框架字段，不依赖 UI 命名、service API 或内存注册表；UI 不读 trace 文件。
- **评测与 UI 解耦**：评测通过 `python -m eval.cli --eval ...` / eval runner 直接构造 `FundAgent` 运行，不启动 service、不使用 `ChatRuntime`、内存子会话注册表和 `/api/*`；UI 仅用于 demo 演示，不参与判分与评测数据契约；但 UI 与评测共享同一结果聚合门控与统一答复策略。
- **不提供查询工具**：主智能体没有查询子任务状态的工具，只通过完成通知获得结果。
- **只保留线程方案**：不使用独立子进程；服务进程退出时 daemon 线程随进程结束。
- **子智能体工具由 schema 决定**：当前为 8 个基金/财报数据工具，不包含 `web_search`、`subagent`、技能、记忆、历史会话工具。
- **子任务汇总运行不派发子智能体**：汇总运行只消费通知并生成统一汇总答复，不绑定 `subagent`/记忆/历史工具，避免自动汇总链式派发造成循环。

### 1.3 术语定义（全文统一口径）

| 术语 | 精确定义 |
| --- | --- |
| 主会话 | 主智能体 `FundAgent` 所在会话，由 `user_id + parent_session_id` 标识；会话历史落 `session_turns` |
| 主运行 / 主会话轮次 | 主智能体的一次 `run()`（用户运行）或 `run_internal()`（子任务汇总运行），每次运行占一个递增的 `parent_turn_index`（会话内主轮次编号）；主运行总数 = 用户运行数 + 汇总运行数 |
| 用户运行 | 由用户消息触发的 `BaseAgent.run(query)`；只处理用户问题与正常记忆/历史召回，**永不消费/混入子任务通知** |
| 子任务汇总运行 | 由 `run_internal(notifications, parent_turn_index)` 触发的统一汇总运行；在 `aggregate_ready` 为真时由 `try_claim_aggregate_batch(..., handled_turn_index=...)` 一次性预占并消费全部未消费通知，生成一条统一汇总答复；UI 由其自动唤醒调度，CLI/评测由 headless 同步调用 |
| 自动唤醒（auto-wake） | **仅 UI demo 的调度机制**：汇总运行就绪且会话 slot 空闲时，由后台线程/锁交接启动汇总运行；不改变汇总运行内容与门控语义 |
| Headless 适配器 | CLI/评测的无 UI 运行驱动 `subagent/headless.py::run_with_subagents`；同步等待 `aggregate_ready` 后调用与 UI 相同的 `try_claim_aggregate_batch` + `run_internal` |
| 子智能体任务 / `SubagentTask` | 一次 `subagent` 工具派发的后台数据查询任务，核心事实来源（状态、配额、结果信封、通知消费、轮次、trace 路径） |
| 子会话 / `SubagentSession` | **仅 UI demo 的内存注册表投影**，用于左侧会话树和点击查看；不是任务事实来源，服务重启或 TTL 清理即消失，不落库 |
| `safe_parent_session_id` | 父会话 ID 的文件名安全形态：由 `trace_meta.py` 的 `_safe_name(parent_session_id)` 生成（仅保留 `[A-Za-z0-9_.-]`、长度受限；发生替换/截断/为空时追加原值的短 hash，避免不同 case 清洗后碰撞）；用于会话 trace 目录名及 ID 的父会话片段；原始 `parent_session_id` 只写入元数据/DB |
| `task_id` | 任务 ID：`task-<safe_parent_session_id>-t<turn>-d<seq>-<suffix>`，用于任务事实、通知、trace 关联 |
| `subagent_session_id` | 子会话 ID：`sub-<safe_parent_session_id>-t<turn>-d<seq>-<suffix>`，与 `task_id` 共用同一 `turn/seq/suffix`；用于子 trace 文件名、子会话展示、ContextVar `session_id` |
| `parent_turn_index` | **派发轮次**：派发该子任务时所在的主会话轮次编号（ID 中 `t<turn>`）；一旦创建不再改变 |
| `dispatch_seq` | **会话级派发序号**：在 `(user_id, parent_session_id)` 维度从 1 单调递增，由管理器派发锁内原子分配，跨轮连续；（ID 中 `d<seq>`） |
| `handled_turn_index` | **处理轮次**：实际消费该通知并生成最终答复的主会话轮次编号，即对应汇总运行（无重试时为首次汇总运行，发生重试时为最后一次汇总尝试）的 `parent_turn_index`；用户在任务运行期间可能已推进了新的用户轮次，因此 `handled_turn_index >= parent_turn_index`；首次由 `try_claim_aggregate_batch(..., handled_turn_index=...)` 原子写入任务与通知；重试开始前适配器对新轮次重新绑定该批全部任务的 `handled_turn_index`（详见 5.4） |
| 通知 / completion notification | 子任务终态（成功/失败/超时/取消）生成的自包含结果载荷：含 `task_id`、`subagent_session_id`、任务文本、派发轮次/序号、结果信封、失败原因与建议、trace 路径；入队时 `consumed=False` |
| 未消费通知 | 已由 `SubagentManager` 按 `(user_id, parent_session_id)` 保存在核心内存任务/通知表中的、尚未被任何汇总批次预占的通知；不主动丢弃、不过期，计入待消费上限（默认 20）；核心为唯一通知事实来源，UI 适配器与 headless 不各自维护通知队列 |
| 已消费通知 | `consumed=True` 的通知：由 `try_claim_aggregate_batch(user_id, parent_session_id, handled_turn_index)` 整批预占；汇总运行失败重试仍用同批次、不重复入队，仅允许更新该批次的 `handled_turn_index` 与记录重试次数 |
| `active_count` | 某主会话当前仍活跃（`status in {running, cancelling}`，尚未被终结）的子任务数量；正常路径由 runner 在管理器锁内 `finalize_task` 原子标记终态、`active_count` 减少、投递通知并释放配额；强制超时路径由核心 `expire_session_tasks` 在锁内标记终态/`active_count` 减少/投递 timeout 通知，但不立即释放仍存活线程的配额，由该 runner 退出时 `finally` 幂等释放；两条路径都保证 `on_finished` 回调拿到锁外通知且不重复入队 |
| `aggregate_ready` 门控 | 核心统一判定：`active_count(user,parent_session) == 0 && pending_notifications(user,parent_session) > 0`；不满足时不得生成任何子任务汇总答复 |
| 子任务汇总批次 | `try_claim_aggregate_batch(user_id, parent_session_id, handled_turn_index)` 在锁内一次性预占的全部未消费通知，按 `(parent_turn_index, dispatch_seq)` 排序，并原子写入 `handled_turn_index`；同一批只对应一次汇总运行（或其在失败时最多 1 次重试） |
| 统一汇总答复 / 聚合答复 | 一次汇总运行输出的一条主智能体回复；覆盖该批次所有子任务结果；UI 与 CLI/评测内容/顺序一致，不存在先到先答的部分答复 |
| 主 trace / 子 trace | 主 trace：`output/subagent/<safe_parent_session_id>/main.jsonl`（同一主会话多轮追加，含系统事件、工具调用、汇总通知结果与 `final`）；子 trace：同目录 `sub-...jsonl`（一个子任务一个文件） |
| 主会话 DB | `output/memory/sessions.db` 的 `session_turns` 表；每个主运行追加一行（用户运行 `turn_kind="user"`，汇总运行 `turn_kind="subagent_result"`，后者 `source_task_ids_json` 列出消费任务） |
| 上下文压缩 | `compact/compactor.py` 对 `agent.messages` 的压缩：L1 大工具结果占位；L2 用 `session_turns` 重建旧主轮次；不删除 session DB、不影响长期记忆文件与待消费通知 |

---

## 2. 现状分析与架构约束

1. **主循环同步**：`BaseAgent.run()` 是同步循环，工具调用会等待返回；`subagent` 工具必须立即返回，不能等待子智能体完成。
2. **会话锁**：`service/runtime.py` 的 `ChatRuntime` 为每个 `(user_id, session_id)` 维护常驻 `FundAgent` 与 `_Slot.lock`，同一主会话同时只允许一轮运行。子智能体线程不能获取该锁，否则会阻塞主智能体会话。现有 `slot()` 在 `_slots_lock` 内构造 agent；本次不改该行为。
3. **UI 数据来源**：
   - 左侧历史会话来自 `session/store.py` 的会话库（`sessions.db`）；
   - 点击历史会话时，中间消息区从 `/api/sessions/{sid}/turns` 读取已落库轮次；
   - 右侧上下文与交互流来自当前进程内存：`/api/live` 读取 `agent.messages`，事件读取 `TraceRecorder.entries`，不读数据库、不读 trace 文件；
   - 前端通过 `POST /api/chat` 得到 `run_id` 后轮询 `/api/runs/{run_id}`，尚不能发现“系统自动唤醒主智能体”的运行；`openSession()` 目前在 `state.busy` 时直接返回并会停止轮询，需要调整。
4. **工具权限矩阵**：[tools/schemas.json](file:///c:/Users/YiGao/AI_Learning/八斗AI课程/基金服务Agent/tools/schemas.json) 每个工具有 `agents` 字段（agent → transport 列表）；工具后端按 agent/transport 过滤。`BaseAgent` 在 `tool_names=None` 时已经按 `agent_id` 自动过滤工具；`web_search` 当前只配置给 `web`。这应作为子智能体工具配置的唯一来源。
5. **工具信封**：`tools/registry.py` 统一做 agent/transport 归属校验与信封包装；`tools/tool_result.py` 生成 `status` / `content` / `error_type`，但失败建议目前是通用提示，需要支持子任务场景的精确下一步建议；`ToolRejection` 尚未接入 registry。
6. **运行期身份**：`harness/tool_context.py` 目前只有 `agent_id`、`user_id` 的 ContextVar，缺少 `session_id`、主/子角色、派发深度；子线程必须显式设置子作用域，不能沿用主智能体身份。
7. **溯源闸门**：主智能体成功工具返回的 `content` 会进入 `BaseAgent._observations` 供 `GroundingGuard` 检查；子任务结果被主智能体引用时也应加入 observations。
8. **Trace 现状**：`TraceRecorder` 按 agent 实例写 JSONL（`TraceRecorder.path`），文件句柄由 `BaseAgent.close()` 关闭；`BaseAgent` 在 `system` 事件记录 `agent_id`、`user_id`、`session_id`、`tools` 等。需要为子智能体补充路径规范与父子会话归属字段，并在 runner `finally` 中关闭 trace。
9. **失败信息现状**：`BaseAgent.run()` 在异常/模型失败时返回统一用户话术，真实原因记录在 `last_turn_status`、trace 的 `error`/`turn_failed` 事件中；runner 不能直接拿用户可见话术当失败原因，需要从结构化结果中提取。
10. **工具实现位置约定**：所有工具实现位于 `tools/<name>/impl.py`；子智能体核心逻辑放在根目录 `subagent/`，`tools/subagent/impl.py` 只做薄适配。
11. **CLI/评测现状**：`eval/runner.py`、`eval/rag/rag_eval.py`、`eval/web/web_eval.py` 等通过 `python -m eval.cli --eval ...` 运行，直接构造 `FundAgent(tool_mode="function_call", trace_output=...)` 并调用 `agent.run(query)`；trace 写入 `runs/<eval>/<split>/<run_id>/<exp>/<case>.jsonl`（`eval/base.py`）或临时文件；`eval/trace.py::parse_trace` 解析主 trace。整条链路不启动 `service`，没有 `ChatRuntime`、自动唤醒、内存注册表或 `/api`。
12. **CLI/评测缺口**：现有 `BaseAgent.run()` 是单轮同步逻辑，没有“派发后等待子任务、消费通知再汇总”的驱动；`eval/trace.py::parse_trace` 目前只解析单个主 trace 文件，未解析子 trace。需要增加运行环境无关的无头驱动和 trace bundle 读取契约，且评测实验使用子智能体时必须使用 `function_call` 模式、不要用 `tool_names` 把 `subagent` 过滤掉。
13. **UI 与评测的边界**：`service/runtime.py` 的会话锁、调度/自动唤醒、`active_run`、内存子会话注册表、`/api/sessions` 等都属于 demo 展示层（通知列表本身属于核心 `SubagentManager`，见 5.4），不能成为 trace/评测链路的前置条件；评测产物、路径、ID 不得依赖 `output/ui`、service session 前缀或寄存器状态。

---

## 3. 核心设计决策

| 主题 | 决策 |
| --- | --- |
| 工具名 | `subagent`，仅主 agent `fund` 的 `function_call` transport 可见 |
| 执行模型 | 每个已接受任务启动一个独立 daemon 线程执行 `FundSubagent`；不做固定线程池排队，也不创建无上限线程：通过单会话 5、单用户 8、子任务线程全局 32 的准入上限限制子任务线程数量，超限拒绝 |
| 线程上限口径 | 32 仅指子智能体任务线程；主智能体运行、自动唤醒线程不在该计数内；自动唤醒每会话最多一个同时在跑，由会话执行权保证 |
| 派发语义 | 立即返回 `accepted` + `task_id` + `subagent_session_id`，不等待子任务结果 |
| 子智能体实例 | 独立 `FundSubagent` 实例，`agent_id="fund_subagent"`，独立 messages、trace、session_id；不复用主智能体实例 |
| 子智能体工具 | 完全由 `tools/schemas.json` 的 `agents["fund_subagent"]` 决定；代码不 hard code 工具名；当前为 8 个基金/财报数据工具，不含 `web_search` |
| 子会话 | 仅保存在内存的“子会话注册表”中（`SubagentSession`）：父子关系、任务、状态、消息、上下文快照、事件、结果信封；不落库、不写 UI 状态文件；**注册表仅由 UI demo 适配器选用，CLI/评测不创建、不依赖** |
| 事实来源 | `SubagentManager.tasks` 负责任务生命周期、配额、结果信封、完成通知；注册表只是 UI 投影，可清理、可降级，不承载必须保留的结果与配额 |
| 运行环境 | 核心管理器不依赖 UI，并按会话统一保存任务与通知；UI 适配器 `ChatRuntime` 用会话锁 + `on_finished` 回调非阻塞调度自动唤醒；CLI/评测适配器 `subagent/headless.py` 用管理器条件变量无头等待-收敛循环（无锁抢占、无注册表、无 `/api`） |
| UI 展示 | 左侧主会话下缩进展示内存中的子会话及状态；子会话只读，点击查看消息、上下文、交互流（均来自内存） |
| 结果回传 | 成功/失败统一 JSON 信封写入任务对象并由管理器按会话入通知列表（核心唯一事实来源）；UI 适配器主会话空闲自动唤醒、忙碌待交接，CLI/评测 headless 等待收敛后汇总；未消费通知不丢弃不过期；无查询工具 |
| 结果聚合与统一答复 | 核心门控 `aggregate_ready(user,parent_session)`：**仅当该主会话活跃子智能体数为 0 且存在未消费通知**时认为就绪；就绪后由 `SubagentManager.try_claim_aggregate_batch(user_id, parent_session_id, handled_turn_index)` 在锁内一次性预占全部未消费通知（按 `(parent_turn_index, dispatch_seq)` 排序），交给**一次子任务汇总运行**（主智能体 `run_internal`）生成唯一统一答复；不再先到先答，不提前返回部分子智能体结果 |
| 适配器一致性 | **UI 与 CLI/评测共用同一聚合门控和方法**，答复分组完全一致，仅调度方式不同：UI 在会话空闲时自动唤醒（忙碌则交接），CLI/评测 headless 在调用线程等待就绪后同步调用一次 `run_internal`；用户运行永远不消费/混入子任务通知，用户可随时继续交流 |
| 主会话持久化 | 子智能体不写会话库；主智能体所有运行（用户运行、UI 自动唤醒汇总运行、headless 汇总运行）必须按主会话轮次落 `session_turns`（适配器强制提供非空 `agent_id`/`user_id`/`session_id` 且 `session_enabled=True`，不存在可选跳过）；汇总轮 `turn_kind="subagent_result"`、`source_task_ids_json` 记录本轮消费的全部 task_id；不绑定 `subagent`/记忆/历史工具 |
| 并发配额 | 单会话 5、单用户跨会话 8、子任务线程全局 32；管理器锁内原子检查；任务收尾 finalize 锁内幂等释放（先于 `on_finished` 回调），异常由 `finally` 兜底释放；超限立即拒绝，不排队 |
| 超时/取消 | 每任务有 `cancel_event` 与 `deadline`；runner 在模型/工具调用前检查；不额外创建每任务看门狗线程；线程无法强杀，阻塞 I/O 期间任务仍活跃占用配额，调用返回后检查退出并 finalize 释放 |
| 禁止嵌套 | `fund_subagent` schema 不含 `subagent`；运行时校验 `agent_role == "main"` 且 `agent_depth == 0` |
| 错误类型 | 复用 `parameter_error` / `exec_error` / `empty_type`；失败 `content` 必须含具体原因与下一步建议 |
| Trace | 所有会话 trace 统一放在 `output/subagent/<safe_parent_session_id>/`：主 trace 为 `main.jsonl`，全部子 trace 为 `<subagent_session_id>.jsonl`，同目录平铺、不建子智能体子文件夹；trace 内嵌父会话/轮次/派发序号；主 trace 记录派发/结果关联事件；不依赖 UI 命名 |
| 标识与轮次 | `task_id = task-<safe_parent_session_id>-t<turn>-d<seq>-<suffix>`、`subagent_session_id = sub-<safe_parent_session_id>-t<turn>-d<seq>-<suffix>`；`safe_parent_session_id` 统一由 `trace_meta.py` 安全化（原始 ID 仅进元数据/DB）；`turn` 为主会话轮次（含用户轮与内部汇总/headless 轮），由适配器维护；`seq` 为会话级派发序号，由管理器在派发锁内原子分配；suffix 8 位 hex 保证唯一 |
| Trace 路径归属 | 会话目录由 `subagent/trace_meta.py` 统一计算；主/子 trace 文件名及关联字段见第 5.6 节；评测/CLI/UI 均以 `output/subagent/<safe_parent_session_id>/` 作为 trace 输出目录，UI 仍不读 trace 文件 |
| 核心代码位置 | 根目录 `subagent/`：`models.py`、`manager.py`、`runner.py`、`agent.py`、`session_registry.py`、`trace_meta.py`、`headless.py`、`prompts/fund_subagent.md` 等 |

---

## 4. 总体架构

### 4.1 组件职责

| 组件 | 位置 | 职责 |
| --- | --- | --- |
| `subagent` 工具 | `tools/subagent/impl.py` | 读取运行期身份、校验 task、调用管理器；返回 accepted 或拒绝信封 |
| `SubagentManager` | `subagent/manager.py` | 进程单例（运行环境无关）：任务表、按会话的通知列表（唯一通知事实来源）、两级配额与子任务线程上限、启动 daemon 线程、取消、任务事实清理、幂等 `finalize_task`（终态/active_count/配额/通知入队并 `notify_all`）、`is_aggregate_ready`/`try_claim_aggregate_batch`/`rebind_handled_turn`/`wait_for_aggregate_ready` 统一聚合与等待方法、`expire_session_tasks` 超时终结方法、通知投递（通过注入的 `on_finished` 回调交给适配器，不直接依赖 `ChatRuntime`）；含唯一条件变量 `_notify_cond = threading.Condition(_lock)` |
| 子会话注册表 | `subagent/session_registry.py` | **仅 UI demo 适配器可选使用**：在内存维护 `SubagentSession` 投影（状态/消息/上下文/事件/结果）、查询、安全 TTL/数量清理；CLI/评测不创建 |
| `SubagentTask` / `SubagentSession` | `subagent/models.py` | 任务事实模型（核心）与子会话展示模型（UI 投影） |
| 线程执行器 | `subagent/runner.py` | 在子线程设置子作用域、构造 `FundSubagent`、执行、顶层异常兜底、生成结果信封、更新任务事实、按适配器选择更新投影/复制快照、关闭 trace、释放配额 |
| `FundSubagent` | `subagent/agent.py` | 子智能体实现，继承 `BaseAgent`；`session=False`；工具由 schema 过滤；独立 trace 元数据；子提示词 |
| 子智能体提示词 | `subagent/prompts/fund_subagent.md` | 子智能体查询与输出规范（不含联网检索）；文件名必须匹配 `agent_id` |
| 主智能体接入 | `harness/agent.py`、`harness/agents/fund_agent.py` | 压入 session/role/depth/`parent_turn_index` 作用域；`run_internal()` 内部通知运行；结果入 observations；记录派发/结果 trace 事件；向派发上下文提供当前会话 trace 目录与轮次 |
| Trace 路径/元数据 | `subagent/trace_meta.py` | 统一计算 `output/subagent/<safe_parent_session_id>/main.jsonl` 与平铺子 trace 路径；构造子 trace 归属元数据（父会话、轮次、派发序号、父子关联） |
| Headless 适配器 | `subagent/headless.py` | **CLI/评测专用**：直接调用 `FundAgent`，无 UI/service/ChatRuntime/注册表；维护主会话轮次计数器；派发后等待子任务收敛并把通知交给 `run_internal` 汇总，保证评测拿到最终答案与完整 trace |
| UI 运行时适配器 | `service/runtime.py` | **仅 UI demo**：调度交接、自动唤醒主智能体、会话 slot 主运行轮次计数器、合并活跃父会话与内存子会话、子会话 live 读取；不维护通知队列（统一读 `SubagentManager` 任务/通知表）；主 trace 路径改为 `output/subagent/<safe_parent_session_id>/main.jsonl`；可选挂注册表并注入 `on_finished` 回调 |
| UI | `service/app.py`、`service/static/app.js`、`index.html`、`style.css` | 左侧主会话下的子会话树、子会话只读视图、自动唤醒回复发现与展示；不参与评测 |

说明：原方案中的 `runtime_bridge.py` 已取消；核心管理器通过注入的 `on_finished` 回调与具体适配器解耦。**评测链路只依赖核心（Agent、工具、管理器、trace、headless 适配器）和 `eval/` 解析，不依赖 `service/`。**

### 4.2 架构图

```mermaid
flowchart LR
    Entry[输入：用户消息 / 评测用例] --> Adapter[适配器：UI ChatRuntime 或 CLI/Eval Headless]
    Adapter --> Main[主智能体 FundAgent]
    Main -->|tool_call: subagent| Tool[tools/subagent/impl.py]
    Tool -->|身份/参数/配额| Mgr[SubagentManager 单例 运行环境无关]
    Mgr -->|daemon 线程| Runner[subagent/runner.py]
    Runner --> Sub[FundSubagent]
    Sub -->|schema 授予的数据工具| Tools[8 个基金/财报工具]
    Sub -->|"output/subagent/<session>/ 主/子 trace 平铺"| Trace[main.jsonl + sub-*.jsonl]
    Mgr -->|配额内原子分配 dispatch_seq| Tool
    Runner -->|任务事实/结果/通知| Mgr
    Mgr -->|释放锁后回调 on_finished| Adapter
    Runner -.仅 UI 适配器挂载.-> SR[子会话注册表 SubagentSession]
    SR -.上下文/轮次/事件.-> App[service/app.py + UI demo]
    Adapter -.仅 UI 适配器.-> App
```

### 4.3 边界

- 主智能体一轮运行在 UI 适配器中持有 `_Slot.lock`；子线程只使用 `SubagentManager` 锁，不获取主会话锁。CLI/评测 headless 适配器不使用 `_Slot.lock`。
- 子线程不直接修改主智能体 `messages`、`_observations`、`trace`；结果经管理器通知由适配器送回主智能体。
- 子线程的 ContextVar 由 runner 在线程入口显式设置并在退出时恢复。
- 子会话注册表只活在 UI 服务进程内存中；服务重启或注册表清理后不可恢复，不影响 trace/评测。trace 文件独立保留。
- **评测与 UI 解耦**：CLI/评测不导入 `service/`，不创建注册表，不使用 `/api/*`；trace 路径从父 trace 派生，不写入 `output/ui`，ID 不依赖 service 的 `ui-` 前缀。
- **锁与回调边界**：任何锁内不执行 LLM/工具/trace/回调/清理/深拷贝；管理器锁释放后才通知适配器回调（详见第 6.4 节）。

---

## 5. 核心流程

### 5.1 派发流程

派发本身与适配器无关；UI 适配器下主智能体可继续与用户交流，CLI/评测 headless 适配器下由外层驱动等待子任务收敛并汇总最终回答（见第 5.4 节）。下图为 UI 场景示意：

```mermaid
sequenceDiagram
    participant Main as 主智能体
    participant Tool as subagent 工具
    participant Mgr as SubagentManager
    participant Runner as 后台 daemon 线程
    participant Sub as FundSubagent
    participant SR as 子会话注册表
    participant RT as ChatRuntime

    Main->>Tool: tool_call subagent(task)
    Tool->>Tool: 校验 task 非空/长度；校验 role=main、depth=0
    Tool->>Mgr: dispatch(user, parent_session, task, runtime_cfg)
    Mgr->>Mgr: 锁内检查 session<5、user<8、global<32、待处理通知未满
    alt 超限/非法
        Mgr-->>Tool: 拒绝（原因+建议）
        Tool-->>Main: Failed 信封
    else 有额度
        Mgr->>Mgr: 创建 task/子 session_id，占配额，写任务表
        Mgr->>Runner: 解锁后启动 daemon 线程
        Mgr-->>Tool: accepted(task_id, subagent_session_id)
        Tool-->>Main: Success 信封(state=accepted)
    end
    Main-->>RT: 本轮继续/结束，不等待子任务
    Runner->>Sub: 设置子作用域 + 构造 FundSubagent
    Sub-->>Runner: 最终 answer + status
    Runner->>Runner: 生成成功/失败标准信封 + 快照/关闭子 trace（UI 可选投影更新）
    Runner->>Mgr: finalize（锁内：任务终态 + active_count-- + 投递未消费通知 + 幂等释放配额）
    Mgr->>RT: 释放锁后回调 on_finished(parent_session, envelope)（此时 active_count==0）
    RT->>RT: UI：aggregate_ready 时自动唤醒/忙碌待交接；CLI/评测：headless 等待 aggregate_ready 后一次 run_internal
```

### 5.2 子任务状态机

```mermaid
stateDiagram-v2
    [*] --> running: 派发成功并启动线程
    running --> succeeded: 子智能体正常产出回答
    running --> failed: 异常/LLM失败/步数耗尽/空回答/构造失败
    running --> cancelling: cancel_session 标记取消
    cancelling --> cancelled: runner 检查点退出或 expire_session_tasks 强制终结
    running --> cancelled: headless deadline 强制终结
    running --> timeout: 超过 deadline 且协作退出
    running --> timeout: headless expire_session_tasks 强制终结
    succeeded --> [*]
    failed --> [*]
    cancelled --> [*]
    timeout --> [*]
```

- 不设 `queued`：超限直接拒绝，不创建任务。
- 成功判定：`last_turn_status == "ok"` 且最终回答非空。
- 正常终态都经过幂等 `finalize_task`（正常路径显式调用，异常路径由 runner `finally` 兜底调用）：锁内更新任务事实为终态、`active_count` 减少并释放配额（task/会话/用户/全局）、追加未消费通知并 `notify_all`；解锁后调用适配器 `on_finished` 回调；trace 关闭与可选 UI 投影更新在 finalize 前按容错方式执行（失败不阻断 finalize/通知/配额）。headless 总 deadline 的强制终结走 `expire_session_tasks`（标记终态、`active_count` 减少、入队 timeout 通知，但配额留给存活线程退出时释放；不再调用 `on_finished`、不重复通知）。
- 不写 `sessions.db`；UI 适配器下子会话轮次由 runner 写入内存注册表的 `turns` 字段，CLI/评测不生成该投影。

### 5.3 子线程执行细节

0. 派发阶段先确定顺序标识：适配器在当前主智能体运行开始时已维护 `parent_turn_index`；`SubagentManager.dispatch` 在配额检查/占位临界区内按 `(user_id, parent_session_id)` 会话维度原子分配递增的 `dispatch_seq`（第 1 次派发为 1，跨轮连续）；由 `trace_meta.py` 计算 `safe_parent_session_id`，生成 `task_id = task-<safe_parent_session_id>-t<turn>-d<seq>-<suffix>` 与 `subagent_session_id = sub-<safe_parent_session_id>-t<turn>-d<seq>-<suffix>`（共用 8 位随机 suffix），并确定会话目录下的 trace 路径（第 5.6 节）；原始 `parent_session_id` 保留在任务/元数据字段中不参与文件名拼接。
1. runner 压入 ContextVar：`agent_id="fund_subagent"`、`user_id`、`session_id=subagent_session_id`、`role="subagent"`、`depth=1`、`task_id`、`parent_turn_index`、`dispatch_seq`。
2. 仅当 UI 适配器挂载了内存注册表时，创建/更新 `SubagentSession`（初始状态 `running`、`consumed=False`，记录任务文本、父子会话、创建时间）；CLI/评测模式跳过。此步骤失败只记录日志，不阻止任务执行。
3. 构造独立 `FundSubagent`：
   - `agent_id="fund_subagent"`、`default_tool_mode="function_call"`、`default_max_steps=8`；
   - **不传固定 `tool_names` 列表**，工具由 `create_tool_backend` 按 `agent_id="fund_subagent"`、transport `function_call` 从 `tools/schemas.json` 过滤得到；
   - `session=False`、`session_recall=False`、`memory_recall=False`（不写会话库、不注入记忆/历史）；
   - 显式传入 `ContextManager(prompts_dir=PROJECT_ROOT / "subagent" / "prompts", session_recall=False, memory_recall=False)`，避免依赖默认召回开关；提示词文件为 `fund_subagent.md`；
   - trace 输出路径和 trace 元数据见第 5.6 节（必须开启）；主/子 trace 统一写入 `output/subagent/<safe_parent_session_id>/`（主 trace `main.jsonl`，子 trace `<subagent_session_id>.jsonl` 同目录平铺），由 `trace_meta.py` 根据适配器传入的 session id 计算；
   - 模型配置来自父运行快照（`model_mode`、`llm_kwargs` 等），不接受模型参数指定；
   - `grounding_guard` 沿用父配置。
4. 调用 `run_detail(task_text)`；运行期间 runner 在**子线程内**读取 `agent.messages` 与 `TraceRecorder.entries`：CLI/评测只保任务事实与 trace，不复制 UI 快照；UI 适配器把只读副本写入内存注册表：
   - `messages` / 轮次摘要（任务文本 + 最终回答/失败说明）；
   - 上下文快照（复用 `ChatRuntime._context_view` 同等结构）；
   - 事件列表（复制 `TraceRecorder.entries` 增量快照，截断上限见第 7.1 节，供 UI 右侧交互流展示）。
   UI/主线程只读注册表副本，不直接访问子 agent 的可变对象。
5. 每步模型调用前及每次工具调用前检查 `cancel_event` 与 `deadline`；不创建每任务看门狗线程（详见第 6.3 节）。
6. 生成结果与失败原因：
   - 成功：`last_turn_status == "ok"` 且 `answer` 非空，生成成功信封；
   - 失败/耗尽：从 `last_turn_status`、trace 中的 `error` / `turn_failed` 事件和异常摘要提取结构化原因，不能用 `BaseAgent` 返回给用户的统一失败话术当失败原因；分别标注 `failed` / `timeout` / `cancelled` / 空回答；
   - 失败信封必须包含具体原因和下一步建议（见第 8 章）。
7. **顶层异常兜底与资源关闭**：runner 的最外层 `try/except/finally` 覆盖 `FundSubagent` 构造失败、提示词缺失（`FileNotFoundError`）、trace 打开失败、导入失败、运行异常、取消、超时等所有路径：
   - 任何未捕获异常都转为标准失败信封，不得让任务停在 `running` 或跳过配额释放；
   - 收尾顺序（正常路径与异常路径统一调用幂等 `finalize`）：
     1. 生成最终结果信封并复制最后快照（仅 UI 适配器，若 agent 已创建；失败只记日志）；
     2. 更新注册表投影（仅 UI 适配器挂载时；失败只记日志），关闭子 `FundSubagent`/`TraceRecorder`（已创建则 `close()`；失败只记日志），释放对子 agent 的强引用；
     3. **核心终结（幂等）**：在管理器锁内调用 `finalize_task`——若任务尚未被强制终结，则设置任务终态/结果信封/错误类型/`finished_at`、`active_count` 减少、将通知追加到该会话核心通知列表（`consumed=False`、`handled_turn_index=None`）、`_notify_cond.notify_all()`；若任务已被 `expire_session_tasks` 强制终结（`task.terminalized=True`），则**不再改写结果、不重复入队、不改变 `active_count`**；无论哪种路径都在线程即将退出时幂等释放会话/用户/全局配额；释放锁；
     4. 锁外调用适配器 `on_finished(user_id, parent_session_id, payload)`（仅任务首次被正常 finalize 时调用；强制超时已由 `expire_session_tasks` 返回与通知，runner 晚退出不再回调以免重复调度）；回调异常只记日志；
     5. 线程退出；`finally` 再次调用幂等终结/配额释放仅作兜底，不会重复扣减配额、改写结果或重复投递通知（以 `task.terminalized/quota_released` 标记保证）。
   - 注册表更新、快照复制、trace 关闭失败不得阻断 `finalize` 的通知投递与配额释放；若卡在阻塞 I/O，任务尚未 finalize，仍保持活跃并占配额，直到调用返回/自身超时后进入上述收尾。

### 5.4 结果消费：UI 自动唤醒与 CLI/评测 headless 收敛

#### 通知语义（两个适配器共用）

- 子任务终态（成功或失败）都生成统一 JSON 信封，写入任务事实，并由 `SubagentManager.finalize_task` 在同一临界区按 `(user_id, parent_session_id)` 追加到该会话的未消费通知列表；UI 与 headless 都只从该核心列表读取/预占，不各自维护副本。
- **未消费通知永不主动丢弃、不过期**；TTL 只作用于已消费通知/终态投影。
- 每个会话最多保留 `MAX_PENDING_NOTIFICATIONS = 20` 条待消费通知（可配置）。派发前在管理器锁内直接统计该会话未消费通知数，达到上限则 `dispatch` 直接拒绝新派发（`exec_error` + 建议等待主智能体处理完再派发），而不是丢弃历史结果。
- 通知列表中的每条通知绑定 `task_id`；任务事实在通知消费前不清理。`SubagentManager` 用唯一条件变量 `_notify_cond = threading.Condition(self._lock)`：`finalize_task`/`expire_session_tasks`/`rebind_handled_turn` 等状态变化在锁内 `notify_all()`，headless 等待方在锁内重新检查门控后决定是否 claim；UI 不用条件变量等待，只靠 `on_finished` 回调调度。
- **通知对象精确结构（管理器内存）**：

```json
{
  "task_id": "task-a1b2c3d4e5f6-t2-d1-7f3a9c21",
  "subagent_session_id": "sub-a1b2c3d4e5f6-t2-d1-7f3a9c21",
  "parent_user_id": "<user_id>",
  "parent_session_id": "a1b2c3d4e5f6",
  "parent_turn_index": 2,
  "dispatch_seq": 1,
  "handled_turn_index": null,
  "task_text": "查询 005196 近一年业绩和最新持仓",
  "status": "succeeded",
  "error_type": null,
  "envelope": {"status": "Success", "content": "{...}", "error_type": null, "tool": "subagent"},
  "trace_file": "sub-a1b2c3d4e5f6-t2-d1-7f3a9c21.jsonl",
  "elapsed_s": 12.4,
  "finished_at": "2026-12-28T10:20:31",
  "consumed": false,
  "attempts": 0
}
```

- 任务终态生成 `envelope` 时还不知道处理轮次，`handled_turn_index` 初始为 `null`；`try_claim_aggregate_batch` 预占时写入首次汇总轮次，`rebind_handled_turn` 重试时更新为最后一次尝试轮次；`trace_file` 只存相对会话目录的文件名。失败通知的 `envelope` 与成功通知一样是标准外层 JSON 信封，`envelope.content` 按工具结果格式包含具体原因与下一步建议（可为文本），结构化状态由通知对象的 `status`/`error_type`/`envelope.status` 提供。

#### 适配器划分

| 适配器 | 使用场景 | 结果消费方式 |
| --- | --- | --- |
| `ChatRuntime`（`service/runtime.py`） | 仅 UI demo | 不保存通知副本；核心 `finalize_task` 入队并释放锁后回调 `on_finished`，适配器按门控非阻塞抢 `slot.lock` 调度交接 + 自动唤醒主智能体；用户运行与自动运行共用会话锁；slot 维护主会话轮次计数器，每次用户运行/自动运行开始时 `parent_turn_index += 1` 并传入运行上下文 |
| Headless（`subagent/headless.py`） | CLI / 评测（`eval/*`、`python -m eval.cli`） | 不启动 service、不创建注册表、不使用 `slot.lock`；维护主会话轮次计数器；外层驱动调用 `SubagentManager.wait_for_aggregate_ready(...)`（基于核心条件变量）等待子任务收敛，按批 claim 通知交给 `run_internal` 汇总，直到无活跃任务/无未消费通知 |

核心 `SubagentManager` 只负责通知/回调，不感知适配器；CLI/评测不得因为未使用 UI 而无法消费子任务结果。

**轮次与派发序号约束（两适配器共用）：**

- `parent_turn_index` 从 1 开始，覆盖主会话用户轮次与内部汇总轮次（UI 自动唤醒 / `run_internal`、headless 收敛轮次）；不使用 `round_turns` 反推轮次，因为它是落库成功后才回填的索引，主运行开始派发时还没有该值；UI slot / headless 适配器在运行开始时维护独立计数器。
- `dispatch_seq` 在管理器派发锁内分配，保证同轮并发派发和跨轮派发序号唯一且连续；重试/重新派发分配新序号和新 suffix，不复用旧任务 ID。
- 两者是进程内会话状态；服务重启/session slot 重建后从新起点计数，但 8 位随机 suffix 保证 ID 与文件名不冲突；权威归属与顺序仍以主 trace 事件时间戳、主 trace 关联事件和子 trace 元数据字段为准，不依赖解析 ID 排序。

#### 统一结果聚合门控（UI 与 CLI/评测共用）

**核心规则：** 每个主会话维护两个计数：`active_count`（`status in {running, cancelling}`、尚未执行终态 finalize 的子任务数）和 `pending_notifications`（未消费通知数）。只有同时满足：

```text
aggregate_ready(user_id, parent_session_id) :=
    active_count(user_id, parent_session_id) == 0
    and pending_notifications(user_id, parent_session_id) > 0
```

才允许触发**子任务汇总运行**；触发时由核心方法 `SubagentManager.try_claim_aggregate_batch(user_id, parent_session_id, handled_turn_index)` 在管理器锁内一次性预占全部未消费通知（`consumed=True`、记录本批 `handled_turn_index`），按 `(parent_turn_index, dispatch_seq)` 排序成唯一批次。**无论 UI 还是 CLI/评测，都使用同一方法、同一判定、同一排序，不存在 UI 一种答复行为、ctl 另一种答复行为。**

**`handled_turn_index` 的确定协议（两适配器相同）**：适配器维护主会话轮次计数器 `current_parent_turn_index`；调度前先计算候选下一轮 `next_turn = current_parent_turn_index + 1`（先不提交），调用 `try_claim_aggregate_batch(user_id, parent_session_id, handled_turn_index=next_turn)`；返回批次成功才提交 `current_parent_turn_index = next_turn` 并用该轮次运行 `run_internal`；返回 `None` 时不推进计数器、不做答复。

- **用户运行（user run）永远不消费、不混入子任务通知**：用户随时可发消息，主智能体只处理用户本轮问题；即使此时已有旧子任务完成，也要等本会话全部活跃子任务终态后，由独立的汇总运行统一答复。
- **UI 自动唤醒**：仅当 `aggregate_ready` 为真且会话空闲时自动启动一次汇总运行；若会话忙（用户运行中）则只做标记，等当前运行结束的 `finally` 立即交接汇总运行（优先于新用户消息，避免通知饥饿）；用户仍可在子任务运行期间连续对话，用户运行与子任务并行但互不混答。
- **CLI/评测 headless**：初始 `agent.run(query)` 后，在调用线程等待 `aggregate_ready`（内部等价于等 `active_count==0` 且收集完通知；总 deadline 到达则取消剩余任务并补 `cancelled`/`timeout` 终态通知），然后调用一次 `run_internal`；与 UI 自动唤醒消费完全相同的批次与提示词。
- **不做“先到先答”**：A、B 两个子任务中 B 先完成、A 仍运行，B 的通知只入队，不提前答复；A 终态（成功/失败/超时/取消）后 `active_count=0`，一次汇总答复同时覆盖 A、B，按 `(parent_turn_index, dispatch_seq)` 排序依次说明。
- **跨轮新旧任务**：第 1 轮派发 A，用户第 2 轮派发 B，`active_count` 统计 A+B；期间用户第 3 轮仍可正常提问并得到只针对用户问题的回答；A/B 都终态后一次汇总答复覆盖两者，旧 A 不会被当作新问题答案，`parent_turn_index` 保留各自派发轮次，`handled_turn_index` 为该汇总运行轮次。
- **超时/取消也参与聚合**：子任务超时、取消、步数耗尽、空回答都生成失败信封并视为终态，会降低 `active_count`；若它们是最后终态，同样触发一次统一汇总，由主智能体说明成功与失败结果及建议。
- **汇总运行失败**：仍按既有失败重试上限（最多重试 1 次）处理；最终失败时不无限重试，但任务事实/trace 保留；不发生“部分子任务自动答复”。

#### 新旧任务混合与跨轮结果处理

典型场景：第 1 轮主智能体派发子智能体 A 查询旧任务，主会话未等待继续；用户第 2 轮又派发子智能体 B 查询新任务；A、B 可能以任意顺序完成，A 的结果可能在用户已经关注 B/新问题时才到达。设计和处理规则：

1. **任务相互独立，不按“当前任务”覆盖旧任务**
   - 每个子任务有独立 `task_id`、`subagent_session_id`、状态与配额；A/B 各自运行、各自占用/释放配额，A 完成后释放配额但旧子会话历史和 trace 保留到 TTL/清理；B 派发不受已完成 A 影响。
   - A 与 B 的通知独立入队、独立标记 `consumed`，不互相覆盖；未消费通知不丢失、不过期；派发背压只按待消费通知数量控制（最多 20 条）。
   - 旧任务已终态但未消费期间，若新任务派发导致待消费通知达到上限，新派发直接拒绝（原因+建议），不会丢旧通知。
2. **区分“派发轮次”和“处理轮次”**
   - `SubagentTask` 记录 `parent_turn_index`（派发时轮次，也是 ID 中的 `t`）与 `handled_turn_index`（主智能体实际消费并回复该结果的汇总运行轮次）；通知载荷、主 trace 的 `subagent_result`/`subagent_notification` 同时带这两个字段。
   - A 派发于第 1 轮、若在第 3 轮（用户第 2 轮之后）的汇总运行中被消费，则 `parent_turn_index=1`、`handled_turn_index=3`；不会把旧结果标成第 3 轮派发。
   - 通知载荷必须自包含：包含 `task_id`、子会话 ID、派发轮次、派发序号、原任务文本 `task`、完整结果信封/失败原因，不依赖主智能体历史消息中仍保留旧 tool_call（避免上下文压缩后无法对应）。
3. **统一汇总答复内容**
   - 一次汇总运行可能包含多个轮次、多个子任务的结果；提示词按 `(parent_turn_index, dispatch_seq)` 分组/排序，并要求主智能体逐项说明“第 X 轮派发的任务 `<task_id>`：结论/失败原因与建议”，不得把旧结果冒充用户最新问题答案。
   - 若结果尚未全部返回，不生成中间答复；用户期间的问答由用户运行独立完成，与子任务结果不在同一条消息中混排。
   - 汇总运行仍禁止派发新子智能体；若结果需要继续查询，主智能体只向用户说明，等待下一轮用户指令，不自动派发形成链。
   - UI 汇总回复气泡带 `trigger_parent_turn_index`（派发轮次集合或首轮）和 `handled_turn_index` 来源标注，例如“第 1、2 轮子任务统一汇总结果”，不显示为普通用户消息气泡。
4. **UI 子会话共存**
   - 同一主会话下旧子会话（已完成/失败）与新子会话（运行中）同时显示，按 `(parent_turn_index, dispatch_seq)` 升序排列或按轮次分组，不因新派发覆盖旧项；每项显示状态标签和 `t<turn>-d<seq>`。
   - 点击旧子会话查看其终态回答/失败说明，点击新子会话查看运行中内容；旧项 TTL 清理后旧子会话打开返回已清理提示，不影响新任务。
5. **Trace 与评测归属**
   - `subagent_dispatch` 在派发轮次写入主 trace；`subagent_result`/`subagent_notification` 在汇总处理轮次写入，带 `parent_turn_index` 与 `handled_turn_index`；子 trace 元数据保留派发轮次。
   - 评测 bundle 可按派发轮次分组、按处理轮次观察跨轮交付与延迟；旧任务晚到不会被归到新任务的轮次。若服务重启丢失活跃旧任务，通知不会补发（已知限制，见第 11.2 节）。
6. **清理边界**
   - 旧任务终态 + 已消费后才允许 TTL/数量清理；新任务活跃或旧通知未消费时不清理对应任务/注册表项；清理旧项不删除 trace，不影响新任务配额和子会话。

#### UI 适配器：锁顺序与调度协议（仅 UI demo）

固定锁顺序：**`slot.lock` → `manager._lock`** 与 **`slot.lock` → `registry._lock`**（后者仅 UI 适配器在已持有执行权时做短投影更新）；禁止反向；管理器锁内绝不调用运行时回调、不获取 `slot.lock`、不获取注册表锁；注册表锁内不获取 `slot.lock`/管理器锁；子线程更新注册表投影时在释放管理器锁后单独获取注册表锁（不持有其它锁）。通知列表由 `SubagentManager._lock` 保护，不再存在独立的 UI 通知队列锁。

1. **子任务完成入队（子线程）**
   - runner 在管理器锁内执行幂等 `finalize_task`：更新任务终态、`active_count` 减少、释放配额、追加未消费通知到核心通知列表并 `notify_all()`；释放 `_lock` 后调用 `ChatRuntime.on_subagent_finished(...)`；
   - `on_subagent_finished` 不持有任何锁；调用 `SubagentManager.is_aggregate_ready(user_id, parent_session_id)`（短暂拿管理器锁读取门控状态）判断；为假（仍有其他活跃子任务）则**直接返回，不获取 `slot.lock`、不唤醒**；
   - 为真才调用 `_try_schedule(slot)`：非阻塞尝试 `slot.lock.acquire(blocking=False)`，失败说明主会话正在运行，直接返回（由正在运行者的 `finally` + 释放后兜底重试负责调度）；获取成功进入调度交接。
2. **调度交接（获得执行权的线程）**
   - 获取 `slot.lock` 后，计算 `next_turn = slot.parent_turn_index + 1`，调用 `SubagentManager.try_claim_aggregate_batch(user_id, parent_session_id, handled_turn_index=next_turn)`：管理器锁内复核 `active_count==0 && pending>0`，若成立则一次性预占全部未消费通知（`consumed=True`，并将 `handled_turn_index=next_turn` 原子写入每条任务/通知），按 `(parent_turn_index, dispatch_seq)` 排序；返回 `None` 表示不满足门控，不推进计数器、释放锁退出。
   - 返回批次成功，提交 `slot.parent_turn_index = next_turn`；UI 适配器此时调用 `registry.mark_consumed(batch_task_ids)`（仅 UI 投影，失败只记日志，不影响任务事实）；启动**子任务汇总运行** `run_auto(notifications, parent_turn_index=next_turn)`，**由该线程持有/负责释放 `slot.lock`**（锁交接）；当前线程不再释放；若线程启动失败，回滚批次为 `consumed=False` 且 `handled_turn_index=None`、恢复原计数器、调用 `registry.mark_unconsumed(batch_task_ids)` 回滚投影、释放 `slot.lock`，然后最多再调用一次 `_try_schedule(slot)` 作为兜底（仍失败则记录告警，通知保持未消费，后续用户请求或新终态事件会再次触发，不无限递归）；
   - 汇总运行结束（无论成功失败）后：若失败/空回答且未达到 `MAX_AUTO_RETRY=1`，**保持当前执行权不释放 `slot.lock`**，在当前线程内分配新 `parent_turn_index`、`rebind_handled_turn`、同批重跑 `run_internal`；重试成功或次数耗尽后，才在 `finally` 中按同一门控检查是否又有可汇总通知（正常不会有：汇总运行禁止派发子任务；防御性兜底），有则继续交接，否则释放 `slot.lock` 并在释放后再调用一次 `_try_schedule(slot)` 兜底；任何异常路径都必须最终释放锁。
3. **用户运行（不合并通知）**
   - 用户 `start_run` 先尝试非阻塞获取 `slot.lock`；获取成功后本轮 `parent_turn_index += 1`，**不读取/消费子任务通知，不注入子任务结果**，只处理用户本轮消息并执行正常记忆/历史召回；
   - 用户运行 `finally` 中：若仍持有 `slot.lock` 且 `aggregate_ready` 为真，直接交接汇总运行（汇总运行优先于下一个用户请求）；若门控不满足则释放 `slot.lock`；**释放锁之后必须无条件再调用一次 `_try_schedule(slot)`（非阻塞抢锁 + 管理器锁内复核门控）**。这是消除“丢失唤醒”竞态的必要步骤：若用户在持锁期间检查门控为假，随后最后子任务在释放锁前完成且回调抢锁失败，释放后的这次兜底调度会立刻发现 `aggregate_ready` 并接管；若已被其他线程调度或仍未就绪则安全返回；
   - 若汇总运行持有 `slot.lock`，用户请求按现有语义返回 409（提示稍后重试），不排队等待；
   - 因此用户随时可以继续对话，但子任务结果始终由独立汇总运行统一答复，不会混入用户问答。
4. **消费标记与失败处理**
   - 通知批次在 `try_claim_aggregate_batch` 成功时即标记为 `consumed`（预占），保证同一通知不会被第二次投递/重复回复；UI 投影的 `SubagentSession.consumed` 仅在批次预占成功后同步为真；
   - 汇总线程启动失败回滚批次为未消费且 `handled_turn_index=None`（见上）；
   - 汇总运行失败/空回答最多自动重试 `MAX_AUTO_RETRY = 1` 次：重试仍使用原批次 `consumed=True` 的通知，不重新入队、不重复消费；每次尝试都是一个新的主运行轮次（`parent_turn_index` 递增、各自按第 5.7 节要求尝试落库，失败轮 `status="error"`、重试成功轮 `status="ok"`，两轮 `query` 内部标记与 `source_task_ids_json` 相同但 `turn_index` 不同）；**重试前适配器分配新轮次 `retry_turn = current_parent_turn_index + 1`（UI 在仍持有 `slot.lock` 的当前自动运行收尾中提交计数器，headless 同步递增；期间不释放执行权、不重新 claim），调用 `SubagentManager.rebind_handled_turn(batch_task_ids, retry_turn)` 把该批任务与通知的 `handled_turn_index` 原子更新为重试轮次，再执行 `run_internal(notifications, parent_turn_index=retry_turn)`**；主 trace 保留每次尝试的结果事件，评测以最后一次尝试为准；最终失败时 `consumed` 保持为真、`handled_turn_index` 为最后一次失败尝试轮次，记录失败运行态供 UI 查看，不无限重试，也不修改子任务原始结果与子 trace；
   - `consumed=True` 且超过 TTL 后，任务事实与注册表投影可被安全清理（见第 7.2 节）。

#### 内部运行 `run_internal`（两个适配器共用规则）

- 与普通 `run()` 共用模型、工具循环、压缩、溯源闸门与 trace；**共享同一主智能体实例与 `agent.messages` 历史**，运行开始时与 `run()` 一样重置 compactor usage 基线、绑定 session、刷新 `messages[0]` 主提示词并记录本轮 `system` trace；`round_turns` 追加占位 `None` 并在本轮写库成功/失败处理中按第 5.7 节回填或保持 `None`；不重置 messages 历史，不新建主 agent；
- **不绑定 `subagent` 工具**：内部运行的工具白名单从 schema 可见工具中排除 `subagent`，避免自动唤醒/收敛汇总再次派发子任务造成自动循环；同时排除 `memory_write`/`memory_search`/`session_search` 等记忆/历史工具，内部汇总轮次不写长期记忆、不主动召回历史（详见第 5.7 节）；是否需要失败重试由主智能体回复用户后的下一轮对话决定；
- **`agent.messages` 精确构造顺序（保证与 L2 `same_query` 匹配，不允许含糊）**：
  1. `run_internal` 与普通运行一样先刷新 `messages[0]` 的 `SystemMessage`（保留主提示词，但本轮 `ContextManager.refresh` 用 `memory_recall=False`、`session_recall=False` 参数，偏好仍注入）；
  2. **恰好追加一条 `HumanMessage(content=internal_event_marker)`**，其文本必须与将写入 `session_turns.query` 的紧凑内部事件标记**逐字符相等**；不得再追加第二条 `HumanMessage`（`compact/compactor.py` 以每个 `HumanMessage` 为一轮起点，多追加会破坏轮次对齐）；
  3. 紧接追加一条**内部上下文 `SystemMessage`**（标记为内部事件块），其中包含本批全部通知的自包含载荷：每条带 `task_id`、`subagent_session_id`、任务文本 `task`、原派发轮次 `parent_turn_index`、派发序号 `dispatch_seq`、处理轮次 `handled_turn_index`、完整结果信封（成功 `answer` 或失败原因+建议）；通知载荷不进入 `HumanMessage`、不写入 `session_turns.query`；UI 只按内部事件元数据渲染，不把它当普通用户消息；
  4. 之后与普通循环一致追加 `AIMessage` / `ToolMessage`，直到产出汇总回复；该轮是整个 `agent.messages` 当前最后一轮（L2 永远不会重建当前轮），旧汇总轮被 L2 压缩时重建为 DB 标记 `HumanMessage` + 汇总 `AIMessage`，属于预期效果；
  5. 通知载荷不依赖历史消息中旧 tool_call 仍存在；即使主上下文被压缩，当前轮临时 `SystemMessage` 仍完整保留在本次汇总运行中，直到该轮成为历史并被 L2 按 DB 摘要替换。
- **内部汇总轮次必须落库**：`run_internal` 无条件按主运行落库，以 `turn_kind="subagent_result"`、`source_task_ids_json=[已消费 task_id 列表]` 追加一条主会话轮次记录（`query` 存内部事件标记，`answer` 存主智能体回复），并回填 `round_turns` 的 `turn_index`；适配器必须提供非空 `agent_id`/`user_id`/`session_id` 且 `session_enabled=True`；不存在 `persist=False` 或可跳过入库的内部主运行；子智能体自身不写任何会话库行（详见第 5.7 节）；
- 成功结果 `content` 加入本轮 `_observations`，保证引用子任务数字通过 GroundingGuard；
- trace 记录内部事件类型（如 `subagent_notification`），UI 不将其当作普通用户消息气泡；
- 每次 `run_internal` 都向同一父 trace 文件追加事件与新的 `final` 事件；评测解析主 trace 时以最后一次 `final` 为最终回答；
- 内部汇总回复同时存在于主内存消息栈、运行态和主会话 DB（带 `turn_kind` 标记）；UI 刷新历史会话时可按内部事件样式恢复，不再只依赖进程内存。

#### CLI/评测 Headless 适配器（无 UI）

`subagent/headless.py::run_with_subagents(agent, query)` 用于 CLI 和 `eval` 的无头运行，完全不依赖 `service`。当前按“一个用例/一次调用一个独立会话”设计；若上层需要在同一 `session_id` 上连续执行多轮用户查询，必须由上层保留并传入同一个 `agent` 实例、`session_id` 与 `parent_turn_index` 计数器（不能每次重置为 1），否则会产生重复 `t1` 且主会话消息历史不衔接：

**答复策略（与 UI 完全一致）：** UI 与 CLI/评测都遵循同一 `aggregate_ready` 门控和一次统一汇总策略，不在 UI 做“先到先答”；区别仅是 UI 在空闲时异步自动唤醒、CLI/评测 headless 在调用线程同步等待。两者最终都等本会话全部活跃子任务终态（或总超时补取消终态）后，消费全部未消费通知，只生成一条统一答复。

1. 为本次主会话预先生成/接收唯一 `session_id`（建议本身就是文件名安全字符，如 `eval-<case_id_hash>`；不安全的原始 ID 由 `trace_meta.py` 安全化并保留原始值于元数据），把主 trace 指向 `output/subagent/<safe_parent_session_id>/main.jsonl`，并把 `session_id`/非空 `user_id` 传给 `FundAgent`；初始化 headless 主会话轮次计数器 `parent_turn_index = 1` 并注入本次运行上下文（ContextVar/运行配置），再调用 `agent.run(query)` 执行主智能体首轮（因此派发 ID 的 `t1` 一致）；首轮返回后若 `active_count==0 && pending_notifications==0`，直接返回答案；若 `active_count==0 && pending_notifications>0`（子任务在首轮返回前已全部终态），跳过等待直接进入第 3 步 claim+汇总。
2. 若存在活跃子任务：在 headless 调用线程中调用 `SubagentManager.wait_for_aggregate_ready(user_id, parent_session_id, timeout=remaining_deadline)`（内部基于 `_notify_cond = Condition(_lock)` 在管理器锁上等待并循环复核门控，允许虚假唤醒；不轮询空转），等待带总 deadline（总 deadline 从首轮 `agent.run(query)` 返回后开始计时，首轮自身模型超时由主 LLM 配置控制）；先完成的任务只保留在核心通知列表、不提前 `run_internal`；持续等待直到 `active_count==0`（即所有活跃子任务进入成功/失败/超时/取消终态）或到达总 deadline。等待期间不获取任何 `slot.lock`，不使用内存注册表、`active_run` 或 `/api`。
3. `aggregate_ready` 为真后，计算 `next_turn = parent_turn_index + 1`，调用 `SubagentManager.try_claim_aggregate_batch(user_id, parent_session_id, handled_turn_index=next_turn)` 一次性预占全部未消费通知（与 UI 调用的同一核心方法），按 `(parent_turn_index, dispatch_seq)` 排序；成功则提交 `parent_turn_index = next_turn` 并调用**一次** `agent.run_internal(notifications, parent_turn_index=next_turn)` 统一汇总；若返回 `None` 则回到等待步骤，不推进计数。主智能体产出单一最终回答，trace 追加到同一 `main.jsonl`；汇总轮次按第 5.7 节总是以 `turn_kind="subagent_result"` 落主会话库；随后确认无活跃任务/无未消费通知（内部运行不能派发新子任务，正常一次收敛）。
4. 总 deadline 到达仍有活跃任务时，停止等待并调用 `cancel_session(user_id, parent_session_id)` 设置剩余任务取消标记，再调用核心 **`expire_session_tasks(user_id, parent_session_id, reason="timeout"|"cancelled")`**：管理器锁内对所有仍非终态任务一次性生成 `timeout`/`cancelled` 失败信封、标记 `task.terminalized=True`、`active_count` 减少、将这些通知入队并 `notify_all()`，但**不释放其线程配额**；随后按门控 claim 整批（已完成结果 + 强制超时通知），一次 `run_internal` 统一说明已获得结果和未完成部分。仍在阻塞 I/O 的子线程返回到 `run_outer` 收尾时看到 `terminalized=True`，只关闭 trace 并幂等释放配额、**不覆盖结果、不重复投递通知、不再触发回调**；主 trace 记录超时原因，评测据此判失败/未完成，不返回中间部分答案冒充最终答案。
5. 消费标记、通知背压上限、失败重试上限（`MAX_AUTO_RETRY = 1`）与 UI 适配器一致：首次汇总失败/空回答后，headless 在调用线程内递增 `parent_turn_index`、调用 `rebind_handled_turn` 更新批次 `handled_turn_index`、不重新 claim，再执行一次 `run_internal`（同批同 query，独立落库），失败尝试与重试尝试组成一次内部汇总收敛（`MAX_HEADLESS_ROUNDS = 2` 即首次+最多 1 次重试）；headless 驱动由单个调用线程等待，不创建额外每通知线程。
6. 评测入口（`eval/runner.py`、`eval/*/run_one` 或 CLI ctl）在启用子智能体时改用 `run_with_subagents`，并保证使用 `tool_mode="function_call"`、不通过 `tool_names` 把 `subagent` 过滤掉。
7. 每条评测用例结束前确认该父会话无活跃子任务/未消费通知；若超时退出仍有活跃任务，先 `cancel_session` + `expire_session_tasks(..., reason="cancelled")` 终结结果与通知，再在有限 grace 内等待线程退出以回收全局配额；超过 grace 仍未返回的 daemon 线程不再等待（避免评测卡死），由于下一条用例使用独立 `session_id` 不会被其迟到 trace/结果污染，但该线程在返回前仍占用全局 32 配额，属已知限制（第 11.2 节）。
8. `run_with_subagents` 整体包在 `try/finally` 中：即使 `agent.run(query)` 异常、等待/claim/`run_internal` 抛错，也在 finally 对本会话调用 `cancel_session` + `expire_session_tasks(..., reason="cancelled")`（幂等，仅作用于本会话非终态任务），避免残留活跃任务/未消费通知或配额泄漏；不吞掉原始异常，原始异常仍向评测入口抛出并记录 trace。

#### 不提供查询工具

主智能体没有查询子任务状态的工具；结果只通过完成通知 / `run_internal` 汇总获得；UI 下过程可在子会话查看，CLI/评测下通过 trace 查看。

### 5.5 取消与超时

| 触发 | 行为 |
| --- | --- |
| 主智能体单轮失败（LLM/框架异常） | 主会话仍存活，子任务继续运行；`active_count` 归零后由 UI 自动唤醒或 headless 触发统一汇总运行；用户运行失败本身按主会话轮次落库失败状态（若有失败说明） |
| 主会话关闭/删除/显式取消（预留接口） | 当前服务没有会话关闭 API，本项作为预留能力：调用 `SubagentManager.cancel_session(user_id, session_id)` 设置该会话全部运行任务的 `cancel_event`；线程在步间检查点退出并生成 `cancelled` 信封，经 `finalize` 入队通知并释放配额 |
| 单任务超时（默认 180 秒） | runner 在步间/工具调用前检查 `deadline`，超时后退出并生成 `timeout` 信封；不额外创建看门狗线程。若卡在阻塞 I/O，则等该调用返回/超时后退出；若 headless 总 deadline 先到，由 `expire_session_tasks` 强制终结结果/通知，线程返回后只释放配额与关闭 trace |
| 服务进程退出/崩溃 | daemon 线程随进程结束，OS 回收资源；内存任务/子会话全部消失；已写 trace 文件保留 |
| 服务重启 | 内存任务/子会话注册表为空，活跃子任务丢失且不再补发通知；主会话历史轮次（含已落库的 `subagent_result` 汇总轮）与 trace 文件保留；“历史 running 任务”不会残留显示 |
| CLI/评测进程提前退出 | daemon 线程随进程结束；未完成子任务 trace 可能不完整；headless 驱动应在返回前等待收敛/超时并记录，评测正常流程不得在子任务活跃时提前 `close()` 进程 |

说明：线程无法被强杀；本方案承诺不会无限泄露（受配额/子任务线程上限约束，任务未进入 finalize 前仍活跃并占用额度），但不承诺服务存活时立即终止卡在阻塞 I/O 的线程。LLM/工具调用均应配置合理超时，避免无限阻塞；调用返回后 runner 在检查点识别超时/取消并进入 finalize 释放配额。

### 5.6 会话 trace 目录、轮次归属与评测契约（核心能力，不涉及 UI）

`session=False` 只表示不写会话库，**不关闭 `TraceRecorder`**。trace 是 CLI/评测与调试的核心产物：子智能体必须写完整 trace；评测通过 `eval/` 直接读取 trace 文件，不经过 UI、`service/`、`ChatRuntime` 或内存注册表。UI 仅用于 demo，仍只展示内存事件副本，不读 trace 文件。

#### 统一目录布局：每会话一个文件夹，主/子 trace 平铺

所有会话（UI demo / CLI / eval）的 trace 统一放在 `output/subagent/` 下，每个主会话一个文件夹，主智能体和全部子智能体 trace 都放在该会话文件夹内，**不再为子智能体创建子文件夹**：

```text
output/subagent/
└── <safe_parent_session_id>/
    ├── main.jsonl                                      # 主智能体 trace（同一会话多轮追加）
    ├── sub-<parent_session>-t<turn>-d<seq>-<suffix>.jsonl
    ├── sub-<parent_session>-t<turn>-d<seq>-<suffix>.jsonl
    └── ...
```

规则：

- `TRACE_BASE = PROJECT_ROOT / "output/subagent"`；
- 会话目录 = `TRACE_BASE / safe_parent_session_id`；`safe_parent_session_id = _safe_name(parent_session_id)`，规则：仅允许 `[A-Za-z0-9_.-]`，非法字符替换为 `_`，长度上限 64；若清洗后有字符被替换/被截断/原值为空，则追加 `-<sha256(原始 parent_session_id) 前 8 位 hex>` 防碰撞；原始 `parent_session_id` 写入 trace 元数据与 DB，不直接参与目录/文件名；不按用户再分层，也不为子智能体建专用子目录；
- 主 trace 文件固定为 `<session_dir>/main.jsonl`；`TraceRecorder` 已使用追加模式（`"a"`），同一会话的用户轮次、UI 自动唤醒/`run_internal` 轮次、headless 收敛轮次都追加到该文件；
- 子 trace 文件固定为 `<session_dir>/<subagent_session_id>.jsonl`，与 `main.jsonl` 同级平铺；文件名本身包含父会话、轮次、派发序号和随机后缀，可在会话目录中直接识别；
- 路径计算统一收口到 `subagent/trace_meta.py`；UI、CLI、评测适配器都需在创建主智能体前确定 `session_id` 并传入，不允许出现无 `session_id` 的落盘（即使 `session=False`，适配器也要生成会话级 trace 标识）；
- 旧的主 trace 位置（UI 旧 trace 目录、eval 的 `runs/.../<case>.jsonl`、临时 trace 路径）不再作为会话 trace 的规范路径；`TraceRecorder` 仍只接收显式 `trace_output`，由适配器统一指向 `output/subagent/<safe_parent_session_id>/main.jsonl`；
- trace 文件不随内存注册表/任务事实清理删除，评测清理另行配置。

示例（父会话 `a1b2c3d4e5f6`，第 2 轮第 1 个派发）：

```text
output/subagent/a1b2c3d4e5f6/main.jsonl
output/subagent/a1b2c3d4e5f6/sub-a1b2c3d4e5f6-t2-d1-7f3a9c21.jsonl
```

#### 标识命名：会话 + 轮次 + 派发序号 + 随机后缀

```text
task_id             = task-<safe_parent_session_id>-t<turn>-d<seq>-<suffix>
subagent_session_id = sub-<safe_parent_session_id>-t<turn>-d<seq>-<suffix>
suffix              = 8 位随机 hex，全局唯一；同一任务的 task_id/subagent_session_id 共用同一 suffix
```

示例（父会话 `a1b2c3d4e5f6`）：

- 第 1 轮第 1 个：`task-a1b2c3d4e5f6-t1-d1-7f3a9c21` / `sub-a1b2c3d4e5f6-t1-d1-7f3a9c21`
- 第 2 轮第 2 个：`task-a1b2c3d4e5f6-t2-d2-xxxxxxxx` / `sub-a1b2c3d4e5f6-t2-d2-xxxxxxxx`
- 同一轮并发派发多个子智能体时 `turn` 相同、`seq` 不同；跨轮派发时 `seq` 继续递增，因此同时能看出轮次和会话内总顺序。

生成约束：

- **`parent_turn_index`（轮次）**：由适配器维护主会话轮次计数器并在运行上下文中传给 `subagent` 工具；
  - UI：`ChatRuntime` 的会话 slot 每次用户运行/自动唤醒开始前递增；
  - CLI/评测：`subagent/headless.py` 驱动首轮为 1，每次 `run_internal` 汇总轮次递增；
  - 计数包含用户轮次和内部汇总轮次；**不直接使用 `BaseAgent.round_turns`**（它是落库成功后回填的 `turn_index` 映射，派发时尚未确定，且 DB 写失败时可能为空）；
  - 通过 ContextVar/运行配置传 `parent_turn_index`，返回结果信封的 `parent_turn_index`/`dispatch_seq` 与 trace 事件保持一致。
- **`dispatch_seq`（会话级派发序号）**：在 `SubagentManager.dispatch` 配额检查/占位临界区内按 `(user_id, parent_session_id)` 原子分配，从 1 开始单调递增；同轮并发/跨轮派发都保证唯一连续；失败后重新派发分配新序号和新 suffix，不复用旧 ID。
- 两个计数器属于进程内会话状态；服务重启/session slot 重建后从新起点计数，可能与历史编号重复，但随机 `suffix` 保证 ID/文件名不冲突；历史与本次的区分以主 trace 事件时间戳、主 trace 关联事件和子 trace 元数据字段为准，不依赖解析 ID 字符串排序。
- 命名中的父会话前缀统一使用 `safe_parent_session_id`（安全化规则见上），原始 `parent_session_id` 只写入任务字段与 trace 元数据；**不假设 service 的 `ui-` 前缀，评测链路不依赖 UI 会话命名**；权威父子/轮次关系以 `SubagentTask` 字段和 trace 元数据为准。

#### 子 trace 归属元数据

子智能体 `system` 事件（由 `trace_metadata` 注入 payload，与 `BaseAgent` 原有字段合并）至少包含：

```json
{
  "trace_kind": "subagent",
  "agent_id": "fund_subagent",
  "agent_role": "subagent",
  "depth": 1,
  "user_id": "<运行上下文 user_id，评测通常为 eval>",
  "parent_agent_id": "fund",
  "parent_session_id": "a1b2c3d4e5f6",
  "parent_turn_index": 2,
  "dispatch_seq": 1,
  "task_id": "task-a1b2c3d4e5f6-t2-d1-7f3a9c21",
  "subagent_session_id": "sub-a1b2c3d4e5f6-t2-d1-7f3a9c21",
  "parent_trace_file": "main.jsonl",
  "tools": ["<从 schema 实际加载到的工具名>"]
}
```

- `parent_trace_file` 记录会话目录内的主 trace 文件名 `main.jsonl`，配合 `parent_session_id` 可定位会话目录；
- `parent_turn_index`、`dispatch_seq` 同时写入主 trace 关联事件，评测可按轮次分组、区分同一轮并发任务与多轮重试；注意这里的 `parent_turn_index` 是**派发轮次**，旧任务结果可能在新轮次才被主智能体消费（其处理轮次 `handled_turn_index` 记录在任务事实、通知载荷、主 trace 结果事件和 UI 运行态中，子 trace 启动时还不知道处理轮次）；
- 子 trace 的 `tools` 字段用于核对 schema 配置是否生效（不含 `web_search`）；
- 不包含任何 UI 专用字段（如 `active_run`、UI 会话列表信息）。

#### 主 trace 关联事件

主智能体 `FundAgent` 在派发及结果处理时记录到 `main.jsonl`：

- 主 trace `system` 事件补充 `parent_turn_index`（当前主会话轮次），便于定位 `main.jsonl` 中每个运行段属于第几轮；
- `subagent_dispatch`：`task_id`、`subagent_session_id`、`parent_session_id`、`parent_turn_index`、`dispatch_seq`、`child_trace_file`（仅文件名，如 `sub-a1b2c3d4e5f6-t2-d1-7f3a9c21.jsonl`）、调用 step、任务摘要；
- `subagent_result` / `subagent_notification`：`task_id`、`subagent_session_id`、`parent_session_id`、`parent_turn_index`（派发轮次）、`dispatch_seq`、`handled_turn_index`（实际消费/回复该结果的主会话轮次）、`attempt`（首次汇总=1，重试=2）、`status`、`error_type`、`elapsed_s`、`child_trace_file`；**每次汇总尝试在结束（成功、失败或空回答）时各写一条本尝试的事件，不回写历史尝试事件**：失败尝试记该次 `handled_turn_index` 与失败状态，重试成功再记新 `handled_turn_index` 与成功状态；评测按每个 `task_id`/批次取最后一次尝试的事件为准；
- 旧任务跨轮到达时，`subagent_dispatch` 位于原派发轮次的 `main.jsonl` 段，`subagent_result` 位于处理轮次的主 trace 段，二者通过 `task_id` 关联；评测不会按文件出现在主 trace 的位置误判为派发轮次；
- 主智能体正常的 `tool_call` / `tool_return` trace 仍照常记录；headless 汇总/UI 自动唤醒轮次追加的 `final` 事件也在同一 `main.jsonl` 中，并带有该轮的 `parent_turn_index` 与 `subagent_result.handled_turn_index`。

#### 评测读取契约（`eval/`，不涉及 UI/Agent 判分）

- **主 trace 定位**：评测/CLI 适配器在每条 case 运行前确定唯一 `session_id`，把 `FundAgent(trace_output=...)` 指向 `output/subagent/<safe_parent_session_id>/main.jsonl` 并把 `session_id` 传入；结果记录/报告中的 `trace_file` 指向该主 trace，同时保存 `session_id`/会话目录，评测汇总输出目录可继续放在 `output/<eval_id>/...`，但 trace 文件本体统一在 `output/subagent/<safe_parent_session_id>/`。
- **`--reuse-trace` 适配**：`eval/base.py` 的 `trace_dir`/复用查找逻辑改为通过历史评测记录或 `--reuse-trace-from` 指向的会话目录/结果记录定位 `output/subagent/<safe_parent_session_id>/`；重判时同时复用 `main.jsonl` 和同目录 `sub-*.jsonl`，无需重新派发子任务；`eval/runner.py` 不再用临时 trace 文件，改用统一会话目录（用例结束仍可按需清理临时会话目录或保留）。
- **主 trace 解析**：现有 `eval/trace.py::parse_trace(main_trace_path)` 继续解析主 trace；出现多个 `final` 时按现状“最后一次 final 生效”，即 headless 汇总后的最终回答；`subagent` 派发仍是普通 `tool_call/tool_return`，评测指标可统计主智能体派发行为。
- **trace bundle helper**（放在 `eval/trace.py` 或 `eval/subagent_trace.py`，只依赖 JSONL，不导入 Agent/service/UI）：
  - `load_subagent_traces(session_dir_or_main_trace)`：读取 `output/subagent/<safe_parent_session_id>/main.jsonl`，从 `subagent_dispatch`/`subagent_result` 事件提取 `child_trace_file`（相对同一会话目录的文件名），也可扫描同目录 `sub-*.jsonl`；对每个子 trace 复用 `parse_trace()` 解析 `tool_chain`/`errors`/`answer_or_error`；
  - 返回以 `task_id`/`subagent_session_id` 为键的 bundle，并携带 `parent_session_id`、`parent_turn_index`（派发轮次）、`dispatch_seq`、`handled_turn_index`（处理轮次，取自主 trace 结果事件）、状态、`tools`、文件路径，支持按 `parent_turn_index` 分组统计多轮派发、按 `handled_turn_index` 分析跨轮交付/延迟、按 `dispatch_seq` 区分同轮并发/重试；判分器保持与 Agent 解耦；
  - 评测报告可列出主 trace 与同目录子 trace 文件；`--reuse-trace` 只依赖会话目录内的 `main.jsonl` + `sub-*.jsonl`。
- **多轮/重启边界**：评测可依赖 `parent_turn_index`/`dispatch_seq` 区分同会话多轮任务，用 `handled_turn_index` 区分“派发轮次”和“实际处理轮次”，避免把晚到的旧任务归到新任务轮次；服务重启后内存计数器重置导致的编号重叠，以随机 suffix、主 trace 事件时间戳和 `parent_trace_file` 文件归属区分，不把字符串排序作为唯一时序依据。

#### 与内存/安全边界

- 内部任务对象保存 `trace_file` 相对会话目录路径供评测/排障；LLM 可见的结果 `content` 不放绝对路径，避免污染主上下文；
- 主 trace 的 `child_trace_file` 是首选关联入口（同一会话目录内文件名），`parent_trace_file=main.jsonl` 用于反向定位；绝对路径只写内部日志；
- runner `finally` 必须调用子 agent 的 `close()` 关闭 trace 文件句柄；主 trace 句柄由主 agent 生命周期关闭；UI 适配器下关闭前确保必要快照已复制到注册表，CLI/评测不复制 UI 快照；
- UI 右侧交互流来自 UI 自己的内存事件副本，与 trace 文件无关；评测完全脱离 UI。

---

### 5.7 主会话持久化、上下文压缩与记忆处理

本节回答异步子智能体与主会话 DB、上下文压缩阈值、长期记忆的关系。**原则：子智能体会话不落库；主智能体的每一次运行（包括子任务结果汇总轮次）按主会话轮次落库，保证压缩/重启后可恢复。**

#### 1. 主会话 DB 保存什么（主智能体所有运行必须入库）

- `session/store.py`：`output/memory/sessions.db` 的 `session_turns` 表，**一轮 = 一次主运行（用户运行或子任务汇总运行）**，**只追加**；保存 `session_id`、`turn_index`（主会话持久化行号，`append_turn` 按该会话现有最大值为下一次成功落库分配递增整数）、`user_id`、`agent_id`、`created_at`、`query`、`answer`（最终回答或失败说明）、`status`（ok/error/exhausted）、`tool_calls_json`（工具名/截断参数/成败，不含工具返回正文）。
- **`parent_turn_index` 与 `session_turns.turn_index` 的关系（禁止混用）**：`parent_turn_index` 是适配器维护的运行轮次计数器（用于 ID 的 `t`、trace 与通知轮次），每次主运行尝试开始即递增；`turn_index` 是 DB 成功落库后的行号。正常情况下（所有主运行均落库成功）两者数值相等；若某轮 DB 写入失败，该轮在 `round_turns` 为 `None`、无 `turn_index`，但 `parent_turn_index` 仍已推进，后续 DB `turn_index` 可能小于 `parent_turn_index`。因此 ID/trace/通知一律用 `parent_turn_index`，L2 压缩一律用 `round_turns[i]` 的真实 `turn_index` 取行，二者通过 `round_turns` 对应，不做数值相等假设。
- **主智能体会话总是入库**：主智能体适配器（UI/CLI/eval）必须为每次主运行提供非空 `agent_id`、`user_id`、`session_id` 且 `session_enabled=True`（缺失视为适配器错误并拒绝运行，不允许“无 user_id 就跳过落库”）；`run_internal` 与用户运行一样必须落库，没有 `persist=False` 的主运行路径。子智能体 `session=False` 永不写 `session_turns`。
- 为区分主运行类型，`session_turns` 向后兼容增加两列：
  - `turn_kind TEXT NOT NULL DEFAULT 'user'`：`user`（用户运行）/ `subagent_result`（子任务汇总运行）；
  - `source_task_ids_json TEXT NOT NULL DEFAULT '[]'`：该主会话轮次实际消费的子任务 ID 列表；**只有 `turn_kind="subagent_result"` 的汇总轮次非空**，用户运行一律 `[]`（用户运行不消费子任务通知）。
- **内部汇总轮次的 query/answer/messages 精确约定（必须保证 L2 可匹配重建）**：
  - `query` 存**紧凑且确定性的内部事件标记**，例如 `[内部事件] 子智能体结果统一汇总 task-a1b2c3d4e5f6-t1-d1-7f3a9c21, task-a1b2c3d4e5f6-t2-d2-8e4b0d32`（由批次按 `(parent_turn_index, dispatch_seq)` 排序后的 `task_id` 列表确定性拼接；同一批次重试使用同样 query 以便匹配）；
  - **消息栈约定**：该轮在 `agent.messages` 中只追加一条 `HumanMessage`，其完整文本与上述 `query` 逐字符相等；随后追加一条内部上下文 `SystemMessage` 承载完整通知载荷（详见 5.4 `run_internal`）；此后才是该轮的 `AIMessage`/`ToolMessage`。不得把完整通知载荷拼进该 `HumanMessage`，也不得在该轮内追加第二条 `HumanMessage`；
  - 这样 L2 的 `str(row.query) == _human_text(messages[start])` 必然精确匹配，重建时仅生成 `HumanMessage(标记)` + `AIMessage(answer+工具调用档案)`，不恢复当时的长通知载荷；完整通知载荷与详细结果留在主/子 trace 与任务事实中（消费后 TTL 前）。
  - `answer` 为主智能体统一汇总回复；`tool_calls_json` 记录该轮工具调用；`source_task_ids_json` 记录整批 task_id，供 UI 标注、追溯和评测；
  - 落库成功后回填 `round_turns[-1] = turn_index`；重试汇总使用同一批次、同一 query 标记和同一 `source_task_ids_json`，但每次实际运行按独立主会话轮次落库（成功重试 `status="ok"`，此前失败轮保留 `status="error"`，L2 按各自 `turn_index` 精确取行，不发生重复通知消费）。
- **主运行失败/空回答也必须入库**：不因 `answer` 为空而跳过落库；成功写 `status="ok"`，失败/空回答写 `status="error"`（或既有 `exhausted`）并在 `answer` 写入明确失败说明（既有失败占位或“运行失败：未产生有效回答”）；DB 写入失败时记 trace 警告、`round_turns[-1]` 保持 `None`（L2 保留原文不丢），不中断主流程。实现上 `BaseAgent` 必须将落库调用放在**所有正常/失败/空回答返回路径共享的唯一收尾**（`finally` 或单一 exit），不得因异常分支提前 return 跳过持久化尝试。
- UI `/api/sessions/{sid}/turns` 返回 `turn_kind`/`source_task_ids`；前端把 `subagent_result` 渲染为“子任务结果统一汇总”的助手气泡/内部事件，不作为普通用户提问气泡；刷新历史和重新打开会话时可恢复所有主运行轮次（含汇总轮）。
- **禁止混淆**：子智能体不落库，不等于主智能体不落库；主智能体的每次运行（包括不产生子智能体的普通用户轮和产生子智能体的汇总轮）都必须进 `session_turns`。

**主运行入库矩阵：**

| 主运行类型 | 触发方式 | `turn_kind` | `query` | `answer` | `source_task_ids_json` | 是否入 `session_turns` |
| --- | --- | --- | --- | --- | --- | --- |
| 用户运行（无活跃子任务） | UI `/api/chat` / headless `agent.run(query)` / CLI | `user` | 用户原文 | 主回复或失败说明 | `[]` | 必须 |
| 用户运行（有活跃/待消费子任务） | 同上 | `user` | 用户原文（不含子任务通知） | 只回答用户问题（不含子任务结果） | `[]` | 必须 |
| 子任务汇总运行（UI 自动唤醒） | `aggregate_ready` 且 slot 空闲/交接 | `subagent_result` | 紧凑内部事件标记（匹配 messages 起始 HumanMessage） | 统一汇总回复或失败说明 | 批次全部 task_id（排序后） | 必须 |
| 子任务汇总运行（CLI/评测 headless） | headless 同步等待 `aggregate_ready` | `subagent_result` | 同上（与 UI 一致） | 同上（与 UI 一致） | 同上 | 必须（评测适配器必须提供非空 `user_id`，如 `eval` 或用例用户 ID） |
| 子智能体任务运行 | `subagent` 工具派发 | 无行 | 无 | 无（结果只在任务事实/通知/子 trace） | 无 | **禁止**（`session=False`） |

#### 2. 会话达到上下文阈值时怎么压缩

当前实现（`compact/compactor.py`，`trigger=0.8`）：

1. 每步模型调用前检查 token 占用；达到窗口 80% 时触发。
2. L1：把历史大工具返回替换为占位摘要（工具名/参数/返回长度/是否成功），保留最近轮次与当前轮；
3. 仍超阈值则 L2：按 `round_turns` 中每个已完成轮的 `turn_index`，到 `session_turns` 取对应行，逐轮与原文比较，用 DB 的 `query`+`answer`（含工具调用摘要）重建更小的版本；不筛 `status`，失败轮/成功轮都参与重建；按现有 `compact/compactor.py` 实现，历史段仅覆盖“最近 `keep_recent_turns`（默认 3）个已完成主轮之前”的轮次，最近这些已完成轮与当前未完成轮保持原文不动（本方案不修改该边界语义）。
4. DB 缺行/`turn_index=None`/query 对不上时，**保留原文 chunk 而不是删除**，并记录 `dropped`/`kept_no_row` 指标（当前字段名“dropped”统计缺行，不等于实际丢弃）；因此不会静默丢掉仍在上下文中的轮次，但未落库的内部轮次无法被 L2 压缩，可能导致上下文难以下降——这正是 `run_internal` 也必须落库（`turn_kind="subagent_result"`）的原因。
5. 压缩只影响 `agent.messages`，**不删除 session DB 行**；完整 DB 历史仍在；主 trace 记录 `compact` 报告。

#### 3. 阈值压缩与子智能体未回复/部分回复

| 场景 | 处理 |
| --- | --- |
| 子智能体尚未回复，会话已达阈值触发压缩 | 子任务/通知在 `SubagentManager` 内存任务表中，不依赖主消息/DB；L2 可能把旧派发轮从 DB 重建（DB 只有 accepted tool_call 摘要、没有结果），不影响后续；`active_count` 归零后统一汇总运行会注入自包含通知（任务文本、派发轮次/序号、结果信封），完整处理并落新主会话轮次；用户期间的问答由用户运行独立完成，不合并通知 |
| 同轮多个子智能体 A/B 均未全部终态时阈值压缩 | 因为 `aggregate_ready` 要求 `active_count==0`，此时不会产生部分汇总答复；A/B 通知都在内存队列独立保留；压缩只影响消息上下文；A/B 都终态后一次统一汇总并落一条 `turn_kind="subagent_result"` 轮次，L2 之后可重建该轮 |
| 前一轮 A 已汇总落库，新轮 B 运行中触发压缩 | A 的汇总行（`turn_kind="subagent_result"`、`source_task_ids_json` 含 A）在 DB 中，L2 可重建，摘要不丢；B 通知/任务独立保留；B 终态后新开汇总轮到新轮次并按统一门控落库；明细在 `output/subagent/<session>/sub-*.jsonl` trace 中 |
| 汇总批次已预占消费但汇总运行失败/重试 | `try_claim_aggregate_batch` 整批预占 `consumed=True`，不存在“部分通知已消费、部分未消费”的中间态；汇总运行失败按 `MAX_AUTO_RETRY=1` 使用原批次重试并落失败/重试记录；最终失败时 `consumed` 保持为真，任务事实与 trace 仍保留，不重复投递、不丢其他批次 |
| 用户运行期间触发压缩（有活跃/待消费子任务） | 本轮是一条 `turn_kind="user"` 主轮次，只含用户问答，无子任务结果；正常记忆/历史召回；待消费通知/活跃任务不受压缩影响；用户运行结束若 `aggregate_ready` 立即交接汇总运行并落内部轮次 |
| 子任务结果已消费但 DB 写入失败 | `_persist_turn` 吞掉异常并记 trace 警告，不拖挂主流程；当前上下文仍保留原文（`round_turns[-1]=None`，L2 保留原 chunk 不删）；服务重启后该未落库轮次会缺失（已知既有 DB 失败风险，不是子智能体引入） |
| 服务重启时子任务仍未回复 | 内存任务与 daemon 线程随进程结束，不再返回结果；已派发的主会话轮和子 trace 保留；不伪造结果、不补发通知；用户重新派发（线程方案已知限制） |
| 服务在汇总运行途中重启/崩溃 | 该批通知已 `consumed=True`，重启后不会自动重放；已成功落库的先前主轮次/失败尝试轮保留，未完成本次汇总无 DB 行（内存消息栈/运行态丢失）；子 trace 与已写主 trace 保留；用户可继续对话或重新发起查询；不伪造汇总答复 |

补充：

- **子智能体没有“流式部分结果”**：只有终态成功/失败信封；上表的“部分回复”指多个子任务中只有一部分已完成，或已消费部分结果/部分未消费。
- **结果详细正文不在 session DB**：DB 保存主智能体汇总后的回答；完整子 trace 在 `output/subagent/.../sub-*.jsonl`，任务结果信封保留到已消费后 TTL 清理；若后续用户追问需要更细原始数据，可重新派发查询，不承诺从 DB 找回未汇总的原始长文本。
- **优先级**：待消费通知/任务事实 > 上下文消息；阈值压缩绝不为了省 token 删除未消费通知或活跃任务。

#### 4. 长期记忆与历史会话召回的异步处理

当前实现：

- 长期记忆是 `output/memory/<agent_id>/m_<user_id>.jsonl`；`ContextManager` 注入偏好（`preference` 全量）并用本轮 `user_input` 对 `note` 做 BM25 召回；写记忆依赖主智能体调用 `memory_write`；历史会话召回依赖 `session_recall`/`session_search`（DB 只召回 `status='ok'`）。
- 子智能体不接触长期记忆/历史会话：`memory_recall=False`、`session_recall=False`，工具白名单只给 8 个数据工具（无 `memory_*`/`session_*`）；任务输入自包含，结果只回主智能体；不会把子任务上下文写入用户长期偏好/记忆文件。
- 主智能体正常用户轮次：沿用现有逻辑，按用户问题召回 note/历史会话；用户明确要求时可调用 `memory_write` 写长期记忆；用户运行永不混入子任务通知，始终只以用户问题做召回。

异步内部轮次（UI 自动唤醒 / headless 汇总）的约束：

1. **关闭按通知文本的自动召回**：`run_internal` 调用 `ContextManager.refresh` 时设置 `memory_recall=False`、`session_recall=False`，避免把子任务结果/内部标记当成“用户新问题”触发不相关的 note/历史召回；长期偏好 `preference` 仍按现有机制注入（与用户稳定偏好一致）。
2. **内部轮次不提供记忆/历史工具**：`run_internal` 绑定工具时排除 `memory_write`、`memory_search`、`session_search`（以及 `subagent`），避免后台汇总无用户明确指令就改长期记忆或检索历史；`memory_write` 只在用户正常轮次由主智能体按需调用。
3. **子任务结果不自动写入长期记忆**：异步结果只进入主会话 DB/当前上下文；如用户确认“以后偏好查询某类指标”等，再由主智能体在用户轮次写记忆；不因为后台汇总自动落偏好。
4. **记忆文件并发**：`memory/store.py` 现有假设是单进程顺序读改写、无文件锁；本方案规定：
   - 子智能体不读写记忆；
   - 内部汇总运行不绑定记忆工具、不写长期记忆；
   - 只有用户运行中的 `memory_write` 可写记忆，写路径按 `(agent_id, user_id)` 加进程内可重入锁，防止同用户不同会话并发用户运行交错读改写导致覆盖；搜索/读取可在锁内取快照后在锁外计算；
   - 多 worker 进程部署不在本方案支持范围（与第 11.2 节单主服务进程限制一致），不做跨进程文件锁。
5. **主会话 DB 并发**：`append_turn` 已有 WAL + 唯一 `(agent_id,user_id,session_id,turn_index)`；同会话 UI 用户运行与自动唤醒汇总运行由 `slot.lock` 串行，headless 单线程收敛，主会话内部轮次按序分配 turn_index；跨会话/跨进程由 SQLite 兜底。
6. **自动历史召回与显式检索（`session_recall` / `session_search`）**：
   - 主智能体自动 `session_recall` 只读取 `session_turns` 中 `status='ok'` 的主轮次（含用户轮与 `turn_kind="subagent_result"` 汇总轮）；用户轮按普通 query/answer 注入；汇总轮注入时以“【子任务结果汇总｜task_id 列表】+ answer”标注，**不把 `query` 的内部事件标记当作用户提问展示**，让用户后续追问“刚才那个结果”可衔接而不混淆。
   - 主智能体用户运行显式 `session_search` 同样只检索 `status='ok'` 行，返回项携带 `turn_kind`/`source_task_ids`；汇总轮按 `answer` 内容参与检索并标注为汇总结果，不伪装成用户原始问题。
   - 内部汇总运行自身 `session_recall=False` 且不绑定 `session_search`，不检索历史；子智能体不接触历史会话。

**记忆处理逐场景矩阵（每轮/每种运行明确到读写与效果）：**

| 运行场景 | 长期偏好 `preference` | `note` BM25 召回 | `session_recall`/`session_search` | 绑定记忆/历史工具 | 长期记忆写入 | 主会话 DB | 上下文压缩影响 | 实际效果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 主智能体用户运行（普通或子任务运行期间） | 全量注入 | 开启，按用户本轮 query 召回 | 开启（按用户问题；`session_recall`/`session_search` 只取 `status='ok'` 行，带 turn_kind 标注，汇总轮按“子任务结果汇总”标注不伪装用户提问） | 绑定 `memory_write`/`memory_search`/`session_search` 等正常主工具 | 允许；只有用户明确让主智能体记录/更新记忆时写入；`memory_write` 加 `(agent_id,user_id)` 进程内锁 | 必写一行：`turn_kind="user"`、`source_task_ids_json=[]` | 已落库，L1/L2 可正常压缩重建；不影响内存中的待消费通知/活跃子任务 | 用户问答独立完成，记忆/历史行为与现有主智能体一致；不混入任何子任务结果 |
| 主智能体子任务汇总运行（UI 自动唤醒） | 全量注入（稳定用户偏好仍生效） | **关闭**（不按内部标记或子任务结果召回无关 note） | **关闭**（`memory_recall=False`、`session_recall=False`） | **不绑定** `subagent`、`memory_write`、`memory_search`、`session_search` | 禁止；不因后台汇总修改长期记忆 | 必写一行：`turn_kind="subagent_result"`、`query` 为紧凑内部事件标记、`source_task_ids_json` 为本批全部 task_id | 已落库且 query 与 messages 起始 HumanMessage 一致，L1/L2 可重建；详情在 trace | 一次统一汇总全部批内结果；长期偏好生效但不召回无关记忆、不写记忆；刷新可恢复 |
| 主智能体子任务汇总运行（CLI/评测 headless） | 同上（全量注入） | **关闭** | **关闭** | **不绑定** 同上 | 禁止 | 必写一行（与 UI 完全同格式/同排序；评测适配器强制提供非空 `user_id`，如 `eval`） | 同上；评测主 trace 以最后一次 `final` 为准 | 与 UI 汇总答复内容/顺序一致；只影响评测会话 DB/trace，不读 UI 注册表 |
| 子智能体运行（`FundSubagent`） | 不注入（子智能体无记忆配置） | **关闭**（`memory_recall=False`） | **关闭**（`session_recall=False`、`session=False`） | 不绑定（仅 8 个数据工具） | 禁止 | 不写任何行（`session=False`） | 子智能体自身无 session binding，L2 不会从 DB 重建（仅 L1/步数上限保护）；结果完整写子 trace | 完全隔离用户记忆/历史/会话；只接收任务文本、只回结果信封；不会污染记忆或主会话 DB |
| 汇总运行失败/重试 | 同汇总运行 | 关闭 | 关闭 | 不绑定 | 禁止 | 每次尝试都是独立主轮次：失败/空回答写 `status="error"`/`exhausted` 与失败说明，重试成功写 `status="ok"`；批次 `query`/`source_task_ids_json` 相同，重试前更新 `handled_turn_index` | 失败轮/成功轮均可按各自 `turn_index` 重建（错误轮重建为未完成提示）；未落库则保留原文 chunk | 不静默丢结果/不无限重试；最终失败可在 UI/DB/trace 查看；无记忆副作用 |
| 上下文压缩事件（L1/L2，任意运行中触发） | 不修改记忆文件；下次运行仍按规则注入 | 不修改 note | 不修改 session DB 行 | 压缩不调用工具 | 压缩不写记忆 | 只压缩 `agent.messages`；DB 行只读用于 L2，绝不删除/改写 | L1 占位旧工具结果；L2 用 DB 重建主轮次（含 `subagent_result`），缺行保留原文；待消费通知/任务事实不参与压缩、不受影响 | 节省上下文但不丢主会话历史/长期记忆/未消费子任务结果；未落库轮次不能压缩（保留原文） |
| 服务重启/恢复 | 从记忆文件恢复，下一用户运行照常注入 | 正常 | 正常 | 正常 | 正常（用户轮） | 所有已落库主轮次（含汇总轮）保留；UI 历史可恢复 | 新进程消息栈重建，不保留旧上下文；压缩状态重算 | 进行中的子任务丢失且不补通知；已落库的汇总答复和 trace 仍在；不发生重复/伪造记忆或答案 |

**逐运行时间线（每个时点如何记忆、落库、压缩、产生效果）：**

1. **主智能体用户运行**（`BaseAgent.run(query)`）
   - 开始：适配器占用 `slot.lock`（UI）或调用线程直接进入（headless），计算本主轮 `parent_turn_index`；
   - `ContextManager.refresh(user_input)`：注入全量 `preference`，按用户 query 做 `note` BM25 召回，按现有逻辑做 `session_recall`；刷新 `messages[0]`，不读取/注入任何子任务通知；
   - 追加 `HumanMessage(用户原文)` 与 `round_turns.append(None)`；此后每步 LLM 调用前按阈值触发压缩（L1/L2，只改 `agent.messages`，不动记忆/DB/通知）；
   - 工具循环：可调用 `subagent`（立即 accepted，通知入内存队列）、可调用 `memory_*`/`session_*`（按用户指令；`memory_write` 走进程内锁）；成功工具 `content` 进入 `_observations`；
   - 收尾：状态 ok/error/exhausted，**无论成败都尝试写 `session_turns`**：`turn_kind="user"`、`source_task_ids_json="[]"`、`query=用户原文`、`answer=回复或失败说明`；成功写库回填 `round_turns[-1]=turn_index`，写失败记 trace 警告并保持 `None`；UI 用户运行 `finally` 若 `aggregate_ready` 立即交接汇总运行，否则释放锁。
2. **主智能体子任务汇总运行**（`run_internal(notifications, parent_turn_index)`）
   - 开始：已由 `try_claim_aggregate_batch(..., handled_turn_index=本主轮)` 整批预占（`consumed=True`、按 `(parent_turn_index, dispatch_seq)` 排序）；适配器提交本主轮计数器；
   - `ContextManager.refresh`：**仅注入 `preference`，`memory_recall=False`、`session_recall=False`**；工具集排除 `subagent`/`memory_write`/`memory_search`/`session_search`；刷新 `messages[0]`；
   - 追加唯一 `HumanMessage(内部事件标记)`（等于 DB `query`）+ 内部载荷 `SystemMessage` + `round_turns.append(None)`；此轮中每步 LLM 调用前同样可触发压缩，作用于历史旧轮，当前汇总轮不会被 L2 重建；
   - 工具循环：只使用剩余基金数据工具（如配置允许）与模型推理；成功子任务结果 `content` 加入 `_observations` 供 `GroundingGuard`；不调用记忆/历史/派发工具，不写长期记忆；
   - 收尾：**无论成败/空回答都尝试写 `session_turns`**：`turn_kind="subagent_result"`、`source_task_ids_json=本批全部 task_id`、`query=内部事件标记`、`answer=统一汇总回复或失败说明`；成功回填 `round_turns[-1]=turn_index`；若失败/空回答触发 `MAX_AUTO_RETRY=1`，下一轮为新 `parent_turn_index`、同批同 query、重试前更新 `handled_turn_index`，各自独立落库；最终结束释放/交接 `slot.lock`（UI）。
3. **子智能体运行**（`FundSubagent.run(task)`）
   - 开始：独立线程独立 ContextVar，无 `preference`/`note`/`session_recall`（`memory_recall=False`、`session_recall=False`、`session=False`），仅 schema 授予的 8 个数据工具；
   - 执行：自身可触发 L1（无 session binding，L2 不适用），只影响自身 messages；不派发、不写记忆/DB；
   - 收尾：生成自包含成功/失败信封、关闭子 trace、`finalize_task` 原子更新任务终态/`active_count`/配额/核心通知列表；主会话只在稍后的汇总运行中看到结果；产生的效果是“结果进入核心通知列表与子 trace，不直接改变主会话记忆/上下文/DB”。

## 6. 并发配额与线程资源回收

### 6.1 配额规则

| 维度 | 配额键 | 上限 | 说明 |
| --- | --- | --- | --- |
| 会话级 | `(user_id, parent_session_id)` | 5 | 该主会话派发且尚未 finalize 的子任务数 |
| 用户级 | `user_id` | 8 | 该用户名下所有会话合计活跃（尚未 finalize）子任务数 |
| 子任务线程全局上限 | 进程级 | 32（可配置） | **仅限制子智能体任务 daemon 线程数量**，防止多用户异常并发 |
| 会话待消费通知 | `(user_id, parent_session_id)` | 20（可配置） | 达到上限时拒绝新派发（背压），不丢弃未消费通知 |

- 活跃：任务已登记且尚未被终结（`running`/`cancelling`，含取消中/超时退出中/阻塞 I/O 尚未返回）。
- 正常路径配额在 `SubagentManager.finalize_task` 的锁内临界区与 `active_count` 减少、通知入队一起幂等释放（先于 `on_finished` 回调）；强制超时路径 `expire_session_tasks` 只减少 `active_count` 并入队 timeout 通知，配额等 runner 真正返回时在 `finally` 幂等释放。`finally` 兜底再次调用不会重复释放，保证不泄漏、不重复扣减。
- 等待主智能体消费的通知不占任务配额，但受待消费通知上限约束。
- 每个任务有 `quota_released` / `finalized` 幂等标记，重复调用 finalize 不产生副作用。
- 32 不覆盖主智能体运行线程、自动唤醒线程；自动唤醒由 `slot.lock` 保证每会话最多一个自动运行，不为每条通知单独起线程。

### 6.2 原子占位

```text
dispatch(...):
    加锁:
        if session_active[user, parent_session] >= 5: 拒绝（单会话超限）
        if user_active[user] >= 8: 拒绝（单用户超限）
        if global_active >= GLOBAL_MAX: 拒绝（系统繁忙）
        if pending_notifications(user, parent_session) >= MAX_PENDING: 拒绝（背压）
        原子分配会话级 dispatch_seq（从 1 递增）
        读取适配器传入的 parent_turn_index
        生成 task_id/subagent_session_id（含 t<turn>-d<seq>-<suffix>）
        计算 output/subagent/<safe_parent_session_id>/ 会话目录下子 trace 路径
        创建 SubagentTask（running），占配额
        写任务表（不含 UI 重操作）
    解锁
    try:
        仅当 UI 适配器挂载注册表时创建 SubagentSession 投影（失败可记录日志继续）
        启动 daemon 线程(runner.run_task, task_id)
    except Exception as e:
        加锁回滚本次配额/active_count，从任务表移除该未启动任务（不保留 running/failed 残留，不生成通知）
        若已创建注册表投影则移除（失败只记日志）
        返回带具体原因+建议的 Failed 信封（dispatch_seq 已消耗，允许出现序号空洞，不复用）
    返回 accepted
```

检查与占位在同一临界区，保证并发派发不超额；启动线程、可选 UI 注册表写入、日志等操作在锁外执行。`pending_notifications(user, parent_session)` 是管理器内部状态（任务/通知表均由 `manager._lock` 保护），直接在同一个锁内计数，不调用任何适配器或外部锁；UI 与 headless 共享同一计数与上限，不存在适配器私有的第二份通知队列。

### 6.3 线程模型与资源回收

- **不使用固定线程池排队，也不是无上限创建线程**：
  - 每个已接受任务启动一个独立 `threading.Thread(..., daemon=True)`；
  - 准入由单会话 5、单用户 8、子任务线程全局 32 硬上限约束，超限拒绝而非排队；
  - 相比固定线程池：慢任务不会占满共享 worker 导致其他用户/会话饥饿；不存在无限等待队列；daemon 线程不阻止服务进程退出（避免 `ThreadPoolExecutor` 非 daemon 线程在 atexit join 时被阻塞任务拖住）。
- **看门狗不增加每任务线程**：超时由 runner 在每步模型调用前/工具调用前检查 `deadline`；如需要统一超时调度，使用进程内单个调度线程/定时循环，不按任务创建 Timer 线程。
- 线程启动失败时回滚配额/active_count、移除未启动任务与可选注册表投影、不生成通知，向主智能体返回带原因+建议的 Failed 信封；`dispatch_seq` 允许空洞不复用。
- 任务收尾统一走幂等 `finalize`：标记终态、`active_count` 减少、释放配额并投递未消费通知；UI 适配器可选投影更新与 trace 关闭在 finalize 前容错执行；不保留线程对象引用。
- **任务事实清理**：`SubagentManager.tasks` 仅保留活跃/未消费任务；终态 + 已消费 + 超过 TTL（默认 1 小时）或每会话超过最大任务数（默认 50）时清理，清理不删 trace 文件；清理与核心通知列表独立（已消费通知不再参与 `pending_notifications`），未消费任务绝不清理。
- 注册表清理规则见第 7.2 节；清理不删除任务结果（未消费）与 trace 文件。
- 线程安全：
  - 工具模块级 `_last` 缓存（如 `financial_report_query`）必须改为 `threading.local()` 或按调用上下文隔离，避免多个子线程互相串 trace/明细；
  - 所有任务/配额变更在管理器锁内完成；注册表读写在自己的锁内完成；
  - 子线程独立 `TraceRecorder` 与消息栈，不共享主智能体对象；UI 只读快照副本。

### 6.4 并发正确性：死锁与线程饥饿防护

#### 锁清单与顺序

| 锁 | 保护对象 | 约束 |
| --- | --- | --- |
| `SubagentManager._lock` | 任务表、按会话通知列表、session/user/global 计数、配额、`_notify_cond` | 仅做短临界区内存操作；不调用 `ChatRuntime` 回调、LLM、工具、trace、注册表接口；释放后再回调 |
| `SubagentSessionRegistry._lock` | 内存子会话投影 | 只在锁内做字典/快照读写；不调用管理器/运行时/日志 IO；返回副本 |
| `ChatRuntime._slots_lock` | `_slots` 字典 | 保持现有行为：查找/创建 slot（含 agent 构造）；不嵌套等待 `slot.lock` 或管理器锁 |
| `ChatRuntime._runs_lock` | `_runs` 运行态字典 | 只做查找/插入/删除，不执行运行逻辑 |
| `slot.lock` | 同一主会话执行权 | 复用现有 `threading.Lock`（禁止改为 `RLock`，因自动唤醒需要跨线程释放锁交接）；只保护主会话运行；子线程不获取；自动唤醒通过调度交接持有/释放 |

**强制规则：**

1. **禁止持锁回调**：`SubagentManager` 完成通知必须在释放 `_lock` 后调用 `ChatRuntime` 注入的 `on_finished` 回调；管理器锁内不调用任何适配器/运行时接口；禁止“持管理器锁等 `slot.lock`”，否则会与“主智能体持 `slot.lock` 调用 `subagent` 工具拿管理器锁”形成 ABBA 死锁。
2. **锁内不做重操作**：LLM 调用、工具调用、trace 文件写入、事件/消息深拷贝、注册表清理、`thread.join()`、网络/磁盘 IO 都不在任何锁内执行。
3. **固定嵌套顺序**：只允许以下嵌套：
   - `slot.lock -> manager._lock`（主运行/自动运行调用 `subagent` 工具派发、调用 `try_claim_aggregate_batch` 等）；
   - `slot.lock -> registry._lock`（仅 UI 适配器调度/运行路径短暂同步投影，如 `mark_consumed`；不得反向、不得在管理器锁内获取）；
   - 禁止反向顺序；`_slots_lock`、`_runs_lock` 不参与嵌套；`manager._lock` 与 `registry._lock` 互不嵌套；子线程完成时先在管理器锁内入队并释放，再在锁外回调适配器、非阻塞尝试 `slot.lock.acquire(blocking=False)`，注册表投影更新只单独持有注册表锁；注册表锁内永不获取 `slot.lock` 或 `manager._lock`。
4. **主会话调度不阻塞子线程**：`finalize_task` 入队释放锁后回调 `on_subagent_finished`，适配器立即尝试非阻塞调度；拿不到 `slot.lock` 就返回；子线程从不等待主会话空闲，正在运行者的 `finally` 释放锁后必须再做一次兜底调度以防丢失唤醒（见第 5.4 节）。
5. **自动唤醒交接**：按第 5.4 节协议，当前持有 `slot.lock` 的线程在结束时把执行权交接给自动运行线程；接手线程负责释放；异常路径必须兜底释放，不出现锁泄漏。
6. **不修改 `ChatRuntime.slot()`**：保持现有 `_slots_lock` 内构造 agent 的实现，本设计不引入锁外构造/重复丢弃逻辑，避免额外 trace 句柄泄漏与竞态；该优化不是子智能体功能必需。
7. **取消/关闭不持锁等待**：`cancel_session` 只设置 `cancel_event` 并标记状态，不持锁 `join`；`expire_session_tasks` 仅在锁内完成终态标记/通知入队，不等待线程退出、不释放存活线程配额；需要等待时在锁外带超时等待；注册表清理先锁内收集候选，锁外计算/序列化，锁内复核删除。

**线程饥饿与资源防护：**

- 每任务独立线程 + 硬配额拒绝，没有共享 worker 被慢任务占满导致的队列饥饿；
- 超限不排队、不无限等待；工具/模型调用受自身超时约束；
- 核心通知列表不丢弃未消费结果；达到上限时背压拒绝新派发；
- 只有 `aggregate_ready` 为真（`active_count==0 && pending>0`）才触发一次汇总运行，整批消费全部通知；汇总运行最多重试一次，避免自我唤醒活锁；
- 用户请求与自动唤醒互斥且不得互相无限饿死：用户运行 `finally` 若 `aggregate_ready` 为真立即交接汇总运行（优先于新用户请求）；用户运行本身不消费通知；子任务全部终态回调也会尝试调度；
- 自动唤醒每会话最多一个（由 `slot.lock` 保证），不为每条通知单独起线程；全局自动唤醒并发受会话数量影响，不与子任务 32 上限混为一谈；
- 所有等待/清理/join 在锁外执行。

---

## 7. UI Demo 适配器：内存子会话与界面展示（不参与评测）

本章只描述 `service/` 这个 demo 可视化适配层。评测/CLI 不启动 UI、不创建本章的内存注册表、不调用 `/api/*`，也不依赖本章任何字段；核心 trace/任务事实见第 5、6 章。

UI 适配器的主 trace 输出同步改为 `output/subagent/<safe_parent_session_id>/main.jsonl`（同一会话的子 trace 平铺在同目录），`service/README.md` 中 UI trace 路径说明同步更新；UI 右侧展示仍只读内存中的上下文/事件副本，不读 trace 文件。

### 7.1 数据结构与职责

```text
SubagentTask（Manager 内部，事实来源）
    task_id: str                    # task-<safe_parent_session_id>-t<turn>-d<seq>-<8hex>
    parent_user_id / parent_session_id / parent_agent_id
    parent_turn_index: int          # 派发轮次（ID 中的 t）
    dispatch_seq: int               # 会话级派发序号（ID 中的 d）
    subagent_session_id: str        # sub-<safe_parent_session_id>-t<turn>-d<seq>-<8hex>
    task_text: str
    status: str                     # running / cancelling / succeeded / failed / timeout / cancelled
    result_envelope: str | None
    error_type: str | None
    trace_file: str                 # 相对会话目录的子 trace 文件名（如 sub-...jsonl；绝对路径仅内部日志）
    consumed: bool                  # 主会话是否已消费/预占完成通知
    handled_turn_index: int | None  # 实际消费/回复该结果的主会话轮次，未消费前为 None
    terminalized: bool              # 是否已生成终态结果/通知（正常 finalize 或强制 expire 后为真，防重复入队/覆盖）
    quota_released: bool            # 线程配额是否已幂等释放（强制 expire 后等 runner 真正返回才为真）
    created_at / started_at / finished_at

SubagentSession（Registry 内，UI 投影）
    session_id: str                 # UI 投影字段，值严格等于核心 subagent_session_id；不生成第二套 ID
    task_id / parent_user_id / parent_session_id
    parent_turn_index / dispatch_seq
    status
    consumed: bool                  # 对应任务通知是否已被汇总批次预占；由 UI 适配器在 claim 成功后同步
    turns: list[dict]               # 任务文本 + 子智能体最终回答/失败说明
    messages_snapshot: list         # 右侧上下文展示用消息栈（仅预览/截断）
    context_snapshot: dict          # 与 ChatRuntime._context_view 同结构
    events: list[dict]              # 子智能体 TraceRecorder.entries 的截断内存副本
    result_envelope: str | None
    error_type: str | None
    trace_file: str                 # 相对会话目录的子 trace 文件名
    created_at / finished_at
```

- `SubagentSession.session_id` 只是 UI 投影模型的字段名，其值严格等于核心 `subagent_session_id`；API/日志/评测统一称 `subagent_session_id`，不得据此再生成另一套独立 ID。

- `SubagentTask` 属于核心，UI/CLI/评测共用；`SubagentSession` 及注册表仅 UI demo 适配器挂载时创建和维护，headless/评测模式不创建。
- 注册表按 `session_id` 索引，并按 `(user_id, parent_session_id)` 建索引，供会话列表与子会话查询。
- 线程运行期间可持有 `agent` 引用获取最新快照，但读取与复制都在子线程内完成；运行结束后保存只读副本并释放对 agent 的强引用。
- 快照内存上限：每个子会话保留最多最近 100 条事件（或可配置上限）、消息/上下文预览截断到既有 `_context_view` 相同量级（单条 180 字预览），`turns` 只保留任务文本和最终回答/失败说明，避免长回答/事件无限占用内存。
- 不为子智能体创建数据库表、不写子会话 `session_turns` 行、不写 UI 状态文件；主会话为持久化内部汇总轮次会为 `session_turns` 增加 `turn_kind`/`source_task_ids_json` 两列（见第 5.7 节）；trace 文件独立写入，不在注册表清理时删除。

### 7.2 任务事实（核心）与注册表（仅 UI）清理

**清理规则（两套对象分别清理）：**

| 对象 | 清理条件 | 说明 |
| --- | --- | --- |
| `SubagentTask`（管理器，核心） | 终态 + `consumed=True` + 超过 TTL（默认 1 小时）或每会话超过 50 条 | UI/CLI/评测共用；未消费/运行中永不清理；清理不影响 trace |
| `SubagentSession`（注册表，仅 UI） | 对应任务终态 + 已消费 + 超过 TTL 或每主会话超过 50 条 | 仅 UI 适配器挂载时存在；运行中/未消费永不主动清理；CLI/评测不创建 |

- 清理在注册表锁内复核投影 `status` 终态且投影 `consumed=True` 后再删除；先锁内收集候选、锁外计算/序列化、锁内复核删除；**不查询 `SubagentManager`**（避免 `registry._lock -> manager._lock` 反向嵌套）；`consumed` 由 UI 适配器在 `try_claim_aggregate_batch` 成功后调用 `registry.mark_consumed(task_ids)` 同步（`slot.lock -> registry._lock` 短嵌套），若汇总线程启动失败则调用 `registry.mark_unconsumed(task_ids)` 回滚；若投影同步失败则保守保留该投影至下次同步/不做清理，不影响核心任务清理与通知事实。任务事实由管理器按同一“终态+consumed+TTL/数量”规则独立清理。
- 清理只删内存投影/已消费任务事实，不删 trace 文件；任务结果在消费前独立保存在任务对象与核心通知列表中。

**异常场景与处理：**

| 异常 | 可能问题 | 处理 |
| --- | --- | --- |
| 注册表被外部清空/误调用 `clear()` | UI 子会话列表消失、点击子会话查不到、运行中更新找不到条目 | 任务表仍为事实来源；runner 持有任务引用与自身快照，后续更新用 `upsert` 对**运行中**条目重建投影；已完成/已清空条目只保证通知不丢，不强制重建历史 UI；配额由核心幂等 `finalize` 释放，不依赖注册表；不抛异常阻断主流程 |
| 子会话在通知消费前被清理 | 自动唤醒找不到结果 | 清理条件要求 `consumed=True`；通知载荷与任务结果独立保存；即使投影不存在，主会话仍能收到并消费结果 |
| 清理与 runner 更新并发 | 新写入的终态被删/迭代异常 | 所有读写经注册表锁；清理在锁内复核状态；读写返回副本；更新失败仅记录日志 |
| 注册表读取时条目不存在 | `/api/live`、子会话 turns 可能报 500 | API 返回 `exists=false` / 空轮次并提示会话已清理，不抛 500；前端正常降级刷新会话列表 |
| 注册表更新/清理代码异常 | 线程退出前收尾被打断、配额泄漏 | 注册表操作包 `try/except` 并记录 trace/日志；trace 关闭、注册表投影更新在 `try` 容错块执行；核心幂等 `finalize`（任务终态、配额释放、通知投递）在 `finally` 兜底且不受前序异常阻断 |
| 投影丢失但 trace 仍在 | 无法从 UI 回看过程 | 子 trace 文件未删除，评测/管理员可按第 5.6 节路径查看 |

### 7.3 接口设计

| 接口 | 改动 | 说明 |
| --- | --- | --- |
| `GET /api/bootstrap?user_id=` | 复用 | `sessions` 中的会话摘要增加内存子会话 `subagents` 与活跃运行信息 |
| `GET /api/sessions?user_id=` | 修改 | 主会话历史列表（照旧）与内存活跃父会话合并：主会话不在库中但在 `ChatRuntime` 有 slot/运行态时，也返回临时摘要；再从内存注册表挂载对应 `subagents`（按 `(parent_turn_index, dispatch_seq)` 排序）；每个会话摘要增加 `active_run`（含自动唤醒 run_id、状态、触发类型、`trigger_parent_turn_index`、`handled_turn_index`、来源任务 id 摘要），供前端发现自动回复并标注统一汇总答复 |
| `GET /api/sessions/{sid}/turns?user_id=` | 修改 | 若 `sid` 命中内存注册表：直接返回内存 `turns`，不查库；若未命中且非主会话，返回空结果/已清理提示，不报 500；主会话照旧查库 |
| `GET /api/live?user_id=&session_id=` | 修改 | 若 `session_id` 命中内存注册表：返回该子会话的 `context_snapshot` / 当前 agent 的内存上下文与 `events`；结构与主会话 `_context_view` 一致；未命中返回 `exists=false` |
| `POST /api/chat` | 保持 | 用户发消息逻辑不变；汇总运行占用会话锁时返回 409 提示稍候；用户运行不消费/不注入子任务通知，`source_task_ids_json` 为空；用户运行结束后如 `aggregate_ready`，后端立即自动启动汇总运行 |
| `/api/runs/{run_id}` | 保持/扩展 | 自动唤醒运行复用统一 `RunState` 响应（含状态/事件/上下文/回答）；运行态附带触发标记与处理的子任务 `task_id`/原派发轮次/`handled_turn_index`，供 UI 区分统一汇总答复与用户问答 |

说明：不新增独立的 `/api/sessions/{sid}/active-run` 接口，活跃运行信息并入 `/api/sessions` 摘要，复用现有 `/api/runs/{run_id}` 轮询。左侧主会话历史仍来自会话库；子会话只是运行时内存投影，不写入历史库。服务重启后子会话不再显示，trace 文件保留。

### 7.4 前端交互

1. **左侧会话树**
   - 主会话保持现有展示；若 `s.subagents` 非空，在其下方缩进展示子会话项。
   - 同主会话下新旧子会话共存：按 `(parent_turn_index, dispatch_seq)` 升序排列（或按轮次分组），显示状态标签（运行中/成功/失败/超时/已取消）、`t<turn>-d<seq>`、任务摘要与时间；新派发不覆盖旧子会话；旧子会话终态保留到 TTL 清理。
   - 点击子会话：设置当前查看 `sessionId=child.session_id`、`sessionKind="subagent"`，高亮子项；主/子层级通过 CSS 区分；旧子会话查看其终态内容，新子会话查看运行中内容，已清理的旧子会话显示降级提示。
   - 轮询：存在运行中子会话、主会话有 `active_run` 或主运行进行中时，每 1~1.5 秒刷新 `/api/sessions`；全部终态后停止/降频。
2. **中间对话区与状态解耦**
   - 拆分“当前查看的会话”和“正在后台轮询的主运行”状态：主运行/自动唤醒轮询不得因切换查看子会话而被停止或丢弃；`openSession()` 取消 `if (state.busy) return` 限制，主运行期间仍可点击子会话只读查看。
   - 子会话：通过 `/api/sessions/{sid}/turns` 获取内存轮次，渲染任务文本与子智能体回答/失败说明；meta 显示步数/工具/耗时；输入框禁用并提示“子智能体会话为只读，请在主会话继续对话”。
   - 主会话：保持现有用户/助手气泡；通过会话摘要的 `active_run` 发现自动唤醒运行，轮询 `/api/runs/{run_id}`；完成后只在当前主会话追加助手回复气泡（不出现普通用户气泡）；若用户正在查看子会话，不强行切换视图，切回主会话时恢复显示运行中/已完成回复。
   - 子任务汇总运行产生的助手回复气泡显示来源标注（`run_id`/`trigger_parent_turn_index`/`handled_turn_index`/`source_task_ids`，例如“第 1、2 轮子任务统一汇总结果”），并逐项区分各派发轮次；该气泡只包含子任务汇总，不与用户问答混排。
3. **右侧上下文/交互流**
   - 子会话：`/api/live` 返回 `context` 与 `events`；修改 `loadLiveContext` 使其渲染返回的事件（复用 `renderEvent`），不读库、不读 trace 文件；运行中轮询 `/api/live` 更新子会话右侧。
   - 主会话：自动唤醒运行复用 `/api/runs/{run_id}` 的上下文与事件渲染。
4. **自动唤醒期间发送**
   - 自动运行占用会话锁时，用户发送收到 409；前端提示“主智能体正在处理后台子任务结果，请稍候”，避免重复提交或抢锁。

### 7.5 限制

- 子智能体会话仅在当前服务进程存活期间可见；服务重启/注册表清理后消失。
- 主智能体自动唤醒/headless 汇总回复作为主会话内部轮次落库（`turn_kind="subagent_result"`），UI 历史可恢复并带来源标注；子智能体自身会话仍不落库。若 DB 写入失败，本轮仅存于内存并记录告警，重启后不保留。
- 注册表异常清空不会丢失未消费结果、通知与配额，但 UI 可能暂时看不到已完成子会话过程；运行中子会话会在后续更新时重建；trace 文件仍保留。
- 快照内容按第 7.1 节截断，子会话历史查看为摘要级而非完整原文。

---

## 8. 工具契约、工具配置与返回信封

### 8.1 `subagent` 工具 Schema

位置：`tools/subagent/impl.py`；仅 `fund` + `function_call` 可见。

```json
{
  "name": "subagent",
  "display_name": "派发子智能体",
  "description": "把一个自包含的数据查询任务派发给后台子智能体执行。调用立即返回 accepted、任务 id 和子智能体标识，不等待完成。无论成功失败，完成后结果都会自动通知主智能体并由主智能体汇总。",
  "impl_type": "local",
  "parameters": {
    "type": "object",
    "properties": {
      "task": {
        "type": "string",
        "description": "完整、自包含的任务描述：写清基金名称/代码、报告期、指标、数据来源要求和输出格式。子智能体看不到主对话，不能使用指代词。"
      }
    },
    "required": ["task"]
  },
  "truncate_records": false,
  "agents": {
    "fund": ["function_call"]
  }
}
```

- `tools/subagent/impl.py` 必须存在并提供 `run(**args)`（按 `tools/registry.py` 约定）；`registry` 通过 `run_with_envelope` 调用并包装。
- **accepted 信封生成层**：`impl.run()` 校验参数并调用管理器，返回结构化 accepted 数据（含 `task_id`、`subagent_session_id`、`state`、`message`、`active` 等）；`registry.run_with_envelope` 的 `wrap_result` 将其包装为标准 `Success` 信封，`content` 为 JSON 字符串；`truncate_records=false` 保证结果不截断。
- **拒绝/失败信封**：`impl.run()` 校验或管理器拒绝时抛出 `ToolRejection(reason, suggestion, error_type)`；`registry.run_with_envelope` 捕获后调用 `failure(reason, error_type=..., suggestion=..., tool_name="subagent")` 生成统一失败信封（需修改 registry 增加该捕获分支）；不接受无建议的泛化失败。
- 不暴露 `user_id`、`session_id`、`role`、`depth`、模型参数；全部来自运行期上下文与管理器。
- `task` 为空或超过 4000 字符返回 `parameter_error`。
- `subagent` 仅配置给 `fund` 的 `function_call` transport；CLI/评测启用子智能体时必须使用 `function_call` 模式与 `subagent/headless.py`，不通过 `cli` transport 派发（CLI 交互式工具传输不支持该异步语义）。
- `subagent` 不配置给 `fund_subagent`；即使 schema 误配，运行时角色/深度校验仍拒绝。

### 8.2 子智能体工具配置（`tools/schemas.json`）

子智能体可用工具完全由 `agents["fund_subagent"]` 决定，当前仅授予以下 8 个基金/财报数据查询工具的 `function_call`：

| 工具名 | 用途 |
| --- | --- |
| `fund_recommend` | 基金筛选/推荐 |
| `fund_detail` | 基金基本信息 |
| `fund_nav_estimate` | 净值/估值 |
| `fund_achievement` | 业绩表现 |
| `fund_holding` | 持仓 |
| `fund_announcement` | 公告 |
| `fund_analysis` | 基金分析/诊断 |
| `financial_report_query` | 财报原文检索与指标查询 |

明确不授予：`web_search`、`subagent`、`fetch_skill_list`、`read_skill`、记忆工具、历史会话工具。后续增删工具只改 `tools/schemas.json`，不改 `subagent/agent.py`。`BaseAgent` 在 `tool_names=None` 时通过 `create_tool_backend(... agent_id="fund_subagent")` 自动过滤，`ContextManager` 只在技能/记忆工具均可见时才注入相应内容。

### 8.3 派发成功信封

```json
{
  "status": "Success",
  "content": "{\"task_id\": \"task-a1b2c3d4e5f6-t2-d1-7f3a9c21\", \"subagent_session_id\": \"sub-a1b2c3d4e5f6-t2-d1-7f3a9c21\", \"parent_turn_index\": 2, \"dispatch_seq\": 1, \"state\": \"accepted\", \"message\": \"子智能体已开始执行，完成后结果会自动通知主智能体。\", \"active\": {\"session\": 1, \"session_limit\": 5, \"user\": 1, \"user_limit\": 8}}",
  "error_type": null,
  "tool": "subagent"
}
```

### 8.4 子任务完成结果信封

成功：

```json
{
  "status": "Success",
  "content": "{\"task_id\": \"task-a1b2c3d4e5f6-t2-d1-7f3a9c21\", \"subagent_session_id\": \"sub-a1b2c3d4e5f6-t2-d1-7f3a9c21\", \"parent_turn_index\": 2, \"dispatch_seq\": 1, \"task\": \"查询 005196 近一年业绩和最新持仓\", \"answer\": \"...\", \"elapsed_s\": 12.4, \"n_steps\": 2, \"n_tool_calls\": 2, \"finished_at\": \"2026-12-28T10:20:31\"}",
  "error_type": null,
  "tool": "subagent"
}
```

失败：

```json
{
  "status": "Failed",
  "content": "执行失败：子智能体在 8 步内未完成任务，未产出最终回答（已执行 8 步，共调用工具 8 次）。\n\n下一步建议：把任务拆成更小的数据查询（例如先确认基金代码，再分别查询业绩和持仓），缩小报告期或补充明确标的名称后重新派发。",
  "error_type": "exec_error",
  "tool": "subagent"
}
```

多轮/并发生成示例（同一父会话 `a1b2c3d4e5f6`）：

- 第 1 轮两个并发派发：`sub-a1b2c3d4e5f6-t1-d1-7f3a9c21`、`sub-a1b2c3d4e5f6-t1-d2-8e4b0d32`；
- 第 2 轮重试其中一个任务：`sub-a1b2c3d4e5f6-t2-d3-9a5c1e43`（新轮次、新序号、新 suffix，不复用旧 ID）；
- 每个成功结果信封的 `content` 同时带 `parent_turn_index` 与 `dispatch_seq`，与 trace 元数据一致。
- 说明：成功示例的 `content` 是任务完成时的结构化 JSON 字符串；失败示例的 `content` 沿用现有工具失败文本格式（原因+下一步建议），两者外层都是统一 JSON 信封；`handled_turn_index` 在任务完成时尚未确定，不写入终态 `content`，由通知对象/任务字段/主 trace 在汇总预占与重试时记录（见第 5.4、5.6 节）。

### 8.5 失败场景矩阵

| 场景 | error_type | 失败原因 | 下一步建议 |
| --- | --- | --- | --- |
| 单会话达到 5 个 | `exec_error` | 当前会话已有 5 个活跃子智能体，达到上限 5（附用户名下活跃数） | 等待已有子任务完成；合并同类查询；不要重复派发 |
| 单用户达到 8 个 | `exec_error` | 当前用户名下跨会话已有 8 个活跃子智能体，达到上限 8 | 等待子任务完成或减少并行派发 |
| 子任务线程全局上限（32） | `exec_error` | 系统后台子任务并发已满 | 稍后重试；减少同时派发数量 |
| 会话待消费通知达到上限（20） | `exec_error` | 当前会话待处理子任务结果过多，已触发背压 | 等待主智能体处理完已有结果后再派发；合并同类查询 |
| 子智能体尝试派发 | `parameter_error` | 子智能体运行角色禁止再次派发子智能体 | 直接使用已有数据查询工具完成任务并返回结果 |
| `task` 为空/超长 | `parameter_error` | 任务描述为空或超过 4000 字符 | 传入非空、精简、自包含的任务描述 |
| 子智能体构造失败/提示词缺失 | `exec_error` | 子智能体初始化失败（提示词文件缺失/工具初始化失败/异常摘要） | 检查 `subagent/prompts/fund_subagent.md` 与工具配置；修复后重试；期间告知用户暂不可用 |
| trace 打开失败 | `exec_error` | 子智能体 trace 文件无法创建或写入失败（附异常摘要） | 检查 `output/subagent/<safe_parent_session_id>/` 会话目录权限/磁盘后重试 |
| 子智能体步数耗尽 | `exec_error` | 在 8 步内未完成任务（附步数与工具调用次数） | 拆分任务、缩小范围、补充标的/报告期后重新派发 |
| 子智能体 LLM 调用失败 | `exec_error` | 子智能体模型调用失败（重试耗尽/服务不可用） | 稍后重新派发；若持续失败提示服务暂不可用 |
| 子智能体超时 | `exec_error` | 执行超过 180 秒 deadline，已停止后续步骤 | 缩小查询范围或拆分为更小任务后重新派发 |
| 空回答 | `empty_type` | 子智能体执行结束但没有有效回答/数据 | 细化任务、补充明确标的/报告期后重试，或改用主智能体直接查询 |
| 需要联网检索的信息 | `empty_type` | 子智能体当前未配置联网检索工具，无法查询公开网页信息 | 改用基金/财报工具可查指标，或如实向用户说明能力边界 |
| 取消/会话关闭 | `exec_error` | 主会话已关闭或任务被取消，子智能体停止执行 | 需要时在新会话重新派发 |
| 内部框架异常 | `exec_error` | 子智能体执行发生内部异常（异常类型与摘要） | 重试一次；若仍失败告知用户并保留主流程其它结果 |

说明：失败原因必须来自 `last_turn_status`、trace 结构化错误事件或捕获的异常摘要，不能直接把 `BaseAgent` 返回给用户的统一失败话术当原因；失败信封必须带具体下一步建议。

### 8.6 失败建议实现

- `tools/tool_result.py` 的 `failure()` 增加可选 `suggestion` 参数；有值时输出“下一步建议：<suggestion>”，无值保持旧行为。
- 新增 `ToolRejection`（含 `reason`、`suggestion`、`error_type`）；`tools/registry.py` 的 `run_with_envelope` 在调用 `fn(**args)` 时捕获 `ToolRejection`，输出带建议的标准失败信封；其他异常仍走原有 `classify_error`。
- 管理器/runner 生成子任务最终失败信封复用同一格式化函数，保证所有路径可被 `parse_tool_envelope` 解析。

---

## 9. 子智能体实现与代码组织

### 9.1 根目录 `subagent/` 包结构

```text
subagent/
├── __init__.py
├── models.py          # SubagentTask / SubagentSession / SubagentConfig / 通知结构
├── manager.py         # SubagentManager 单例（运行环境无关）：配额、daemon 线程、取消、任务事实清理、完成通知回调
├── runner.py          # 线程执行器：子作用域、FundSubagent 构造、顶层兜底、信封生成、任务事实更新、可选 UI 快照、trace 关闭、finally 回收
├── agent.py           # FundSubagent(BaseAgent)：schema 工具、session=False、trace 元数据、子提示词
├── headless.py        # CLI/评测无头适配器：维护 parent_turn_index，run_with_subagents 等待子任务收敛、调 run_internal 汇总，不依赖 service/UI/注册表
├── session_registry.py# 仅 UI demo 适配器使用：内存子会话投影、查询、TTL/数量清理、运行中可重建（CLI/评测不导入）
├── trace_meta.py      # 统一计算 output/subagent/<session>/ 会话目录、main.jsonl 与平铺子 trace 路径；构造元数据（父会话/轮次/派发序号/父子关联）
├── prompts/
│   └── fund_subagent.md # 子智能体系统提示词（文件名必须等于 agent_id）
```

`runtime_bridge.py` 不单独设立：`SubagentManager` 构造时注入 `on_finished(user_id, parent_session_id, payload)` 回调；UI 适配器由 `service/runtime.py` 提供回调与可选注册表，CLI/评测适配器由 `subagent/headless.py` 提供回调/等待逻辑，核心不感知 UI。

`tools/subagent/impl.py` 只做参数校验、读取作用域、调用 `SubagentManager.dispatch`；校验失败抛 `ToolRejection`。

### 9.2 `FundSubagent` 配置

```python
class FundSubagent(BaseAgent):
    agent_id = "fund_subagent"
    default_tool_mode = "function_call"
    default_max_steps = 8
```

- **工具不 hard code**：不设置固定 `tool_names`；`BaseAgent` 的 `create_tool_backend` 按 `agent_id="fund_subagent"` + `function_call` 从 `tools/schemas.json` 过滤；当前自动得到 8 个基金/财报工具，无 `web_search`。
- `session=False`、`session_recall=False`、`memory_recall=False`；不写会话库、不注入记忆/历史。
- 显式构造 `ContextManager(prompts_dir=PROJECT_ROOT / "subagent" / "prompts", session_recall=False, memory_recall=False)`；`ContextManager.prompt_path("fund_subagent")` 会加载 `subagent/prompts/fund_subagent.md`，不存在会抛 `FileNotFoundError`，由 runner 顶层兜底转为失败信封。
- trace 必须开启：构造时传入独立 `trace_output`（`output/subagent/<safe_parent_session_id>/<subagent_session_id>.jsonl`，规则见第 5.6 节，由 `trace_meta.py` 统一计算）与 `trace_metadata`（`trace_kind=subagent`、父会话、任务 id、`parent_turn_index`、`dispatch_seq`、`parent_trace_file=main.jsonl` 等）；`BaseAgent` 的 `system` 事件合并该元数据；runner `finally` 调用 `close()` 关闭 trace。
- 模型配置来自父运行快照（通过运行期作用域传给 runner），不接受模型参数指定。
- `grounding_guard` 沿用父配置（默认 `off`）。

`tools/schemas.json` 修改：

- 新增 `subagent` 工具（`impl_type: "local"`、`truncate_records: false`）：`agents: {"fund": ["function_call"]}`；
- 为第 8.2 节 8 个数据工具增加 `"fund_subagent": ["function_call"]`；
- `web_search` 保持仅 `"web": ["function_call"]`，不添加 `fund_subagent`；
- 技能、记忆、历史会话工具不增加 `fund_subagent` 归属；
- 新增 `tools/subagent/impl.py`，否则 registry 加载会报缺 `impl.py`。

### 9.3 子智能体提示词 `subagent/prompts/fund_subagent.md`

1. 身份：基金领域数据查询子智能体，任务来自主智能体，不直接与用户对话，不得反问用户。
2. 只使用 schema 实际提供的基金/财报数据工具；当前不具备联网检索能力，不得假设能调用 `web_search` 或尝试调用未提供的工具；失败时按工具返回原因与建议处理；禁止尝试派发子智能体。
3. 输出简洁结构化、便于主智能体汇总的事实；所有数字必须来自工具返回；财报保留公司/年份/报告期/页码。
4. 查不到/失败/超出能力范围如实说明信息缺口，不编造、不估算；不做投资建议、预测、目标价。

### 9.4 主智能体提示词调整

`context/prompts/fund.md` 增加（与第 5.4、5.7 节逐条对应）：

- 多个独立数据查询可拆成自包含任务时用 `subagent` 并行；简单单步查询不派发。
- 任务描述必须自包含（基金代码/名称、报告期、指标、输出要求），避免指代；不要派发依赖联网网页检索的任务。
- **用户运行（普通对话）**：派发后本轮立即返回 accepted，不阻塞等待，可继续和用户交流；用户运行中只回答用户本轮问题，不主动提及或编造尚未返回的子任务结果；**用户运行不会收到/消费子任务通知**，也不要把子任务结果混入用户问答。
- **子任务汇总运行**：只有该运行会在 `aggregate_ready` 满足后一次性收到本会话全部活跃子任务终态结果（按 `(parent_turn_index, dispatch_seq)` 排序）。请逐项说明“第 X 轮派发的任务 `<task_id>`：结论/失败原因与建议”，成功结果给出来源，失败按原因与建议说明（必要时建议用户重新派发/拆小任务，但本运行禁止调用 `subagent`，不能自行再次派发）；不得丢弃任何一条通知、不得把旧轮结果冒充用户最新问题答案、不得只回答第一个任务；没有查询子任务状态的工具。
- **新旧任务混合**：通知自带原派发轮次/派发序号/任务文本/处理轮次，跨轮结果可能集中在同一批次。统一按派发轮次与序号分组逐项说明，旧任务结果说明其原任务归属；不存在“先到先答”或用户轮合并旧通知，所有结果都由汇总运行一次统一答复。
- **记忆/历史工具限制**：汇总运行不绑定 `memory_write`/`memory_search`/`session_search`，不调用、不尝试调用这些工具；不因后台汇总修改长期记忆或召回无关历史；正常用户轮才按需使用记忆/历史工具。

---

## 10. 模块改动清单

| 位置 | 类型 | 改动说明 |
| --- | --- | --- |
| `subagent/__init__.py`、`models.py`、`manager.py`、`runner.py`、`agent.py`、`trace_meta.py` | 新增 | 线程方案核心实现（任务事实、配额、dispatch_seq 原子分配、daemon 线程、`output/subagent/<session>/` 会话目录与平铺 trace 路径、trace 元数据、任务清理）；不依赖 service/UI |
| `subagent/headless.py` | 新增 | CLI/评测无头适配器：维护主会话 `parent_turn_index`、`run_with_subagents` 等待子任务收敛、调用 `run_internal` 汇总并保证用例间清理；不导入 service/UI/注册表 |
| `subagent/session_registry.py` | 新增 | 仅 UI demo 适配器使用的内存子会话投影与清理；CLI/评测不导入 |
| `subagent/prompts/fund_subagent.md` | 新增 | 子智能体提示词（文件名匹配 `agent_id`，无 web search） |
| `tools/subagent/impl.py` | 新增 | 工具 `subagent` 薄入口，返回结构化 accepted 或抛 `ToolRejection` |
| `tools/schemas.json` | 修改 | 新增 `subagent`（`impl_type: local`，仅 fund）；8 个数据工具增加 `fund_subagent`；`web_search` 不增加 |
| `tools/tool_result.py` | 修改 | `failure()` 支持 `suggestion`；新增 `ToolRejection` |
| `tools/registry.py` | 修改 | 捕获 `ToolRejection` 输出带建议的精确失败信封 |
| `harness/tool_context.py` | 修改 | 增加 `session_id`、`parent_turn_index`、`agent_role`、`agent_depth`、`subagent_task_id` 等作用域接口 |
| `harness/agent.py` | 修改 | 运行期压入 session/role/depth/`parent_turn_index` 与会话 trace 目录；实现 `run_internal(notifications, parent_turn_index)`：消息栈严格为 `HumanMessage(内部标记)` + 内部载荷 `SystemMessage`，以 `turn_kind="subagent_result"`、`source_task_ids_json` 必写主会话轮次，不绑定 `subagent`/记忆/历史工具，关闭 note/session 自动召回、保留 preference 注入；修改 `_persist_turn`：主智能体所有运行即使空回答/失败也不提前 return，必须写失败说明/状态（子智能体走 `session=False` 不落库），并把持久化调用保证放在统一收尾路径（异常/正常/空回答都执行一次尝试）；`system` trace 事件支持 `trace_metadata`/`parent_turn_index`；记录派发/结果关联事件（含 t/d、attempt 与 handled_turn_index） |
| `harness/agents/fund_agent.py` | 修改 | 支持内部通知轮次、子任务结果纳入 observations、向派发工具提供运行配置、`parent_turn_index` 与会话 trace 目录 |
| `eval/base.py`、`eval/runner.py`、`eval/rag/rag_eval.py`、`eval/web/web_eval.py`、`eval/memory/runner.py`、CLI ctl 入口 | 修改 | 每条 case 运行前确定唯一 `session_id`，把主 trace 输出改为 `output/subagent/<safe_parent_session_id>/main.jsonl` 并传入 `FundAgent`；记录 `trace_file`/`session_id`；`reuse_trace` 改为通过历史记录/会话目录复用主+子 trace；`eval/runner.py` 不再使用临时 trace；启用子智能体时改用 `subagent/headless.py::run_with_subagents`、`function_call` 且不过滤 `subagent`；不依赖 service/UI/注册表 |
| `eval/trace.py`（或新增 `eval/subagent_trace.py`） | 修改/新增 | 只读 trace bundle helper：从 `output/subagent/<safe_parent_session_id>/main.jsonl` 及其同目录 `sub-*.jsonl`/事件 `child_trace_file` 读取并解析子 trace，按 `task_id`/`subagent_session_id`/`parent_turn_index`/`dispatch_seq` 关联并按轮分组；不导入 Agent/UI |
| `service/runtime.py` | 修改（仅 UI demo） | `TRACE_ROOT`/主 trace 输出改为 `output/subagent/<safe_parent_session_id>/main.jsonl`；slot 维护 `parent_turn_index` 并每次主运行递增；从核心 `SubagentManager` 读取通知/门控做调度交接、自动唤醒与重试上限、释放锁后兜底 `_try_schedule` 防丢失唤醒、`active_run` 摘要、合并活跃父会话与内存子会话、子会话 live 读取、挂载注册表并注入 `on_finished` 回调；**不改 `slot()` 锁行为** |
| `service/README.md` | 修改（仅 UI demo 文档） | UI trace 路径说明从旧目录更新为 `output/subagent/<safe_parent_session_id>/main.jsonl`（主/子 trace 同目录） |
| `service/app.py` | 修改（仅 UI demo） | `/api/sessions` 返回 `subagents` 与 `active_run`（含活跃父会话）；`/api/live` 与 turns 支持内存子会话并优雅降级；`/api/sessions/{sid}/turns` 返回主会话轮次的 `turn_kind`/`source_task_ids`；不新增独立 active-run 接口 |
| `service/static/app.js`、`style.css`、`index.html` | 修改（仅 UI demo） | 左侧会话树缩进/状态；查看会话与主运行轮询解耦，主运行中可点击子会话；子会话只读并渲染 `/api/live` 事件；通过会话摘要 `active_run` 发现自动唤醒并复用 `/api/runs/{run_id}`；历史/实时主会话按 `turn_kind="subagent_result"` 标注内部汇总轮次与来源，不渲染为普通用户气泡 |
| `session/store.py` | 修改（主会话持久化） | `session_turns` 向后兼容迁移两列：`turn_kind TEXT NOT NULL DEFAULT 'user'`、`source_task_ids_json TEXT NOT NULL DEFAULT '[]'`；`append_turn`/`Turn`/`load_turns` 支持可选 `turn_kind`、`source_task_ids`；子智能体仍绝不写该表 |
| `context/manager.py` | 修改 | `refresh` / 记忆与历史召回支持按运行关闭 note 自动召回与 session 自动召回（`run_internal` 传 `memory_recall=False`、`session_recall=False`），长期偏好仍按现有机制注入；允许按运行绑定工具时排除记忆/历史工具而不影响主相对工具配置 |
| `memory/store.py` | 修改 | 写路径（`memory_write` 读改写）按 `(agent_id, user_id)` 增加进程内可重入锁；读路径可取锁内快照后锁外计算；子智能体与汇总运行不调用，跨进程文件锁仍不支持（见第 5.7、11.2 节） |
| `compact/compactor.py` | 验证/小修 | 确认 L2 重建包含主会话 `turn_kind="subagent_result"` 行；缺行/未落库轮次保留原 chunk 不丢；新增压缩单测（见第 11.1 节） |
| `context/prompts/fund.md` | 修改 | 子智能体派发、结果处理策略、新旧任务区分、内部汇总轮次不调用记忆/历史工具与记忆处理规则 |
| 数据工具线程安全修复 | 实现阶段检查 | 将 `financial_report_query` 等模块级 `_last` 改为线程局部/调用隔离 |

**明确不改动**：

- 不给子智能体写 `session_turns` 任何子会话行，不建子智能体专用表；`session/store.py` 仅为主会话增加 `turn_kind`/`source_task_ids_json` 两列迁移与内部轮次写入支持（用户轮行默认 `turn_kind="user"`，既有行为兼容）；
- 不新增 `subagent_tasks` 表；
- 不生成子会话 `live.json`、`events.jsonl`、`result.json` 等 UI 状态文件；
- 不改 `ChatRuntime.slot()` 的锁内构造行为；
- 不让 trace/评测依赖 service session 前缀、内存注册表或 `/api/*`；
- 主 trace 与子智能体 trace 均写入 `output/subagent/<safe_parent_session_id>/`（`main.jsonl` + 平铺 `sub-*.jsonl`），不作为 UI 数据源；不再创建子智能体专用子目录。

---

## 11. 测试与验收

### 11.1 测试场景

| 类别 | 场景 | 预期 |
| --- | --- | --- |
| 派发 | 主智能体调用 `subagent(task)` | 立即返回 accepted、task_id、subagent_session_id；主智能体不阻塞 |
| 配额 | 同会话第 6 个 / 同用户跨会话第 9 个 / 子任务线程全局第 33 个 | 立即返回 Failed，原因与建议准确；不排队；前序任务继续 |
| 通知背压 | 会话待消费通知达到上限再派发 | 返回 Failed（原因+建议），不丢弃已有通知/结果 |
| 并发竞争 | 多线程同时派发 | 不超 5/8/32，无计数错乱；子任务线程总数有界 |
| 工具配置 | 修改 `tools/schemas.json` 增删 `fund_subagent` 权限 | 子智能体工具 schema 随之变化，无需改 `subagent/agent.py` |
| 工具范围 | 检查子智能体实际工具列表 | 为 8 个基金/财报工具；不含 `web_search`、`subagent`、技能/记忆/历史工具 |
| 嵌套兜底 | 误配 schema 让子智能体可见 `subagent` 并尝试调用 | 运行期仍拒绝，返回“禁止再次派发子智能体” |
| 提示词加载 | 检查 `FundSubagent` 提示词来源 | 从 `subagent/prompts/fund_subagent.md` 加载；缺失时失败信封带原因/建议且配额释放 |
| 构造/运行异常 | 构造失败、trace 打开失败、工具初始化异常 | 生成失败信封，原因具体、有建议；配额释放、线程退出 |
| 子智能体不落库 | 子任务完成后检查 `sessions.db` | 无子会话 `session_turns` 行、无 `subagent_tasks` 新表；UI demo 下子会话仅在内存注册表，CLI/评测不创建注册表 |
| 主会话内部轮次落库 | 子任务完成触发自动唤醒/headless 汇总 | 主会话追加一行 `turn_kind="subagent_result"`、`source_task_ids_json` 含对应 task_id、`answer` 为主智能体汇总；子会话行不存在；刷新历史可恢复并按内部事件标注，不显示普通用户气泡 |
| 阈值压缩-未回复 | 子智能体运行中、会话上下文达到阈值触发 L1/L2 压缩，之后子智能体才完成 | 待消费通知/任务不受压缩影响；L2 可重建旧派发轮（DB 有 accepted 摘要）；用户轮仍只回答用户问题不消费通知；全部终态后由 UI 自动唤醒或 headless 汇总运行处理通知，通知自包含任务文本/结果，并落新 `turn_kind="subagent_result"` 主轮次 |
| 阈值压缩-部分回复 | 多个子任务中 A 已汇总并落库、B 仍运行，此时触发压缩 | A 的汇总轮（`turn_kind="subagent_result"`、`source_task_ids_json` 含 A）可被 L2 从 DB 重建，回复摘要不丢；用户轮行不含子任务结果且 `source_task_ids_json=[]`；B 通知/任务独立保留，B 完成后新轮汇总落库；DB 无子会话原始长文，但 trace 保留子 trace |
| 阈值压缩-DB 缺行/写失败 | 手动删除某 `session_turns` 行或模拟 `append_turn` 失败后触发 L2 | 该轮保留原文 chunk（`kept_no_row`/`dropped` 指标记录）不静默丢失；后续运行不崩溃；重启后未落库内部轮次缺失（已知限制） |
| 记忆处理 | 主会话正常轮、UI 自动唤醒轮、headless 汇总轮分别运行 | 子智能体不读不写记忆/历史；正常用户轮沿用偏好+note/历史召回与 `memory_write`；内部轮关闭 note/session 自动召回、不绑定 `memory_write`/`memory_search`/`session_search`，偏好仍注入；不因后台汇总自动写长期记忆 |
| 内存子会话 | 派发后检查注册表/接口 | 出现 `SubagentSession`（running → succeeded/failed），包含任务、回答、上下文、事件、结果信封；快照截断生效 |
| 首轮活跃父会话 | 新会话首轮派发子智能体、主轮未结束 | `/api/sessions` 返回活跃父会话临时摘要+子会话；左侧列表能看到子会话；前端轮询刷新 |
| UI 左侧 | 打开 UI | 主会话下缩进显示子会话及状态，完成后状态更新；服务重启后子会话消失 |
| 点击子会话 | 主运行中/运行结束后点击 | 主运行轮询不中断；中间显示内存轮次，右侧显示内存上下文与 `/api/live` 事件；输入框只读 |
| 自动唤醒 | 子任务完成时主会话空闲 | 主智能体自动生成回复并推送 UI；以 `turn_kind="subagent_result"` 落主会话库并标来源；不出现普通用户气泡；自动运行不绑定 `subagent`/记忆/历史工具 |
| 忙碌排队 | 主会话正在跑时子任务完成 | 不打断当前轮；当前轮结束后按交接协议自动运行处理通知 |
| 统一门控与用户运行隔离 | 第 1 轮派发 A；A 完成前/完成后用户连续发新问题并派发 B；分别验证 A 先完成、B 先完成、同时完成 | 用户运行只回答用户问题且 `source_task_ids_json=[]`，不消费/混入通知；`active_count>0` 或 `pending>0` 时不得汇总；A/B 都终态后 UI 自动唤醒与 headless 均调用同一 `try_claim_aggregate_batch(..., handled_turn_index)`，一次排序汇总 A+B，无先到先答、无重复消费、无饥饿 |
| UI 与 ctl/headless 行为一致性 | 同一组多子任务、多轮、部分失败/超时期望场景，分别在 UI demo 与 headless 运行 | 聚合门控判定、批次排序、统一汇总答复条目顺序与内容口径、主会话 DB 本轮次 `turn_kind="subagent_result"`/`source_task_ids_json`、trace 关联字段完全一致；差异仅调度（UI 自动唤醒、headless 同步等待） |
| 汇总运行入库失败/空回答 | 模拟汇总运行 LLM 异常/步数耗尽/空回答/`append_turn` 成功与失败 | 成功或失败都尝试写 `session_turns`：成功 `status="ok"`，失败/空回答 `status="error"`/`exhausted` 且 `answer` 有说明；DB 写失败不中断主流程、`round_turns[-1]=None`、L2 保留原文；重试同批同 query 独立轮次，不重复消费 |
| 汇总轮消息与 L2 匹配 | 检查 `run_internal` 消息栈与 DB 行 | 恰有一条 `HumanMessage` 且文本逐字符等于 `query` 内部标记；完整通知载荷只在内部上下文 `SystemMessage`；L2 `same_query` 匹配并成功重建旧汇总轮，缺行/错配保留原文 |
| 汇总重试主轮次与 handled 更新 | 模拟首次汇总运行失败/空回答后重试 1 次 | 两轮各自 `parent_turn_index` 递增、各自尝试落库（失败轮 error + 成功轮 ok、同 query/同 `source_task_ids_json`、不同 `turn_index`）；重试前 `handled_turn_index` 整批更新为重试轮；不重复消费/入队；最多重试 1 次，再失败停止并保留失败运行态 |
| `parent_turn_index`/`turn_index` 分离 | 某主轮 `append_turn` 失败后继续下一主轮；检查 ID/trace/L2 | ID/trace/通知使用 `parent_turn_index` 连续递增；DB `turn_index` 为实际落库行号可能落后；L2 用 `round_turns` 的 `turn_index` 取行，不按数值相等对齐；失败轮 `round_turns=None` 保留原 chunk |
| 汇总失败/超时/取消 | 多个子任务中部分失败/超时/取消/步数耗尽 | 每个终态都有带具体原因+建议的 Failed 信封并计入通知；都终态后只触发一次统一汇总；不生成部分汇总答复；deadline 时取消剩余任务并补 timeout/cancelled 终态通知 |
| 调度交接异常 | 自动运行线程启动失败/运行异常 | `slot.lock` 不泄漏；批次回滚/重试上限生效；后续用户请求可继续 |
| 失败回传 | 步数耗尽/LLM 异常/超时/空回答/取消/需要联网 | 生成 Failed 信封，原因来自结构化数据且具体，有下一步建议，通知主智能体 |
| 死锁回归 | 主运行调用 `subagent` 与子线程同时完成；多会话并发自动唤醒；管理器锁与 slot.lock / 注册表锁交错 | 无死锁；回调不持管理器锁；管理器锁内不获取 slot/注册表锁；注册表锁不获取管理器/slot 锁；主锁不被阻塞 |
| 丢失唤醒竞态 | 用户运行 `finally` 持锁检查门控为假 → 最后子任务在释放锁前 finalize 且回调抢锁失败 → 用户释放锁 | 用户释放锁后的兜底 `_try_schedule` 立即发现 `aggregate_ready` 并调度汇总；通知不滞留，无需等下一条用户消息 |
| 强制超时不重复/配额 | 模拟子任务阻塞在慢 I/O，headless 总 deadline 先到 | `expire_session_tasks` 一次生成 timeout 通知并降 `active_count`；汇总只消费一次；慢线程返回后不再覆盖结果/重复通知/重复回调，且此时才释放其配额；下一个用例不串结果 |
| 线程饥饿 | 一个或数个慢工具任务长时间阻塞 | 其他会话仍可访问；超配额拒绝而非排队；无固定池被占满问题；每会话最多一个自动唤醒 |
| 注册表故障注入 | 运行中 `registry.clear()`、通知消费前清理、清理与更新并发、注册表抛异常 | 不 500；运行中可重建投影；不丢未消费通知/结果；配额正确释放；已完成投影丢失可优雅降级 |
| 任务事实清理 | 终态+已消费+超 TTL/数量 | `SubagentTask` 与投影按规则清理；未消费/运行中保留；trace 保留 |
| 资源回收 | 任务完成/失败/超时/取消/服务退出 | 配额正确释放；daemon 线程随进程退出；trace 句柄关闭；无无限增长 |
| 线程安全 | 多子线程并发调用同一数据工具；UI 读快照 | trace/结果不串；无共享缓存污染；UI 不与子线程共享可变对象 |
| CLI/Eval 无 UI | 通过 `python -m eval.cli` / eval runner 运行带子智能体的 case | 不启动 service、不导入/调用 `ChatRuntime`、不创建内存注册表、不访问 `/api/*`；headless 适配器等待本会话全部活跃子任务终态后统一一次汇总出最终回答 |
| Headless 收敛 | 多个子任务不同时间完成/部分超时/deadline | 中途只收集不提前回复；全部终态（或 deadline 取消剩余并生成超时/取消信封）后一次 `run_internal` 汇总；单一最终回答；主 trace 最后一次 `final` 生效；超时原因写入 trace；用例结束无残留任务/通知 |
| 记忆/会话召回隔离 | 子智能体执行、自动唤醒/headless 内部轮 | 子智能体无记忆/历史工具且 `memory_recall=False`；内部轮 `memory_recall=False`、`session_recall=False`、不绑定记忆/历史工具；偏好仍注入；不自动写长期记忆 |
| Trace 目录 | 检查任意会话的 trace 输出 | 路径为 `output/subagent/<safe_parent_session_id>/main.jsonl`；全部子 trace 为同目录 `sub-*.jsonl`；不生成任何子智能体专用子目录；主 trace 多轮追加 |
| 不安全 session ID 安全化 | 用含 `/`、`:`、超长或中文的 case ID 作为 `parent_session_id` 运行 | `safe_parent_session_id` 只含 `[A-Za-z0-9_.-]` 且长度合规，必要时追加短 hash 防碰撞；目录/子 trace 文件名合法；原始 `parent_session_id` 在元数据中完整保留；不同 case 清洗后不冲突 |
| Eval Trace Bundle | 评测读取主 trace 与子 trace | 新增 helper 从 `output/subagent/<safe_parent_session_id>/` 会话目录的 `main.jsonl` 事件/同目录 `sub-*.jsonl` 读取并解析子 trace；按 `task_id`/`subagent_session_id`/`parent_turn_index`/`dispatch_seq` 关联及按轮分组；不导入 Agent/UI；`reuse_trace` 可复用主+子 trace |
| Trace 归属 | CLI/评测并发派发多个子任务 | 主/子 trace 都在 `output/subagent/<safe_parent_session_id>/` 平铺；task_id/subagent_session_id 含父会话、轮次、派发序号、suffix；system 事件含 parent_session_id/parent_turn_index/dispatch_seq/task_id/subagent_session_id/agent_id/agent_role/depth/parent_trace_file/tools；子 trace 关闭完整 |
| Trace 关联 | 评测通过主 trace 查子任务 | 主 trace 的 `subagent_dispatch` / `subagent_result` 含 task_id、subagent_session_id、parent_turn_index、dispatch_seq、child_trace_file（同目录文件名），可关联到子 trace；父 trace 多轮 final 取最后一次 |
| 多轮/并发 ID | 同一父会话第 1 轮派发 2 个、第 2 轮派发 1 个；同轮并发派发 | 同轮 t 相同、d 递增；跨轮 t 递增、d 继续递增；每个 ID/文件名唯一且可直接看出轮次和派发顺序；重试使用新 d 和 suffix；重启后 suffix 仍保证唯一，元数据权威 |
| 新旧任务混合：统一门控排序 | 第 1 轮派发 A，用户第 2 轮派发 B；分别验证 A 先完成、B 先完成、两者同时完成 | 任一先完成都只入队不提前答复；A/B 都终态后一次汇总，同批按 `(parent_turn_index, dispatch_seq)` 排序；每条通知带派发轮次/序号与任务文本；无丢通知、无重复消费；旧结果按原任务解释 |
| 新旧任务混合：用户运行不消费旧通知 | 第 1 轮 A 已完成但 B 仍活跃（或 A/B 均完成待汇总）时用户发新问题并派发 C | 用户运行只回答新问题、`source_task_ids_json=[]`，不合并 A/B；待 A+B+C 全部终态后由一次汇总运行统一答复，`handled_turn_index` 为该汇总轮而非用户轮；A/B/C 各自独立、互不覆盖；主 trace 结果事件带 `parent_turn_index` 与 `handled_turn_index` |
| 新旧任务混合：配额/UI/清理 | A 完成未消费时派发 B；之后 A 被消费进入 TTL | 已完成 A 不占活跃配额但未消费通知占待消费上限；B 正常运行；UI 旧/新子会话按 t/d 排序共存，点击互不影响；旧项清理不删 trace、不影响 B；A/B 通知均只消费一次 |
| 新旧任务混合：自动唤醒不扩散 | 本批含旧 A 与新 B 的统一汇总结果触发自动唤醒 | 汇总运行不绑定 `subagent` 工具，不因结果自动派发新任务；一次统一说明本批全部结果并等待用户下一轮指令；UI 自动回复带原派发/处理轮次标注 |
| Eval 多轮分组 | 评测读取同一会话多轮子 trace | bundle 按 `parent_turn_index` 分组、按 `dispatch_seq` 区分同轮并发/重试；`reuse_trace` 读取旧会话目录中的 `main.jsonl` + `sub-*.jsonl`；`eval/runner.py` 不残留临时 trace 文件 |
| UI 汇总运行期间发送 | 自动唤醒汇总运行占用 slot.lock 时用户发送消息 | 返回 409 提示稍候；不打断汇总、不消费/不丢通知；汇总结束释放锁后可正常发送 |
| 服务重启/途中崩溃 | 活跃子任务运行中重启；或汇总运行途中重启 | 活跃任务/内存注册表丢失且不补通知、不伪造结果；已落库主轮次（含汇总轮）、失败尝试轮、记忆文件与 trace 保留；汇总途中已预占批次 `consumed=True` 重启后不自动重放，无伪造汇总答复；重启后新用户运行可正常继续 |
| 溯源 | 主智能体引用子任务结果数字 | 进入 observations，GroundingGuard 通过 |

### 11.2 已知限制

- 子智能体会话不持久化，服务重启或注册表清理后不可查看；这是“内存子会话、不落库”方案的预期取舍。
- 自动唤醒/headless 汇总产生的主智能体回复以 `turn_kind="subagent_result"` 落主会话库，UI 历史可恢复；子智能体原始明细不进 session DB，只在 `output/subagent/<session>/sub-*.jsonl` trace 与消费前任务结果中保留（已消费后按 TTL 清理），后续追问需要细粒度数据时需重新派发。
- 主会话 DB 写失败时 `_persist_turn` 记录告警但不中断主流程，该主运行轮次仅存于当前内存消息栈（L2 保留原文不丢），服务重启后会缺失；属于既有 DB 失败风险（用户轮与汇总轮均适用）。
- `memory_store` 现有文件本身无跨进程文件锁；本方案按第 5.7 节为同进程 `(agent_id, user_id)` 写路径增加进程内可重入锁，子智能体不读写记忆、内部汇总轮不绑定记忆工具，因此不引入子线程写记忆竞争；多 worker 进程部署不在本方案支持范围，不做跨进程文件锁。
- 线程无法强杀：卡在阻塞 I/O 的子任务需等调用超时/返回后协作退出；期间占用配额，但不无上限增长。
- 子智能体暂不支持联网检索（`web_search`）；需要联网信息的任务不能由子智能体完成。
- 多 uvicorn worker 部署时各进程配额与注册表独立；本方案假设单主服务进程运行（与 `service/README.md` 启动方式一致）。
- 汇总运行（UI 自动唤醒 / headless）失败最多重试一次，最终仍失败时保留失败运行态/记录与已落库失败说明，不无限重试、不自动重放已消费批次。
- `parent_turn_index`/`dispatch_seq` 为进程内会话计数器，服务重启或 session slot 重建后从新起点计数；随机 suffix 保证 ID/文件名不冲突，历史归属以 trace 元数据、主 trace 事件时间戳和会话目录为准。
- trace 统一在 `output/subagent/<safe_parent_session_id>/`：主 trace 与全部子 trace 平铺，不创建子智能体专用子文件夹；服务/评测清理 trace 目录由运维或评测策略决定。
- 同一会话多轮/新旧子任务可能交错完成，旧任务结果晚于新任务到达是异步模型的正常现象：统一门控要求同会话全部活跃子任务终态后才生成唯一汇总答复，通知按 `(parent_turn_index, dispatch_seq)` 排序，由通知的原派发轮次/序号、`handled_turn_index`、主提示词约束和 UI 标注保证归属；用户在此期间仍可正常对话，但不会提前得到部分子任务答复（CLI/评测总 deadline 到达时取消剩余任务并生成 timeout/cancelled 终态后统一汇总）。服务重启时仍活跃的旧任务会丢失（内存任务/daemon 线程随进程结束），不会补发通知，但已写主/子 trace 仍保留。

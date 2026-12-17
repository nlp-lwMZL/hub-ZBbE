# 多轮会话记忆 —— 实现说明

## 启动

```bash
cd D:/project/react_financial_agent/src
python -m uvicorn serve_memory:app --host 127.0.0.1 --port 8001
```

打开 <http://127.0.0.1:8001> 。

- 首次启动约 **26 秒**（预加载 184MB bge 模型），这期间端口不监听，等日志出现 `预加载完成，服务就绪` 再访问。
- 只需 `DEEPSEEK_API_KEY`。本项目没有 `.env`，缺 key 时会自动从 `D:\project\序列标注项目\.env` 借。
- 用 `curl` 排查时加 `--noproxy 127.0.0.1`，否则会走系统代理、看到 502 而非真实状态。
- 换机器时把 python 路径换成装了 torch 的那个（PATH 里的 python 没有 torch / faiss）。

启动过程的完整分段（每步耗时、端口何时开始监听、失败排查）见 **§2**。

---

对应代码：
- `src/react_fc_memory.py` —— 核心（`ChatSession`）
- `src/serve_memory.py` —— HTTP 服务
- `index_memory.html` —— 前端

原有的 `react_function_calling.py` / `serve.py` / `index.html` **一行没改**。

---

## 0. 一句话原理

**会话状态就是一份 `messages` 列表。**

LLM 本身没有记忆，它每次只看到你发给它的那串消息。所以「记住上一轮」的唯一办法是：
把上一轮的问答留在列表里，下次连列表一起发过去。

```
单轮：messages = [system, user]                    → 每次都是新的
多轮：messages = [system, user1, asst1, user2, ...] → 越用越长
```

本功能做的事，就是管理这个列表的**增长**、**截断**和**并发安全**。

---

## 1. 为什么不能复用 `run()`

原版签名：

```python
def run(question: str, max_steps: int = 10) -> Generator[dict, None, None]:
    messages = [
        {"role": "system", "content": FC_SYSTEM_PROMPT},
        {"role": "user",   "content": question},
    ]
    ...
```

第一行就重建了 `messages`，签名里也没有历史入口。要复用只能改原文件。

所以 `react_fc_memory.py` 重写了循环，差异只有三处：

| | `run()` | `ChatSession.ask()` |
|---|---|---|
| 起点 | 空 `messages` | `list(self.messages)` 历史副本 |
| 终点 | yield 完就丢 | 按策略写回 `self.messages` |
| 统计 | 无 | 记录每轮 token / 上下文大小 |

ReAct 循环本体（调 LLM、判断 `tool_calls`、执行工具、回填 `role=tool`）完全一致。

---

## 2. 启动流程

启动命令见文档开头。它在 **26 秒内是连不上的** —— 整个启动分四段，第三段完成前端口根本不监听：

| 阶段 | 实测耗时 | 做什么 | 端口状态 |
|---|---:|---|---|
| A. `import serve_memory` | 1.6s | 读环境变量、注册路由、建空 `_SESSIONS` | 未监听 |
| B. lifespan 预加载 | 28.0s | 读 FAISS 索引 + 加载 bge 模型 | 未监听 |
| C. 绑定端口 | <0.1s | `create_server()` | **开始监听** |
| D. 首个建会话请求 | +0.6s | 懒加载 `ChatSession` | 已监听 |

上面是**逐段计时**（冷启动，合计 30.4s）；uvicorn 端到端实测 **26.3s**，差的 4 秒见 §2.7。

### 2.1 阶段 A：`import serve_memory`（约 1.6s）

模块级代码按顺序执行六件事：

```python
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # ① torch 与 numpy 的 OpenMP 冲突
sys.path.insert(0, str(Path(__file__).parent))          # ② 让 from tools import 能找到兄弟模块

if not os.getenv("DEEPSEEK_API_KEY"):                   # ③ 缺 key 时从同级项目借
    load_dotenv(r"D:\project\序列标注项目\.env")

logging.basicConfig(level=logging.INFO)                 # ④
_SESSIONS: dict[str, dict] = {}                         # ⑤ 会话仓库（空）
app = FastAPI(title=..., lifespan=lifespan)             # ⑥ 建 app + 注册路由
```

① 不设会在 import torch 时直接崩（`OMP: Error #15`），这是本机 torch + numpy 的老问题。
③ 只在没有环境变量时兜底，`load_dotenv` 默认 `override=False`，不会覆盖你已经 export 的值。

**这一阶段完全不碰 torch。** 实测 `import serve_memory` 只要 1.6 秒，因为：

| 重依赖 | 在哪 import |
|---|---|
| `tools`（faiss / numpy） | **lifespan 里**才 import |
| `react_fc_memory`（连带 `tools`、`react_function_calling`） | **建会话时**才 import |
| `sentence_transformers`（torch） | `_get_embed_model()` 函数内部 |

延迟导入换来的是「改一行代码重启只要 1.6 秒就开始预加载」，而不是先花 10 秒 import 一堆用不上的东西。

路由共 12 条：8 条业务（`/`、`/health`、`/api/session*`、`/api/chat`）+ FastAPI 自带的 4 条文档路由。

### 2.2 阶段 B：lifespan 预加载（28s，占启动时间 90%）

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("预加载 FAISS 索引和本地 bge 模型...")
    from tools import _load_rag, _get_embed_model
    await asyncio.to_thread(_load_rag)
    await asyncio.to_thread(_get_embed_model)   # 约 20 秒，否则首个请求会卡住
    logger.info("预加载完成，服务就绪")
    yield
    _SESSIONS.clear()                            # 关闭时清空会话
```

两个预加载步骤的实测：

| 步骤 | 实测 | 具体做什么 | 失败会怎样 |
|---|---:|---|---|
| `_load_rag()` | **0.21s** | `faiss.read_index()` 读 20MB 索引 + 读 15MB meta JSON，得到 10353 条 × 512 维 | 索引缺失 → `RuntimeError`，服务起不来 |
| `_get_embed_model()` | **28.0s** | import torch + `SentenceTransformer(184MB bge)` + 设 `max_seq_length=512` | 模型目录缺失 → `RuntimeError`，服务起不来 |

源码里那句注释写的是「约 20 秒」，实测 **28.0 秒** —— 注释偏乐观了，别按 20 秒规划超时。

**为什么必须预加载，不能等第一次请求再懒加载：** 那样第一个用户的提问要多等 28 秒，
前端只能看到转圈，用户会以为卡死并刷新重问 —— 结果是更多请求一起卡在同一个锁上。

`asyncio.to_thread` 的作用是不阻塞事件循环。但此时端口还没监听、没有任何请求在跑，
所以这个写法严格说是「预防性」的：真正的价值是**别在 lifespan 里直接做同步阻塞 IO** 这个习惯本身。

### 2.3 阶段 C：绑定端口

uvicorn 的顺序是 **`lifespan.startup()` 跑完 → 才 `loop.create_server()` 监听**。

`netstat` 实测（端口 8013，每 3~10 秒查一次）：

| 时刻 | 该端口 LISTENING 条目 |
|---|---:|
| 启动后 2s | 0 |
| 启动后 8s | 0 |
| 启动后 15s | 0 |
| 启动后 25s | **1** |

所以预加载的 25 秒里端口确实不监听。**但客户端看到的报错完全取决于环境，这是最容易误判的地方：**

| 客户端 | 未就绪时看到什么 | 为什么 |
|---|---|---|
| `curl`（走 `http_proxy`） | **`HTTP/1.1 502 Bad Gateway`**，约 2 秒 | 本会话环境有 `HTTP_PROXY=http://127.0.0.1:62939`，curl 把 localhost 请求也发给代理，代理连不上后端就回 502 |
| `curl --noproxy 127.0.0.1` | 连接**超时**（不是立即 refused） | 本机对未监听的 loopback 端口是超时行为；对照实验连 8099 也是超时而非拒绝 |
| 浏览器 | 页面加载失败 | 同代理或直连行为 |

**所以排查时必须加 `--noproxy`**，否则你看到的是代理的 502，会误以为服务本身报错：

```bash
curl -s --noproxy 127.0.0.1 --max-time 3 http://127.0.0.1:8001/health
```

等待就绪的正确写法 —— `--retry` 会重试 502 和超时，而 `--retry-connrefused` 在这里**完全无效**（根本不是 refusal）：

```bash
curl -s --noproxy 127.0.0.1 --max-time 3 --retry 30 --retry-delay 2 \
     http://127.0.0.1:8001/health
```

更省事的办法是盯日志里那行 `预加载完成，服务就绪`。

### 2.4 阶段 D：首个请求还会慢一次

启动完成不代表一切就绪，还有两个懒加载点在请求路径上：

| 懒加载点 | 触发时机 | 代价 |
|---|---|---|
| `from react_fc_memory import ChatSession` | 第一次 `POST /api/session` | 约 0.6s（连带 import tools） |
| `get_client()` | 第一次 `ask()` | 校验 `DEEPSEEK_API_KEY`，缺了才报错 |

第二条要特别注意：**启动成功 ≠ key 配好了。** 缺 key 时服务照常起、`/health` 照常返回 200，
直到第一次提问才在 `_worker` 里抛 `RuntimeError: 缺少环境变量 DEEPSEEK_API_KEY`，
并以 SSE `error` 事件返回给前端。所以「能打开页面」不能证明配置正确，得真问一句。

### 2.5 启动检查清单

```bash
curl -s --noproxy 127.0.0.1 http://127.0.0.1:8001/health
# {"status":"ok","model":"deepseek-v4-flash","sessions":0}
```

`sessions: 0` 说明是新进程 —— 会话存在内存里，重启即清零（见 §9 限制 1）。

| 现象 | 原因 | 处理 |
|---|---|---|
| 立刻 curl 报 **502** | 走了代理，后端还没监听 | 正常；加 `--noproxy 127.0.0.1` 再看 |
| 立刻 curl 超时（无响应） | 预加载未完成，端口未监听 | 等，别重启 |
| 40 秒后仍连不上 | 预加载抛异常 | 看日志里的 `RuntimeError`（索引或模型路径） |
| `/health` 正常但提问报缺 key | `DEEPSEEK_API_KEY` 没设且共享 `.env` 不存在 | 设环境变量或确认 `.env` 路径 |
| 日志刷 `OMP: Error #15` | 漏了 `KMP_DUPLICATE_LIB_OK` | 用 `python -m uvicorn` 起（模块已 `setdefault`），别手工拆 import |

### 2.6 不要加的两个参数

```bash
python -m uvicorn serve_memory:app --workers 4    # ✗ 会话各存各的
python -m uvicorn serve_memory:app --reload       # ✗ 每次改文件都要重等 26 秒
```

`--workers 4` 会起 4 个独立进程，`_SESSIONS` 是模块级字典，四个进程各有一份。
同一个 `session_id` 落到别的进程就 404。多进程要横向扩展只能换 Redis（见 §9 限制 4）。

`--reload` 每次热重载都会重跑 lifespan，等于每次改代码等 26 秒。开发时直接 Ctrl-C 重启更快。

### 2.7 冷启动 vs 热启动

同一台机器两次测量：

| 测法 | 结果 |
|---|---:|
| 进程内逐段计时（冷） | 30.4s |
| uvicorn 端到端（第二次跑） | 26.3s |

差的 4 秒最可能来自**操作系统文件缓存**：第一次要真从磁盘读 184MB 权重，第二次已在页缓存里。
换台干净机器第一次跑会比 26.3s 更慢，别把这个数字当固定值。

真正的时间结构是：**bge 模型加载 28 秒，其余全部加起来不到 2.5 秒。**
想加快启动只有三条路 —— 换更小的 embedding 模型、把模型转成 ONNX、或者干脆接受它。

---

## 3. 执行流程

一次提问要穿过四个执行环境：**浏览器 → 事件循环 → 线程池 → 事件循环 → 浏览器**。
中间跨越两次线程边界，这是理解整套代码的关键。

### 3.1 全景

```
浏览器 index_memory.html
   │  POST /api/chat  {session_id, question}
   ▼
【事件循环·主线程】serve_memory.py
   │  chat()        → _get_entry 校验（404/空问题在此拦掉）
   │  _stream_chat()→ yield start → 抢 lock → run_in_executor
   ▼ ────────────── 线程边界 ──────────────
【线程池·工作线程】_worker()
   │  session.ask(question, on_step=_on_step)
   │     └─ ReAct 循环 N 轮：调 LLM ↔ 执行工具
   │  on_step 每步回调 → loop.call_soon_threadsafe(queue.put_nowait, ...)
   ▼ ────────────── 线程边界 ──────────────
【事件循环·主线程】
   │  while True: item = await queue.get() → yield _sse(item)
   ▼
浏览器 EventSource 逐条渲染
```

`ask()` 是同步阻塞的（要等 LLM），不能直接 `await`，只能扔进线程池。
一旦进了线程池，**它就无法直接 yield** —— 这就是 `on_step` 回调 + `asyncio.Queue` 这套中转存在的原因。

### 3.2 阶段 0：建会话（只做一次）

```
POST /api/session {memory, obs_max_chars, max_history_turns, max_steps}
```

1. `_gc_sessions()` 先清理过期会话
2. 校验 `memory` ∈ `full/summary/answer`，否则 400
3. `sid = uuid4().hex[:12]`（12 位，够短能塞进 URL，碰撞概率可忽略）
4. 存进 `_SESSIONS`：`{session: ChatSession, lock: asyncio.Lock, created, last}`

**配置在这一刻就固定了。** 之后改 `memory` 策略不会影响已有会话 —— 所以前端切换下拉框时会自动新建会话，而不是改当前这个。

### 3.3 阶段 1：HTTP 入口

```python
@app.post("/api/chat")
async def chat(req: ChatRequest):
    _get_entry(req.session_id)      # 不存在直接 404，不在流里报错
    if not req.question.strip():
        raise HTTPException(400, "问题不能为空")
    return StreamingResponse(
        _stream_chat(req.session_id, req.question),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
```

两个设计取舍：

| 做法 | 原因 |
|---|---|
| 校验放在**进流之前** | 会话不存在时返回干净的 404。如果放进流里，前端只能收到一条 SSE `error`，HTTP 状态却是 200，调用方分不清「接口坏了」还是「会话过期了」 |
| `X-Accel-Buffering: no` | 防止 Nginx 之类反代把 SSE 缓冲成一整块，否则「流式」会变成「等 30 秒一次性出现」 |

注意 `_get_entry()` 顺手刷新 `last` 时间戳 —— 只要在提问就一直续命，不会被 TTL 回收。

### 3.4 阶段 2：SSE 建立与抢锁

`_stream_chat()` 是个 async generator，**第一个 yield 之前不会执行任何代码**。

```python
yield _sse({"type": "start", "session_id": sid, "question": question,
            "turn": len(session.turns) + 1})   # ← 先发 start

lock = entry["lock"]
if lock.locked():                               # ← 后抢锁
    yield _sse({"type": "error", "error": "该会话上一条提问还在处理中…"})
    yield _sse({"type": "done"})
    return

async with lock:
    ...
```

**顺序是「先发 start，再抢锁」**，所以锁冲突时前端收到的序列是 `start → error → done`，不是一上来就报错。
好处是前端能立刻知道「请求收到了，只是被拒」，可以准确地把这条消息标红，而不是停在 loading。

`async with lock` 包住的是**整个 `while queue.get()` 循环**，不只是 `ask()` 的执行期。
也就是说锁会一直持有到流结束 —— 这期间同一会话的任何新请求都会被拒。这是刻意的：一条流还没读完就允许下一条写历史，`messages` 会错乱。

### 3.5 阶段 3：`ask()` 的六步

这里是唯一真正动历史的地方。

```python
def ask(self, question, on_step=None):
    client = get_client()

    # ① 历史副本 + 本轮提问（循环里的增删只影响副本，不污染历史）
    working = list(self.messages)
    working.append({"role": "user", "content": question})

    turn_trace = []      # 本轮新增的轨迹，结束后按策略并入历史
    obs_limit = 10**9 if self.memory == "full" else self.obs_max_chars

    # ② ReAct 循环
    for step in range(1, self.max_steps + 1):
        resp = client.chat.completions.create(
            model=MODEL, messages=working, tools=TOOLS_SCHEMA,
            tool_choice="auto", temperature=0, max_tokens=MAX_TOKENS,
        )
        msg = resp.choices[0].message
        working.append(msg)          # ← 必须 append 对象，见 §6.1

        if not msg.tool_calls:       # ③ 模型给出最终答案
            answer = msg.content
            turn_trace.append(_slim_assistant(msg))
            break

        for tc in msg.tool_calls:    # ④ 执行工具，回填 Observation
            observation = TOOLS_MAP[tc.function.name](**json.loads(tc.function.arguments))
            tm = _tool_msg(tc.id, observation, obs_limit)
            working.append(tm)
            turn_trace.append(tm)

        # ⑤ assistant(tool_calls) 插到它那批 tool 消息**前面**
        turn_trace.insert(len(turn_trace) - len(msg.tool_calls),
                          _slim_assistant(msg))

    # ⑥ 并入历史 + 裁剪
    self._commit(question, turn_trace, answer)
```

关键点：**`working` 是副本，`self.messages` 只在 `_commit` 里被改一次**。
这样即使循环中途抛异常，历史也不会变成半截状态。

第 ⑤ 步那个 `insert` 是最容易看错的一行。因为在 ④ 里**已经先 append 了 tool 消息**，
而协议要求 `assistant(tool_calls)` 必须排在它的 `tool` 消息**之前**，
所以只能插到「倒数第 N 个」位置，不能直接 `append`。

### 3.6 阶段 4：逐步回传

工作线程每产生一步就回调一次：

```python
def _worker():
    try:
        rec = session.ask(question, on_step=_on_step)
        _put({"type": "result", "data": _turn_payload(rec, session)})
    except Exception as e:
        _put({"type": "error", "error": f"{type(e).__name__}: {e}"})
    finally:
        _put(_SENTINEL)          # 无论如何都要收尾，否则前端永远等下去
```

`_put` 必须绕回事件循环：

```python
def _put(item):
    loop.call_soon_threadsafe(queue.put_nowait, item)
```

`asyncio.Queue` 不是线程安全的。直接 `queue.put_nowait()` 在多数情况下"看起来能用"，
但会在高并发下丢事件或唤醒丢失 —— 这是 `serve.py` 里已经踩过一次的同一个坑。

### 3.7 阶段 5：收尾

主线程消费队列，逐条转成 SSE：

```python
async with lock:
    task = loop.run_in_executor(None, _worker)
    while True:
        item = await queue.get()
        if item is _SENTINEL:
            break
        yield _sse(item)
    try:
        await task
    except Exception as e:
        yield _sse({"type": "error", ...})

yield _sse({"type": "done"})
```

事件顺序是固定的：

```
start → action* → final → result → done
```

| 事件 | 谁发的 | 携带什么 |
|---|---|---|
| `start` | `_stream_chat` | `session_id`、`turn`（第几轮） |
| `action` | `on_step`（工作线程） | 工具名、参数、Observation 前 600 字、耗时 |
| `final` | `on_step`（工作线程） | 最终答案、`thought` |
| `result` | `_worker` | 完整记录 + `context_chars` / `total_usage` / `n_messages` |
| `done` | `_stream_chat` | 无 |

`final` 和 `result` 内容有重叠：前者给用户看（答案正文），后者给侧栏看（统计指标）。
前端应该以 **`result` 为准收尾**，`done` 只表示连接关闭。

### 3.8 一轮之内 `messages` 怎么变

以第 2 轮「那五粮液呢？」为例，三个列表同时存在：

| 时点 | `working`（副本） | `turn_trace`（本轮轨迹） | `self.messages`（历史） |
|---|---|---|---|
| ask 开始 | `[system, …第1轮…, user2]` | `[]` | `[system, …第1轮…]` |
| 第 1 次工具返回 | `+ asst(tool_calls), tool` | `[asst, tool]` | 未变 |
| 第 N 次工具返回（N≥2） | `+ asst, tool` | 每轮追加一对 | 未变 |
| 模型给答案 | `+ asst(final)` | `+ asst(final)` | 未变 |
| `_commit` 之后 | 丢弃 | — | `+ user2 + 全部 trace` |
| `_enforce_turn_limit` 之后 | — | — | 超 `max_history_turns` 则砍最早的整轮 |

**历史在整个循环期间是冻结的。** 这是「抛异常不留半截状态」的实现方式。

### 3.9 实测时间线（第 2 轮，3 次工具调用）

```
t0   POST /api/chat
t1   SSE start      {"turn": 2}
t2   （拿到锁，进线程池）
t3   SSE action     company_lookup(五粮液)        ← 第1次 LLM 返回后
t4   SSE action     financial_indicator(000858)
t5   SSE action     calculator(91.96-75.79)       ← 复用历史里的 91.96
t6   SSE final      差 16.17 个百分点…
t7   SSE result     context_chars: 3983, n_messages: 13
t8   SSE done
```

注意 t5：`calculator` 的参数里那个 `91.96` 是**第 1 轮查到的**，本轮没有重新查茅台。
这一条就是「记忆生效」最直接的证据 —— 没有历史的话，模型不知道 91.96 从哪来。

### 3.10 五个容易看错的细节

| # | 细节 | 为什么重要 |
|---|---|---|
| 1 | `start` 在抢锁**之前**发出 | 锁冲突时前端收到 `start → error → done`，不是直接报错 |
| 2 | `SENTINEL` 用 `object()` 而非 `None` | `None` 可能出现在合法数据里，唯一对象才能做哨兵 |
| 3 | `_worker` 已 `try/except/finally` 兜住一切 | 外层 `await task` 的 except 是第二道保险，实际不会触发 |
| 4 | `_commit` 里 `user` 消息是**重新 append** | `working` 是副本，里面那条 user 不会自动进历史 |
| 5 | 锁覆盖整个流式响应期，不止 `ask()` | 流没读完就允许下一条写历史，`messages` 会错乱 |

---

## 4. `messages` 最终长什么样

跑完一轮「茅台毛利率」，历史里多出 6 条：

| # | role | 内容 |
|---|---|---|
| 0 | `system` | FC prompt + 多轮规则（永远不动） |
| 1 | `user` | 贵州茅台2023年的毛利率是多少？ |
| 2 | `assistant` | `tool_calls: [company_lookup]`，`content: ""` |
| 3 | `tool` | 贵州茅台 的股票代码为 600519 |
| 4 | `assistant` | `tool_calls: [financial_indicator]` |
| 5 | `tool` | 股票代码 600519，毛利率 2023年: 91.96 … |
| 6 | `assistant` | 茅台 2023 年毛利率 91.96%……（最终答案） |

下一轮提问时，这 7 条会原样发过去，所以模型知道「上一轮问的是茅台、查到了 91.96%」。

实测增长：

| 时点 | messages | 上下文 |
|---|---:|---:|
| 第 1 轮后 | 7 | 1,914 字符 |
| 第 2 轮后 | 13 | 3,983 字符 |
| 第 3 轮后 | 17 | 4,836 字符 |

---

## 5. 三种记忆策略

`_commit()` 决定「哪些消息进历史」。

| 策略 | 进历史的内容 | 一轮含 rag_search 的上下文 | 代价 |
|---|---|---:|---|
| `full` | 全部，Observation 不截断 | **21,359 字符** | 多轮必爆 |
| `summary` | 全部，Observation 截断到 400 字 | **4,273 字符** | 丢掉细节 |
| `answer` | 只有 user + 最终答案 | 最小 | **模型失忆并幻觉** |

`full` 那 21K 是因为 `rag_search` 一次能返回 6057 / 4425 / 7980 字，三次调用就 1.8 万字。

### `answer` 策略的实测事故

两轮对话，第 2 轮问「你刚才调用了哪个工具？参数是什么？」：

- `summary` → 0 次工具调用，准确答出 `company_lookup(name="贵州茅台")` → 600519
- `answer` → **「上一轮我实际上没有调用任何工具」**，并编造了 `92.00%`、`94.19%`、`77.22%` 三个不存在的数字来自我检讨

**省掉工具轨迹不只是「忘了」，而是模型会给自己编一段历史来解释为什么不知道。**
这比直接说「我不记得」危险得多，因为输出看起来仍然很自信、很有条理。

所以默认值是 `summary`：保留 `tool_calls` 结构 + 截断的 Observation。
追问「那五粮液呢」「这数哪来的」都需要历史里的**具体数字**，全丢就废了；全留就爆。

---

## 6. 四个不直观的地方

> 这一节讲**为什么这么写**（根因），执行顺序见 §3。§6.3 / §6.4 与 §3.4 / §3.6 讲的是同一处代码的两个侧面。

### 6.1 `reasoning_content` 的双重身份

DeepSeek 思考模式下，`reasoning_content` 有两个相反的约束：

| 场景 | 要求 | 做法 |
|---|---|---|
| **同一轮** ReAct 循环内 | **必须**回传，否则 400：`The reasoning_content in the thinking mode must be passed back to the API` | `working.append(msg)` 用 pydantic 对象，不能手工拼 dict |
| **跨轮**历史里 | **不需要**，留着纯浪费（单条 78~708 字） | `_slim_assistant()` 转 dict 时丢掉 |

所以代码里有两套表示：

```python
working.append(msg)                    # 循环内：pydantic 对象，带 reasoning_content
turn_trace.append(_slim_assistant(msg))  # 写历史：dict，只留 role/content/tool_calls
```

`tool_calls` 必须保留，否则下一轮的 `role=tool` 消息没有 `tool_call_id` 可对应。

### 6.2 裁剪必须按「整轮」切

不能按消息条数删——会把 `assistant(tool_calls)` 和它的 `tool` 拆散，协议直接非法。

```python
def _enforce_turn_limit(self):
    user_idx = [i for i, m in enumerate(self.messages) if m["role"] == "user"]
    while len(user_idx) > self.max_history_turns:
        start = user_idx[0]                                    # 第一个 user
        end = user_idx[1] if len(user_idx) > 1 else len(self.messages)  # 下一个 user
        del self.messages[start:end]                           # 整段删
        user_idx = [...]
```

`user` 消息就是轮次边界。`system` 永远在 index 0，不受影响。

实测 `max_history_turns=2` + 5 轮假历史 → 裁剪后只剩「问题4」「问题5」，`system` 还在。

### 6.3 并发：每个会话一把锁

`ask()` 是同步阻塞的（要等 LLM），放 `run_in_executor` 跑。
但如果同一个 `session_id` 同时来两个请求，两个线程会同时改 `self.messages` → 历史错乱。

```python
lock: asyncio.Lock = entry["lock"]
if lock.locked():
    yield _sse({"type": "error", "error": "该会话上一条提问还在处理中"})
    return

async with lock:
    ...
```

**选择直接拒绝而不是排队**：排队会让前端看起来「点了没反应」，用户会重复点，反而更乱。

### 6.4 流式：`on_step` 回调 + 线程安全投递

`ask()` 是普通函数，不是 generator，跑完才返回。要边跑边推，加了个可选回调：

```python
def ask(self, question, on_step=None):
    ...
    if on_step:
        on_step({"type": "action", "action": name, "observation": str(observation)[:600]})
```

回调在**工作线程**里触发，往 `asyncio.Queue` 投递必须绕回事件循环：

```python
def _on_step(step):
    loop.call_soon_threadsafe(queue.put_nowait, step)   # 不能直接 queue.put_nowait
```

直接 `put_nowait` 不是线程安全的——这是 `serve.py` 里已经踩过一次的同一个坑。

---

## 7. 服务层

```
POST /api/session            新建会话 → 返回 session_id
GET  /api/session/{sid}      历史回放（刷新页面恢复）
POST /api/session/{sid}/reset 清空历史，保留会话
DELETE /api/session/{sid}    删除
GET  /api/sessions           列出（调试用）
POST /api/chat               SSE: start → action* → final → result → done
```

会话仓库：

```python
_SESSIONS: dict[str, dict] = {}
# {sid: {"session": ChatSession, "lock": asyncio.Lock, "created": ts, "last": ts}}
```

生命周期：`TTL_HOURS = 2`，`MAX_SESSIONS = 200`，每次建会话/列表时顺手清理。
**会话在进程内存里，服务重启即丢**；前端 `localStorage` 存 `session_id`，恢复失败会自动新建。

启动：

```bash
cd src
python -m uvicorn serve_memory:app --host 127.0.0.1 --port 8001
```

启动的完整分段、26 秒预加载窗口、失败排查见 **§2**。

---

## 8. 实测数据

三轮连续对话（`memory=summary`）：

| 轮 | 问题 | 工具调用 | 上下文 |
|---|---|---:|---:|
| 1 | 贵州茅台2023年的毛利率是多少？ | 2（lookup + indicator） | 1,914 字符 |
| 2 | 那五粮液呢？ | 3（只查五粮液，calculator 复用历史的 91.96） | 3,983 字符 |
| 3 | 茅台这个数据是哪来的？ | **0**（直接引用前两轮记录） | 4,836 字符 |

第 2 轮没有重复查茅台、第 3 轮完全没调工具，这两条就是「记忆生效」的直接证据。

---

## 9. 已知限制

1. **会话不持久化**。存内存，重启丢失。要持久化得把 `messages` + `turns` 写 SQLite/Redis（`ChatSession.save()` 已经能序列化，接一下就行）。
2. **不做 token 级截断**。只按「轮数」和「Observation 字符数」控制，没有精确的 token 计数。长对话仍可能超上下文窗口。
3. **不做摘要压缩**。裁掉的轮次直接丢弃，没有生成摘要接在后面。
4. **单进程**。会话字典在进程内，多 worker 启动（`--workers 4`）会各存各的，同一 session_id 落到不同进程就找不到。要横向扩展得换 Redis。
5. **无鉴权**。任何人知道 session_id 就能读写那个会话。本地演示够用，公网必须加。

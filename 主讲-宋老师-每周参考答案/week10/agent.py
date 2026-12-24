"""
联网检索 Agent：把 DeepSeek 的网页搜索做成工具，让模型自己决定搜什么、搜几次。

## 为什么这个作业天然是「多次调用」

一次搜索只能回答「一个查询能覆盖的问题」。真实问题里绝大部分不是这样：

    问：国际金价现在多少？折合人民币每克多少？
    第一次搜：金价（美元/盎司）        ← 只拿到一个数
    第二次搜：今天的人民币汇率         ← 才能换算
    然后：模型自己做除法（这一步不用再搜）

这就是「多跳」：第 N 次搜什么，取决于第 N-1 次搜到了什么。搜索接口不是一个函数调用，
而是一个**循环里的动作**——循环由模型驱动，代码只负责执行、记账、兜底。

## 这个 Agent 的循环（也就是作业要求实现的东西）

    ┌─────────────────────────────────────────────┐
    │ 1. 把工具 schema 和问题发给模型              │
    │ 2. 模型返回 tool_calls（要搜什么）           │
    │ 3. 代码执行搜索，把结果作为 tool 消息喂回去  │
    │ 4. 回到 1，直到模型不再要工具、直接给答案     │
    └─────────────────────────────────────────────┘

代码里有几处「不写就会出事」的兜底，注释里逐个说明了原因：

  · 步数上限 / 搜索次数上限：模型会陷入「搜了没搜到、换个词再搜」的死循环；
  · 相同查询去重：同一个 query 重复搜既浪费钱又占上下文（实测高频发生）；
  · 工具失败当「观察结果」：报错信息喂回模型，它才能换关键词；直接崩掉就丢了前几跳；
  · 强制收尾：步数用完时，再问一次「用已有信息作答」，不要空手而归。

## 用法

    python agent.py --list-examples                       # 只看示例题（不需要 Key）
    python agent.py --example q_doc_billing --offline      # 离线样例，跑通链路（不花钱）
    python agent.py --example q_gold                       # 真实多跳检索
    python agent.py --q "自己写一个问题"
    python agent.py --example q_nobel --max-searches 6 --max-steps 10

环境变量见 llm.py / web_search.py（LLM_API_KEY、DEEPSEEK_API_KEY、LLM_MODEL 等）。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from llm import LLMConfigError, chat, get_model
from web_search import (
    DeepSeekWebSearch,
    WebSearchError,
    estimate_cost,
    format_fetch_for_model,
    format_results_for_model,
)

ROOT = Path(__file__).resolve().parent
EXAMPLES_FILE = ROOT / "examples" / "queries.json"
OUTPUT_DIR = ROOT / "outputs"

# ── 系统提示词 ────────────────────────────────────────────────────────────────
# 这段提示词是「多跳」能不能发生的关键。它要同时教会模型三件事：
#   ① 先拆问题、一次只搜一件事（不要把一个长句塞给搜索引擎）；
#   ② 搜到的东西不够就继续搜 / 换词 / 打开页面；
#   ③ 答案必须带 URL，找不到就说找不到。
# 注意第 4 条：要求「关键事实尽量两个来源」——这不是形式主义，
# 联网检索最容易出的错是「一个来源写错了，模型照着说了」。
SYSTEM_TEMPLATE = """你是一个联网检索助手。你可以调用工具：web_search（搜索网页）、fetch_page（抓取网页正文）。

工作规则：
1. 先判断回答问题需要哪几项事实，把它们拆成一个个具体的搜索查询；每次只搜一件事。
2. 拿到结果后判断「够不够回答」：不够就换关键词再搜，或打开最相关的链接看正文。
   复合问题（比较、换算、时间线、多实体）通常需要多轮，不要试图一次搜完。
3. 关键数字和日期尽量找到两个独立来源；来源之间冲突时，说明冲突并给出你采信哪个、为什么。
4. 不要编造：资料里没有的，明确说「检索结果里没有」。不要用你的记忆补充事实。
5. 最终回答必须给出来源。正文里用 [1][2] 标注，文末列出对应的 URL。
6. 工具可能失败或返回空结果：这是正常情况，换关键词或换来源继续；失败不要当成结论。
7. 你最多可以搜索 {max_searches} 次、抓取 {max_fetches} 个页面。接近上限时，用已有信息
   给出结论并说明还缺什么，不要空手结束。
8. 用中文作答，简洁、有条理。不要写 markdown 表格、标题或加粗标记——终端不渲染它们，
   会原样显示成星号和井号。"""

# ── 工具 schema ───────────────────────────────────────────────────────────────
# 两个工具就够了：search 负责「找」，fetch 负责「打开看」。
# 字段说明要写给模型看，它读的是 description——写得含糊，模型就会乱传参数。
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "搜索网页，返回标题、URL、摘要和发布时间。"
                "一次只搜一个具体的事（一个实体 + 一个属性），不要用长句。"
                "支持搜索语法：site:域名 限定站点、after:2025 限定时间、\"短语\" 精确匹配。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜索词，1~128 字符。例如：英伟达 市值 4万亿 首次",
                    },
                    "count": {
                        "type": "integer",
                        "description": "返回条数，1~10，默认 5。查具体数字时给 3~5 就够。",
                        "default": 5,
                    },
                    "need_content": {
                        "type": "boolean",
                        "description": "是否连同网页正文一起返回（更全但更占上下文），默认 false",
                        "default": False,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_page",
            "description": "抓取指定 URL 的正文（Markdown）。摘要不够用时，用它打开最相关的一两个页面。",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "要抓取的网页地址（http/https）"}
                },
                "required": ["url"],
            },
        },
    },
]


class WebSearchAgent:
    """一个最小的「检索 Agent」：模型决策 + 代码执行 + 轨迹记录。"""

    def __init__(
        self,
        *,
        offline: bool = False,
        max_steps: int = 8,
        max_searches: int = 8,
        max_fetches: int = 3,
        count: int = 5,
        temperature: float = 0.0,
        verbose: bool = True,
    ):
        self.search = DeepSeekWebSearch(offline=offline)
        self.offline = offline
        self.max_steps = max_steps
        self.max_searches = max_searches
        self.max_fetches = max_fetches
        self.count = count
        self.temperature = temperature
        self.verbose = verbose

        self._cache: dict[str, str] = {}          # 相同请求 → 直接复用，双重计费和上下文浪费都省掉
        self.sources: dict[str, dict] = {}        # url → {title, queries}，答案里的引用靠它核对
        self.steps: list[dict] = []
        self._n_search = 0
        self._n_fetch = 0
        self._question = ""                       # 原始问题，搜索时作为 ori_question 传给接口

    # ── 主循环 ────────────────────────────────────────────────────────────────

    def run(self, question: str) -> dict:
        t0 = time.perf_counter()
        self._question = question
        system = SYSTEM_TEMPLATE.format(
            max_searches=self.max_searches, max_fetches=self.max_fetches
        )
        messages: list[dict] = [
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ]
        usage_total = {"prompt": 0, "completion": 0}
        answer = ""

        for step in range(1, self.max_steps + 1):
            msg, usage = chat(messages, tools=TOOLS, temperature=self.temperature)
            usage_total["prompt"] += usage["prompt"]
            usage_total["completion"] += usage["completion"]

            assistant = {"role": "assistant", "content": msg.content or ""}
            tool_calls = getattr(msg, "tool_calls", None) or []
            if tool_calls:
                assistant["tool_calls"] = [tc.model_dump() for tc in tool_calls]
            messages.append(assistant)

            if not tool_calls:
                # 模型决定直接回答——正常出口
                answer = (msg.content or "").strip()
                if self.verbose:
                    print(f"\n=== 第 {step} 步 === 模型决定收尾，直接作答")
                break

            for call in tool_calls:
                name = call.function.name
                raw_args = call.function.arguments or "{}"
                if self.verbose:
                    print(f"\n=== 第 {step} 步 === 调用 {name}({raw_args})")

                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError:
                    # 模型偶尔给出非法 JSON。把错误当观察结果喂回去，它下一轮会自己修，
                    # 比在这里抛异常终止整条链路好得多。
                    content = "参数解析失败：你给出的 arguments 不是合法 JSON。请重新给出合法的 JSON 对象。"
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
                    self.steps.append({"step": step, "tool": name, "args_raw": raw_args,
                                       "ok": False, "error": "invalid_json"})
                    continue

                content, record = self._exec_tool(name, args)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
                record.update({"step": step, "tool": name, "args": args})
                self.steps.append(record)

                if self.verbose and record.get("ok"):
                    print(f"    → {record.get('summary', '')}")

        if not answer:
            # 步数用完还在调工具：强制收尾。
            # 为什么单独来这一轮：直接返回空答案等于这次作业白做；
            # 让模型「用已有信息作答 + 说明缺口」，至少把已经拿到的东西用上。
            if self.verbose:
                print(f"\n=== 达到步数上限 {self.max_steps}，要求用已有信息收尾 ===")
            messages.append({
                "role": "user",
                "content": "已达到工具调用步数上限。请用目前检索到的信息作答，"
                           "明确列出还缺哪些信息、为什么没拿到。不要编造。",
            })
            msg, usage = chat(messages, tools=None, temperature=self.temperature)
            usage_total["prompt"] += usage["prompt"]
            usage_total["completion"] += usage["completion"]
            answer = (msg.content or "").strip()

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        cost = estimate_cost(self.search.stats)
        result = {
            "question": question,
            "answer": answer,
            "steps": self.steps,
            "searches": self.search.stats["search_ok"],
            "fetches": self.search.stats["fetch_ok"],
            "fetch_attempts": self.search.stats["fetch_calls"],
            # 轮数 vs 调用次数：一轮里模型可能一次要求搜两个关键词，所以调用次数会多于轮数。
            # 这两个数分开记，才能看出「是模型一轮多搜」还是「真的多轮推理」。
            "n_rounds": len({s["step"] for s in self.steps}),
            "n_calls": len(self.steps),
            "usage": usage_total,
            "elapsed_ms": elapsed_ms,
            "cost_yuan": cost,
            "offline": self.offline,
            "model": get_model(),
            "sources": [{"url": u, **v} for u, v in self.sources.items()],
            "started_at": datetime.now().isoformat(timespec="seconds"),
        }
        return result

    # ── 工具执行 ──────────────────────────────────────────────────────────────

    def _exec_tool(self, name: str, args: dict) -> tuple[str, dict]:
        """执行一次工具调用，返回 (喂回模型的文本, 轨迹记录)。"""
        key = f"{name}:{json.dumps(args, ensure_ascii=False, sort_keys=True)}"
        if key in self._cache:
            self.search.stats["cached"] += 1
            return self._cache[key] + "\n\n（同一请求已执行过，这里复用上次结果，未重复计费。）", {
                "ok": True, "cached": True, "summary": "复用缓存结果",
            }

        if name == "web_search":
            return self._do_search(args, key)
        if name == "fetch_page":
            return self._do_fetch(args, key)
        return f"未知工具：{name}。可用工具只有 web_search 和 fetch_page。", {
            "ok": False, "error": f"unknown_tool:{name}",
        }

    def _do_search(self, args: dict, key: str) -> tuple[str, dict]:
        query = str(args.get("query") or "").strip()
        count = int(args.get("count") or self.count)
        need_content = bool(args.get("need_content") or False)

        # 预算控制：模型不知道自己在花钱，代码得替它看着
        if self._n_search >= self.max_searches:
            return (f"已达到搜索次数上限（{self.max_searches} 次），不能再搜了。"
                    f"请用已有信息作答，并说明还缺什么。"), {
                "ok": False, "error": "budget_exceeded", "summary": "超出搜索次数上限",
            }

        try:
            result = self.search.search(query, count=count, need_content=need_content,
                                        ori_question=self._question)
        except WebSearchError as e:
            # 关键：失败不终止循环，把原因告诉模型，让它换词/换法。
            text = f"搜索失败：{e}\n请换个查询方式（更短的关键词、英文、或去掉限定词）后再试。"
            return text, {"ok": False, "error": "search_error", "detail": str(e)[:300],
                          "summary": f"失败：{e}"}

        self._n_search += 1
        for r in result.get("results") or []:
            url = r.get("url")
            if not url:
                continue
            entry = self.sources.setdefault(url, {"title": r.get("title", ""), "queries": []})
            if query not in entry["queries"]:
                entry["queries"].append(query)

        text = format_results_for_model(result)
        self._cache[key] = text
        return text, {
            "ok": True,
            "n_results": len(result.get("results") or []),
            "mock": bool(result.get("mock")),
            "urls": [r.get("url") for r in result.get("results") or []][:5],
            "elapsed_ms": result.get("elapsed_ms"),
            "summary": f"{len(result.get('results') or [])} 条结果，{result.get('elapsed_ms')} ms",
        }

    def _do_fetch(self, args: dict, key: str) -> tuple[str, dict]:
        url = str(args.get("url") or "").strip()
        if not url.lower().startswith(("http://", "https://")):
            return f"URL 不合法：{url}。需要以 http:// 或 https:// 开头。", {
                "ok": False, "error": "bad_url",
            }
        if self._n_fetch >= self.max_fetches:
            return f"已达到抓取上限（{self.max_fetches} 个页面）。请用已有信息作答。", {
                "ok": False, "error": "budget_exceeded", "summary": "超出抓取上限",
            }
        try:
            page = self.search.fetch(url)
        except WebSearchError as e:
            return f"抓取失败：{e}\n可以换一个来源，或直接用搜索摘要作答。", {
                "ok": False, "error": "fetch_error", "detail": str(e)[:300],
                "summary": f"抓取失败：{e}",
            }

        self._n_fetch += 1

        # 没拿到正文：不当成功，也不记进来源。
        # 早期版本会把「空正文」也算一条来源，结果统计里出现「抓取 0 次」但来源列表里有它，
        # 复盘时根本说不清发生了什么。
        if not page.get("content"):
            return (f"抓取 {url} 没有得到正文（页面需要登录、被站点拦截，或没有可提取内容）。"
                    f"换一个来源，或直接用搜索摘要作答。"), {
                "ok": False, "error": "empty_content", "url": url,
                "summary": "抓取到空正文",
            }

        # 「模型凭记忆给 URL」是联网 Agent 的常见幻觉：它没在检索结果里见过这个链接，
        # 但从训练数据里「记得」它。这里给一句提醒，让模型优先用检索到的链接。
        not_from_search = url not in self.sources
        entry = self.sources.setdefault(url, {"title": page.get("title", ""), "queries": []})
        if "抓取正文" not in entry["queries"]:
            entry["queries"].append("抓取正文")
        text = format_fetch_for_model(page)
        if not_from_search:
            text = ("注意：这个 URL 不在本次检索结果里（可能是凭记忆给出的），"
                    "引用它之前先确认内容确实来自它。\n\n" + text)
        self._cache[key] = text
        return text, {
            "ok": True,
            "chars": page.get("chars"),
            "mock": bool(page.get("mock")),
            "url": url,
            "not_from_search": not_from_search,
            "elapsed_ms": page.get("elapsed_ms"),
            "summary": f"{page.get('chars')} 字正文，{page.get('elapsed_ms')} ms",
        }


# ── 示例题 ────────────────────────────────────────────────────────────────────

def load_examples() -> list[dict]:
    if not EXAMPLES_FILE.exists():
        return []
    return json.loads(EXAMPLES_FILE.read_text(encoding="utf-8"))


def print_examples() -> None:
    examples = load_examples()
    print(f"示例题（{EXAMPLES_FILE.name}，共 {len(examples)} 条）\n")
    for e in examples:
        tag = "多跳" if e.get("min_searches", 1) > 1 else "单跳对照"
        print(f"[{e['id']}] {tag}，至少 {e.get('min_searches', 1)} 次搜索")
        print(f"  问题：{e['query']}")
        print(f"  为什么需要多跳：{e.get('why_multi_hop', '')}")
        for i, h in enumerate(e.get("hop_plan") or [], 1):
            print(f"    第 {i} 跳：{h}")
        if e.get("expect"):
            print(f"  答案应包含：{e['expect']}")
        print()


# ── 输出 ──────────────────────────────────────────────────────────────────────

def print_result(result: dict) -> None:
    print("\n" + "=" * 78)
    print(f"问题：{result['question']}")
    if result.get("offline"):
        print("[离线样例] 搜索结果是 examples/mock_search.json 里的示意数据，不是真实检索结果")
    print("-" * 78)
    print(result["answer"] or "（模型没有给出答案）")

    sources = result.get("sources") or []
    print("\n" + "-" * 78)
    print(f"本次实际检索到的来源（{len(sources)} 条，客观记录，可与答案里的引用对照）：")
    for i, s in enumerate(sources, 1):
        print(f"  [{i}] {s.get('title', '')}\n      {s['url']}")
        if s.get("queries"):
            print(f"      由这些查询命中：{s['queries']}")

    print("\n" + "-" * 78)
    cost_note = "（离线样例，未产生真实请求，不计费）" if result.get("offline") else ""
    fetch_note = ""
    if result.get("fetch_attempts", 0) > result["fetches"]:
        fetch_note = f"（尝试 {result['fetch_attempts']} 次，其中 {result['fetch_attempts'] - result['fetches']} 次没抓到正文）"
    print(f"统计：搜索 {result['searches']} 次 / 抓取 {result['fetches']} 次{fetch_note} / "
          f"{result['n_rounds']} 轮推理、{result['n_calls']} 次工具调用 / "
          f"{result['elapsed_ms'] / 1000:.1f}s / 检索费约 {result['cost_yuan']:.4f} 元"
          f"（5 元每 1000 次）{cost_note}")
    print(f"token：prompt {result['usage']['prompt']} + completion {result['usage']['completion']}")


def save_trajectory(result: dict, slug: str | None = None) -> Path:
    """
    落一份轨迹文件。

    为什么要存：课后复盘、算「平均几次搜索解决一道题」、以及排查「模型为什么答错」，
    都需要看到每一步的查询和返回条数。只看最终答案，什么都判断不出来。

    文件名只用 ASCII：中文文件名在压缩包、跨系统传阅时容易出乱码。
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not slug:
        slug = re.sub(r"[^0-9a-zA-Z]+", "_", result["question"])[:24].strip("_") or "q"
    path = OUTPUT_DIR / f"traj_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{slug}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="联网检索 Agent（DeepSeek 网页搜索）")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--q", help="直接提问")
    g.add_argument("--example", help="跑 examples/queries.json 里的某一题（填 id）")
    g.add_argument("--list-examples", action="store_true", help="列出示例题，不联网")
    ap.add_argument("--offline", action="store_true",
                    help="搜索用本地样例数据（没网/没 Key 时验证链路）")
    ap.add_argument("--max-steps", type=int, default=8, help="最多几轮工具调用")
    ap.add_argument("--max-searches", type=int, default=8, help="最多搜索几次（花钱的上限）")
    ap.add_argument("--max-fetches", type=int, default=3, help="最多抓几个页面")
    ap.add_argument("--count", type=int, default=5, help="每次搜索要几条结果")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--no-save", action="store_true", help="不写轨迹文件")
    return ap.parse_args()


def main() -> int:
    args = parse_args()

    if args.list_examples:
        print_examples()
        return 0

    question = args.q
    if args.example:
        examples = {e["id"]: e for e in load_examples()}
        if args.example not in examples:
            print(f"没有这个示例题：{args.example}\n可用：{', '.join(examples)}\n"
                  f"看全部：python agent.py --list-examples")
            return 1
        question = examples[args.example]["query"]
    if not question:
        print("请给一个问题：--q \"...\" 或 --example <id>；看示例：--list-examples")
        return 1

    agent = WebSearchAgent(
        offline=args.offline,
        max_steps=args.max_steps,
        max_searches=args.max_searches,
        max_fetches=args.max_fetches,
        count=args.count,
        temperature=args.temperature,
    )

    print(f"模型：{get_model()}")
    print(f"搜索：{agent.search.base_url}  模式：{'离线样例' if args.offline else '真实请求'}")
    try:
        result = agent.run(question)
    except LLMConfigError as e:
        print(f"\n[配置缺失] {e}")
        return 1
    except WebSearchError as e:
        print(f"\n[检索失败] {e}")
        return 1

    print_result(result)
    if not args.no_save:
        path = save_trajectory(result, slug=args.example or None)
        print(f"\n轨迹已保存：{path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

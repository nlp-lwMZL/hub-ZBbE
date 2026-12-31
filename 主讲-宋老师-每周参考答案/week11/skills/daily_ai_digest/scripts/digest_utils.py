"""
digest_utils.py — 四个采集/粗筛/审计/回写脚本共用的底层函数。

为什么单独抽一个模块：
    「URL 怎么归一化」「arXiv 编号怎么提」「什么算同一条新闻」这三件事，粗筛、审计、回写
    三个脚本必须**完全一致**。如果每个脚本各写一份正则，迟早会出现「粗筛认为这两条是同一篇，
    审计却认为日报里那条不在候选池」的诡异 bug。共用一份实现就没有这种漂移。

注意：本模块是被 import 的库，不是命令行入口，`main.py` 的 run_script 工具不允许直接执行它。
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

# 路径基准：本文件在 <项目根>/skills/daily_ai_digest/scripts/digest_utils.py
SCRIPTS_DIR = Path(__file__).resolve().parent
SKILL_DIR = SCRIPTS_DIR.parent
PROJECT_ROOT = SKILL_DIR.parent.parent
DEFAULT_STATE_DIR = SKILL_DIR / "data"
DEFAULT_PROFILE_PATH = SKILL_DIR / "references" / "taste_profile.md"

# 追踪参数黑名单：去掉它们不影响打开网页，但会让「同一篇文章、两个转发链接」被判成两条新闻。
# 注意 `id` 绝对不能删——Hacker News 的详情页全靠 `?id=` 区分。
_TRACKING_PARAMS = {
    "ref", "spm", "from", "source", "fbclid", "gclid", "mc_cid", "mc_eid",
    "share_token", "utm_source", "utm_medium", "utm_campaign", "utm_content",
}

# 内置兜底口味：只有当用户把 taste_profile.md 改坏（JSON 语法错误）时才启用，
# 并显式给出 warning，绝不静默失败。
DEFAULT_TASTE = {
    "focus_directions": {"大模型与推理": 3, "Agent 与工具链": 3, "工程落地与开源框架": 2, "多模态与具身智能": 2},
    "boost_keywords": {"reasoning": 3, "agent": 3, "llm": 2, "multimodal": 2, "embodied": 2, "open source": 2},
    "penalty_keywords": {"crypto": 8, "web3": 8, "nft": 8, "airdrop": 8},
    "block_keywords": [],
    "direction_keywords": {},
    "section_order": ["大模型与推理", "Agent 与工具链", "工程落地与开源框架", "多模态与具身智能"],
    "top_picks": 5,
    "quick_briefs_per_section": 3,
}


def parse_iso(ts: str | None) -> datetime | None:
    """把 ISO 时间字符串解析成带 UTC 时区的 datetime；解析不了返回 None（不抛异常）。

    为什么要统一转 UTC：HN 和 arXiv 给 UTC（结尾 Z 或 +00:00），个别网关给 +08:00，
    还有的只给到日期（如 2026-12-24）。统一成 UTC aware datetime 之后才能直接相减算小时差，
    否则 naive 与 aware 相减会抛 TypeError。
    """
    if not ts or not isinstance(ts, str):
        return None
    s = ts.strip()
    if not s:
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        s += "T00:00:00+00:00"
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def iso_z(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def extract_arxiv_id(text: str | None, *, allow_bare: bool = False) -> str | None:
    """提取干净的 arXiv 编号（去掉 v1/v2 版本号后缀）。

    为什么去掉版本号：同一篇论文的 v1 和 v2 内容主体相同，`arxiv.org/abs/2612.12345v1`
    和 `.../2612.12345v2` 在日报里应该是同一条。
    安全边界：默认只从包含 `arxiv.org` 的链接里提（或 allow_bare=True 时接受纯编号，
    后者专给 HF `paper.id` 字段用），不去论文标题里乱匹配数字，避免把型号数字当论文编号。
    """
    if not text:
        return None
    s = text.strip()
    if "arxiv.org" in s.lower() or allow_bare:
        m = re.search(r"(\d{4}\.\d{4,5})(?:v\d+)?", s)
        if m:
            return m.group(1)
    return None


def normalize_url(url: str | None) -> str:
    """规范化 URL，让不同来源的同一个链接收敛成同一串。

    处理四件事：
      1. arXiv 的 /pdf/<id>.pdf、http://arxiv.org/abs/<id>v1 统一成 https://arxiv.org/abs/<id>；
      2. 域名小写、去掉开头 www.，http 统一按 https 归一（同站两种写法是同一个页面）；
      3. 去掉 utm_source 等追踪参数，保留并排序业务参数（如 HN 的 ?id=）；
      4. 去掉路径末尾多余的斜杠。
    """
    if not url:
        return ""
    u = url.strip().strip("<>").strip("\"'")
    ax = extract_arxiv_id(u)
    if ax:
        return f"https://arxiv.org/abs/{ax}"

    parts = urlsplit(u)
    scheme = "https" if parts.scheme.lower() in ("http", "https") else parts.scheme.lower()
    netloc = parts.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    path = parts.path.rstrip("/")
    kept_q = sorted(
        (k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if k.lower() not in _TRACKING_PARAMS and not k.lower().startswith("utm_")
    )
    query = urlencode(kept_q)
    return urlunsplit((scheme, netloc, path, query, ""))   # 丢掉 #fragment 锚点：同页不同小节算同一篇


def canonical_key_from_url(url: str | None) -> str:
    """给任意一个 URL 算出「已推去重键」：论文用 arxiv:<id>，普通网页用归一化 URL。"""
    ax = extract_arxiv_id(url)
    if ax:
        return f"arxiv:{ax}"
    return "url:" + normalize_url(url)


def candidate_urls(item: dict) -> set[str]:
    """一个候选条目允许出现在日报里的所有 URL（归一化后的集合）。"""
    urls = {item.get("url") or "", item.get("hn_url") or ""}
    urls.update(item.get("all_urls") or [])
    return {normalize_url(u) for u in urls if u}


def index_items(items: list[dict]) -> tuple[dict[str, dict], dict[str, dict]]:
    """建立两张索引：canonical_key → item，以及 归一化URL → item（审计/回写时 O(1) 反查）。"""
    by_key: dict[str, dict] = {}
    by_url: dict[str, dict] = {}
    for it in items:
        key = it.get("canonical_key") or canonical_key_from_url(it.get("url"))
        it["canonical_key"] = key
        by_key.setdefault(key, it)
        for u in candidate_urls(it):
            by_url.setdefault(u, it)
    return by_key, by_url


def find_item_for_url(url: str, by_key: dict[str, dict], by_url: dict[str, dict]) -> dict | None:
    """给日报里的一个 URL 找对应的候选条目（先按精确 URL 找，再按 canonical_key 兜底）。

    两层查找的原因：模型有时把 `abs` 链接写成 `pdf` 链接、或带了尾随斜杠，
    精确 URL 没命中时按 canonical_key（如 arxiv:2612.xxxxx）还能救回来；反过来
    模型把 A 论文的标题挂上 B 论文的链接时，这里只能查出「链接属于哪条」，查不出标题错位，
    所以模板要求「链接单独一行、紧跟在标题下面」，标题由模型负责写准。
    """
    u = normalize_url(url)
    if u in by_url:
        return by_url[u]
    return by_key.get(canonical_key_from_url(url))


def extract_urls_from_markdown(text: str) -> list[str]:
    """从 Markdown 文本里提取全部 http(s) URL（去重、保序）。

    为什么不能直接用 `[^)]+`：维基百科这类 URL 本身带括号（如 .../Foo_(bar)），
    见右括号就停会把 URL 截断。这里先抓到空白/引号/尖括号为止，再把「多余收尾的 )」去掉。
    """
    found = re.findall(r"https?://[^\s<>\"'`\]]+", text or "")
    out: list[str] = []
    seen: set[str] = set()
    for raw in found:
        u = raw.rstrip(".,;:!?，。；：！？）】」』")
        # 括号配对修剪：只有右括号比左括号多才删，保护 URL 内部合法的 (xxx)
        while u.endswith(")") and u.count("(") < u.count(")"):
            u = u[:-1]
        if u and u not in seen:
            seen.add(u)
            out.append(u)
    return out


def load_taste(profile_path: Path | str | None = None) -> tuple[dict, list[str]]:
    """从 `taste_profile.md` 的 ```json 代码块里读口味配置。

    返回 (配置 dict, 警告列表)。用户手动改 JSON 很容易多打一个逗号或写了注释导致解析失败，
    这里捕获后退回默认配置并返回明确警告，由脚本打印出来提醒用户去修，不让整条流水线崩掉。
    """
    path = Path(profile_path) if profile_path else DEFAULT_PROFILE_PATH
    warnings: list[str] = []
    if not path.exists():
        warnings.append(f"口味档案不存在：{path}，本次使用内置默认口味。")
        return dict(DEFAULT_TASTE), warnings
    try:
        text = path.read_text(encoding="utf-8")
        m = re.search(r"```json\s*(.*?)```", text, re.S)
        if not m:
            raise ValueError("文件里找不到 ```json ... ``` 配置块")
        cfg = json.loads(m.group(1))
        if not isinstance(cfg, dict):
            raise ValueError("配置块顶层必须是 JSON 对象 {...}")
    except Exception as e:
        warnings.append(f"taste_profile.md 解析失败（{type(e).__name__}: {e}），已退回默认口味配置。请检查 JSON 语法（不能写注释、不能多尾逗号）。")
        return dict(DEFAULT_TASTE), warnings

    # 用默认值补齐缺失键，允许用户只写自己想改的少数字段
    merged = dict(DEFAULT_TASTE)
    merged.update(cfg)
    return merged, warnings


def load_seen(state_dir: Path | str | None = None) -> dict:
    """读取已推库 `seen_items.json`；文件不存在或损坏时返回空库（损坏时备份旧文件）。"""
    sdir = Path(state_dir) if state_dir else DEFAULT_STATE_DIR
    path = sdir / "seen_items.json"
    if not path.exists():
        return {"version": 1, "description": "已推条目记忆库", "items": {}, "updated_at": None}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("items", {}), dict):
            raise ValueError("结构不对")
        data.setdefault("items", {})
        return data
    except Exception:
        # 记忆库损坏不能把整个 Agent 卡死，但也别直接抹掉——改名留底方便排查
        try:
            broken = path.with_suffix(".broken.json")
            broken.write_text(path.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
        except Exception:
            pass
        return {"version": 1, "description": "已推条目记忆库（原文件损坏已备份重建）", "items": {}, "updated_at": None}


def unique_path(path: Path | str) -> Path:
    """给自动生成的产物文件名去重：若同名文件已存在，追加 _2、_3 …，绝不静默覆盖上次运行结果。

    踩坑背景（自检实测抓出来的真 bug）：文件名默认带 `时分秒`（精度 1 秒）。当 Agent 第一次粗筛后
    立刻换 `--include` 或 `--include-today` 在同一秒内重跑，两次会生成**同一个文件名**，第二次把
    第一次的候选池 JSON 覆盖掉。之后如果拿第一次内存里的候选标题、去磁盘读已被覆盖的文件做审计，
    就会报「链接不在候选池」的假阳性。给自动文件名加序号即可根治（显式传 --out 时仍尊重用户指定）。
    """
    p = Path(path)
    if not p.exists():
        return p
    stem, suffix = p.stem, p.suffix
    for i in range(2, 1000):
        cand = p.with_name(f"{stem}_{i}{suffix}")
        if not cand.exists():
            return cand
    return p


def atomic_write_json(path: Path | str, data: dict | list) -> None:
    """原子写 JSON：先写临时文件再 replace。

    为什么不直接 open(path, 'w')：直接覆盖时如果进程中途被杀或断电，会留下一个写了一半的
    JSON，下次所有脚本读它都报 JSONDecodeError。先写 `.tmp` 再 `replace` 是操作系统级的
    原子替换，读者要么看到旧文件、要么看到完整新文件。
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)


def write_utf8(path: Path | str, text: str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(p)
    return p

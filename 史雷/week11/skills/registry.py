"""
技能注册表：渐进式披露的三层实现。

三层是这一讲的核心机制，落在这里：
  索引层  name + description + when_to_use   —— 常驻，每个约 45 tokens
  正文层  步骤 / 口径 / 输出格式 / 自检      —— 命中后才加载，每个约 450 tokens
  引用层  脚本、长表格、示例                  —— 正文里提到才去读（本讲不展开）

为什么匹配先用规则再让模型兜底：
  规则（关键词命中）零成本、可解释，能覆盖绝大多数「用户说了对比/风险/速览」的情况。
  只有规则给不出结论时才让模型选——把一次 LLM 调用从「每轮都付」变成「偶尔付」。

为什么不把「什么时候用」写成一段散文：
  它是给模型看的**触发条件**，不是给人看的功能介绍。写得越具体（含用户会说的词），
  命中越准；写成「帮助用户完成各类分析任务」就等于没说。
"""

from __future__ import annotations

import re
from pathlib import Path

SKILLS_DIR = Path(__file__).resolve().parent

_FRONT = re.compile(r"^---\n(.*?)\n---\n?(.*)$", re.S)


def _parse(text: str) -> tuple[dict, str]:
    """解析 SKILL.md 的 frontmatter 与正文。格式不对就返回空 dict，不抛异常。"""
    m = _FRONT.match(text)
    if not m:
        return {}, text
    meta: dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        meta[k.strip()] = v.strip()
    return meta, m.group(2)


def list_skills() -> list[dict]:
    """扫描目录。每个子目录一个技能，SKILL.md 缺失就跳过（不让一个坏目录拖垮整张表）。"""
    out: list[dict] = []
    if not SKILLS_DIR.exists():
        return out
    for p in sorted(SKILLS_DIR.iterdir()):
        f = p / "SKILL.md"
        if not p.is_dir() or not f.exists():
            continue
        meta, body = _parse(f.read_text(encoding="utf-8"))
        out.append({
            "name": meta.get("name") or p.name,
            "description": meta.get("description", ""),
            "when_to_use": meta.get("when_to_use", ""),
            "triggers": meta.get("triggers", ""),
            "version": meta.get("version", "1"),
            "body": body,
            "path": f,
        })
    return out


def index_block() -> str:
    """常驻索引：一行一个技能。这是每次请求都要付的钱，所以要短。"""
    items = list_skills()
    if not items:
        return ""
    lines = ["【可用技能】（需要时我会把它展开成完整流程）"]
    for s in items:
        lines.append(f"- {s['name']}：{s['description']}｜何时用：{s['when_to_use']}")
    return "\n".join(lines)


def _terms(text: str) -> list[str]:
    """把触发词切成可匹配的短语：按标点/空格切，保留 2 字以上。

    不引 jieba：触发词本来就是人写的中文短语（对比、排序、风险、速览），
    子串命中已经够准；分词反而会把「毛利率」切成噪音。
    """
    raw = re.sub(r"[，。、；：（）()/|｜「」\"'']", " ", text)
    return [t for t in raw.split() if len(t) >= 2]


def triggers_of(skill: dict) -> list[str]:
    """优先用 frontmatter 里显式写的 `triggers`，没有再退回 when_to_use。

    为什么要单独的 triggers 字段：`when_to_use` 是写给模型看的一句人话
    （「用户要求对比、排序……且涉及两家以上公司的同一指标」），整句拿去和问题做子串匹配
    永远不命中——第一版就是这么错的，三个技能一个都没触发。
    机器用的词和模型看的句要分开，这是同一份文件里两种读者的需求。
    """
    raw = (skill.get("triggers") or "").strip()
    if raw:
        return [t for t in re.split(r"[,，、\s]+", raw) if t]
    return _terms(skill.get("when_to_use", ""))


def match(question: str, threshold: int = 1) -> list[str]:
    """规则匹配：问题里命中了几个触发词。命中多个技能时全返回，由调用方决定加载几个。"""
    hits: list[tuple[str, int]] = []
    q = question or ""
    for s in list_skills():
        score = sum(1 for t in triggers_of(s) if t in q)
        if score >= threshold:
            hits.append((s["name"], score))
    hits.sort(key=lambda x: x[1], reverse=True)
    return [n for n, _ in hits]


def load(name: str) -> str:
    """加载正文。找不到就返回空串——调用方据此判断「技能不存在」，不要抛异常把对话带崩。"""
    for s in list_skills():
        if s["name"] == name:
            return s["body"].strip()
    return ""


def propose(name: str, description: str, when_to_use: str, body: str,
            triggers: str = "") -> dict:
    """Agent 自己写技能。写前查重，已有同名就拒绝——防膨胀的第一道闸。

    为什么拒绝而不是覆盖：覆盖会让「上一版怎么写的」消失，而技能的价值恰恰在于
    能对比「改之前/改之后」。改技能是显式动作（人工 review 后写入），不是顺手覆盖。
    """
    if not re.fullmatch(r"[a-z][a-z0-9_]{2,40}", name or ""):
        return {"ok": False, "reason": "技能名必须是 snake_case（小写字母开头，2~40 位）"}
    if any(s["name"] == name for s in list_skills()):
        return {"ok": False, "reason": f"已存在同名技能 {name}，应修改而不是新建"}

    d = SKILLS_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    text = (
        f"---\nname: {name}\ndescription: {description}\n"
        f"when_to_use: {when_to_use}\ntriggers: {triggers}\nversion: 1\n---\n\n{body.strip()}\n"
    )
    (d / "SKILL.md").write_text(text, encoding="utf-8")
    return {"ok": True, "path": str(d / "SKILL.md")}

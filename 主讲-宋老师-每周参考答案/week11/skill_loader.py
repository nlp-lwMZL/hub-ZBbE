"""
skill_loader.py — Skill 注册表：渐进式披露（索引常驻、正文按需、references 用到才读）。

与课上投研工作台 `skills/registry.py` 的关系：
  - frontmatter 字段完全兼容（`name` / `description` / `when_to_use` / `triggers` / `version`），
    所以这个 skill 目录可以直接拷进投研工作台的 `skills/` 目录被它扫到；
  - 本加载器多做了三件事（也是作业里可以观察的点）：
    ① 兼容 Windows 常见的 CRLF 换行和 UTF-8 BOM（课上 registry.py 的正则 `^---\\n` 遇到 CRLF 会解析失败）；
    ② 支持 `read_skill` 读取 `references/` 下的参考文档（课上工作台只读了正文层，我们补齐第三层）；
    ③ `match_by_triggers` 匹配时不区分大小写、忽略空格（课上工作台是严格子串 `t in q`，`AI` 与 `ai` 不通吃）。
"""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath

_FRONT_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", re.S)


def parse_skill_md(text: str) -> tuple[dict[str, str], str]:
    """解析 SKILL.md 的 frontmatter 和正文。格式不合法时返回空 meta（不抛异常）。"""
    clean = (text or "").lstrip("\ufeff").replace("\r\n", "\n")
    m = _FRONT_RE.match(clean)
    if not m:
        return {}, clean
    meta: dict[str, str] = {}
    for line in m.group(1).splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        k, v = line.split(":", 1)
        v = v.strip()
        # 兼容有人给 description 加双引号/单引号的习惯（去掉成对包围引号）
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("\"", "'"):
            v = v[1:-1]
        meta[k.strip()] = v
    return meta, m.group(2).strip()


class SkillRegistry:
    def __init__(self, skills_root: Path | str):
        self.skills_root = Path(skills_root).resolve()
        self._skills: dict[str, dict] = {}
        self.refresh()

    def refresh(self) -> None:
        self._skills.clear()
        if not self.skills_root.is_dir():
            return
        for sub in sorted(self.skills_root.iterdir()):
            if not sub.is_dir() or sub.name.startswith((".", "_")):
                continue
            f = sub / "SKILL.md"
            if not f.is_file():
                continue
            meta, body = parse_skill_md(f.read_text(encoding="utf-8", errors="replace"))
            name = meta.get("name") or sub.name
            self._skills[name] = {
                "name": name,
                "dir_name": sub.name,
                "description": meta.get("description", ""),
                "when_to_use": meta.get("when_to_use", ""),
                "triggers": meta.get("triggers", ""),
                "version": meta.get("version", "1"),
                "body": body,
                "dir": sub.resolve(),
                "skill_md": f.resolve(),
                "meta": meta,
            }

    def names(self) -> list[str]:
        return list(self._skills.keys())

    def get(self, name: str) -> dict | None:
        return self._skills.get(name)

    def index_block(self, names: list[str] | None = None) -> str:
        """常驻索引文本：每个技能一行。这是每轮请求都要付的 token，务必保持简短。"""
        picked = [self._skills[n] for n in (names if names is not None else self.names()) if n in self._skills]
        if not picked:
            return ""
        lines = ["【可用技能】（判断用户意图命中某技能时，先调用 read_skill 读取正文再照步骤执行）"]
        for s in picked:
            lines.append(f"- {s['name']}：{s['description']}｜何时用：{s['when_to_use']}")
        return "\n".join(lines)

    def read_for_agent(self, name: str, rel_path: str = "SKILL.md", max_chars: int = 16000) -> str:
        """给 Agent 工具调用用的安全读取：只允许读 SKILL.md 或 references/*.md，严禁路径穿越。

        为什么不能把 skill 目录下的任意文件都放开：
          模型（或注入的恶意文本）可能传 `path="../../../../.env"` 或绝对路径去偷读环境配置。
          这里把允许范围写死为「SKILL.md 本体」和「references/ 目录下的 .md 文件」两类，
          并用 resolve() 后的真实路径再校验一次确实落在该 skill 目录内（防符号链接绕过）。
        """
        s = self.get(name)
        if s is None:
            return f"[read_skill 失败] 没有名为 {name} 的技能。可用技能：{self.names()}"
        rel = (rel_path or "SKILL.md").strip().replace("\\", "/")
        posix = PurePosixPath(rel)
        if posix.is_absolute() or ".." in posix.parts:
            return f"[read_skill 拒绝] 非法路径 {rel_path}：不允许绝对路径或 '..' 上级目录跳转。请传 'SKILL.md' 或 'references/文件名.md'。"

        is_main = (rel == "SKILL.md")
        is_ref = (rel.startswith("references/") and rel.endswith(".md") and len(posix.parts) == 2)
        if not (is_main or is_ref):
            return f"[read_skill 拒绝] 只允许读 'SKILL.md' 或 'references/xxx.md'，收到的是 {rel}。脚本请用 run_script 运行，不要靠读源码猜用法。"

        target = (s["dir"] / rel).resolve()
        try:
            target.relative_to(s["dir"])
        except ValueError:
            return f"[read_skill 拒绝] 解析后的真实路径越界：{target}"

        if not target.is_file():
            avail = ["SKILL.md"] + [f"references/{p.name}" for p in sorted((s["dir"] / "references").glob("*.md"))] if (s["dir"] / "references").is_dir() else ["SKILL.md"]
            return f"[read_skill 未找到] {rel} 不存在。该技能下可读文件有：{avail}"

        content = target.read_text(encoding="utf-8", errors="replace")
        header = f"【文件内容：{s['name']}/{rel}】\n"
        if len(content) > max_chars:
            content = content[:max_chars] + f"\n...（内容共 {len(content)} 字符，已截断到前 {max_chars} 字符）"
        return header + content

    def match_by_triggers(self, question: str) -> list[tuple[str, int]]:
        """规则触发匹配（用于 `mode="rule"` 演示 harness 直接注入正文的做法）。

        匹配细节：去空格 + 转小写后做子串匹配，且忽略长度 < 2 的触发词。
        为什么忽略长度 < 2 的词：单字（如「报」「新」）几乎会命中所有中文句子，误触发率极高。
        """
        q_norm = re.sub(r"\s+", "", question or "").lower()
        hits: list[tuple[str, int]] = []
        for name, s in self._skills.items():
            raw = s.get("triggers") or ""
            terms = [t for t in re.split(r"[,，、\s]+", raw) if len(t.strip()) >= 2]
            score = sum(1 for t in terms if t.lower() in q_norm)
            if score >= 1:
                hits.append((name, score))
        hits.sort(key=lambda x: x[1], reverse=True)
        return hits

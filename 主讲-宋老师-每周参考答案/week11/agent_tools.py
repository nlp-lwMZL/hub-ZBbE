"""
agent_tools.py — 最小宿主提供给模型的工具集（安全边界都在这一层写死）。

工具与技能的关系（本周核心概念，跑一遍就懂）：
  下面这些工具是「手」：读一个文件、跑一个白名单脚本、写一段文本、发一次网页搜索。
  它们**不知道怎么做日报**！「先抓哪三个源、跨源怎么合并、先审计还是先写已推库」这些「做法」
  全部写在 `SKILL.md` 里，模型通过 `read_skill` 拿到做法后，再来指挥这些手去执行。

安全设计（把模型输出当作不可信输入）：
  1. `run_script`：脚本名必须在 4 个入口脚本白名单内，且每个脚本有独立的**允许参数 flag 白名单**；
     一律用 `subprocess.run([sys.executable, script_path, *args], shell=False)` 调用（不过 shell，
     没有 `;`、`&&`、`|` 命令注入的问题），并加超时与 stdout 截断。
     特别地：即使白名单里有 `--force` 这个参数名，`mark_published.py` 的 `--force` 也**禁止模型传**
     ——绕过审计写记忆库的权限只留给人类。
  2. `read_file` / `write_file`：都先 resolve() 成绝对路径再检查是否落在允许根目录内，
     拒绝 `../../` 路径穿越；`write_file` 只允许写 `outputs/` 和那一个口味档案 `taste_profile.md`，
     且写坏口味档案的 JSON 会自动回滚。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent


def _atomic_write_json(path: Path, data: dict | list) -> None:
    """原子写 JSON：先写临时文件再 replace，避免中途中断留下半个坏文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


# 允许执行的 4 个入口脚本（digest_utils.py 是库，不允许当脚本直接跑）
ALLOWED_SCRIPTS = {
    "fetch_feeds.py",
    "curate_candidates.py",
    "audit_digest.py",
    "mark_published.py",
}

# 每个脚本各自允许接收的命令行 flag（不在表里的参数一律拒绝）
ALLOWED_FLAGS: dict[str, set[str]] = {
    "fetch_feeds.py": {
        "--hours", "--sources", "--out-dir", "--out", "--arxiv-cats", "--arxiv-max",
        "--arxiv-query", "--hn-queries", "--timeout", "--mock", "--mock-file", "--now",
        "--fail-source", "--json", "--help",
    },
    "curate_candidates.py": {
        "--input", "--hours", "--top", "--days", "--state-dir", "--out-dir", "--out",
        "--include-today", "--taste-file", "--include", "--exclude", "--now",
        "--print-top", "--offset", "--json", "--help",
    },
    "audit_digest.py": {
        "--digest", "--candidates", "--extra-sources", "--min-items", "--hours",
        "--allow-outside-window", "--report", "--json", "--help",
    },
    "mark_published.py": {
        "--digest", "--candidates", "--extra-sources", "--state-dir", "--date",
        "--hours", "--allow-outside-window", "--json", "--help",
        # 故意不放 "--force"：禁止 Agent 自己绕过审计闸写记忆！
    },
}


def _is_under(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


# ── Function Calling 工具 schema（给模型看的「说明书」，description 要写清怎么用与边界）────────────

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "read_skill",
            "description": "读取某个技能（skill）的正文或参考文档。当用户请求匹配系统提示里【可用技能】索引中的某项时，先调用本工具读取 SKILL.md 正文（path 默认 SKILL.md），再按正文步骤执行；正文提到要查 references/xxx.md 时才读对应参考文档。",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "技能名称，例如 daily_ai_digest"},
                    "path": {"type": "string", "description": "要读的文件：'SKILL.md'（默认）或 'references/taste_profile.md'、'references/digest_template.md'、'references/sources.md'"},
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_script",
            "description": (
                "运行当前技能 scripts/ 目录下的白名单 Python 脚本。script_name 只填文件名（如 fetch_feeds.py），"
                "args 填脚本名后面的命令行参数组成的字符串数组（每个 token 一个元素，例如 [\"--hours\", \"36\"]）。"
                "可运行脚本：fetch_feeds.py（采集）、curate_candidates.py（粗筛）、audit_digest.py（审计）、mark_published.py（回写已推库）。"
                "返回脚本标准输出与退出码 returncode（0 通常表示成功）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "script_name": {"type": "string", "description": "脚本文件名，只能是 fetch_feeds.py / curate_candidates.py / audit_digest.py / mark_published.py 之一"},
                    "args": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "参数列表，如 [\"--input\", \"D:/.../raw_xxx.json\", \"--hours\", \"36\"]。注意每个参数值单独作为一个数组元素，不要把一整条命令塞进一个字符串里。",
                        "default": [],
                    },
                },
                "required": ["script_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取文本文件内容。只允许读取 outputs/ 目录（日报草稿、候选池 JSON 等）以及技能目录下的 references/ 和 data/ 目录内的文件。用于查看候选池第 16 条之后的完整候选等场景。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径（建议传脚本返回的绝对路径）"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "把文本内容写入文件（UTF-8）。只允许写入两个位置：① outputs/ 目录下的 .md 或 .json 文件（如日报 outputs/digest_YYYY-MM-DD.md）；"
                "② 用户明确要求更新长期口味偏好时的 references/taste_profile.md。其他路径一律拒绝。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "目标文件路径，例如 outputs/digest_2026-12-24.md"},
                    "content": {"type": "string", "description": "要写入的完整文件内容（Markdown 或 JSON 文本）"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "网页搜索（DeepSeek Search 接口，按成功次数计费，需要 API Key）。仅在两种情况下使用："
                "① 免费信源粗筛后候选少于 8 条，需要补充近期 AI 新闻来源；② 用户明确要求查某个厂商官方最新公告。"
                "结果会自动落盘到 outputs/web_extra_sources.json，方便审计时作为合法来源核对。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索关键词，1~128 字符，具体简短，例如 'DeepSeek new model release December 2026'"},
                    "count": {"type": "integer", "description": "返回条数，1~10，默认 5", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
]


class ToolExecutor:
    """执行模型的工具调用。所有异常都在内部转成文本返回给模型，绝不让循环崩掉。"""

    def __init__(self, registry, skill_name: str = "daily_ai_digest",
                 *, outputs_dir: Path | str | None = None, offline: bool = False,
                 extra_script_args: dict[str, dict[str, str | None]] | None = None,
                 enabled_tools: set[str] | None = None):
        self.registry = registry
        self.skill_name = skill_name
        s = registry.get(skill_name)
        self.skill_dir: Path = s["dir"] if s else (registry.skills_root / skill_name)
        self.scripts_dir = (self.skill_dir / "scripts").resolve()
        # 运行时产物目录：默认固定在作业根目录下的 outputs（与启动时 cwd 无关，路径可预期）
        self.outputs_dir = Path(outputs_dir).resolve() if outputs_dir else (PROJECT_ROOT / "outputs").resolve()
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.offline = offline
        # 宿主附加参数：{脚本名: {flag: 值或 None}}。
        # 默认把 fetch / curate 的输出目录统一到 self.outputs_dir（模型没自己传 --out-dir/--out 时才生效），
        # 避免「脚本写去 cwd/outputs、而 read_file 只放行自定义 outputs_dir」的目录根不一致问题。
        default_out_args = {
            "fetch_feeds.py": {"--out-dir": str(self.outputs_dir)},
            "curate_candidates.py": {"--out-dir": str(self.outputs_dir)},
        }
        for k, v in (extra_script_args or {}).items():
            default_out_args.setdefault(k, {}).update(v)
        self.extra_script_args = default_out_args

        # 当前会话实际开启的工具集合（执行层硬校验）：不能只在 tools schema 里藏起来
        self.enabled_tools: set[str] = set(enabled_tools) if enabled_tools is not None else {
            sp["function"]["name"] for sp in TOOL_SPECS
        }
        self.extra_sources_path = (self.outputs_dir / "web_extra_sources.json").resolve()

        # 记录执行痕迹，方便最后落盘轨迹与自检断言
        self.calls: list[dict] = []

    def specs(self, *, enable_web_search: bool = True, include_read_skill: bool = True) -> list[dict]:
        out = []
        for sp in TOOL_SPECS:
            name = sp["function"]["name"]
            if name == "web_search" and not enable_web_search:
                continue
            if name == "read_skill" and not include_read_skill:
                continue
            out.append(sp)
        return out

    def execute(self, name: str, args: dict) -> str:
        try:
            # 执行层权限闸：模型即使在文本里凭训练记忆叫出了 read_skill，当前模式没开启也一律不执行。
            # （只从 tools schema 里藏工具是不够的：模型读 system 或历史里提到某工具仍可能尝试调用它）
            if name not in self.enabled_tools:
                out = f"[工具未开启] 当前运行模式没有开启 {name} 工具。请使用当前可用工具完成任务（可用工具：{sorted(self.enabled_tools)}）。"
                self.calls.append({"tool": name, "args": args, "output_preview": out, "blocked": True})
                return out
            if name == "read_skill":
                out = self.registry.read_for_agent(str(args.get("name") or ""), str(args.get("path") or "SKILL.md"))
            elif name == "run_script":
                out = self._run_script(args)
            elif name == "read_file":
                out = self._read_file(args)
            elif name == "write_file":
                out = self._write_file(args)
            elif name == "web_search":
                out = self._web_search(args)
            else:
                out = f"[错误] 未知工具 {name}。可用工具见工具列表。"
            self.calls.append({"tool": name, "args": args, "output_preview": out[:400]})
            return out
        except Exception as e:
            msg = f"[工具异常] {name} 执行时发生未预期错误：{type(e).__name__}: {e}（你可以换个参数重试，或改用其他工具继续）"
            self.calls.append({"tool": name, "args": args, "output_preview": msg[:400], "exception": True})
            return msg

    # ── run_script ────────────────────────────────────────────────────────────

    def _run_script(self, args: dict) -> str:
        script_name = str(args.get("script_name") or "").strip()
        script_args = args.get("args") or []
        # 离线模式下拒绝偷偷联网抓取（--mock 才能跑 fetch）：避免模型在离线演示里卡住 30 秒等超时
        if script_name not in ALLOWED_SCRIPTS or Path(script_name).name != script_name:
            return f"[run_script 拒绝] 只允许运行这 4 个脚本：{sorted(ALLOWED_SCRIPTS)}。收到：{script_name!r}（不允许目录路径或执行 digest_utils.py）"

        if not isinstance(script_args, list) or not all(isinstance(a, str) for a in script_args):
            return "[run_script 参数错误] args 必须是字符串数组，例如 [\"--hours\", \"36\"]，不能传一整条字符串。"

        allowed_flags = ALLOWED_FLAGS[script_name]
        bad_flags = []
        for a in script_args:
            if "\x00" in a or len(a) > 500:
                return f"[run_script 拒绝] 存在非法参数（含空字符或超长 >500 字符）：{a[:40]!r}"
            if a.startswith("--"):
                flag_key = a.split("=", 1)[0]
                if flag_key not in allowed_flags:
                    bad_flags.append(flag_key)
        if bad_flags:
            extra = ""
            if "--force" in bad_flags and script_name == "mark_published.py":
                extra = "（特别说明：--force 用于人工跳过审计，禁止 Agent 使用；请先修改日报直到 audit_digest.py 通过。）"
            return f"[run_script 拒绝] {script_name} 不允许使用参数 {bad_flags}。允许的参数有：{sorted(allowed_flags)}。{extra}"

        # 离线宿主模式：fetch_feeds.py 强制走本地样例（除非调用者自己已传 --mock），防止误连外网
        final_args = list(script_args)
        if self.offline and script_name == "fetch_feeds.py" and "--mock" not in final_args:
            final_args.append("--mock")

        # 宿主注入的固定参数（如统一的已推库 --state-dir）：模型没自己传该 flag 时才补上
        inj = self.extra_script_args.get(script_name) or {}
        present_flags = {a.split("=", 1)[0] for a in final_args if a.startswith("--")}
        for flag, val in inj.items():
            if flag not in allowed_flags or flag in present_flags:
                continue
            final_args.append(flag)
            if val is not None:
                final_args.append(str(val))

        script_path = (self.scripts_dir / script_name).resolve()
        if not _is_under(script_path, self.scripts_dir) or not script_path.is_file():
            return f"[run_script 失败] 脚本文件不存在：{script_path}"

        try:
            proc = subprocess.run(
                [sys.executable, str(script_path), *final_args],
                cwd=str(Path.cwd()),          # 子进程工作目录固定为当前项目目录，与 read_file/write_file 的相对路径解析一致
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=100,
                shell=False,                  # 关键：不经 shell，参数里的 ; | & 都只会被当成普通字符传给脚本
            )
        except subprocess.TimeoutExpired:
            return f"[run_script 超时] {script_name} 运行超过 100 秒被终止。可能是网络请求超时或参数不当，请检查网络、缩小 --hours 或加 --mock 重试。"
        except Exception as e:
            return f"[run_script 失败] 无法启动子进程：{type(e).__name__}: {e}"

        stdout = (proc.stdout or "").strip()
        stderr = (proc.stderr or "").strip()
        combined = stdout
        if stderr:
            combined += f"\n[stderr]\n{stderr}"

        # 截断上限给到 12000 字符（足够完整装下一页 25 条紧凑候选）；万一仍超长，明确警告中间被截断，
        # 并给出分页建议，避免模型看到「缺了一块」的列表后自己发明改口味文件等歪招去凑候选。
        max_chars = 12000
        if len(combined) > max_chars:
            combined = combined[:8500] + (
                f"\n\n[警告：输出共 {len(combined)} 字符，此处省略了第 8500~{len(combined) - 2000} 字符的中间部分！"
                f"如果正在查看候选列表，请勿凭这段有缺口的输出写稿，请给 curate_candidates.py 加 --print-top 20 与 --offset 参数分页获取完整连续列表。]\n\n"
            ) + combined[-2000:]

        status_note = ""
        if script_name == "audit_digest.py":
            status_note = "\n（提示：审计 PASS 才能调用 mark_published.py 写已推记忆；若 FAIL 请修改日报后重跑 audit_digest.py。）"
        return f"[run_script 完成] {script_name} returncode={proc.returncode}\n{combined}{status_note}"

    # ── read_file / write_file ────────────────────────────────────────────────

    def _resolve_user_path(self, raw_path: str, *, for_write: bool = False) -> Path:
        """把模型给的文件路径解析成绝对路径（兼容常见写法，尽量映射到真实存在的文件）。

        支持的写法（以读取 `references/taste_profile.md` 为例）：
          - 绝对路径原样解析；
          - `outputs/xxx` 先映射到 self.outputs_dir，若不存在且默认项目 outputs/ 下有同名文件则回退；
          - `references/xxx` 映射到技能目录下的 references/；
          - 裸文件名（如 `digest_2026-12-24.md`）：写操作时落到 self.outputs_dir，读操作在 outputs_dir / 默认 outputs/ 里找。
        最终是否允许读/写，由调用处再用「是否位于允许根目录内」统一裁决。
        """
        s = raw_path.strip()
        p = Path(s)
        if p.is_absolute():
            return p.resolve()

        parts = p.parts
        if parts and parts[0].lower() == "outputs":
            rest = parts[1:]
            t1 = self.outputs_dir.joinpath(*rest).resolve()
            if for_write or t1.exists():
                return t1
            t2 = (PROJECT_ROOT / "outputs").joinpath(*rest).resolve()
            if t2.exists():
                return t2
            return t1

        if parts and parts[0].lower() in ("references", "data"):
            return (self.skill_dir / p).resolve()

        # 裸文件名或普通相对路径：先看当前工作目录与项目根下是否已有同名文件（读取时）
        for base in ([Path.cwd(), PROJECT_ROOT] if not for_write else []):
            cand = (base / p).resolve()
            if cand.exists():
                return cand

        # 兜底：读/写都优先对齐到当前会话的 outputs_dir
        return (self.outputs_dir / p).resolve()

    def _allowed_read_roots(self) -> list[Path]:
        roots = [self.outputs_dir, (PROJECT_ROOT / "outputs").resolve()]
        for sub in ("references", "data"):
            p = (self.skill_dir / sub).resolve()
            if p.is_dir():
                roots.append(p)
        # 去重保序
        out: list[Path] = []
        for r in roots:
            if r not in out:
                out.append(r)
        return out

    def _readable_files_hint(self) -> list[str]:
        """列出当前可读的现有文件绝对路径（最多 12 个），给找不到文件的模型一个直接可用的路径。"""
        paths: list[Path] = []
        refs_dir = (self.skill_dir / "references").resolve()
        if refs_dir.is_dir():
            paths.extend(sorted(refs_dir.glob("*.md")))
        for d in (self.outputs_dir, (PROJECT_ROOT / "outputs").resolve()):
            if d.is_dir():
                paths.extend(sorted(d.glob("candidates_*.json"), key=lambda x: x.stat().st_mtime, reverse=True)[:2])
                paths.extend(sorted(d.glob("digest_*.md"), key=lambda x: x.stat().st_mtime, reverse=True)[:2])
        out: list[str] = []
        for p in paths:
            s = str(p)
            if s not in out:
                out.append(s)
        return out[:12]

    def _read_file(self, args: dict) -> str:
        raw_path = str(args.get("path") or "").strip()
        if not raw_path:
            return "[read_file 失败] path 不能为空。"
        cand = self._resolve_user_path(raw_path, for_write=False)
        roots = self._allowed_read_roots()
        if not any(_is_under(cand, r) for r in roots):
            return f"[read_file 拒绝] 路径 {cand} 不在允许读取的目录内。允许目录：{[str(r) for r in roots]}。可参考的现有文件：{self._readable_files_hint()}"
        if not cand.is_file():
            return (f"[read_file 未找到] 文件不存在：{cand}。\n"
                    f"请直接使用下面已有的绝对路径之一（不要自己猜测新文件名）：{self._readable_files_hint()}")
        text = cand.read_text(encoding="utf-8", errors="replace")
        max_chars = 40000
        if len(text) > max_chars:
            text = text[:max_chars] + (f"\n...（文件共 {len(text)} 字符，已截断到前 {max_chars} 字符。"
                                       "如果这是候选池 JSON 且你想看后续候选，更高效的做法是用 run_script 跑 curate_candidates.py 加 --print-top 20 --offset 20 分页读取，不要反复重读大文件。）")
        return f"【文件内容：{cand}】\n{text}"

    def _write_file(self, args: dict) -> str:
        raw_path = str(args.get("path") or "").strip()
        content = args.get("content")
        if not raw_path or not isinstance(content, str):
            return "[write_file 失败] 需要非空 path 和字符串 content。"
        target = self._resolve_user_path(raw_path, for_write=True)
        # 口味档案也允许模型写相对路径 `references/taste_profile.md` 或 `taste_profile.md`
        if raw_path.strip().replace("\\", "/").endswith("taste_profile.md"):
            target = (self.skill_dir / "references" / "taste_profile.md").resolve()

        taste_target = (self.skill_dir / "references" / "taste_profile.md").resolve()
        is_taste_update = (target == taste_target)

        if not is_taste_update:
            if not _is_under(target, self.outputs_dir):
                return (f"[write_file 拒绝] 只允许写入 outputs/ 目录（{self.outputs_dir}）下的文件，或口味档案 taste_profile.md。"
                        f"你给的是 {target}。请把 path 改成 outputs/digest_<日期>.md 这样的位置。")
            if target.suffix.lower() not in (".md", ".json"):
                return f"[write_file 拒绝] outputs/ 下只允许写 .md 或 .json 文件，收到扩展名 {target.suffix}"

        # 写口味档案前：先备份原文件，写完立刻用 load_taste 试解析，解析失败自动回滚！
        # 为什么这么做：模型改 JSON 偶尔多打一个逗号，如果不校验就存盘，下次粗筛脚本会静默退回默认口味，
        # 用户以为「改了口味没效果」——在写入当下就验证并回滚，问题当场暴露给模型修。
        backup_text = target.read_text(encoding="utf-8") if (is_taste_update and target.exists()) else None
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + ".tmp")
            tmp.write_text(content, encoding="utf-8")
            tmp.replace(target)
        except Exception as e:
            return f"[write_file 失败] 写文件出错：{type(e).__name__}: {e}"

        if is_taste_update:
            import sys as _sys
            scripts_dir_str = str(self.scripts_dir)
            if scripts_dir_str not in _sys.path:
                _sys.path.insert(0, scripts_dir_str)
            from digest_utils import load_taste
            _, warnings = load_taste(target)
            if warnings:
                # 解析失败 → 回滚到备份
                if backup_text is not None:
                    tmp = target.with_suffix(target.suffix + ".tmp")
                    tmp.write_text(backup_text, encoding="utf-8")
                    tmp.replace(target)
                return (
                    f"[write_file 已回滚] 你写入的 taste_profile.md 中 ```json 配置块解析失败（{warnings[0]}），"
                    "系统已自动恢复为原来的口味文件。请修正 JSON 语法（去掉 // 注释、删掉最后一个字段后的多余逗号）后重新调用 write_file。"
                )
            return f"[write_file 成功] 已更新长期口味档案：{target}（JSON 配置块校验通过，下次粗筛自动生效）。"

        return f"[write_file 成功] 已写入 {target}（{len(content)} 字符）。"

    # ── web_search（可选补充源，需要 Key） ─────────────────────────────────────

    def _web_search(self, args: dict) -> str:
        query = str(args.get("query") or "").strip()
        if not query or len(query) > 128:
            return "[web_search 参数错误] query 不能为空且长度不超过 128 字符。"
        count = max(1, min(int(args.get("count") or 5), 10))
        api_key = (os.getenv("DEEPSEEK_SEARCH_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or os.getenv("LLM_API_KEY") or "").strip()
        if not api_key:
            return "[web_search 不可用] 未设置 DEEPSEEK_API_KEY（或 LLM_API_KEY），无法调用搜索接口。提醒：默认的 arXiv / HF Daily / HN 三个源不需要 Key，请继续用它们完成日报。"
        base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
        try:
            resp = requests.post(
                f"{base_url}/v1/tools/search",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"query": query, "count": count, "need_content": False},
                timeout=25,
            )
        except requests.exceptions.SSLError as e:
            return f"[web_search 失败] TLS 证书校验失败（公司/学校网络代理拦截？请换直连网络，勿用 verify=False）：{e}"
        except Exception as e:
            return f"[web_search 失败] 网络错误：{type(e).__name__}: {e}。请继续用免费信源候选写日报，并在覆盖说明中注明未能补充搜索。"
        if resp.status_code != 200:
            return f"[web_search 失败] HTTP {resp.status_code}：{resp.text[:200]}（401 为 Key 无效，402 为余额不足）。不影响免费信源主流程。"

        data = resp.json()
        rows = data.get("results") or []
        if not rows:
            return f"[web_search 无结果] 「{query}」没有搜到结果。可以换个更短的关键词再试一次，或直接用现有候选写日报。"

        # 合并落盘到 outputs/web_extra_sources.json（按归一化 URL 去重，保留日期字段供审计核对时间窗）
        existing: dict[str, dict] = {}
        if self.extra_sources_path.exists():
            try:
                old = json.loads(self.extra_sources_path.read_text(encoding="utf-8"))
                for it in (old.get("items") or []):
                    if it.get("url"):
                        from urllib.parse import urlsplit
                        sp = urlsplit(it["url"])
                        nk = (sp.netloc.lower() + sp.path.rstrip("/")).lower()
                        existing[nk] = it
            except Exception:
                pass

        lines = [f"web_search「{query}」返回 {len(rows)} 条（已追加记录到 {self.extra_sources_path}，审计时传 --extra-sources 该文件即可作为合法来源）："]
        for i, r in enumerate(rows, 1):
            url = (r.get("url") or "").strip()
            if not url:
                continue
            title = (r.get("title") or "").strip()
            summary = (r.get("summary") or r.get("snippet") or "").strip()
            date_s = r.get("date") or ""
            from urllib.parse import urlsplit
            sp = urlsplit(url)
            nk = (sp.netloc.lower() + sp.path.rstrip("/")).lower()
            existing[nk] = {
                "title": title, "url": url, "summary": summary[:800], "published_at": date_s,
                "site": r.get("site_name") or "", "from_query": query,
            }
            meta_s = " —— ".join(x for x in [(r.get("site_name") or ""), date_s] if x)
            lines.append(f"\n[{i}] {title}" + (f"（{meta_s}）" if meta_s else ""))
            lines.append(f"    URL: {url}")
            lines.append(f"    摘要: {summary[:600]}")

        _atomic_write_json(self.extra_sources_path, {"items": list(existing.values()), "note": "web_search 工具落盘的补充来源，供 audit_digest.py --extra-sources 使用"})
        lines.append("\n注意：以上摘要来自搜索引擎，若要把其中条目写进日报，只写摘要里明确提到的事实，并在覆盖说明中注明用了联网搜索补充。")
        return "\n".join(lines)

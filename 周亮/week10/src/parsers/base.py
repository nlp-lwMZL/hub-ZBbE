"""
统一 Document schema + 插件式 parser 注册表。

这个文件是整个项目的架构核心，理由：
    下游的分块 / 索引 / 检索 / Agent 只认 Document，不认格式。
    所以新增一种格式 = 新增一个 parsers/xxx.py，下游一行都不用改。

用法：
    # parsers/md.py
    from .base import Parser, Document, register

    @register
    class MarkdownParser(Parser):
        source_type = "md"
        extensions = (".md",)
        def parse(self, path): ...

    # 02_parse.py
    from parsers import base
    import parsers            # 触发全部 @register
    docs = base.parse_file(Path("data/raw/md/xxx.md"))
"""
from __future__ import annotations

import abc
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

# --------------------------------------------------------------------------- schema


@dataclass
class Document:
    """贯穿全流程的统一文档表示。解析器的唯一职责就是把任意格式变成它。"""

    doc_id: str  # 全局唯一，如 "nvd_CVE-2021-44228_p3"
    text: str  # 正文
    meta: dict = field(default_factory=dict)
    # meta 约定字段（解析器能填多少填多少，缺的留空）：
    #   source_type  : pdf_digital / pdf_twocol / pdf_scan / docx / xlsx / html / md / json / csv
    #   source_file  : 原始文件名
    #   title        : 文档标题
    #   section_path : 章节路径，如 "3.2 > 3.2.1"（层级类文档才有）
    #   page         : 页码（PDF / docx 才有）
    #   cve_id       : 精确编号（JSON 才有）—— 精确检索兜底的关键
    #   url          : 来源链接
    #   fetched_at   : 获取日期，用于时效性声明

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Document":
        return cls(doc_id=d["doc_id"], text=d["text"], meta=d.get("meta") or {})


# --------------------------------------------------------------------------- 协议


class Parser(abc.ABC):
    """一种格式一个 parser。子类必须声明 source_type 和 extensions。"""

    source_type: str = ""
    extensions: tuple[str, ...] = ()

    @abc.abstractmethod
    def parse(self, path: Path) -> list[Document]:
        """把一个原始文件解析成若干 Document。

        为什么是 list 而不是单个：一篇 PDF 会产出几十页、一张 xlsx 会产出多张表、
        一个 NVD JSON 会产出多条 CVE——「一个文件」不等于「一个文档」。
        """
        raise NotImplementedError

    # 子类可选覆盖：解析后自检，返回 (文档数, 平均字符数) 之类
    def report(self, docs: list[Document]) -> dict:
        if not docs:
            return {"docs": 0, "avg_chars": 0, "empty": 0}
        lens = [len(d.text) for d in docs]
        return {
            "docs": len(docs),
            "avg_chars": round(sum(lens) / len(lens), 1),
            "min_chars": min(lens),
            "max_chars": max(lens),
            "empty": sum(1 for n in lens if n == 0),
        }


# --------------------------------------------------------------------------- 注册表

_REGISTRY: dict[str, Parser] = {}  # source_type -> parser（主索引）
_EXT_INDEX: dict[str, str] = {}  # 扩展名 -> source_type（兜底索引）

# 为什么不能只按扩展名注册：.pdf 一个扩展名对应三个 parser（数字版/双栏/扫描版），
# 扩展名映射是一对多的。数据已经按 data/raw/{source_type}/ 分好目录，
# 目录名就是最自然的路由键。所以：目录名优先，扩展名兜底（只对一对一的格式）。


def register(cls: type[Parser]) -> type[Parser]:
    """装饰器：按 source_type 注册，同时登记扩展名兜底。

    为什么用装饰器而不是 if/elif 分发：if/elif 每加一种格式就要改一处，
    迟早有人忘了改；装饰器把「新增格式」变成纯新增文件，零改动。
    """
    inst = cls()
    if not inst.extensions:
        raise ValueError(f"{cls.__name__} 必须声明 extensions")
    if not inst.source_type:
        raise ValueError(f"{cls.__name__} 必须声明 source_type")
    key = inst.source_type
    if key in _REGISTRY:
        raise ValueError(f"source_type {key} 已被 {_REGISTRY[key].__class__.__name__} 占用")
    _REGISTRY[key] = inst
    for ext in inst.extensions:
        e = ext.lower()
        # 扩展名冲突不报错：.pdf 有三个 parser 是正常的，靠目录名消歧。
        # 只在没有歧义时才写入兜底索引；有歧义时留空，让 get_parser 强制走目录名。
        if e not in _EXT_INDEX:
            _EXT_INDEX[e] = key
        elif _EXT_INDEX[e] != key:
            _EXT_INDEX[e] = ""  # 置空 = 一对多，必须靠目录名
    return cls


def registered() -> dict[str, str]:
    """返回 {source_type: 扩展名列表}，用于自检和打印。"""
    out: dict[str, str] = {}
    for st, p in sorted(_REGISTRY.items()):
        out[st] = ",".join(p.extensions)
    return out


def get_parser(path: Path) -> Parser:
    # 1) 目录名精确匹配 source_type —— 这是主路由
    parent = path.parent.name
    if parent in _REGISTRY:
        return _REGISTRY[parent]

    # 2) 扩展名兜底（只对一对一格式）
    ext = path.suffix.lower()
    st = _EXT_INDEX.get(ext, "")
    if st and st in _REGISTRY:
        return _REGISTRY[st]

    raise KeyError(
        f"无法确定 {path} 的 parser（目录名={parent!r}, 扩展名={ext!r}）。\n"
        f"已注册 source_type：{sorted(_REGISTRY)}\n"
        f"提示：把文件放到 data/raw/<source_type>/ 目录下，或新增一个 parser。"
    )


def parse_file(path: Path) -> list[Document]:
    """解析单个文件。parser 抛异常时带上文件名，方便定位是哪份数据坏了。"""
    try:
        return get_parser(path).parse(path)
    except Exception as e:
        raise RuntimeError(f"解析失败：{path}（{type(e).__name__}: {e}）") from e


def walk_raw(raw_root: Path) -> Iterator[Path]:
    """遍历 data/raw/ 下能被路由到 parser 的文件，跳过隐藏文件。

    用 get_parser 试探而不是看扩展名：同一扩展名有的目录能解析（在已注册
    source_type 目录下）、有的不能（散落在别处），试探才准确。
    """
    for p in sorted(raw_root.rglob("*")):
        if not p.is_file() or p.name.startswith((".", "_")):
            continue  # 跳过 _manifest.json 这类元数据文件
        try:
            parser = get_parser(p)
        except KeyError:
            continue
        # 目录名命中但扩展名不属于该 parser 的也要跳过
        # （例如 data/raw/html/bundle.zip：父目录是 html，但 zip 不是 html）
        if p.suffix.lower() not in [e.lower() for e in parser.extensions]:
            continue
        yield p


# --------------------------------------------------------------------------- 落盘


def dump_jsonl(docs: Iterable[Document], out: Path) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def load_jsonl(path: Path) -> list[Document]:
    docs: list[Document] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(Document.from_dict(json.loads(line)))
    return docs

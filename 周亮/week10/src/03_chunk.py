"""
03_chunk.py — 三种分块策略，统一接口。

  fixed        固定字符数 + overlap，按段落边界优先
  semantic     按标题/章节边界切，语义完整
  hierarchical 父子块：检索用小块（准），喂模型用父块（全）

中文按字符切，1 汉字 ≈ 1.5 token，别直接套英文的 token 参数。
参数全在 config.py，消融时只改一处。

验收：三套的 chunk 数、长度分布（均值/P95/最大）打出来对比。
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC.parent))

import config  # noqa: E402
from parsers.base import Document, load_jsonl  # noqa: E402

PARA_SPLIT = re.compile(r"\n\s*\n")


class Chunk:
    """块。text 是检索单元，parent_text 是喂给模型的上下文（层级块用）。"""

    def __init__(self, chunk_id: str, text: str, meta: dict, parent_text: str = ""):
        self.chunk_id = chunk_id
        self.text = text
        self.meta = meta
        self.parent_text = parent_text

    def to_dict(self) -> dict:
        d = {"chunk_id": self.chunk_id, "text": self.text, "meta": self.meta}
        if self.parent_text:
            d["parent_text"] = self.parent_text
        return d


def _split_fixed(text: str, size: int, overlap: int) -> list[str]:
    """固定长度，优先在段落边界切；切不动才按字符硬切。"""
    paras = [p.strip() for p in PARA_SPLIT.split(text) if p.strip()]
    out: list[str] = []
    buf = ""
    for p in paras:
        if len(buf) + len(p) <= size:
            buf = (buf + "\n\n" + p).strip()
            continue
        if buf:
            out.append(buf)
            # overlap：把上一段尾部带过来，避免上下文断裂
            tail = buf[-overlap:] if overlap else ""
            buf = (tail + "\n\n" + p).strip()
        else:
            # 单个段落就超长：按字符硬切
            for i in range(0, len(p), size - overlap):
                out.append(p[i:i + size])
            buf = ""
    if buf:
        out.append(buf)
    return [x for x in out if x.strip()]


def chunk_fixed(docs: list[Document], size: int = None, overlap: int = None) -> list[Chunk]:
    size = size or config.CHUNK_SIZES["fixed"]
    overlap = overlap or config.CHUNK_OVERLAP
    out = []
    for d in docs:
        for i, seg in enumerate(_split_fixed(d.text, size, overlap)):
            m = dict(d.meta)
            m["chunk_index"] = i
            m["chunk_strategy"] = "fixed"
            out.append(Chunk(f"{d.doc_id}_f{i}", seg, m))
    return out


def chunk_semantic(docs: list[Document], size: int = None) -> list[Chunk]:
    """语义分块：按 section_path 分组，同一章节的段落聚在一起。

    表格块（block_type=table）永远独立成块，不跟正文混——这是 PPT 强调的。
    """
    size = size or config.CHUNK_SIZES["semantic"]
    out = []
    for d in docs:
        if d.meta.get("block_type") == "table":
            m = dict(d.meta)
            m["chunk_strategy"] = "semantic"
            out.append(Chunk(f"{d.doc_id}_s0", d.text, m))
            continue

        # 超长 doc（xlsx 行式文本等）按段落聚合仍会攒出几万字符的块，
        # 直接在入口拦截：整段超 1.5×size 就回退 fixed。
        if len(d.text) > size * 1.5:
            for i, seg in enumerate(_split_fixed(d.text, size, config.CHUNK_OVERLAP)):
                m = dict(d.meta)
                m["chunk_strategy"] = "semantic_fallback_fixed"
                m["chunk_index"] = i
                out.append(Chunk(f"{d.doc_id}_sf{i}", seg, m))
            continue

        # 按段落聚合到 size 为止；section_path 变化时强制切
        paras = [p.strip() for p in PARA_SPLIT.split(d.text) if p.strip()]
        buf: list[str] = []
        cur_section = d.meta.get("section_path", "")
        idx = 0
        for p in paras:
            # 段首若是标题，视为新章节
            is_heading = len(p) < 40 and (
                bool(re.match(r"^(第[一二三四五六七八九十\d]+[章节]|[一二三四五六七八九十]+、|\d+(\.\d+)*\s)", p))
            )
            if is_heading and buf:
                m = dict(d.meta)
                m["chunk_strategy"] = "semantic"
                m["chunk_index"] = idx
                out.append(Chunk(f"{d.doc_id}_s{idx}", "\n\n".join(buf), m))
                idx += 1
                buf = []
                cur_section = p
            buf.append(p)
            if sum(len(x) for x in buf) >= size:
                m = dict(d.meta)
                m["chunk_strategy"] = "semantic"
                m["chunk_index"] = idx
                m["section_path"] = cur_section
                out.append(Chunk(f"{d.doc_id}_s{idx}", "\n\n".join(buf), m))
                idx += 1
                buf = []
        if buf:
            m = dict(d.meta)
            m["chunk_strategy"] = "semantic"
            m["chunk_index"] = idx
            m["section_path"] = cur_section
            out.append(Chunk(f"{d.doc_id}_s{idx}", "\n\n".join(buf), m))

    return out


def chunk_hierarchical(
    docs: list[Document],
    child_size: int = None,
    parent_size: int = None,
) -> list[Chunk]:
    """父子块：child 用于检索（准），parent 用于喂模型（全）。"""
    child_size = child_size or config.CHUNK_SIZES["hierarchical"]
    parent_size = parent_size or config.HIERARCHICAL_PARENT
    out = []
    for d in docs:
        # 已经很小的块（xlsx 切好的 ~2k、json 的 CVE 条目）不需要父子拆分：
        # 再切一遍只会把块数放大 8 倍，索引 800MB，检索也没更准。
        if len(d.text) <= parent_size:
            m = dict(d.meta)
            m["chunk_strategy"] = "hierarchical_single"
            m["parent_index"] = 0
            m["chunk_index"] = 0
            out.append(Chunk(f"{d.doc_id}_h0", d.text, m, parent_text=d.text))
            continue

        # 父块之间不重叠：否则父子两层 overlap 叠加，块数会膨胀 6 倍以上
        parent_segs = _split_fixed(d.text, parent_size, overlap=0)
        child_no = 0
        for pi, parent in enumerate(parent_segs):
            # 子块在父块内部按 child_size 硬切，只留极小 overlap 保连贯
            children = _split_fixed(parent, child_size, overlap=30)
            for child in children:
                m = dict(d.meta)
                m["chunk_strategy"] = "hierarchical"
                m["parent_index"] = pi
                m["chunk_index"] = child_no
                out.append(Chunk(f"{d.doc_id}_h{child_no}", child, m, parent_text=parent))
                child_no += 1
    return out


def distribution(chunks: list[Chunk]) -> dict:
    lens = sorted(len(c.text) for c in chunks)
    if not lens:
        return {"count": 0}
    p95 = lens[int(len(lens) * 0.95)] if len(lens) > 1 else lens[0]
    return {
        "count": len(lens),
        "mean": round(statistics.mean(lens), 1),
        "p95": p95,
        "max": max(lens),
        "min": min(lens),
        "with_parent": sum(1 for c in chunks if c.parent_text),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="三种分块策略对比")
    ap.add_argument("--strategy", choices=["fixed", "semantic", "hierarchical", "all"], default="all")
    args = ap.parse_args()

    # 读所有 parsed/*.jsonl
    docs: list[Document] = []
    for p in sorted(config.PARSED.glob("*.jsonl")):
        if p.name.startswith("_"):
            continue
        docs.extend(load_jsonl(p))
    if not docs:
        print("没有解析结果。先跑 02_parse.py。")
        sys.exit(1)

    strategies = ["fixed", "semantic", "hierarchical"] if args.strategy == "all" else [args.strategy]
    report = {}
    for st in strategies:
        if st == "fixed":
            chunks = chunk_fixed(docs)
        elif st == "semantic":
            chunks = chunk_semantic(docs)
        else:
            chunks = chunk_hierarchical(docs)

        # 采样：xlsx 全量切完 18 万块，CPU 上 bge 要跑几小时。
        # 每类限 MAX_CHUNKS_PER_TYPE 块，固定 seed 保证可复现。
        before = len(chunks)
        sampled = []
        by_type: dict[str, list] = defaultdict(list)
        for c in chunks:
            by_type[c.meta.get("source_type", "?")].append(c)
        import random
        rng = random.Random(config.SAMPLE_SEED)
        for typ, group in by_type.items():
            if len(group) > config.MAX_CHUNKS_PER_TYPE:
                sampled.extend(rng.sample(group, config.MAX_CHUNKS_PER_TYPE))
                print(f"[SAMPLE] {typ}: {len(group)} → {config.MAX_CHUNKS_PER_TYPE} 块")
            else:
                sampled.extend(group)
        chunks = sampled
        if before != len(chunks):
            print(f"[SAMPLE] 总计 {before} → {len(chunks)} 块（seed={config.SAMPLE_SEED}）")

        out = config.CHUNKS / f"all_{st}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps([c.to_dict() for c in chunks], ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        dist = distribution(chunks)
        report[st] = dist
        print(f"[{st:12s}] {json.dumps(dist, ensure_ascii=False)} → {out.name}")

    # 按 source_type 拆一下，看看哪类数据 chunk 最多
    print("\n分块数最多的 source_type（fixed 策略）:")
    by_type: dict[str, int] = defaultdict(int)
    for d in docs:
        by_type[d.meta.get("source_type", "?")] += 1
    for st, n in sorted(by_type.items(), key=lambda x: -x[1])[:6]:
        print(f"  {st:14s} 源文档 {n:5d} 块")

    report_path = config.CHUNKS / "_chunk_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告 → {report_path}")


if __name__ == "__main__":
    main()

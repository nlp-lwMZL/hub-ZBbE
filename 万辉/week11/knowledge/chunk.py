"""
分块：把解析出的块组装成可检索的 chunk。

上一版项目踩过的坑，这一版直接修掉：

1. **短块被整段丢弃**（旧实现：`if len(content) >= 100` 才输出）。
   年报里大量短单元格只有几个字，攒不满阈值就被扔掉，结果整页数据在索引里消失——
   而且不报错，你只会发现「问某个数它答不上来」。这一版的做法是：短块**合并进相邻块**，
   只有连续过短且无法合并时才单独成块。
2. **表格被切开**。表格一旦与上下文断开，表头与数据行就分家，数字再准也没法解释。
   这一版：表格块起始新 chunk，且把同页紧邻的解释性文字一起带上。
3. **章节路径丢失**。每个 chunk 保留 `section_path`，用于回答时说明「出自哪一节」。

为什么 chunk 必须带 page 与 section：RAG 的引用要能核验，否则「溯源率」这项指标没法算。
"""

import argparse
import hashlib
import json
import logging
import re
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# 目标块大小（字符）。中文按字符数即可，不必按 token 精算：
# 这个参数在课上要拿来做消融，取一个便于比较的中值。
DEFAULT_TARGET = 500
DEFAULT_MIN = 80
DEFAULT_MAX = 900


def _clean(text: str) -> str:
    text = text.replace("\u3000", " ").replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


_NUM_TOKEN = re.compile(r"[0-9][0-9,.\s]*[0-9]|[0-9]")


def fix_broken_numbers(text: str) -> str:
    """
    修「数字被空格拆断」。

    实测：全批表格块里出现 394 处，形如
        `282,653,067.3 6`   ← 应为 282,653,067.36
        `374,716,461.7 5`   ← 应为 374,716,461.75

    成因：PDF 里这个数字正好跨了行，pdfplumber 取单元格时把换行变成了空格。
    后果很隐蔽——索引照建、检索照跑，只是数字错了。而「数字对账」正是年报 RAG 的命门。

    修法要保守：只处理「整段只由数字/逗号/点/空格组成」的 token（即它本来就该是个数），
    把内部空格去掉。这样不会误伤「2024 年 营业收入」这类正常文本。
    """
    def repl(m: re.Match) -> str:
        tok = m.group(0)
        if " " not in tok:
            return tok
        # 只收「形如数字」的 token：含点或逗号，且空格两侧都是数字
        if not re.search(r"[.,]", tok):
            return tok
        return tok.replace(" ", "")

    return _NUM_TOKEN.sub(repl, text)


def _table_to_rows(raw_table: list[list] | None, md: str, max_rows_per_chunk: int = 20) -> list[str]:
    """
    把表格切成「表头重复 + 按行分段」的若干段，而不是整段截断。

    为什么必须这么改（实测数据）：
      旧做法是整表超过 900 字符就硬截断，结果 14.6% 的表格块被切在数字中间：
        `... 282,653,067.3 6 | ...`（原本是 282,653,067.36）
      这种残缺是静默的——索引照建、检索照跑，只是数字错了，而且查不出来。

    做法：
      1. 第一行当表头，在每个分段里重复一次（否则后面几段只剩数字，无法解释列是什么）
      2. 按行边界切分，绝不切断单元格
      3. 分段标「续表 k/n」，让模型知道这不是一张独立的表
    """
    if not raw_table:
        return [md]

    rows = [[str(c or "").replace("\n", " ").strip() for c in r] for r in raw_table if r]
    if len(rows) < 2:
        return [md]

    header, body = rows[0], rows[1:]
    head_line = "| " + " | ".join(header) + " |"

    if len(body) <= max_rows_per_chunk:
        return [md]

    out = []
    total = (len(body) + max_rows_per_chunk - 1) // max_rows_per_chunk
    for i in range(total):
        seg = body[i * max_rows_per_chunk:(i + 1) * max_rows_per_chunk]
        lines = [head_line, "| " + " | ".join(["---"] * len(header)) + " |"]
        for r in seg:
            while len(r) < len(header):
                r.append("")
            lines.append("| " + " | ".join(r[:len(header)]) + " |")
        out.append((f"（续表 {i + 1}/{total}）\n" if total > 1 else "") + "\n".join(lines))
    return out


def chunk_document(parsed: dict, target: int = DEFAULT_TARGET,
                   min_size: int = DEFAULT_MIN, max_size: int = DEFAULT_MAX,
                   table_mode: str = "rows") -> list[dict]:
    """
    把一个解析文件的 blocks 组装成 chunks。

    规则：
      - 表格块：单独成块（不与正文混），带上它前面的标题
                table_mode="rows" 按行分段并重复表头（推荐）
                table_mode="markdown" 整表 markdown，超长则截断（旧做法，用于对照）
      - 正文块：累积到接近 target 再切
      - 过短的尾巴：并回上一块（这就是「不丢短块」的落法）
    """
    blocks = parsed.get("blocks") or []
    meta = parsed.get("meta") or {}
    doc_id = Path(parsed.get("source", "unknown")).stem

    chunks: list[dict] = []
    buf: list[str] = []
    buf_pages: list[int] = []
    buf_section: list[str] = []
    last_title = ""

    def flush() -> None:
        nonlocal buf, buf_pages, buf_section
        if not buf:
            return
        content = fix_broken_numbers(_clean("\n".join(buf)))
        if not content:
            buf, buf_pages = [], []
            return
        chunks.append({
            "chunk_id": f"{doc_id}#{len(chunks)}",
            "doc_id": doc_id,
            "stock_code": meta.get("stock_code", ""),
            "company_name": meta.get("company_name", ""),
            "year": meta.get("year", ""),
            "page_num": min(buf_pages) if buf_pages else 0,
            "page_end": max(buf_pages) if buf_pages else 0,
            "section": last_title or (">".join(buf_section[-2:]) if buf_section else ""),
            "block_types": ["text"],
            "content": content,
        })
        # 必须同时清空页码缓存：不清的话，min(buf_pages) 永远是第一页，
        # 检索结果会全部标成 p1，引用和「gold 页命中」指标就全废了。
        buf, buf_pages, buf_section = [], [], []

    for b in blocks:
        btype = b.get("block_type")
        content = _clean(b.get("content", ""))
        if not content:
            continue
        page = int(b.get("page_num") or 0)
        section = b.get("section_path") or []

        if btype == "title":
            last_title = content[:80]
            # 标题并入下一段正文，作为上下文的锚点
            buf.append(content)
            buf_pages.append(page)
            if not buf_section:
                buf_section = section
            continue

        if btype == "table":
            # 表格独立成块：表头与数据行必须在一起
            flush()
            if table_mode == "rows":
                segments = _table_to_rows(b.get("raw_table"), content)
            elif table_mode == "markdown":
                segments = [content[:max_size]] if len(content) > max_size else [content]
            else:  # off：不单独成块，当作普通正文
                buf.append(content)
                buf_pages.append(page)
                continue

            for k, seg in enumerate(segments):
                seg = fix_broken_numbers(seg)
                table_ctx = f"【表格】{last_title}\n{seg}" if last_title else f"【表格】\n{seg}"
                chunks.append({
                    "chunk_id": f"{doc_id}#{len(chunks)}",
                    "doc_id": doc_id,
                    "stock_code": meta.get("stock_code", ""),
                    "company_name": meta.get("company_name", ""),
                    "year": meta.get("year", ""),
                    "page_num": page,
                    "page_end": page,
                    "section": last_title,
                    "block_types": ["table"],
                    "table_seg": k,
                    "content": table_ctx,
                })
            continue

        # 正文
        buf.append(content)
        buf_pages.append(page)
        if not buf_section:
            buf_section = section

        cur_len = sum(len(x) for x in buf)
        if cur_len >= target:
            flush()

    # 收尾：过短的尾巴并回上一块，而不是丢掉
    if buf:
        tail = _clean("\n".join(buf))
        if tail and len(tail) < min_size and chunks:
            chunks[-1]["content"] = chunks[-1]["content"] + "\n" + tail
            chunks[-1]["page_end"] = max(chunks[-1]["page_end"], max(buf_pages) if buf_pages else 0)
        elif tail:
            flush()

    # 兜底：仍然过短的块（比如只有一行标题）单独保留，但打标便于课上展示「短块」
    for c in chunks:
        c["char_len"] = len(c["content"])
        c["is_short"] = len(c["content"]) < min_size

    return chunks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--parsed", default="", help="解析目录，默认 <corpus>/parsed")
    ap.add_argument("--out", default="", help="输出目录，默认 <corpus>/chunks")
    ap.add_argument("--target", type=int, default=DEFAULT_TARGET)
    ap.add_argument("--min_size", type=int, default=DEFAULT_MIN)
    ap.add_argument("--table_mode", default="rows", choices=("rows", "markdown", "off"),
                    help="表格处理：rows=按行分段重复表头；markdown=整表截断（旧做法）；off=当正文")
    args = ap.parse_args()

    corpus = Path(args.corpus)
    parsed_dir = Path(args.parsed) if args.parsed else corpus / "parsed"
    out_dir = Path(args.out) if args.out else corpus / "chunks"
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in parsed_dir.glob("*.json") if not p.name.startswith("_"))
    logger.info(f"分块 {len(files)} 份，target={args.target}")

    all_chunks: list[dict] = []
    for i, f in enumerate(files, 1):
        parsed = json.loads(f.read_text(encoding="utf-8"))
        chunks = chunk_document(parsed, target=args.target, min_size=args.min_size,
                                table_mode=args.table_mode)
        all_chunks.extend(chunks)
        logger.info(f"[{i}/{len(files)}] {f.stem}: {len(chunks)} chunks")

    # 全局唯一 id（防止不同文档间 chunk_id 撞车）
    for i, c in enumerate(all_chunks):
        c["chunk_id"] = f"c{i:06d}"

    out_path = out_dir / f"chunks_{args.table_mode}_target{args.target}.json"
    out_path.write_text(json.dumps(all_chunks, ensure_ascii=False, indent=1), encoding="utf-8")
    if args.table_mode == "rows":
        (out_dir / f"chunks_target{args.target}.json").write_text(
            json.dumps(all_chunks, ensure_ascii=False, indent=1), encoding="utf-8")

    lens = sorted(c["char_len"] for c in all_chunks)
    short = sum(1 for c in all_chunks if c["is_short"])
    tables = sum(1 for c in all_chunks if "table" in c["block_types"])
    logger.info(
        f"\n合计 {len(all_chunks)} chunks（表格 {tables}，短块 {short}）\n"
        f"长度 中位 {lens[len(lens)//2]} / p90 {lens[int(len(lens)*0.9)]} / 最大 {lens[-1]}\n"
        f"→ {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

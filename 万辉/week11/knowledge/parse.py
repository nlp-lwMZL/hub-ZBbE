"""
年报 PDF 解析：把原始 PDF 转成带页码与章节路径的结构化块。

为什么这一层要独立且可传参：
  同一个解析产物要被两条路线共用（向量检索用块、图谱关系抽取也要块 + 页码），
  所以它不能绑死某个项目的数据目录。改成一个命令 + 一个语料目录就能跑。

解析策略（每一层都对应课上要讲的一个坑）：
  1. 文字：PyMuPDF 取带字体信息的文本 → 用字号/加粗判断标题层级
  2. 表格：pdfplumber 提取 → 转 markdown（它的表格算法比 PyMuPDF 准）
  3. 扫描页：文字极少但页面有图 → 走 OCR 降级
  4. 噪声：页眉页脚（每页都出现的「XX公司 2024 年年度报告」、独立页码）必须去掉
  5. 溯源：每个块都保留 page_num 与 section_path，否则引用无法核验

已知局限（课上要讲的正是这个）：
  排版型表格（数字与科目名分散在页面上、没有边框）pdfplumber 抽不出来，
  中国平安那类年报会大面积失败。这类页要靠版面解析模型（VLM OCR）兜底。

用法：
  python knowledge/parse.py --corpus data/cetc
  python knowledge/parse.py --corpus data/cetc --limit 1     # 先试一份
"""

import argparse
import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import fitz
import pdfplumber

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

try:
    from PIL import Image
    import pytesseract
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False


@dataclass
class ParsedBlock:
    """一个解析块 = 一段连续内容（文字段落 or 表格）。"""
    block_type: str                    # text | table | title
    content: str
    page_num: int
    section_path: list[str] = field(default_factory=list)
    is_ocr: bool = False
    raw_table: Optional[list] = field(default=None, repr=False)


CHAPTER_PATTERNS = [
    re.compile(r"^第[一二三四五六七八九十百]+[章节]"),
    re.compile(r"^[一二三四五六七八九十]、"),
    re.compile(r"^\d+\.\s"),
]

# 页眉页脚噪声：这些行几乎每页都出现，留着会让「每页都有一段重复文本」，
# 检索时同一句话在 200 多页上都命中，把真正的内容挤下去。
NOISE_PATTERNS = [
    re.compile(r"^.{1,40}年度报告\s*$"),   # 页眉：「XX公司 2024 年年度报告」
    re.compile(r"^\d+\s*$"),               # 独立页码：单独一行只有数字
    re.compile(r"^—\s*\d+\s*—$"),         # 页码的另一种写法：— 38 —
]


def is_noise_line(line: str) -> bool:
    line = line.strip()
    if len(line) < 2:
        return True
    return any(p.match(line) for p in NOISE_PATTERNS)


def is_title_line(line: str, fontsize: float = 0, is_bold: bool = False) -> bool:
    """
    判断一行是不是标题。三个信号，任一命中即可：

      1. **字号 ≥ 14pt**：正文通常 10~12pt，14 以上基本是章节标题；
      2. **加粗且短**：年报里小标题常加粗；但加粗的长句往往是强调而非标题，
         所以加 50 字上限——这个阈值只是经验值，误判的代价见下；
      3. **编号规律**：「第X章」「一、」「1. 」这类固定开头。

    标题判错的后果是**章节路径错**：后面所有块的 section_path 都跟着错，
    引用里的「出自哪一节」就说不准了。所以这里宁可漏判（退化成普通正文），
    也不要错判（把正文行当标题，把 section_path 带偏）。
    """
    if fontsize and fontsize >= 14:
        return True
    if is_bold and len(line.strip()) < 50:
        return True
    return any(p.match(line.strip()) for p in CHAPTER_PATTERNS)


def table_to_markdown(table: list[list]) -> str:
    """
    二维数组 → markdown 表格。

    为什么转 markdown 而不是拍平成「科目 值 科目 值」：
      竖线明确了列边界，同一行的「科目」和「金额」还是绑在一起的，
      模型能看出这是一张表；拍平之后行列关系就没了。

    代价：竖线与分隔行是纯结构开销——实测占表格块字符的 15.9%，
    对语义没有贡献，但换来的是「这张表能被读懂」。
    """
    if not table:
        return ""
    rows = []
    for row in table:
        rows.append([str(cell or "").replace("\n", " ").strip() for cell in row])
    if not rows:
        return ""

    header = rows[0]
    out = ["| " + " | ".join(header) + " |",
           "| " + " | ".join(["---"] * len(header)) + " |"]
    for row in rows[1:]:
        while len(row) < len(header):
            row.append("")
        out.append("| " + " | ".join(row[:len(header)]) + " |")
    return "\n".join(out)


def detect_if_scanned(page: fitz.Page, text: str) -> bool:
    if len(text.strip()) > 50:
        return False
    return len(page.get_images(full=True)) > 0


def ocr_page(page: fitz.Page, dpi: int = 200) -> str:
    if not OCR_AVAILABLE:
        return "[扫描页，OCR 不可用（未安装 pytesseract/tesseract），内容跳过]"
    try:
        mat = fitz.Matrix(dpi / 72, dpi / 72)
        pix = page.get_pixmap(matrix=mat, clip=page.rect)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        return pytesseract.image_to_string(img, lang="chi_sim+eng")
    except Exception as e:
        logger.warning(f"  OCR 失败，跳过此页: {e}")
        return "[扫描页，OCR 失败，内容跳过]"


class AnnualReportParser:
    """年报解析器：pdfplumber 抽表格 + PyMuPDF 抽带字体的文字。"""

    def __init__(self, pdf_path: Path, meta: dict | None = None):
        self.pdf_path = pdf_path
        self.meta = meta or {}
        self.blocks: list[ParsedBlock] = []
        self._section_stack: list[str] = []

    def _update_section(self, title: str) -> None:
        if re.match(r"^第[一二三四五六七八九十]+章", title):
            self._section_stack = [title]
        elif re.match(r"^第[一二三四五六七八九十]+节", title):
            self._section_stack = self._section_stack[:1] + [title]
        elif re.match(r"^[一二三四五六七八九十]、", title):
            self._section_stack = self._section_stack[:2] + [title]
        else:
            self._section_stack = self._section_stack[:3] + [title]

    def parse(self) -> list[ParsedBlock]:
        plumber_doc = pdfplumber.open(self.pdf_path)
        fitz_doc = fitz.open(str(self.pdf_path))

        for page_num in range(len(fitz_doc)):
            fitz_page = fitz_doc[page_num]
            plumb_page = plumber_doc.pages[page_num]

            raw_text = fitz_page.get_text("text")
            if detect_if_scanned(fitz_page, raw_text):
                self.blocks.append(ParsedBlock(
                    block_type="text", content=ocr_page(fitz_page),
                    page_num=page_num + 1,
                    section_path=list(self._section_stack), is_ocr=True,
                ))
                continue

            # 表格
            for table in plumb_page.extract_tables():
                if table:
                    md = table_to_markdown(table)
                    if md:
                        self.blocks.append(ParsedBlock(
                            block_type="table", content=md, page_num=page_num + 1,
                            section_path=list(self._section_stack), raw_table=table,
                        ))

            # 文字
            page_dict = fitz_page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
            para: list[str] = []

            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    line_text = "".join(s.get("text", "") for s in spans).strip()
                    if not line_text or is_noise_line(line_text):
                        continue

                    fontsize = spans[0].get("size", 0) if spans else 0
                    is_bold = any("Bold" in s.get("font", "") for s in spans)

                    if is_title_line(line_text, fontsize, is_bold):
                        if para:
                            self.blocks.append(ParsedBlock(
                                block_type="text", content="\n".join(para),
                                page_num=page_num + 1, section_path=list(self._section_stack),
                            ))
                            para = []
                        self._update_section(line_text)
                        self.blocks.append(ParsedBlock(
                            block_type="title", content=line_text, page_num=page_num + 1,
                            section_path=list(self._section_stack),
                        ))
                    else:
                        para.append(line_text)

            if para:
                self.blocks.append(ParsedBlock(
                    block_type="text", content="\n".join(para),
                    page_num=page_num + 1, section_path=list(self._section_stack),
                ))

        plumber_doc.close()
        fitz_doc.close()
        return self.blocks

    def save(self, out_dir: Path) -> dict:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{self.pdf_path.stem}.json"
        payload = {
            "meta": self.meta,
            "source": self.pdf_path.name,
            "blocks": [asdict(b) for b in self.blocks],
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        tables = [b for b in self.blocks if b.block_type == "table"]
        return {
            "file": self.pdf_path.name,
            "blocks": len(self.blocks),
            "tables": len(tables),
            "pages": max((b.page_num for b in self.blocks), default=0),
            "ocr_blocks": sum(1 for b in self.blocks if b.is_ocr),
            "out": str(out_path),
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="语料目录，内含 raw_pdf/ 与 manifest.json")
    ap.add_argument("--out", default="", help="解析输出目录，默认 <corpus>/parsed/")
    ap.add_argument("--limit", type=int, default=0, help="只解析前 N 份（调试用）")
    ap.add_argument("--force", action="store_true", help="已解析的也重跑")
    args = ap.parse_args()

    corpus = Path(args.corpus)
    raw_dir = corpus / "raw_pdf"
    out_dir = Path(args.out) if args.out else corpus / "parsed"
    manifest_path = corpus / "manifest.json"

    if not raw_dir.exists():
        logger.error(f"找不到 {raw_dir}")
        return 1

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = [{"filename": p.name, "stock_code": "", "year": ""}
                    for p in sorted(raw_dir.glob("*.pdf"))]

    if args.limit:
        manifest = manifest[: args.limit]

    logger.info(f"待解析 {len(manifest)} 份 → {out_dir}")
    stats = []
    for i, item in enumerate(manifest, 1):
        pdf = raw_dir / item["filename"]
        if not pdf.exists():
            logger.warning(f"[{i}/{len(manifest)}] 文件不存在: {pdf.name}")
            continue

        target = out_dir / f"{pdf.stem}.json"
        if target.exists() and not args.force:
            logger.info(f"[{i}/{len(manifest)}] 已解析，跳过: {pdf.name}")
            continue

        logger.info(f"[{i}/{len(manifest)}] 解析 {pdf.name}")
        parser = AnnualReportParser(pdf, meta=item)
        parser.parse()
        st = parser.save(out_dir)
        stats.append(st)
        logger.info(f"    块 {st['blocks']} / 表格 {st['tables']} / 页 {st['pages']}")

    if stats:
        summary = out_dir / "_parse_summary.json"
        summary.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info(f"\n汇总 → {summary}")
        logger.info("%-34s %6s %6s %5s" % ("文件", "块", "表格", "OCR"))
        for s in stats:
            logger.info("%-34s %6d %6d %5d" % (s["file"], s["blocks"], s["tables"], s["ocr_blocks"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""校验课程笔记 .md 的版式质量（表格/引号/粗体/代码块/标题层级）。

用法:
    python validate_notes.py <notes.md> [--strict]

退出码: 0 = 无 error；1 = 有 error（warning 不影响退出码，但 --strict 下也算失败）。

检查项:
    E1 代码块 ``` 未闭合
    E2 表格列数不一致 / 缺少分隔行
    E3 中文引号未成对
    E4 粗体 ** 未成对
    E5 正文残留 ASCII 双引号（应已被规范化为中文引号）
    W1 标题层级跳级（如 ## 直接到 ####）
    W2 某个 ## 章节过长却没有 > **总结**
    W3 文件含 BOM 或 CRLF
"""

import io
import re
import sys

# Windows 控制台默认 GBK，重配为 UTF-8，避免中文报错信息乱码
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

TABLE_SEP = re.compile(r"^\|[\s:|-]+\|?\s*$")
HEADING = re.compile(r"^(#{1,6})\s+\S")


def strip_code(line, in_fence):
    """返回 (非代码段列表, 是否仍在 fence 内)。按反引号切分，偶数下标为正文。"""
    parts = line.split("`")
    return [parts[i] for i in range(0, len(parts), 2)], in_fence


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    path = sys.argv[1]
    strict = "--strict" in sys.argv[2:]

    raw = io.open(path, "rb").read()
    bom = raw.startswith(b"\xef\xbb\xbf")
    crlf = b"\r\n" in raw
    text = raw.decode("utf-8-sig")
    lines = text.split("\n")

    errors, warnings = [], []

    in_fence = False
    in_front = False
    fence_start = 0
    table_block = []  # [(lineno, line)]
    last_heading_level = 0
    chapters = []  # [(start_line, [lines])]
    current = None

    def pipe_count(text):
        """统计单元格分隔竖线，忽略转义 \\| 与行内代码里的竖线。"""
        return len(re.findall(r"(?<!\\)\|", "".join(strip_code(text, False)[0])))

    def flush_table(block):
        if len(block) < 2:
            for ln, _ in block:
                errors.append(f"E2 第 {ln} 行: 表格只有一行，缺少表头/分隔行")
            return
        widths = {ln: pipe_count(ln_text) for ln, ln_text in block}
        if len(set(widths.values())) != 1:
            detail = ", ".join(f"L{ln}={w}" for ln, w in widths.items())
            errors.append(f"E2 第 {block[0][0]} 行起的表格列数不一致（{detail}）")
        if not TABLE_SEP.match(block[1][1].strip()):
            errors.append(f"E2 第 {block[1][0]} 行: 表格第二行不是分隔行（| --- | --- |）")

    for no, line in enumerate(lines, 1):
        stripped = line.strip()

        # YAML frontmatter：不参与正文检查
        if no == 1 and stripped == "---":
            in_front = True
            continue
        if in_front:
            if stripped == "---":
                in_front = False
            continue

        # 代码块开闭
        if stripped.startswith("```"):
            if not in_fence:
                in_fence, fence_start = True, no
            else:
                in_fence = False
            if table_block:
                flush_table(table_block)
                table_block = []
            continue

        if in_fence:
            continue

        # 表格收集
        if stripped.startswith("|"):
            table_block.append((no, line))
        elif table_block:
            flush_table(table_block)
            table_block = []

        body_parts, _ = strip_code(line, in_fence)
        body = "".join(body_parts)

        # E3 中文引号成对
        if body.count("\u201c") != body.count("\u201d"):
            errors.append(f"E3 第 {no} 行: 中文引号不成对（“×{body.count(chr(0x201c))} / ”×{body.count(chr(0x201d))}）")

        # E4 粗体成对
        if body.count("**") % 2 != 0:
            errors.append(f"E4 第 {no} 行: 粗体 ** 不成对")

        # E5 残留 ASCII 引号
        if '"' in body:
            errors.append(f"E5 第 {no} 行: 正文残留 ASCII 双引号 -> {stripped[:60]}")

        # W1 标题层级
        m = HEADING.match(line)
        if m:
            level = len(m.group(1))
            if last_heading_level and level > last_heading_level + 1:
                warnings.append(f"W1 第 {no} 行: 标题层级跳级（H{last_heading_level} -> H{level}）")
            last_heading_level = level

        # 章节切分
        if line.startswith("## "):
            if current is not None:
                chapters.append(current)
            current = [no, [line]]
        elif current is not None:
            current[1].append(line)

    if table_block:
        flush_table(table_block)
    if current is not None:
        chapters.append(current)

    if in_fence:
        errors.append(f"E1 第 {fence_start} 行的代码块未闭合")
    if bom:
        warnings.append("W3 文件带 UTF-8 BOM（应为无 BOM）")
    if crlf:
        warnings.append("W3 文件使用 CRLF 换行（应为 LF）")

    # W2 章节缺总结（纯表格章节，如“概念速查”，不要求总结）
    for start, body in chapters:
        table_ratio = sum(1 for l in body if l.strip().startswith("|")) / max(len(body), 1)
        if len(body) >= 15 and table_ratio < 0.5 and not any(
            l.strip().startswith("> **总结") for l in body
        ):
            warnings.append(f"W2 第 {start} 行章节（{body[0].strip()[:24]}）较长但缺少 > **总结**")

    for msg in errors + warnings:
        print(msg)
    print()
    print(f"file: {path}")
    print(f"lines: {len(lines)}  chars: {len(text)}")
    print(f"errors: {len(errors)}  warnings: {len(warnings)}")

    if errors or (strict and warnings):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

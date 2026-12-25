#!/usr/bin/env python3
"""Read-only first-pass triage for plain-text logs.

Counts explicit level tokens and groups warnings/errors after normalizing
dynamic values. It never evaluates log content and never writes to disk.
Python 3.9+, standard library only.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

LEVEL_RE = re.compile(
    r"(?<![A-Za-z])(TRACE|DEBUG|INFO|NOTICE|WARNING|WARN|ERROR|ERR|FATAL|CRITICAL)(?![A-Za-z])",
    re.IGNORECASE,
)
LEVEL_ALIASES = {"WARNING": "WARN", "ERR": "ERROR", "CRITICAL": "FATAL"}
LEVEL_ORDER = ["TRACE", "DEBUG", "INFO", "NOTICE", "WARN", "ERROR", "FATAL"]
ABNORMAL = {"WARN", "ERROR", "FATAL"}

TIMESTAMP_RE = re.compile(
    r"\b\d{4}[-/]\d{2}[-/]\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d{1,9})?(?:Z|[+-]\d{2}:?\d{2})?\b"
)
UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b")
KEY_VALUE_ID_RE = re.compile(
    r"\b([A-Za-z_][\w.-]*(?:id|uuid|request|trace|span|session|order|job|req))=[^\s,;]+",
    re.IGNORECASE,
)
HEX_TOKEN_RE = re.compile(r"\b(?:0x)?[0-9a-fA-F]{8,}\b")
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
SPACE_RE = re.compile(r"\s+")


def normalize(message: str, width: int) -> str:
    """Replace dynamic values so different occurrences share a signature."""
    text = TIMESTAMP_RE.sub("<ts>", message)
    text = UUID_RE.sub("<uuid>", text)
    text = IP_RE.sub("<ip>", text)
    text = KEY_VALUE_ID_RE.sub(lambda m: m.group(1) + "=<id>", text)
    text = HEX_TOKEN_RE.sub("<hex>", text)
    text = NUMBER_RE.sub("<n>", text)
    text = SPACE_RE.sub(" ", text).strip()
    return text[:width]


def clip(text: str, width: int) -> str:
    text = text.rstrip("\r\n")
    return text if len(text) <= width else text[: width - 1] + "…"


def parse_level(line: str):
    match = LEVEL_RE.search(line)
    if not match:
        return None, None
    level = match.group(1).upper()
    level = LEVEL_ALIASES.get(level, level)
    return level, match.end()


def triage(path: Path, top: int, samples: int, width: int, signature_width: int, max_signatures: int):
    total = blank = unclassified = skipped_signatures = 0
    level_counts = Counter()
    signature_counts = Counter()
    signature_level = {}
    signature_first = {}
    signature_last = {}
    signature_examples = defaultdict(lambda: deque(maxlen=samples))
    first_timestamp = last_timestamp = None
    first_abnormal = []
    last_abnormal = deque(maxlen=samples)

    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        for number, raw in enumerate(handle, 1):
            line = raw.rstrip("\r\n")
            total += 1
            if not line.strip():
                blank += 1
                continue
            stamp = TIMESTAMP_RE.search(line)
            if stamp:
                if first_timestamp is None:
                    first_timestamp = stamp.group(0)
                last_timestamp = stamp.group(0)
            level, end = parse_level(line)
            if level is None:
                unclassified += 1
                continue
            level_counts[level] += 1
            if level not in ABNORMAL:
                continue

            message = line[end:].lstrip(" \t:|-")
            signature = normalize(message, signature_width) or "<空消息>"
            if signature in signature_counts or len(signature_counts) < max_signatures:
                signature_counts[signature] += 1
                signature_level[signature] = level
                signature_first.setdefault(signature, number)
                signature_last[signature] = number
                if len(signature_examples[signature]) < samples:
                    signature_examples[signature].append((number, clip(line, width)))
            else:
                skipped_signatures += 1
            example = (number, clip(line, width), level)
            if len(first_abnormal) < samples:
                first_abnormal.append(example)
            last_abnormal.append(example)

    return {
        "total": total,
        "blank": blank,
        "unclassified": unclassified,
        "skipped_signatures": skipped_signatures,
        "level_counts": level_counts,
        "signature_counts": signature_counts,
        "signature_level": signature_level,
        "signature_first": signature_first,
        "signature_last": signature_last,
        "signature_examples": signature_examples,
        "first_timestamp": first_timestamp,
        "last_timestamp": last_timestamp,
        "first_abnormal": first_abnormal,
        "last_abnormal": list(last_abnormal),
    }


def render(path: Path, result: dict, top: int) -> str:
    out = ["## 日志概览", f"- 文件：{path}"]
    out.append(f"- 总行数：{result['total']}（空行 {result['blank']}；无显式级别 {result['unclassified']}）")
    if result["first_timestamp"]:
        out.append(f"- 首末时间戳（按文件出现顺序）：{result['first_timestamp']} → {result['last_timestamp']}")
    else:
        out.append("- 未识别到常见格式的时间戳；不能据此确定时间范围。")
    counts = result["level_counts"]
    ordered = [name for name in LEVEL_ORDER if counts[name]]
    if ordered:
        out.append("- 级别计数（启发式）：" + "，".join(f"{name}={counts[name]}" for name in ordered))
    else:
        out.append("- 未识别到显式级别词；请人工阅读，不要把这当作“没有错误”。")
    abnormal_total = sum(counts[name] for name in ABNORMAL)
    out.append(f"- 告警/错误行：{abnormal_total}；归并后的签名数：{len(result['signature_counts'])}")
    if result["skipped_signatures"]:
        out.append(f"- 注意：唯一签名超过上限，另有 {result['skipped_signatures']} 条异常未参与归并。")

    if result["signature_counts"]:
        out.extend(["", f"## 高频告警/错误签名（Top {min(top, len(result['signature_counts']))}）"])
        ranked = sorted(
            result["signature_counts"].items(),
            key=lambda item: (-item[1], result["signature_first"][item[0]]),
        )[:top]
        for index, (signature, count) in enumerate(ranked, 1):
            level = result["signature_level"][signature]
            out.append(
                f"{index}. [{level}] ×{count}，行 {result['signature_first'][signature]}–{result['signature_last'][signature]}"
            )
            out.append(f"   归一化：{signature}")
            for number, text in result["signature_examples"][signature]:
                out.append(f"   L{number}: {text}")
        out.extend(["", "## 首尾异常样例（按文件顺序）"])
        for number, text, level in result["first_abnormal"]:
            out.append(f"- 首 L{number} [{level}]: {text}")
        first_numbers = {item[0] for item in result["first_abnormal"]}
        for number, text, level in result["last_abnormal"]:
            if number not in first_numbers:
                out.append(f"- 末 L{number} [{level}]: {text}")

    out.extend(
        [
            "",
            "---",
            "说明：级别由行内首个级别词启发式识别，无级别前缀的堆栈、续行和多行消息可能未计入；",
            "签名为归一化文本，仅用于分组，不是原文。请回读带行号的原文后再下结论。",
        ]
    )
    return "\n".join(out)


def main(argv=None) -> int:
    # Windows pipes may default to a legacy code page; keep captured output UTF-8.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="只读日志分诊：计数、时间范围、异常签名分组。")
    parser.add_argument("path", type=Path, help="UTF-8 或 UTF-8 BOM 日志文件；其他编码按替换字符处理")
    parser.add_argument("--top", type=int, default=8, help="输出多少个高频异常签名（1–50，默认 8）")
    parser.add_argument("--samples", type=int, default=2, help="每个签名输出多少条原文样例（1–5，默认 2）")
    parser.add_argument("--width", type=int, default=240, help="原文样例最大显示宽度（80–500，默认 240）")
    parser.add_argument("--signature-width", type=int, default=180, help="归一化签名最大长度（60–400，默认 180）")
    parser.add_argument("--max-signatures", type=int, default=5000, help="最多跟踪多少个唯一签名（默认 5000）")
    args = parser.parse_args(argv)

    if not (1 <= args.top <= 50 and 1 <= args.samples <= 5):
        parser.error("--top 必须在 1–50，--samples 必须在 1–5")
    if not (80 <= args.width <= 500 and 60 <= args.signature_width <= 400):
        parser.error("--width 必须在 80–500，--signature-width 必须在 60–400")
    if not args.path.is_file():
        parser.error(f"不是可读文件：{args.path}")
    try:
        args.max_signatures = max(1, args.max_signatures)
        result = triage(args.path, args.top, args.samples, args.width, args.signature_width, args.max_signatures)
    except OSError as exc:
        print(f"无法读取 {args.path}：{exc}", file=sys.stderr)
        return 1
    print(render(args.path, result, args.top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

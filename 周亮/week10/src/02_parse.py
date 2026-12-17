"""
02_parse.py — 统一解析入口。

遍历 data/raw/，按目录名（source_type）分发到对应 parser，
输出 data/parsed/{type}.jsonl，并打印每类的统计。

验收标准（不达标就别往下走）：
  - 每类解析出非空 text
  - 打印每类的文档数 / 平均字符数 / 空文档数 / 解析耗时
  - 自造数据算还原率；PDF 算缺表率；数字修复留对照
  - 任何一类有空文档，退出码非 0

用法：
  python src/02_parse.py              # 解析全部
  python src/02_parse.py --only pdf_digital
  python src/02_parse.py --force      # 已存在也重跑
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC.parent))

import config  # noqa: E402
import parsers  # noqa: F401,E402 —— 触发全部 @register
from parsers import base  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="统一解析 9 类原始数据")
    ap.add_argument("--only", help="只解析某个 source_type")
    ap.add_argument("--force", action="store_true", help="已存在也重跑")
    args = ap.parse_args()

    files = list(base.walk_raw(config.RAW))
    if args.only:
        files = [f for f in files if base.get_parser(f).source_type == args.only]
    if not files:
        print("没有找到可解析的文件。先跑 01_fetch.py。")
        sys.exit(1)

    by_type: dict[str, list] = defaultdict(list)
    for f in files:
        by_type[base.get_parser(f).source_type].append(f)

    all_stats: dict[str, dict] = {}
    total_docs = 0
    problems: list[str] = []

    for st in sorted(by_type):
        t0 = time.time()
        out_path = config.PARSED / f"{st}.jsonl"
        if out_path.exists() and not args.force:
            existing = base.load_jsonl(out_path)
            print(f"[SKIP] {st:14s} 已存在 {len(existing)} 块 → {out_path.name}")
            all_stats[st] = {
                "docs": len(existing), "files": len(by_type[st]), "skipped": True,
                "avg_chars": round(sum(len(d.text) for d in existing) / max(1, len(existing)), 1),
                "empty": sum(1 for d in existing if not d.text.strip()), "seconds": 0,
            }
            total_docs += len(existing)
            continue

        docs = []
        per_file_reports = []
        for f in by_type[st]:
            parser = base.get_parser(f)
            parsed = base.parse_file(f)
            docs.extend(parsed)
            per_file_reports.append({
                "file": f.name,
                **parser.report(parsed),
            })

        n = base.dump_jsonl(docs, out_path)
        total_docs += n

        empty = sum(1 for d in docs if not d.text.strip())
        avg = round(sum(len(d.text) for d in docs) / max(1, len(docs)), 1)
        elapsed = time.time() - t0
        stat = {
            "docs": n,
            "files": len(by_type[st]),
            "avg_chars": avg,
            "empty": empty,
            "seconds": round(elapsed, 1),
            "per_file": per_file_reports,
        }
        all_stats[st] = stat

        # 汇总每类特有的诊断信息
        diag = []
        if st == "pdf_digital":
            p = base.get_parser(by_type[st][0])
            r = p.report([])
            # report 依赖实例状态，重新解析第一份拿诊断
            r = p.report(base.parse_file(by_type[st][0]))
            diag.append(f"缺表率={r.get('missing_table_rate')}")
            diag.append(f"表格块={r.get('table_blocks')}")
            diag.append(f"数字修复={r.get('number_fixes')}")
        elif st == "json":
            diag.append(f"带cve_id={sum(1 for d in docs if d.meta.get('cve_id'))}")
        elif st == "docx":
            diag.append("六坑已处理（页眉/页脚/TOC/分栏/文本框/横纵合并）")
        elif st == "html":
            nav = sum(pr.get("nav_removed", 0) for pr in per_file_reports)
            diag.append(f"删除nav节点={nav}")
        elif st == "xlsx":
            diag.append(f"markdown块={sum(1 for d in docs if d.meta.get('serialization')=='markdown')}")
            diag.append(f"行式块={sum(1 for d in docs if d.meta.get('serialization')=='row_text')}")

        print(f"[OK]   {st:14s} {len(by_type[st]):2d}份 → {n:5d}块 "
              f"均长{avg:7.1f} 空{empty:2d} {elapsed:5.1f}s {' '.join(diag)}")

        if empty:
            problems.append(f"{st}: {empty} 个空文档")

    # 写统计报告。注意：--only 时磁盘上还有其他类型的 jsonl，
    # 报告要汇总磁盘全量，否则 --only xlsx 会把总数写成只有 xlsx。
    for p in sorted(config.PARSED.glob("*.jsonl")):
        st = p.stem
        if st not in all_stats:
            existing = base.load_jsonl(p)
            all_stats[st] = {
                "docs": len(existing), "skipped": True,
                "avg_chars": round(sum(len(d.text) for d in existing) / max(1, len(existing)), 1),
                "empty": sum(1 for d in existing if not d.text.strip()),
            }
    disk_total = sum(s["docs"] for s in all_stats.values())

    report_path = config.PARSED / "_parse_summary.json"
    report_path.write_text(
        json.dumps({"total_docs": disk_total, "by_type": all_stats}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\n[SUMMARY] 磁盘全量 {disk_total} 个 Document → {config.PARSED}/")
    print(f"[SUMMARY] 统计报告 → {report_path}")
    if problems:
        print("[FAIL] 存在问题：" + "; ".join(problems))
        sys.exit(1)


if __name__ == "__main__":
    main()

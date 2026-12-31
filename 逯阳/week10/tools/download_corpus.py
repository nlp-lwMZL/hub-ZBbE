"""
按股票代码批量下载年报，并写出 manifest。

与 rag_annual_report 里那份下载脚本的区别：
  那份按「公司简称 + 年份」关键词搜索，只适合名字很有辨识度的公司；
  这份走 topSearch 拿 orgId 再精确查询。原因很实际——巨潮的全文检索如果不带
  stock 过滤，会返回一堆不相关的公司（实测拿 600036 去搜，下到了「艾艾精工」的年报）。

用法：
  python tools/download_corpus.py --codes 002415 688475 002368 600562 600990 \
      --years 2023 2024 2025 --out data/cetc
"""

import argparse
import json
import time
from pathlib import Path

import requests

CNINFO_QUERY = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
CNINFO_TOPSEARCH = "http://www.cninfo.com.cn/new/information/topSearch/query"
CNINFO_BASE = "http://static.cninfo.com.cn/"

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"),
    "Referer": "http://www.cninfo.com.cn/",
    "Content-Type": "application/x-www-form-urlencoded",
}


def plate_of(code: str) -> tuple[str, str]:
    """6 开头是上交所，0/3 开头深交所，8/4 开头北交所。"""
    if code.startswith("6"):
        return "sh", "sse"
    if code.startswith(("4", "8")):
        return "bj", "bjzr"
    return "sz", "szse"


def resolve_org(code: str) -> tuple[str, str] | None:
    """代码 → (orgId, 公司简称)。查询必须带这个 orgId，否则会串到别家。"""
    for attempt in range(3):
        try:
            r = requests.post(CNINFO_TOPSEARCH, data={"keyWord": code, "maxNum": 10},
                              headers=HEADERS, timeout=20)
            for it in r.json() or []:
                if it.get("code") == code:
                    return it.get("orgId"), it.get("zwjc") or code
        except Exception as e:
            print(f"  {code} orgId 解析第 {attempt + 1} 次失败: {e}")
            time.sleep(1 + attempt)
    return None


def find_report(code: str, org_id: str, year: str) -> dict | None:
    plate, column = plate_of(code)
    payload = {
        "stock": f"{code},{org_id}",
        "tabName": "fulltext", "pageSize": 30, "pageNum": 1,
        "column": column, "category": "category_ndbg_szsh", "plate": plate,
        # 年报在次年 1-12 月披露，给宽一点，避免 12 月补发的漏掉
        "seDate": f"{int(year) + 1}-01-01~{int(year) + 1}-12-31",
        "isHLtitle": "true",
    }
    try:
        r = requests.post(CNINFO_QUERY, data=payload, headers=HEADERS, timeout=20)
        items = r.json().get("announcements") or []
    except Exception as e:
        print(f"  {code} {year} 查询失败: {e}")
        return None

    for it in items:
        title = it.get("announcementTitle", "")
        if ("年度报告" in title and "摘要" not in title and "英文" not in title
                and it.get("adjunctUrl", "").upper().endswith(".PDF")
                and it.get("secCode") == code          # 双保险，防标题撞车
                and year in title):
            return it
    return None


def download(url: str, path: Path) -> bool:
    if path.exists() and path.stat().st_size > 0:
        return True
    for attempt in range(3):
        try:
            r = requests.get(url, headers=HEADERS, timeout=180, stream=True)
            r.raise_for_status()
            with open(path, "wb") as f:
                for chunk in r.iter_content(65536):
                    f.write(chunk)
            return path.stat().st_size > 0
        except Exception as e:
            print(f"  下载第 {attempt + 1} 次失败: {e}")
            time.sleep(2 ** attempt)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", nargs="+", required=True)
    ap.add_argument("--years", nargs="+", required=True)
    ap.add_argument("--out", required=True, help="语料目录，PDF 放 <out>/raw_pdf/，manifest 放 <out>/manifest.json")
    ap.add_argument("--sleep", type=float, default=1.5)
    args = ap.parse_args()

    out = Path(args.out)
    raw = out / "raw_pdf"
    raw.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"

    manifest = []
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    index = {(x["stock_code"], x["year"]): x for x in manifest}

    for code in args.codes:
        resolved = resolve_org(code)
        if not resolved:
            print(f"{code}: 拿不到 orgId，跳过")
            continue
        org_id, name = resolved
        print(f"\n=== {name}（{code}）===")

        for year in args.years:
            if (code, year) in index:
                print(f"  {year}: 已在 manifest 中，跳过")
                continue

            item = find_report(code, org_id, year)
            if not item:
                print(f"  {year}: 未找到年报")
                continue

            title = item["announcementTitle"].replace("<em>", "").replace("</em>", "")
            filename = f"{code}_{year}_{name}.pdf"
            path = raw / filename
            if download(CNINFO_BASE + item["adjunctUrl"], path):
                index[(code, year)] = {
                    "stock_code": code, "company_name": name, "year": year,
                    "title": title, "filename": filename,
                    "source_url": CNINFO_BASE + item["adjunctUrl"],
                    "announce_id": item.get("announcementId"),
                }
                print(f"  {year}: {filename}  ({path.stat().st_size // 1024} KB)  {title[:30]}")
            else:
                print(f"  {year}: 下载失败")
            time.sleep(args.sleep)

    merged = sorted(index.values(), key=lambda x: (x["stock_code"], x["year"]))
    manifest_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n完成：manifest {len(merged)} 条 → {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
年报下载脚本：从巨潮资讯网批量下载上市公司年报，用于构建「八斗投研工作台」的语料面板。

为什么单独一份而不复用 rag_annual_report 里的同名脚本：
  那一份服务的是另一套已交付的语料（5 家 × 3 年 = 15 份），它的 manifest 与向量索引
  已经被结果引用过；Agent 这条线要用 5 家 × 5 年 = 25 份，若就地扩语料会让旧结果对不上。
  因此这里独立一份，输出到本项目自己的 data/raw_pdf/，两份互不干扰。

设计要点：
  1. 年份、输出目录、manifest 路径全部可传参，不再硬编码；
  2. manifest 采用「按 (股票代码, 年份) 合并」而不是全量覆盖——否则每补一批年份就会把
     已有的记录冲掉（原脚本的坑）；
  3. 已存在的 PDF 直接跳过，所以重复运行是幂等的、只补缺的那几份。

巨潮资讯网是中国证监会指定的上市公司信息披露平台，年报为公开信息，下载合法合规。

使用方式：
  python download_reports.py                       # 默认下载 2021-2025 五年
  python download_reports.py --years 2024 2025     # 只补这两年
"""

import argparse
import json
import logging
import random
import time
from pathlib import Path

import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "raw_pdf"
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "manifest.json"

# 股票代码、所属板块、公司简称
TARGET_STOCKS = [
    ("600519", "sh", "贵州茅台"),   # 上交所主板
    ("000858", "sz", "五粮液"),     # 深交所主板
    ("601318", "sh", "中国平安"),   # 上交所主板
    ("300750", "sz", "宁德时代"),   # 创业板
    ("002415", "sz", "海康威视"),   # 深交所中小板
]

DEFAULT_YEARS = ["2021", "2022", "2023", "2024", "2025"]

CNINFO_QUERY_URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
CNINFO_BASE_URL = "http://static.cninfo.com.cn/"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Referer": "http://www.cninfo.com.cn/",
    "Content-Type": "application/x-www-form-urlencoded",
}


def _do_query(payload: dict) -> list[dict]:
    try:
        resp = requests.post(CNINFO_QUERY_URL, data=payload, headers=HEADERS, timeout=20)
        resp.raise_for_status()
        return resp.json().get("announcements") or []
    except Exception as e:
        logger.debug(f"请求失败: {e}")
        return []


def query_annual_reports(stock_code: str, plate: str, company_name: str, year: str) -> list[dict]:
    """
    搜索年报。两条策略互补：
      策略1：公司名 + 年份作关键词（标题里带公司名的公司，如贵州茅台）
      策略2：公司名每字间加空格（巨潮对部分深市股票登记为「五 粮 液」这种带空格的名字）
    年报的披露时间在次年 1-6 月，所以按 year+1 的上半年去筛。
    """
    pub_year = str(int(year) + 1)
    plate_col = "sse" if plate == "sh" else "szse"

    base_payload = {
        "stock": "",
        "tabName": "fulltext",
        "pageSize": 30,
        "pageNum": 1,
        "column": plate_col,
        "category": "category_ndbg_szsh",
        "plate": plate,
        "seDate": f"{pub_year}-01-01~{pub_year}-06-30",
        "secid": "",
        "sortName": "",
        "sortType": "",
        "isHLtitle": True,
    }

    p1 = {**base_payload, "searchkey": f"{company_name}{year}年年度报告"}
    results = _do_query(p1)
    if results:
        return results

    spaced_name = " ".join(list(company_name))
    p2 = {**base_payload, "searchkey": spaced_name}
    results2 = _do_query(p2)
    filtered2 = [
        r for r in results2
        if "年度报告" in r.get("announcementTitle", "")
        and "摘要" not in r.get("announcementTitle", "")
        and "英文" not in r.get("announcementTitle", "")
        and year in r.get("announcementTitle", "")
    ]
    return filtered2 or []


def download_pdf(pdf_url: str, save_path: Path) -> bool:
    """下载单个 PDF。已存在即跳过，所以重复运行只补缺的部分。"""
    if save_path.exists() and save_path.stat().st_size > 0:
        logger.info(f"已存在，跳过: {save_path.name}")
        return True

    for attempt in range(3):
        try:
            resp = requests.get(pdf_url, headers=HEADERS, timeout=120, stream=True)
            resp.raise_for_status()
            with open(save_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    f.write(chunk)
            size_kb = save_path.stat().st_size // 1024
            logger.info(f"下载成功: {save_path.name}  ({size_kb} KB)")
            return True
        except Exception as e:
            logger.warning(f"第{attempt + 1}次失败: {e}")
            if attempt < 2:
                time.sleep(2 ** attempt)

    logger.error(f"下载失败: {pdf_url}")
    return False


def sanitize(name: str) -> str:
    for ch in r'\/:*?"<>|':
        name = name.replace(ch, "_")
    return name.strip()


def load_manifest(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"manifest 读取失败，按空处理: {e}")
        return []


def main():
    parser = argparse.ArgumentParser(description="批量下载上市公司年报 PDF")
    parser.add_argument("--years", nargs="+", default=DEFAULT_YEARS,
                        help="要下载的年度，如 --years 2024 2025")
    parser.add_argument("--out_dir", default=str(DEFAULT_OUT_DIR), help="PDF 输出目录")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="manifest 路径")
    parser.add_argument("--sleep_min", type=float, default=1.5, help="每次请求最小间隔秒数")
    parser.add_argument("--sleep_max", type=float, default=3.0, help="每次请求最大间隔秒数")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    # 合并而非覆盖：保留已有年份的记录，新下载的按 (股票代码, 年份) upsert
    manifest = load_manifest(manifest_path)
    index = {(x["stock_code"], x["year"]): x for x in manifest}
    logger.info(f"已有 manifest 记录 {len(manifest)} 条；本次目标年份 {args.years}")

    added = 0
    for stock_code, plate, company_name in TARGET_STOCKS:
        for year in args.years:
            key = (stock_code, year)
            if key in index:
                logger.info(f"── {company_name}({stock_code}) {year} ── 已在 manifest 中，跳过")
                continue

            logger.info(f"── {company_name}({stock_code}) {year}年报 ──")
            reports = query_annual_reports(stock_code, plate, company_name, year)

            candidates = [
                r for r in reports
                if "年度报告" in r.get("announcementTitle", "")
                and "摘要" not in r.get("announcementTitle", "")
                and "英文" not in r.get("announcementTitle", "")
                and r.get("adjunctUrl", "").upper().endswith(".PDF")
            ]

            if not candidates:
                logger.warning("  未找到匹配年报，跳过")
                for r in reports[:3]:
                    logger.debug(f"    候选: {r.get('announcementTitle')} | {r.get('adjunctUrl', '')[:50]}")
                continue

            report = candidates[0]
            title = report["announcementTitle"]
            pdf_url = CNINFO_BASE_URL + report["adjunctUrl"]
            filename = sanitize(f"{stock_code}_{year}_{company_name}_{title}.pdf")
            save_path = out_dir / filename

            if download_pdf(pdf_url, save_path):
                index[key] = {
                    "stock_code": stock_code,
                    "plate": plate,
                    "company_name": company_name,
                    "year": year,
                    "title": title,
                    "filename": filename,
                    "source_url": pdf_url,
                    "announce_id": report.get("announcementId"),
                }
                added += 1

            time.sleep(random.uniform(args.sleep_min, args.sleep_max))

    merged = sorted(index.values(), key=lambda x: (x["stock_code"], x["year"]))
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    logger.info(f"\n完成！本次新增 {added} 份，manifest 共 {len(merged)} 条")
    for item in merged:
        logger.info(f"  {item['company_name']} {item['year']}: {item['filename']}")


if __name__ == "__main__":
    main()

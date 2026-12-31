"""
01_fetch.py — 获取 9 类原始数据（7 种格式）。

设计原则：
  1. 幂等：已存在且非空的产物默认跳过，重跑不会重复下载；--force 才覆盖。
  2. 限速：arXiv 1 请求/3 秒，NVD 无 key 5 次/30 秒。踩限速会被封 IP。
  3. 来源可追溯：每份产物在 data/raw/_manifest.json 留 URL / 许可 / 获取日期。
  4. 失败可诊断：单个源失败不中断其他源，最后统一打印失败清单。

用法：
  python src/01_fetch.py              # 下载所有缺失的
  python src/01_fetch.py --only json  # 只下载某一类
  python src/01_fetch.py --force      # 强制重下（用于刷新时效性数据）
  python src/01_fetch.py --dry-run    # 只打印计划，不实际下载
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import time
import zipfile
from datetime import date
from pathlib import Path

import requests

# config.py 在项目根目录，脚本在 src/，所以要往上找一级
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
import config  # noqa: E402

TODAY = date.today().isoformat()
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/120 Safari/537.36"

MANIFEST_PATH = config.RAW / "_manifest.json"
manifest: dict[str, dict] = {}

if MANIFEST_PATH.exists():
    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        manifest = {}


def log(kind: str, msg: str) -> None:
    print(f"[{kind}] {msg}", flush=True)


def record(relpath: Path, *, url: str, license_: str, note: str = "") -> None:
    """登记产物来源。relpath 是相对 data/raw/ 的路径。"""
    manifest[str(relpath)] = {
        "url": url,
        "license": license_,
        "fetched_at": TODAY,
        "note": note,
    }


def save_bytes(dest: Path, data: bytes, *, url: str, license_: str, note: str = "", force: bool = False) -> bool:
    if dest.exists() and dest.stat().st_size > 0 and not force:
        log("SKIP", f"{dest.relative_to(config.ROOT)} ({dest.stat().st_size:,} B)")
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    record(dest.relative_to(config.RAW), url=url, license_=license_, note=note)
    log("OK", f"{dest.relative_to(config.ROOT)} ({len(data):,} B)")
    return True


def http_get(url: str, *, timeout: int = 60, retries: int = 3) -> bytes:
    last = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, timeout=timeout, headers={"User-Agent": UA})
            r.raise_for_status()
            return r.content
        except Exception as e:  # noqa: BLE001 — 网络错误类型太多，统一重试
            last = e
            log("RETRY", f"{attempt}/{retries} {url} — {type(e).__name__}: {e}")
            if attempt < retries:
                time.sleep(2 * attempt)
    raise RuntimeError(f"下载失败：{url} — {last}")


def write_manifest() -> None:
    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    log("DONE", f"来源清单已写入 {MANIFEST_PATH.relative_to(config.ROOT)}（{len(manifest)} 条）")


# ---------------------------------------------------------------- 各类数据

def fetch_pdf_digital(force: bool) -> None:
    """NIST SP 800 系列：数字版 PDF，带 TOC / 页眉页脚 / 大量表格。公有领域。"""
    docs = [
        ("NISTspecialpublication800-115.pdf", "https://nvlpubs.nist.gov/NISTpubs/Legacy/SP/NISTspecialpublication800-115.pdf"),
        ("nist.sp.800-53r5.pdf", "https://nvlpubs.nist.gov/NISTpubs/SpecialPublications/NIST.SP.800-53r5.pdf"),
        ("nist.sp.800-61r2.pdf", "https://nvlpubs.nist.gov/NISTpubs/SpecialPublications/NIST.SP.800-61r2.pdf"),
    ]
    for name, url in docs:
        data = http_get(url)
        save_bytes(
            config.RAW / "pdf_digital" / name, data,
            url=url, license_="U.S. Government work / public domain",
            note="数字版 PDF：目录、页眉页脚、财务式表格，用于表格独立成块与缺表体检",
            force=force,
        )


def fetch_pdf_twocol(force: bool) -> None:
    """arXiv cs.CR 双栏论文。限速 1 请求 / 3 秒。PDF 不随仓库再分发。"""
    api = "https://export.arxiv.org/api/query?search_query=cat:cs.CR&start=0&max_results=5&sortBy=submittedDate&sortOrder=descending"
    xml = http_get(api).decode("utf-8", errors="replace")
    entries = re.findall(r"<entry>(.*?)</entry>", xml, re.S)
    if not entries:
        raise RuntimeError("arXiv API 没有返回 entry")

    saved = 0
    for entry in entries:
        if saved >= 3:  # 只取 3 份，控制体积
            break
        # arXiv Atom 里 PDF link 的典型形式：
        #   <link href="https://arxiv.org/pdf/2612.19030v1" rel="related" type="application/pdf" title="pdf"/>
        # 注意 title 在 href 之后，正则不能把顺序写死成 title 在前。
        pdf_url = ""
        for link in re.findall(r"<link\b[^>]*/?>", entry):
            if 'title="pdf"' not in link and "type=\"application/pdf\"" not in link:
                continue
            m = re.search(r'href="([^"]+)"', link)
            if m:
                pdf_url = m.group(1).replace("&amp;", "&")
                break
        if not pdf_url:
            continue
        id_m = re.search(r"<id>(?:https?://)?arxiv\.org/abs/([^<]+)</id>", entry)
        slug = re.sub(r"[^a-zA-Z0-9]+", "_", id_m.group(1)).strip("_") if id_m else f"paper{saved}"
        dest = config.RAW / "pdf_twocol" / f"{slug}.pdf"
        if dest.exists() and dest.stat().st_size > 0 and not force:
            log("SKIP", str(dest.relative_to(config.ROOT)))
            saved += 1
            time.sleep(3)
            continue
        data = http_get(pdf_url)
        save_bytes(
            dest, data, url=pdf_url,
            license_="arXiv non-exclusive license — local use only, do NOT redistribute PDF",
            note="双栏 PDF：用于分栏检测 + 栏内 y 排序；README 只回链，PDF 不入库",
            force=force,
        )
        saved += 1
        time.sleep(3)  # arXiv 礼貌限速

    if saved < 3:
        raise RuntimeError(f"arXiv 只取到 {saved}/3 篇")


def fetch_docx(force: bool) -> None:
    """自造 Word：python-docx 程序化埋五个坑。合成数据，README 必须标明。"""
    from docx import Document
    from docx.enum.section import WD_SECTION
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt
    from docx.oxml.ns import qn

    # 正文素材（合成，非真实资产）
    bodies = [
        ("SQL 注入应急响应报告", [
            "2026 年 3 月，某 Web 应用登录接口被发现存在 SQL 注入漏洞。",
            "攻击者通过构造特殊的用户名字段绕过了身份校验。",
            "处置措施：立即下线受影响接口，参数化重写查询逻辑，并对数据库账号降权。",
            "复测结果：使用同一批 PoC  payload 验证，无法再绕过校验。",
        ]),
        ("Log4j 漏洞验证记录", [
            "2021 年 12 月，日志组件被发现存在远程代码执行漏洞 CVE-2021-44228。",
            "验证环境为内网隔离靶机，未对外部系统发起请求。",
            "影响范围：所有使用 2.0-beta9 至 2.14.1 版本的服务。",
            "修复方案：升级至 2.15.0 以上，或在配置中关闭 JNDI 查找。",
        ]),
        ("越权访问问题复盘", [
            "某后台接口未校验资源归属，导致普通用户可以查看他人订单。",
            "根因是服务端只依赖前端传入的用户 ID，未做会话绑定校验。",
            "修复：所有资源查询强制从会话中取用户身份，忽略请求参数中的用户 ID。",
            "经验：任何来自客户端的身份标识都不可信。",
        ]),
        ("文件上传漏洞处置", [
            "上传接口只校验了 Content-Type，攻击者伪造类型上传了脚本文件。",
            "临时措施：在网关层拦截 .jsp / .php 扩展名的请求。",
            "根本修复：服务端白名单校验扩展名、重命名文件、存储在非 Web 根目录。",
            "后续：增加文件内容魔数检测，拒绝图片头与脚本体混合的文件。",
        ]),
        ("SSRF 漏洞验证流程", [
            "图片抓取功能允许用户提交任意 URL，存在服务端请求伪造风险。",
            "验证步骤：提交内网地址，观察服务端是否返回响应内容。",
            "修复措施：维护域名白名单、禁止私有网段、限制重定向次数。",
            "复测：提交 127.0.0.1 与 169.254.169.254 均被拒绝。",
        ]),
    ]

    for idx, (title, paras) in enumerate(bodies, start=1):
        dest = config.RAW / "docx" / f"synthetic_report_{idx:02d}.docx"
        if dest.exists() and dest.stat().st_size > 0 and not force:
            log("SKIP", str(dest.relative_to(config.ROOT)))
            continue

        doc = Document()
        sec = doc.sections[0]
        # 坑 1：页眉页脚（doc.paragraphs 读不到）
        sec.header.paragraphs[0].text = f"安全运营部 · {title} · 内部资料"
        sec.footer.paragraphs[0].text = "合成数据 — 非真实资产"
        # 坑 2：目录域（TOC field）
        toc_p = doc.add_paragraph()
        run = toc_p.add_run()
        fld_begin = run._r.makeelement(qn("w:fldChar"), {qn("w:fldCharType"): "begin"})
        instr = run._r.makeelement(qn("w:instrText"), {qn("xml:space"): "preserve"})
        instr.text = " TOC \\o \"1-2\" \\h \\z \\u "
        fld_end = run._r.makeelement(qn("w:fldChar"), {qn("w:fldCharType"): "end"})
        run._r.extend([fld_begin, instr, fld_end])

        doc.add_heading(title, level=1)
        doc.add_heading("一、事件概述", level=2)
        doc.add_paragraph(paras[0])
        doc.add_paragraph(paras[1])

        # 坑 3：合并单元格表格
        doc.add_heading("二、处置措施", level=2)
        table = doc.add_table(rows=3, cols=3)
        table.style = "Table Grid"
        table.cell(0, 0).text = "阶段"
        table.cell(0, 1).text = "动作"
        table.cell(0, 2).text = "负责人"
        # 纵向合并（vMerge）
        table.cell(1, 0).merge(table.cell(2, 0)).text = "应急阶段"
        table.cell(1, 1).text = "下线受影响接口"
        table.cell(1, 2).text = "安全组"
        table.cell(2, 1).text = "代码修复"
        table.cell(2, 2).text = "研发组"
        # 横向合并（gridSpan）——面试最常考的一种，row.cells 会重复返回同一个值
        row3 = table.add_row()
        row3.cells[0].text = "复测"
        row3.cells[1].merge(row3.cells[2]).text = "PoC 验证通过，无法再绕过"

        # 坑 4：分栏（sectPr/cols）
        new_sec = doc.add_section(WD_SECTION.CONTINUOUS)
        cols = new_sec._sectPr.find(qn("w:cols"))
        if cols is None:
            cols = new_sec._sectPr.makeelement(qn("w:cols"), {})
            new_sec._sectPr.append(cols)
        cols.set(qn("w:num"), "2")
        doc.add_heading("三、复测结果", level=2)
        doc.add_paragraph(paras[3])

        # 坑 5：文本框（w:txbxContent）
        doc.add_heading("四、经验总结", level=2)
        p = doc.add_paragraph()
        r = p.add_run()
        txbx = r._r.makeelement(qn("w:txbxContent"), {})
        inner_p = txbx.makeelement(qn("w:p"), {})
        inner_r = inner_p.makeelement(qn("w:r"), {})
        inner_t = inner_r.makeelement(qn("w:t"), {})
        inner_t.text = "【文本框内容】任何来自客户端的身份标识都不可信。"
        inner_r.append(inner_t)
        inner_p.append(inner_r)
        txbx.append(inner_p)
        r._r.append(txbx)

        p2 = doc.add_paragraph(paras[2] if len(paras) > 3 else paras[-1])
        p2.alignment = WD_ALIGN_PARAGRAPH.LEFT
        for run in p2.runs:
            run.font.size = Pt(10.5)

        dest.parent.mkdir(parents=True, exist_ok=True)
        doc.save(dest)
        record(
            dest.relative_to(config.RAW), url="synthetic://python-docx",
            license_="合成数据，非真实资产",
            note="自造 docx：埋页眉页脚 / TOC 域 / 合并单元格 / 分栏 / 文本框五个坑；已知原文可算还原率",
        )
        log("OK", f"{dest.relative_to(config.ROOT)}（自造，5 个坑）")


def fetch_xlsx(force: bool) -> None:
    """MITRE ATT&CK v20.1 官方 Excel。免版税，但必须署名。"""
    base = "https://attack.mitre.org/docs/attack-excel-files/v20.1/enterprise-attack/"
    files = [
        "enterprise-attack-v20.1.xlsx",
        "enterprise-attack-v20.1-techniques.xlsx",
        "enterprise-attack-v20.1-groups.xlsx",
        "enterprise-attack-v20.1-software.xlsx",
        "enterprise-attack-v20.1-mitigations.xlsx",
        "enterprise-attack-v20.1-relationships.xlsx",
    ]
    attribution = (
        "© 2026 The MITRE Corporation. This work is reproduced and distributed "
        "with the permission of The MITRE Corporation."
    )
    for name in files:
        url = base + name
        data = http_get(url)
        save_bytes(
            config.RAW / "xlsx" / name, data, url=url,
            license_="MITRE ATT&CK — royalty-free with attribution",
            note="Excel：合并单元格 / 表头识别；" + attribution,
            force=force,
        )


def fetch_html(force: bool) -> None:
    """OWASP Cheat Sheet 离线站 bundle.zip，天然带导航噪声。CC BY-SA 4.0。"""
    url = "https://cheatsheetseries.owasp.org/bundle.zip"
    data = http_get(url, timeout=120)
    dest = config.RAW / "html" / "bundle.zip"
    saved = save_bytes(
        dest, data, url=url, license_="CC BY-SA 4.0",
        note="OWASP 离线站：nav/aside/footer 噪声剥离；只取 5 篇，zip 原件保留",
        force=force,
    )
    # 解压并挑 5 篇 Web 漏洞相关的 HTML。
    # 用「精确 zip 条目名」而不是模糊包含：之前用模糊匹配时，
    # Authentication 同时命中两篇，把 5 个名额占满，SQL Injection 被挤掉。
    wanted_entries = [
        "site/cheatsheets/SQL_Injection_Prevention_Cheat_Sheet.html",
        "site/cheatsheets/Cross_Site_Scripting_Prevention_Cheat_Sheet.html",
        "site/cheatsheets/Cross-Site_Request_Forgery_Prevention_Cheat_Sheet.html",
        "site/cheatsheets/Server_Side_Request_Forgery_Prevention_Cheat_Sheet.html",
        "site/cheatsheets/Injection_Prevention_Cheat_Sheet.html",
    ]
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = set(z.namelist())
        picked = 0
        for n in wanted_entries:
            if n not in names:
                log("WARN", f"zip 中找不到条目：{n}")
                continue
            out = config.RAW / "html" / ("owasp_" + Path(n).name)
            if out.exists() and out.stat().st_size > 0 and not force:
                log("SKIP", str(out.relative_to(config.ROOT)))
            else:
                out.write_bytes(z.read(n))
                record(out.relative_to(config.RAW), url=f"{url}#{n}", license_="CC BY-SA 4.0",
                       note="从 OWASP 离线站 zip 按精确条目名提取；含导航噪声，用于 html 解析深挖")
                log("OK", f"{out.relative_to(config.ROOT)} ({out.stat().st_size:,} B)")
            picked += 1
        log("INFO", f"zip 内共 {len(names)} 个条目，挑中 {picked} 篇 HTML")
        if picked < 5:
            raise RuntimeError(f"只挑到 {picked}/5 篇 HTML")


OWASP_MD = [
    "cheatsheets/SQL_Injection_Prevention_Cheat_Sheet.md",
    "cheatsheets/Cross_Site_Scripting_Prevention_Cheat_Sheet.md",
    "cheatsheets/Cross-Site_Request_Forgery_Prevention_Cheat_Sheet.md",
    "cheatsheets/Server_Side_Request_Forgery_Prevention_Cheat_Sheet.md",
    "cheatsheets/Authentication_Cheat_Sheet.md",
]


def fetch_md(force: bool) -> None:
    """OWASP Cheat Sheet Series Markdown。CC BY-SA 4.0。"""
    base = "https://raw.githubusercontent.com/OWASP/CheatSheetSeries/master/"
    for path in OWASP_MD:
        url = base + path
        data = http_get(url)
        name = path.split("/")[-1]
        save_bytes(
            config.RAW / "md" / name, data, url=url,
            license_="CC BY-SA 4.0",
            note="Markdown：标题层级 → section_path，基础解析；同时作为自造 docx 的正文素材",
            force=force,
        )


def fetch_json(force: bool) -> None:
    """NVD CVE API 2.0 + CISA KEV。公有领域。NVD 无 key 限速 5 次/30 秒。"""
    cves = [
        "CVE-2021-44228",  # Log4Shell
        "CVE-2021-45046",  # Log4j 后续
        "CVE-2022-22965",  # Spring4Shell
        "CVE-2017-5638",   # Struts2
        "CVE-2021-4034",   # PwnKit
    ]
    nvd_disclaimer = "This product uses the NVD API but is not endorsed or certified by the NVD."
    for i, cve in enumerate(cves):
        dest = config.RAW / "json" / f"nvd_{cve}.json"
        if dest.exists() and dest.stat().st_size > 0 and not force:
            log("SKIP", str(dest.relative_to(config.ROOT)))
        else:
            url = f"https://services.nvd.nist.gov/rest/json/cves/2.0?cveId={cve}"
            data = http_get(url, timeout=90)
            obj = json.loads(data)
            if not obj.get("vulnerabilities"):
                raise RuntimeError(f"NVD 返回空结果：{cve}")
            save_bytes(
                dest, data, url=url, license_="Public domain (NIST)",
                note=f"NVD CVE，cve_id={cve}；{nvd_disclaimer}",
                force=force,
            )
        if i < len(cves) - 1:
            time.sleep(7)  # 无 key 限速 5 次/30s，7 秒一次留足余量

    # CISA KEV（已知利用漏洞）
    url = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"
    data = http_get(url, timeout=120)
    save_bytes(
        config.RAW / "json" / "cisa_kev.json", data, url=url,
        license_="Public domain (CISA)",
        note="CISA KEV：时效性数据，chunk 带 fetched_at 用于过期降权",
        force=force,
    )


def fetch_csv(force: bool) -> None:
    """从 ATT&CK xlsx 转出 techniques 子集。重点演示「什么时候不该进向量库」。"""
    src = config.RAW / "xlsx" / "enterprise-attack-v20.1-techniques.xlsx"
    if not src.exists():
        log("SKIP", "csv 依赖 xlsx，等 xlsx 下载完成后重跑本步")
        return
    try:
        from openpyxl import load_workbook
    except ImportError:
        log("SKIP", "openpyxl 未安装，跳过 csv 生成")
        return

    wb = load_workbook(src, read_only=True, data_only=True)
    ws = wb.active
    rows = ws.iter_rows(values_only=True)
    header = next(rows)
    # 只取这几列，转成规整 CSV
    wanted = ["ID", "Name", "Tactics", "Platforms", "Description"]
    idx = []
    for w in wanted:
        found = next((i for i, h in enumerate(header) if h and str(h).strip().lower() == w.lower()), None)
        idx.append(found)
    if all(i is None for i in idx):
        header_s = [str(h) for h in header[:15]]
        log("WARN", f"找不到预期列，实际表头：{header_s}")
        idx = list(range(min(5, len(header))))

    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow([header[i] if i is not None and i < len(header) else wanted[k] for k, i in enumerate(idx)])
    n = 0
    for row in rows:
        if n >= 200:  # 只取 200 行，控制体积
            break
        w.writerow([str(row[i])[:500] if i is not None and i < len(row) and row[i] is not None else "" for i in idx])
        n += 1
    wb.close()

    dest = config.RAW / "csv" / "attack_techniques_subset.csv"
    if dest.exists() and dest.stat().st_size > 0 and not force:
        log("SKIP", str(dest.relative_to(config.ROOT)))
        return
    dest.write_text(buf.getvalue(), encoding="utf-8-sig")
    record(
        dest.relative_to(config.RAW),
        url=f"derived://{src.name}",
        license_="MITRE ATT&CK — royalty-free with attribution",
        note=f"从 ATT&CK techniques xlsx 转出的 {n} 行子集；演示结构化数据不该整表进向量库",
    )
    log("OK", f"{dest.relative_to(config.ROOT)}（{n} 行）")


def fetch_pdf_scan(force: bool) -> None:
    """自造扫描件：PIL 渲染文字成图 → 倾斜 + 噪点 + 降分辨率 → img2pdf。只造 1 份。"""
    import img2pdf
    from PIL import Image, ImageDraw, ImageFont, ImageFilter

    dest = config.RAW / "pdf_scan" / "synthetic_scanned_report.pdf"
    if dest.exists() and dest.stat().st_size > 0 and not force:
        log("SKIP", str(dest.relative_to(config.ROOT)))
        return

    W, H = 1240, 1754  # A4 @150dpi
    img = Image.new("L", (W, H), 245)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/PingFang.ttc", 34)
        small = ImageFont.truetype("/System/Library/Fonts/PingFang.ttc", 26)
    except OSError:
        font = ImageFont.load_default()
        small = font

    lines = [
        ("漏洞扫描报告（合成扫描件）", font),
        ("", small),
        ("文档编号：SCAN-2026-001", small),
        ("生成方式：PIL 渲染文本为图像，加倾斜与噪点后合成 PDF", small),
        ("", small),
        ("一、扫描范围", font),
        ("本次扫描覆盖 Web 应用 12 个，重点检查注入类与越权类漏洞。", small),
        ("", small),
        ("二、发现问题", font),
        ("1. SQL 注入：登录接口用户名字段未参数化。", small),
        ("2. 越权访问：订单查询未校验资源归属。", small),
        ("3. 文件上传：仅校验 Content-Type，未校验扩展名白名单。", small),
        ("", small),
        ("三、处置建议", font),
        ("优先修复 SQL 注入，其次处理越权，最后补全上传校验。", small),
        ("", small),
        ("注意：本文件为合成数据，非真实资产。已知原文，可计算 OCR 字准确率。", small),
    ]
    y = 120
    for text, f in lines:
        draw.text((110, y), text, fill=35, font=f)
        y += 62 if f is font else 48

    # 加噪点 + 轻微模糊，模拟扫描
    import random
    random.seed(20261214)
    px = img.load()
    for _ in range(30000):
        x, yy = random.randrange(W), random.randrange(H)
        px[x, yy] = max(0, min(255, px[x, yy] + random.choice([-45, -25, 25, 45])))
    img = img.filter(ImageFilter.GaussianBlur(0.4))
    # 轻微倾斜
    img = img.rotate(-0.7, resample=Image.Resampling.BICUBIC, fillcolor=245)

    tmp = config.RAW / "pdf_scan" / "_page.png"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    img.save(tmp)
    pdf_bytes = img2pdf.convert(str(tmp))
    tmp.unlink()
    save_bytes(
        dest, pdf_bytes, url="synthetic://PIL+img2pdf",
        license_="合成数据，非真实资产",
        note="自造扫描件：已知原文可算 OCR 字准确率；只验证「判扫描页→走 OCR」流程，不追准确率",
        force=force,
    )


# ---------------------------------------------------------------- 主流程

FETCHERS = {
    "pdf_digital": fetch_pdf_digital,
    "pdf_twocol": fetch_pdf_twocol,
    "pdf_scan": fetch_pdf_scan,
    "docx": fetch_docx,
    "xlsx": fetch_xlsx,
    "html": fetch_html,
    "md": fetch_md,
    "json": fetch_json,
    "csv": fetch_csv,
}


def main() -> None:
    ap = argparse.ArgumentParser(description="获取 week10 RAG 项目的 9 类原始数据")
    ap.add_argument("--only", choices=list(FETCHERS), help="只下载某一类")
    ap.add_argument("--force", action="store_true", help="强制重下（刷新时效性数据）")
    ap.add_argument("--dry-run", action="store_true", help="只打印计划")
    args = ap.parse_args()

    targets = [args.only] if args.only else list(FETCHERS)
    log("INFO", f"计划获取：{', '.join(targets)}")
    if args.dry_run:
        log("INFO", "dry-run，不实际下载")
        return

    config.RAW.mkdir(parents=True, exist_ok=True)
    failed: list[str] = []
    for name in targets:
        log("BEGIN", name)
        try:
            FETCHERS[name](args.force)
        except Exception as e:  # noqa: BLE001
            failed.append(name)
            log("FAIL", f"{name}: {type(e).__name__}: {e}")

    write_manifest()

    log("SUMMARY", "=== 各类文件数 ===")
    for name in FETCHERS:
        d = config.RAW / name
        n = sum(1 for p in d.iterdir() if p.is_file() and not p.name.startswith(".")) if d.exists() else 0
        size = sum(p.stat().st_size for p in d.iterdir() if p.is_file()) if d.exists() else 0
        flag = " FAIL" if name in failed else ""
        print(f"  {name:14s} {n:3d} 份  {size/1024/1024:8.2f} MB{flag}")

    if failed:
        log("FAIL", f"以下类别失败：{', '.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()

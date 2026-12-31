"""
JSON parser —— NVD CVE 与 CISA KEV。

基础解析，但有一个关键点：cve_id 必须落到 meta 里。
这是「精确编号走独立通道」的物理基础——向量检索对 CVE-2021-44228
这种标识符天然失效，检索层要靠 meta["cve_id"] 精确命中。

另外 fetched_at 也要留：安全漏洞知识有时效性，过期要降权。
"""
from __future__ import annotations

import json
from pathlib import Path

from .base import Document, Parser, register


@register
class JsonNvdParser(Parser):
    source_type = "json"
    extensions = (".json",)

    def parse(self, path: Path) -> list[Document]:
        obj = json.loads(path.read_text(encoding="utf-8"))
        out: list[Document] = []

        # 先判 KEV：它同时有 vulnerabilities 和 catalogVersion 两个 key，
        # 若先判 NVD 会用错结构（KEV 的条目是 cveID，不是嵌套的 cve）。
        if "catalogVersion" in obj or "dateReleased" in obj:
            fetched = obj.get("dateReleased", "")
            for item in obj.get("vulnerabilities", []):
                cve_id = item.get("cveID", "")
                text = "\n".join(filter(None, [
                    cve_id,
                    item.get("vulnerabilityName", ""),
                    item.get("shortDescription", ""),
                    "已知利用漏洞（KEV），需在期限内修复：" + item.get("dueDate", ""),
                ]))
                out.append(Document(
                    doc_id=f"kev_{cve_id}",
                    text=text,
                    meta={
                        "source_type": self.source_type,
                        "source_file": path.name,
                        "title": item.get("vulnerabilityName", cve_id),
                        "cve_id": cve_id,
                        "kev_due_date": item.get("dueDate", ""),
                        "fetched_at": fetched,
                        "url": "https://www.cisa.gov/known-exploited-vulnerabilities-catalog",
                    },
                ))

        # NVD CVE API 2.0 结构：{"vulnerabilities": [{"cve": {...}}]}
        elif "vulnerabilities" in obj:
            for item in obj["vulnerabilities"]:
                cve = item.get("cve", {})
                cve_id = cve.get("id", "")
                desc = next(
                    (d["value"] for d in cve.get("descriptions", []) if d.get("lang") == "en"),
                    "",
                )
                desc_zh = next(
                    (d["value"] for d in cve.get("descriptions", []) if d.get("lang") == "zh"),
                    "",
                )
                metrics = cve.get("metrics", {})
                cvss = ""
                for key in ("cvssMetricV31", "cvssMetricV30", "cvssMetricV2"):
                    if metrics.get(key):
                        m = metrics[key][0].get("cvssData", {})
                        cvss = f"CVSS {m.get('baseScore', '?')} ({m.get('vectorString', '')})"
                        break
                text = "\n".join(filter(None, [cve_id, desc, desc_zh, cvss]))
                if not text.strip():
                    continue
                out.append(Document(
                    doc_id=f"nvd_{cve_id}",
                    text=text,
                    meta={
                        "source_type": self.source_type,
                        "source_file": path.name,
                        "title": cve_id,
                        "section_path": "",
                        "cve_id": cve_id,  # ★ 精确检索的锚点
                        "cvss": cvss,
                        "url": f"https://nvd.nist.gov/vuln/detail/{cve_id}",
                        "fetched_at": str(obj.get("fetched_at", "")),
                    },
                ))

        else:
            # 通用 JSON：整个序列化成文本，兜底
            out.append(Document(
                doc_id=f"json_{path.stem}",
                text=json.dumps(obj, ensure_ascii=False)[:8000],
                meta={
                    "source_type": self.source_type,
                    "source_file": path.name,
                    "title": path.stem,
                },
            ))
        return out

    def report(self, docs: list[Document]) -> dict:
        base = super().report(docs)
        base["with_cve_id"] = sum(1 for d in docs if d.meta.get("cve_id"))
        return base

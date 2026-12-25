"""
图查询层：回答「只有图能答」的四类问题。

为什么先做内存图、再谈图数据库：
  数据量很小（27 个节点、106 条边），用 networkx 足够，而且零依赖、可单步调试。
  图数据库的价值在规模与并发，不在「能不能查」。所以这一版：
    - 用边表 + networkx 回答问题（保证演示不依赖任何服务能否启动）
    - 同时提供 --to-neo4j 把同一份边表导成 Cypher，需要时一键入库

四类问题对应四种查询模式，课上要分开讲：
  A 多跳     ：沿关系边连续跳，答案在路径末端
  B 聚合     ：先取全集，再做交集/计数
  C 时序     ：同一关系按年度取序列，比对趋势
  D 否证     ：判断某条边是否存在——**检索系统无法表达「不存在」**
"""

import argparse
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

PRETRAIN_ROOTS = None


class GraphQA:
    def __init__(self, graph_dir: Path):
        graph_dir = Path(graph_dir)
        self.nodes = {}
        for line in (graph_dir / "nodes.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                n = json.loads(line)
                self.nodes[n["id"]] = n
        self.edges = [json.loads(l) for l in
                      (graph_dir / "edges.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

        # 邻接表：出边与入边分开建，多跳查询要双向走
        self.out = {}
        self.into = {}
        for e in self.edges:
            self.out.setdefault(e["src"], []).append(e)
            self.into.setdefault(e["dst"], []).append(e)

    # ------------------------------------------------------------ 基础
    def resolve(self, name: str) -> str | None:
        """名称 → 节点 id。支持简称，靠别名表与后缀匹配。"""
        if name in self.nodes:
            return name
        for nid, n in self.nodes.items():
            if name in (n.get("aliases") or []):
                return nid
            if name and (nid.endswith(name) or name.endswith(nid)):
                return nid
            if n.get("code") and n["code"].startswith(name):
                return nid
        return None

    def holders(self, company: str, rels=("CONTROL", "INDIRECT_CONTROL", "ULTIMATE_CONTROL")):
        """谁控股这家公司。"""
        nid = self.resolve(company) or company
        return [e for e in self.into.get(nid, []) if e["rel"] in rels]

    def listed_under(self, group: str = "中国电子科技集团有限公司"):
        return [e for e in self.out.get(group, []) if e["rel"] == "LISTED_UNDER"]

    def related_tx(self, company: str, party: str, years=None):
        """公司与某关联方之间的交易，可按年度过滤。"""
        me = self.resolve(company) or company
        other = self.resolve(party) or party
        rows = [e for e in self.out.get(me, [])
                if e["rel"].startswith("RELATED_") and e["dst"] == other]
        if years:
            rows = [e for e in rows if e["year"] in years]
        return rows

    def has_direct_edge(self, a: str, b: str, rels=None):
        """两个实体之间有没有直接边（任意方向）。D 类否证题用它。"""
        na, nb = self.resolve(a) or a, self.resolve(b) or b
        rels = rels or [r for r in
                        ("CONTROL", "INDIRECT_CONTROL", "ULTIMATE_CONTROL", "LISTED_UNDER",
                         "RELATED_SALE", "RELATED_PURCHASE", "RELATED_LEASE", "RELATED_OTHER")]
        fwd = [e for e in self.out.get(na, []) if e["dst"] == nb and e["rel"] in rels]
        bwd = [e for e in self.out.get(nb, []) if e["dst"] == na and e["rel"] in rels]
        return fwd + bwd

    # ------------------------------------------------------------ A 多跳
    def chain_to_ultimate(self, company: str, max_depth: int = 5) -> list[list[dict]]:
        """
        往上追控股链：公司 → 控股股东 → … → 最终实际控制人。

        返回所有简单路径（不重复经过同一节点），按长度倒序——最长的那条就是完整穿透链。
        注意：ULTIMATE_CONTROL 也会「跳过中间层」直连，所以同一条链可能有长短两种走法，
        两种都返回，课上正好用来对比「直接关系」与「穿透关系」。
        """
        start = self.resolve(company) or company
        results: list[list[dict]] = []

        def dfs(node: str, path_nodes: list[str], path_edges: list[dict]) -> None:
            ups = [e for e in self.into.get(node, []) if "CONTROL" in e["rel"]]
            ups = [e for e in ups if e["src"] not in path_nodes]      # 防环
            if not ups or len(path_edges) >= max_depth:
                if path_edges:
                    results.append(path_edges)
                return
            for e in ups:
                dfs(e["src"], path_nodes + [e["src"]], path_edges + [e])

        dfs(start, [start], [])
        # 去重后按长度倒序：完整穿透链排在最前
        uniq = {tuple((e["src"], e["rel"], e["dst"]) for e in p): p for p in results}
        return sorted(uniq.values(), key=len, reverse=True)

    # ------------------------------------------------------------ C 时序
    def amount_by_year(self, company: str, party: str, rel_prefix: str = "RELATED_"):
        rows = self.related_tx(company, party)
        out = {}
        for e in rows:
            if not e["rel"].startswith(rel_prefix):
                continue
            out.setdefault(e["year"], []).append(e)
        # 同一年多条取合计（不同交易类型分别累加更准确，这里按类型分开返回）
        return {y: sorted(rs, key=lambda x: -x.get("amount_yuan") or 0) for y, rs in sorted(out.items())}


# ---------------------------------------------------------------- Neo4j 导出

def export_cypher(graph_dir: Path, out_path: Path) -> None:
    """
    把边表导成 Cypher 语句。

    不直接连 Neo4j，是因为图数据库是否可用不该成为演示的前置条件；
    生成 .cypher 之后，在 Neo4j Browser 里粘贴即可，或用 cypher-shell 批量导入。
    """
    qa = GraphQA(graph_dir)
    lines = ["// 由 knowledge/graph_query.py --to-neo4j 生成",
             "MATCH (n) DETACH DELETE n;", ""]

    for nid, n in qa.nodes.items():
        label = {"Group": "Group", "Holding": "Holding", "Institute": "Institute",
                 "ListedCompany": "ListedCompany"}.get(n.get("type"), "Entity")
        props = [f"name: '{nid}'"]
        if n.get("code"):
            props.append(f"code: '{n['code']}'")
        lines.append(f"MERGE (n:{label} {{{', '.join(props)}}});")

    lines.append("")
    for e in qa.edges:
        rel = e["rel"]
        props = [f"year: '{e['year']}'"]
        # 属性名与 JSONL 保持一致（amount_yuan）：
        # 早先这里写的是 amount，而页面展示的 Cypher 模板用的是 r.amount_yuan，
        # 两层两个名，在真库里跑就是 null——实测踩过。
        if e.get("amount_yuan"):
            props.append(f"amount_yuan: {e['amount_yuan']}")
        if e.get("page"):
            props.append(f"page: {e['page']}")
        if e.get("source"):
            props.append(f"source: '{e['source']}'")
        lines.append(
            f"MATCH (a {{name: '{e['src']}'}}), (b {{name: '{e['dst']}'}}) "
            f"MERGE (a)-[:{rel} {{{', '.join(props)}}}]->(b);"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- 命令行演示

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default=r"data/cetc/graph")
    ap.add_argument("--to-neo4j", default="", help="导出 Cypher 到指定文件")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    gdir = Path(args.graph)

    if args.to_neo4j:
        out = Path(args.to_neo4j)
        export_cypher(gdir, out)
        print(f"已导出 Cypher → {out}")
        return 0

    qa = GraphQA(gdir)
    print(f"节点 {len(qa.nodes)}，边 {len(qa.edges)}\n")

    print("=== A 多跳：萤石网络的控制链 ===")
    for i, path in enumerate(qa.chain_to_ultimate("萤石网络")[:2], 1):
        # 边是「控股方 → 被控股公司」，所以自上而下的链条是：
        # 最上层那条边的 src，加上每条边的 dst（按自下而上的逆序）
        chain = [path[-1]["src"]] + [e["dst"] for e in reversed(path)]
        print(f"  路径{i}（{len(path)} 跳）: " + " → ".join(n[:14] for n in chain))
        for e in reversed(path):
            print(f"      {e['src'][:26]:28s} -[{e['rel']}]-> {e['dst'][:22]}")

    print("\n=== B 聚合：中国电科控制的上市公司名单 ===")
    listed = qa.listed_under()
    print(f"  共 {len({e['dst'] for e in listed})} 家")

    print("\n=== C 时序：萤石 → 海康 的关联交易 ===")
    for y, rows in qa.amount_by_year("萤石网络", "海康威视").items():
        for e in rows:
            print(f"  {y}  {e['rel']:18s} {e.get('amount_yuan'):>18,.2f} 元  (p{e.get('page')})")

    print("\n=== D 否证：国睿科技 vs 四创电子 有没有直接边 ===")
    hits = qa.has_direct_edge("国睿科技", "四创电子")
    print(f"  {'有 ' + str(len(hits)) + ' 条' if hits else '没有直接关系（答案就是「没有」）'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# Neo4j 环境与图数据导入

> **两件事先说清楚，避免误解：**
>
> 1. **演示页面与 `query_graph` 工具（`service/app.py`、`tools/kg.py`）都不依赖 Neo4j。** 图查询走的是
>    `knowledge/graph_query.py` 的 `GraphQA`——直接读 `data/cetc/graph/*.jsonl` 建内存邻接表，毫秒级、零外部服务。
>    停掉 Neo4j，图查询与图题评测全部照常工作（已实测）。
> 2. **本文件是给「单独演示图数据库」用的。** 要在 Neo4j Browser 里看图形化结果、
>    或想验证 `query_graph` 返回的等价 Cypher 真能跑，就按下面的命令来。
>
> 当前图规模：**26 节点 / 110 条边**（106 条规则抽取 + 4 条人工核对）。

---

## 一、命令速查（直接复制）

所有命令都在项目根目录下执行。下面用 `$NEO4J` / `$JDK` 两个变量，按你机器上的安装位置先设一次
（两个脚本也接受 `-Neo4jHome` / `-JdkHome` 参数，或事先设好环境变量 `NEO4J_HOME` / `JAVA_HOME`）：

```powershell
$NEO4J = '<你的 neo4j 解压目录>'
$JDK   = '<你的 JDK 17 目录>'
$dbPassword = '<你的数据库密码>'
$env:JAVA_HOME = $JDK
$env:NEO4J_HOME = $NEO4J
$env:PATH = "$JDK\bin;" + $env:PATH
```

### 启动

```powershell
# 方式 A：用脚本（会自己设好 JAVA_HOME / PATH，推荐）
.\tools\start_neo4j.ps1 -Neo4jHome $NEO4J -JdkHome $JDK

# 方式 A：后台
.\tools\start_neo4j.ps1 -Neo4jHome $NEO4J -JdkHome $JDK -Background

# 方式 B：手动，前台运行（窗口不能关，关了就停）
& "$NEO4J\bin\neo4j.bat" console
```

### 停止

```powershell
& "$NEO4J\bin\neo4j.bat" stop

# stop 不生效时（旧实例会赖着不走）按端口找 pid 再杀
Get-NetTCPConnection -LocalPort 7474 -State Listen | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }
```

### 看是否起来了

```powershell
Get-NetTCPConnection -LocalPort 7474 -State Listen    # Browser
Get-NetTCPConnection -LocalPort 7687 -State Listen    # Bolt
# 或者直接开浏览器：http://localhost:7474
```

### 导入图数据

```powershell
# 一条命令走完：重新抽边 → 导出 Cypher → 导入
.\tools\load_graph.ps1 -Neo4jHome $NEO4J -JdkHome $JDK -Password $dbPassword
```

它内部依次执行三步（也可以拆开单独跑，见第三节）。

### 核对导入结果

```powershell
$cs = "$NEO4J\bin\cypher-shell.bat"

# 节点与边数（应为 26 / 110）
& $cs -u neo4j -p $dbPassword "MATCH (n) RETURN count(n) AS nodes;"
& $cs -u neo4j -p $dbPassword "MATCH ()-[r]->() RETURN count(r) AS edges;"

# 按关系类型分布
& $cs -u neo4j -p $dbPassword "MATCH ()-[r]->() RETURN type(r) AS rel, count(r) AS n ORDER BY n DESC;"
```

### 重新导入（改过抽取逻辑时用）

```powershell
$cs = "$NEO4J\bin\cypher-shell.bat"
& $cs -u neo4j -p $dbPassword -f "data\cetc\graph\graph.cypher"
```

> 导出的 `graph.cypher` 第一句就是清空图库（`MATCH (n) DETACH DELETE n;`），所以重新导入不需要手动清空。
> 如果是拿别的方式写边：边是用 `MERGE` 写的，**不会覆盖已有边的属性**，旧边的旧属性会留着，
> 看起来「导入成功」但数据是混的——那种情况下必须先清空再导。

### 登录

浏览器打开 <http://localhost:7474>，账号 `neo4j` / 密码就是你当初设置的那个。

首次搭环境时密码是这么设的（已经设过则跳过）：

```powershell
& "$NEO4J\bin\neo4j-admin.bat" dbms set-initial-password <你的密码>
```

---

## 二、「等价的 Cypher」是怎么来的

这一点容易被误解，说明白：

| 你在 `query_graph` 的返回里看到的 | 实际发生了什么 |
|---|---|
| 「等价的 Cypher」那段代码 | 由 `tools/kg.py` 的 `_cypher()` **按模板拼出来的字符串**，只用于对照 |
| 「查询结果」那张边表 | 由 `knowledge/graph_query.py` 的 `GraphQA` 在**内存字典**里遍历出来的 |

也就是说：**工具不解析、也不执行 Cypher。** 它和执行 Cypher 的 Neo4j 是两条独立的路：

```
                    ┌── 工具路径（零依赖，每次都用）
edges.jsonl ────────┤     GraphQA 内存邻接表 → 直接给结果
                    │
                    └── Neo4j 路径（可选，单独演示时用）
                          graph.cypher → cypher-shell / Browser → 图形化结果
```

两条路的输出**必须一致**——这是校验的意义：如果模板里的 Cypher 有错（字段名写错、标签写错），
复制到真库一跑就会暴露。实测抓到过：导出时属性名写 `amount`、Cypher 模板写 `r.amount_yuan`，
真库里金额列全是 `null`。已统一成 `amount_yuan`。

所以 Neo4j 在这里的角色是 **Cypher 的验证器 + 图形化教具**，不是运行时组件。

---

## 三、三步拆开跑（想单独复现时用）

```powershell
# 1) 从解析产物重新抽边表（规则优先，不调 LLM）
python knowledge\extract_graph.py --corpus data\cetc

# 2) 导出 Cypher
python knowledge\graph_query.py --graph data\cetc\graph --to-neo4j data\cetc\graph\graph.cypher

# 3) 导入 Neo4j（文件第一句会清空图库）
$cs = "$NEO4J\bin\cypher-shell.bat"
& $cs -u neo4j -p $dbPassword -f "data\cetc\graph\graph.cypher"
```

产物路径：

| 产物 | 路径 |
|---|---|
| 节点表 | `data/cetc/graph/nodes.jsonl` |
| 边表（含 `source` / `page` / `evidence`） | `data/cetc/graph/edges.jsonl` |
| 可导入的 Cypher | `data/cetc/graph/graph.cypher` |

---

## 四、四类查询（已实测通过）

### A 多跳：萤石网络的控制链

```cypher
MATCH p=(c {name:'杭州萤石网络股份有限公司'})
        <-[:CONTROL|INDIRECT_CONTROL|ULTIMATE_CONTROL*1..4]-(up)
RETURN [n IN nodes(p) | n.name] AS chain, length(p) AS hops
ORDER BY hops DESC LIMIT 3;
```

结果：`萤石网络 → 海康威视 → 中电海康 → 中国电子科技集团`（3 跳）

### B 聚合：中国电科控制的上市公司

```cypher
MATCH (:Group {name:'中国电子科技集团有限公司'})-[:LISTED_UNDER]->(c)
RETURN count(DISTINCT c) AS listed_companies;
```

结果：**18**（与年报原文一致）

### C 时序：萤石 → 海康 的销售金额

```cypher
MATCH (a {name:'杭州萤石网络股份有限公司'})-[r:RELATED_SALE]->(b {name:'杭州海康威视数字技术股份有限公司'})
RETURN r.year AS year, r.amount_yuan AS amount, r.page AS page
ORDER BY year;
```

结果：2023 `696,575,796.90`（p104）/ 2024 `825,092,181.63`（p113）/ 2025 `760,167,648.19`（p86）

> 金额属性名是 **`amount_yuan`**，与 `edges.jsonl` 里一致。
> 早先是 `amount`，两层两个名，在真库里查 `r.amount_yuan` 会得到 `null`。

### D 否证：国睿 vs 四创 有没有直接关系

```cypher
MATCH (a {name:'国睿科技股份有限公司'})-[r]-(b {name:'四创电子股份有限公司'})
RETURN count(r) AS direct_relations;
```

结果：**0** —— 这正是 D 类题的答案，也是「检索结构上答不了」的那类问题。

---

## 五、环境事实（升级与 JDK）

旧版 Neo4j 4.4.8 一开始起不来，原因不是配置，是 **Java 版本**：

| 组合 | 结果 |
|---|---|
| Neo4j 4.4.8 + Java 8 | 拒绝（4.4 要 Java 11） |
| Neo4j 4.4.8 + JDK 14 | 拒绝（`unsupported Java runtime`） |
| **Neo4j 5.26.0 + JDK 17** | **正常** |

关键事实：**没有任何 Neo4j 版本适配 Java 14。**

- Neo4j 3.x → Java 8
- Neo4j 4.x → Java 11
- Neo4j 5.x → Java 17（5.14 起也支持 21）
- Neo4j 2025.x → Java 21

所以「升级 Neo4j」必然同时要一个新 JDK。这里用的是**免安装 zip 版**，解压即用，
不动系统 Java、不改全局 PATH（只在启动脚本里临时指定）。

| 组件 | 路径 | 说明 |
|---|---|---|
| Neo4j 5.26.0 community | 纯英文路径下的任意目录（脚本默认按 `D:\neo4j-community-5.26.0` 找） | 镜像下载（官网 CDN 对国内返回 403） |
| Temurin JDK 17 | 纯英文路径下的任意目录（脚本默认按 `D:\jdk-17` 找） | 免安装解压版 |
| 端口 | 7474（HTTP）/ 7687（Bolt） | |

### ⚠️ 安装路径不能含中文、空格、括号

Neo4j 与 JDK 必须装在纯英文路径下（如 `D:\neo4j`）。数据与配置可以指向项目目录，但程序本体不行。

---

## 六、建模上的一个说明（课上要讲）

边表里 **`year` 是边的属性**，所以同一个「控股关系」在 2023/2024/2025 三年是**三条平行边**。
好处是天然支持时序查询；代价是普通查询会出现重复行，必须 `DISTINCT` 或按 year 聚合。

另一种建模是「一条边 + `years: [..]` 数组属性」。两种都能用，取舍取决于主要查询形态：

- 以「某年发生了多少」为主 → 平行边更好（本项目选这个，因为 C 类题要按年取值）
- 以「关系是否存在」为主 → 单边 + 年份数组更省

这个取舍本身值得让学生自己权衡一次。

---

## 七、其他记录

- 官网 `dist.neo4j.org` 对国内请求返回 **CloudFront 403**（旧版本对照也被拒），所以走镜像下载。
  镜像文件 151.5 MB，解压后完整可用。
- `neo4j.bat start` 在免安装版上会报 **“Neo4j service is not installed”**——Windows 服务模式的问题。
  免安装版直接用 `console` 前台跑即可（脚本已封装）。
- 边表里 `LISTED_UNDER` 那 54 条 `page = 0`：名单是从一段连续枚举里批量抓的，
  原文没有「每家一个页码」的结构，不要为了覆盖率好看去编页码。

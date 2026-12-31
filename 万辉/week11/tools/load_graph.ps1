# 重新抽取 → 导出 Cypher → 导入 Neo4j
#
# 整个流程是确定性的脚本链：解析产物 → 边表 → Cypher → 图库。
# 任何一步都可以单独重跑，产物留在 data/cetc/graph/ 下可 diff。
# 路径按你机器上的安装位置传参（也可以事先设好环境变量 NEO4J_HOME / JAVA_HOME）：
#   .\tools\load_graph.ps1 -Neo4jHome 'D:\neo4j-community-5.26.0' -JdkHome 'D:\jdk-17' -Password <你的密码>

param(
    [string]$Corpus  = 'data\cetc',
    [string]$Neo4jHome = $(if ($env:NEO4J_HOME) { $env:NEO4J_HOME } else { 'D:\neo4j-community-5.26.0' }),
    [string]$JdkHome   = $(if ($env:JAVA_HOME)  { $env:JAVA_HOME }  else { 'D:\jdk-17' }),
    [string]$User      = 'neo4j',
    [string]$Password  = $(if ($env:NEO4J_PASSWORD) { $env:NEO4J_PASSWORD } else { 'neo4j2026' })
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path $Neo4jHome)) { throw "找不到 Neo4j：$Neo4jHome（用 -Neo4jHome 指定解压目录，或设置环境变量 NEO4J_HOME）" }
if (-not (Test-Path $JdkHome))   { throw "找不到 JDK 17：$JdkHome（用 -JdkHome 指定 JDK 目录，或设置环境变量 JAVA_HOME）" }

$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    Write-Host '=== 1/3 从解析产物抽关系（规则优先，不用 LLM）===' -ForegroundColor Cyan
    python knowledge\extract_graph.py --corpus $Corpus

    Write-Host "`n=== 2/3 导出 Cypher ===" -ForegroundColor Cyan
    $cy = Join-Path $Corpus 'graph\graph.cypher'
    python knowledge\graph_query.py --graph (Join-Path $Corpus 'graph') --to-neo4j $cy

    Write-Host "`n=== 3/3 导入 Neo4j ===" -ForegroundColor Cyan
    $env:JAVA_HOME  = $JdkHome
    $env:NEO4J_HOME = $Neo4jHome
    $env:PATH       = "$JdkHome\bin;" + $env:PATH
    & "$Neo4jHome\bin\cypher-shell.bat" -u $User -p $Password -f $cy | Out-Null

    & "$Neo4jHome\bin\cypher-shell.bat" -u $User -p $Password `
        "MATCH (n) RETURN count(n) AS nodes;" | Select-Object -First 3
    & "$Neo4jHome\bin\cypher-shell.bat" -u $User -p $Password `
        "MATCH ()-[r]->() RETURN count(r) AS edges;" | Select-Object -First 3
    Write-Host "`n完成。浏览器打开 http://localhost:7474" -ForegroundColor Green
}
finally {
    Pop-Location
}

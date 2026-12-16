# 重新抽取 → 导出 Cypher → 导入 Neo4j
#
# 整个流程是确定性的脚本链：解析产物 → 边表 → Cypher → 图库。
# 任何一步都可以单独重跑，产物留在 data/cetc/graph/ 下可 diff。

param(
    [string]$Corpus  = 'data\cetc',
    [string]$Neo4jHome = 'D:\neo4j-community-5.26.0',
    [string]$JdkHome   = 'D:\jdk-17',
    [string]$User      = 'neo4j',
    [string]$Password  = 'neo4j2026'
)

$ErrorActionPreference = 'Stop'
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

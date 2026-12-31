# 启动 Neo4j 5.26（免安装 JDK 17）
#
# 为什么要有这个脚本：
#   1. Neo4j 5.x 需要 Java 17，而本机默认 java 是 8，必须显式指 JAVA_HOME；
#   2. Neo4j 的安装路径不能含中文/空格/括号，所以它装在 D:\ 根下的纯英文目录，
#      不能跟着项目走；
#   3. 每次手敲三个环境变量容易漏，漏一个就报 "unsupported Java runtime"。
#
# 用法（路径按你机器上的安装位置改；也可以事先设好环境变量 NEO4J_HOME / JAVA_HOME）：
#   .\tools\start_neo4j.ps1 -Neo4jHome 'D:\neo4j-community-5.26.0' -JdkHome 'D:\jdk-17'
#   .\tools\start_neo4j.ps1 -Neo4jHome '...' -JdkHome '...' -Background    # 后台运行

param(
    [switch]$Background,
    [string]$Neo4jHome = $(if ($env:NEO4J_HOME) { $env:NEO4J_HOME } else { 'D:\neo4j-community-5.26.0' }),
    [string]$JdkHome   = $(if ($env:JAVA_HOME)  { $env:JAVA_HOME }  else { 'D:\jdk-17' })
)

if (-not (Test-Path $Neo4jHome)) { throw "找不到 Neo4j：$Neo4jHome（用 -Neo4jHome 指定解压目录，或设置环境变量 NEO4J_HOME）" }
if (-not (Test-Path $JdkHome))   { throw "找不到 JDK 17：$JdkHome（用 -JdkHome 指定 JDK 目录，或设置环境变量 JAVA_HOME）" }

$env:JAVA_HOME  = $JdkHome
$env:NEO4J_HOME = $Neo4jHome
$env:PATH       = "$JdkHome\bin;" + $env:PATH

# 端口已占用时直接提示，避免出现「以为起了新的、其实连到旧实例」的情况
foreach ($p in 7474, 7687) {
    $c = Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue
    if ($c) {
        Write-Host "端口 $p 已被占用（pid $($c[0].OwningProcess)）。" -ForegroundColor Yellow
        Write-Host "如果那是旧版实例，先停掉：Stop-Process -Id $($c[0].OwningProcess) -Force" -ForegroundColor Yellow
        return
    }
}

Write-Host "JAVA_HOME = $env:JAVA_HOME"
& "$JdkHome\bin\java.exe" -version 2>&1 | Select-Object -First 1

if ($Background) {
    Start-Process -FilePath "$Neo4jHome\bin\neo4j.bat" -ArgumentList 'console' `
        -WorkingDirectory $Neo4jHome -WindowStyle Hidden
    Write-Host "已后台启动，等待端口就绪…"
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Seconds 2
        if (Get-NetTCPConnection -LocalPort 7687 -State Listen -ErrorAction SilentlyContinue) {
            Write-Host "Bolt 7687 已就绪 → http://localhost:7474 （用你设置的数据库账号密码登录）" -ForegroundColor Green
            return
        }
    }
    Write-Host "30 秒内端口未就绪，请检查 $Neo4jHome\logs\neo4j.log" -ForegroundColor Red
} else {
    Write-Host "前台启动，关闭此窗口即停止。→ http://localhost:7474"
    Push-Location $Neo4jHome
    try { & .\bin\neo4j.bat console } finally { Pop-Location }
}

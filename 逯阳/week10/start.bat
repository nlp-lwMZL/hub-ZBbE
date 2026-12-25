@echo off
chcp 65001 >nul
REM ============================================================
REM  启动 RAG + 联网搜索观察台
REM  自动从 .env 读取 DEEPSEEK_API_KEY 与 PRETRAIN_ROOT
REM  模型放在项目外（PRETRAIN_ROOT 指向），不随项目拷贝
REM ============================================================
cd /d "%~dp0"

REM 逐行解析 .env：KEY=VALUE 形式，忽略 # 注释与空行
if exist "%~dp0.env" (
  for /f "usebackq eol=# tokens=1,* delims==" %%a in ("%~dp0.env") do (
    set "line=%%a"
    if not "%%b"=="" (
      if "%%a"=="DEEPSEEK_API_KEY" set "LLM_API_KEY=%%b"
      if "%%a"=="PRETRAIN_ROOT"    set "PRETRAIN_ROOT=%%b"
      if "%%a"=="LLM_BASE_URL"     set "LLM_BASE_URL=%%b"
    )
  )
)

if not defined LLM_API_KEY (
  echo [警告] 未从 .env 读到 Key，联网搜索与生成将返回 config_error
)
if not defined PRETRAIN_ROOT (
  echo [提示] 未设 PRETRAIN_ROOT，将向上逐级自动查找 pretrain_models/
)

echo.
echo   服务地址： http://127.0.0.1:8000
echo   首次启动需预热（加载 embedding 模型 + 索引），约 20-120 秒
echo   等页面顶部徽标变绿再操作
echo.
python -m uvicorn service.app:app --host 127.0.0.1 --port 8000
pause

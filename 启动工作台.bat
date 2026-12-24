@echo off
chcp 65001 >nul
title 工业质检 MVP 工作台 (D03)
cd /d "%~dp0"

set "PY=D:\Miniconda3\envs\yolo\python.exe"
if not exist "%PY%" set "PY=python"

echo ============================================================
echo   工业产品智能质检 MVP 工作台
echo   项目目录: %CD%
echo   浏览器访问: http://127.0.0.1:8000
echo   关闭本窗口即停止服务
echo ============================================================
echo.

rem 5 秒后自动用默认浏览器打开页面（不阻塞服务启动）
start "" /b cmd /c "timeout /t 6 /nobreak >nul & start """" http://127.0.0.1:8000"

"%PY%" -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000

echo.
echo 服务已退出。若上方有报错，请截图联系。
pause

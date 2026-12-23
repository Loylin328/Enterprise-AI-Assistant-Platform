@echo off
chcp 65001 >nul
echo ========================================
echo   Agent-Demo 智能体平台启动脚本 (Windows)
echo ========================================
echo.

REM 检查 Python 是否安装
python --version >nul 2>&1
if errorlevel 1 (
    echo [错误] 未检测到 Python，请先安装 Python 3.10+
    echo 下载地址: https://www.python.org/downloads/
    pause
    exit /b 1
)

REM 检查虚拟环境是否存在
if not exist ".venv\Scripts\activate.bat" (
    echo [信息] 未检测到虚拟环境，正在创建...
    python -m venv .venv
    if errorlevel 1 (
        echo [错误] 创建虚拟环境失败
        pause
        exit /b 1
    )
    echo [信息] 虚拟环境创建成功
)

REM 激活虚拟环境
echo [信息] 激活虚拟环境...
call .venv\Scripts\activate.bat

REM 检查依赖是否安装
echo [信息] 检查依赖...
pip show fastapi >nul 2>&1
if errorlevel 1 (
    echo [信息] 正在安装依赖...
    if exist "requirements.txt" (
        pip install -r requirements.txt
    ) else (
        pip install fastapi uvicorn pydantic python-multipart
    )
    if errorlevel 1 (
        echo [错误] 依赖安装失败
        pause
        exit /b 1
    )
    echo [信息] 依赖安装成功
)

REM 读取环境变量
set HOST=0.0.0.0
set PORT=8000
set DEBUG=false
if exist ".env" (
    for /f "tokens=1,2 delims==" %%a in (.env) do (
        if "%%a"=="HOST" set HOST=%%b
        if "%%a"=="PORT" set PORT=%%b
        if "%%a"=="DEBUG" set DEBUG=%%b
    )
)

REM 启动服务
echo.
echo [信息] 启动 Agent-Demo 服务...
echo [信息] 服务地址: http://%HOST%:%PORT%
echo [信息] 接口文档: http://localhost:%PORT%/docs
echo [信息] 按 Ctrl+C 停止服务
echo.

uvicorn main:app --host %HOST% --port %PORT% --reload

pause

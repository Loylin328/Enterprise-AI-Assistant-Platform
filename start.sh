#!/bin/bash
# ========================================
#   Agent-Demo 智能体平台启动脚本 (Linux/macOS)
# ========================================

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  Agent-Demo 智能体平台启动脚本${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""

# 检查 Python3 是否安装
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}[错误] 未检测到 python3，请先安装 Python 3.10+${NC}"
    echo "Ubuntu/Debian: sudo apt install python3 python3-venv python3-pip"
    echo "CentOS/RHEL: sudo yum install python3 python3-venv"
    echo "macOS: brew install python3"
    exit 1
fi

# 检查 Python 版本
PYTHON_VERSION=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
echo -e "${YELLOW}[信息] Python 版本: $PYTHON_VERSION${NC}"

# 检查虚拟环境是否存在
if [ ! -d ".venv" ]; then
    echo -e "${YELLOW}[信息] 未检测到虚拟环境，正在创建...${NC}"
    python3 -m venv .venv
    echo -e "${GREEN}[信息] 虚拟环境创建成功${NC}"
fi

# 激活虚拟环境
echo -e "${YELLOW}[信息] 激活虚拟环境...${NC}"
source .venv/bin/activate

# 检查依赖是否安装
echo -e "${YELLOW}[信息] 检查依赖...${NC}"
if ! pip show fastapi &> /dev/null; then
    echo -e "${YELLOW}[信息] 正在安装依赖...${NC}"
    if [ -f "requirements.txt" ]; then
        pip install -r requirements.txt
    else
        pip install fastapi uvicorn pydantic python-multipart
    fi
    echo -e "${GREEN}[信息] 依赖安装成功${NC}"
fi

# 加载环境变量
HOST="0.0.0.0"
PORT="8000"
DEBUG="false"
if [ -f ".env" ]; then
    export $(grep -v '^#' .env | xargs)
fi

# 启动服务
echo ""
echo -e "${GREEN}[信息] 启动 Agent-Demo 服务...${NC}"
echo -e "${GREEN}[信息] 服务地址: http://${HOST}:${PORT}${NC}"
echo -e "${GREEN}[信息] 接口文档: http://localhost:${PORT}/docs${NC}"
echo -e "${YELLOW}[信息] 按 Ctrl+C 停止服务${NC}"
echo ""

uvicorn main:app --host ${HOST} --port ${PORT} --reload

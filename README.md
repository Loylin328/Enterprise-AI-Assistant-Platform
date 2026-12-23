# Agent-Demo 智能体平台

基于 FastAPI 构建的企业级 AI 智能体平台，包含四大核心智能体：知识问答、培训考核、招聘初筛、AI 初面，以及 Pipeline 编排能力。

## 项目简介

Agent-Demo 是一个面向企业场景的 AI 智能体平台，旨在通过大语言模型技术提升企业运营效率。平台覆盖企业培训、人才招聘等核心场景，提供标准化的 API 接口，支持多租户隔离，可快速集成到现有业务系统中。

## 技术栈

| 类别 | 技术 | 版本 |
|------|------|------|
| 后端框架 | FastAPI | 0.100+ |
| 数据校验 | Pydantic | 2.x |
| ASGI 服务器 | Uvicorn | 0.23+ |
| 大语言模型 | 可插拔（支持 OpenAI / 通义 / 文心等） | - |
| 向量数据库 | Milvus / PGVector | - |
| 关系数据库 | PostgreSQL / MySQL | - |
| 缓存 | Redis | 7.x |
| 消息队列 | RabbitMQ / Redis Stream | - |
| 容器化 | Docker + Docker Compose | - |

## 架构图（文字描述）

```
┌─────────────────────────────────────────────────────────────────┐
│                          客户端 / 前端                          │
└───────────────────────────────┬─────────────────────────────────┘
                                │
                    ┌───────────▼───────────┐
                    │    API 网关 / Nginx    │
                    └───────────┬───────────┘
                                │
        ┌───────────────────────┴───────────────────────┐
        │                                               │
┌───────▼────────┐    ┌──────────────────┐    ┌─────────▼────────┐
│   API 接口层    │    │   统一异常处理     │    │   CORS / 鉴权     │
│  (FastAPI)      │    │  (中间件/钩子)    │    │  (中间件)        │
└───────┬────────┘    └──────────────────┘    └──────────────────┘
        │
┌───────▼────────────────────────────────────────────────────────┐
│                    Orchestrator 编排层                          │
│  负责业务流程编排，调用各 Agent 和服务                           │
└───┬──────────┬──────────┬──────────┬──────────┬────────────────┘
    │          │          │          │          │
┌───▼──┐  ┌───▼───┐  ┌───▼───┐  ┌───▼───┐  ┌───▼──────┐
│ 问答  │  │  考核  │  │ 初筛  │  │ 初面  │  │ Pipeline │
│ Agent │  │ Agent │  │ Agent │  │ Agent │  │  编排器   │
└───┬───┘  └───┬───┘  └───┬───┘  └───┬───┘  └──────────┘
    │          │          │          │
┌───▼──────────▼──────────▼──────────▼───────────────────────────┐
│                       Service 服务层                            │
│   LLM服务 / 向量检索 / 文件存储 / 数据库 / 缓存 / 消息队列        │
└─────────────────────────────────────────────────────────────────┘
```

### 分层说明

1. **API 接口层**（`app/api/`）：对外提供 RESTful API，负责请求参数校验、路由分发、响应格式化
2. **Schemas 模型层**（`app/schemas/`）：使用 Pydantic 定义请求/响应数据模型
3. **Orchestrator 编排层**（`app/orchestrator/`）：业务流程编排，协调各 Agent 和服务
4. **Agent 层**：各领域智能体的核心逻辑实现
5. **Service 服务层**：底层基础设施服务（LLM、数据库、缓存等）

## 快速开始

### 1. VM 端启动中间件

首先确保 Docker 和 Docker Compose 已安装，然后在部署服务器上启动所需中间件：

```bash
# 进入 docker 目录
cd docker

# 启动所有中间件服务
docker-compose up -d

# 查看服务状态
docker-compose ps
```

中间件包含：
- PostgreSQL（关系数据库）
- Redis（缓存 + 消息队列）
- Milvus（向量数据库）
- MinIO（对象存储，用于简历文件）

### 2. 本地安装依赖

```bash
# 克隆项目
git clone <仓库地址>
cd Agent-Demo

# 创建虚拟环境
python -m venv .venv

# 激活虚拟环境
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

### 3. 配置环境变量

复制 `.env.example` 为 `.env` 并根据实际情况修改：

```bash
# Windows
copy .env.example .env

# Linux/macOS
cp .env.example .env
```

主要配置项：

```env
# 服务配置
HOST=0.0.0.0
PORT=8000
DEBUG=true

# 数据库配置
DATABASE_URL=postgresql://user:password@localhost:5432/agent_demo

# Redis 配置
REDIS_URL=redis://localhost:6379/0

# 向量数据库配置
MILVUS_HOST=localhost
MILVUS_PORT=19530

# LLM 配置
LLM_PROVIDER=openai          # openai / tongyi / wenxin
LLM_API_KEY=your-api-key
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o

# 嵌入模型配置
EMBEDDING_MODEL=text-embedding-3-small

# 对象存储配置
MINIO_ENDPOINT=localhost:9000
MINIO_ACCESS_KEY=minioadmin
MINIO_SECRET_KEY=minioadmin

# CORS 配置
CORS_ORIGINS=*
```

### 4. 启动服务

**Windows：**
```bash
start.bat
```

**Linux / macOS：**
```bash
chmod +x start.sh
./start.sh
```

或手动启动：

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 5. 访问接口文档

启动成功后，可通过以下地址访问接口文档：

- **Swagger UI**：http://localhost:8000/docs
- **ReDoc**：http://localhost:8000/redoc
- **OpenAPI JSON**：http://localhost:8000/openapi.json
- **健康检查**：http://localhost:8000/health

## 四大 Agent 说明

### 1. 知识问答 Agent（QA Agent）

基于企业知识库的智能问答系统，支持多轮对话和联网搜索。

**核心能力：**
- 知识库检索增强生成（RAG）
- 多轮对话上下文理解
- 联网搜索补充信息
- 会话历史持久化
- 流式输出（SSE）

**适用场景：**
- 企业内部智能客服
- 员工知识查询助手
- 产品文档问答

### 2. 培训考核 Agent（Exam Agent）

AI 驱动的智能考核系统，支持自动批改和人工审核双模式。

**核心能力：**
- 客观题自动判分（单选、多选、判断）
- 主观题 AI 智能批改
- 逐题批改评语
- 人工审核流程（通过 / 修改 / 驳回）
- 成绩统计分析

**适用场景：**
- 企业员工培训考核
- 在线教育考试评分
- 招聘笔试批改

### 3. 招聘初筛 Agent（Resume Agent）

智能简历解析与筛选系统，自动提取简历关键信息并进行岗位匹配。

**核心能力：**
- 多格式简历解析（PDF / DOC / 文本）
- 结构化信息提取（个人信息、教育、工作经历、技能）
- 岗位匹配度评分
- 优势 / 不足分析
- 批量简历筛选

**适用场景：**
- 招聘简历初筛
- 人才库构建
- 简历结构化存储

### 4. AI 初面 Agent（Interview Agent）

自动化 AI 面试系统，模拟真实面试场景，生成面试评估报告。

**核心能力：**
- 基于简历和岗位的定制化面试题
- 多轮对话式面试（自我介绍 -> 技术问题 -> 行为问题 -> 收尾）
- 实时回答评估
- 多维度评分（技术、沟通、学习能力等）
- 完整面试报告生成

**适用场景：**
- 招聘初面自动化
- 大规模校招筛选
- 候选人能力评估

### Pipeline 编排

支持将多个 Agent 串联成完整业务流程，如招聘全链路：

```
简历上传 → 简历初筛 → AI 初面 → 综合报告 → 推荐排序
```

**核心能力：**
- 可视化流程编排
- 异步批量处理
- 进度实时查询
- 完成回调通知
- 失败重试机制

## 接口列表

所有接口统一前缀：`/api/v1`

### 知识问答（/qa）

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/qa/chat` | 非流式问答 |
| POST | `/qa/chat/stream` | 流式问答（SSE） |
| GET | `/qa/history/{session_id}` | 获取会话历史 |

### 培训考核（/exam）

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/exam/submit` | 提交试卷开始批改 |
| GET | `/exam/{exam_id}` | 查询批改状态和结果 |
| POST | `/exam/{exam_id}/review` | 人工审核 |
| GET | `/exam/list` | 获取考核列表（分页） |

### 招聘初筛（/resume）

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/resume/upload` | 上传简历文件 |
| POST | `/resume/analyze` | 分析简历（文本/URL） |
| GET | `/resume/{resume_id}` | 获取分析结果 |

### AI 初面（/interview）

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/interview/start` | 开始面试 |
| POST | `/interview/{interview_id}/chat` | 面试对话 |
| POST | `/interview/{interview_id}/end` | 结束面试，生成报告 |
| GET | `/interview/{interview_id}` | 获取面试状态 |

### Pipeline 编排（/pipeline）

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/pipeline/recruitment` | 启动招聘全链路流水线 |
| GET | `/pipeline/{pipeline_id}` | 获取流水线状态和结果 |

### 统一响应格式

所有接口返回统一格式：

```json
{
  "code": 0,
  "message": "success",
  "data": { ... }
}
```

- `code`：状态码，0 表示成功，非 0 表示失败
- `message`：响应消息
- `data`：响应数据，失败时可能为错误详情

## 目录结构

```
Agent-Demo/
├── app/
│   ├── __init__.py              # 应用包初始化
│   ├── api/                     # API 接口层
│   │   ├── __init__.py
│   │   └── v1/                  # v1 版本 API
│   │       ├── __init__.py      # 路由注册
│   │       ├── qa.py            # 知识问答接口
│   │       ├── exam.py          # 培训考核接口
│   │       ├── resume.py        # 招聘初筛接口
│   │       ├── interview.py     # AI初面接口
│   │       └── pipeline.py      # Pipeline接口
│   ├── schemas/                 # 数据模型层
│   │   ├── __init__.py
│   │   ├── common.py            # 通用响应模型
│   │   ├── qa.py                # 问答相关 schema
│   │   ├── exam.py              # 考核相关 schema
│   │   ├── resume.py            # 初筛相关 schema
│   │   └── interview.py         # 初面相关 schema
│   ├── orchestrator/            # 编排层（需自行实现）
│   │   ├── __init__.py
│   │   ├── qa_orchestrator.py
│   │   ├── exam_orchestrator.py
│   │   ├── resume_orchestrator.py
│   │   ├── interview_orchestrator.py
│   │   └── pipeline_orchestrator.py
│   ├── agents/                  # Agent 层（需自行实现）
│   │   ├── __init__.py
│   │   ├── qa_agent.py
│   │   ├── exam_agent.py
│   │   ├── resume_agent.py
│   │   └── interview_agent.py
│   └── services/                # 服务层（需自行实现）
│       ├── __init__.py
│       ├── llm_service.py
│       ├── vector_service.py
│       ├── storage_service.py
│       └── ...
├── docker/                      # Docker 配置
│   └── docker-compose.yml
├── main.py                      # FastAPI 应用入口
├── start.bat                    # Windows 启动脚本
├── start.sh                     # Linux 启动脚本
├── requirements.txt             # Python 依赖
├── .env.example                 # 环境变量示例
├── .gitignore                   # Git 忽略文件
└── README.md                    # 项目说明文档
```

## 常见问题

### Q1: 启动时提示 orchestrator 模块不存在？

A: 当前项目仅包含 API 接口层和 Schema 定义，orchestrator 层和 Agent 层需要根据实际业务需求实现。在未实现前，接口会返回 Mock 数据用于前端联调。

### Q2: 如何接入自己的大语言模型？

A: 在 `app/services/llm_service.py` 中实现 LLM 服务抽象类，支持 OpenAI 兼容接口、通义千问、文心一言等主流模型，通过环境变量 `LLM_PROVIDER` 切换。

### Q3: 流式接口如何调用？

A: 流式接口使用 Server-Sent Events (SSE) 协议，前端可使用 EventSource 或 fetch + ReadableStream 接收数据。事件类型包括 `start`、`delta`、`end`、`error`。

### Q4: 如何部署到生产环境？

A: 推荐使用 Docker + Gunicorn + Uvicorn Workers 部署：

```bash
docker build -t agent-demo .
docker run -p 8000:8000 --env-file .env agent-demo
```

或使用 K8s 部署，配合 HPA 实现自动扩缩容。

### Q5: 支持多租户吗？

A: 支持。所有接口都要求传入 `tenant_id`，数据按租户隔离。可在中间件层实现租户鉴权。

### Q6: 接口报 422 错误是什么原因？

A: 422 表示请求参数校验失败，请检查请求体字段是否符合 Schema 定义。错误响应的 `data.errors` 字段会列出具体校验错误信息。

---

## License

MIT License

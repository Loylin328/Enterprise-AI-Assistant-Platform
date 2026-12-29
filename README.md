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

确保 Docker 和 Docker Compose 已安装，在项目根目录执行一条命令即可启动项目所需的全部中间件（业务中间件 5 个 + Langfuse 可观测性栈 7 个，共 12 个容器）：

```bash
docker compose up -d
docker compose ps
```

`docker-compose.yml` 中所有镜像均使用 VM 本地已有 tag，不依赖外网拉取：

| 服务 | 镜像 | 端口 | 说明 |
|------|------|------|------|
| postgres | `postgres:15-alpine` | 5432 | 业务关系库（库名 `agentdemo`） |
| redis | `redis:7.2` | 6379 | 缓存 / 会话 |
| minio | `quay.io/minio/minio:RELEASE.2025-06-13T11-33-47Z` | 9000 / 9001 | 对象存储及控制台 |
| etcd + minio-milvus + milvus | `quay.io/coreos/etcd:v3.5.5`、`milvusdb/milvus:v2.6.6` | 19530 / 9091 | 向量数据库（Milvus 首次启动约需 30–90 秒） |
| langfuse + worker | `langfuse/langfuse:3`、`langfuse/langfuse-worker:3` | 3000 | 可观测性 Web / 异步入库 |
| langfuse-postgres / clickhouse / redis / minio | `postgres:15-alpine`、`clickhouse/clickhouse-server:24.8`、`redis:7.2`、MinIO 2025-06-13 | 9002（MinIO 控制台） | Langfuse v3 独立依赖栈，与业务中间件隔离 |

首次启动后需创建 Langfuse 存储桶：访问 `http://192.168.88.101:9002`（账号 `langfuse` / 密码 `langfuse123`）→ Buckets → Create Bucket → 名称 `langfuse`。

可选：需要问答 Agent 命中真实知识库时，在能加载本地 BGE 模型的环境执行：

```bash
python scripts/seed_knowledge_base.py
```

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

主要配置项（完整列表见 `.env.example`）：

```env
# 应用配置
APP_ENV=local
APP_PORT=8000

# 业务 PostgreSQL
DB_HOST=192.168.88.101
DB_PORT=5432
DB_NAME=agentdemo
DB_USER=agentdemo
DB_PASSWORD=agentdemo123

# Redis / Milvus / MinIO
REDIS_HOST=192.168.88.101
MILVUS_HOST=192.168.88.101
MILVUS_PORT=19530
MINIO_ENDPOINT=192.168.88.101:9000

# 大模型（OpenAI 兼容接口）
LLM_API_KEY=your-api-key-here
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_MODEL_CHAT=deepseek-flash
LLM_MODEL_CODE=deepseek-flash

# 分类器与可观测性
CLASSIFIER_MODEL_PATH=app/models/classifier/query-classifier-4class
LANGFUSE_HOST=192.168.88.101:3000
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_ENABLED=true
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

A: 项目已包含完整的 `app/orchestrator.py` 编排层与各 Agent 实现。如出现导入错误，请确认在项目根目录启动且已安装 `requirements.txt` 依赖。

### Q2: 如何接入自己的大语言模型？

A: 使用 OpenAI 兼容接口，通过 `.env` 中的 `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL_CHAT`、`LLM_MODEL_CODE` 配置即可切换模型服务（见 `app/core/llm_factory.py`）。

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

## 可观测性与 Langfuse

平台通过 Langfuse 实现 LLM 调用链路追踪，并内置 Token 用量与成本统计，两者相互独立、互不阻塞：

- **Langfuse v3 独立栈**：`docker-compose.yml` 中的 `langfuse`（Web，端口 `3000`）与 `langfuse-worker`（异步消费队列写入 ClickHouse），依赖独立的 `langfuse-postgres`、`langfuse-clickhouse`、`langfuse-redis`、`langfuse-minio`（控制台端口 `9002`），与业务中间件完全隔离。首次启动需在 `http://192.168.88.101:9002` 用 `langfuse / langfuse123` 创建名为 `langfuse` 的桶。
- **服务端部署参数**：`LANGFUSE_ENCRYPTION_KEY`（64 位十六进制，`openssl rand -hex 32` 生成）、`LANGFUSE_NEXTAUTH_SECRET`、`LANGFUSE_SALT`、`CLICKHOUSE_PASSWORD`、`LANGFUSE_POSTGRES_*`（均有默认值，生产环境需替换）。
- **后端接入变量**：`LANGFUSE_HOST` / `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_ENABLED`（见 `.env.example` 与 `app/config.py`），Key 在 Langfuse 控制台创建 Organization / Project 后生成。
- **埋点实现**：`app/core/observability.py` 懒加载 Langfuse 客户端，`get_langfuse_callbacks()` 返回 LangChain `CallbackHandler`；`app/orchestrator.py` 的 `_graph_config()` 为每次 LangGraph 调用注入 `callbacks`、`run_name` 及 `metadata`（`agent_type`、`agent_thread_id`），从而按 Agent 与线程记录调用链、Prompt/Response、耗时和 Token。
- **自动降级**：未配置 Key、初始化失败或显式关闭时自动返回空回调列表，仅保留本地 Token 统计（`llm_factory.py` 统一挂载用量回调），不影响业务主流程。
- **查看方式**：配置好 Key 并重启服务后，发起一次 QA / 简历 / 考核请求，在 Langfuse 控制台 **Tracing → Traces** 中即可看到对应 `run_name`（如 `qa_agent`）的完整链路。

---

## 评测与性能基准

评测脚本位于 `scripts/eval/`，支持对运行中的服务执行端到端评测（默认 `http://127.0.0.1:8000`，可用 `--base-url` 指定）：

```bash
python scripts/eval/eval_normal.py      # 正常链路（QA / 简历 / 考核 / 初面 / Pipeline）
python scripts/eval/eval_boundary.py    # 边界输入与参数校验
python scripts/eval/eval_fault.py       # 重试、熔断与降级
python scripts/eval/eval_performance.py --n 10   # 并行 / 串行六维评分基准
```

**近期实测结果（N=10，完整数据见 `scripts/eval/benchmark_results.json`）：**

| 指标 | 并行（parallel） | 串行（serial） |
|------|------------------|----------------|
| 样本数 N | 10 | 10 |
| 中位时延 | 13.02 s | 25.38 s |
| P95 时延 | 15.62 s | 28.83 s |
| 最小 / 最大 | 12.10 s / 15.62 s | 20.73 s / 28.83 s |
| 失败率 | 0% | 0% |
| 平均 token/份 | 15,538（输入 11,646 / 输出 3,892） | 15,403（输入 11,605 / 输出 3,798） |
| 平均成本/份 | ¥0.0544 | ¥0.0536 |

并行相对串行：中位时延下降 **48.7%**，加速约 **1.95×**，token 与成本基本持平。

四类 Query 分类器（GENERAL / PRECISE / VAGUE / BROAD）训练集 784 条，测试集准确率 **0.9079**，宏平均 F1 **0.8924**。

---

## License

MIT License

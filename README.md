# Agent-Demo 智能体平台

基于 FastAPI 构建的企业级 AI 智能体平台，包含四大核心智能体：知识问答、培训考核、招聘初筛、AI 初面，以及 Pipeline 编排能力。

## 项目简介

Agent-Demo 是一个面向企业场景的 AI 智能体平台，旨在通过大语言模型技术提升企业运营效率。平台覆盖企业培训、人才招聘等核心场景，提供标准化的 API 接口，支持多租户隔离，可快速集成到现有业务系统中。

## 技术栈

| 类别 | 技术 | 说明 |
|------|------|------|
| 后端框架 | FastAPI + Uvicorn | 异步接口、SSE 流式输出 |
| 编排 | LangGraph | StateGraph、条件路由、MemorySaver、interrupt 人工审核 |
| 大语言模型 | OpenAI 兼容接口 | 通义千问 / DeepSeek 等，按场景切换 chat / code 模型 |
| 向量检索 | Milvus + BGE-M3 + BGE-Reranker-v2-m3 | 稠密 + 稀疏混合检索、重排与置信度判断 |
| Query 路由 | MiniLM 四分类 + 规则 + LLM 兜底 | GENERAL / PRECISE / VAGUE / BROAD |
| 工具协议 | MCP（stdio） | 联网搜索、知识库检索两个独立工具服务，超时自动降级 |
| 协议互操作 | A2A（Agent-to-Agent） | 方案 A 进程内协议门面：Agent Card + JSON-RPC 2.0，支持 message/send、message/stream(SSE)、tasks/get、tasks/cancel |
| 可观测 | Langfuse v3 + 本地 Token 统计 | Trace 链路、Token 与成本估算 |
| 关系数据库 | PostgreSQL | 启动自动建表；运行期会话状态由 MemorySaver 维护 |
| 缓存 | Redis | 随 compose 启动，主流程未强依赖 |
| 容器化 | Docker Compose | 业务中间件 + Langfuse 独立栈共 12 个容器 |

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
- 联网搜索补充信息（通过 MCP 协议调用 web_search 工具）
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

## MCP 工具接入

平台通过 MCP（Model Context Protocol）把外部工具以独立 Server 进程的方式接入 Agent，客户端实现见 `app/core/mcp_client.py`：

- **MCP Server**（`app/mcp_server/`，stdio 传输）：
  - `web_search_server.py`：`web_search` / `fetch_webpage` / `search_suggestions` 三个工具；搜索引擎由 `SEARCH_ENGINE` 选择，支持 DuckDuckGo（默认，免 Key）、Tavily（质量更稳，需 `TAVILY_API_KEY`）、Bing、Google；
  - `knowledge_base_server.py`：`knowledge_search` / `get_document_detail` 两个工具，复用项目内 BGE-M3 + Milvus 的稠密/稀疏混合检索，与 QA 直连检索口径一致。
- **MCP Client**：进程内单例。`main.py` lifespan 以子进程方式拉起所需 Server（`python -m app.mcp_server.xxx`），初始化 `ClientSession` 并提供 `list_tools` / `call_tool`；调用带超时（默认 15s），工具结果统一解码为 Python 对象（兼容 list / dict / 空结果），Server 未启用、启动失败、超时或工具报错时返回 `None`，交业务层降级，不阻塞主流程；应用关闭时逆序释放连接。
- **QA 接入点**：
  - `web_search_fallback_node`：`enable_web_search=true` 且问题被分类为 `GENERAL` 或知识库检索低置信度时，经 MCP 调用 `web_search`，结果归一化为 `[{title, url, snippet}]` 注入提示词（回答模式 `web_augmented`）；未开启、无结果或调用失败时返回空并标记 `fallback_used`，走 LLM 直答；
  - `_do_search`：当 `QA_RETRIEVAL_BACKEND=mcp` 时经 `knowledge_search` 检索，失败自动回退到进程内 Milvus 直连（默认 `milvus`）。
- **配置项**（`.env`）：
  - `MCP_ENABLED=true`（总开关）、`MCP_TIMEOUT_SECONDS=15.0`、`QA_RETRIEVAL_BACKEND=milvus|mcp`；
  - `SEARCH_ENGINE=duckduckgo|tavily|bing|google`、`TAVILY_API_KEY=tvly-...`。
- **依赖**：`mcp>=2.0.0`；联网搜索需 `ddgs`（DuckDuckGo）或 `tavily-python`（Tavily），未安装或网络不可达时自动降级。
- **验证**：
  - `python scripts/test_mcp.py`：启动 Client → 列出工具 → 调用工具 → 校验结果解码、未连接 Server 返回 `None`、QA 节点开关与降级（**6/6 通过**）；
  - 接口实测：`帮我查一下最新的AI新闻`（`enable_web_search=true`）→ 分类为 `GENERAL` → MCP 调用 `web_search` 返回 5 条结果 → 回答日志 `mode=web_augmented`；
  - Tavily Key 无效或超时时，日志会打印 `Tavily search failed` / `mcp.call_timeout`，随后降级（如 DuckDuckGo 或 LLM 直答），业务不中断。

---

## A2A 协议接入（方案 A）

平台按 A2A（Agent-to-Agent）协议把四个 Agent 暴露为可互操作服务。**方案 A** 不拆分独立进程，而是在现有 FastAPI 进程内挂载协议门面（`app/a2a/`），协议格式与独立部署一致，外部客户端可直接发现与调用；后续如需拆分为独立服务，只需把同一套门面迁出。

- **端点**：
  - `GET /a2a/agents`：列出全部 Agent Card（自定义发现入口）；
  - `GET /a2a/{agent}/.well-known/agent-card.json`：标准 Agent Card（兼容 `agent.json`），包含 `name / description / url / version / protocolVersion / capabilities.streaming / skills` 等；
  - `POST /a2a/{agent}`：JSON-RPC 2.0 端点（`agent` ∈ `qa / exam / resume / interview`）。
- **JSON-RPC 方法**：
  - `message/send`：发送消息返回 `Task`；`configuration.blocking=false` 时立即返回 `submitted`，后台异步执行；
  - `message/stream`：SSE 返回 `task` → `status-update(working)` → `artifact-update` → `status-update(final)`；
  - `tasks/get`：查询任务状态与产物；`tasks/cancel`：取消未结束任务（已取消状态不会被后台执行覆盖）。
- **任务状态**：`submitted → working → completed / failed / canceled / input-required`。产物通过 `artifacts[].parts` 返回，`text` 为摘要、`data` 为结构化结果。
- **Agent 输入映射**（消息 `text` + `metadata`，也接受 `data` part）：
  - `qa`：`text` 为问题；`metadata` 可传 `tenant_id / user_id / session_id / enable_web_search`；
  - `resume`：`text` 为简历文本（或 `metadata.resume_text`）；`metadata.target_position / scoring_mode`；
  - `interview`：`text` 为回答；首轮 `metadata.start=true`；`metadata` 可传 `interview_id / candidate_id / candidate_name / position / resume_data / resume_score`；
  - `exam`：`metadata.exam_data`（或 JSON 文本 `{questions:[...]}` / `{answers:[...]}`）；AI 预批改后在人工审核节点挂起，任务状态返回 **`input-required`**；客户端用同一 `taskId` 追加消息并在 `metadata.review_decision` 提交 `{"action":"approve|modify|reject", ...}`，服务端恢复 LangGraph 中断并完成发布。
- **Pipeline 远程调用**：`A2A_REMOTE_AGENTS` 为 JSON 映射（如 `{"interview":"http://127.0.0.1:8000/a2a/interview"}`）。命中时招聘 Pipeline 的初面阶段经 `A2AClient` 走 A2A 调用，返回 `interview_transport="a2a"`；远程调用失败自动回退本地直调（`local_fallback` 并记录 `interview_a2a_error`），不阻塞主流程。
- **配置项**（`.env`）：`A2A_ENABLED`、`A2A_PUBLIC_BASE_URL`（写入 Agent Card 的对外基址）、`A2A_REMOTE_AGENTS`、`A2A_TIMEOUT_SECONDS`、`A2A_AUTH_TOKEN`（非空时 `POST /a2a/{agent}` 需携带 `Authorization: Bearer <token>`）。
- **验证**：`python scripts/test_a2a.py [base_url]` —— 4 个 Agent Card、QA `message/send` 与 `tasks/get`、SSE 流式、任务取消、Exam `input-required → 审核恢复`、Resume 六维评分、Interview 首轮开场、未知 method 错误码，实测 **14/14 通过**；`A2A_REMOTE_AGENTS` 配置后招聘 Pipeline 初面实测 `interview_transport=a2a`。
- **实现说明**：协议层为自实现 JSON-RPC + SSE（不依赖 `a2a-sdk`），任务表为进程内存储（单实例，方案 A）；未实现 push notifications 与 `tasks/resubscribe`。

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

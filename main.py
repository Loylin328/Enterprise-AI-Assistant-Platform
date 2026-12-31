"""
FastAPI 应用入口
==============
企业智能助手平台 - 四大 Agent 系统

启动方式：
    开发：python main.py
    生产：uvicorn main:app --host 0.0.0.0 --port 8000
"""

import os
import sys
import asyncio
from contextlib import asynccontextmanager

# Windows 下 psycopg 需要 SelectorEventLoop（Proactor 不兼容）
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.exceptions import RequestValidationError
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import get_settings
from app.api.v1 import api_router
from app.a2a.server import router as a2a_router
from app.schemas.common import error_response
import os

settings = get_settings()


# ═══════════════════════════════════════════════════════════════
# 生命周期管理
# ═══════════════════════════════════════════════════════════════

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期钩子：启动时初始化，关闭时清理"""

    # ── 启动阶段 ──
    from app.core.logger import configure_logging, get_logger
    configure_logging()
    logger = get_logger(__name__)
    logger.info("app.starting", env=settings.app_env, port=settings.app_port)

    # 初始化数据库连接池（失败不影响启动，降级处理）
    try:
        from app.db.database import init_db
        await init_db()
        logger.info("app.db_initialized")
    except Exception as e:
        logger.warning("app.db_init_failed", error=str(e))

    # 并行预热三个本地模型（首次加载慢，提前热好，避免首个请求卡顿）
    try:
        loop = asyncio.get_running_loop()

        def warm_reranker():
            from app.core.reranker import BGEReranker
            BGEReranker.get_instance()

        def warm_classifier():
            from app.core.query_classifier import QueryClassifier
            QueryClassifier.get_instance()

        def warm_embedder():
            from app.vector.milvus_client import BGEMEmbedder
            BGEMEmbedder.get_instance()

        await asyncio.gather(
            loop.run_in_executor(None, warm_reranker),
            loop.run_in_executor(None, warm_classifier),
            loop.run_in_executor(None, warm_embedder),
        )
        logger.info("app.local_models_warmed_up")
    except Exception as e:
        logger.warning("app.model_warmup_failed", error=str(e))

    # 拉起 MCP 工具服务（stdio 子进程），失败不影响主流程（QA 会自动降级）
    try:
        from app.core.mcp_client import get_mcp_client
        await get_mcp_client().start()
        logger.info(
            "app.mcp_ready",
            servers=get_mcp_client().available_servers(),
        )
    except Exception as e:
        logger.warning("app.mcp_start_failed", error=str(e))

    logger.info("app.started", port=settings.app_port)
    yield
    # ── 关闭阶段 ──
    logger.info("app.shutting_down")
    try:
        from app.core.mcp_client import get_mcp_client
        await get_mcp_client().close()
    except Exception as e:
        logger.warning("app.mcp_close_failed", error=str(e))


# ═══════════════════════════════════════════════════════════════
# 创建 FastAPI 应用
# ═══════════════════════════════════════════════════════════════

app = FastAPI(
    title="企业智能助手平台",
    description="基于 LangGraph 的四大智能体系统：知识问答、培训考核、招聘初筛、AI 初面",
    version="1.5.4",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)


# ═══════════════════════════════════════════════════════════════
# CORS 中间件
# ═══════════════════════════════════════════════════════════════

cors_origins = os.getenv("CORS_ORIGINS", "*").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ═══════════════════════════════════════════════════════════════
# 注册路由
# ═══════════════════════════════════════════════════════════════

app.include_router(api_router)
# A2A 协议（方案 A：进程内协议门面，Agent Card + JSON-RPC）
# 始终挂载，A2A_ENABLED=false 时由路由层统一返回 503
app.include_router(a2a_router)


# ═══════════════════════════════════════════════════════════════
# 静态文件（前端页面）
# ═══════════════════════════════════════════════════════════════

_static_dir = os.path.join(os.path.dirname(__file__), "app", "static")
if os.path.isdir(_static_dir):
    app.mount("/static", StaticFiles(directory=_static_dir), name="static")

    @app.get("/chat", summary="前端对话页面")
    async def chat_page():
        """类 ChatGPT 的前端对话界面（禁用缓存，确保前端改动立即生效）"""
        return FileResponse(
            os.path.join(_static_dir, "index.html"),
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
                "Expires": "0",
            },
        )


# ═══════════════════════════════════════════════════════════════
# 全局异常处理器
# ═══════════════════════════════════════════════════════════════

@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    """统一处理 HTTP 异常，转换为统一响应格式"""
    detail = exc.detail
    if isinstance(detail, dict):
        code = detail.get("code", exc.status_code)
        message = detail.get("message", str(exc.detail))
        data = detail.get("data")
    else:
        code = exc.status_code
        message = str(detail)
        data = None

    return JSONResponse(
        status_code=exc.status_code,
        content={"code": code, "message": message, "data": data},
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """统一处理请求参数校验异常"""
    errors = []
    for err in exc.errors():
        errors.append({
            "field": ".".join(str(loc) for loc in err["loc"]),
            "message": err["msg"],
            "type": err["type"],
        })

    return JSONResponse(
        status_code=422,
        content={
            "code": 422,
            "message": "请求参数校验失败",
            "data": {"errors": errors},
        },
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """全局异常捕获，兜底处理"""
    return JSONResponse(
        status_code=500,
        content={
            "code": 500,
            "message": "服务器内部错误",
            "data": {"detail": str(exc)} if settings.app_debug else None,
        },
    )


# ═══════════════════════════════════════════════════════════════
# 健康检查
# ═══════════════════════════════════════════════════════════════

@app.get("/health", summary="健康检查")
async def health_check():
    """服务健康检查接口"""
    return {"code": 0, "message": "success", "data": {"status": "healthy"}}


@app.get("/", summary="根路径")
async def root():
    """根路径，返回服务基本信息"""
    return {
        "code": 0,
        "message": "success",
        "data": {
            "name": "企业智能助手平台",
            "version": "1.0.0",
            "agents": ["知识问答", "培训考核", "招聘初筛", "AI 初面"],
            "docs": "/docs",
        },
    }


# ═══════════════════════════════════════════════════════════════
# 启动入口
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.app_debug,
    )

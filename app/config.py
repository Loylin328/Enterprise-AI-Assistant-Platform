# app/config.py
# 全项目唯一的「配置中心」：从 .env 读取所有配置项，供任何模块取用。
import os
from functools import lru_cache

from pydantic_settings import BaseSettings


def get_project_root() -> str:
    """获取工程根目录：基于当前文件的绝对路径，向上推导工程根目录"""
    current_file = os.path.abspath(__file__)
    current_dir = os.path.dirname(current_file)
    project_root = os.path.dirname(current_dir)
    return project_root


def get_abs_path(relative_path: str) -> str:
    """将工程内的相对路径转为绝对路径（统一路径基准）
    :param relative_path: 相对于工程根目录的路径
    :return: 绝对路径"""
    project_root = get_project_root()
    return os.path.normpath(os.path.join(project_root, relative_path))


class Settings(BaseSettings):
    """配置模型：每个类属性对应 .env 里的一项配置。
    继承 BaseSettings 自动把同名（大小写不敏感）的配置读进来并做类型校验。
    先读配置文件，读不到就用默认值"""

    # ── 应用基础配置 ──
    app_env: str = "local"
    app_debug: bool = False
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"
    log_path: str = get_abs_path("logs")
    default_tenant_id: str = "tenant_default"

    # ── PostgreSQL 数据库 ──
    db_host: str = "192.168.88.101"
    db_port: int = 5432
    db_name: str = "agentdemo"
    db_user: str = "agentdemo"
    db_password: str = "agentdemo123"

    @property
    def database_url(self) -> str:
        """拼接 SQLAlchemy 异步连接串（asyncpg 驱动）"""
        return (
            f"postgresql+asyncpg://"
            f"{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )

    # ── Milvus 向量库 ──
    milvus_host: str = "192.168.88.101"
    milvus_port: int = 19530
    milvus_db_name: str = "agentdemo"
    milvus_collection_name: str = "knowledge_base"

    # ── Redis 缓存 ──
    redis_host: str = "192.168.88.101"
    redis_port: int = 6379
    redis_password: str = "redis123"
    redis_db: int = 0

    @property
    def redis_url(self) -> str:
        """拼接 Redis 连接串"""
        if self.redis_password:
            return (
                f"redis://:{self.redis_password}"
                f"@{self.redis_host}:{self.redis_port}/{self.redis_db}"
            )
        return f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db}"

    # ── MinIO 对象存储 ──
    minio_endpoint: str = "192.168.88.101:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin123"
    minio_bucket_name: str = "agent-demo"
    minio_secure: bool = False

    # ── Langfuse 可观测性 ──
    langfuse_host: str = "192.168.88.101:3000"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""

    # ── 大模型（OpenAI 兼容接口） ──
    llm_api_key: str = ""
    llm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    llm_model_chat: str = "deepseek-flash"
    llm_model_code: str = "deepseek-flash"

    # ── 本地模型权重路径（相对项目根目录） ──
    bge_m3_model_path: str = "app/models/embedding/bge-m3"
    reranker_model_path: str = "app/models/reranker/bge-reranker-v2-m3"
    classifier_model_path: str = "app/models/classifier/query-classifier-4class"
    classifier_base_model_path: str = "app/models/classifier/all-MiniLM-L6-v2"

    # ── 代码评测服务（实操题） ──
    # 留空则使用本地子进程安全执行学员代码
    code_eval_service_url: str = ""
    code_eval_timeout_seconds: float = 5.0

    # ── MCP 工具接入（stdio 方式拉起 app/mcp_server 下的 MCP Server） ──
    # 关闭后 QA 不调用 MCP 工具，直接走业务降级（直答）
    mcp_enabled: bool = True
    mcp_timeout_seconds: float = 15.0
    # QA 知识库检索后端：milvus（进程内直连默认） / mcp（经知识库 MCP Server）
    qa_retrieval_backend: str = "milvus"

    # ── 联网搜索（MCP web_search 工具使用的搜索引擎） ──
    # duckduckgo（默认，免 Key） / tavily / bing / google
    search_engine: str = "duckduckgo"
    tavily_api_key: str = ""
    bing_api_key: str = ""
    google_api_key: str = ""
    google_cx: str = ""

    # ── A2A 协议（Agent-to-Agent，方案 A：进程内协议门面） ──
    # 关闭后 /a2a 路由统一返回 503
    a2a_enabled: bool = True
    # 写入 Agent Card 的对外访问基址（部署时改为实际地址）
    a2a_public_base_url: str = "http://127.0.0.1:8000"
    # 远程 Agent 映射（JSON），如 {"interview": "http://127.0.0.1:8000/a2a/interview"}
    # 命中时 Pipeline 通过 A2A Client 远程调用对应 Agent，失败自动回退本地直调
    a2a_remote_agents: str = ""
    # A2A 调用超时（秒）
    a2a_timeout_seconds: float = 180.0
    # 可选鉴权：设置后 POST /a2a/{agent} 需携带 Authorization: Bearer <token>
    a2a_auth_token: str = ""

    # ── 简历六维评分执行模式：parallel（并行） / serial（串行，用于基准对比） ──
    resume_scoring_mode: str = "parallel"

    # ── Langfuse 可观测性开关（未配置 KEY 时自动降级为本地统计） ──
    langfuse_enabled: bool = True

    # ── JWT 认证 ──
    jwt_secret_key: str = "change-me-in-production"
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = 10080

    class Config:
        """Pydantic 元配置：告诉 BaseSettings 该怎么读取配置"""
        env_file = get_abs_path(".env")
        env_file_encoding = "utf-8"
        case_sensitive = False
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    """获取全局唯一配置对象。任何模块要用配置，都调用这个函数。"""
    return Settings()


if __name__ == '__main__':
    # 直接运行进行测试
    s = get_settings()
    print("db_host:", s.db_host)
    print("database_url:", s.database_url)
    print("milvus_host:", s.milvus_host)
    print("redis_url:", s.redis_url)
    print("两次 get_settings 是同一对象(lru_cache):",
          get_settings() is get_settings())

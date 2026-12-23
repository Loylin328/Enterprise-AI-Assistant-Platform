# app/db/database.py
# SQLAlchemy 异步数据库会话管理
# 提供：Engine、AsyncSessionFactory、Base 模型基类、生命周期管理

from typing import AsyncGenerator
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    create_async_engine,
    async_sessionmaker,
)
from sqlalchemy.orm import declarative_base

from app.config import get_settings
from app.core.logger import get_logger

logger = get_logger(__name__)

settings = get_settings()

# ── 异步 Engine ──────────────────────────────────────────
# pool_size: 连接池大小
# max_overflow: 超出 pool_size 后的最大连接数
# pool_pre_ping: 每次取连接前先 ping 一下，防止连接失效
engine = create_async_engine(
    settings.database_url,
    echo=settings.app_debug,        # 调试模式下打印 SQL
    pool_size=10,                   # 连接池大小
    max_overflow=20,                # 最大溢出连接数
    pool_pre_ping=True,             # 连接前自动探测
    pool_recycle=3600,              # 1 小时后回收连接
)

# ── 异步会话工厂 ─────────────────────────────────────────
# expire_on_commit=False：提交后不立即过期，避免再次访问属性时报错
AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)

# ── ORM 模型基类 ─────────────────────────────────────────
# 所有数据模型都继承这个 Base
Base = declarative_base()


# ── 依赖注入：获取数据库会话 ──────────────────────────────
async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI 依赖注入用：每个请求一个独立的数据库会话。
    请求结束后自动关闭会话。

    用法：
        @app.get("/items")
        async def list_items(db: AsyncSession = Depends(get_db)):
            ...
    """
    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()


# ── 生命周期管理 ─────────────────────────────────────────

async def init_db() -> None:
    """应用启动时初始化数据库（验证连接）。
    实际建表应由 Alembic 迁移管理，这里只做连通性检查。"""
    try:
        async with engine.begin() as conn:
            # 简单的连通性测试
            from sqlalchemy import text
            await conn.execute(text("SELECT 1"))
        logger.info("db.connection_ok", host=settings.db_host)
    except Exception as e:
        logger.error("db.connection_failed", error=str(e))
        raise


async def close_db() -> None:
    """应用关闭时释放数据库连接池。"""
    await engine.dispose()
    logger.info("db.engine_disposed")


if __name__ == '__main__':
    # 测试数据库连接
    import asyncio

    async def main():
        try:
            await init_db()
            print("数据库连接成功")
        except Exception as e:
            print(f"数据库连接失败: {e}")
        finally:
            await close_db()

    asyncio.run(main())

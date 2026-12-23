# app/core/logger.py
# 全项目的结构化日志工具：在标准库 logging 之上做一层包装，
# 支持「事件名 + 键值对」的结构化日志写法。

import logging
from logging.handlers import RotatingFileHandler
import os
import sys

from app.config import get_settings


class _Logger:
    """日志包装类
    作用：让我们能用 logger.info("事件名", key=value) 这种结构化写法，
    而不必每次手动拼字符串。内部仍委托给标准库 logging 真正输出。"""

    def __init__(self, name: str):
        self._log = logging.getLogger(name)

    def _fmt(self, event: str, **kw) -> str:
        """内部方法：把「事件名+关键字参数」格式化成一行可读字符串。
        例：_fmt("user.login", user_id="u1") → "user.login | user_id='u1'"""
        if kw:
            return event + " | " + " ".join(
                f"{k}={v!r}" for k, v in kw.items()
            )
        return event

    def debug(self, event: str, **kw):
        """DEBUG 级别（最详细，调试用）"""
        self._log.debug(self._fmt(event, **kw))

    def info(self, event: str, *args, **kw):
        """INFO 级别（常规信息）
        兼容两种写法：
        ① logger.info("事件", key=value)
        ② logger.info("模板 %s", 值)"""
        if args:
            self._log.info(event, *args)
        else:
            self._log.info(self._fmt(event, **kw))

    def warning(self, event: str, *args, **kw):
        """WARNING 级别（警告：不影响运行但需注意）"""
        if args:
            self._log.warning(event, *args)
        else:
            self._log.warning(self._fmt(event, **kw))

    def error(self, event: str, **kw):
        """ERROR 级别（错误）
        支持传 exc_info=True: 把异常堆栈一并打印"""
        exc_info = kw.pop("exc_info", False)
        self._log.error(self._fmt(event, **kw), exc_info=exc_info)

    def critical(self, event: str, **kw):
        """CRITICAL 级别（严重错误）"""
        self._log.critical(self._fmt(event, **kw))


def configure_logging() -> None:
    """全局日志配置函数：整个应用只在启动时调用一次。
    负责设定日志格式、级别，并压低第三方库的噪音日志。"""
    settings = get_settings()
    level = getattr(
        logging, settings.log_level.upper(), logging.INFO
    )

    # 基础配置
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
        level=level,
        force=True,
    )

    # 压低第三方库日志
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)
    logging.getLogger("sqlalchemy.pool").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("transformers").setLevel(logging.WARNING)

    # ── 文件日志：10MB 轮转，保留 3 个备份 ──
    log_dir = settings.log_path
    os.makedirs(log_dir, exist_ok=True)
    file_handler = RotatingFileHandler(
        os.path.join(log_dir, "app.log"),
        maxBytes=10 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    ))
    logging.getLogger().addHandler(file_handler)


def get_logger(name: str) -> _Logger:
    """对外的工厂函数：每个模块用 get_logger(__name__) 拿到自己的日志器。"""
    return _Logger(name)


if __name__ == '__main__':
    configure_logging()
    log = get_logger("demo")
    log.info("user.login", user_id="u1", role="admin")
    log.warning("cache.miss", key="abc")

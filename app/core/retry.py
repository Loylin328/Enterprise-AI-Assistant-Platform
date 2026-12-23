# app/core/retry.py
# 三层兜底机制：自动重试（指数退避）→ Agent级降级 → 系统兜底

import asyncio
from functools import wraps
from typing import Callable, Any, Optional

from app.core.exceptions import (
    LLMAPIError,
    MilvusConnectionError,
    DatabaseConnectionError,
    RedisConnectionError,
    InvalidInputError,
    AuthenticationError,
    AuthorizationError,
)
from app.core.logger import get_logger

logger = get_logger(__name__)

# ── 异常分类 ───────────────────────────────────────────────
# 可重试：多半是短暂故障（网络抖动、超时），重试一下可能就好
RETRYABLE_ERRORS = (
    LLMAPIError,
    MilvusConnectionError,
    DatabaseConnectionError,
    RedisConnectionError,
    TimeoutError,
    ConnectionError,
)
# 不可重试：重试也没用，应立即抛出
NON_RETRYABLE_ERRORS = (
    InvalidInputError,
    AuthenticationError,
    AuthorizationError,
)

MAX_RETRIES = 2              # 最多重试 2 次（首次 + 2 次重试 = 共 3 次尝试）
RETRY_DELAYS = [1.0, 3.0]    # 指数退避：第 1 次等 1s，第 2 次等 3s
TIMEOUT_PER_ATTEMPT = 30.0   # 单次调用最多等 30 秒


def with_retry(module: str = ""):
    """三层兜底装饰器。
    给异步函数套上「重试 → 降级 → 系统兜底」三层保护。

    用法：
        @with_retry(module="qa")
        async def _invoke():
            return await some_async_function()
    """

    def decorator(func: Callable) -> Callable:

        @wraps(func)
        async def wrapper(*args, **kwargs) -> Any:

            # ── 第一层：自动重试（指数退避） ──────────────────
            last_error: Optional[Exception] = None
            for attempt in range(MAX_RETRIES + 1):
                try:
                    # 单次调用超时控制
                    result = await asyncio.wait_for(
                        func(*args, **kwargs),
                        timeout=TIMEOUT_PER_ATTEMPT,
                    )
                    if attempt > 0:
                        logger.info(
                            "retry.succeeded",
                            module=module,
                            attempt=attempt + 1,
                        )
                    return result
                # 不可重试异常：立即抛出
                except NON_RETRYABLE_ERRORS as e:
                    logger.warning(
                        "retry.non_retryable_error",
                        module=module,
                        error=str(e),
                    )
                    raise
                # 其它（可重试）异常
                except Exception as e:
                    last_error = e
                    if attempt < MAX_RETRIES:
                        delay = RETRY_DELAYS[attempt]
                        logger.warning(
                            "retry.attempt_failed",
                            module=module,
                            attempt=attempt + 1,
                            max_retries=MAX_RETRIES,
                            delay=delay,
                            error=str(e),
                        )
                        await asyncio.sleep(delay)
                    else:
                        logger.error(
                            "retry.all_attempts_failed",
                            module=module,
                            error=str(e),
                        )

            # ── 第二层：Agent 级降级 ──────────────────────
            try:
                fallback_result = await AgentFallbackHandler.handle(
                    module=module,
                    original_error=last_error,
                    func=func,
                    args=args,
                    kwargs=kwargs,
                )
                logger.info("retry.fallback_succeeded", module=module)
                return fallback_result
            except Exception as fallback_error:
                logger.error(
                    "retry.fallback_failed",
                    module=module,
                    error=str(fallback_error),
                )

            # ── 第三层：系统级兜底 ────────────────────────
            logger.error(
                "retry.system_fallback",
                module=module,
                original_error=str(last_error),
            )
            return _system_fallback_response(module)

        return wrapper
    return decorator


class AgentFallbackHandler:
    """第二层降级：各模块的专项降级策略。
    业务模块可通过 register() 注册自己的降级函数。"""

    # 模块名 → 降级函数 的映射表
    _fallback_map: dict[str, Callable] = {}

    @classmethod
    def register(cls, module: str, handler: Callable) -> None:
        """注册降级策略。
        :param module: 模块名
        :param handler: 异步降级函数，签名为 async func(error, func, args, kwargs)"""
        cls._fallback_map[module] = handler
        logger.info("retry.fallback_registered", module=module)

    @classmethod
    async def handle(
        cls,
        module: str,
        original_error: Exception,
        func: Callable,
        args: tuple,
        kwargs: dict,
    ) -> Any:
        """根据 module 选择对应的降级策略。"""
        handler = cls._fallback_map.get(module)
        if handler:
            return await handler(original_error, func, args, kwargs)
        # 没有对应降级策略，原样抛出（交给第三层系统兜底）
        raise original_error


def _system_fallback_response(module: str) -> dict:
    """第三层：系统级兜底。
    所有降级都失败后返回它，保证用户始终能收到响应。"""
    messages = {
        "qa": "非常抱歉，智能问答服务暂时不可用，请稍后再试。",
        "chat": "非常抱歉，对话服务暂时不可用，请稍后再试。",
        "search": "非常抱歉，检索服务暂时不可用，请稍后再试。",
    }
    content = messages.get(module, "服务暂时不可用，请稍后再试。")
    return {
        "content": content,
        "fallback_used": True,
        "system_fallback": True,
    }


if __name__ == '__main__':
    # 测试运行
    import asyncio

    RETRY_DELAYS = [0.0, 0.0]  # 测试时把等待调成 0

    @with_retry(module="qa")
    async def ok():
        return "success"

    calls = {"n": 0}

    @with_retry(module="qa")
    async def fail_twice_then_ok():
        calls["n"] += 1
        if calls["n"] < 3:
            raise LLMAPIError("网络抖动")
        return "recovered"

    @with_retry(module="qa")
    async def non_retryable():
        raise InvalidInputError("输入非法")

    @with_retry(module="")
    async def always_fail():
        raise LLMAPIError("一直失败")

    async def main():
        print("① 一次成功:", await ok())
        print("② 失败2次后第3次成功:",
              await fail_twice_then_ok(), "| 总调用次数:", calls["n"])
        try:
            await non_retryable()
        except InvalidInputError as e:
            print("③ 不可重试异常立即抛出:", e)
        r = await always_fail()
        print("④ 全失败→系统兜底: system_fallback =",
              r.get("system_fallback"), "| content =", r["content"])

    asyncio.run(main())

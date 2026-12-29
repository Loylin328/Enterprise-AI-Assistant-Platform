# app/core/observability.py
"""
可观测性模块
============
1. Token 用量统计：通过 LangChain Callback 拦截每一次 LLM 调用，
   记录 prompt/completion/total tokens 与调用次数，供评测脚本、成本核算使用。
2. Langfuse 追踪：配置了 LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY 时，
   自动为每个 Agent 图调用挂载 Langfuse LangChain CallbackHandler，
   记录智能体调用链、LLM 输入输出、耗时与 token 用量；
   未配置或初始化失败时静默降级，不影响主流程。
"""

import threading
from typing import Any, Dict, List, Optional

from langchain_core.callbacks import BaseCallbackHandler

from app.config import get_settings
from app.core.logger import get_logger

logger = get_logger(__name__)


# ──────────────────────────────────────────────────────────────
# Token 用量统计
# ──────────────────────────────────────────────────────────────

class UsageTracker:
    """线程安全的 LLM token 用量累计器。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.prompt_tokens = 0
            self.completion_tokens = 0
            self.total_tokens = 0
            self.llm_calls = 0
            self.llm_errors = 0
            self.by_model: Dict[str, Dict[str, int]] = {}

    def record(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int,
        model: str = "unknown",
    ) -> None:
        with self._lock:
            self.prompt_tokens += int(prompt_tokens or 0)
            self.completion_tokens += int(completion_tokens or 0)
            self.total_tokens += int(total_tokens or 0)
            self.llm_calls += 1
            stat = self.by_model.setdefault(
                model, {"calls": 0, "prompt_tokens": 0,
                        "completion_tokens": 0, "total_tokens": 0})
            stat["calls"] += 1
            stat["prompt_tokens"] += int(prompt_tokens or 0)
            stat["completion_tokens"] += int(completion_tokens or 0)
            stat["total_tokens"] += int(total_tokens or 0)

    def record_error(self) -> None:
        with self._lock:
            self.llm_errors += 1

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "llm_calls": self.llm_calls,
                "llm_errors": self.llm_errors,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
                "by_model": {k: dict(v) for k, v in self.by_model.items()},
            }


_usage_tracker = UsageTracker()


def get_usage_tracker() -> UsageTracker:
    return _usage_tracker


def reset_usage() -> None:
    _usage_tracker.reset()


def get_usage_snapshot() -> Dict[str, Any]:
    return _usage_tracker.snapshot()


def estimate_cost_cny(
    prompt_tokens: int,
    completion_tokens: int,
    input_price_per_m: float = 2.0,
    output_price_per_m: float = 8.0,
) -> float:
    """按单价估算成本（默认 DeepSeek 定价：输入 ¥2/百万 tokens、输出 ¥8/百万 tokens）。"""
    return round(
        prompt_tokens / 1_000_000 * input_price_per_m
        + completion_tokens / 1_000_000 * output_price_per_m,
        6,
    )


class _UsageCallbackHandler(BaseCallbackHandler):
    """拦截 LLM 结束事件，提取 token usage。"""

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        try:
            usage = None
            llm_output = getattr(response, "llm_output", None) or {}
            usage = llm_output.get("token_usage") or llm_output.get("usage")
            model_name = llm_output.get("model_name") or ""

            if not usage:
                generations = getattr(response, "generations", None) or []
                for gen_list in generations:
                    for gen in gen_list or []:
                        msg = getattr(gen, "message", None)
                        meta = getattr(msg, "usage_metadata", None) if msg else None
                        if meta:
                            usage = meta
                            model_name = model_name or getattr(
                                msg, "response_metadata", {}).get("model_name", "")
                            break
                    if usage:
                        break

            if not usage:
                return

            prompt = (usage.get("prompt_tokens")
                      or usage.get("input_tokens") or 0)
            completion = (usage.get("completion_tokens")
                          or usage.get("output_tokens") or 0)
            total = usage.get("total_tokens") or (prompt + completion)
            _usage_tracker.record(prompt, completion, total, model_name or "unknown")
        except Exception as exc:  # 统计失败不影响业务
            logger.debug("usage_callback.failed", error=str(exc))

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        _usage_tracker.record_error()


_usage_callback = _UsageCallbackHandler()


def get_usage_callback() -> BaseCallbackHandler:
    return _usage_callback


# ──────────────────────────────────────────────────────────────
# Langfuse 追踪
# ──────────────────────────────────────────────────────────────

_langfuse_lock = threading.Lock()
_langfuse_client: Any = None
_langfuse_initialized = False


def _normalize_host(host: str) -> str:
    if host and not host.startswith(("http://", "https://")):
        return f"http://{host}"
    return host


def get_langfuse_client() -> Optional[Any]:
    """懒加载 Langfuse 客户端；未配置 KEY 时返回 None。"""
    global _langfuse_client, _langfuse_initialized
    if _langfuse_initialized:
        return _langfuse_client

    with _langfuse_lock:
        if _langfuse_initialized:
            return _langfuse_client
        _langfuse_initialized = True

        settings = get_settings()
        if not settings.langfuse_enabled:
            logger.info("langfuse.disabled_by_config")
            return None
        if not settings.langfuse_public_key or not settings.langfuse_secret_key:
            logger.info("langfuse.disabled_no_keys")
            return None

        try:
            from langfuse import Langfuse

            _langfuse_client = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=_normalize_host(settings.langfuse_host),
            )
            logger.info("langfuse.initialized", host=settings.langfuse_host)
        except Exception as exc:
            logger.warning("langfuse.init_failed", error=str(exc))
            _langfuse_client = None
        return _langfuse_client


def get_langfuse_callbacks(trace_name: Optional[str] = None) -> List[Any]:
    """返回 Langfuse LangChain CallbackHandler 列表；未启用时返回空列表。"""
    client = get_langfuse_client()
    if client is None:
        return []
    try:
        from langfuse.langchain import CallbackHandler
        return [CallbackHandler()]
    except Exception as exc:
        logger.warning("langfuse.callback_init_failed", error=str(exc))
        return []


def flush_langfuse() -> None:
    """进程退出前刷新 Langfuse 缓冲（可选调用）。"""
    client = get_langfuse_client()
    if client is not None:
        try:
            client.flush()
        except Exception:
            pass

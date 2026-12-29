# app/core/llm_factory.py
# LLM Factory：统一封装大模型调用。
# 所有模块必须通过此模块获取模型，禁止直接调用 init_chat_model。

from typing import Type, Any
from pydantic import BaseModel
import httpx
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

from app.config import get_settings
from app.core.logger import get_logger

logger = get_logger(__name__)

# ── 自定义 httpx 客户端：绕过系统代理，设置长超时 ────────
# 全局复用这两个单例
_HTTP_ASYNC_CLIENT = httpx.AsyncClient(
    trust_env=False,
    timeout=httpx.Timeout(120.0, connect=15.0),
)
_HTTP_SYNC_CLIENT = httpx.Client(
    trust_env=False,
    timeout=httpx.Timeout(120.0, connect=15.0),
)

# ── 场景 → 模型标识符 的路由表 ────────────────────────────
# 不同业务场景可能使用不同模型（对话/代码/推理等）
_SCENE_MODEL_ROUTING: dict[str, str] = {
    "chat": "chat",           # 通用对话
    "qa": "chat",             # 智能问答
    "code": "code",           # 代码生成/分析
    "intent": "chat",         # 意图识别
    "summarize": "chat",      # 摘要
    "translation": "chat",    # 翻译
    # 培训考核
    "exam": "chat",           # 试卷批改
    "exam_feedback": "chat",  # 评语生成
    # 招聘初筛
    "resume": "chat",         # LangGraph Resume Agent 统一入口
    "resume_extract": "chat", # 简历结构化抽取
    "resume_score": "chat",   # 简历维度评分
    # AI 初面
    "interview": "chat",           # LangGraph Interview Agent 统一入口
    "interview_question": "chat",  # 生成面试题
    "interview_eval": "chat",      # 回答评估
}

# 模型标识符 → API 实际 model 名称
_MODEL_ID_MAP: dict[str, str] = {
    "chat": get_settings().llm_model_chat,
    "code": get_settings().llm_model_code,
}


class LLMFactory:
    """大模型工厂（统一获取模型的唯一入口）。
    用法：
        llm = LLMFactory.get_llm("chat")
        structured = LLMFactory.get_structured_llm("chat", SomeSchema)
        response = await llm.ainvoke(messages)
    """

    # 类变量：模型实例缓存，全类共享
    _instances: dict[str, BaseChatModel] = {}

    @classmethod
    def _get_settings(cls):
        """内部小工具：取配置对象"""
        return get_settings()

    @classmethod
    def _build_model_kwargs(cls, model_key: str) -> dict[str, Any]:
        """内部方法：组装 init_chat_model 需要的所有参数。
        使用 OpenAI 兼容接口（支持阿里云通义千问、DeepSeek 等）。"""
        settings = cls._get_settings()
        model_id = _MODEL_ID_MAP[model_key]

        # 统一挂载 token 用量统计回调（无论是否启用 Langfuse 都会统计）
        from app.core.observability import get_usage_callback
        callbacks = [get_usage_callback()]

        return {
            "model": model_id,
            "model_provider": "openai",
            "temperature": 0,
            "api_key": settings.llm_api_key,
            "base_url": settings.llm_base_url,
            "max_retries": 0,  # 模型层不重试；重试统一由 retry.py 管
            "http_async_client": _HTTP_ASYNC_CLIENT,
            "http_client": _HTTP_SYNC_CLIENT,
            "callbacks": callbacks,
        }

    @classmethod
    def get_llm(
        cls,
        scene: str,
        temperature: float = 0,
        streaming: bool = False,
    ) -> BaseChatModel:
        """按场景获取 LLM 实例，会缓存到当前进程内存。
        相同 (模型, 温度, 是否流式) 的组合只会创建一次，之后复用。

        :param scene: 业务场景，必须在路由表里
        :param temperature: 温度，0=最稳定，越高越随机
        :param streaming: 是否流式输出
        :return: BaseChatModel 实例
        """
        if scene not in _SCENE_MODEL_ROUTING:
            raise ValueError(
                f"未知场景: '{scene}'，"
                f"可用场景：{list(_SCENE_MODEL_ROUTING.keys())}"
            )

        model_key = _SCENE_MODEL_ROUTING[scene]
        cache_key = f"{model_key}_{temperature}_{streaming}"

        if cache_key not in cls._instances:
            kwargs = cls._build_model_kwargs(model_key)
            kwargs["streaming"] = streaming
            kwargs["temperature"] = temperature

            llm = init_chat_model(**kwargs)
            cls._instances[cache_key] = llm

            logger.info(
                "llm_factory.model_initialized",
                scene=scene,
                model_key=model_key,
                temperature=temperature,
                streaming=streaming,
            )

        return cls._instances[cache_key]

    @classmethod
    def get_structured_llm(
        cls,
        scene: str,
        output_schema: Type[BaseModel],
        temperature: float = 0,
    ) -> Runnable:
        """获取「绑定了结构化输出 Schema」的 LLM 实例。
        调用 ainvoke 后直接返回 output_schema 类型的对象。

        :param scene: 业务场景
        :param output_schema: 期望的输出结构（Pydantic 模型类）
        :param temperature: 温度
        :return: Runnable 对象
        """
        llm = cls.get_llm(scene, temperature=temperature)
        return llm.with_structured_output(
            output_schema,
            method="json_schema",
        )

    @classmethod
    def clear_cache(cls) -> None:
        """清空模型实例缓存（测试/重启时用）"""
        cls._instances.clear()
        logger.info("llm_factory.cache_cleared")


# ── 模块级便捷函数 ───────────────────────────────────────

def get_llm(
    scene: str,
    temperature: float = 0,
    streaming: bool = False,
) -> BaseChatModel:
    """LLMFactory.get_llm 的便捷入口"""
    return LLMFactory.get_llm(
        scene, temperature=temperature, streaming=streaming
    )


def get_structured_llm(
    scene: str,
    output_schema: Type[BaseModel],
) -> Runnable:
    """LLMFactory.get_structured_llm 的便捷入口"""
    return LLMFactory.get_structured_llm(scene, output_schema)


if __name__ == '__main__':
    # 测试运行
    from pydantic import BaseModel, Field
    from langchain_core.language_models import BaseChatModel
    from langchain_core.runnables import Runnable

    # ① 按场景拿到模型实例
    llm = LLMFactory.get_llm("chat")
    print("① 是 BaseChatModel:", isinstance(llm, BaseChatModel),
          "|", type(llm).__name__)

    # ② 相同参数有缓存，返回同一实例
    print("② 缓存命中(同一实例):", LLMFactory.get_llm("chat") is llm)

    # ③ 未知场景会报错
    try:
        LLMFactory.get_llm("not_exist")
    except ValueError as e:
        print("③ 未知场景报错:", str(e)[:40], "...")

    # ④ 结构化输出
    class Demo(BaseModel):
        name: str = Field(description="姓名")

    print(
        "④ 结构化模型是 Runnable:",
        isinstance(
            LLMFactory.get_structured_llm("chat", Demo),
            Runnable
        )
    )

    # ⑤ 清空缓存
    LLMFactory.clear_cache()
    print("⑤ clear_cache 后缓存为空:",
          len(LLMFactory._instances) == 0)

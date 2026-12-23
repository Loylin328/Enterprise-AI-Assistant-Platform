# app/core/exceptions.py
# 统一异常体系：所有自定义异常都继承同一个基类，
# 便于「一次捕获全部」以及按「可重试 / 不可重试」分类处理。


class AgentDemoBaseError(Exception):
    """所有自定义异常的基类。
    比普通异常多带两样上下文：是哪个模块出的错、以及细节字典。"""

    def __init__(self,
                 message: str,
                 module: str = "",
                 details: dict = None):
        """
        :param message: 错误消息描述
        :param module: 出错的模块/Agent名称
        :param details: 额外细节字典
        """
        super().__init__(message)
        self.module = module
        self.details = details or {}


# ── 可重试异常 ─────────────────────────────────────────
class LLMAPIError(AgentDemoBaseError):
    """大模型 API 调用失败（超时 / 限流 / 网络错误）。可重试。"""
    pass


class MilvusConnectionError(AgentDemoBaseError):
    """Milvus 向量库连接失败。可重试。"""
    pass


class DatabaseConnectionError(AgentDemoBaseError):
    """数据库连接失败。可重试。"""
    pass


class RedisConnectionError(AgentDemoBaseError):
    """Redis 连接失败。可重试。"""
    pass


# ── 不可重试异常 ───────────────────────────────────────
class InvalidInputError(AgentDemoBaseError):
    """用户输入不合法。不可重试。"""
    pass


class AuthenticationError(AgentDemoBaseError):
    """认证失败。不可重试。"""
    pass


class AuthorizationError(AgentDemoBaseError):
    """权限不足。不可重试。"""
    pass


class ResourceNotFoundError(AgentDemoBaseError):
    """资源不存在。不可重试。"""
    pass


class FileParseError(AgentDemoBaseError):
    """文件解析失败。不可重试。"""
    pass


class ModelLoadError(AgentDemoBaseError):
    """本地模型加载失败。不可重试。"""
    pass


if __name__ == '__main__':
    # 测试运行
    try:
        raise LLMAPIError("LLM 超时", module="qa", details={"timeout": 30})
    except AgentDemoBaseError as e:
        print(
            "捕获:", type(e).__name__,
            "| msg:", e,
            "| module:", e.module,
            "| details:", e.details
        )
    print("LLMAPIError 是 AgentDemoBaseError 子类:",
          issubclass(LLMAPIError, AgentDemoBaseError))

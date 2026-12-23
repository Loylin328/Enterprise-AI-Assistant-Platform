"""
Schemas 层包
使用 Pydantic 定义请求/响应数据模型，用于接口参数校验
"""

from app.schemas.common import (
    ResponseModel,
    PaginatedResponse,
    PaginationParams,
    ErrorResponse,
)

__all__ = [
    "ResponseModel",
    "PaginatedResponse",
    "PaginationParams",
    "ErrorResponse",
]

"""
通用响应模型
定义统一的响应格式、分页参数和错误响应结构
"""

from typing import Generic, TypeVar, Optional, List, Any
from pydantic import BaseModel, Field

T = TypeVar("T")


class ResponseModel(BaseModel, Generic[T]):
    """
    统一响应模型

    Attributes:
        code: 状态码，0 表示成功，非 0 表示失败
        message: 响应消息
        data: 响应数据
    """
    code: int = Field(default=0, description="状态码，0表示成功")
    message: str = Field(default="success", description="响应消息")
    data: Optional[T] = Field(default=None, description="响应数据")


class PaginatedData(BaseModel, Generic[T]):
    """
    分页数据结构

    Attributes:
        items: 数据列表
        total: 总记录数
        page: 当前页码
        page_size: 每页条数
        total_pages: 总页数
    """
    items: List[T] = Field(description="数据列表")
    total: int = Field(description="总记录数")
    page: int = Field(description="当前页码")
    page_size: int = Field(description="每页条数")
    total_pages: int = Field(description="总页数")


class PaginatedResponse(ResponseModel[PaginatedData[T]], Generic[T]):
    """分页响应模型"""
    pass


class PaginationParams(BaseModel):
    """
    分页查询参数

    Attributes:
        page: 页码，从 1 开始
        page_size: 每页条数
    """
    page: int = Field(default=1, ge=1, description="页码，从1开始")
    page_size: int = Field(default=10, ge=1, le=100, description="每页条数")


class ErrorResponse(BaseModel):
    """
    错误响应模型

    Attributes:
        code: 错误码
        message: 错误信息
        detail: 详细错误信息
    """
    code: int = Field(description="错误码")
    message: str = Field(description="错误信息")
    detail: Optional[Any] = Field(default=None, description="详细错误信息")


def success_response(data: Any = None, message: str = "success") -> ResponseModel:
    """
    构造成功响应

    Args:
        data: 响应数据
        message: 响应消息

    Returns:
        统一成功响应模型
    """
    return ResponseModel(code=0, message=message, data=data)


def error_response(code: int, message: str, detail: Any = None) -> ResponseModel:
    """
    构造错误响应

    Args:
        code: 错误码
        message: 错误信息
        detail: 详细错误信息

    Returns:
        统一错误响应模型
    """
    return ResponseModel(code=code, message=message, data=detail)

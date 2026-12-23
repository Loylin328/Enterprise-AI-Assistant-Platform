"""
知识问答相关 Schema
定义问答接口的请求和响应数据模型
"""

from typing import Optional, List, Dict, Any
from datetime import datetime
from pydantic import BaseModel, Field


# ==================== 请求模型 ====================

class QAChatRequest(BaseModel):
    """
    问答请求模型

    Attributes:
        query: 用户问题
        session_id: 会话ID，用于多轮对话
        tenant_id: 租户ID，用于多租户隔离
        enable_web_search: 是否启用联网搜索
        stream: 是否流式输出（非流式接口内部使用）
    """
    query: str = Field(..., min_length=1, max_length=2000, description="用户问题")
    session_id: Optional[str] = Field(default=None, description="会话ID，用于多轮对话")
    tenant_id: str = Field(..., description="租户ID，用于多租户隔离")
    enable_web_search: bool = Field(default=False, description="是否启用联网搜索")


class QAStreamRequest(BaseModel):
    """
    流式问答请求模型

    Attributes:
        query: 用户问题
        session_id: 会话ID
        tenant_id: 租户ID
        enable_web_search: 是否启用联网搜索
    """
    query: str = Field(..., min_length=1, max_length=2000, description="用户问题")
    session_id: Optional[str] = Field(default=None, description="会话ID")
    tenant_id: str = Field(..., description="租户ID")
    enable_web_search: bool = Field(default=False, description="是否启用联网搜索")


# ==================== 响应模型 ====================

class QAMessage(BaseModel):
    """
    单条消息模型

    Attributes:
        role: 角色（user/assistant）
        content: 消息内容
        timestamp: 时间戳
    """
    role: str = Field(description="角色：user 或 assistant")
    content: str = Field(description="消息内容")
    timestamp: datetime = Field(description="消息时间戳")


class QAChatResponse(BaseModel):
    """
    问答响应模型

    Attributes:
        session_id: 会话ID
        answer: AI 回答
        sources: 参考来源列表
        usage: token 使用情况
    """
    session_id: str = Field(description="会话ID")
    answer: str = Field(description="AI回答内容")
    sources: List[Dict[str, Any]] = Field(default_factory=list, description="参考来源")
    usage: Dict[str, int] = Field(default_factory=dict, description="Token使用情况")


class QAHistoryResponse(BaseModel):
    """
    会话历史响应模型

    Attributes:
        session_id: 会话ID
        tenant_id: 租户ID
        messages: 消息列表
        created_at: 创建时间
        updated_at: 更新时间
    """
    session_id: str = Field(description="会话ID")
    tenant_id: str = Field(description="租户ID")
    messages: List[QAMessage] = Field(description="消息列表")
    created_at: datetime = Field(description="创建时间")
    updated_at: datetime = Field(description="更新时间")


class QAStreamEvent(BaseModel):
    """
    流式事件模型（SSE 事件数据）

    Attributes:
        event: 事件类型（start/delta/end/error）
        data: 事件数据
    """
    event: str = Field(description="事件类型：start/delta/end/error")
    data: Dict[str, Any] = Field(default_factory=dict, description="事件数据")

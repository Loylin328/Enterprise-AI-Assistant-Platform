"""
知识问答接口模块
提供非流式问答、流式问答（SSE）和会话历史查询功能
"""

import json
import asyncio
from typing import AsyncGenerator
from fastapi import APIRouter, HTTPException, status
from fastapi.responses import StreamingResponse

from app.schemas.common import ResponseModel, success_response, error_response
from app.schemas.qa import (
    QAChatRequest,
    QAStreamRequest,
    QAChatResponse,
    QAHistoryResponse,
)

router = APIRouter()

# 尝试导入 orchestrator 层，若不存在则使用 mock 实现
try:
    from app.orchestrator.qa_orchestrator import QAOrchestrator
    _qa_orchestrator = QAOrchestrator()
    _has_orchestrator = True
except ImportError:
    _has_orchestrator = False


# ==================== 非流式问答接口 ====================

@router.post("/chat", response_model=ResponseModel[QAChatResponse])
async def qa_chat(request: QAChatRequest):
    """
    非流式知识问答接口

    接收用户问题，返回完整的AI回答。适用于需要一次性获取完整答案的场景。

    - **query**: 用户问题内容（必填，1-2000字符）
    - **session_id**: 会话ID，用于多轮对话上下文关联（可选）
    - **tenant_id**: 租户ID，用于多租户数据隔离（必填）
    - **enable_web_search**: 是否启用联网搜索增强（可选，默认关闭）

    返回完整的问答结果，包含回答内容、参考来源和Token使用情况。
    """
    try:
        if _has_orchestrator:
            # 调用 orchestrator 层进行问答处理
            result = await _qa_orchestrator.chat(
                query=request.query,
                session_id=request.session_id,
                tenant_id=request.tenant_id,
                enable_web_search=request.enable_web_search,
            )
            return success_response(data=result)
        else:
            # Mock 实现：模拟问答处理
            mock_result = QAChatResponse(
                session_id=request.session_id or f"session_{request.tenant_id}_{id(request)}",
                answer=f"这是对问题「{request.query}」的模拟回答。\n\n"
                       f"在实际部署中，这里将调用大语言模型结合知识库进行智能回答。"
                       f"{'已启用联网搜索功能。' if request.enable_web_search else ''}",
                sources=[
                    {"title": "知识库文档示例1", "url": "https://example.com/doc1", "score": 0.92},
                    {"title": "知识库文档示例2", "url": "https://example.com/doc2", "score": 0.85},
                ],
                usage={"prompt_tokens": 150, "completion_tokens": 80, "total_tokens": 230},
            )
            return success_response(data=mock_result)

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": 400, "message": str(e)},
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"code": 500, "message": f"问答服务异常：{str(e)}"},
        )


# ==================== 流式问答接口（SSE） ====================

@router.post("/chat/stream")
async def qa_chat_stream(request: QAStreamRequest):
    """
    流式知识问答接口（Server-Sent Events）

    以 SSE 流式方式逐字返回AI回答，提供更好的用户体验。适用于聊天界面等实时交互场景。

    - **query**: 用户问题内容（必填）
    - **session_id**: 会话ID（可选）
    - **tenant_id**: 租户ID（必填）
    - **enable_web_search**: 是否启用联网搜索（可选）

    返回 SSE 事件流，事件类型包括：
    - `start`: 回答开始事件
    - `delta`: 内容增量事件
    - `end`: 回答结束事件
    - `error`: 错误事件
    """
    async def event_generator() -> AsyncGenerator[str, None]:
        """SSE 事件生成器"""
        try:
            if _has_orchestrator:
                # 调用 orchestrator 层的流式方法
                async for event in _qa_orchestrator.chat_stream(
                    query=request.query,
                    session_id=request.session_id,
                    tenant_id=request.tenant_id,
                    enable_web_search=request.enable_web_search,
                ):
                    yield f"event: {event['event']}\n"
                    yield f"data: {json.dumps(event['data'], ensure_ascii=False)}\n\n"
            else:
                # Mock 实现：模拟流式输出
                session_id = request.session_id or f"session_{request.tenant_id}_stream"

                # 发送开始事件
                start_event = {
                    "event": "start",
                    "data": {"session_id": session_id, "model": "mock-model"},
                }
                yield f"event: start\n"
                yield f"data: {json.dumps(start_event['data'], ensure_ascii=False)}\n\n"
                await asyncio.sleep(0.1)

                # 模拟逐字输出回答
                mock_answer = f"这是对问题「{request.query}」的流式模拟回答。" \
                              f"在实际部署中，每个字符都会实时推送到前端。"
                for char in mock_answer:
                    delta_event = {
                        "event": "delta",
                        "data": {"content": char},
                    }
                    yield f"event: delta\n"
                    yield f"data: {json.dumps(delta_event['data'], ensure_ascii=False)}\n\n"
                    await asyncio.sleep(0.05)

                # 发送结束事件
                end_event = {
                    "event": "end",
                    "data": {
                        "session_id": session_id,
                        "usage": {"prompt_tokens": 150, "completion_tokens": len(mock_answer), "total_tokens": 150 + len(mock_answer)},
                        "sources": [
                            {"title": "知识库文档示例1", "score": 0.92},
                            {"title": "知识库文档示例2", "score": 0.85},
                        ],
                    },
                }
                yield f"event: end\n"
                yield f"data: {json.dumps(end_event['data'], ensure_ascii=False)}\n\n"

        except Exception as e:
            error_event = {
                "event": "error",
                "data": {"code": 500, "message": str(e)},
            }
            yield f"event: error\n"
            yield f"data: {json.dumps(error_event['data'], ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ==================== 会话历史查询接口 ====================

@router.get("/history/{session_id}", response_model=ResponseModel[QAHistoryResponse])
async def qa_history(session_id: str, tenant_id: str):
    """
    获取会话历史记录

    根据会话ID查询完整的对话历史，包括用户提问和AI回答。

    - **session_id**: 会话ID（路径参数）
    - **tenant_id**: 租户ID（查询参数，用于鉴权）

    返回该会话的所有消息记录及元信息。
    """
    try:
        if _has_orchestrator:
            # 调用 orchestrator 层查询历史
            result = await _qa_orchestrator.get_history(
                session_id=session_id,
                tenant_id=tenant_id,
            )
            return success_response(data=result)
        else:
            # Mock 实现：返回模拟历史
            from datetime import datetime, timedelta
            now = datetime.now()
            mock_history = QAHistoryResponse(
                session_id=session_id,
                tenant_id=tenant_id,
                messages=[
                    {
                        "role": "user",
                        "content": "你好，请问公司的年假政策是怎样的？",
                        "timestamp": now - timedelta(minutes=10),
                    },
                    {
                        "role": "assistant",
                        "content": "根据公司员工手册，年假政策如下：\n1. 工作满1年不满10年，年休假5天；\n2. 工作满10年不满20年，年休假10天；\n3. 工作满20年，年休假15天。\n如需详细了解，请咨询HR部门。",
                        "timestamp": now - timedelta(minutes=9, seconds=30),
                    },
                    {
                        "role": "user",
                        "content": "那病假呢？",
                        "timestamp": now - timedelta(minutes=5),
                    },
                    {
                        "role": "assistant",
                        "content": "这是对病假问题的模拟回答。（这是Mock数据）",
                        "timestamp": now - timedelta(minutes=4, seconds=30),
                    },
                ],
                created_at=now - timedelta(minutes=10),
                updated_at=now,
            )
            return success_response(data=mock_history)

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": str(e)},
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"code": 500, "message": f"查询历史失败：{str(e)}"},
        )

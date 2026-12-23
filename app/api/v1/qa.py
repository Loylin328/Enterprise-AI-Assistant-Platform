"""
知识问答接口模块
基于 LangGraph QA Agent（分类 → 检索 → 精排 → 生成/兜底）。
"""

import json
from typing import AsyncGenerator

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import StreamingResponse

from app.schemas.common import ResponseModel, success_response
from app.schemas.qa import (
    QAChatRequest,
    QAStreamRequest,
    QAChatResponse,
    QAHistoryResponse,
)
from app.langgraph_adapter import qa_chat, qa_chat_stream, qa_history

router = APIRouter()


@router.post("/chat", response_model=ResponseModel[QAChatResponse])
async def qa_chat_endpoint(request: QAChatRequest):
    try:
        result = await qa_chat(
            query=request.query,
            session_id=request.session_id,
            tenant_id=request.tenant_id,
            enable_web_search=request.enable_web_search,
        )
        return success_response(data=result)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail={"code": 400, "message": str(e)})
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                            detail={"code": 500, "message": f"问答服务异常：{str(e)}"})


@router.post("/chat/stream")
async def qa_chat_stream_endpoint(request: QAStreamRequest):
    async def event_generator() -> AsyncGenerator[str, None]:
        async for event in qa_chat_stream(
            query=request.query,
            session_id=request.session_id,
            tenant_id=request.tenant_id,
            enable_web_search=request.enable_web_search,
        ):
            yield f"event: {event['event']}\n"
            yield f"data: {json.dumps(event['data'], ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/history/{session_id}", response_model=ResponseModel[QAHistoryResponse])
async def qa_history_endpoint(session_id: str, tenant_id: str):
    result = await qa_history(session_id=session_id, tenant_id=tenant_id)
    if result is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail={"code": 404, "message": "会话不存在"})
    return success_response(data=result)

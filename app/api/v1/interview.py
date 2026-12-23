"""
AI 初面接口模块
基于 LangGraph Interview Agent：五阶段状态机 + 实时评估 + 报告。
"""

from fastapi import APIRouter, HTTPException, status

from app.schemas.common import ResponseModel, success_response
from app.schemas.interview import (
    InterviewStartRequest,
    InterviewStartResponse,
    InterviewChatRequest,
    InterviewChatResponse,
    InterviewEndRequest,
    InterviewReportResponse,
    InterviewStatusResponse,
)
from app.langgraph_adapter import (
    interview_start, interview_chat, interview_end, interview_status,
)

router = APIRouter()


@router.post("/start", response_model=ResponseModel[InterviewStartResponse])
async def interview_start_endpoint(request: InterviewStartRequest):
    try:
        result = await interview_start(
            resume_id=request.resume_id,
            job_id=request.job_id,
            tenant_id=request.tenant_id,
            candidate_name=request.candidate_name,
            duration=request.duration,
            focus_areas=request.focus_areas,
        )
        return success_response(data=result)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail={"code": 400, "message": str(e)})
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                            detail={"code": 500, "message": f"开始面试失败：{str(e)}"})


@router.post("/{interview_id}/chat", response_model=ResponseModel[InterviewChatResponse])
async def interview_chat_endpoint(interview_id: str, request: InterviewChatRequest):
    try:
        result = await interview_chat(
            interview_id=interview_id,
            answer=request.answer,
            tenant_id=request.tenant_id,
        )
        return success_response(data=result)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail={"code": 400, "message": str(e)})
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                            detail={"code": 500, "message": f"面试对话失败：{str(e)}"})


@router.post("/{interview_id}/end", response_model=ResponseModel[InterviewReportResponse])
async def interview_end_endpoint(interview_id: str, request: InterviewEndRequest):
    try:
        result = await interview_end(
            interview_id=interview_id,
            tenant_id=request.tenant_id,
            reason=request.reason,
        )
        return success_response(data=result)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail={"code": 400, "message": str(e)})
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                            detail={"code": 500, "message": f"结束面试失败：{str(e)}"})


@router.get("/{interview_id}", response_model=ResponseModel[InterviewStatusResponse])
async def interview_status_endpoint(interview_id: str, tenant_id: str = None):
    if not tenant_id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail={"code": 400, "message": "tenant_id 参数不能为空"})
    result = await interview_status(interview_id=interview_id, tenant_id=tenant_id)
    if result is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail={"code": 404, "message": "面试不存在"})
    return success_response(data=result)

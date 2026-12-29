"""
培训考核接口模块
基于 LangGraph Exam Agent：AI 预批改 → HitL 审核 → 发布。
"""

from fastapi import APIRouter, HTTPException, status, Query

from app.schemas.common import ResponseModel, PaginatedResponse, success_response
from app.schemas.exam import (
    ExamSubmitRequest,
    ExamSubmitResponse,
    ExamResultResponse,
    ExamReviewRequest,
    ExamReviewResponse,
    ExamListItem,
    ExamStatus,
)
from app.langgraph_adapter import exam_submit, exam_result, exam_review, exam_list

router = APIRouter()


@router.post("/submit", response_model=ResponseModel[ExamSubmitResponse])
async def exam_submit_endpoint(request: ExamSubmitRequest):
    try:
        result = await exam_submit(
            exam_code=request.exam_code,
            user_id=request.user_id,
            tenant_id=request.tenant_id,
            answers=request.answers,
            duration=request.duration,
        )
        return success_response(data=result)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail={"code": 400, "message": str(e)})
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                            detail={"code": 500, "message": f"提交试卷失败：{str(e)}"})


@router.get("/list", response_model=PaginatedResponse[ExamListItem])
async def exam_list_endpoint(
    tenant_id: str = Query(..., description="租户ID"),
    user_id: str = Query(None, description="考生ID（可选）"),
    status: ExamStatus = Query(None, description="考核状态（可选）"),
    page: int = Query(1, ge=1),
    page_size: int = Query(10, ge=1, le=100),
):
    result = await exam_list(
        tenant_id=tenant_id, user_id=user_id, status=status,
        page=page, page_size=page_size,
    )
    return success_response(data=result)


@router.get("/{exam_id}", response_model=ResponseModel[ExamResultResponse])
async def exam_result_endpoint(exam_id: str, tenant_id: str = Query(..., description="租户ID")):
    result = await exam_result(exam_id=exam_id, tenant_id=tenant_id)
    if result is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail={"code": 404, "message": "考核记录不存在"})
    return success_response(data=result)


@router.post("/{exam_id}/review", response_model=ResponseModel[ExamReviewResponse])
async def exam_review_endpoint(exam_id: str, request: ExamReviewRequest):
    try:
        result = await exam_review(
            exam_id=exam_id,
            action=request.action,
            reviewer_id=request.reviewer_id,
            comment=request.comment,
            modified_score=request.modified_score,
            modifications=request.modifications,
        )
        return success_response(data=result)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail={"code": 400, "message": str(e)})
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                            detail={"code": 500, "message": f"审核失败：{str(e)}"})

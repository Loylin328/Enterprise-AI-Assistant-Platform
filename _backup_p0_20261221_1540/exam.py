"""
培训考核接口模块
提供试卷提交、批改状态查询、人工审核和考核列表功能
"""

from fastapi import APIRouter, HTTPException, status, Query

from app.schemas.common import ResponseModel, PaginatedResponse, success_response
from app.schemas.exam import (
    ExamSubmitRequest,
    ExamSubmitResponse,
    ExamResultResponse,
    ExamReviewRequest,
    ExamReviewResponse,
    ExamListQuery,
    ExamListItem,
    ExamStatus,
)

router = APIRouter()

# 尝试导入 orchestrator 层，若不存在则使用 mock 实现
try:
    from app.orchestrator.exam_orchestrator import ExamOrchestrator
    _exam_orchestrator = ExamOrchestrator()
    _has_orchestrator = True
except ImportError:
    _has_orchestrator = False


# ==================== 提交试卷接口 ====================

@router.post("/submit", response_model=ResponseModel[ExamSubmitResponse])
async def exam_submit(request: ExamSubmitRequest):
    """
    提交试卷并开始AI批改

    考生提交答题内容后，系统异步启动AI智能批改。返回考核记录ID和当前状态。

    - **exam_code**: 试卷编号（必填）
    - **user_id**: 考生ID（必填）
    - **tenant_id**: 租户ID（必填）
    - **answers**: 答题内容列表（必填）
    - **duration**: 答题用时，单位秒（可选）

    提交成功后状态为 `grading`（批改中），可通过查询接口获取批改进度和结果。
    """
    try:
        if _has_orchestrator:
            # 调用 orchestrator 层提交试卷
            result = await _exam_orchestrator.submit_and_grade(
                exam_code=request.exam_code,
                user_id=request.user_id,
                tenant_id=request.tenant_id,
                answers=request.answers,
                duration=request.duration,
            )
            return success_response(data=result)
        else:
            # Mock 实现：模拟提交试卷
            import uuid
            from datetime import datetime
            mock_result = ExamSubmitResponse(
                exam_id=str(uuid.uuid4()),
                status=ExamStatus.GRADING,
                message="试卷已提交，正在进行AI智能批改，请稍后查询结果",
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
            detail={"code": 500, "message": f"提交试卷失败：{str(e)}"},
        )


# ==================== 查询批改结果接口 ====================

@router.get("/{exam_id}", response_model=ResponseModel[ExamResultResponse])
async def exam_result(exam_id: str, tenant_id: str = Query(..., description="租户ID")):
    """
    查询考核批改状态和结果

    根据考核记录ID查询批改状态和详细结果。批改完成后返回各题得分、AI评语等完整信息。

    - **exam_id**: 考核记录ID（路径参数）
    - **tenant_id**: 租户ID（查询参数，用于鉴权）

    返回状态流转：pending -> grading -> graded -> (approved/rejected)
    """
    try:
        if _has_orchestrator:
            # 调用 orchestrator 层查询结果
            result = await _exam_orchestrator.get_result(
                exam_id=exam_id,
                tenant_id=tenant_id,
            )
            return success_response(data=result)
        else:
            # Mock 实现：返回模拟批改结果
            from datetime import datetime, timedelta
            now = datetime.now()
            mock_result = ExamResultResponse(
                exam_id=exam_id,
                exam_code="EXAM-2024-001",
                user_id="user_001",
                tenant_id=tenant_id,
                status=ExamStatus.GRADED,
                total_score=85.5,
                max_score=100.0,
                correct_count=8,
                total_count=10,
                results=[
                    {
                        "question_id": "q1",
                        "question_type": "single_choice",
                        "user_answer": "A",
                        "correct_answer": "A",
                        "score": 10.0,
                        "max_score": 10.0,
                        "is_correct": True,
                        "feedback": "回答正确",
                    },
                    {
                        "question_id": "q2",
                        "question_type": "multiple_choice",
                        "user_answer": ["A", "C"],
                        "correct_answer": ["A", "B", "D"],
                        "score": 5.0,
                        "max_score": 10.0,
                        "is_correct": False,
                        "feedback": "部分正确，漏选了B和D",
                    },
                    {
                        "question_id": "q3",
                        "question_type": "essay",
                        "user_answer": "这是一道主观题的回答示例...",
                        "correct_answer": "参考答案要点：1.xxx 2.xxx 3.xxx",
                        "score": 18.0,
                        "max_score": 20.0,
                        "is_correct": True,
                        "feedback": "回答较为完整，涵盖了主要要点，但部分细节可以更深入",
                    },
                ],
                ai_feedback="整体表现良好，客观题正确率较高，主观题回答思路清晰。建议加强对多选题的知识点掌握，注意细节的完整性。",
                duration=1800,
                created_at=now - timedelta(minutes=30),
                graded_at=now - timedelta(minutes=28),
            )
            return success_response(data=mock_result)

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": str(e)},
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"code": 500, "message": f"查询考核结果失败：{str(e)}"},
        )


# ==================== 人工审核接口 ====================

@router.post("/{exam_id}/review", response_model=ResponseModel[ExamReviewResponse])
async def exam_review(exam_id: str, request: ExamReviewRequest):
    """
    人工审核考核结果

    管理员或讲师对AI批改结果进行人工审核，支持通过、修改后通过和驳回三种操作。

    - **exam_id**: 考核记录ID（路径参数）
    - **action**: 审核操作：approve（通过）/ modify（修改后通过）/ reject（驳回）（必填）
    - **reviewer_id**: 审核人ID（必填）
    - **comment**: 审核意见（可选）
    - **modified_score**: 修改后的分数，modify 操作时必填（可选）

    审核通过后状态变为 approved，驳回后变为 rejected。
    """
    try:
        # 参数校验：modify 操作必须提供 modified_score
        if request.action == "modify" and request.modified_score is None:
            raise ValueError("modify操作必须提供修改后的分数")

        if _has_orchestrator:
            # 调用 orchestrator 层进行审核
            result = await _exam_orchestrator.review(
                exam_id=exam_id,
                action=request.action,
                reviewer_id=request.reviewer_id,
                comment=request.comment,
                modified_score=request.modified_score,
            )
            return success_response(data=result)
        else:
            # Mock 实现：模拟审核
            from datetime import datetime
            final_score = request.modified_score if request.modified_score is not None else 85.5
            new_status = (
                ExamStatus.APPROVED
                if request.action in ["approve", "modify"]
                else ExamStatus.REJECTED
            )
            mock_result = ExamReviewResponse(
                exam_id=exam_id,
                status=new_status,
                final_score=final_score,
                comment=request.comment or "审核完成",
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
            detail={"code": 500, "message": f"审核失败：{str(e)}"},
        )


# ==================== 获取考核列表接口 ====================

@router.get("/list", response_model=PaginatedResponse[ExamListItem])
async def exam_list(
    tenant_id: str = Query(..., description="租户ID"),
    user_id: str = Query(None, description="考生ID（可选，用于筛选）"),
    status: ExamStatus = Query(None, description="考核状态（可选，用于筛选）"),
    page: int = Query(1, ge=1, description="页码"),
    page_size: int = Query(10, ge=1, le=100, description="每页条数"),
):
    """
    获取考核列表（分页）

    分页查询考核记录列表，支持按考生ID和考核状态筛选。

    - **tenant_id**: 租户ID（必填）
    - **user_id**: 考生ID（可选）
    - **status**: 考核状态（可选）
    - **page**: 页码，从1开始（默认1）
    - **page_size**: 每页条数，1-100（默认10）

    返回分页的考核记录列表及统计信息。
    """
    try:
        if _has_orchestrator:
            # 调用 orchestrator 层查询列表
            result = await _exam_orchestrator.list_exams(
                tenant_id=tenant_id,
                user_id=user_id,
                status=status,
                page=page,
                page_size=page_size,
            )
            return success_response(data=result)
        else:
            # Mock 实现：返回模拟列表
            from datetime import datetime, timedelta
            now = datetime.now()
            mock_items = []
            for i in range(page_size):
                idx = (page - 1) * page_size + i
                mock_items.append(
                    ExamListItem(
                        exam_id=f"exam_{idx:04d}",
                        exam_code=f"EXAM-2024-{100 + idx}",
                        user_id=f"user_{(idx % 5) + 1:03d}",
                        status=list(ExamStatus)[idx % len(ExamStatus)],
                        total_score=round(60 + (idx * 7) % 40, 1),
                        max_score=100.0,
                        created_at=now - timedelta(hours=idx),
                    )
                )

            total = 50
            total_pages = (total + page_size - 1) // page_size
            return success_response(
                data={
                    "items": mock_items,
                    "total": total,
                    "page": page,
                    "page_size": page_size,
                    "total_pages": total_pages,
                }
            )

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"code": 500, "message": f"获取考核列表失败：{str(e)}"},
        )

"""
AI初面接口模块
提供开始面试、面试对话、结束面试和面试状态查询功能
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
    InterviewStatus,
)

router = APIRouter()

# 尝试导入 orchestrator 层，若不存在则使用 mock 实现
try:
    from app.orchestrator.interview_orchestrator import InterviewOrchestrator
    _interview_orchestrator = InterviewOrchestrator()
    _has_orchestrator = True
except ImportError:
    _has_orchestrator = False


# ==================== 开始面试接口 ====================

@router.post("/start", response_model=ResponseModel[InterviewStartResponse])
async def interview_start(request: InterviewStartRequest):
    """
    开始AI面试

    根据简历和岗位信息，生成面试问题列表并开始第一轮问答。
    系统会自动根据候选人背景和岗位要求定制面试题目。

    - **resume_id**: 简历ID（必填）
    - **job_id**: 岗位ID（必填）
    - **tenant_id**: 租户ID（必填）
    - **candidate_name**: 候选人姓名（必填）
    - **duration**: 预计面试时长，单位分钟，5-120（默认30）
    - **focus_areas**: 重点考察领域列表（可选）

    返回面试ID和第一个问题，以及总问题数和预计时长。
    """
    try:
        if _has_orchestrator:
            # 调用 orchestrator 层开始面试
            result = await _interview_orchestrator.start(
                resume_id=request.resume_id,
                job_id=request.job_id,
                tenant_id=request.tenant_id,
                candidate_name=request.candidate_name,
                duration=request.duration,
                focus_areas=request.focus_areas,
            )
            return success_response(data=result)
        else:
            # Mock 实现：模拟开始面试
            import uuid
            from datetime import datetime
            mock_result = InterviewStartResponse(
                interview_id=str(uuid.uuid4()),
                status=InterviewStatus.IN_PROGRESS,
                first_question={
                    "question_id": "q_001",
                    "question_type": "intro",
                    "content": f"你好，{request.candidate_name}！欢迎参加本次AI面试。请先做一个简单的自我介绍，包括你的教育背景、工作经历以及为什么对这个岗位感兴趣。",
                    "order": 1,
                    "expected_points": [
                        "教育背景介绍",
                        "主要工作经历",
                        "核心技能和优势",
                        "求职动机",
                    ],
                },
                total_questions=8,
                estimated_duration=request.duration,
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
            detail={"code": 500, "message": f"开始面试失败：{str(e)}"},
        )


# ==================== 面试对话接口 ====================

@router.post("/{interview_id}/chat", response_model=ResponseModel[InterviewChatResponse])
async def interview_chat(interview_id: str, request: InterviewChatRequest):
    """
    面试对话（发送回答，返回下一题+评估）

    候选人回答当前问题后，系统对回答进行评估，并返回下一个面试问题。
    每次调用会返回上一轮回答的评估结果和当前的新问题。

    - **interview_id**: 面试ID（路径参数）
    - **answer**: 候选人回答内容（必填，1-5000字符）
    - **tenant_id**: 租户ID（必填）

    返回当前问题、上一轮评估、是否为最后一题及剩余问题数。
    """
    try:
        if _has_orchestrator:
            # 调用 orchestrator 层进行对话
            result = await _interview_orchestrator.chat(
                interview_id=interview_id,
                answer=request.answer,
                tenant_id=request.tenant_id,
            )
            return success_response(data=result)
        else:
            # Mock 实现：模拟对话
            import uuid
            # 模拟评估和下一题
            mock_result = InterviewChatResponse(
                interview_id=interview_id,
                current_question={
                    "question_id": f"q_{uuid.uuid4().hex[:6]}",
                    "question_type": "technical",
                    "content": "请描述一下你在项目中遇到的最大技术挑战是什么，你是如何解决的？",
                    "order": 2,
                    "expected_points": [
                        "问题描述清晰",
                        "分析过程有条理",
                        "解决方案合理",
                        "总结反思到位",
                    ],
                },
                previous_evaluation={
                    "score": 82.0,
                    "strengths": [
                        "回答结构清晰，逻辑连贯",
                        "突出了自己的核心优势",
                        "表达流畅，自信大方",
                    ],
                    "improvements": [
                        "可以更具体地描述项目成果和数据",
                        "求职动机部分可以更深入",
                    ],
                    "covered_points": ["教育背景介绍", "主要工作经历", "核心技能和优势"],
                    "missing_points": ["求职动机"],
                },
                is_last=False,
                remaining_questions=6,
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
            detail={"code": 500, "message": f"面试对话失败：{str(e)}"},
        )


# ==================== 结束面试接口 ====================

@router.post("/{interview_id}/end", response_model=ResponseModel[InterviewReportResponse])
async def interview_end(interview_id: str, request: InterviewEndRequest):
    """
    结束面试，生成面试报告

    结束当前面试会话，系统生成完整的面试报告，包括综合评分、各维度评价、
    候选人亮点、关注点和推荐建议等。

    - **interview_id**: 面试ID（路径参数）
    - **tenant_id**: 租户ID（必填）
    - **reason**: 结束原因（可选，如正常结束/提前结束等）

    返回完整的面试报告，包含综合评价和详细分析。
    """
    try:
        if _has_orchestrator:
            # 调用 orchestrator 层结束面试
            result = await _interview_orchestrator.end_interview(
                interview_id=interview_id,
                tenant_id=request.tenant_id,
                reason=request.reason,
            )
            return success_response(data=result)
        else:
            # Mock 实现：模拟生成面试报告
            from datetime import datetime, timedelta
            now = datetime.now()
            start_time = now - timedelta(minutes=25)
            mock_result = InterviewReportResponse(
                interview_id=interview_id,
                resume_id="resume_mock_001",
                job_id="job_mock_001",
                tenant_id=request.tenant_id,
                candidate_name="张三",
                status=InterviewStatus.COMPLETED,
                overall_score=84.5,
                overall_level="良好",
                dimension_scores=[
                    {"dimension": "技术能力", "score": 88.0, "weight": 0.35, "comment": "技术基础扎实，有较强的问题解决能力"},
                    {"dimension": "项目经验", "score": 85.0, "weight": 0.25, "comment": "项目经验丰富，有大型项目参与经历"},
                    {"dimension": "沟通表达", "score": 82.0, "weight": 0.15, "comment": "表达清晰，逻辑较好"},
                    {"dimension": "学习能力", "score": 86.0, "weight": 0.15, "comment": "学习能力强，对新技术有热情"},
                    {"dimension": "综合素质", "score": 80.0, "weight": 0.10, "comment": "综合素质较好，有一定的抗压能力"},
                ],
                highlights=[
                    "名校硕士学历，教育背景优秀",
                    "5年以上开发经验，技术栈匹配度高",
                    "有大型高并发项目经验",
                    "具备团队管理经验",
                    "表达清晰，逻辑思维强",
                ],
                concerns=[
                    "AI/LLM相关经验较少",
                    "最近一份工作时长较短，需关注稳定性",
                    "对行业的理解可以更深入",
                ],
                summary="候选人整体表现良好，技术能力突出，项目经验丰富。具备较强的问题解决能力和学习能力，沟通表达清晰。与岗位要求匹配度较高，建议进入下一轮面试。",
                recommendation="强烈推荐进入下一轮技术面试，重点考察AI相关能力的学习潜力和深度技术理解。",
                questions_asked=[
                    {"question_id": "q1", "question_type": "intro", "content": "请做一个自我介绍", "order": 1, "expected_points": []},
                    {"question_id": "q2", "question_type": "technical", "content": "描述你遇到的最大技术挑战", "order": 2, "expected_points": []},
                    {"question_id": "q3", "question_type": "behavioral", "content": "描述一次团队冲突的经历", "order": 3, "expected_points": []},
                ],
                start_time=start_time,
                end_time=now,
                duration=25,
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
            detail={"code": 500, "message": f"结束面试失败：{str(e)}"},
        )


# ==================== 获取面试状态接口 ====================

@router.get("/{interview_id}", response_model=ResponseModel[InterviewStatusResponse])
async def interview_status(interview_id: str, tenant_id: str = None):
    """
    获取面试状态

    查询当前面试的状态信息，包括进行状态、当前问题进度等。

    - **interview_id**: 面试ID（路径参数）
    - **tenant_id**: 租户ID（查询参数，用于鉴权）

    返回面试状态、当前进度和时间信息。
    """
    try:
        if not tenant_id:
            raise ValueError("tenant_id 参数不能为空")

        if _has_orchestrator:
            # 调用 orchestrator 层查询状态
            result = await _interview_orchestrator.get_status(
                interview_id=interview_id,
                tenant_id=tenant_id,
            )
            return success_response(data=result)
        else:
            # Mock 实现：返回模拟状态
            from datetime import datetime, timedelta
            now = datetime.now()
            mock_result = InterviewStatusResponse(
                interview_id=interview_id,
                status=InterviewStatus.IN_PROGRESS,
                candidate_name="张三",
                current_question_order=3,
                total_questions=8,
                start_time=now - timedelta(minutes=10),
                last_active_time=now - timedelta(minutes=1),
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
            detail={"code": 500, "message": f"查询面试状态失败：{str(e)}"},
        )

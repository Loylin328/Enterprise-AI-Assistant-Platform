"""
编排Pipeline接口模块
提供招聘全链路流水线（简历初筛 + AI初面）的编排能力
"""

from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from app.schemas.common import ResponseModel, success_response

router = APIRouter()

# 尝试导入 orchestrator 层，若不存在则使用 mock 实现
try:
    from app.orchestrator.pipeline_orchestrator import PipelineOrchestrator
    _pipeline_orchestrator = PipelineOrchestrator()
    _has_orchestrator = True
except ImportError:
    _has_orchestrator = False


# ==================== 枚举定义 ====================

class PipelineStatus(str, Enum):
    """流水线状态枚举"""
    PENDING = "pending"            # 待执行
    RUNNING = "running"            # 执行中
    COMPLETED = "completed"        # 已完成
    FAILED = "failed"              # 执行失败
    CANCELLED = "cancelled"        # 已取消


class PipelineStage(str, Enum):
    """流水线阶段枚举"""
    RESUME_SCREENING = "resume_screening"    # 简历初筛
    AI_INTERVIEW = "ai_interview"            # AI初面
    REPORT_GENERATION = "report_generation"  # 报告生成


# ==================== 请求/响应模型 ====================

class RecruitmentPipelineRequest(BaseModel):
    """
    招聘全链路流水线请求模型

    Attributes:
        tenant_id: 租户ID
        job_id: 岗位ID
        resume_ids: 简历ID列表（批量）
        resume_texts: 简历文本列表（与resume_ids二选一）
        enable_interview: 是否启用AI初面环节
        interview_duration: 面试时长（分钟）
        focus_areas: 重点考察领域
        callback_url: 回调通知地址（可选）
    """
    tenant_id: str = Field(..., description="租户ID")
    job_id: str = Field(..., description="岗位ID")
    resume_ids: Optional[List[str]] = Field(default=None, description="简历ID列表")
    resume_texts: Optional[List[str]] = Field(default=None, description="简历文本列表")
    enable_interview: bool = Field(default=True, description="是否启用AI初面环节")
    interview_duration: int = Field(default=30, ge=5, le=120, description="面试时长（分钟）")
    focus_areas: List[str] = Field(default_factory=list, description="重点考察领域")
    callback_url: Optional[str] = Field(default=None, description="回调通知地址")


class StageResult(BaseModel):
    """
    阶段执行结果

    Attributes:
        stage: 阶段名称
        status: 阶段状态
        started_at: 开始时间
        completed_at: 完成时间
        result: 阶段结果数据
    """
    stage: PipelineStage = Field(description="阶段名称")
    status: PipelineStatus = Field(description="阶段状态")
    started_at: Optional[datetime] = Field(default=None, description="开始时间")
    completed_at: Optional[datetime] = Field(default=None, description="完成时间")
    result: Optional[Dict[str, Any]] = Field(default=None, description="阶段结果数据")


class RecruitmentPipelineResponse(BaseModel):
    """
    招聘流水线响应模型

    Attributes:
        pipeline_id: 流水线ID
        tenant_id: 租户ID
        job_id: 岗位ID
        status: 整体状态
        total_resumes: 总简历数
        processed_count: 已处理数量
        stages: 各阶段执行情况
        final_report: 最终报告（完成时返回）
        created_at: 创建时间
        completed_at: 完成时间
    """
    pipeline_id: str = Field(description="流水线ID")
    tenant_id: str = Field(description="租户ID")
    job_id: str = Field(description="岗位ID")
    status: PipelineStatus = Field(description="整体状态")
    total_resumes: int = Field(description="总简历数")
    processed_count: int = Field(description="已处理数量")
    stages: List[StageResult] = Field(default_factory=list, description="各阶段执行情况")
    final_report: Optional[Dict[str, Any]] = Field(default=None, description="最终报告")
    created_at: datetime = Field(description="创建时间")
    completed_at: Optional[datetime] = Field(default=None, description="完成时间")


# ==================== 启动招聘全链路流水线接口 ====================

@router.post("/recruitment", response_model=ResponseModel[RecruitmentPipelineResponse])
async def pipeline_recruitment(request: RecruitmentPipelineRequest):
    """
    启动招聘全链路流水线

    一键执行招聘全流程：简历初筛 -> AI初面 -> 综合报告。
    支持批量处理多份简历，自动完成筛选和面试，生成综合评估报告。

    - **tenant_id**: 租户ID（必填）
    - **job_id**: 岗位ID（必填）
    - **resume_ids**: 简历ID列表（与resume_texts二选一）
    - **resume_texts**: 简历文本列表（与resume_ids二选一）
    - **enable_interview**: 是否启用AI初面（默认开启）
    - **interview_duration**: 面试时长，单位分钟（默认30）
    - **focus_areas**: 重点考察领域列表（可选）
    - **callback_url**: 完成后回调通知地址（可选）

    返回流水线ID和初始状态。流水线为异步执行，可通过查询接口获取进度和结果。
    """
    try:
        # 参数校验
        if not request.resume_ids and not request.resume_texts:
            raise ValueError("resume_ids 和 resume_texts 至少需提供一个")

        total_resumes = len(request.resume_ids or []) + len(request.resume_texts or [])
        if total_resumes == 0:
            raise ValueError("至少需要提供一份简历")

        if total_resumes > 100:
            raise ValueError("单次最多处理100份简历")

        if _has_orchestrator:
            # 调用 orchestrator 层启动流水线
            result = await _pipeline_orchestrator.start_recruitment_pipeline(
                tenant_id=request.tenant_id,
                job_id=request.job_id,
                resume_ids=request.resume_ids,
                resume_texts=request.resume_texts,
                enable_interview=request.enable_interview,
                interview_duration=request.interview_duration,
                focus_areas=request.focus_areas,
                callback_url=request.callback_url,
            )
            return success_response(data=result)
        else:
            # Mock 实现：模拟启动流水线
            import uuid
            from datetime import datetime
            now = datetime.now()

            stages = [
                StageResult(
                    stage=PipelineStage.RESUME_SCREENING,
                    status=PipelineStatus.RUNNING,
                    started_at=now,
                    completed_at=None,
                    result=None,
                ),
            ]
            if request.enable_interview:
                stages.append(StageResult(
                    stage=PipelineStage.AI_INTERVIEW,
                    status=PipelineStatus.PENDING,
                    started_at=None,
                    completed_at=None,
                    result=None,
                ))
            stages.append(StageResult(
                stage=PipelineStage.REPORT_GENERATION,
                status=PipelineStatus.PENDING,
                started_at=None,
                completed_at=None,
                result=None,
            ))

            mock_result = RecruitmentPipelineResponse(
                pipeline_id=str(uuid.uuid4()),
                tenant_id=request.tenant_id,
                job_id=request.job_id,
                status=PipelineStatus.RUNNING,
                total_resumes=total_resumes,
                processed_count=0,
                stages=stages,
                final_report=None,
                created_at=now,
                completed_at=None,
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
            detail={"code": 500, "message": f"启动招聘流水线失败：{str(e)}"},
        )


# ==================== 获取流水线状态接口 ====================

@router.get("/{pipeline_id}", response_model=ResponseModel[RecruitmentPipelineResponse])
async def pipeline_status(pipeline_id: str, tenant_id: str = None):
    """
    获取流水线执行状态和结果

    查询招聘流水线的执行进度、各阶段状态和最终结果。

    - **pipeline_id**: 流水线ID（路径参数）
    - **tenant_id**: 租户ID（查询参数，用于鉴权）

    返回流水线完整信息，包括各阶段执行情况和最终报告（如已完成）。
    """
    try:
        if not tenant_id:
            raise ValueError("tenant_id 参数不能为空")

        if _has_orchestrator:
            # 调用 orchestrator 层查询流水线状态
            result = await _pipeline_orchestrator.get_pipeline_status(
                pipeline_id=pipeline_id,
                tenant_id=tenant_id,
            )
            return success_response(data=result)
        else:
            # Mock 实现：返回模拟流水线状态（模拟执行完成的状态）
            from datetime import datetime, timedelta
            now = datetime.now()
            start_time = now - timedelta(minutes=15)

            mock_result = RecruitmentPipelineResponse(
                pipeline_id=pipeline_id,
                tenant_id=tenant_id,
                job_id="job_mock_001",
                status=PipelineStatus.COMPLETED,
                total_resumes=5,
                processed_count=5,
                stages=[
                    StageResult(
                        stage=PipelineStage.RESUME_SCREENING,
                        status=PipelineStatus.COMPLETED,
                        started_at=start_time,
                        completed_at=start_time + timedelta(minutes=3),
                        result={
                            "total": 5,
                            "passed": 3,
                            "avg_score": 78.6,
                            "candidates": [
                                {"rank": 1, "name": "张三", "score": 92.5, "level": "excellent"},
                                {"rank": 2, "name": "李四", "score": 85.0, "level": "good"},
                                {"rank": 3, "name": "王五", "score": 78.5, "level": "good"},
                            ],
                        },
                    ),
                    StageResult(
                        stage=PipelineStage.AI_INTERVIEW,
                        status=PipelineStatus.COMPLETED,
                        started_at=start_time + timedelta(minutes=3),
                        completed_at=start_time + timedelta(minutes=12),
                        result={
                            "total_interviewed": 3,
                            "avg_score": 82.3,
                            "candidates": [
                                {"name": "张三", "interview_score": 88.0, "recommendation": "强烈推荐"},
                                {"name": "李四", "interview_score": 80.5, "recommendation": "推荐"},
                                {"name": "王五", "interview_score": 78.5, "recommendation": "待定"},
                            ],
                        },
                    ),
                    StageResult(
                        stage=PipelineStage.REPORT_GENERATION,
                        status=PipelineStatus.COMPLETED,
                        started_at=start_time + timedelta(minutes=12),
                        completed_at=now,
                        result={
                            "report_id": "report_mock_001",
                            "summary": "本次招聘共收到5份简历，经过简历初筛3人进入AI初面，综合评估后2人推荐进入下一轮。",
                        },
                    ),
                ],
                final_report={
                    "report_id": "report_mock_001",
                    "generated_at": now,
                    "job_id": "job_mock_001",
                    "total_resumes": 5,
                    "screening_passed": 3,
                    "interview_completed": 3,
                    "recommended": 2,
                    "top_candidates": [
                        {
                            "rank": 1,
                            "name": "张三",
                            "resume_score": 92.5,
                            "interview_score": 88.0,
                            "total_score": 90.25,
                            "recommendation": "强烈推荐",
                            "highlights": ["名校背景", "技术扎实", "项目经验丰富"],
                        },
                        {
                            "rank": 2,
                            "name": "李四",
                            "resume_score": 85.0,
                            "interview_score": 80.5,
                            "total_score": 82.75,
                            "recommendation": "推荐",
                            "highlights": ["数据分析能力强", "行业经验匹配"],
                        },
                    ],
                    "conclusion": "整体候选人质量较好，建议优先安排张三和李四进行下一轮技术面试。",
                },
                created_at=start_time,
                completed_at=now,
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
            detail={"code": 500, "message": f"查询流水线状态失败：{str(e)}"},
        )

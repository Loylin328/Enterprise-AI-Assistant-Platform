"""
编排 Pipeline 接口模块
基于 LangGraph run_pipeline：简历初筛 → AI 初面 → 综合报告。
"""

from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from app.schemas.common import ResponseModel, success_response
from app.langgraph_adapter import pipeline_start, pipeline_status

router = APIRouter()


class PipelineStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class PipelineStage(str, Enum):
    RESUME_SCREENING = "resume_screening"
    AI_INTERVIEW = "ai_interview"
    REPORT_GENERATION = "report_generation"


class RecruitmentPipelineRequest(BaseModel):
    tenant_id: str = Field(..., description="租户ID")
    job_id: str = Field(..., description="岗位ID")
    resume_ids: Optional[List[str]] = Field(default=None, description="简历ID列表")
    resume_texts: Optional[List[str]] = Field(default=None, description="简历文本列表")
    enable_interview: bool = Field(default=True, description="是否启用AI初面")
    interview_duration: int = Field(default=30, ge=5, le=120)
    focus_areas: List[str] = Field(default_factory=list)
    callback_url: Optional[str] = Field(default=None)


class StageResult(BaseModel):
    stage: PipelineStage
    status: PipelineStatus
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    result: Optional[Dict[str, Any]] = None


class RecruitmentPipelineResponse(BaseModel):
    pipeline_id: str
    tenant_id: str
    job_id: str
    status: PipelineStatus
    total_resumes: int
    processed_count: int
    stages: List[StageResult] = Field(default_factory=list)
    final_report: Optional[Dict[str, Any]] = None
    created_at: datetime
    completed_at: Optional[datetime] = None


@router.post("/recruitment", response_model=ResponseModel[RecruitmentPipelineResponse])
async def pipeline_recruitment(request: RecruitmentPipelineRequest):
    try:
        if not request.resume_ids and not request.resume_texts:
            raise ValueError("resume_ids 和 resume_texts 至少需提供一个")
        total = len(request.resume_ids or []) + len(request.resume_texts or [])
        if total == 0 or total > 100:
            raise ValueError("简历数量需在 1-100 之间")

        result = await pipeline_start(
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
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail={"code": 400, "message": str(e)})
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                            detail={"code": 500, "message": f"启动流水线失败：{str(e)}"})


@router.get("/{pipeline_id}", response_model=ResponseModel[RecruitmentPipelineResponse])
async def pipeline_status_endpoint(pipeline_id: str, tenant_id: str = None):
    if not tenant_id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail={"code": 400, "message": "tenant_id 参数不能为空"})
    result = await pipeline_status(pipeline_id=pipeline_id, tenant_id=tenant_id)
    if result is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail={"code": 404, "message": "流水线不存在"})
    return success_response(data=result)

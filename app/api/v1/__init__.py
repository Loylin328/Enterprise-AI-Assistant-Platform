"""
API v1 版本包
包含四大智能体的接口路由
"""

from fastapi import APIRouter

from app.api.v1.qa import router as qa_router
from app.api.v1.exam import router as exam_router
from app.api.v1.resume import router as resume_router
from app.api.v1.interview import router as interview_router
from app.api.v1.pipeline import router as pipeline_router

# v1 版本总路由
api_router = APIRouter(prefix="/api/v1")

# 注册各模块路由
api_router.include_router(qa_router, prefix="/qa", tags=["知识问答"])
api_router.include_router(exam_router, prefix="/exam", tags=["培训考核"])
api_router.include_router(resume_router, prefix="/resume", tags=["招聘初筛"])
api_router.include_router(interview_router, prefix="/interview", tags=["AI初面"])
api_router.include_router(pipeline_router, prefix="/pipeline", tags=["编排Pipeline"])

__all__ = ["api_router"]

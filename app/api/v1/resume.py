"""
招聘初筛接口模块
基于 LangGraph Resume Agent：结构化抽取 → 六维评分 → 阈值检查 → 报告。
"""

from fastapi import APIRouter, HTTPException, status, UploadFile, File, Form

from app.schemas.common import ResponseModel, success_response
from app.schemas.resume import (
    ResumeAnalyzeRequest,
    ResumeUploadResponse,
    ResumeAnalysisResult,
)
from app.langgraph_adapter import resume_upload, resume_analyze, resume_result

router = APIRouter()

ALLOWED_TYPES = {
    "application/pdf",
    "application/msword",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


@router.post("/upload", response_model=ResponseModel[ResumeUploadResponse])
async def resume_upload_endpoint(
    file: UploadFile = File(..., description="简历文件"),
    tenant_id: str = Form(..., description="租户ID"),
):
    try:
        if file.content_type not in ALLOWED_TYPES:
            raise ValueError("仅支持 PDF、DOC、DOCX 格式的简历文件")
        content = await file.read()
        if len(content) > 10 * 1024 * 1024:
            raise ValueError("简历文件大小不能超过10MB")
        result = await resume_upload(
            file_name=file.filename or "resume.pdf",
            file_content=content,
            file_type=file.content_type or "",
            tenant_id=tenant_id,
        )
        return success_response(data=result)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail={"code": 400, "message": str(e)})
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                            detail={"code": 500, "message": f"上传简历失败：{str(e)}"})


@router.post("/analyze", response_model=ResponseModel[ResumeAnalysisResult])
async def resume_analyze_endpoint(request: ResumeAnalyzeRequest):
    try:
        result = await resume_analyze(
            resume_text=request.resume_text,
            resume_url=str(request.resume_url) if request.resume_url else None,
            tenant_id=request.tenant_id,
            job_id=request.job_id,
            job_description=request.job_description,
        )
        return success_response(data=result)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail={"code": 400, "message": str(e)})
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                            detail={"code": 500, "message": f"简历分析失败：{str(e)}"})


@router.get("/{resume_id}", response_model=ResponseModel[ResumeAnalysisResult])
async def resume_result_endpoint(resume_id: str, tenant_id: str = None):
    if not tenant_id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail={"code": 400, "message": "tenant_id 参数不能为空"})
    result = await resume_result(resume_id=resume_id, tenant_id=tenant_id)
    if result is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail={"code": 404, "message": "简历分析结果不存在"})
    return success_response(data=result)

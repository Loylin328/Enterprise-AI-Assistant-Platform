"""
招聘初筛接口模块
提供简历上传、简历分析和分析结果查询功能
"""

from fastapi import APIRouter, HTTPException, status, UploadFile, File, Form

from app.schemas.common import ResponseModel, success_response
from app.schemas.resume import (
    ResumeAnalyzeRequest,
    ResumeUploadResponse,
    ResumeAnalysisResult,
    ResumeStatus,
)

router = APIRouter()

# 尝试导入 orchestrator 层，若不存在则使用 mock 实现
try:
    from app.orchestrator.resume_orchestrator import ResumeOrchestrator
    _resume_orchestrator = ResumeOrchestrator()
    _has_orchestrator = True
except ImportError:
    _has_orchestrator = False


# ==================== 上传简历文件接口 ====================

@router.post("/upload", response_model=ResponseModel[ResumeUploadResponse])
async def resume_upload(
    file: UploadFile = File(..., description="简历PDF文件"),
    tenant_id: str = Form(..., description="租户ID"),
):
    """
    上传PDF简历文件

    接收上传的PDF简历文件，保存并返回简历ID和文件访问地址。
    支持的文件格式：PDF（推荐）

    - **file**: PDF简历文件（必填，multipart/form-data）
    - **tenant_id**: 租户ID（必填，form-data）

    返回简历ID，可用于后续的简历分析接口。
    """
    try:
        # 校验文件类型
        allowed_types = ["application/pdf", "application/msword",
                         "application/vnd.openxmlformats-officedocument.wordprocessingml.document"]
        if file.content_type not in allowed_types:
            raise ValueError("仅支持 PDF、DOC、DOCX 格式的简历文件")

        # 校验文件大小（限制 10MB）
        file_size = 0
        content = await file.read()
        file_size = len(content)
        if file_size > 10 * 1024 * 1024:
            raise ValueError("简历文件大小不能超过10MB")

        if _has_orchestrator:
            # 调用 orchestrator 层处理上传
            result = await _resume_orchestrator.upload_resume(
                file_name=file.filename,
                file_content=content,
                file_type=file.content_type,
                tenant_id=tenant_id,
            )
            return success_response(data=result)
        else:
            # Mock 实现：模拟上传
            import uuid
            from datetime import datetime
            mock_result = ResumeUploadResponse(
                resume_id=str(uuid.uuid4()),
                file_name=file.filename or "resume.pdf",
                file_size=file_size,
                file_url=f"https://cdn.example.com/resumes/{tenant_id}/{uuid.uuid4()}.pdf",
                upload_time=datetime.now(),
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
            detail={"code": 500, "message": f"上传简历失败：{str(e)}"},
        )


# ==================== 分析简历接口 ====================

@router.post("/analyze", response_model=ResponseModel[ResumeAnalysisResult])
async def resume_analyze(request: ResumeAnalyzeRequest):
    """
    分析简历内容

    接收简历文本或文件URL，调用AI进行智能解析和分析，提取关键信息并进行岗位匹配评估。

    - **resume_text**: 简历文本内容（与 resume_url 二选一）
    - **resume_url**: 简历文件URL（与 resume_text 二选一）
    - **tenant_id**: 租户ID（必填）
    - **job_id**: 目标岗位ID（可选，用于匹配度分析）
    - **job_description**: 岗位描述（可选，用于匹配度分析）

    返回解析后的简历结构化数据，包括个人信息、教育经历、工作经历、技能列表及岗位匹配分析。
    """
    try:
        # 参数校验：至少提供一种简历输入方式
        if not request.resume_text and not request.resume_url:
            raise ValueError("resume_text 和 resume_url 至少需提供一个")

        if _has_orchestrator:
            # 调用 orchestrator 层进行简历分析
            result = await _resume_orchestrator.analyze(
                resume_text=request.resume_text,
                tenant_id=request.tenant_id,
                job_id=request.job_id,
                job_description=request.job_description,
            )
            return success_response(data=result)
        else:
            # Mock 实现：模拟简历分析
            import uuid
            from datetime import datetime, timedelta
            now = datetime.now()
            mock_result = ResumeAnalysisResult(
                resume_id=str(uuid.uuid4()),
                tenant_id=request.tenant_id,
                status=ResumeStatus.COMPLETED,
                personal_info={
                    "name": "张三",
                    "phone": "138****8888",
                    "email": "zhangsan@example.com",
                    "age": 28,
                    "gender": "男",
                    "location": "北京市",
                    "current_company": "某科技有限公司",
                    "current_position": "高级Python开发工程师",
                    "years_of_experience": 5.5,
                },
                education=[
                    {
                        "school": "北京大学",
                        "major": "计算机科学与技术",
                        "degree": "硕士",
                        "start_date": "2015-09",
                        "end_date": "2018-06",
                    },
                    {
                        "school": "清华大学",
                        "major": "软件工程",
                        "degree": "本科",
                        "start_date": "2011-09",
                        "end_date": "2015-06",
                    },
                ],
                work_experience=[
                    {
                        "company": "某科技有限公司",
                        "position": "高级Python开发工程师",
                        "start_date": "2021-03",
                        "end_date": "至今",
                        "description": "负责核心业务系统的架构设计与开发，带领5人团队完成多个重点项目。",
                        "achievements": [
                            "主导微服务架构改造，系统性能提升40%",
                            "设计并实现数据处理平台，日处理数据量达千万级",
                            "优化核心算法，响应时间从3s降至500ms",
                        ],
                    },
                    {
                        "company": "某互联网公司",
                        "position": "Python开发工程师",
                        "start_date": "2018-07",
                        "end_date": "2021-02",
                        "description": "参与电商平台后端开发，负责订单系统和支付模块。",
                        "achievements": [
                            "参与双十一大促技术保障，系统零故障",
                            "重构订单创建流程，性能提升30%",
                        ],
                    },
                ],
                skills=[
                    {"skill": "Python", "proficiency": "精通", "years": 6},
                    {"skill": "Django/Flask", "proficiency": "精通", "years": 5},
                    {"skill": "MySQL", "proficiency": "熟练", "years": 5},
                    {"skill": "Redis", "proficiency": "熟练", "years": 4},
                    {"skill": "Docker/K8s", "proficiency": "熟练", "years": 3},
                    {"skill": "AI/LLM", "proficiency": "了解", "years": 1},
                ],
                job_match={
                    "match_score": 87.5,
                    "match_level": "good",
                    "strengths": [
                        "知名院校硕士学历，教育背景优秀",
                        "5年以上Python开发经验，技术扎实",
                        "有带团队经验，具备一定管理能力",
                        "有大型项目经验，处理过高并发场景",
                    ],
                    "weaknesses": [
                        "AI/LLM相关经验较少，可能需要学习时间",
                        "最近一份工作仅2年多，稳定性一般",
                    ],
                    "suggestions": [
                        "建议重点考察AI相关能力的学习潜力",
                        "建议了解离职原因，评估稳定性",
                    ],
                } if request.job_id or request.job_description else None,
                summary="候选人背景优秀，名校硕士学历，5年以上Python开发经验，有大型项目和团队管理经验。技术栈匹配度高，具备较强的问题解决能力和架构思维。建议进入下一轮技术面试。",
                created_at=now - timedelta(seconds=30),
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
            detail={"code": 500, "message": f"简历分析失败：{str(e)}"},
        )


# ==================== 获取分析结果接口 ====================

@router.get("/{resume_id}", response_model=ResponseModel[ResumeAnalysisResult])
async def resume_result(resume_id: str, tenant_id: str = None):
    """
    获取简历分析结果

    根据简历ID查询分析结果。如果分析尚未完成，返回当前状态。

    - **resume_id**: 简历ID（路径参数）
    - **tenant_id**: 租户ID（查询参数，用于鉴权）

    返回简历分析的完整结果，包括结构化信息和匹配分析。
    """
    try:
        if not tenant_id:
            raise ValueError("tenant_id 参数不能为空")

        if _has_orchestrator:
            # 调用 orchestrator 层查询结果
            result = await _resume_orchestrator.get_result(
                resume_id=resume_id,
                tenant_id=tenant_id,
            )
            return success_response(data=result)
        else:
            # Mock 实现：返回模拟结果
            from datetime import datetime, timedelta
            now = datetime.now()
            mock_result = ResumeAnalysisResult(
                resume_id=resume_id,
                tenant_id=tenant_id,
                status=ResumeStatus.COMPLETED,
                personal_info={
                    "name": "李四",
                    "phone": "139****6666",
                    "email": "lisi@example.com",
                    "age": 26,
                    "gender": "女",
                    "location": "上海市",
                    "current_company": "某金融科技公司",
                    "current_position": "数据分析师",
                    "years_of_experience": 3.0,
                },
                education=[
                    {
                        "school": "复旦大学",
                        "major": "统计学",
                        "degree": "硕士",
                        "start_date": "2018-09",
                        "end_date": "2021-06",
                    },
                ],
                work_experience=[
                    {
                        "company": "某金融科技公司",
                        "position": "数据分析师",
                        "start_date": "2021-07",
                        "end_date": "至今",
                        "description": "负责风控数据分析和模型优化。",
                        "achievements": [
                            "优化风控模型，坏账率下降15%",
                            "搭建数据分析平台，提升团队效率50%",
                        ],
                    },
                ],
                skills=[
                    {"skill": "Python", "proficiency": "熟练", "years": 4},
                    {"skill": "SQL", "proficiency": "精通", "years": 5},
                    {"skill": "数据分析", "proficiency": "精通", "years": 3},
                ],
                summary="候选人统计学硕士背景，3年数据分析经验，有金融行业风控经验，数据敏感度高。",
                created_at=now - timedelta(hours=1),
                completed_at=now - timedelta(hours=1) + timedelta(minutes=2),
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
            detail={"code": 500, "message": f"查询简历分析结果失败：{str(e)}"},
        )

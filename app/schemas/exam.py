"""
培训考核相关 Schema
定义考核接口的请求和响应数据模型
"""

from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum
from pydantic import BaseModel, Field


# ==================== 枚举定义 ====================

class ExamStatus(str, Enum):
    """考核状态枚举"""
    PENDING = "pending"          # 待批改
    GRADING = "grading"          # 批改中
    GRADED = "graded"            # 已批改（待审核）
    REVIEWING = "reviewing"      # 审核中
    APPROVED = "approved"        # 审核通过
    REJECTED = "rejected"        # 审核驳回


class ReviewAction(str, Enum):
    """审核操作枚举"""
    APPROVE = "approve"          # 通过
    MODIFY = "modify"            # 修改后通过（支持整体改分或逐题改分）
    REJECT = "reject"            # 驳回
    REGRADE = "regrade"          # 发起重判（重新执行自动批改）


# ==================== 请求模型 ====================

class ExamSubmitRequest(BaseModel):
    """
    提交试卷请求模型

    Attributes:
        exam_code: 试卷编号
        user_id: 考生ID
        tenant_id: 租户ID
        answers: 答题内容列表
        duration: 答题用时（秒）
    """
    exam_code: str = Field(..., description="试卷编号")
    user_id: str = Field(..., description="考生ID")
    tenant_id: str = Field(..., description="租户ID")
    answers: List[Dict[str, Any]] = Field(..., description="答题内容列表")
    duration: int = Field(default=0, ge=0, description="答题用时（秒）")


class ExamReviewRequest(BaseModel):
    """
    人工审核请求模型

    Attributes:
        action: 审核操作（approve/modify/reject）
        reviewer_id: 审核人ID
        comment: 审核意见
        modified_score: 修改后的分数（modify 时必填）
    """
    action: ReviewAction = Field(..., description="审核操作：approve/modify/reject/regrade")
    reviewer_id: str = Field(..., description="审核人ID")
    comment: Optional[str] = Field(default=None, max_length=1000, description="审核意见")
    modified_score: Optional[float] = Field(default=None, ge=0, le=100, description="修改后的总分（整体改分）")
    modifications: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="逐题改分列表：[{question_id, new_score, comment}]",
    )


class ExamListQuery(BaseModel):
    """
    考核列表查询参数

    Attributes:
        tenant_id: 租户ID
        user_id: 考生ID（可选）
        status: 考核状态（可选）
        page: 页码
        page_size: 每页条数
    """
    tenant_id: str = Field(..., description="租户ID")
    user_id: Optional[str] = Field(default=None, description="考生ID")
    status: Optional[ExamStatus] = Field(default=None, description="考核状态")
    page: int = Field(default=1, ge=1, description="页码")
    page_size: int = Field(default=10, ge=1, le=100, description="每页条数")


# ==================== 响应模型 ====================

class ExamQuestionResult(BaseModel):
    """
    单题批改结果

    Attributes:
        question_id: 题目ID
        question_type: 题目类型
        user_answer: 用户答案
        correct_answer: 正确答案
        score: 得分
        max_score: 满分
        is_correct: 是否正确
        feedback: AI批改评语
    """
    question_id: str = Field(description="题目ID")
    question_type: str = Field(description="题目类型")
    user_answer: Any = Field(description="用户答案")
    correct_answer: Any = Field(description="正确答案")
    score: float = Field(description="得分")
    max_score: float = Field(description="满分")
    is_correct: bool = Field(description="是否正确")
    feedback: Optional[str] = Field(default=None, description="AI批改评语")
    needs_review: bool = Field(default=False, description="是否需人工复核（自动批改失败/低置信度）")


class ExamResultResponse(BaseModel):
    """
    考核结果响应模型

    Attributes:
        exam_id: 考核记录ID
        exam_code: 试卷编号
        user_id: 考生ID
        tenant_id: 租户ID
        status: 考核状态
        total_score: 总得分
        max_score: 满分
        correct_count: 正确题数
        total_count: 总题数
        results: 各题详细结果
        ai_feedback: AI总体评语
        duration: 答题用时（秒）
        created_at: 提交时间
        graded_at: 批改完成时间
    """
    exam_id: str = Field(description="考核记录ID")
    exam_code: str = Field(description="试卷编号")
    user_id: str = Field(description="考生ID")
    tenant_id: str = Field(description="租户ID")
    status: ExamStatus = Field(description="考核状态")
    total_score: float = Field(description="总得分")
    max_score: float = Field(description="满分")
    correct_count: int = Field(description="正确题数")
    total_count: int = Field(description="总题数")
    results: List[ExamQuestionResult] = Field(default_factory=list, description="各题详细结果")
    needs_review_count: int = Field(default=0, description="需人工复核题数")
    ai_feedback: Optional[str] = Field(default=None, description="AI总体评语")
    duration: int = Field(description="答题用时（秒）")
    created_at: datetime = Field(description="提交时间")
    graded_at: Optional[datetime] = Field(default=None, description="批改完成时间")


class ExamListItem(BaseModel):
    """
    考核列表项

    Attributes:
        exam_id: 考核记录ID
        exam_code: 试卷编号
        user_id: 考生ID
        status: 考核状态
        total_score: 总得分
        max_score: 满分
        created_at: 提交时间
    """
    exam_id: str = Field(description="考核记录ID")
    exam_code: str = Field(description="试卷编号")
    user_id: str = Field(description="考生ID")
    status: ExamStatus = Field(description="考核状态")
    total_score: Optional[float] = Field(default=None, description="总得分")
    max_score: float = Field(description="满分")
    created_at: datetime = Field(description="提交时间")


class ExamSubmitResponse(BaseModel):
    """
    提交试卷响应模型

    Attributes:
        exam_id: 考核记录ID
        status: 考核状态
        message: 提示信息
    """
    exam_id: str = Field(description="考核记录ID")
    status: ExamStatus = Field(description="考核状态")
    message: str = Field(description="提示信息")


class ExamReviewResponse(BaseModel):
    """
    审核响应模型

    Attributes:
        exam_id: 考核记录ID
        status: 审核后状态
        final_score: 最终分数
        comment: 审核意见
    """
    exam_id: str = Field(description="考核记录ID")
    status: ExamStatus = Field(description="审核后状态")
    final_score: Optional[float] = Field(default=None, description="最终分数（重判后待审核时为空）")
    comment: Optional[str] = Field(default=None, description="审核意见")

"""
AI初面相关 Schema
定义AI面试接口的请求和响应数据模型
"""

from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum
from pydantic import BaseModel, Field


# ==================== 枚举定义 ====================

class InterviewStatus(str, Enum):
    """面试状态枚举"""
    NOT_STARTED = "not_started"  # 未开始
    IN_PROGRESS = "in_progress"  # 进行中
    COMPLETED = "completed"      # 已完成
    CANCELLED = "cancelled"      # 已取消


class QuestionType(str, Enum):
    """问题类型枚举"""
    INTRO = "intro"              # 自我介绍
    TECHNICAL = "technical"      # 技术问题
    BEHAVIORAL = "behavioral"    # 行为问题
    SITUATIONAL = "situational"  # 情景题
    CLOSING = "closing"          # 收尾问题


# ==================== 请求模型 ====================

class InterviewStartRequest(BaseModel):
    """
    开始面试请求模型

    Attributes:
        resume_id: 简历ID
        job_id: 岗位ID
        tenant_id: 租户ID
        candidate_name: 候选人姓名
        duration: 预计面试时长（分钟）
        focus_areas: 重点考察领域
    """
    resume_id: str = Field(..., description="简历ID")
    job_id: str = Field(..., description="岗位ID")
    tenant_id: str = Field(..., description="租户ID")
    candidate_name: str = Field(..., description="候选人姓名")
    duration: int = Field(default=30, ge=5, le=120, description="预计面试时长（分钟）")
    focus_areas: List[str] = Field(default_factory=list, description="重点考察领域")


class InterviewChatRequest(BaseModel):
    """
    面试对话请求模型

    Attributes:
        answer: 候选人回答内容
        tenant_id: 租户ID
    """
    answer: str = Field(..., min_length=1, max_length=5000, description="候选人回答内容")
    tenant_id: str = Field(..., description="租户ID")


class InterviewEndRequest(BaseModel):
    """
    结束面试请求模型

    Attributes:
        tenant_id: 租户ID
        reason: 结束原因
    """
    tenant_id: str = Field(..., description="租户ID")
    reason: Optional[str] = Field(default=None, description="结束原因")


# ==================== 响应模型 ====================

class InterviewQuestion(BaseModel):
    """
    面试问题模型

    Attributes:
        question_id: 问题ID
        question_type: 问题类型
        content: 问题内容
        order: 问题序号
        expected_points: 期望考察点
    """
    question_id: str = Field(description="问题ID")
    question_type: QuestionType = Field(description="问题类型")
    content: str = Field(description="问题内容")
    order: int = Field(description="问题序号")
    expected_points: List[str] = Field(default_factory=list, description="期望考察点")


class AnswerEvaluation(BaseModel):
    """
    回答评估模型

    Attributes:
        score: 回答得分（0-100）
        strengths: 回答亮点
        improvements: 改进建议
        covered_points: 命中的考察点
        missing_points: 缺失的考察点
    """
    score: float = Field(description="回答得分（0-100）")
    strengths: List[str] = Field(default_factory=list, description="回答亮点")
    improvements: List[str] = Field(default_factory=list, description="改进建议")
    covered_points: List[str] = Field(default_factory=list, description="命中的考察点")
    missing_points: List[str] = Field(default_factory=list, description="缺失的考察点")


class InterviewChatResponse(BaseModel):
    """
    面试对话响应模型

    Attributes:
        interview_id: 面试ID
        current_question: 当前问题
        previous_evaluation: 上一轮回答的评估
        is_last: 是否是最后一个问题
        remaining_questions: 剩余问题数
    """
    interview_id: str = Field(description="面试ID")
    current_question: Optional[InterviewQuestion] = Field(default=None, description="当前问题（最后一题后为null）")
    previous_evaluation: Optional[AnswerEvaluation] = Field(default=None, description="上一轮回答评估")
    is_last: bool = Field(description="是否是最后一个问题")
    remaining_questions: int = Field(description="剩余问题数")


class InterviewStartResponse(BaseModel):
    """
    开始面试响应模型

    Attributes:
        interview_id: 面试ID
        status: 面试状态
        first_question: 第一个问题
        total_questions: 总问题数
        estimated_duration: 预计时长（分钟）
    """
    interview_id: str = Field(description="面试ID")
    status: InterviewStatus = Field(description="面试状态")
    first_question: InterviewQuestion = Field(description="第一个问题")
    total_questions: int = Field(description="总问题数")
    estimated_duration: int = Field(description="预计时长（分钟）")


class InterviewDimensionScore(BaseModel):
    """
    维度评分模型

    Attributes:
        dimension: 维度名称
        score: 得分（0-100）
        weight: 权重
        comment: 评语
    """
    dimension: str = Field(description="维度名称")
    score: float = Field(description="得分（0-100）")
    weight: float = Field(description="权重")
    comment: Optional[str] = Field(default=None, description="评语")


class InterviewReportResponse(BaseModel):
    """
    面试报告响应模型

    Attributes:
        interview_id: 面试ID
        resume_id: 简历ID
        job_id: 岗位ID
        tenant_id: 租户ID
        candidate_name: 候选人姓名
        status: 面试状态
        overall_score: 综合得分
        overall_level: 综合评级
        dimension_scores: 各维度评分
        highlights: 候选人亮点
        concerns: 关注点
        summary: 综合评价
        recommendation: 推荐建议
        questions_asked: 提问列表
        start_time: 开始时间
        end_time: 结束时间
        duration: 实际时长（分钟）
    """
    interview_id: str = Field(description="面试ID")
    resume_id: str = Field(description="简历ID")
    job_id: str = Field(description="岗位ID")
    tenant_id: str = Field(description="租户ID")
    candidate_name: str = Field(description="候选人姓名")
    status: InterviewStatus = Field(description="面试状态")
    overall_score: float = Field(description="综合得分")
    overall_level: str = Field(description="综合评级")
    dimension_scores: List[InterviewDimensionScore] = Field(default_factory=list, description="各维度评分")
    highlights: List[str] = Field(default_factory=list, description="候选人亮点")
    concerns: List[str] = Field(default_factory=list, description="关注点")
    summary: str = Field(description="综合评价")
    recommendation: str = Field(description="推荐建议")
    questions_asked: List[InterviewQuestion] = Field(default_factory=list, description="提问列表")
    start_time: datetime = Field(description="开始时间")
    end_time: datetime = Field(description="结束时间")
    duration: int = Field(description="实际时长（分钟）")


class InterviewStatusResponse(BaseModel):
    """
    面试状态响应模型

    Attributes:
        interview_id: 面试ID
        status: 面试状态
        candidate_name: 候选人姓名
        current_question_order: 当前问题序号
        total_questions: 总问题数
        start_time: 开始时间
        last_active_time: 最后活跃时间
    """
    interview_id: str = Field(description="面试ID")
    status: InterviewStatus = Field(description="面试状态")
    candidate_name: str = Field(description="候选人姓名")
    current_question_order: int = Field(description="当前问题序号")
    total_questions: int = Field(description="总问题数")
    start_time: Optional[datetime] = Field(default=None, description="开始时间")
    last_active_time: Optional[datetime] = Field(default=None, description="最后活跃时间")

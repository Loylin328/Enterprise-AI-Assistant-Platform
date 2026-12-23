"""
招聘初筛相关 Schema
定义简历分析接口的请求和响应数据模型
"""

from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum
from pydantic import BaseModel, Field, HttpUrl


# ==================== 枚举定义 ====================

class ResumeStatus(str, Enum):
    """简历分析状态枚举"""
    PENDING = "pending"          # 待分析
    ANALYZING = "analyzing"      # 分析中
    COMPLETED = "completed"      # 分析完成
    FAILED = "failed"            # 分析失败


class MatchLevel(str, Enum):
    """匹配度等级"""
    EXCELLENT = "excellent"      # 优秀
    GOOD = "good"                # 良好
    AVERAGE = "average"          # 一般
    POOR = "poor"                # 较差


# ==================== 请求模型 ====================

class ResumeAnalyzeRequest(BaseModel):
    """
    简历分析请求模型（文本或URL方式）

    Attributes:
        resume_text: 简历文本内容
        resume_url: 简历文件URL
        tenant_id: 租户ID
        job_id: 目标岗位ID
        job_description: 岗位描述
    """
    resume_text: Optional[str] = Field(default=None, description="简历文本内容")
    resume_url: Optional[str] = Field(default=None, description="简历文件URL（支持 /static/... 本地路径或 http(s) URL）")
    tenant_id: str = Field(..., description="租户ID")
    job_id: Optional[str] = Field(default=None, description="目标岗位ID")
    job_description: Optional[str] = Field(default=None, description="岗位描述")


class ResumeUploadResponse(BaseModel):
    """
    简历上传响应模型

    Attributes:
        resume_id: 简历ID
        file_name: 文件名
        file_size: 文件大小（字节）
        file_url: 文件访问URL
        upload_time: 上传时间
    """
    resume_id: str = Field(description="简历ID")
    file_name: str = Field(description="文件名")
    file_size: int = Field(description="文件大小（字节）")
    file_url: str = Field(description="文件访问URL")
    upload_time: datetime = Field(description="上传时间")


# ==================== 响应模型 ====================

class PersonalInfo(BaseModel):
    """
    个人基本信息

    Attributes:
        name: 姓名
        phone: 手机号
        email: 邮箱
        age: 年龄
        gender: 性别
        location: 所在地
        current_company: 当前公司
        current_position: 当前职位
        years_of_experience: 工作年限
    """
    name: Optional[str] = Field(default=None, description="姓名")
    phone: Optional[str] = Field(default=None, description="手机号")
    email: Optional[str] = Field(default=None, description="邮箱")
    age: Optional[int] = Field(default=None, description="年龄")
    gender: Optional[str] = Field(default=None, description="性别")
    location: Optional[str] = Field(default=None, description="所在地")
    current_company: Optional[str] = Field(default=None, description="当前公司")
    current_position: Optional[str] = Field(default=None, description="当前职位")
    years_of_experience: Optional[float] = Field(default=None, description="工作年限（年）")


class EducationInfo(BaseModel):
    """
    教育经历

    Attributes:
        school: 学校名称
        major: 专业
        degree: 学历
        start_date: 开始时间
        end_date: 结束时间
    """
    school: str = Field(description="学校名称")
    major: Optional[str] = Field(default=None, description="专业")
    degree: Optional[str] = Field(default=None, description="学历")
    start_date: Optional[str] = Field(default=None, description="开始时间")
    end_date: Optional[str] = Field(default=None, description="结束时间")


class WorkExperience(BaseModel):
    """
    工作经历

    Attributes:
        company: 公司名称
        position: 职位
        start_date: 开始时间
        end_date: 结束时间
        description: 工作描述
        achievements: 主要成就
    """
    company: str = Field(description="公司名称")
    position: Optional[str] = Field(default=None, description="职位")
    start_date: Optional[str] = Field(default=None, description="开始时间")
    end_date: Optional[str] = Field(default=None, description="结束时间")
    description: Optional[str] = Field(default=None, description="工作描述")
    achievements: List[str] = Field(default_factory=list, description="主要成就")


class SkillInfo(BaseModel):
    """
    技能信息

    Attributes:
        skill: 技能名称
        proficiency: 熟练度
        years: 使用年限
    """
    skill: str = Field(description="技能名称")
    proficiency: Optional[str] = Field(default=None, description="熟练度")
    years: Optional[float] = Field(default=None, description="使用年限")


class JobMatchAnalysis(BaseModel):
    """
    岗位匹配分析

    Attributes:
        match_score: 匹配度分数（0-100）
        match_level: 匹配度等级
        strengths: 优势点
        weaknesses: 不足点
        suggestions: 建议
    """
    match_score: float = Field(description="匹配度分数（0-100）")
    match_level: MatchLevel = Field(description="匹配度等级")
    strengths: List[str] = Field(default_factory=list, description="优势点")
    weaknesses: List[str] = Field(default_factory=list, description="不足点")
    suggestions: List[str] = Field(default_factory=list, description="建议")


class ResumeAnalysisResult(BaseModel):
    """
    简历分析结果响应模型

    Attributes:
        resume_id: 简历ID
        tenant_id: 租户ID
        status: 分析状态
        personal_info: 个人信息
        education: 教育经历
        work_experience: 工作经历
        projects: 项目经历列表
        skills: 技能列表
        job_match: 岗位匹配分析
        dimension_scores: 六维度评分明细
        summary: 简历总结
        created_at: 创建时间
        completed_at: 完成时间
    """
    resume_id: str = Field(description="简历ID")
    tenant_id: str = Field(description="租户ID")
    status: ResumeStatus = Field(description="分析状态")
    personal_info: Optional[PersonalInfo] = Field(default=None, description="个人信息")
    education: List[EducationInfo] = Field(default_factory=list, description="教育经历")
    work_experience: List[WorkExperience] = Field(default_factory=list, description="工作经历")
    projects: List[Dict[str, Any]] = Field(default_factory=list, description="项目经历列表")
    skills: List[SkillInfo] = Field(default_factory=list, description="技能列表")
    job_match: Optional[JobMatchAnalysis] = Field(default=None, description="岗位匹配分析")
    dimension_scores: List[Dict[str, Any]] = Field(default_factory=list, description="六维度评分明细")
    summary: Optional[str] = Field(default=None, description="简历总结")
    created_at: datetime = Field(description="创建时间")
    completed_at: Optional[datetime] = Field(default=None, description="完成时间")

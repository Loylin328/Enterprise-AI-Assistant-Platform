# app/agents/resume/state.py
"""
招聘初筛 Agent 状态定义
======================
定义招聘初筛 Agent 在 LangGraph 图中流转的完整状态数据结构。

业务流程：
    parse_resume → extract_structured → six_dimension_score（六维并行 fan-out）
    → calculate_final → threshold_check → generate_report

六个评估维度及权重：
    1. 岗位匹配度 (0.30) - 候选人经历与目标岗位的契合程度
    2. 项目深度 (0.25) - 项目经历的技术深度和个人贡献
    3. 技能深度 (0.20) - 技术栈的掌握深度和广度
    4. 表达规范性 (0.10) - 简历撰写的规范程度
    5. 学历背景 (0.10) - 学历层次与专业匹配度
    6. 职业稳定性 (0.05) - 工作经历的稳定性
"""

from typing import Annotated, Optional, List, Dict
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field


# ═══════════════════════════════════════════════════════════════
# Pydantic 模型（结构化提取 & 评分输出）
# ═══════════════════════════════════════════════════════════════

class EducationItem(BaseModel):
    """单条教育经历。"""
    school: str = Field(description="学校名称")
    major: str = Field(description="专业名称")
    degree: str = Field(description="学历：专科/本科/硕士/博士等")
    duration: str = Field(description="在校时间，如 2020.09-2024.06")
    gpa: str = Field(default="", description="GPA 或成绩（可选）")


class ProjectItem(BaseModel):
    """单条项目经历。"""
    name: str = Field(description="项目名称")
    role: str = Field(description="担任角色，如：后端开发/全栈/负责人")
    duration: str = Field(description="项目时间")
    tech_stack: List[str] = Field(
        default_factory=list,
        description="使用的技术栈列表"
    )
    description: str = Field(description="项目描述原文")
    highlights: List[str] = Field(
        default_factory=list,
        description="量化亮点句子列表（含数字的句子）"
    )


class WorkItem(BaseModel):
    """单条工作/实习经历。"""
    company: str = Field(description="公司名称")
    position: str = Field(description="职位名称")
    duration: str = Field(description="工作时间")
    tech_stack: List[str] = Field(
        default_factory=list, description="涉及技术栈")
    description: str = Field(description="工作内容原文")


class ResumeStructured(BaseModel):
    """简历结构化提取结果。"""
    name: str = Field(description="姓名")
    phone: str = Field(default="", description="手机号")
    email: str = Field(default="", description="邮箱")
    target_position: str = Field(default="", description="求职意向岗位")
    education: List[EducationItem] = Field(
        default_factory=list, description="教育经历列表")
    skills_raw: str = Field(default="", description="技能栏原始文本")
    skills_list: List[str] = Field(
        default_factory=list, description="解析后的技术标签列表")
    projects: List[ProjectItem] = Field(
        default_factory=list, description="项目经历列表")
    work_experience: List[WorkItem] = Field(
        default_factory=list, description="工作/实习经历列表")
    certificates: List[str] = Field(
        default_factory=list, description="证书列表")
    self_intro: str = Field(default="", description="个人简介/自我评价原文")


class DimensionScore(BaseModel):
    """单个评审维度结果。"""
    dimension: str = Field(
        default="", description="维度名称（代码层覆盖，LLM 可留空）")
    dimension_key: str = Field(
        default="", description="维度英文标识（代码层填充）")
    score: int = Field(description="得分 0-100")
    weight: float = Field(
        default=0.0, description="权重（代码层覆盖，LLM 可填 0）")
    issues: List[str] = Field(
        default_factory=list, description="该维度问题列表")
    suggestions: List[str] = Field(
        default_factory=list, description="改进建议列表")


class ResumeReport(BaseModel):
    """简历初筛综合报告。"""
    candidate_name: str = Field(description="候选人姓名")
    target_position: str = Field(description="应聘岗位")
    final_score: float = Field(description="综合得分 0-100")
    recommendation: str = Field(
        description="推荐结论：strong_recommend / recommend / not_recommend")
    highlights: List[str] = Field(description="2-3 条核心亮点")
    core_concerns: List[str] = Field(description="2-3 条主要顾虑/问题")
    overall_comment: str = Field(description="1-2 句综合评语")
    dimension_scores: List[Dict] = Field(
        default_factory=list, description="各维度评分详情")
    suggestions: List[str] = Field(
        default_factory=list, description="候选人改进建议")


# ═══════════════════════════════════════════════════════════════
# 主 State（招聘初筛 Agent 的数据总线）
# ═══════════════════════════════════════════════════════════════

class ResumeState(TypedDict):
    """
    招聘初筛 Agent 完整状态定义。

    数据流路径：
        parse_resume
        → extract_structured
        → six_dimension_score（六维并行 fan-out）
        → calculate_final
        → threshold_check
        → generate_report
    """

    # ── ① 消息历史 ───────────────────────────────────────────
    messages: Annotated[List[BaseMessage], add_messages]

    # ── ② 请求上下文 ────────────────────────────────────────
    resume_id: str                 # 简历记录 ID
    user_id: str                   # 候选人 ID
    tenant_id: str                 # 租户 ID
    job_id: Optional[str]          # 应聘职位 ID
    target_position: str           # 应聘岗位名称
    resume_text: str               # 简历原始文本（解析后填充）
    resume_file_path: str          # 简历文件路径（PDF/Word）
    scoring_mode: str              # 六维评分模式：parallel（默认）/ serial（基准对比用）

    # ── ③ 结构化提取结果 ────────────────────────────────────
    structured_data: Optional[Dict]  # ResumeStructured.model_dump() 的结果

    # ── ④ 六维度评分结果 ────────────────────────────────────
    dimension_scores: List[Dict]   # 六维度评分结果列表
    final_score: float             # 加权综合得分 0-100

    # ── ⑤ 推荐结论 ──────────────────────────────────────────
    recommendation: str            # strong_recommend / recommend / not_recommend
    threshold_passed: bool         # 是否通过初筛阈值（默认 60 分）

    # ── ⑥ 综合报告 ──────────────────────────────────────────
    report: Optional[Dict]         # ResumeReport.model_dump() 的结果

    # ── ⑦ 降级标记 ──────────────────────────────────────────
    fallback_used: bool            # 是否触发了降级策略

    # ── ⑧ 结构化输出 ────────────────────────────────────────
    structured_output: Optional[Dict]

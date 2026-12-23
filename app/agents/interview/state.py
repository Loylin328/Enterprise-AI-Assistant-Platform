# app/agents/interview/state.py
"""
AI 初面 Agent 状态定义
======================
定义 AI 初面 Agent 在 LangGraph 图中流转的完整状态数据结构。

业务流程：
    start_interview → ask_question → receive_answer
    → assess_answer（Think + Tool 双轨）→ decide_next → generate_report

五个面试阶段（状态机）：
    1. warm_up - 热身：开场自我介绍，轻松氛围
    2. technical - 技术考察：基础知识 + 技术深挖
    3. project - 项目深挖：针对简历项目经历追问
    4. candidate_question - 候选人提问：反问环节
    5. summary - 总结：面试收尾 + 生成评估报告
"""

from typing import Annotated, Optional, List, Dict
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field
from enum import Enum


# ═══════════════════════════════════════════════════════════════
# 枚举类型
# ═══════════════════════════════════════════════════════════════

class InterviewStage(str, Enum):
    """面试的五个阶段（状态机的状态取值）。"""
    WARM_UP = "warm_up"                  # 热身：开场自我介绍
    TECHNICAL = "technical"              # 技术考察：基础知识 + 深挖
    PROJECT = "project"                  # 项目深挖：简历项目追问
    CANDIDATE_QUESTION = "candidate_question"  # 候选人提问：反问环节
    SUMMARY = "summary"                  # 总结：面试结束 + 报告


class AnswerQuality(str, Enum):
    """候选人单次回答的质量标签（驱动追问/换题/阶段切换决策）。"""
    EXCELLENT = "excellent"   # 优秀：有技术细节/量化/原理
    ADEQUATE = "adequate"     # 基本及格：方向对但缺深度
    WEAK = "weak"             # 较弱：方向偏或太表面
    NO_ANSWER = "no_answer"   # 未作答：明说不知道或为空


# ═══════════════════════════════════════════════════════════════
# Pydantic 模型
# ═══════════════════════════════════════════════════════════════

class DimensionEval(BaseModel):
    """单个维度的评估结果"""
    dimension: str = Field(description="评估维度名称")
    score: int = Field(description="得分 0-100")
    weight: float = Field(default=0.0, description="权重")
    comment: str = Field(description="1-2句评语")
    highlights: List[str] = Field(
        default_factory=list, description="亮点列举")
    weaknesses: List[str] = Field(
        default_factory=list, description="薄弱点列举")


class InterviewReport(BaseModel):
    """面试五维度评估报告"""
    candidate_name: str = Field(description="候选人姓名")
    position: str = Field(description="应聘岗位")
    dimensions: List[DimensionEval] = Field(
        description="五个维度的评估结果")
    overall_score: int = Field(
        description="综合得分 0-100（五维度加权平均）")
    recommendation: str = Field(
        description="推荐结论：strong_pass / pass / fail")
    strengths: List[str] = Field(
        description="2-3条核心优势（真实面试表现）")
    weaknesses: List[str] = Field(
        description="2-3条主要薄弱点")
    overall_comment: str = Field(
        description="2-3句综合评语")
    suggested_topics: List[str] = Field(
        description="建议后续深入考察的3-5个知识点")
    next_step: str = Field(
        description="下一步建议（1-2句）")


class AnswerAssessment(BaseModel):
    """回答质量评估结果"""
    quality: str = Field(
        description="回答质量：excellent/adequate/weak/no_answer")
    confidence: float = Field(description="评估置信度 [0, 1]")
    key_points: List[str] = Field(
        default_factory=list, description="回答中的关键要点")
    missing_points: List[str] = Field(
        default_factory=list, description="遗漏的关键知识点")
    reasoning: str = Field(description="评分理由（1-2句）")
    score: Optional[int] = Field(
        default=None, description="0-100 具体得分；未提供时由 quality 映射")


# ═══════════════════════════════════════════════════════════════
# 主 State（AI 初面 Agent 的数据总线）
# ═══════════════════════════════════════════════════════════════

class InterviewState(TypedDict):
    """
    AI 初面 Agent 完整状态定义。

    这是一个多轮交互的状态机，每一轮对话都会执行一次图，
    通过 MemorySaver 持久化状态，实现跨轮对话记忆。

    数据流路径：
        start_interview（首轮）
        → ask_question
        → receive_answer（用户输入）
        → assess_answer（Think + Tool 双轨评估）
        → decide_next（决定下一步：追问/换题/转阶段/结束）
        → [循环] → generate_report（面试结束）
    """

    # ── ① 消息历史 ───────────────────────────────────────────
    messages: Annotated[List[BaseMessage], add_messages]

    # ── ② 请求上下文 ────────────────────────────────────────
    interview_id: str               # 面试记录 ID
    candidate_id: str               # 候选人 ID
    candidate_name: str             # 候选人姓名
    tenant_id: str                  # 租户 ID
    position: str                   # 应聘岗位
    resume_data: Optional[Dict]     # 简历数据（从简历初筛结果注入）
    resume_score: float             # 简历初筛得分

    # ── ③ 阶段控制 ──────────────────────────────────────────
    current_stage: str              # 当前阶段 InterviewStage 值
    stage_turn_count: int           # 当前阶段已进行的轮数
    total_turn_count: int           # 总轮数（跨阶段累计）
    max_turns: int                  # 轮数上限，默认 30
    is_first_turn: bool             # 是否首轮（用于初始化）
    interview_started: bool         # 面试是否已完成初始化（驱动多轮入口路由）
    interview_finished: bool        # 面试是否结束
    decision: str                   # decide_next 的决策：continue/followup/next_question/next_stage/finish

    # ── ④ 题目管理 ──────────────────────────────────────────
    question_bank: List[Dict]       # 技术题库
    current_question: Optional[Dict]  # 当前问题
    questions_asked: List[str]      # 已问过的问题 ID 列表
    followup_count: int             # 当前问题已追问次数（上限 2）
    project_index: int              # 当前深挖的项目索引（project 阶段用）

    # ── ⑤ 回答评估 ──────────────────────────────────────────
    last_assessment: Optional[Dict]  # 上一轮回答的评估结果
    assessment_history: List[Dict]   # 所有回答的评估记录

    # ── ⑥ 阶段进度跟踪 ──────────────────────────────────────
    stage_progress: Dict
    """
    各阶段完成情况跟踪：
    {
        "warm_up": {"completed": True, "turns": 1},
        "technical": {"completed": False, "turns": 3, "questions_left": 5},
        "project": {"completed": False, "turns": 0, "projects_left": 2},
        "candidate_question": {"completed": False, "turns": 0},
        "summary": {"completed": False, "turns": 0},
    }
    """

    # ── ⑦ 评估报告 ──────────────────────────────────────────
    final_report: Optional[Dict]    # 面试报告（结束时生成）

    # ── ⑧ 降级标记 ──────────────────────────────────────────
    fallback_used: bool             # 是否触发了降级策略

    # ── ⑨ 结构化输出 ────────────────────────────────────────
    structured_output: Optional[Dict]

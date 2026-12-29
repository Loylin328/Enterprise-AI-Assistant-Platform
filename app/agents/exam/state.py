# app/agents/exam/state.py
"""
培训考核 Agent 状态定义
======================
定义培训考核 Agent 在 LangGraph 图中流转的完整状态数据结构。

业务流程：
    parse_exam → grade_objective + grade_subjective + grade_practical（三轨并行 fan-out）
    → aggregate_results → HitL interrupt 审核节点 → apply_review → publish_result

状态字段说明：
- exam_data: 试卷原始数据（题目、学员作答等）
- objective_score: 客观题得分
- subjective_score: 主观题得分
- practical_score: 实操题得分
- total_score: 总分
- weak_points: 薄弱知识点列表
- review_status: 人工审核状态
- review_comment: 审核意见
"""

from typing import Annotated, Optional, List, Dict
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field


# ═══════════════════════════════════════════════════════════════
# Pydantic 模型（LLM 结构化输出用）
# ═══════════════════════════════════════════════════════════════

class ScoringPointResult(BaseModel):
    """单个得分点的评分结果。

    主观题会被拆成多个得分点，每个得分点独立评分。
    例如一道 10 分的简答题拆成 3 个得分点（4分+3分+3分），
    LLM 对每个点判断「得了没得」。
    """
    point_id: str = Field(description="得分点 ID")
    point_desc: str = Field(description="得分点描述")
    point_score: float = Field(description="该得分点的满分值，可含小数")
    earned: bool = Field(description="是否得分，True=得了，False=没得")
    evidence: str = Field(default="", description="得分证据，earned=True 时填写")
    missing: str = Field(default="", description="失分原因，earned=False 时填写")


class SubjectiveReviewResult(BaseModel):
    """主观题批改结果（LLM 结构化输出）。

    用 with_structured_output(...) 绑定后，
    LLM 调用完直接返回这个对象，不需要手动解析 JSON。
    """
    question_id: str = Field(description="题目 ID")
    student_answer: str = Field(description="学员的答案原文")
    total_score: float = Field(description="学员实际得分（各得分点分值之和）")
    full_score: float = Field(description="该题满分")
    confidence: float = Field(description="LLM 置信度 [0, 1]，低于 0.7 标记需复核")
    point_results: List[ScoringPointResult] = Field(description="每个得分点的评分明细")
    overall_comment: str = Field(description="LLM 对这道题的整体评语")


class PracticalReviewResult(BaseModel):
    """实操题批改结果。

    实操题需要结合代码执行结果和代码质量综合评分。
    """
    question_id: str = Field(description="题目 ID")
    student_code: str = Field(description="学员提交的代码")
    test_pass_rate: float = Field(description="测试用例通过率 [0, 1]")
    code_quality_score: int = Field(description="代码质量评分 0-100")
    total_score: float = Field(description="学员实际得分")
    full_score: float = Field(description="该题满分")
    feedback: List[str] = Field(description="代码评审反馈列表")
    overall_comment: str = Field(description="整体评语")


class WeakPoint(BaseModel):
    """单个知识薄弱点。"""
    knowledge_tag: str = Field(description="知识点标签")
    wrong_count: int = Field(description="该知识点下做错的题数")
    total_count: int = Field(description="该知识点下总共的题数")
    question_nos: List[int] = Field(description="涉及的题目序号")
    suggestion: str = Field(description="针对该知识点的复习建议")


class WeakPointsReport(BaseModel):
    """知识薄弱点分析报告（LLM 结构化输出）。"""
    weak_points: List[WeakPoint] = Field(description="薄弱点列表")
    overall_summary: str = Field(description="整体评价，不超过 50 字")


class ReviewDecision(BaseModel):
    """审核人决策（interrupt 恢复时传入）。

    HitL（人在环中）的关键模型。
    流程：AI 批改完 → 图暂停（interrupt）→ 审核人查看 → 提交决策 → 图恢复执行。
    """
    action: str = Field(description="审核动作：approve（同意）/ modify（修改）/ reject（驳回）")
    reviewer_id: str = Field(description="审核人 ID")
    modifications: List[Dict] = Field(
        default_factory=list,
        description="修改明细，仅 action=modify 时有值，格式：[{question_id, new_score, comment}]"
    )
    review_comment: str = Field(default="", description="审核意见")


# ═══════════════════════════════════════════════════════════════
# 主 State（培训考核 Agent 的数据总线）
# ═══════════════════════════════════════════════════════════════

class ExamState(TypedDict):
    """
    培训考核 Agent 完整状态定义。

    数据流路径：
        parse_exam
        → grade_objective / grade_subjective / grade_practical（三轨并行 fan-out）
        → aggregate_results
        → human_review [interrupt]
        → apply_review
        → publish_result
    """

    # ── ① 消息历史 ───────────────────────────────────────────
    messages: Annotated[List[BaseMessage], add_messages]

    # ── ② 请求上下文 ────────────────────────────────────────
    exam_id: str                   # 试卷 ID
    submission_id: str             # 提交记录 ID
    user_id: str                   # 学员 ID
    tenant_id: str                 # 租户 ID
    course_id: Optional[str]       # 课程 ID

    # ── ③ 试卷数据（解析后）──────────────────────────────────
    exam_data: Dict
    """
    完整试卷数据，格式示例：
    {
        "exam_title": "2024年度企业安全培训考核",
        "total_score": 100,
        "pass_score": 60,
        "questions": [
            {
                "question_id": "q001",
                "question_no": 1,
                "type": "objective",      # objective / subjective / practical
                "content": "题目内容",
                "options": ["A.xxx", "B.xxx"],  # 客观题选项
                "correct_answer": "A",          # 客观题标准答案
                "score": 5,                     # 本题分值
                "scoring_points": [...],        # 主观题得分点
                "knowledge_tag": "信息安全",     # 知识点标签
                "student_answer": "学员答案",    # 学员作答
            },
            ...
        ]
    }
    """

    # ── ④ 三轨批改结果 ──────────────────────────────────────
    objective_results: List[Dict]   # 客观题批改结果
    subjective_results: List[Dict]  # 主观题批改结果
    practical_results: List[Dict]   # 实操题批改结果

    # ── ⑤ 分数统计 ──────────────────────────────────────────
    objective_score: float          # 客观题得分
    subjective_score: float         # 主观题得分
    practical_score: float          # 实操题得分
    total_score: float              # 总分
    pass_status: str                # 通过状态：passed / failed / pending

    # ── ⑥ 薄弱点分析 ────────────────────────────────────────
    weak_points: List[Dict]         # 薄弱点列表
    weak_points_summary: str        # 薄弱点整体评价

    # ── ⑦ 汇总预审核结果 ────────────────────────────────────
    pre_review_summary: Dict
    """
    三轨批改全部完成后，汇总成一份完整的预批改报告。
    格式示例：
    {
        "total_score": 78.5,
        "full_score": 100,
        "pass_status": "passed",
        "question_count": 20,
        "objective_correct": 15,
        "subjective_avg_confidence": 0.85,
        "needs_review_count": 2,  # 需要人工复核的题数
    }
    """

    # ── ⑧ HitL 人工审核 ─────────────────────────────────────
    review_status: str              # 审核状态：pending / approved / modified / rejected
    reviewer_id: Optional[str]      # 审核人 ID
    review_comment: str             # 审核意见
    review_decision: Optional[Dict] # 审核决策（ReviewDecision 转 dict）

    # ── ⑨ 最终结果 ──────────────────────────────────────────
    final_results: List[Dict]       # 最终批改结果（审核后）
    final_score: float              # 最终得分
    published: bool                 # 是否已发布

    # ── ⑩ 降级标记 ──────────────────────────────────────────
    # 三轨并行批改可能同时写入 fallback_used，需使用 reducer 合并
    fallback_used: Annotated[bool, lambda a, b: bool(a) or bool(b)]  # 是否触发了降级策略

    # ── ⑪ 结构化输出 ────────────────────────────────────────
    structured_output: Optional[Dict]

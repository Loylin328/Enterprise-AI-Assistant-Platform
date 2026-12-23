"""
AI 初面 Orchestrator
=========================
简化版：五阶段对话状态机 + 实时评估 + 能力报告。

核心流程：
1. 开始面试 → 生成问题列表（5-8 题，覆盖各维度）
2. 候选人回答 → 实时评估 → 追问/下一题
3. 结束面试 → 生成完整能力评估报告
"""

import json
import uuid
from datetime import datetime
from typing import Dict, Any, Optional, List

from app.config import get_settings
from app.core.logger import get_logger
from app.core.llm_factory import LLMFactory
from app.schemas.interview import InterviewStatus, QuestionType

settings = get_settings()
logger = get_logger(__name__)


class InterviewOrchestrator:
    """AI 初面编排器。"""

    def __init__(self):
        self._interviews: Dict[str, Dict[str, Any]] = {}
        logger.info("interview_orchestrator.initialized")

    # ── 开始面试 ──────────────────────────────────────

    async def start(
        self,
        resume_id: str,
        job_id: str,
        tenant_id: str,
        candidate_name: str,
        duration: int = 30,
        focus_areas: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """开始一场新面试，生成第一个问题。"""
        interview_id = str(uuid.uuid4())[:8]

        # 生成面试问题列表
        questions = await self._generate_questions(
            candidate_name=candidate_name,
            focus_areas=focus_areas or ["技术能力", "项目经验", "沟通表达"],
            total_questions=5,
        )

        record = {
            "interview_id": interview_id,
            "resume_id": resume_id,
            "job_id": job_id,
            "tenant_id": tenant_id,
            "candidate_name": candidate_name,
            "status": InterviewStatus.IN_PROGRESS,
            "questions": questions,
            "current_index": 0,
            "answers": [],  # [{answer, score, strengths, improvements}]
            "start_time": datetime.now(),
            "end_time": None,
            "duration": 0,
            "report": None,
        }
        self._interviews[interview_id] = record

        first_q = questions[0]

        logger.info(
            "interview.started",
            interview_id=interview_id,
            candidate=candidate_name,
            total_questions=len(questions),
        )

        return {
            "interview_id": interview_id,
            "status": InterviewStatus.IN_PROGRESS,
            "first_question": first_q,
            "total_questions": len(questions),
            "estimated_duration": duration,
        }

    # ── 生成面试问题 ──────────────────────────────────

    async def _generate_questions(
        self,
        candidate_name: str,
        focus_areas: List[str],
        total_questions: int,
    ) -> List[Dict[str, Any]]:
        """生成面试问题列表。"""
        llm = LLMFactory.get_llm("interview_question", streaming=False)

        prompt = f"""你是一个资深面试官。请为候选人设计一场AI初面的问题列表。

【候选人】{candidate_name}
【重点考察领域】{', '.join(focus_areas)}
【总题数】{total_questions} 题

【问题结构】
1. 第1题：开场自我介绍（intro类型）
2. 第2-3题：技术/专业能力题（technical类型）
3. 第4题：项目经验/行为题（behavioral类型）
4. 第5题：收尾/反问环节（closing类型）

【输出格式】严格输出 JSON 数组：
[
  {{
    "question_id": "q1",
    "question_type": "intro",
    "content": "问题内容",
    "order": 1,
    "expected_points": ["考察点1", "考察点2"]
  }},
  ...
]

问题要具体、有深度，不要太空泛。技术题要能考察真实水平。
只输出 JSON。"""

        response = await llm.ainvoke(prompt)
        content = response.content if hasattr(response, "content") else str(response)

        try:
            content = content.strip()
            if content.startswith("```json"):
                content = content[7:]
            if content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]
            questions = json.loads(content.strip())
            return questions
        except Exception as e:
            logger.warning("interview.generate_questions_failed", error=str(e))
            # 兜底默认问题
            return [
                {"question_id": "q1", "question_type": QuestionType.INTRO, "content": "请做一个1分钟的自我介绍，重点介绍你的技术背景和项目经验。", "order": 1, "expected_points": ["表达清晰度", "重点突出", "经验匹配度"]},
                {"question_id": "q2", "question_type": QuestionType.TECHNICAL, "content": "请介绍一下你最熟悉的技术栈，以及你在项目中是如何应用的？", "order": 2, "expected_points": ["技术深度", "实际应用经验", "问题解决能力"]},
                {"question_id": "q3", "question_type": QuestionType.TECHNICAL, "content": "请描述一个你遇到过的最有挑战性的技术问题，你是怎么解决的？", "order": 3, "expected_points": ["问题分析能力", "解决方案设计", "结果导向"]},
                {"question_id": "q4", "question_type": QuestionType.BEHAVIORAL, "content": "请讲一次你和团队成员意见不一致的经历，你是怎么处理的？", "order": 4, "expected_points": ["沟通能力", "团队协作", "冲突解决"]},
                {"question_id": "q5", "question_type": QuestionType.CLOSING, "content": "你有什么想问我们的吗？或者你还有什么想补充的？", "order": 5, "expected_points": ["主动性", "对岗位的兴趣", "思考深度"]},
            ]

    # ── 回答并获取下一题 ──────────────────────────────

    async def chat(
        self,
        interview_id: str,
        tenant_id: str,
        answer: str,
    ) -> Dict[str, Any]:
        """候选人回答一个问题，评估后返回下一题。"""
        record = self._interviews.get(interview_id)
        if not record or record["tenant_id"] != tenant_id:
            raise ValueError("面试不存在")
        if record["status"] != InterviewStatus.IN_PROGRESS:
            raise ValueError("面试已结束")

        questions = record["questions"]
        current_idx = record["current_index"]
        current_q = questions[current_idx]

        # ── 评估回答 ──
        evaluation = await self._evaluate_answer(
            question=current_q,
            answer=answer,
        )
        record["answers"].append({
            "question_id": current_q["question_id"],
            "answer": answer,
            "evaluation": evaluation,
        })

        # ── 判断是否还有下一题 ──
        is_last = current_idx >= len(questions) - 1

        if not is_last:
            next_idx = current_idx + 1
            record["current_index"] = next_idx
            next_q = questions[next_idx]
            remaining = len(questions) - next_idx - 1
        else:
            next_q = None
            remaining = 0

        logger.info(
            "interview.answered",
            interview_id=interview_id,
            question_order=current_q.get("order", 0),
            score=evaluation.get("score", 0),
            remaining=remaining,
        )

        return {
            "interview_id": interview_id,
            "current_question": next_q,
            "previous_evaluation": evaluation,
            "is_last": is_last,
            "remaining_questions": remaining,
        }

    # ── 评估回答 ──────────────────────────────────────

    async def _evaluate_answer(
        self,
        question: Dict[str, Any],
        answer: str,
    ) -> Dict[str, Any]:
        """评估候选人的回答。"""
        llm = LLMFactory.get_llm("interview_eval", streaming=False)

        expected = question.get("expected_points", [])

        prompt = f"""你是一个资深面试官。请评估候选人对以下问题的回答。

【问题】
{question.get("content", "")}

【问题类型】{question.get("question_type", "")}
【期望考察点】{', '.join(expected)}

【候选人回答】
{answer}

【评估维度】
1. 准确性：回答内容是否准确、专业
2. 完整性：是否覆盖了主要考察点
3. 逻辑性：表达是否清晰、有条理
4. 深度：是否有深入的思考和实际经验

【输出格式】严格输出 JSON：
{{
  "score": 分数0-100,
  "strengths": ["亮点1", "亮点2"],
  "improvements": ["改进建议1", "改进建议2"],
  "covered_points": ["命中的考察点"],
  "missing_points": ["缺失的考察点"]
}}

只输出 JSON。"""

        response = await llm.ainvoke(prompt)
        content = response.content if hasattr(response, "content") else str(response)

        try:
            content = content.strip()
            if content.startswith("```json"):
                content = content[7:]
            if content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]
            return json.loads(content.strip())
        except Exception as e:
            logger.warning("interview.eval_failed", error=str(e))
            return {
                "score": 70.0,
                "strengths": ["回答基本完整"],
                "improvements": ["建议进一步提升回答深度"],
                "covered_points": [],
                "missing_points": [],
            }

    # ── 结束面试 + 生成报告 ────────────────────────────

    async def end_interview(
        self,
        interview_id: str,
        tenant_id: str,
        reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        """结束面试，生成完整评估报告。"""
        record = self._interviews.get(interview_id)
        if not record or record["tenant_id"] != tenant_id:
            raise ValueError("面试不存在")

        record["status"] = InterviewStatus.COMPLETED
        record["end_time"] = datetime.now()
        record["duration"] = int(
            (record["end_time"] - record["start_time"]).total_seconds() / 60
        )

        # ── 生成报告 ──
        report = await self._generate_report(record)
        record["report"] = report

        logger.info(
            "interview.completed",
            interview_id=interview_id,
            overall_score=report.get("overall_score", 0),
            duration=record["duration"],
        )

        return report

    async def _generate_report(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """生成综合评估报告。"""
        answers = record["answers"]
        questions = record["questions"]

        # 计算各维度得分
        scores = [a["evaluation"].get("score", 70) for a in answers]
        overall_score = sum(scores) / len(scores) if scores else 0

        # 等级
        if overall_score >= 85:
            overall_level = "S（强烈推荐）"
            recommendation = "强烈推荐进入下一轮面试，候选人综合能力突出"
        elif overall_score >= 75:
            overall_level = "A（推荐）"
            recommendation = "推荐进入下一轮面试，候选人整体表现良好"
        elif overall_score >= 60:
            overall_level = "B（待定）"
            recommendation = "可进入下一轮但需重点关注薄弱环节"
        else:
            overall_level = "C（不推荐）"
            recommendation = "暂不推荐，候选人基础能力有待提升"

        # 维度评分
        dimension_map = {}
        for i, a in enumerate(answers):
            q = questions[i] if i < len(questions) else {}
            qtype = q.get("question_type", "unknown")
            score = a["evaluation"].get("score", 70)
            dim_name = {
                "intro": "表达沟通",
                "technical": "技术能力",
                "behavioral": "行为素质",
                "situational": "应变能力",
                "closing": "主动性",
            }.get(qtype, "综合能力")

            if dim_name not in dimension_map:
                dimension_map[dim_name] = {"total": 0, "count": 0}
            dimension_map[dim_name]["total"] += score
            dimension_map[dim_name]["count"] += 1

        dimension_scores = []
        weights = {"技术能力": 0.35, "表达沟通": 0.15, "行为素质": 0.2, "应变能力": 0.15, "主动性": 0.15}
        for dim, data in dimension_map.items():
            avg = data["total"] / data["count"]
            dimension_scores.append({
                "dimension": dim,
                "score": round(avg, 1),
                "weight": weights.get(dim, 0.15),
                "comment": f"共{data['count']}道题，平均得分{avg:.1f}分",
            })

        # 亮点和关注点
        all_strengths = []
        all_improvements = []
        for a in answers:
            all_strengths.extend(a["evaluation"].get("strengths", []))
            all_improvements.extend(a["evaluation"].get("improvements", []))

        highlights = list(set(all_strengths))[:5]
        concerns = list(set(all_improvements))[:5]

        summary = (
            f"候选人{record['candidate_name']}本次面试共{len(questions)}题，"
            f"综合得分{overall_score:.1f}分，评级{overall_level}。"
            f"整体表现{'优秀' if overall_score >= 80 else '良好' if overall_score >= 70 else '一般'}，"
            f"在{highlights[0] if highlights else '技术能力'}方面尤为突出。"
        )

        return {
            "interview_id": record["interview_id"],
            "resume_id": record["resume_id"],
            "job_id": record["job_id"],
            "tenant_id": record["tenant_id"],
            "candidate_name": record["candidate_name"],
            "status": InterviewStatus.COMPLETED,
            "overall_score": round(overall_score, 1),
            "overall_level": overall_level,
            "dimension_scores": dimension_scores,
            "highlights": highlights,
            "concerns": concerns,
            "summary": summary,
            "recommendation": recommendation,
            "questions_asked": questions,
            "start_time": record["start_time"],
            "end_time": record["end_time"],
            "duration": record["duration"],
        }

    # ── 查询状态/报告 ─────────────────────────────────

    async def get_status(self, interview_id: str, tenant_id: str) -> Optional[Dict[str, Any]]:
        """查询面试状态。"""
        record = self._interviews.get(interview_id)
        if not record or record["tenant_id"] != tenant_id:
            return None
        return {
            "interview_id": interview_id,
            "status": record["status"],
            "candidate_name": record["candidate_name"],
            "current_question_order": record["current_index"] + 1,
            "total_questions": len(record["questions"]),
            "start_time": record["start_time"],
            "last_active_time": record["end_time"] or datetime.now(),
        }

    async def get_report(self, interview_id: str, tenant_id: str) -> Optional[Dict[str, Any]]:
        """查询面试报告。"""
        record = self._interviews.get(interview_id)
        if not record or record["tenant_id"] != tenant_id:
            return None
        if record["status"] != InterviewStatus.COMPLETED or not record.get("report"):
            return None
        return record["report"]

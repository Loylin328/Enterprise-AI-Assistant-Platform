"""
培训考核 Orchestrator
=========================
简化版：LLM 统一批改 + 人工审核（HitL）。

核心流程：
1. 提交试卷 → LLM 逐题批改（客观题+主观题+实操题统一走 LLM）
2. 生成总体评语 + 薄弱点分析
3. 人工审核（通过 / 修改分数 / 驳回）
"""

import json
import uuid
from datetime import datetime
from typing import List, Dict, Any, Optional

from app.config import get_settings
from app.core.logger import get_logger
from app.core.llm_factory import LLMFactory
from app.schemas.exam import ExamStatus, ReviewAction

settings = get_settings()
logger = get_logger(__name__)


class ExamOrchestrator:
    """培训考核编排器。"""

    def __init__(self):
        # 内存存储（演示用，生产环境接数据库）
        self._exams: Dict[str, Dict[str, Any]] = {}
        logger.info("exam_orchestrator.initialized")

    # ── 提交试卷并批改 ────────────────────────────────

    async def submit_and_grade(
        self,
        exam_code: str,
        user_id: str,
        tenant_id: str,
        answers: List[Dict[str, Any]],
        duration: int = 0,
    ) -> Dict[str, Any]:
        """提交试卷并触发 LLM 批改。"""
        exam_id = str(uuid.uuid4())[:8]

        exam_record = {
            "exam_id": exam_id,
            "exam_code": exam_code,
            "user_id": user_id,
            "tenant_id": tenant_id,
            "status": ExamStatus.GRADING,
            "answers": answers,
            "duration": duration,
            "created_at": datetime.now(),
            "graded_at": None,
            "results": [],
            "total_score": 0,
            "max_score": 0,
            "correct_count": 0,
            "total_count": len(answers),
            "ai_feedback": "",
            "review_comment": None,
            "reviewer_id": None,
            "final_score": None,
        }
        self._exams[exam_id] = exam_record

        # ── LLM 批改 ──
        try:
            results = await self._llm_grade(answers)
            total_score = sum(r["score"] for r in results)
            max_score = sum(r["max_score"] for r in results)
            correct_count = sum(1 for r in results if r["is_correct"])

            # 总体评语 + 薄弱点
            feedback = await self._generate_feedback(
                answers=answers,
                results=results,
                total_score=total_score,
                max_score=max_score,
            )

            exam_record.update({
                "status": ExamStatus.GRADED,
                "results": results,
                "total_score": total_score,
                "max_score": max_score,
                "correct_count": correct_count,
                "ai_feedback": feedback,
                "graded_at": datetime.now(),
            })

            logger.info(
                "exam.graded",
                exam_id=exam_id,
                score=total_score,
                max_score=max_score,
                accuracy=round(correct_count / len(answers), 2) if answers else 0,
            )

        except Exception as e:
            logger.error("exam.grade_failed", exam_id=exam_id, error=str(e))
            exam_record["status"] = ExamStatus.PENDING
            raise

        return self._to_response(exam_record)

    # ── LLM 逐题批改 ──────────────────────────────────

    async def _llm_grade(self, answers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """用 LLM 统一批改所有题目。"""
        llm = LLMFactory.get_llm("exam", streaming=False)

        # 构造批改 prompt
        answers_json = json.dumps(answers, ensure_ascii=False, indent=2)

        prompt = f"""你是一个专业的培训考核批改助手。请根据以下答题情况，逐题批改并给出评分。

【答题内容】
{answers_json}

【批改要求】
1. 客观题（单选/多选/判断）：严格对照正确答案，对就是对，错就是错
2. 主观题（简答/论述）：按要点给分，答到几个要点给几分，允许部分得分
3. 实操题：按步骤完整性给分，考虑逻辑合理性
4. 每题都要给出评语，说明为什么得这个分，以及改进建议
5. 评分要客观、公正、专业

【输出格式】
请严格输出 JSON 数组，每个元素包含：
- question_id: 题目ID
- question_type: 题目类型
- user_answer: 用户答案
- correct_answer: 正确答案
- score: 得分（数字）
- max_score: 满分（数字）
- is_correct: 是否完全正确（布尔值，客观题严格正确才为true，主观题得满分才为true）
- feedback: 批改评语（字符串）

只输出 JSON，不要其他文字。"""

        response = await llm.ainvoke(prompt)
        content = response.content if hasattr(response, "content") else str(response)

        # 解析 JSON（容错）
        try:
            # 去掉可能的 markdown 代码块标记
            content = content.strip()
            if content.startswith("```json"):
                content = content[7:]
            if content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()

            results = json.loads(content)
            if not isinstance(results, list):
                results = [results]

            # 保证字段齐全
            cleaned = []
            for r in results:
                cleaned.append({
                    "question_id": str(r.get("question_id", "q1")),
                    "question_type": r.get("question_type", "unknown"),
                    "user_answer": r.get("user_answer", ""),
                    "correct_answer": r.get("correct_answer", ""),
                    "score": float(r.get("score", 0)),
                    "max_score": float(r.get("max_score", 10)),
                    "is_correct": bool(r.get("is_correct", False)),
                    "feedback": r.get("feedback", ""),
                })
            return cleaned

        except Exception as e:
            logger.warning("exam.parse_grade_result_failed", error=str(e))
            # 兜底：每题给一半分
            return [
                {
                    "question_id": a.get("question_id", f"q{i+1}"),
                    "question_type": a.get("type", "unknown"),
                    "user_answer": a.get("answer", ""),
                    "correct_answer": a.get("correct_answer", ""),
                    "score": a.get("max_score", 10) / 2,
                    "max_score": float(a.get("max_score", 10)),
                    "is_correct": False,
                    "feedback": "AI 批改结果解析失败，请人工复核",
                }
                for i, a in enumerate(answers)
            ]

    # ── 生成总体评语 ──────────────────────────────────

    async def _generate_feedback(
        self,
        answers: List[Dict[str, Any]],
        results: List[Dict[str, Any]],
        total_score: float,
        max_score: float,
    ) -> str:
        """生成总体评语和薄弱点分析。"""
        llm = LLMFactory.get_llm("exam_feedback", streaming=False)

        accuracy = total_score / max_score if max_score > 0 else 0
        wrong_questions = [r for r in results if not r["is_correct"]]

        wrong_summary = "\n".join([
            f"- 第{i+1}题（{r['question_type']}）：得分{r['score']}/{r['max_score']}，{r['feedback'][:50]}..."
            for i, r in enumerate(wrong_questions[:5])
        ]) if wrong_questions else "全部正确"

        prompt = f"""你是一个专业的培训教练。请根据学员的答题情况生成总体评语。

【成绩】得分 {total_score:.1f}/{max_score:.1f}（正确率 {accuracy*100:.0f}%）

【错题/薄弱点】
{wrong_summary}

【评语要求】
1. 先总体评价，再分点说明
2. 肯定做得好的地方
3. 指出薄弱环节，给出改进建议
4. 语气专业、鼓励、有建设性
5. 控制在 200 字以内

直接输出评语内容。"""

        response = await llm.ainvoke(prompt)
        return response.content if hasattr(response, "content") else str(response)

    # ── 查询考核结果 ──────────────────────────────────

    async def get_result(self, exam_id: str, tenant_id: str) -> Optional[Dict[str, Any]]:
        """查询考核结果。"""
        exam = self._exams.get(exam_id)
        if not exam or exam["tenant_id"] != tenant_id:
            return None
        return self._to_response(exam)

    # ── 人工审核（HitL） ──────────────────────────────

    async def review(
        self,
        exam_id: str,
        tenant_id: str,
        action: ReviewAction,
        reviewer_id: str,
        comment: Optional[str] = None,
        modified_score: Optional[float] = None,
    ) -> Dict[str, Any]:
        """人工审核：通过 / 修改分数 / 驳回。"""
        exam = self._exams.get(exam_id)
        if not exam or exam["tenant_id"] != tenant_id:
            raise ValueError("考核记录不存在")

        if exam["status"] not in (ExamStatus.GRADED, ExamStatus.REJECTED):
            raise ValueError("当前状态不可审核")

        if action == ReviewAction.APPROVE:
            exam["status"] = ExamStatus.APPROVED
            exam["final_score"] = exam["total_score"]

        elif action == ReviewAction.MODIFY:
            if modified_score is None:
                raise ValueError("修改审核需要提供 modified_score")
            exam["status"] = ExamStatus.APPROVED
            exam["final_score"] = modified_score

        elif action == ReviewAction.REJECT:
            exam["status"] = ExamStatus.REJECTED
            exam["final_score"] = None

        exam["review_comment"] = comment
        exam["reviewer_id"] = reviewer_id

        logger.info(
            "exam.reviewed",
            exam_id=exam_id,
            action=action.value,
            reviewer=reviewer_id,
            final_score=exam.get("final_score"),
        )

        return {
            "exam_id": exam_id,
            "status": exam["status"],
            "final_score": exam.get("final_score", exam["total_score"]),
            "comment": comment,
        }

    # ── 列表查询 ──────────────────────────────────────

    async def list_exams(
        self,
        tenant_id: str,
        user_id: Optional[str] = None,
        status: Optional[ExamStatus] = None,
        page: int = 1,
        page_size: int = 10,
    ) -> Dict[str, Any]:
        """查询考核列表。"""
        exams = [e for e in self._exams.values() if e["tenant_id"] == tenant_id]
        if user_id:
            exams = [e for e in exams if e["user_id"] == user_id]
        if status:
            exams = [e for e in exams if e["status"] == status]

        total = len(exams)
        start = (page - 1) * page_size
        page_items = exams[start:start + page_size]

        items = []
        for e in page_items:
            items.append({
                "exam_id": e["exam_id"],
                "exam_code": e["exam_code"],
                "user_id": e["user_id"],
                "status": e["status"],
                "total_score": e["total_score"] if e["status"] in (ExamStatus.GRADED, ExamStatus.APPROVED) else None,
                "max_score": e["max_score"],
                "created_at": e["created_at"],
            })

        return {
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
        }

    # ── 辅助：转响应格式 ──────────────────────────────

    def _to_response(self, exam: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "exam_id": exam["exam_id"],
            "exam_code": exam["exam_code"],
            "user_id": exam["user_id"],
            "tenant_id": exam["tenant_id"],
            "status": exam["status"],
            "total_score": exam["total_score"],
            "max_score": exam["max_score"],
            "correct_count": exam["correct_count"],
            "total_count": exam["total_count"],
            "results": exam["results"],
            "ai_feedback": exam["ai_feedback"],
            "duration": exam["duration"],
            "created_at": exam["created_at"],
            "graded_at": exam["graded_at"],
        }

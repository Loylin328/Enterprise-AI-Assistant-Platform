# app/agents/exam/nodes.py
"""
培训考核 Agent 节点实现
======================
实现培训考核 Agent 图中所有节点的业务逻辑。

节点列表：
1. parse_exam_node - 解析试卷数据
2. grade_objective_node - 客观题批改（确定性逻辑）
3. grade_subjective_node - 主观题批改（LLM 评分）
4. grade_practical_node - 实操题批改（代码执行 + LLM 评审）
5. aggregate_results_node - 汇总三轨批改结果
6. analyze_weak_points_node - 薄弱点分析
7. human_review_node - 人工审核节点（interrupt）
8. apply_review_node - 应用审核决策
9. publish_result_node - 发布结果
"""

import asyncio
import logging
import re
from typing import Any, List, Dict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from app.agents.exam.state import (
    ExamState,
    SubjectiveReviewResult,
    PracticalReviewResult,
    WeakPointsReport,
    ReviewDecision,
)
from app.agents.exam.prompts import (
    SYSTEM_PROMPT,
    SUBJECTIVE_THINK_PROMPT,
    SUBJECTIVE_REVIEW_PROMPT,
    PRACTICAL_REVIEW_PROMPT,
    WEAK_POINTS_ANALYSIS_PROMPT,
    REVIEW_SUMMARY_PROMPT,
)

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────────────────────

def _get_message_content(msg) -> str:
    """统一获取消息文本（兼容 .text 属性和 .content 属性）"""
    if hasattr(msg, "text") and not callable(getattr(msg, "text", None)):
        return msg.text
    if isinstance(msg.content, str):
        return msg.content
    return str(msg.content)


def _get_llm(agent_type: str = "exam", temperature: float = 0.0):
    """统一从配置中心获取 LLM 实例。"""
    from app.core.llm_factory import LLMFactory

    return LLMFactory.get_llm(agent_type, temperature=temperature)


class _MockLLM:
    """Mock LLM，用于无模型环境下的演示和测试"""

    def __init__(self, temperature=0.0):
        self.temperature = temperature

    async def ainvoke(self, messages):
        last_msg = messages[-1] if messages else None
        content = _get_message_content(last_msg) if last_msg else ""

        # 主观题批改模拟
        if "请按照以下得分点批改" in content:
            import json
            result = {
                "question_id": "q_subj_001",
                "student_answer": "学员答案...",
                "total_score": 7,
                "full_score": 10,
                "confidence": 0.85,
                "point_results": [
                    {"point_id": "p1", "point_desc": "概念定义", "point_score": 4,
                     "earned": True, "evidence": "学员正确阐述了核心概念", "missing": ""},
                    {"point_id": "p2", "point_desc": "实现原理", "point_score": 3,
                     "earned": True, "evidence": "基本理解工作流程", "missing": ""},
                    {"point_id": "p3", "point_desc": "应用场景", "point_score": 3,
                     "earned": False, "evidence": "", "missing": "未提及具体应用场景"},
                ],
                "overall_comment": "概念理解基本正确，但应用场景部分未作答。",
            }
            return _MockStructuredOutput(result)

        # 实操题批改模拟
        if "实操题的学员提交代码" in content:
            result = {
                "question_id": "q_prac_001",
                "student_code": "def solution(x): return x * 2",
                "test_pass_rate": 0.8,
                "code_quality_score": 75,
                "total_score": 14,
                "full_score": 20,
                "feedback": ["功能基本正确", "缺少边界条件处理", "变量命名规范"],
                "overall_comment": "功能实现基本正确，但缺少边界情况处理，代码质量尚可。",
            }
            return _MockStructuredOutput(result)

        # 薄弱点分析模拟
        if "知识薄弱点并给出复习建议" in content:
            result = {
                "weak_points": [
                    {"knowledge_tag": "数据安全", "wrong_count": 2, "total_count": 3,
                     "question_nos": [3, 7], "suggestion": "建议重点复习数据加密和访问控制相关内容"},
                    {"knowledge_tag": "网络安全", "wrong_count": 1, "total_count": 2,
                     "question_nos": [5], "suggestion": "建议加强防火墙和入侵检测系统的理解"},
                ],
                "overall_summary": "数据安全和网络安全是主要薄弱方向，建议重点复习。",
            }
            return _MockStructuredOutput(result)

        # 默认返回文本
        return _MockStructuredOutput({"result": "ok"})


class _MockStructuredOutput:
    """模拟结构化输出对象"""

    def __init__(self, data: dict):
        self._data = data

    def model_dump(self) -> dict:
        return self._data


# ──────────────────────────────────────────────────────────────
# 节点①：parse_exam — 解析试卷数据
# ──────────────────────────────────────────────────────────────

async def parse_exam_node(state: ExamState) -> dict:
    """
    解析试卷数据节点。

    业务流程：
    1. 从数据库/文件加载试卷元数据（题目列表、标准答案、分值等）
    2. 加载学员作答数据
    3. 合并为完整的 exam_data 结构

    实际项目中这里可能涉及：
    - 从数据库查询试卷题目
    - 解析学员提交的 Word/PDF 答卷
    - 按题型分类整理

    这里提供模拟数据，便于独立运行和测试。
    """
    exam_id = state.get("exam_id", "exam_demo")
    submission_id = state.get("submission_id", "sub_demo")

    # 优先使用 API 注入的真实试卷/作答数据；无注入时保留演示数据
    injected_exam = state.get("exam_data")
    if injected_exam and injected_exam.get("questions"):
        logger.info(
            f"parse_exam.injected: exam_id={exam_id}, "
            f"questions={len(injected_exam['questions'])}")
        return {"exam_data": injected_exam}

    # 模拟试卷数据
    exam_data = {
        "exam_id": exam_id,
        "exam_title": "2024年度企业信息安全培训考核",
        "total_score": 100,
        "pass_score": 60,
        "questions": [
            # 客观题（单选）
            {
                "question_id": "q_obj_001",
                "question_no": 1,
                "type": "objective",
                "content": "以下哪项不属于信息安全三要素？",
                "options": ["A. 机密性", "B. 完整性", "C. 可用性", "D. 可扩展性"],
                "correct_answer": "D",
                "score": 5,
                "knowledge_tag": "信息安全基础",
                "student_answer": "D",
            },
            {
                "question_id": "q_obj_002",
                "question_no": 2,
                "type": "objective",
                "content": "强密码至少应包含多少位字符？",
                "options": ["A. 6位", "B. 8位", "C. 10位", "D. 12位"],
                "correct_answer": "B",
                "score": 5,
                "knowledge_tag": "身份认证",
                "student_answer": "B",
            },
            {
                "question_id": "q_obj_003",
                "question_no": 3,
                "type": "objective",
                "content": "数据加密的主要目的是什么？",
                "options": ["A. 提高数据传输速度", "B. 保证数据机密性",
                            "C. 节省存储空间", "D. 便于数据备份"],
                "correct_answer": "B",
                "score": 5,
                "knowledge_tag": "数据安全",
                "student_answer": "A",  # 答错
            },
            {
                "question_id": "q_obj_004",
                "question_no": 4,
                "type": "objective",
                "content": "防火墙主要工作在 OSI 模型的哪一层？",
                "options": ["A. 物理层", "B. 数据链路层", "C. 网络层", "D. 应用层"],
                "correct_answer": "C",
                "score": 5,
                "knowledge_tag": "网络安全",
                "student_answer": "C",
            },
            {
                "question_id": "q_obj_005",
                "question_no": 5,
                "type": "objective",
                "content": "以下哪种攻击方式属于社会工程学攻击？",
                "options": ["A. SQL注入", "B. 钓鱼邮件", "C. DDoS攻击", "D. 暴力破解"],
                "correct_answer": "B",
                "score": 5,
                "knowledge_tag": "社会工程学",
                "student_answer": "B",
            },
            # 主观题
            {
                "question_id": "q_subj_001",
                "question_no": 6,
                "type": "subjective",
                "content": "请简述什么是零信任安全架构，及其核心原则。",
                "score": 15,
                "scoring_points": [
                    {"point_id": "p1", "point_desc": "零信任概念定义", "point_score": 5},
                    {"point_id": "p2", "point_desc": "核心原则：永不信任、始终验证", "point_score": 5},
                    {"point_id": "p3", "point_desc": "最小权限原则", "point_score": 5},
                ],
                "knowledge_tag": "零信任架构",
                "student_answer": "零信任架构是一种安全模型，核心是'永不信任，始终验证'。"
                                 "它要求对每一个访问请求都进行验证，无论来自内部还是外部。"
                                 "零信任强调最小权限原则，只给用户必要的访问权限。",
            },
            {
                "question_id": "q_subj_002",
                "question_no": 7,
                "type": "subjective",
                "content": "请说明数据备份的 3-2-1 原则。",
                "score": 15,
                "scoring_points": [
                    {"point_id": "p1", "point_desc": "3份数据副本", "point_score": 5},
                    {"point_id": "p2", "point_desc": "2种存储介质", "point_score": 5},
                    {"point_id": "p3", "point_desc": "1份异地备份", "point_score": 5},
                ],
                "knowledge_tag": "数据安全",
                "student_answer": "3-2-1原则就是要有3份数据，存到2个地方，1个在异地。",
            },
            # 实操题
            {
                "question_id": "q_prac_001",
                "question_no": 8,
                "type": "practical",
                "content": "编写一个 Python 函数，实现对字符串的简单加密："
                           "将每个字符的 ASCII 码加上偏移量 n，再转回字符。",
                "score": 30,
                "reference_solution": (
                    "def caesar_encrypt(s: str, n: int) -> str:\n"
                    "    return ''.join(chr(ord(c) + n) for c in s)"
                ),
                "test_cases": [
                    {"input": ("abc", 1), "expected": "bcd"},
                    {"input": ("xyz", 3), "expected": "{|}"},
                    {"input": ("", 5), "expected": ""},
                    {"input": ("Hello World!", 2), "expected": "Jgnnq Yqtnf#"},
                ],
                "knowledge_tag": "数据加密",
                "student_code": "def caesar_encrypt(s, n):\n    result = ''\n    for c in s:\n        result += chr(ord(c) + n)\n    return result",
            },
        ],
    }

    logger.info(
        f"parse_exam.done: exam_id={exam_id}, "
        f"questions={len(exam_data['questions'])}"
    )

    return {
        "exam_data": exam_data,
        "objective_results": [],
        "subjective_results": [],
        "practical_results": [],
        "objective_score": 0.0,
        "subjective_score": 0.0,
        "practical_score": 0.0,
        "total_score": 0.0,
        "pass_status": "pending",
        "weak_points": [],
        "weak_points_summary": "",
        "review_status": "pending",
        "review_comment": "",
        "final_results": [],
        "final_score": 0.0,
        "published": False,
        "fallback_used": False,
    }


# ──────────────────────────────────────────────────────────────
# 节点②：grade_objective — 客观题批改
# ──────────────────────────────────────────────────────────────

def _normalize_exam_answer(value: Any) -> str:
    """把客观题答案统一成可比对的字符串。

    前端单选题提交字符串、多选题提交数组（如 ['A', 'B']），
    标准答案也可能是数组，因此这里统一展开、去空白、去重、排序，
    使多选比对不受选项顺序影响。
    """
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set)):
        parts = [_normalize_exam_answer(v) for v in value]
    elif isinstance(value, dict):
        parts = []
        for key in ("answer", "value", "text", "content"):
            if key in value:
                parts.append(_normalize_exam_answer(value[key]))
                break
        else:
            parts = [_normalize_exam_answer(v) for v in value.values()]
    else:
        text = str(value).strip().upper()
        parts = [p for p in re.split(r"[,，、;；/|]+", text) if p]

    cleaned: List[str] = []
    for part in parts:
        part = part.strip().upper()
        if part and part not in cleaned:
            cleaned.append(part)
    return ",".join(sorted(cleaned))


async def grade_objective_node(state: ExamState) -> dict:
    """
    客观题批改节点（确定性逻辑，不需要 LLM）。

    批改方式：
    - 单选题：字符串比对学员答案和标准答案
    - 多选题：排序后比对
    - 判断题：直接比对

    这是三轨并行（fan-out）中的第一轨。
    """
    exam_data = state.get("exam_data", {})
    questions = exam_data.get("questions", [])

    objective_questions = [q for q in questions if q.get("type") == "objective"]

    results = []
    total_score = 0.0
    correct_count = 0

    for q in objective_questions:
        student_answer = _normalize_exam_answer(q.get("student_answer", ""))
        correct_answer = _normalize_exam_answer(q.get("correct_answer", ""))
        full_score = float(q.get("score", 0) or 0)
        is_correct = bool(student_answer) and student_answer == correct_answer
        score = full_score if is_correct else 0.0

        if is_correct:
            correct_count += 1
            total_score += full_score

        results.append({
            "question_id": q["question_id"],
            "question_no": q["question_no"],
            "content": q["content"],
            "student_answer": student_answer,
            "correct_answer": correct_answer,
            "is_correct": is_correct,
            "score": score,
            "full_score": full_score,
            "knowledge_tag": q.get("knowledge_tag", ""),
        })

    logger.info(
        f"grade_objective.done: total={len(results)}, "
        f"correct={correct_count}, score={total_score}"
    )

    return {
        "objective_results": results,
        "objective_score": total_score,
    }


# ──────────────────────────────────────────────────────────────
# 节点③：grade_subjective — 主观题批改（LLM 评分）
# ──────────────────────────────────────────────────────────────

async def grade_subjective_node(state: ExamState) -> dict:
    """
    主观题批改节点（LLM 结构化输出）。

    批改方式：
    - 逐题调用 LLM，按得分点评分
    - 使用 with_structured_output 确保输出格式正确
    - 置信度低于 0.7 的题目标记 needs_review=True

    这是三轨并行（fan-out）中的第二轨。
    """
    exam_data = state.get("exam_data", {})
    questions = exam_data.get("questions", [])

    subjective_questions = [q for q in questions if q.get("type") == "subjective"]

    if not subjective_questions:
        return {"subjective_results": [], "subjective_score": 0.0}

    async def grade_one_subjective(q: dict) -> dict:
        """批改一道主观题"""
        # 格式化得分点文本
        scoring_points_text = "\n".join(
            f"- {sp['point_id']}：{sp['point_desc']}（{sp['point_score']}分）"
            for sp in q.get("scoring_points", [])
        )
        full_score = q["score"]

        prompt = SUBJECTIVE_REVIEW_PROMPT.format(
            question_content=q["content"],
            scoring_points=scoring_points_text,
            student_answer=q.get("student_answer", ""),
            full_score=full_score,
        )

        try:
            llm = _get_llm("exam", temperature=0)
            structured_llm = llm.with_structured_output(SubjectiveReviewResult)
            result: SubjectiveReviewResult = await structured_llm.ainvoke([
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ])

            if result is None:
                raise ValueError("structured output returned None")

            r = result.model_dump()
            r["question_no"] = q["question_no"]
            r["knowledge_tag"] = q.get("knowledge_tag", "")
            r["needs_review"] = r.get("confidence", 1.0) < 0.7
            return r

        except Exception as e:
            logger.warning(
                f"grade_subjective.failed: qid={q['question_id']}, error={e}")
            # 降级：给 0 分并标记需复核
            return {
                "question_id": q["question_id"],
                "question_no": q["question_no"],
                "student_answer": q.get("student_answer", ""),
                "total_score": 0,
                "full_score": full_score,
                "confidence": 0.0,
                "point_results": [],
                "overall_comment": "自动批改失败，请人工复核。",
                "knowledge_tag": q.get("knowledge_tag", ""),
                "needs_review": True,
                "fallback_used": True,
            }

    # 并行批改所有主观题
    tasks = [grade_one_subjective(q) for q in subjective_questions]
    results = await asyncio.gather(*tasks)

    total_score = sum(r.get("total_score", 0) for r in results)
    fallback_used = any(r.get("fallback_used", False) for r in results)

    logger.info(
        f"grade_subjective.done: count={len(results)}, "
        f"score={total_score}, fallback={fallback_used}"
    )

    return {
        "subjective_results": results,
        "subjective_score": total_score,
        "fallback_used": fallback_used,
    }


# ──────────────────────────────────────────────────────────────
# 节点④：grade_practical — 实操题批改
# ──────────────────────────────────────────────────────────────

async def grade_practical_node(state: ExamState) -> dict:
    """
    实操题批改节点（代码执行测试 + LLM 代码质量评审）。

    批改方式：
    1. 运行测试用例，计算通过率（功能正确性）
    2. 调用 LLM 评估代码质量（可读性、规范性、健壮性等）
    3. 综合功能分 + 质量分得到最终得分

    这是三轨并行（fan-out）中的第三轨。
    """
    exam_data = state.get("exam_data", {})
    questions = exam_data.get("questions", [])

    practical_questions = [q for q in questions if q.get("type") == "practical"]

    if not practical_questions:
        return {"practical_results": [], "practical_score": 0.0}

    async def grade_one_practical(q: dict) -> dict:
        """批改一道实操题"""
        # ── 步骤 1：运行测试用例（模拟）──────────────────────
        test_results = _run_tests(
            q.get("student_code", ""),
            q.get("test_cases", []),
        )
        pass_count = sum(1 for t in test_results if t["passed"])
        total_count = len(test_results)
        pass_rate = pass_count / total_count if total_count > 0 else 0.0

        # ── 步骤 2：LLM 代码质量评估 ────────────────────────
        prompt = PRACTICAL_REVIEW_PROMPT.format(
            question=q["content"],
            reference_solution=q.get("reference_solution", ""),
            code=q.get("student_code", ""),
            pass_rate=round(pass_rate * 100, 1),
            pass_count=pass_count,
            total_count=total_count,
            full_score=q["score"],
        )

        try:
            llm = _get_llm("exam", temperature=0)
            structured_llm = llm.with_structured_output(PracticalReviewResult)
            result: PracticalReviewResult = await structured_llm.ainvoke([
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ])

            if result is None:
                raise ValueError("structured output returned None")

            r = result.model_dump()
            r["question_no"] = q["question_no"]
            r["knowledge_tag"] = q.get("knowledge_tag", "")
            r["test_results"] = test_results
            return r

        except Exception as e:
            logger.warning(
                f"grade_practical.failed: qid={q['question_id']}, error={e}")
            # 降级：仅按测试通过率给分
            score = int(q["score"] * pass_rate)
            return {
                "question_id": q["question_id"],
                "question_no": q["question_no"],
                "student_code": q.get("student_code", ""),
                "test_pass_rate": pass_rate,
                "code_quality_score": 0,
                "total_score": score,
                "full_score": q["score"],
                "feedback": ["代码评审失败，仅按测试结果评分"],
                "overall_comment": "自动评审失败，请人工复核。",
                "knowledge_tag": q.get("knowledge_tag", ""),
                "test_results": test_results,
                "needs_review": True,
                "fallback_used": True,
            }

    # 并行批改所有实操题
    tasks = [grade_one_practical(q) for q in practical_questions]
    results = await asyncio.gather(*tasks)

    total_score = sum(r.get("total_score", 0) for r in results)
    fallback_used = any(r.get("fallback_used", False) for r in results)

    logger.info(
        f"grade_practical.done: count={len(results)}, "
        f"score={total_score}, fallback={fallback_used}"
    )

    return {
        "practical_results": results,
        "practical_score": total_score,
        "fallback_used": fallback_used,
    }


def _run_tests(code: str, test_cases: List[Dict]) -> List[Dict]:
    """
    运行测试用例（模拟实现）。

    实际项目中应使用代码沙箱（如 Docker 容器）安全执行学员代码。
    这里做简单的模拟：如果代码包含关键字就认为通过。
    """
    results = []
    for i, tc in enumerate(test_cases):
        # 简单模拟：检查代码中是否包含必要的结构
        passed = "def " in code and "return" in code and "chr" in code
        results.append({
            "case_id": f"test_{i}",
            "input": tc.get("input", ()),
            "expected": tc.get("expected", ""),
            "passed": passed,
        })
    return results


# ──────────────────────────────────────────────────────────────
# 节点⑤：aggregate_results — 汇总三轨批改结果
# ──────────────────────────────────────────────────────────────

async def aggregate_results_node(state: ExamState) -> dict:
    """
    汇总三轨批改结果节点。

    业务逻辑：
    1. 合并客观题、主观题、实操题的批改结果
    2. 计算总分和通过状态
    3. 统计需要人工复核的题目数量
    4. 生成预审核摘要
    """
    objective_results = state.get("objective_results", [])
    subjective_results = state.get("subjective_results", [])
    practical_results = state.get("practical_results", [])

    exam_data = state.get("exam_data", {})
    total_full_score = exam_data.get("total_score", 100)
    pass_score = exam_data.get("pass_score", 60)

    # 计算各题型得分
    obj_score = state.get("objective_score", 0.0)
    subj_score = state.get("subjective_score", 0.0)
    prac_score = state.get("practical_score", 0.0)
    total_score = obj_score + subj_score + prac_score

    # 统计客观题正确数
    obj_correct = sum(1 for r in objective_results if r.get("is_correct"))

    # 统计需复核题数（主观题低置信度 + 实操题标记）
    needs_review_count = (
        sum(1 for r in subjective_results if r.get("needs_review")) +
        sum(1 for r in practical_results if r.get("needs_review"))
    )

    # 主观题平均置信度
    subj_confidences = [r.get("confidence", 0) for r in subjective_results]
    subj_avg_confidence = (
        sum(subj_confidences) / len(subj_confidences)
        if subj_confidences else 0.0
    )

    # 通过状态
    pass_status = "passed" if total_score >= pass_score else "failed"

    # 生成预审核摘要（调用 LLM）
    summary_text = await _generate_review_summary(
        exam_title=exam_data.get("exam_title", ""),
        user_name=state.get("user_id", ""),
        total_score=total_score,
        full_score=total_full_score,
        pass_status=pass_status,
        obj_count=len(objective_results),
        obj_correct=obj_correct,
        obj_score=obj_score,
        subj_count=len(subjective_results),
        subj_score=subj_score,
        needs_review_count=needs_review_count,
        prac_count=len(practical_results),
        prac_score=prac_score,
        weak_points_text="（待薄弱点分析后补充）",
    )

    pre_review_summary = {
        "total_score": total_score,
        "full_score": total_full_score,
        "pass_score": pass_score,
        "pass_status": pass_status,
        "question_count": len(objective_results) + len(subjective_results) + len(practical_results),
        "objective_correct": obj_correct,
        "objective_total": len(objective_results),
        "subjective_avg_confidence": round(subj_avg_confidence, 4),
        "needs_review_count": needs_review_count,
        "summary_text": summary_text,
    }

    logger.info(
        f"aggregate_results.done: total_score={total_score}, "
        f"pass={pass_status}, needs_review={needs_review_count}"
    )

    return {
        "total_score": total_score,
        "pass_status": pass_status,
        "pre_review_summary": pre_review_summary,
    }


async def _generate_review_summary(**kwargs) -> str:
    """生成预审核摘要文本（调用 LLM）"""
    try:
        prompt = REVIEW_SUMMARY_PROMPT.format(**kwargs)
        llm = _get_llm("exam", temperature=0.3)
        resp = await llm.ainvoke([HumanMessage(content=prompt)])
        return _get_message_content(resp).strip()
    except Exception as e:
        logger.warning(f"review_summary.failed: {e}")
        return f"总分 {kwargs.get('total_score')} 分，" \
               f"{'通过' if kwargs.get('pass_status') == 'passed' else '未通过'}。"


# ──────────────────────────────────────────────────────────────
# 节点⑥：analyze_weak_points — 薄弱点分析
# ──────────────────────────────────────────────────────────────

async def analyze_weak_points_node(state: ExamState) -> dict:
    """
    薄弱点分析节点。

    业务逻辑：
    1. 收集所有错题/扣分题
    2. 按知识点分组统计
    3. 调用 LLM 生成薄弱点分析报告和复习建议
    """
    objective_results = state.get("objective_results", [])
    subjective_results = state.get("subjective_results", [])
    practical_results = state.get("practical_results", [])

    # 收集错题/扣分题
    wrong_questions = []

    # 客观题错题
    for r in objective_results:
        if not r.get("is_correct"):
            wrong_questions.append({
                "question_no": r["question_no"],
                "content": r["content"],
                "knowledge_tag": r.get("knowledge_tag", ""),
                "wrong_reason": "答案错误",
                "type": "objective",
            })

    # 主观题扣分题（得分率 < 60%）
    for r in subjective_results:
        full = r.get("full_score", 1)
        score = r.get("total_score", 0)
        if full > 0 and score / full < 0.6:
            wrong_questions.append({
                "question_no": r.get("question_no", 0),
                "content": f"主观题（得分 {score}/{full}）",
                "knowledge_tag": r.get("knowledge_tag", ""),
                "wrong_reason": r.get("overall_comment", ""),
                "type": "subjective",
            })

    # 实操题扣分题（得分率 < 60%）
    for r in practical_results:
        full = r.get("full_score", 1)
        score = r.get("total_score", 0)
        if full > 0 and score / full < 0.6:
            wrong_questions.append({
                "question_no": r.get("question_no", 0),
                "content": f"实操题（得分 {score}/{full}）",
                "knowledge_tag": r.get("knowledge_tag", ""),
                "wrong_reason": r.get("overall_comment", ""),
                "type": "practical",
            })

    if not wrong_questions:
        return {
            "weak_points": [],
            "weak_points_summary": "本次考试表现良好，未发现明显薄弱点。",
        }

    # 格式化错题清单
    wrong_text = "\n".join(
        f"第{w['question_no']}题 [{w['knowledge_tag']}]：{w['wrong_reason']}"
        for w in wrong_questions
    )

    # 调用 LLM 分析薄弱点
    try:
        prompt = WEAK_POINTS_ANALYSIS_PROMPT.format(wrong_questions=wrong_text)
        llm = _get_llm("exam", temperature=0)
        structured_llm = llm.with_structured_output(WeakPointsReport)
        result: WeakPointsReport = await structured_llm.ainvoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ])

        if result is None:
            raise ValueError("structured output returned None")

        weak_points_dicts = [wp.model_dump() for wp in result.weak_points]

        logger.info(
            f"analyze_weak_points.done: count={len(weak_points_dicts)}")

        return {
            "weak_points": weak_points_dicts,
            "weak_points_summary": result.overall_summary,
        }
    except Exception as e:
        logger.warning(f"analyze_weak_points.failed: {e}")
        # 降级：按知识点简单统计
        from collections import defaultdict
        tag_stats = defaultdict(lambda: {"wrong": 0, "total": 0, "nos": []})

        all_questions = objective_results + subjective_results + practical_results
        for q in all_questions:
            tag = q.get("knowledge_tag", "其他")
            tag_stats[tag]["total"] += 1

        for w in wrong_questions:
            tag = w.get("knowledge_tag", "其他")
            tag_stats[tag]["wrong"] += 1
            tag_stats[tag]["nos"].append(w["question_no"])

        weak_points = [
            {
                "knowledge_tag": tag,
                "wrong_count": stats["wrong"],
                "total_count": stats["total"],
                "question_nos": stats["nos"],
                "suggestion": f"建议加强 {tag} 相关知识的学习。",
            }
            for tag, stats in tag_stats.items()
            if stats["wrong"] > 0
        ]

        return {
            "weak_points": weak_points,
            "weak_points_summary": f"共发现 {len(weak_points)} 个薄弱知识点，建议重点复习。",
            "fallback_used": True,
        }


# ──────────────────────────────────────────────────────────────
# 节点⑦：human_review — 人工审核节点（interrupt）
# ──────────────────────────────────────────────────────────────

async def human_review_node(state: ExamState) -> dict:
    """
    人工审核节点（HitL - Human in the Loop）。

    使用 LangGraph 的 interrupt 机制暂停图执行，
    等待人工审核完成后再恢复执行。

    审核人可以执行以下操作：
    - approve：同意 AI 批改结果
    - modify：修改部分题目的分数
    - reject：驳回，要求重新批改

    interrupt 返回的值会在 resume 时传入 state 的 review_decision 字段。
    """
    # 构造 interrupt 请求：等待审核人提交决策
    # 审核人通过前端界面查看预批改结果，然后提交审核决策
    review_request = {
        "type": "exam_review",
        "exam_id": state.get("exam_id", ""),
        "submission_id": state.get("submission_id", ""),
        "user_id": state.get("user_id", ""),
        "pre_review_summary": state.get("pre_review_summary", {}),
        "weak_points": state.get("weak_points", []),
        "objective_results": state.get("objective_results", []),
        "subjective_results": state.get("subjective_results", []),
        "practical_results": state.get("practical_results", []),
    }

    # 调用 interrupt 暂停图执行，等待人工输入。
    # 注意：Python 3.10 + langgraph 1.x 的异步节点中 interrupt() 依赖的
    # contextvars 未传播，会抛 "get_config outside of a runnable context"。
    # 图本身已配置 interrupt_after=["human_review"]，因此这里降级为读取
    # 恢复时由 Command(update={"review_decision": ...}) 注入的决策。
    try:
        decision = interrupt(review_request)
    except RuntimeError as exc:
        if "outside of a runnable context" not in str(exc):
            raise
        logger.warning("human_review.interrupt_unavailable: %s", exc)
        decision = state.get("review_decision")

    # 注意：interrupt 是 LangGraph 的特殊机制
    # 第一次执行到这里时，图会暂停并返回
    # 当外部调用 graph.invoke(resume_from=...) 时，
    # decision 会被赋值为恢复时传入的值，然后继续执行

    return {
        "review_decision": decision,
        "review_status": decision.get("action", "pending") if decision else "pending",
        "reviewer_id": decision.get("reviewer_id", "") if decision else "",
        "review_comment": decision.get("review_comment", "") if decision else "",
    }


# ──────────────────────────────────────────────────────────────
# 节点⑧：apply_review — 应用审核决策
# ──────────────────────────────────────────────────────────────

async def apply_review_node(state: ExamState) -> dict:
    """
    应用审核决策节点。

    根据审核人的决策：
    - approve：直接使用 AI 批改结果作为最终结果
    - modify：按照 modifications 修改对应题目的分数
    - reject：标记为驳回，需要重新批改

    更新 final_results 和 final_score。
    """
    decision = state.get("review_decision", {})
    action = decision.get("action", "approve") if decision else "approve"

    # 合并所有题型结果
    all_results = []

    # 客观题
    for r in state.get("objective_results", []):
        all_results.append({**r, "reviewed": False})

    # 主观题
    for r in state.get("subjective_results", []):
        all_results.append({**r, "reviewed": False})

    # 实操题
    for r in state.get("practical_results", []):
        all_results.append({**r, "reviewed": False})

    final_score = state.get("total_score", 0.0)

    if action == "modify" and decision.get("modifications"):
        # 应用修改
        modifications = decision.get("modifications", [])
        for mod in modifications:
            qid = mod.get("question_id")
            new_score = mod.get("new_score")

            for r in all_results:
                if r.get("question_id") == qid:
                    old_score = r.get("score", r.get("total_score", 0))
                    score_diff = new_score - old_score
                    final_score += score_diff

                    if "score" in r:
                        r["score"] = new_score
                    if "total_score" in r:
                        r["total_score"] = new_score

                    r["reviewed"] = True
                    r["review_comment"] = mod.get("comment", "")
                    break

        review_status = "modified"
        logger.info(
            f"apply_review.modified: modifications={len(modifications)}, "
            f"final_score={final_score}")

    elif action == "reject":
        review_status = "rejected"
        logger.info("apply_review.rejected")

    else:  # approve
        review_status = "approved"
        logger.info(f"apply_review.approved: final_score={final_score}")

    return {
        "final_results": all_results,
        "final_score": final_score,
        "review_status": review_status,
    }


# ──────────────────────────────────────────────────────────────
# 节点⑨：publish_result — 发布结果
# ──────────────────────────────────────────────────────────────

async def publish_result_node(state: ExamState) -> dict:
    """
    发布结果节点。

    业务逻辑：
    1. 验证审核状态（只有 approved 或 modified 才能发布）
    2. 将最终结果写入数据库
    3. 通知学员成绩已发布
    4. 标记 published=True

    实际项目中这里涉及数据库写入和消息通知，
    这里做模拟实现。
    """
    review_status = state.get("review_status", "pending")

    if review_status not in ("approved", "modified"):
        logger.warning(f"publish_result.skipped: status={review_status}")
        return {
            "published": False,
            "structured_output": {
                "status": "error",
                "message": f"审核状态为 {review_status}，无法发布",
            },
        }

    # 模拟发布操作
    final_score = state.get("final_score", 0.0)
    exam_data = state.get("exam_data", {})
    pass_score = exam_data.get("pass_score", 60)

    final_pass_status = "passed" if final_score >= pass_score else "failed"

    logger.info(
        f"publish_result.done: score={final_score}, "
        f"pass={final_pass_status}"
    )

    return {
        "published": True,
        "pass_status": final_pass_status,
        "structured_output": {
            "exam_id": state.get("exam_id", ""),
            "submission_id": state.get("submission_id", ""),
            "user_id": state.get("user_id", ""),
            "final_score": final_score,
            "full_score": exam_data.get("total_score", 100),
            "pass_status": final_pass_status,
            "review_status": review_status,
            "weak_points": state.get("weak_points", []),
            "weak_points_summary": state.get("weak_points_summary", ""),
        },
    }

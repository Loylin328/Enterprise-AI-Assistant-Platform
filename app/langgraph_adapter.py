"""
LangGraph 适配层
================
把 app/api/v1 的请求/响应契约映射到 app/orchestrator.py 的 LangGraph 编排层。

设计原则：
- API 层只依赖本模块，不直接依赖具体 Agent 图；
- 所有业务状态先落在进程内存储（后续可替换为 PostgreSQL/Redis）；
- 图本身通过 MemorySaver 保存对话/中断状态，thread_id 由本模块统一生成。
"""

import asyncio
import io
import logging
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from app.config import get_project_root
from app.orchestrator import (
    AgentType,
    get_graph_state,
    resume_exam_review,
    run_pipeline,
    run_single_agent,
)
from app.agents.interview.nodes import (
    DEFAULT_MAX_TURNS,
    MAX_FOLLOWUP_PER_QUESTION,
    STAGE_MAX_TURNS,
    STAGE_MIN_TURNS,
    generate_report_node as interview_generate_report_node,
)
from app.schemas.exam import ExamStatus, ReviewAction
from app.schemas.interview import InterviewStatus, QuestionType
from app.schemas.resume import MatchLevel, ResumeStatus

logger = logging.getLogger(__name__)

# ── 进程内业务状态存储（P0 阶段替代持久化）────────────────────
_EXAMS: Dict[str, Dict[str, Any]] = {}
_RESUMES: Dict[str, Dict[str, Any]] = {}
_UPLOADS: Dict[str, Dict[str, Any]] = {}
_INTERVIEWS: Dict[str, Dict[str, Any]] = {}
_PIPELINES: Dict[str, Dict[str, Any]] = {}
_PIPELINE_TASKS: Dict[str, asyncio.Task] = {}
_QA_HISTORY: Dict[tuple, List[Dict[str, Any]]] = {}

_STATIC_DIR = Path(get_project_root()) / "app" / "static"


def _now() -> datetime:
    return datetime.now()


def _new_id(prefix: str = "") -> str:
    return f"{prefix}{uuid.uuid4().hex[:8]}"


# ═══════════════════════════════════════════════════════════════
# QA
# ═══════════════════════════════════════════════════════════════

def _normalize_sources(sources: Any) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for i, item in enumerate(sources or []):
        if isinstance(item, dict):
            out.append({
                "title": item.get("title") or item.get("source_name") or f"来源{i + 1}",
                "url": item.get("url", ""),
                "score": item.get("score", 0),
                "content": item.get("content", ""),
            })
        else:
            out.append({"title": str(item), "url": "", "score": 0, "content": ""})
    return out


def _qa_key(tenant_id: str, session_id: str) -> tuple:
    return (tenant_id, session_id)


def _append_qa(tenant_id: str, session_id: str, query: str, answer: str) -> None:
    key = _qa_key(tenant_id, session_id)
    now = _now()
    history = _QA_HISTORY.setdefault(key, [])
    history.extend([
        {"role": "user", "content": query, "timestamp": now},
        {"role": "assistant", "content": answer, "timestamp": now},
    ])


async def qa_chat(
    query: str,
    session_id: Optional[str],
    tenant_id: str,
    enable_web_search: bool = False,
) -> Dict[str, Any]:
    sid = session_id or f"session_{tenant_id}_{uuid.uuid4().hex[:8]}"
    result = await run_single_agent(
        "qa",
        query=query,
        user_id=tenant_id,       # thread_id = qa_{tenant}_{session}，实现租户隔离
        tenant_id=tenant_id,
        session_id=sid,
        enable_web_search=enable_web_search,
    )
    answer = result.get("answer", "") or ""
    sources = _normalize_sources(result.get("sources"))
    _append_qa(tenant_id, sid, query, answer)
    return {
        "session_id": sid,
        "answer": answer,
        "sources": sources,
        "usage": {
            "prompt_tokens": len(query),
            "completion_tokens": len(answer),
            "total_tokens": len(query) + len(answer),
        },
        "query_type": result.get("query_type", "PRECISE"),
        "confidence": result.get("confidence", 0),
    }


async def qa_chat_stream(
    query: str,
    session_id: Optional[str],
    tenant_id: str,
    enable_web_search: bool = False,
):
    """SSE 事件流。LangGraph 当前为节点级执行，整段答案作为一个 delta 推送。"""
    sid = session_id or f"session_{tenant_id}_{uuid.uuid4().hex[:8]}"
    yield {"event": "start", "data": {"session_id": sid, "model": "langgraph"}}
    yield {"event": "status", "data": {"text": "正在理解问题并检索知识库..."}}
    try:
        result = await qa_chat(query, sid, tenant_id, enable_web_search)
        yield {"event": "status", "data": {"text": "正在生成回答..."}}
        yield {"event": "delta", "data": {"content": result["answer"]}}
        yield {
            "event": "end",
            "data": {
                "session_id": sid,
                "usage": result["usage"],
                "sources": result["sources"],
                "query_type": result["query_type"],
                "confidence": result["confidence"],
            },
        }
    except Exception as exc:
        logger.exception("qa.stream_failed")
        yield {"event": "error", "data": {"code": 500, "message": str(exc)}}


async def qa_history(session_id: str, tenant_id: str) -> Optional[Dict[str, Any]]:
    messages = _QA_HISTORY.get(_qa_key(tenant_id, session_id))
    if not messages:
        snapshot = await get_graph_state(
            AgentType.QA.value, f"qa_{tenant_id}_{session_id}")
        values = snapshot.values if snapshot else {}
        now = _now()
        for msg in values.get("messages", []):
            role = "user" if getattr(msg, "type", "") == "human" else "assistant"
            content = getattr(msg, "content", "")
            messages.append({
                "role": role,
                "content": content if isinstance(content, str) else str(content),
                "timestamp": now,
            })
    if not messages:
        return None
    return {
        "session_id": session_id,
        "tenant_id": tenant_id,
        "messages": messages,
        "created_at": messages[0]["timestamp"],
        "updated_at": messages[-1]["timestamp"],
    }


# ═══════════════════════════════════════════════════════════════
# Exam
# ═══════════════════════════════════════════════════════════════

def _derive_scoring_points(correct_answer: Any, full_score: float) -> List[Dict[str, Any]]:
    """前端未传得分点时，用参考答案拆出得分点，避免主观题被判 0 分。"""
    text = str(correct_answer or "").strip()
    if not text:
        return [{"point_id": "p1", "point_desc": "参考答案要点", "point_score": full_score}]
    parts = [p.strip() for p in re.split(r"[。；;，,、\n]", text) if p.strip()][:6]
    if not parts:
        parts = [text]
    each = round(full_score / len(parts), 2)
    return [
        {"point_id": f"p{i + 1}", "point_desc": part, "point_score": each}
        for i, part in enumerate(parts)
    ]


def _build_exam_data(exam_code: str, answers: List[Dict[str, Any]]) -> Dict[str, Any]:
    questions = []
    total = 0.0
    for i, answer in enumerate(answers or []):
        raw_type = str(answer.get("type") or answer.get("question_type") or "objective")
        if raw_type in ("single_choice", "multiple_choice", "judge", "true_false", "objective"):
            qtype = "objective"
        elif raw_type in ("essay", "subjective"):
            qtype = "subjective"
        elif raw_type in ("practical", "code"):
            qtype = "practical"
        else:
            qtype = "objective"
        full_score = float(answer.get("max_score", answer.get("score", 10)) or 10)
        total += full_score
        questions.append({
            "question_id": answer.get("question_id") or f"q{i + 1}",
            "question_no": i + 1,
            "type": qtype,
            "content": answer.get("content") or answer.get("question") or "",
            "options": answer.get("options", []),
            "correct_answer": answer.get("correct_answer", ""),
            "score": full_score,
            "scoring_points": answer.get("scoring_points") or (
                _derive_scoring_points(answer.get("correct_answer", ""), full_score)
                if qtype in ("subjective", "practical") else []
            ),
            "knowledge_tag": answer.get("knowledge_tag", "通用"),
            "student_answer": answer.get(
                "answer", answer.get("user_answer", answer.get("student_answer", ""))),
            "student_code": answer.get("code", answer.get("student_code", "")),
            "reference_solution": answer.get("reference_solution", ""),
            "test_cases": answer.get("test_cases", []),
        })
    return {
        "exam_id": exam_code,
        "exam_title": exam_code,
        "total_score": total,
        "pass_score": 60,
        "questions": questions,
    }


def _format_exam_feedback(item: Dict[str, Any]) -> str:
    feedback = (item.get("overall_comment") or item.get("feedback")
                or item.get("reasoning") or "")
    if isinstance(feedback, list):
        feedback = "；".join(str(x) for x in feedback)
    return str(feedback)


def _exam_results(
    state: Dict[str, Any],
    override_score: Optional[float] = None,
    final_results: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []

    # 审核后的最终结果（含逐题改分）优先
    if final_results:
        for idx, item in enumerate(final_results):
            if "is_correct" in item:
                mapped_type = "single_choice"
            elif "student_code" in item or "test_results" in item:
                mapped_type = "practical"
            else:
                mapped_type = "essay"
            score = float(item.get("score", item.get("total_score", 0)) or 0)
            max_score = float(item.get("full_score", item.get("max_score", 10)) or 10)
            results.append({
                "question_id": item.get("question_id", f"q_{idx + 1}"),
                "question_type": mapped_type,
                "user_answer": item.get(
                    "student_answer",
                    item.get("user_answer", item.get("student_code", ""))),
                "correct_answer": item.get("correct_answer", ""),
                "score": score,
                "max_score": max_score,
                "is_correct": bool(item.get("is_correct", score >= max_score and max_score > 0)),
                "feedback": _format_exam_feedback(item),
                "needs_review": bool(item.get("needs_review", False)),
            })
        if override_score is not None and results:
            diff = float(override_score) - sum(r["score"] for r in results)
            results[0]["score"] = max(0.0, results[0]["score"] + diff)
            results[0]["feedback"] = (results[0]["feedback"] + "（人工调整）").strip()
        return results

    grouped = (
        ("objective", state.get("objective_results", [])),
        ("subjective", state.get("subjective_results", [])),
        ("practical", state.get("practical_results", [])),
    )
    for qtype, items in grouped:
        for idx, item in enumerate(items or []):
            score = float(item.get("score", item.get("total_score", 0)) or 0)
            max_score = float(item.get("full_score", item.get("max_score", 10)) or 10)
            mapped_type = {
                "objective": "single_choice",
                "subjective": "essay",
                "practical": "practical",
            }[qtype]
            results.append({
                "question_id": item.get("question_id", f"{qtype}_{idx + 1}"),
                "question_type": mapped_type,
                "user_answer": item.get(
                    "student_answer", item.get("user_answer", item.get("student_code", ""))),
                "correct_answer": item.get("correct_answer", ""),
                "score": score,
                "max_score": max_score,
                "is_correct": bool(item.get("is_correct", score >= max_score and max_score > 0)),
                "feedback": _format_exam_feedback(item),
                "needs_review": bool(item.get("needs_review", False)),
            })
    if override_score is not None and results:
        # 人工整体改分：把差额计入第一题，保证各题分数之和与最终分一致
        diff = float(override_score) - sum(r["score"] for r in results)
        results[0]["score"] = max(0.0, results[0]["score"] + diff)
        results[0]["feedback"] = (results[0]["feedback"] + "（人工调整）").strip()
    return results


async def exam_submit(
    exam_code: str,
    user_id: str,
    tenant_id: str,
    answers: List[Dict[str, Any]],
    duration: int = 0,
) -> Dict[str, Any]:
    if not answers:
        raise ValueError("answers 不能为空")
    exam_id = _new_id("exam_")
    submission_id = _new_id("sub_")
    exam_data = _build_exam_data(exam_code, answers)
    state = await run_single_agent(
        "exam",
        exam_id=exam_id,
        submission_id=submission_id,
        user_id=user_id,
        tenant_id=tenant_id,
        exam_data=exam_data,
    )
    _EXAMS[exam_id] = {
        "exam_id": exam_id,
        "submission_id": submission_id,
        "exam_code": exam_code,
        "user_id": user_id,
        "tenant_id": tenant_id,
        "status": ExamStatus.GRADED,
        "state": state,
        "exam_data": exam_data,
        "max_score": exam_data["total_score"],
        "total_count": len(exam_data["questions"]),
        "final_score": None,
        "final_results": None,
        "manual_override": False,
        "regrade_count": 0,
        "review_comment": None,
        "duration": duration,
        "created_at": _now(),
        "graded_at": _now(),
    }
    return {
        "exam_id": exam_id,
        "status": ExamStatus.GRADING,
        "message": "试卷已提交，AI 预批改完成，等待人工审核",
    }


async def exam_result(exam_id: str, tenant_id: str) -> Optional[Dict[str, Any]]:
    record = _EXAMS.get(exam_id)
    if not record or record["tenant_id"] != tenant_id:
        return None
    state = record["state"]
    results = _exam_results(
        state,
        record.get("final_score") if record.get("manual_override") else None,
        final_results=record.get("final_results"),
    )
    total_score = record.get("final_score")
    if total_score is None:
        total_score = float(state.get("total_score", 0) or 0)
    weak_points = state.get("weak_points", []) or []
    feedback = state.get("weak_points_summary") or (
        "；".join(str(w.get("suggestion", "")) for w in weak_points) if weak_points else "AI 预批改完成，请人工复核。"
    )
    return {
        "exam_id": exam_id,
        "exam_code": record["exam_code"],
        "user_id": record["user_id"],
        "tenant_id": tenant_id,
        "status": record["status"],
        "total_score": total_score,
        "max_score": record["max_score"],
        "correct_count": sum(1 for r in results if r["is_correct"]),
        "total_count": record["total_count"] or len(results),
        "results": results,
        "needs_review_count": sum(1 for r in results if r.get("needs_review")),
        "ai_feedback": feedback,
        "duration": record["duration"],
        "created_at": record["created_at"],
        "graded_at": record["graded_at"],
    }


async def exam_review(
    exam_id: str,
    action: ReviewAction,
    reviewer_id: str,
    comment: Optional[str] = None,
    modified_score: Optional[float] = None,
    modifications: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    record = _EXAMS.get(exam_id)
    if not record:
        raise ValueError("考核记录不存在")
    action_value = action.value if hasattr(action, "value") else str(action)

    # ── 发起重判：用原试卷数据重新跑一遍批改，回到待审核状态 ──
    if action_value == "regrade":
        exam_data = record.get("exam_data") or (
            record.get("state") or {}).get("exam_data") or {}
        new_submission_id = _new_id("sub_")
        state = await run_single_agent(
            "exam",
            exam_id=exam_id,
            submission_id=new_submission_id,
            user_id=record["user_id"],
            tenant_id=record["tenant_id"],
            exam_data=exam_data,
        )
        count = int(record.get("regrade_count", 0)) + 1
        record.update({
            "submission_id": new_submission_id,
            "state": state,
            "status": ExamStatus.GRADED,
            "final_score": None,
            "final_results": None,
            "manual_override": False,
            "regrade_count": count,
            "review_comment": comment,
            "graded_at": _now(),
        })
        return {
            "exam_id": exam_id,
            "status": record["status"],
            "final_score": None,
            "comment": comment or f"已发起第 {count} 次重判，等待人工审核",
        }

    # 解析逐题改分或整体改分
    normalized_mods: List[Dict[str, Any]] = []
    if action_value == "modify":
        for mod in modifications or []:
            qid = mod.get("question_id")
            if not qid or mod.get("new_score") is None:
                raise ValueError("逐题改分需提供 question_id 与 new_score")
            normalized_mods.append({
                "question_id": qid,
                "new_score": float(mod["new_score"]),
                "comment": mod.get("comment", comment or ""),
            })
        if not normalized_mods and modified_score is None:
            raise ValueError("modify 操作必须提供 modified_score 或 modifications")

    decision = {
        "action": action_value,
        "reviewer_id": reviewer_id,
        "review_comment": comment or "",
        "modifications": normalized_mods,
    }

    # 恢复 LangGraph 在 human_review 处的中断，走完 apply_review → publish_result
    final_state = None
    try:
        final_state = await resume_exam_review(
            exam_id, record["submission_id"], decision)
        record["state"] = {**record["state"], **(final_state or {})}
    except Exception as exc:
        # 图状态已丢失时仍允许完成审核动作，避免业务永久卡在待审核
        logger.warning("exam.resume_failed exam_id=%s error=%s", exam_id, exc)

    if action_value == "reject":
        record["status"] = ExamStatus.REJECTED
        record["final_score"] = None
        record["final_results"] = None
        record["manual_override"] = False
    elif action_value == "modify" and normalized_mods:
        # 逐题改分：以 apply_review 产出的最终结果为准
        record["status"] = ExamStatus.APPROVED
        state_after = record.get("state") or {}
        record["final_results"] = list(state_after.get("final_results") or [])
        record["final_score"] = float(
            state_after.get("final_score",
                           state_after.get("total_score", 0)) or 0)
        record["manual_override"] = False
    elif action_value == "modify":
        # 兼容旧版：仅传整体 modified_score
        record["status"] = ExamStatus.APPROVED
        record["final_score"] = float(modified_score)
        record["final_results"] = None
        record["manual_override"] = True
    else:  # approve
        record["status"] = ExamStatus.APPROVED
        state_after = record.get("state") or {}
        record["final_results"] = list(state_after.get("final_results") or [])
        record["final_score"] = float(
            state_after.get("final_score",
                            state_after.get("total_score", 0)) or 0)
        record["manual_override"] = False
    record["review_comment"] = comment
    return {
        "exam_id": exam_id,
        "status": record["status"],
        "final_score": record["final_score"],
        "comment": comment,
    }


async def exam_list(
    tenant_id: str,
    user_id: Optional[str] = None,
    status: Optional[ExamStatus] = None,
    page: int = 1,
    page_size: int = 10,
) -> Dict[str, Any]:
    items = [r for r in _EXAMS.values() if r["tenant_id"] == tenant_id]
    if user_id:
        items = [r for r in items if r["user_id"] == user_id]
    if status:
        items = [r for r in items if r["status"] == status]
    total = len(items)
    page_items = items[(page - 1) * page_size: page * page_size]
    return {
        "items": [{
            "exam_id": r["exam_id"],
            "exam_code": r["exam_code"],
            "user_id": r["user_id"],
            "status": r["status"],
            "total_score": r.get("final_score", r["state"].get("total_score")),
            "max_score": r["max_score"],
            "created_at": r["created_at"],
        } for r in page_items],
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": (total + page_size - 1) // page_size,
    }


# ═══════════════════════════════════════════════════════════════
# Resume
# ═══════════════════════════════════════════════════════════════

async def _load_resume_text(url: str) -> str:
    """读取简历 URL：本地上传文件直接读盘，外部 URL 走 HTTP 并解析 PDF/DOCX。"""
    if url.startswith("/static/resumes/"):
        path = _STATIC_DIR / url[len("/static/"):]
        if not path.exists():
            raise ValueError("简历文件不存在")
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            from pypdf import PdfReader
            return "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
        if suffix in (".doc", ".docx"):
            from docx import Document
            return "\n".join(p.text for p in Document(str(path)).paragraphs)
        return path.read_text(encoding="utf-8", errors="ignore")

    async with httpx.AsyncClient(timeout=15, trust_env=False) as client:
        response = await client.get(url)
        response.raise_for_status()
        content_type = response.headers.get("content-type", "")
        if "pdf" in content_type:
            from pypdf import PdfReader
            return "\n".join(
                (p.extract_text() or "") for p in PdfReader(io.BytesIO(response.content)).pages)
        if "word" in content_type or "document" in content_type:
            from docx import Document
            return "\n".join(
                p.text for p in Document(io.BytesIO(response.content)).paragraphs)
        return response.content.decode("utf-8", errors="ignore")


async def resume_upload(
    file_name: str,
    file_content: bytes,
    file_type: str,
    tenant_id: str,
) -> Dict[str, Any]:
    resume_id = _new_id("resume_")
    suffix = Path(file_name or "").suffix.lower() or (
        ".pdf" if "pdf" in file_type else ".docx" if "word" in file_type else ".txt")
    folder = _STATIC_DIR / "resumes" / tenant_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{resume_id}{suffix}"
    path.write_bytes(file_content)
    file_url = f"/static/resumes/{tenant_id}/{path.name}"
    _UPLOADS[resume_id] = {"path": str(path), "url": file_url, "tenant_id": tenant_id}
    return {
        "resume_id": resume_id,
        "file_name": file_name or path.name,
        "file_size": len(file_content),
        "file_url": file_url,
        "upload_time": _now(),
    }


def _match_level(score: float) -> MatchLevel:
    if score >= 85:
        return MatchLevel.EXCELLENT
    if score >= 70:
        return MatchLevel.GOOD
    if score >= 55:
        return MatchLevel.AVERAGE
    return MatchLevel.POOR


def _resume_skills(structured: Dict[str, Any]) -> List[Dict[str, Any]]:
    """兼容新版 skills_list（字符串列表）与旧版 skills（对象列表）。"""
    skills = structured.get("skills_list") or []
    if skills:
        return [{"skill": s} if isinstance(s, str) else s for s in skills]
    return [s for s in (structured.get("skills") or []) if isinstance(s, dict)]


def _resume_projects(structured: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [p for p in (structured.get("projects") or []) if isinstance(p, dict)]


async def resume_analyze(
    resume_text: Optional[str],
    resume_url: Optional[str],
    tenant_id: str,
    job_id: Optional[str] = None,
    job_description: Optional[str] = None,
) -> Dict[str, Any]:
    text = resume_text
    if not text and resume_url:
        text = await _load_resume_text(str(resume_url))
    if not text or not text.strip():
        raise ValueError("resume_text 和 resume_url 至少需提供一个可用内容")

    resume_id = _new_id("resume_")
    state = await run_single_agent(
        "resume",
        resume_id=resume_id,
        user_id=resume_id,
        target_position=job_description or job_id or "通用岗位",
        tenant_id=tenant_id,
        job_id=job_id,
        resume_file_path="",
        resume_text=text,
    )
    structured = state.get("structured_data") or {}
    report = state.get("report") or {}
    score = float(state.get("final_score", 0) or 0)
    personal = structured.get("personal_info") or {}
    if not personal:
        personal = {"name": report.get("candidate_name")}
    job_match = {
        "match_score": score,
        "match_level": _match_level(score),
        "strengths": list(report.get("highlights", []))[:3],
        "weaknesses": list(report.get("core_concerns", report.get("weaknesses", [])))[:3],
        "suggestions": list(report.get("suggestions", []))[:3],
    }
    summary = report.get("overall_comment") or (
        f"综合评分 {score:.1f} 分，"
        f"{'通过初筛' if state.get('threshold_passed') else '未通过初筛'}。")
    dimension_scores = state.get("dimension_scores") or report.get("dimension_scores") or []
    record = {
        "resume_id": resume_id,
        "tenant_id": tenant_id,
        "status": ResumeStatus.COMPLETED,
        "state": state,
        "job_match": job_match,
        "dimension_scores": dimension_scores,
        "summary": summary,
        "created_at": _now(),
        "completed_at": _now(),
    }
    _RESUMES[resume_id] = record
    return {
        "resume_id": resume_id,
        "tenant_id": tenant_id,
        "status": ResumeStatus.COMPLETED,
        "personal_info": personal,
        "education": [e for e in structured.get("education", []) if e.get("school")],
        "work_experience": [w for w in structured.get("work_experience", []) if w.get("company")],
        "projects": _resume_projects(structured),
        "skills": _resume_skills(structured),
        "job_match": job_match,
        "dimension_scores": dimension_scores,
        "summary": summary,
        "created_at": record["created_at"],
        "completed_at": record["completed_at"],
    }


async def resume_result(resume_id: str, tenant_id: str) -> Optional[Dict[str, Any]]:
    record = _RESUMES.get(resume_id)
    if not record or record["tenant_id"] != tenant_id:
        return None
    structured = record["state"].get("structured_data") or {}
    return {
        "resume_id": resume_id,
        "tenant_id": tenant_id,
        "status": record["status"],
        "personal_info": structured.get("personal_info"),
        "education": structured.get("education", []),
        "work_experience": structured.get("work_experience", []),
        "projects": _resume_projects(structured),
        "skills": _resume_skills(structured),
        "job_match": record["job_match"],
        "dimension_scores": (record["state"].get("dimension_scores")
                             or (record["state"].get("report") or {}).get("dimension_scores")
                             or []),
        "summary": record["summary"],
        "created_at": record["created_at"],
        "completed_at": record["completed_at"],
    }


# ═══════════════════════════════════════════════════════════════
# Interview
# ═══════════════════════════════════════════════════════════════

# 与 LangGraph 各阶段最少轮数之和对齐（热身1+技术5+项目3+反问1）
INTERVIEW_TOTAL_QUESTIONS = 10


def _remaining_questions(values: Dict[str, Any]) -> int:
    """按 LangGraph 当前状态估算「当前问题之后」还剩多少题。"""
    if values.get("interview_finished"):
        return 0

    stage = values.get("current_stage") or "warm_up"
    stage_order = ["warm_up", "technical", "project", "candidate_question"]
    if stage not in stage_order:
        stage = "warm_up"

    try:
        stage_turn = int(values.get("stage_turn_count") or 0)
        total_turn = int(values.get("total_turn_count") or 0)
        max_turns = int(values.get("max_turns") or DEFAULT_MAX_TURNS)
        followup_count = int(values.get("followup_count") or 0)
        project_index = int(values.get("project_index") or 0)
    except (TypeError, ValueError):
        stage_turn, total_turn, max_turns = 0, 0, DEFAULT_MAX_TURNS
        followup_count, project_index = 0, 0

    question_bank = values.get("question_bank") or []
    questions_asked = set(values.get("questions_asked") or [])
    bank_left = sum(
        1 for q in question_bank
        if not q.get("asked") and q.get("id") not in questions_asked
    )
    followup_left = max(0, MAX_FOLLOWUP_PER_QUESTION - followup_count)
    projects = (values.get("resume_data") or {}).get("projects") or []
    project_left = max(0, len(projects) - project_index)

    # 当前阶段还需要的轮数（包含刚发出的这一题）
    if stage == "warm_up":
        current_need = 1
    elif stage == "technical":
        estimated = max(
            1,
            bank_left + followup_left,
            STAGE_MIN_TURNS["technical"] - stage_turn,
        )
        current_need = min(
            estimated,
            max(1, STAGE_MAX_TURNS["technical"] - stage_turn),
            max(1, max_turns - total_turn),
        )
    elif stage == "project":
        current_need = 1 if not projects else max(
            1, project_left, STAGE_MIN_TURNS["project"] - stage_turn
        )
    else:  # candidate_question：当前就是最后一题
        current_need = 1

    idx = stage_order.index(stage)
    future_need = sum(STAGE_MIN_TURNS[s] for s in stage_order[idx + 1:])
    return max(0, current_need + future_need - 1)


def _stage_question_type(stage: str) -> QuestionType:
    mapping = {
        "warm_up": QuestionType.INTRO,
        "technical": QuestionType.TECHNICAL,
        "project": QuestionType.BEHAVIORAL,
        "candidate_question": QuestionType.CLOSING,
        "summary": QuestionType.CLOSING,
    }
    return mapping.get(stage, QuestionType.TECHNICAL)


def _question_from_reply(reply: str, order: int, stage: str) -> Dict[str, Any]:
    return {
        "question_id": f"q{order}",
        "question_type": _stage_question_type(stage),
        "content": reply,
        "order": order,
        "expected_points": [],
    }


def _assessment_score(assessment: Optional[Dict[str, Any]]) -> float:
    if not assessment:
        return 60.0
    # 结构化评估给出的具体分数优先；没有时再按质量标签映射
    score = assessment.get("score")
    if score is not None:
        try:
            return float(score)
        except (TypeError, ValueError):
            pass
    quality = str(assessment.get("quality", ""))
    return {
        "excellent": 90.0,
        "adequate": 75.0,
        "weak": 55.0,
        "no_answer": 20.0,
    }.get(quality, 60.0)


async def interview_start(
    resume_id: str,
    job_id: str,
    tenant_id: str,
    candidate_name: str,
    duration: int = 30,
    focus_areas: Optional[List[str]] = None,
) -> Dict[str, Any]:
    interview_id = _new_id("iv_")
    result = await run_single_agent(
        "interview",
        interview_id=interview_id,
        candidate_id=resume_id,
        candidate_name=candidate_name,
        position=job_id or "目标岗位",
        message="",
        tenant_id=tenant_id,
        resume_data={"name": candidate_name},
        resume_score=0.0,
    )
    reply = result.get("reply") or "请先做一个简单的自我介绍。"
    snapshot = await get_graph_state(
        AgentType.INTERVIEW.value, f"interview_{interview_id}")
    values = dict(snapshot.values) if snapshot else {}
    total_questions = 1 + _remaining_questions(values)
    _INTERVIEWS[interview_id] = {
        "interview_id": interview_id,
        "resume_id": resume_id,
        "job_id": job_id,
        "tenant_id": tenant_id,
        "candidate_name": candidate_name,
        "status": InterviewStatus.IN_PROGRESS,
        "duration_requested": duration,
        "focus_areas": focus_areas or [],
        "current_order": 1,
        "total_questions": total_questions,
        "start_time": _now(),
        "end_time": None,
        "opens": reply,
    }
    return {
        "interview_id": interview_id,
        "status": InterviewStatus.IN_PROGRESS,
        "first_question": _question_from_reply(reply, 1, "warm_up"),
        "total_questions": total_questions,
        "estimated_duration": duration,
    }


async def interview_chat(
    interview_id: str,
    answer: str,
    tenant_id: str,
) -> Dict[str, Any]:
    record = _INTERVIEWS.get(interview_id)
    if not record or record["tenant_id"] != tenant_id:
        raise ValueError("面试不存在")
    if record["status"] != InterviewStatus.IN_PROGRESS:
        raise ValueError("面试已结束")

    result = await run_single_agent(
        "interview",
        interview_id=interview_id,
        candidate_id=record["resume_id"],
        candidate_name=record["candidate_name"],
        position=record["job_id"] or "目标岗位",
        message=answer,
        tenant_id=tenant_id,
    )
    assessment = result.get("last_assessment") or {}
    evaluation = None
    if assessment and assessment.get("quality") != "n/a":
        evaluation = {
            "score": _assessment_score(assessment),
            "strengths": list(assessment.get("key_points", [])),
            "improvements": list(assessment.get("missing_points", [])),
            "covered_points": list(assessment.get("key_points", [])),
            "missing_points": list(assessment.get("missing_points", [])),
        }
    finished = bool(result.get("interview_finished"))
    snapshot = await get_graph_state(
        AgentType.INTERVIEW.value, f"interview_{interview_id}")
    values = dict(snapshot.values) if snapshot else {}
    remaining = 0 if finished else _remaining_questions(values)

    order = record["current_order"] + 1
    reply = result.get("reply") or ""
    question = None if finished or not reply else _question_from_reply(
        reply, order, result.get("current_stage", "technical"))
    if question:
        record["current_order"] = order
        record["total_questions"] = order + remaining
    else:
        record["status"] = InterviewStatus.COMPLETED
        record["end_time"] = _now()
        remaining = 0
    return {
        "interview_id": interview_id,
        "current_question": question,
        "previous_evaluation": evaluation,
        "is_last": finished or remaining == 0,
        "remaining_questions": 0 if finished else remaining,
    }


async def interview_end(
    interview_id: str,
    tenant_id: str,
    reason: Optional[str] = None,
) -> Dict[str, Any]:
    record = _INTERVIEWS.get(interview_id)
    if not record or record["tenant_id"] != tenant_id:
        raise ValueError("面试不存在")

    snapshot = await get_graph_state(
        AgentType.INTERVIEW.value, f"interview_{interview_id}")
    values = dict(snapshot.values) if snapshot else {}
    values.setdefault("candidate_name", record["candidate_name"])
    values.setdefault("position", record["job_id"] or "目标岗位")
    values.setdefault("messages", [])
    values.setdefault("assessment_history", [])
    report = values.get("final_report")
    if not report:
        try:
            generated = await interview_generate_report_node(values)
            report = generated.get("final_report") or generated.get("structured_output", {})
        except Exception as exc:
            logger.warning("interview.report_failed id=%s error=%s", interview_id, exc)
            report = {}
    score = float(report.get("overall_score", 0) or 0)
    if score >= 85:
        level = "S（强烈推荐）"
    elif score >= 75:
        level = "A（推荐）"
    elif score >= 60:
        level = "B（待定）"
    else:
        level = "C（不推荐）"

    dimensions = []
    for dim in report.get("dimensions", []) or []:
        dimensions.append({
            "dimension": dim.get("dimension", "综合能力"),
            "score": dim.get("score", 0),
            "weight": dim.get("weight", 0),
            "comment": dim.get("comment", ""),
        })
    questions_asked = []
    for i, content in enumerate(values.get("questions_asked", []) or []):
        questions_asked.append({
            "question_id": f"q{i + 1}",
            "question_type": QuestionType.TECHNICAL,
            "content": content if isinstance(content, str) else str(content),
            "order": i + 1,
            "expected_points": [],
        })
    end_time = record["end_time"] or _now()
    record["status"] = InterviewStatus.COMPLETED
    record["end_time"] = end_time
    duration = max(0, int((end_time - record["start_time"]).total_seconds() / 60))
    recommendation = report.get("next_step") or report.get("recommendation") or "请人工复核"
    return {
        "interview_id": interview_id,
        "resume_id": record["resume_id"],
        "job_id": record["job_id"],
        "tenant_id": tenant_id,
        "candidate_name": record["candidate_name"],
        "status": InterviewStatus.COMPLETED,
        "overall_score": score,
        "overall_level": level,
        "dimension_scores": dimensions,
        "highlights": list(report.get("strengths", [])),
        "concerns": list(report.get("weaknesses", [])),
        "summary": report.get("overall_comment") or "面试已结束，报告已生成。",
        "recommendation": str(recommendation),
        "questions_asked": questions_asked,
        "start_time": record["start_time"],
        "end_time": end_time,
        "duration": duration,
    }


async def interview_status(interview_id: str, tenant_id: str) -> Optional[Dict[str, Any]]:
    record = _INTERVIEWS.get(interview_id)
    if not record or record["tenant_id"] != tenant_id:
        return None
    snapshot = await get_graph_state(
        AgentType.INTERVIEW.value, f"interview_{interview_id}")
    values = snapshot.values if snapshot else {}
    return {
        "interview_id": interview_id,
        "status": record["status"],
        "candidate_name": record["candidate_name"],
        "current_question_order": record["current_order"],
        "total_questions": record["total_questions"],
        "start_time": record["start_time"],
        "last_active_time": record["end_time"] or values.get("last_active_time") or _now(),
    }


# ═══════════════════════════════════════════════════════════════
# Pipeline
# ═══════════════════════════════════════════════════════════════

async def _run_pipeline_task(pipeline_id: str, payload: Dict[str, Any]) -> None:
    record = _PIPELINES[pipeline_id]
    stages = [
        {"stage": "resume_screening", "status": "running",
         "started_at": _now(), "completed_at": None, "result": None},
        {"stage": "ai_interview", "status": "pending",
         "started_at": None, "completed_at": None, "result": None},
        {"stage": "report_generation", "status": "pending",
         "started_at": None, "completed_at": None, "result": None},
    ]
    record["stages"] = stages
    try:
        outputs = []
        for idx, resume in enumerate(payload["resumes"]):
            result = await run_pipeline(
                "recruitment",
                resume_id=resume["resume_id"],
                candidate_id=resume["candidate_id"],
                candidate_name=resume["candidate_name"],
                target_position=payload.get("target_position") or payload["job_id"],
                tenant_id=payload["tenant_id"],
                resume_text=resume.get("resume_text"),
                enable_interview=payload.get("enable_interview", True),
            )
            outputs.append(result)
            record["processed_count"] = idx + 1
        stages[0].update({"status": "completed", "completed_at": _now(),
                          "result": {"total": len(outputs)}})
        if payload.get("enable_interview", True):
            interview_count = sum(1 for o in outputs if o.get("interview_result"))
            stages[1].update({"status": "completed", "started_at": _now(),
                              "completed_at": _now(),
                              "result": {"total": interview_count,
                                         "threshold_passed":
                                             sum(1 for o in outputs
                                                 if not o.get("termination_reason"))}})
        else:
            stages[1].update({"status": "completed", "started_at": _now(),
                              "completed_at": _now(),
                              "result": {"skipped": True,
                                         "reason": "enable_interview=false"}})
        record["final_report"] = {
            "report_id": pipeline_id,
            "job_id": payload["job_id"],
            "total_resumes": len(outputs),
            "results": outputs,
            "conclusion": "招聘流水线执行完成，请查看各阶段结果。",
        }
        stages[2].update({"status": "completed", "started_at": _now(),
                          "completed_at": _now(), "result": {"report_id": pipeline_id}})
        record["status"] = "completed"
        record["completed_at"] = _now()
    except Exception as exc:
        logger.exception("pipeline.failed id=%s", pipeline_id)
        record["status"] = "failed"
        record["completed_at"] = _now()
        record["error"] = str(exc)

    callback_url = payload.get("callback_url")
    if callback_url:
        try:
            async with httpx.AsyncClient(timeout=5, trust_env=False) as client:
                await client.post(callback_url, json={"pipeline_id": pipeline_id,
                                                      "status": record["status"]})
        except Exception as exc:
            logger.warning("pipeline.callback_failed: %s", exc)


async def pipeline_start(
    tenant_id: str,
    job_id: str,
    resume_ids: Optional[List[str]],
    resume_texts: Optional[List[str]],
    enable_interview: bool = True,
    interview_duration: int = 30,
    focus_areas: Optional[List[str]] = None,
    callback_url: Optional[str] = None,
) -> Dict[str, Any]:
    pipeline_id = _new_id("pipe_")
    resumes = []
    for rid in resume_ids or []:
        stored = _RESUMES.get(rid)
        resume_text = None
        candidate_name = rid
        if stored and stored.get("tenant_id") == tenant_id:
            state = stored.get("state") or {}
            structured = state.get("structured_data") or {}
            candidate_name = structured.get("name") or rid
            resume_text = state.get("resume_text")
        resumes.append({"resume_id": rid, "candidate_id": rid,
                        "candidate_name": candidate_name,
                        "resume_text": resume_text})
    for idx, text in enumerate(resume_texts or []):
        resumes.append({
            "resume_id": f"text_{idx + 1}",
            "candidate_id": f"text_{idx + 1}",
            "candidate_name": f"候选人{idx + 1}",
            "resume_text": text,
        })
    payload = {
        "tenant_id": tenant_id,
        "job_id": job_id,
        "resumes": resumes,
        "enable_interview": enable_interview,
        "interview_duration": interview_duration,
        "focus_areas": focus_areas or [],
        "callback_url": callback_url,
    }
    created = _now()
    _PIPELINES[pipeline_id] = {
        "pipeline_id": pipeline_id,
        "tenant_id": tenant_id,
        "job_id": job_id,
        "status": "running",
        "total_resumes": len(resumes),
        "processed_count": 0,
        "stages": [],
        "final_report": None,
        "created_at": created,
        "completed_at": None,
    }
    task = asyncio.create_task(_run_pipeline_task(pipeline_id, payload))
    _PIPELINE_TASKS[pipeline_id] = task
    return dict(_PIPELINES[pipeline_id])


async def pipeline_status(pipeline_id: str, tenant_id: str) -> Optional[Dict[str, Any]]:
    record = _PIPELINES.get(pipeline_id)
    if not record or record["tenant_id"] != tenant_id:
        return None
    return dict(record)

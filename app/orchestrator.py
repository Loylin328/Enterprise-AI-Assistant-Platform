# app/orchestrator.py
"""
Agent 编排层
============
统一管理四大 Agent 的调度和编排，提供两种模式：

1. 单 Agent 直达（Single Agent）：
   根据 agent_type 直接路由到对应的 Agent，一次调用完成。

2. Pipeline 串联（Pipeline）：
   多个 Agent 按顺序串联执行，前序结果注入到后序的上下文中。
   典型场景：招聘全链路（resume 初筛 → interview 初面），
   如果前序未通过（低于阈值）则提前终止。

3. 三级兜底装饰器：
   一级：重试（3次指数退避）
   二级：降级（使用备用模型/简化逻辑）
   三级：熔断（连续失败后临时禁用）
"""

import asyncio
import json
import logging
import time
import functools
from typing import Dict, Any, Optional, List, Callable
from enum import Enum

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from app.agents.qa.graph import build_qa_graph
from app.agents.exam.graph import build_exam_graph
from app.agents.resume.graph import build_resume_graph
from app.agents.interview.graph import build_interview_graph

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# Agent 类型枚举
# ═══════════════════════════════════════════════════════════════

class AgentType(str, Enum):
    """支持的 Agent 类型"""
    QA = "qa"                    # 知识问答
    EXAM = "exam"                # 培训考核
    RESUME = "resume"            # 招聘初筛
    INTERVIEW = "interview"      # AI 初面


# ═══════════════════════════════════════════════════════════════
# Pipeline 类型枚举
# ═══════════════════════════════════════════════════════════════

class PipelineType(str, Enum):
    """支持的 Pipeline 类型"""
    RECRUITMENT = "recruitment"   # 招聘全链路：resume → interview


# ═══════════════════════════════════════════════════════════════
# 三级兜底装饰器
# ═══════════════════════════════════════════════════════════════

class CircuitBreaker:
    """
    熔断器（三级兜底的第三级）。

    状态：
    - CLOSED：正常状态，请求正常通过
    - OPEN：熔断状态，请求直接失败（防止级联故障）
    - HALF_OPEN：半开状态，允许少量请求试探是否恢复

    规则：
    - 连续失败 N 次 → 从 CLOSED 变为 OPEN
    - OPEN 状态持续 timeout 秒后 → 变为 HALF_OPEN
    - HALF_OPEN 状态下成功一次 → 变为 CLOSED；失败一次 → 变为 OPEN
    """

    def __init__(self, failure_threshold: int = 5, timeout: int = 60):
        self.failure_threshold = failure_threshold  # 失败次数阈值
        self.timeout = timeout                      # 熔断持续时间（秒）
        self._state = "CLOSED"                      # 当前状态
        self._failure_count = 0                     # 连续失败次数
        self._last_failure_time = 0                 # 最后一次失败时间

    def can_execute(self) -> bool:
        """判断是否可以执行请求"""
        if self._state == "CLOSED":
            return True
        if self._state == "OPEN":
            # 检查是否过了熔断时间
            if time.time() - self._last_failure_time > self.timeout:
                self._state = "HALF_OPEN"
                return True
            return False
        if self._state == "HALF_OPEN":
            return True
        return False

    def record_success(self):
        """记录成功"""
        self._failure_count = 0
        self._state = "CLOSED"

    def record_failure(self):
        """记录失败"""
        self._failure_count += 1
        self._last_failure_time = time.time()
        if self._state == "HALF_OPEN":
            self._state = "OPEN"
        elif self._failure_count >= self.failure_threshold:
            self._state = "OPEN"
            logger.warning(
                f"CircuitBreaker triggered: {self._failure_count} "
                f"consecutive failures"
            )

    @property
    def state(self) -> str:
        return self._state


# 全局熔断器注册表（按 Agent 类型分别熔断）
_circuit_breakers: Dict[str, CircuitBreaker] = {}


def _get_circuit_breaker(agent_type: str) -> CircuitBreaker:
    """获取指定 Agent 类型的熔断器"""
    if agent_type not in _circuit_breakers:
        _circuit_breakers[agent_type] = CircuitBreaker()
    return _circuit_breakers[agent_type]


def with_three_level_fallback(agent_type: str, max_retries: int = 3):
    """
    三级兜底装饰器。

    一级兜底：重试（Retry）
      - 最多重试 max_retries 次
      - 指数退避（1s, 2s, 4s...）
      - 仅对可重试的异常（超时、网络错误等）重试

    二级兜底：降级（Fallback）
      - 重试全部失败后，使用降级逻辑
      - 降级逻辑由被装饰函数的 fallback 参数提供

    三级兜底：熔断（Circuit Breaker）
      - 连续失败超过阈值后，临时禁用该 Agent
      - 防止级联故障，保护系统稳定性

    Args:
        agent_type: Agent 类型标识，用于熔断器隔离
        max_retries: 最大重试次数
    """
    def decorator(func: Callable):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            cb = _get_circuit_breaker(agent_type)

            # 三级兜底：熔断检查
            if not cb.can_execute():
                logger.warning(
                    f"Circuit breaker OPEN for {agent_type}, "
                    f"request rejected")
                # 尝试使用降级
                fallback_func = kwargs.get("fallback_func")
                if fallback_func:
                    return await fallback_func(*args, **kwargs)
                raise RuntimeError(
                    f"Service {agent_type} is temporarily unavailable "
                    f"(circuit breaker OPEN)")

            # 一级兜底：重试
            last_exception = None
            for attempt in range(max_retries):
                try:
                    result = await func(*args, **kwargs)
                    cb.record_success()
                    return result
                except Exception as e:
                    last_exception = e
                    if attempt < max_retries - 1:
                        wait_time = 2 ** attempt  # 指数退避：1s, 2s, 4s
                        logger.warning(
                            f"Attempt {attempt + 1}/{max_retries} "
                            f"failed for {agent_type}: {e}. "
                            f"Retrying in {wait_time}s...")
                        await asyncio.sleep(wait_time)
                    else:
                        logger.error(
                            f"All {max_retries} attempts failed "
                            f"for {agent_type}: {e}")

            # 所有重试都失败了
            cb.record_failure()

            # 二级兜底：降级
            fallback_func = kwargs.get("fallback_func")
            if fallback_func:
                logger.info(f"Using fallback for {agent_type}")
                try:
                    return await fallback_func(*args, **kwargs)
                except Exception as fe:
                    logger.error(f"Fallback also failed: {fe}")

            raise last_exception

        return wrapper
    return decorator


# ═══════════════════════════════════════════════════════════════
# Agent 图缓存
# ═══════════════════════════════════════════════════════════════

# 缓存已构建的图实例，避免重复构建
_graph_cache: Dict[str, Any] = {}


def _get_graph(agent_type: str):
    """获取指定类型的 Agent 图（带缓存）"""
    if agent_type not in _graph_cache:
        if agent_type == AgentType.QA.value:
            _graph_cache[agent_type] = build_qa_graph()
        elif agent_type == AgentType.EXAM.value:
            _graph_cache[agent_type] = build_exam_graph()
        elif agent_type == AgentType.RESUME.value:
            _graph_cache[agent_type] = build_resume_graph()
        elif agent_type == AgentType.INTERVIEW.value:
            _graph_cache[agent_type] = build_interview_graph()
        else:
            raise ValueError(f"Unknown agent type: {agent_type}")

    return _graph_cache[agent_type]


def get_graph(agent_type: str):
    """公开入口：获取缓存的 LangGraph 编译图（供 API 适配层使用）。"""
    return _get_graph(agent_type)


def _graph_config(thread_id: str, agent_type: str) -> Dict[str, Any]:
    """构造图调用配置：checkpoint 线程 + 可选的 Langfuse 追踪回调与元数据。"""
    cfg: Dict[str, Any] = {
        "configurable": {"thread_id": thread_id},
        "metadata": {"agent_type": agent_type, "agent_thread_id": thread_id},
        "run_name": f"{agent_type}_agent",
    }
    try:
        from app.core.observability import get_langfuse_callbacks
        callbacks = get_langfuse_callbacks()
        if callbacks:
            cfg["callbacks"] = callbacks
    except Exception:
        pass
    return cfg


def _a2a_remote_url(agent_type: str) -> Optional[str]:
    """读取 A2A_REMOTE_AGENTS 映射；未配置、关闭或解析失败时返回 None（走本地直调）。"""
    try:
        from app.config import get_settings

        settings = get_settings()
        if not settings.a2a_enabled:
            return None
        raw = (settings.a2a_remote_agents or "").strip()
        if not raw:
            return None
        mapping = json.loads(raw)
        if isinstance(mapping, dict):
            url = mapping.get(agent_type)
            if url:
                return str(url).rstrip("/")
    except Exception as exc:  # noqa: BLE001
        logger.warning("a2a.remote_config_invalid: %s", exc)
    return None


def exam_thread_id(exam_id: str, submission_id: str) -> str:
    """考核图线程 ID：与 run_exam_agent 保持一致。"""
    return f"exam_{exam_id}_{submission_id}"


async def resume_exam_review(
    exam_id: str,
    submission_id: str,
    decision: Dict[str, Any],
) -> Dict[str, Any]:
    """恢复在 human_review 处中断的考核图，继续 apply_review → publish_result。"""
    graph = _get_graph(AgentType.EXAM.value)
    return await graph.ainvoke(
        Command(update={"review_decision": decision}, resume=decision),
        config=_graph_config(
            exam_thread_id(exam_id, submission_id), AgentType.EXAM.value),
    )


async def get_graph_state(agent_type: str, thread_id: str):
    """读取 LangGraph checkpointer 中的状态快照（不存在时返回 None）。"""
    graph = _get_graph(agent_type)
    try:
        return await graph.aget_state({"configurable": {"thread_id": thread_id}})
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════
# 单 Agent 直达
# ═══════════════════════════════════════════════════════════════

@with_three_level_fallback(agent_type="qa")
async def run_qa_agent(
    query: str,
    user_id: str,
    tenant_id: str = "default",
    session_id: str = "default",
    enable_web_search: bool = False,
    knowledge_base_id: Optional[str] = None,
    **kwargs,
) -> Dict[str, Any]:
    """
    调用知识问答 Agent。

    Args:
        query: 用户问题
        user_id: 用户 ID
        tenant_id: 租户 ID
        session_id: 会话 ID
        enable_web_search: 是否允许联网搜索兜底
        knowledge_base_id: 知识库 ID（可选）

    Returns:
        包含 answer, sources, confidence, answer_mode 等字段的字典
    """
    graph = _get_graph(AgentType.QA.value)
    thread_id = f"qa_{user_id}_{session_id}"

    result = await graph.ainvoke(
        {
            "messages": [HumanMessage(content=query)],
            "user_id": user_id,
            "tenant_id": tenant_id,
            "session_id": session_id,
            "enable_web_search": enable_web_search,
            "knowledge_base_id": knowledge_base_id,
        },
        config=_graph_config(thread_id, AgentType.QA.value),
    )

    output = dict(result.get("structured_output") or {})
    output.setdefault("answer", result.get("answer", ""))
    output.setdefault("sources", result.get("sources", []))
    output.setdefault("confidence", result.get("confidence", 0))
    output.setdefault("answer_mode", result.get("answer_mode", ""))
    output.setdefault("query_type", result.get("query_type", "PRECISE"))
    output.setdefault("fallback_used", result.get("fallback_used", False))
    return output


@with_three_level_fallback(agent_type="exam")
async def run_exam_agent(
    exam_id: str,
    submission_id: str,
    user_id: str,
    tenant_id: str = "default",
    course_id: Optional[str] = None,
    exam_data: Optional[Dict] = None,
    **kwargs,
) -> Dict[str, Any]:
    """
    调用培训考核 Agent（触发预批改）。

    注意：这只是触发 AI 预批改，结果需要人工审核后才能发布。
    人工审核通过 interrupt 机制实现。

    Args:
        exam_id: 试卷 ID
        submission_id: 提交记录 ID
        user_id: 学员 ID
        tenant_id: 租户 ID
        course_id: 课程 ID（可选）

    Returns:
        包含预批改结果和审核状态的字典
    """
    graph = _get_graph(AgentType.EXAM.value)
    thread_id = f"exam_{exam_id}_{submission_id}"

    result = await graph.ainvoke(
        {
            "messages": [],
            "exam_id": exam_id,
            "submission_id": submission_id,
            "user_id": user_id,
            "tenant_id": tenant_id,
            "course_id": course_id,
            "exam_data": exam_data,
        },
        config=_graph_config(thread_id, AgentType.EXAM.value),
    )

    output = dict(result.get("structured_output") or {})
    output.setdefault("exam_id", exam_id)
    output.setdefault("submission_id", submission_id)
    output.setdefault("user_id", user_id)
    output.setdefault("tenant_id", tenant_id)
    output.setdefault("total_score", result.get("total_score", 0))
    output.setdefault("pass_status", result.get("pass_status", "pending"))
    output.setdefault("review_status", result.get("review_status", "pending"))
    output.setdefault("pre_review_summary", result.get("pre_review_summary", {}))
    output.setdefault("weak_points", result.get("weak_points", []))
    output.setdefault("objective_results", result.get("objective_results", []))
    output.setdefault("subjective_results", result.get("subjective_results", []))
    output.setdefault("practical_results", result.get("practical_results", []))
    output.setdefault("exam_data", result.get("exam_data") or exam_data or {})
    return output


@with_three_level_fallback(agent_type="resume")
async def run_resume_agent(
    resume_id: str,
    user_id: str,
    target_position: str,
    tenant_id: str = "default",
    resume_file_path: str = "",
    job_id: Optional[str] = None,
    resume_text: Optional[str] = None,
    scoring_mode: Optional[str] = None,
    **kwargs,
) -> Dict[str, Any]:
    """
    调用招聘初筛 Agent。

    Args:
        resume_id: 简历记录 ID
        user_id: 候选人 ID
        target_position: 应聘岗位
        tenant_id: 租户 ID
        resume_file_path: 简历文件路径
        job_id: 职位 ID（可选）
        scoring_mode: 六维评分模式 parallel / serial（默认取配置）

    Returns:
        包含综合评分、推荐结论、详细报告的字典
    """
    graph = _get_graph(AgentType.RESUME.value)

    state_input: Dict[str, Any] = {
        "messages": [],
        "resume_id": resume_id,
        "user_id": user_id,
        "tenant_id": tenant_id,
        "job_id": job_id,
        "target_position": target_position,
        "resume_file_path": resume_file_path,
        "resume_text": resume_text,
    }
    if scoring_mode:
        state_input["scoring_mode"] = scoring_mode

    result = await graph.ainvoke(
        state_input,
        config=_graph_config(f"resume_{resume_id}", AgentType.RESUME.value),
    )

    output = dict(result.get("structured_output") or {})
    output.setdefault("resume_id", resume_id)
    output.setdefault("user_id", user_id)
    output.setdefault("tenant_id", tenant_id)
    output.setdefault("target_position", target_position)
    output.setdefault("final_score", result.get("final_score", 0))
    output.setdefault("recommendation", result.get("recommendation", ""))
    output.setdefault("threshold_passed", result.get("threshold_passed", False))
    output.setdefault("structured_data", result.get("structured_data") or {})
    output.setdefault("dimension_scores", result.get("dimension_scores", []))
    output.setdefault("report", result.get("report") or {})
    output.setdefault("resume_text", result.get("resume_text", ""))
    return output


@with_three_level_fallback(agent_type="interview")
async def run_interview_agent(
    interview_id: str,
    candidate_id: str,
    candidate_name: str,
    position: str,
    message: str = "",
    tenant_id: str = "default",
    resume_data: Optional[Dict] = None,
    resume_score: float = 0.0,
    **kwargs,
) -> Dict[str, Any]:
    """
    调用 AI 初面 Agent（单轮对话）。

    Args:
        interview_id: 面试记录 ID
        candidate_id: 候选人 ID
        candidate_name: 候选人姓名
        position: 应聘岗位
        message: 当前轮用户消息（首轮可为空）
        tenant_id: 租户 ID
        resume_data: 简历数据（从初筛结果注入）
        resume_score: 简历初筛得分

    Returns:
        包含 AI 回复、当前阶段、评估结果的字典
    """
    graph = _get_graph(AgentType.INTERVIEW.value)
    thread_id = f"interview_{interview_id}"

    input_data = {
        "interview_id": interview_id,
        "candidate_id": candidate_id,
        "candidate_name": candidate_name,
        "tenant_id": tenant_id,
        "position": position,
    }
    # 仅在首轮注入简历上下文，避免后续轮次用 None 覆盖 checkpointer 中的状态
    if resume_data is not None:
        input_data["resume_data"] = resume_data
    if resume_score:
        input_data["resume_score"] = resume_score

    if message:
        input_data["messages"] = [HumanMessage(content=message)]
    else:
        input_data["messages"] = []

    result = await graph.ainvoke(
        input_data,
        config=_graph_config(thread_id, AgentType.INTERVIEW.value),
    )

    # 提取 AI 回复（最后一条 AI 消息）
    ai_reply = ""
    for msg in reversed(result.get("messages", [])):
        if isinstance(msg, AIMessage):
            ai_reply = msg.content if isinstance(msg.content, str) else str(msg.content)
            break

    return {
        "interview_id": interview_id,
        "candidate_id": candidate_id,
        "candidate_name": candidate_name,
        "tenant_id": tenant_id,
        "position": position,
        "reply": ai_reply,
        "current_stage": result.get("current_stage", ""),
        "stage_turn_count": result.get("stage_turn_count", 0),
        "total_turns": result.get("total_turn_count", 0),
        "max_turns": result.get("max_turns", 30),
        "interview_finished": result.get("interview_finished", False),
        "last_assessment": result.get("last_assessment"),
        "assessment_history": result.get("assessment_history", []),
        "current_question": result.get("current_question"),
        "questions_asked": result.get("questions_asked", []),
        "stage_progress": result.get("stage_progress", {}),
        "final_report": result.get("final_report"),
        "structured_output": result.get("structured_output"),
    }


# ═══════════════════════════════════════════════════════════════
# 统一单 Agent 入口
# ═══════════════════════════════════════════════════════════════

async def run_single_agent(
    agent_type: str,
    **kwargs,
) -> Dict[str, Any]:
    """
    统一的单 Agent 调用入口。

    根据 agent_type 路由到对应的 Agent 执行函数。

    Args:
        agent_type: Agent 类型（qa/exam/resume/interview）
        **kwargs: 传递给对应 Agent 的参数

    Returns:
        Agent 执行结果

    Raises:
        ValueError: 不支持的 agent_type
    """
    if agent_type == AgentType.QA.value:
        return await run_qa_agent(**kwargs)
    elif agent_type == AgentType.EXAM.value:
        return await run_exam_agent(**kwargs)
    elif agent_type == AgentType.RESUME.value:
        return await run_resume_agent(**kwargs)
    elif agent_type == AgentType.INTERVIEW.value:
        return await run_interview_agent(**kwargs)
    else:
        raise ValueError(f"Unsupported agent type: {agent_type}")


# ═══════════════════════════════════════════════════════════════
# Pipeline 串联
# ═══════════════════════════════════════════════════════════════

async def run_recruitment_pipeline(
    resume_id: str,
    candidate_id: str,
    candidate_name: str,
    target_position: str,
    tenant_id: str = "default",
    resume_file_path: str = "",
    threshold: float = 60.0,
    resume_text: Optional[str] = None,
    enable_interview: bool = True,
    **kwargs,
) -> Dict[str, Any]:
    """
    招聘全链路 Pipeline：简历初筛 → AI 初面。

    执行流程：
    1. 调用简历初筛 Agent
    2. 检查初筛结果：
       - 通过（>= threshold）→ 继续 AI 初面
       - 未通过（< threshold）→ 提前终止，返回初筛结果
    3. 将简历初筛结果注入到初面 Agent 的上下文中
    4. 触发 AI 初面首轮（开场 + 自我介绍）

    Args:
        resume_id: 简历记录 ID
        candidate_id: 候选人 ID
        candidate_name: 候选人姓名
        target_position: 应聘岗位
        tenant_id: 租户 ID
        resume_file_path: 简历文件路径
        threshold: 初筛通过阈值（默认 60 分）

    Returns:
        包含各阶段结果的字典：
        {
            "pipeline": "recruitment",
            "status": "completed" | "terminated_early",
            "resume_result": {...},
            "interview_result": {...},  // 仅初筛通过时有值
            "termination_reason": "...", // 仅提前终止时有值
        }
    """
    pipeline_result = {
        "pipeline": PipelineType.RECRUITMENT.value,
        "status": "running",
        "resume_result": None,
        "interview_result": None,
        "termination_reason": "",
    }

    # ── 阶段 1：简历初筛 ────────────────────────────────────
    logger.info(f"Recruitment pipeline: stage 1 (resume) started")
    try:
        resume_result = await run_resume_agent(
            resume_id=resume_id,
            user_id=candidate_id,
            target_position=target_position,
            tenant_id=tenant_id,
            resume_file_path=resume_file_path,
            resume_text=resume_text,
        )
        pipeline_result["resume_result"] = resume_result
    except Exception as e:
        logger.error(f"Recruitment pipeline: resume stage failed: {e}")
        pipeline_result["status"] = "failed"
        pipeline_result["termination_reason"] = f"简历初筛失败: {str(e)}"
        return pipeline_result

    # ── 阈值检查：未通过则提前终止 ─────────────────────────
    final_score = resume_result.get("final_score", 0)
    threshold_passed = resume_result.get("threshold_passed", False)

    if not threshold_passed or final_score < threshold:
        logger.info(
            f"Recruitment pipeline: terminated early "
            f"(score={final_score} < threshold={threshold})")
        pipeline_result["status"] = "terminated_early"
        pipeline_result["termination_reason"] = (
            f"简历初筛未通过，得分 {final_score} 低于阈值 {threshold}"
        )
        return pipeline_result

    # ── 阶段 2：AI 初面（首轮初始化）───────────────────────
    if not enable_interview:
        logger.info("Recruitment pipeline: interview disabled, stop after resume")
        pipeline_result["status"] = "completed"
        pipeline_result["termination_reason"] = "已关闭 AI 初面阶段，仅完成简历初筛"
        return pipeline_result

    logger.info(
        f"Recruitment pipeline: stage 2 (interview) started "
        f"(score={final_score} >= threshold={threshold})")

    # 把简历初筛的结构化结果完整注入初面 Agent，作为技术提问依据
    structured = resume_result.get("structured_data") or {}
    report = resume_result.get("report") or {}
    dimension_scores = resume_result.get("dimension_scores") or []
    resume_data = {
        "name": structured.get("name") or candidate_name,
        "target_position": target_position,
        "summary": structured.get("self_intro") or report.get("overall_comment", ""),
        "education": structured.get("education") or [],
        "work_experience": structured.get("work_experience") or [],
        "projects": structured.get("projects") or [],
        "skills_list": structured.get("skills_list") or [],
        "certificates": structured.get("certificates") or [],
        "dimension_scores": dimension_scores,
        "screening": {
            "final_score": final_score,
            "recommendation": resume_result.get("recommendation", ""),
            "threshold_passed": threshold_passed,
            "highlights": report.get("highlights") or [],
            "core_concerns": report.get("core_concerns") or [],
            "overall_comment": report.get("overall_comment", ""),
        },
    }

    interview_kwargs = {
        "interview_id": f"auto_{resume_id}",
        "candidate_id": candidate_id,
        "candidate_name": candidate_name,
        "position": target_position,
        "tenant_id": tenant_id,
        "resume_data": resume_data,
        "resume_score": final_score,
        "message": "",  # 首轮，触发初始化和开场
    }
    remote_url = _a2a_remote_url("interview")
    transport = "local"
    a2a_error = ""
    try:
        if remote_url:
            try:
                from app.a2a.client import extract_task_content, get_a2a_client

                a2a_metadata = json.loads(json.dumps(
                    {**interview_kwargs, "start": True},
                    ensure_ascii=False, default=str))
                task = await get_a2a_client().send_message(
                    remote_url, "", metadata=a2a_metadata)
                task_state = (task.get("status") or {}).get("state")
                if task_state != "completed":
                    detail = ""
                    for part in ((task.get("status") or {}).get("message") or {}).get("parts", []):
                        if isinstance(part, dict) and part.get("text"):
                            detail = str(part["text"])
                            break
                    raise RuntimeError(
                        f"A2A interview task state={task_state} {detail}".strip())
                content = extract_task_content(task)
                interview_result = content.get("data") or {
                    "reply": content.get("text", ""), "transport": "a2a"}
                transport = "a2a"
                logger.info(
                    "Recruitment pipeline: interview via A2A url=%s task=%s",
                    remote_url, task.get("id"))
            except Exception as remote_exc:  # noqa: BLE001
                a2a_error = str(remote_exc)
                logger.warning(
                    "Recruitment pipeline: A2A interview failed, fallback local: %s",
                    remote_exc)
        if transport != "a2a":
            interview_result = await run_interview_agent(**interview_kwargs)
            transport = "local_fallback" if a2a_error else "local"
        pipeline_result["interview_result"] = interview_result
        pipeline_result["interview_transport"] = transport
        if a2a_error:
            pipeline_result["interview_a2a_error"] = a2a_error
    except Exception as e:
        logger.error(f"Recruitment pipeline: interview stage failed: {e}")
        pipeline_result["status"] = "partial_success"
        pipeline_result["termination_reason"] = f"AI 初面启动失败: {str(e)}"
        pipeline_result["interview_transport"] = transport
        return pipeline_result

    pipeline_result["status"] = "completed"
    logger.info("Recruitment pipeline: completed")
    return pipeline_result


# ═══════════════════════════════════════════════════════════════
# 统一 Pipeline 入口
# ═══════════════════════════════════════════════════════════════

async def run_pipeline(
    pipeline_type: str,
    **kwargs,
) -> Dict[str, Any]:
    """
    统一的 Pipeline 调用入口。

    Args:
        pipeline_type: Pipeline 类型（目前仅支持 recruitment）
        **kwargs: 传递给对应 Pipeline 的参数

    Returns:
        Pipeline 执行结果

    Raises:
        ValueError: 不支持的 pipeline_type
    """
    if pipeline_type == PipelineType.RECRUITMENT.value:
        return await run_recruitment_pipeline(**kwargs)
    else:
        raise ValueError(f"Unsupported pipeline type: {pipeline_type}")


# ═══════════════════════════════════════════════════════════════
# 熔断器管理工具函数
# ═══════════════════════════════════════════════════════════════

def get_circuit_breaker_state(agent_type: str) -> Dict[str, Any]:
    """获取指定 Agent 的熔断器状态（用于监控）"""
    cb = _get_circuit_breaker(agent_type)
    return {
        "agent_type": agent_type,
        "state": cb.state,
        "failure_count": cb._failure_count,
        "failure_threshold": cb.failure_threshold,
        "timeout": cb.timeout,
    }


def reset_circuit_breaker(agent_type: str) -> None:
    """手动重置指定 Agent 的熔断器（用于运维）"""
    if agent_type in _circuit_breakers:
        del _circuit_breakers[agent_type]
        logger.info(f"Circuit breaker reset for {agent_type}")


# ═══════════════════════════════════════════════════════════════
# 模块自测
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=== Agent 编排层 ===")
    print()
    print("支持的 Agent 类型：")
    for at in AgentType:
        print(f"  - {at.value}")
    print()
    print("支持的 Pipeline 类型：")
    for pt in PipelineType:
        print(f"  - {pt.value}")
    print()
    print("三级兜底机制：")
    print("  1. 重试：最多 3 次，指数退避（1s/2s/4s）")
    print("  2. 降级：重试全部失败后使用 fallback 逻辑")
    print("  3. 熔断：连续失败 5 次后熔断 60 秒")
    print()
    print("使用示例：")
    print("  # 单 Agent 直达")
    print('  result = await run_single_agent("qa", query="报销流程", user_id="u001")')
    print()
    print("  # Pipeline 串联")
    print('  result = await run_pipeline("recruitment", resume_id="r001", ...)')

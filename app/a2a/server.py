# app/a2a/server.py
"""
A2A Server（方案 A：进程内协议门面）
====================================
在现有 FastAPI 进程内暴露标准 Agent-to-Agent 协议端点，
把请求映射到 orchestrator 的四个 Agent，无需拆分独立服务。

端点：
- GET  /a2a/agents                                   列出全部 Agent Card（自定义发现入口）
- GET  /a2a/{agent}/.well-known/agent-card.json      标准 Agent Card（兼容 agent.json）
- POST /a2a/{agent}                                  JSON-RPC 2.0

JSON-RPC 方法：
- message/send      发送消息，返回 Task；configuration.blocking=false 时异步执行返回 submitted
- message/stream    发送消息，以 SSE 返回 task / status-update / artifact-update 事件
- tasks/get         查询任务状态
- tasks/cancel      取消未结束的任务

任务状态：submitted → working → completed / failed / canceled / input-required
其中 exam Agent 在人工审核节点挂起，映射为 A2A 的 input-required；
客户端使用同一 taskId 追加一条带 metadata.review_decision 的消息即可恢复并完成。
"""

import asyncio
import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.a2a.cards import A2A_AGENT_IDS, get_agent_card, list_agent_cards
from app.config import get_settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/a2a", tags=["A2A 协议"])

# 进程内任务表（方案 A：单实例内存态；多实例部署时需替换为共享存储）
_TASKS: Dict[str, "TaskRecord"] = {}
_MAX_TASKS = 500
_TERMINAL_STATES = {"completed", "failed", "canceled"}


class JsonRpcError(Exception):
    """JSON-RPC 协议错误。"""

    def __init__(self, code: int, message: str, data: Any = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


class TaskRecord:
    """单个 A2A 任务的状态与产物。"""

    def __init__(self, task_id: str, context_id: str, agent: str):
        self.id = task_id
        self.context_id = context_id
        self.agent = agent
        self.state = "submitted"
        self.status_message: Optional[Dict[str, Any]] = None
        self.artifacts: List[Dict[str, Any]] = []
        self.history: List[Dict[str, Any]] = []
        self.pending: Dict[str, Any] = {}
        self.cancel_event = asyncio.Event()
        self.created_at = _now_iso()
        self.updated_at = self.created_at

    def status_dict(self) -> Dict[str, Any]:
        status: Dict[str, Any] = {"state": self.state, "timestamp": self.updated_at}
        if self.status_message:
            status["message"] = self.status_message
        return status

    def snapshot(self) -> Dict[str, Any]:
        return {
            "kind": "task",
            "id": self.id,
            "contextId": self.context_id,
            "status": self.status_dict(),
            "artifacts": list(self.artifacts),
            "history": list(self.history),
            "metadata": {"agent": self.agent},
        }


# ═══════════════════════════════════════════════════════════════
# 通用工具
# ═══════════════════════════════════════════════════════════════

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _json_safe(obj: Any) -> Any:
    """转成可 JSON 序列化的对象（datetime 等转字符串）。"""
    try:
        return json.loads(json.dumps(obj, ensure_ascii=False, default=str))
    except (TypeError, ValueError):
        return {"repr": str(obj)}


def _make_message(
    role: str,
    text: Optional[str] = None,
    context_id: Optional[str] = None,
    task_id: Optional[str] = None,
    data: Any = None,
    message_id: Optional[str] = None,
) -> Dict[str, Any]:
    parts: List[Dict[str, Any]] = []
    if text is not None:
        parts.append({"kind": "text", "text": text})
    if data is not None:
        parts.append({"kind": "data", "data": _json_safe(data)})
    if not parts:
        parts.append({"kind": "text", "text": ""})
    msg: Dict[str, Any] = {
        "kind": "message",
        "messageId": message_id or _new_id("msg"),
        "role": role,
        "parts": parts,
    }
    if context_id:
        msg["contextId"] = context_id
    if task_id:
        msg["taskId"] = task_id
    return msg


def _message_text(message: Dict[str, Any]) -> str:
    texts: List[str] = []
    for part in message.get("parts") or []:
        if isinstance(part, dict):
            if part.get("kind") == "text" or "text" in part:
                value = part.get("text")
                if value is not None:
                    texts.append(str(value))
    return "\n".join(texts)


def _extract_metadata(message: Dict[str, Any]) -> Dict[str, Any]:
    """合并 message.metadata 与 data part（便于结构化传参）。"""
    metadata: Dict[str, Any] = {}
    if isinstance(message.get("metadata"), dict):
        metadata.update(message["metadata"])
    for part in message.get("parts") or []:
        if isinstance(part, dict) and isinstance(part.get("data"), dict):
            for key, value in part["data"].items():
                metadata.setdefault(key, value)
    return metadata


def _normalize_message(
    message: Dict[str, Any],
    context_id: str,
    task_id: str,
) -> Dict[str, Any]:
    normalized = dict(message)
    normalized.setdefault("kind", "message")
    normalized.setdefault("messageId", _new_id("msg"))
    normalized.setdefault("role", "user")
    normalized["contextId"] = context_id
    normalized["taskId"] = task_id
    if not normalized.get("parts"):
        normalized["parts"] = [{"kind": "text", "text": ""}]
    return normalized


def _set_state(
    record: TaskRecord,
    state: str,
    text: Optional[str] = None,
) -> None:
    """更新任务状态；已取消的任务不被后续执行覆盖。"""
    if record.state == "canceled" and state != "canceled":
        return
    record.state = state
    record.updated_at = _now_iso()
    if text is not None:
        msg = _make_message(
            "agent", text, context_id=record.context_id, task_id=record.id)
        record.status_message = msg
        record.history.append(msg)


def _build_artifact(text: str, data: Any) -> Dict[str, Any]:
    parts: List[Dict[str, Any]] = [{"kind": "text", "text": text}]
    safe_data = _json_safe(data) if data is not None else None
    if safe_data is not None:
        parts.append({"kind": "data", "data": safe_data})
    return {
        "artifactId": _new_id("artifact"),
        "name": "result",
        "description": "Agent 执行结果（text 为摘要，data 为结构化结果）",
        "parts": parts,
    }


def _rpc_success(req_id: Any, result: Any) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _rpc_error(req_id: Any, code: int, message: str, data: Any = None) -> Dict[str, Any]:
    err: Dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def _prune_tasks() -> None:
    if len(_TASKS) < _MAX_TASKS:
        return
    finished = [
        (record, record.created_at)
        for record in _TASKS.values()
        if record.state in _TERMINAL_STATES
    ]
    finished.sort(key=lambda item: item[1])
    for record, _ in finished[: max(1, len(_TASKS) - _MAX_TASKS + 50)]:
        _TASKS.pop(record.id, None)


# ═══════════════════════════════════════════════════════════════
# 四个 Agent 的 A2A 适配
# ═══════════════════════════════════════════════════════════════

async def _run_qa(text: str, metadata: Dict[str, Any], record: TaskRecord):
    from app.orchestrator import run_qa_agent

    query = text.strip()
    if not query:
        raise ValueError("query 不能为空")
    result = await run_qa_agent(
        query=query,
        user_id=str(metadata.get("user_id") or "a2a_user"),
        tenant_id=str(metadata.get("tenant_id") or "tenant_default"),
        session_id=str(metadata.get("session_id") or record.context_id),
        enable_web_search=bool(metadata.get("enable_web_search", False)),
        knowledge_base_id=metadata.get("knowledge_base_id"),
    )
    answer = str(result.get("answer") or "")
    return "completed", answer, result


async def _run_resume(text: str, metadata: Dict[str, Any], record: TaskRecord):
    from app.orchestrator import run_resume_agent

    resume_text = str(metadata.get("resume_text") or text or "").strip()
    if not resume_text:
        raise ValueError("简历文本不能为空（放入消息 text 或 metadata.resume_text）")
    result = await run_resume_agent(
        resume_id=str(metadata.get("resume_id") or f"a2a_{record.id}"),
        user_id=str(metadata.get("user_id") or "a2a_candidate"),
        target_position=str(
            metadata.get("target_position") or metadata.get("position") or "通用岗位"),
        tenant_id=str(metadata.get("tenant_id") or "tenant_default"),
        resume_file_path="",
        resume_text=resume_text,
        job_id=metadata.get("job_id"),
        scoring_mode=metadata.get("scoring_mode"),
    )
    data = _json_safe(result)
    data.pop("resume_text", None)
    summary = (
        f"简历初筛完成：综合评分 {data.get('final_score', 0)}，"
        f"推荐结论 {data.get('recommendation', '')}，"
        f"是否通过阈值 {data.get('threshold_passed', False)}"
    )
    return "completed", summary, data


async def _run_interview(text: str, metadata: Dict[str, Any], record: TaskRecord):
    from app.orchestrator import run_interview_agent

    result = await run_interview_agent(
        interview_id=str(
            metadata.get("interview_id") or record.context_id or f"a2a_{record.id}"),
        candidate_id=str(metadata.get("candidate_id") or "a2a_candidate"),
        candidate_name=str(metadata.get("candidate_name") or "候选人"),
        position=str(
            metadata.get("position") or metadata.get("target_position") or "通用岗位"),
        message="" if metadata.get("start") else text,
        tenant_id=str(metadata.get("tenant_id") or "tenant_default"),
        resume_data=metadata.get("resume_data"),
        resume_score=float(metadata.get("resume_score", 0) or 0),
    )
    reply = str(result.get("reply") or "")
    return "completed", reply, result


async def _parse_exam_data(text: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
    exam_data = metadata.get("exam_data")
    if isinstance(exam_data, dict) and exam_data.get("questions"):
        return exam_data
    raw = (text or "").strip()
    if not raw:
        raise ValueError(
            "exam_data 不能为空（通过 metadata.exam_data 或文本 JSON 传入）")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"exam_data 解析失败：{exc}") from exc

    if isinstance(parsed, dict) and parsed.get("questions"):
        return parsed
    from app.langgraph_adapter import _build_exam_data
    if isinstance(parsed, dict) and isinstance(parsed.get("answers"), list):
        return _build_exam_data(
            str(parsed.get("exam_code") or metadata.get("exam_code") or "A2A_EXAM"),
            parsed["answers"],
        )
    if isinstance(parsed, list):
        return _build_exam_data(
            str(metadata.get("exam_code") or "A2A_EXAM"), parsed)
    raise ValueError("exam_data 需要包含 questions 或 answers 列表")


async def _run_exam(text: str, metadata: Dict[str, Any], record: TaskRecord):
    from app.orchestrator import (
        exam_thread_id,
        get_graph_state,
        run_exam_agent,
    )

    exam_data = await _parse_exam_data(text, metadata)
    exam_id = str(metadata.get("exam_id") or f"a2a_exam_{record.id}")
    submission_id = str(metadata.get("submission_id") or f"a2a_sub_{record.id}")
    user_id = str(metadata.get("user_id") or "a2a_user")
    tenant_id = str(metadata.get("tenant_id") or "tenant_default")

    result = await run_exam_agent(
        exam_id=exam_id,
        submission_id=submission_id,
        user_id=user_id,
        tenant_id=tenant_id,
        course_id=metadata.get("course_id"),
        exam_data=exam_data,
    )
    data = _json_safe(result)
    data.pop("exam_data", None)

    # 图在 human_review 之后设置了 interrupt_after → 有 next 节点说明正等待人工审核
    snapshot = await get_graph_state("exam", exam_thread_id(exam_id, submission_id))
    next_nodes = tuple(getattr(snapshot, "next", ()) or ())
    if next_nodes:
        record.pending = {
            "agent": "exam",
            "exam_id": exam_id,
            "submission_id": submission_id,
            "user_id": user_id,
            "tenant_id": tenant_id,
        }
        prompt = (
            "AI 预批改完成，等待人工审核（input-required）。"
            "请使用同一 taskId 追加一条消息，并在 metadata.review_decision 中提交决策，"
            "例如 {\"action\":\"approve\",\"reviewer_id\":\"hr_1\",\"comment\":\"ok\"}；"
            "action 可选 approve / modify / reject。"
        )
        return "input-required", prompt, data

    summary = (
        f"考核批改完成：总分 {data.get('total_score', 0)}，"
        f"审核状态 {data.get('review_status', '')}"
    )
    return "completed", summary, data


async def _resume_exam(
    record: TaskRecord,
    text: str,
    metadata: Dict[str, Any],
):
    from app.orchestrator import resume_exam_review

    pending = record.pending
    decision = metadata.get("review_decision") or metadata.get("decision")
    if isinstance(decision, str):
        try:
            decision = json.loads(decision)
        except json.JSONDecodeError:
            decision = {"action": decision.strip().lower() or "approve"}
    if not isinstance(decision, dict):
        raw = (text or "").strip()
        try:
            decision = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            action = raw.lower() if raw.lower() in ("approve", "modify", "reject") else "approve"
            decision = {"action": action}
        if not isinstance(decision, dict):
            decision = {}

    action = str(decision.get("action") or "approve").lower()
    if action not in ("approve", "modify", "reject"):
        raise ValueError(f"不支持的审核动作：{action}")
    normalized = {
        "action": action,
        "reviewer_id": str(
            decision.get("reviewer_id") or metadata.get("reviewer_id") or "a2a_reviewer"),
        "review_comment": str(
            decision.get("review_comment") or decision.get("comment") or ""),
        "modifications": decision.get("modifications") or [],
    }

    final_state = await resume_exam_review(
        pending["exam_id"], pending["submission_id"], normalized)
    data = _json_safe(dict(final_state or {}))
    keys = (
        "final_score", "final_results", "review_status", "pass_status", "published",
        "total_score", "objective_results", "subjective_results", "practical_results",
        "weak_points", "pre_review_summary",
    )
    result = {key: data.get(key) for key in keys if key in data}
    result["exam_id"] = pending["exam_id"]
    result["submission_id"] = pending["submission_id"]
    result["review_decision"] = normalized
    record.pending = {}
    summary = (
        f"人工审核完成：{result.get('review_status', normalized['action'])}，"
        f"最终得分 {result.get('final_score', data.get('total_score', 0))}"
    )
    return "completed", summary, result


# ═══════════════════════════════════════════════════════════════
# 任务执行
# ═══════════════════════════════════════════════════════════════

async def _execute(
    record: TaskRecord,
    message: Dict[str, Any],
    already_working: bool = False,
) -> None:
    if record.state == "canceled":
        return
    if not already_working:
        _set_state(record, "working", "正在处理请求...")
    text = _message_text(message)
    metadata = _extract_metadata(message)

    try:
        if record.pending.get("agent") == "exam":
            state, out_text, data = await _resume_exam(record, text, metadata)
        elif record.agent == "qa":
            state, out_text, data = await _run_qa(text, metadata, record)
        elif record.agent == "resume":
            state, out_text, data = await _run_resume(text, metadata, record)
        elif record.agent == "interview":
            state, out_text, data = await _run_interview(text, metadata, record)
        elif record.agent == "exam":
            state, out_text, data = await _run_exam(text, metadata, record)
        else:
            raise ValueError(f"不支持的 Agent：{record.agent}")
    except asyncio.CancelledError:
        _set_state(record, "canceled", "任务已取消")
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("a2a.task_failed id=%s agent=%s", record.id, record.agent)
        if record.state != "canceled":
            _set_state(record, "failed", f"执行失败：{exc}")
        return

    if record.cancel_event.is_set() or record.state == "canceled":
        _set_state(record, "canceled", "任务已取消")
        return

    record.artifacts = [_build_artifact(out_text, data)]
    _set_state(record, state, out_text)


async def _prepare_task(
    agent: str,
    params: Dict[str, Any],
) -> Tuple[TaskRecord, Dict[str, Any]]:
    """校验参数并创建新任务，或为 input-required 任务追加消息。"""
    if agent not in A2A_AGENT_IDS:
        raise JsonRpcError(-32602, f"Unknown agent: {agent}")
    message = params.get("message")
    if not isinstance(message, dict):
        raise JsonRpcError(-32602, "params.message is required")

    task_id = message.get("taskId") or params.get("taskId")
    if task_id:
        record = _TASKS.get(str(task_id))
        if record is None:
            raise JsonRpcError(-32001, f"Task not found: {task_id}")
        if record.agent != agent:
            raise JsonRpcError(-32602, f"Task {task_id} does not belong to agent {agent}")
        if record.state != "input-required":
            raise JsonRpcError(
                -32602,
                f"Task {task_id} is in state '{record.state}', only input-required can accept follow-up",
            )
        context_id = str(message.get("contextId") or record.context_id)
        record.history.append(
            _normalize_message(message, context_id, record.id))
        return record, message

    context_id = str(
        message.get("contextId") or params.get("contextId") or _new_id("ctx"))
    _prune_tasks()
    record = TaskRecord(_new_id("task"), context_id, agent)
    record.history.append(_normalize_message(message, context_id, record.id))
    _TASKS[record.id] = record
    return record, message


async def _message_send(agent: str, params: Dict[str, Any]) -> Dict[str, Any]:
    record, message = await _prepare_task(agent, params)
    config = params.get("configuration")
    blocking = True
    if isinstance(config, dict) and "blocking" in config:
        blocking = bool(config["blocking"])
    if blocking:
        await _execute(record, message)
        return record.snapshot()
    asyncio.create_task(_execute(record, message))
    return record.snapshot()


async def _dispatch(agent: str, method: str, params: Dict[str, Any]) -> Any:
    if method == "message/send":
        return await _message_send(agent, params)

    if method == "tasks/get":
        task_id = params.get("id")
        if not task_id:
            raise JsonRpcError(-32602, "params.id is required")
        record = _TASKS.get(str(task_id))
        if record is None:
            raise JsonRpcError(-32001, f"Task not found: {task_id}")
        return record.snapshot()

    if method == "tasks/cancel":
        task_id = params.get("id")
        if not task_id:
            raise JsonRpcError(-32602, "params.id is required")
        record = _TASKS.get(str(task_id))
        if record is None:
            raise JsonRpcError(-32001, f"Task not found: {task_id}")
        if record.state in _TERMINAL_STATES:
            raise JsonRpcError(-32002, f"Task cannot be canceled in state '{record.state}'")
        record.cancel_event.set()
        _set_state(record, "canceled", "任务已取消")
        return record.snapshot()

    raise JsonRpcError(-32601, f"Method not found: {method}")


# ═══════════════════════════════════════════════════════════════
# SSE 流式输出
# ═══════════════════════════════════════════════════════════════

def _sse(payload: Dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def _stream_events(record: TaskRecord, message: Dict[str, Any], req_id: Any):
    yield _sse(_rpc_success(req_id, record.snapshot()))

    _set_state(record, "working", "正在处理请求...")
    yield _sse(_rpc_success(req_id, {
        "kind": "status-update",
        "taskId": record.id,
        "contextId": record.context_id,
        "status": record.status_dict(),
        "final": False,
    }))

    await _execute(record, message, already_working=True)

    for artifact in record.artifacts:
        yield _sse(_rpc_success(req_id, {
            "kind": "artifact-update",
            "taskId": record.id,
            "contextId": record.context_id,
            "artifact": artifact,
            "append": False,
            "lastChunk": True,
        }))

    yield _sse(_rpc_success(req_id, {
        "kind": "status-update",
        "taskId": record.id,
        "contextId": record.context_id,
        "status": record.status_dict(),
        "final": True,
    }))


# ═══════════════════════════════════════════════════════════════
# 路由
# ═══════════════════════════════════════════════════════════════

def _disabled_response() -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content=_rpc_error(None, -32000, "A2A is disabled (A2A_ENABLED=false)"),
    )


def _check_auth(request: Request) -> Optional[JSONResponse]:
    token = (get_settings().a2a_auth_token or "").strip()
    if not token:
        return None
    auth = request.headers.get("authorization", "")
    provided = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    if not provided:
        provided = request.headers.get("x-a2a-token", "").strip()
    if provided != token:
        return JSONResponse(
            status_code=401,
            content=_rpc_error(None, -32000, "Unauthorized: invalid or missing A2A token"),
        )
    return None


@router.get("/agents", summary="列出全部 A2A Agent Card")
async def a2a_agents():
    settings = get_settings()
    if not settings.a2a_enabled:
        return _disabled_response()
    return {"agents": list_agent_cards(settings.a2a_public_base_url)}


@router.get("/{agent}/.well-known/agent-card.json", summary="获取 Agent Card")
@router.get("/{agent}/.well-known/agent.json", include_in_schema=False)
async def a2a_agent_card(agent: str):
    settings = get_settings()
    if not settings.a2a_enabled:
        return _disabled_response()
    if agent not in A2A_AGENT_IDS:
        return JSONResponse(
            status_code=404,
            content=_rpc_error(None, -32001, f"Unknown agent: {agent}"),
        )
    return JSONResponse(get_agent_card(agent, settings.a2a_public_base_url))


@router.post("/{agent}", summary="A2A JSON-RPC 端点")
@router.post("/{agent}/", include_in_schema=False)
async def a2a_rpc(agent: str, request: Request):
    settings = get_settings()
    if not settings.a2a_enabled:
        return _disabled_response()
    denied = _check_auth(request)
    if denied is not None:
        return denied

    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        return JSONResponse(_rpc_error(None, -32700, "Parse error"))

    if not isinstance(body, dict):
        return JSONResponse(_rpc_error(None, -32600, "Invalid Request: expect single JSON-RPC object"))

    req_id = body.get("id")
    method = body.get("method")
    params = body.get("params") or {}
    if body.get("jsonrpc") != "2.0" or not isinstance(method, str) or not isinstance(params, dict):
        return JSONResponse(_rpc_error(
            req_id, -32600, "Invalid Request: require jsonrpc='2.0', method, params"))

    try:
        if method == "message/stream":
            record, message = await _prepare_task(agent, params)
            return StreamingResponse(
                _stream_events(record, message, req_id),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )
        result = await _dispatch(agent, method, params)
        return JSONResponse(_rpc_success(req_id, result))
    except JsonRpcError as exc:
        return JSONResponse(_rpc_error(req_id, exc.code, exc.message, exc.data))
    except Exception as exc:  # noqa: BLE001
        logger.exception("a2a.rpc_failed agent=%s method=%s", agent, method)
        return JSONResponse(_rpc_error(req_id, -32603, f"Internal error: {exc}"))

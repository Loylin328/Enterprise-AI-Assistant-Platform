# app/a2a/client.py
"""
A2A Client
==========
按 A2A 协议调用远程（或本进程内）Agent：
- 先读取 Agent Card 获取能力，再通过 JSON-RPC 发送消息；
- 支持 message/send（同步/异步任务）、message/stream（SSE）、tasks/get、tasks/cancel；
- 超时或协议错误抛 A2AClientError，由调用方决定降级策略。

使用方式：
    client = get_a2a_client()
    card = await client.get_agent_card("http://127.0.0.1:8000/a2a/qa")
    task = await client.send_message("http://127.0.0.1:8000/a2a/qa", "报销流程是什么")
    print(extract_task_content(task))
"""

import json
import logging
import uuid
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx

from app.config import get_settings

logger = logging.getLogger(__name__)


class A2AClientError(RuntimeError):
    """A2A 调用失败（网络错误、HTTP 错误或 JSON-RPC error）。"""

    def __init__(self, message: str, code: Optional[int] = None, data: Any = None):
        super().__init__(message)
        self.code = code
        self.data = data


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def build_message(
    text: str = "",
    metadata: Optional[Dict[str, Any]] = None,
    data: Any = None,
    context_id: Optional[str] = None,
    task_id: Optional[str] = None,
    message_id: Optional[str] = None,
    role: str = "user",
) -> Dict[str, Any]:
    """构造 A2A Message（text part + 可选 data part / metadata）。"""
    parts: List[Dict[str, Any]] = []
    parts.append({"kind": "text", "text": text})
    if data is not None:
        parts.append({"kind": "data", "data": data})
    message: Dict[str, Any] = {
        "kind": "message",
        "messageId": message_id or _new_id("msg"),
        "role": role,
        "parts": parts,
    }
    if metadata:
        message["metadata"] = metadata
    if context_id:
        message["contextId"] = context_id
    if task_id:
        message["taskId"] = task_id
    return message


def extract_task_content(task: Dict[str, Any]) -> Dict[str, Any]:
    """从 Task 的 artifacts 中提取文本与结构化 data。"""
    texts: List[str] = []
    data: Any = None
    for artifact in task.get("artifacts") or []:
        for part in artifact.get("parts") or []:
            if not isinstance(part, dict):
                continue
            if part.get("kind") == "text" or "text" in part:
                if part.get("text") is not None:
                    texts.append(str(part["text"]))
            elif part.get("kind") == "data" and part.get("data") is not None:
                data = part["data"]
    return {"text": "\n".join(texts), "data": data}


class A2AClient:
    """A2A 协议客户端。"""

    def __init__(self, timeout: Optional[float] = None, token: Optional[str] = None):
        settings = get_settings()
        self.timeout = float(timeout or settings.a2a_timeout_seconds or 120.0)
        self.token = token if token is not None else (settings.a2a_auth_token or "")
        self._rpc_id = 0

    # ── 内部工具 ────────────────────────────────────────

    def _headers(self) -> Dict[str, str]:
        if self.token:
            return {"Authorization": f"Bearer {self.token}"}
        return {}

    def _next_id(self) -> int:
        self._rpc_id += 1
        return self._rpc_id

    @staticmethod
    def _base(url: str) -> str:
        return (url or "").rstrip("/")

    async def _post_rpc(
        self,
        agent_url: str,
        method: str,
        params: Dict[str, Any],
        timeout: Optional[float] = None,
    ) -> Any:
        payload = {"jsonrpc": "2.0", "id": self._next_id(), "method": method, "params": params}
        url = self._base(agent_url)
        try:
            async with httpx.AsyncClient(
                timeout=float(timeout or self.timeout),
                trust_env=False,
                headers=self._headers(),
            ) as client:
                response = await client.post(url, json=payload)
        except httpx.HTTPError as exc:
            raise A2AClientError(f"A2A request failed: {exc}") from exc

        if response.status_code == 401:
            raise A2AClientError("A2A unauthorized: check A2A_AUTH_TOKEN", code=401)
        if response.status_code >= 400:
            raise A2AClientError(
                f"A2A HTTP {response.status_code}: {response.text[:300]}",
                code=response.status_code,
            )
        try:
            body = response.json()
        except ValueError as exc:
            raise A2AClientError(f"A2A invalid JSON response: {response.text[:200]}") from exc
        if isinstance(body, dict) and body.get("error"):
            error = body["error"]
            raise A2AClientError(
                str(error.get("message") or "A2A RPC error"),
                code=error.get("code"),
                data=error.get("data"),
            )
        return body.get("result") if isinstance(body, dict) else body

    # ── 公开接口 ────────────────────────────────────────

    async def get_agent_card(self, agent_url: str, timeout: Optional[float] = None) -> Dict[str, Any]:
        """读取 Agent Card（GET {agent_url}/.well-known/agent-card.json）。"""
        url = f"{self._base(agent_url)}/.well-known/agent-card.json"
        try:
            async with httpx.AsyncClient(
                timeout=float(timeout or self.timeout),
                trust_env=False,
                headers=self._headers(),
            ) as client:
                response = await client.get(url)
                response.raise_for_status()
                return response.json()
        except httpx.HTTPError as exc:
            raise A2AClientError(f"Get agent card failed: {exc}") from exc

    async def send_message(
        self,
        agent_url: str,
        text: str = "",
        *,
        context_id: Optional[str] = None,
        task_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        data: Any = None,
        blocking: bool = True,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """发送消息并返回 Task。blocking=False 时立即返回 submitted 状态任务。"""
        message = build_message(
            text=text,
            metadata=metadata,
            data=data,
            context_id=context_id,
            task_id=task_id,
        )
        params: Dict[str, Any] = {
            "message": message,
            "configuration": {"blocking": blocking, "acceptedOutputModes": ["text/plain", "application/json"]},
        }
        return await self._post_rpc(agent_url, "message/send", params, timeout=timeout)

    async def get_task(
        self,
        agent_url: str,
        task_id: str,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        return await self._post_rpc(agent_url, "tasks/get", {"id": task_id}, timeout=timeout)

    async def cancel_task(
        self,
        agent_url: str,
        task_id: str,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        return await self._post_rpc(agent_url, "tasks/cancel", {"id": task_id}, timeout=timeout)

    async def stream_message(
        self,
        agent_url: str,
        text: str = "",
        *,
        context_id: Optional[str] = None,
        task_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        data: Any = None,
        timeout: Optional[float] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """以 SSE 方式发送消息，逐条产出 result（task / status-update / artifact-update）。"""
        message = build_message(
            text=text, metadata=metadata, data=data,
            context_id=context_id, task_id=task_id,
        )
        payload = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": "message/stream",
            "params": {"message": message},
        }
        url = self._base(agent_url)
        try:
            async with httpx.AsyncClient(
                timeout=float(timeout or self.timeout),
                trust_env=False,
                headers=self._headers(),
            ) as client:
                async with client.stream("POST", url, json=payload) as response:
                    if response.status_code >= 400:
                        text_body = (await response.aread()).decode("utf-8", errors="ignore")
                        raise A2AClientError(
                            f"A2A stream HTTP {response.status_code}: {text_body[:300]}",
                            code=response.status_code,
                        )
                    async for line in response.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if not raw:
                            continue
                        try:
                            body = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(body, dict) and body.get("error"):
                            error = body["error"]
                            raise A2AClientError(
                                str(error.get("message") or "A2A stream error"),
                                code=error.get("code"),
                            )
                        if isinstance(body, dict) and "result" in body:
                            yield body["result"]
        except httpx.HTTPError as exc:
            raise A2AClientError(f"A2A stream failed: {exc}") from exc

    async def wait_task(
        self,
        agent_url: str,
        task_id: str,
        *,
        interval: float = 0.5,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """轮询 tasks/get 直到任务进入终态（completed / failed / canceled / input-required）。"""
        import asyncio

        deadline = asyncio.get_running_loop().time() + float(timeout or self.timeout)
        while True:
            task = await self.get_task(agent_url, task_id)
            state = (task.get("status") or {}).get("state")
            if state in ("completed", "failed", "canceled", "input-required"):
                return task
            if asyncio.get_running_loop().time() >= deadline:
                raise A2AClientError(f"Wait A2A task timeout: {task_id}")
            await asyncio.sleep(interval)


_client: Optional[A2AClient] = None


def get_a2a_client() -> A2AClient:
    """获取进程内复用的 A2A Client。"""
    global _client
    if _client is None:
        _client = A2AClient()
    return _client

# app/core/mcp_client.py
"""
MCP Client —— 通过 MCP 协议（stdio）调用本地工具服务
=====================================================
职责：
- 以子进程（stdio）方式拉起 `app/mcp_server/` 下的 MCP Server；
- 维护 ClientSession 生命周期，提供 list_tools / call_tool 统一接口；
- 调用超时、SDK 缺失、Server 启动失败时返回 None，由调用方走业务降级，
  不向上抛异常、不阻塞主流程。

使用方式：
    client = get_mcp_client()
    await client.start()          # 应用启动时调用一次（main.py lifespan）
    tools = await client.list_tools("web_search")
    results = await client.call_tool("web_search", "web_search", {"query": "..."})
    await client.close()          # 应用关闭时调用
"""

import asyncio
import json
import logging
import os
import sys
from contextlib import AsyncExitStack
from typing import Any, Dict, List, Optional

from app.config import get_settings, get_project_root

logger = logging.getLogger(__name__)

# Server 名称 → 启动模块
MCP_SERVERS: Dict[str, str] = {
    "web_search": "app.mcp_server.web_search_server",
    "knowledge_base": "app.mcp_server.knowledge_base_server",
}


class _Connection:
    """单个 MCP Server 的连接（stdio 子进程 + ClientSession）。"""

    def __init__(self, name: str, module: str):
        self.name = name
        self.module = module
        self._stack: Optional[AsyncExitStack] = None
        self._session: Any = None
        self.tools: List[str] = []

    @property
    def ready(self) -> bool:
        return self._session is not None

    async def open(self) -> None:
        # 延迟导入：未安装 mcp SDK 时不影响应用启动
        from mcp import ClientSession
        from mcp.client.stdio import stdio_client, StdioServerParameters

        root = get_project_root()
        env = dict(os.environ)
        env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
        env.setdefault("PYTHONIOENCODING", "utf-8")

        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", self.module],
            cwd=root,
            env=env,
        )

        stack = AsyncExitStack()
        try:
            read_stream, write_stream = await stack.enter_async_context(
                stdio_client(params)
            )
            session = await stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )
            await session.initialize()
            tools_resp = await session.list_tools()
            self.tools = [t.name for t in (tools_resp.tools or [])]
        except Exception:
            try:
                await stack.aclose()
            except Exception:
                pass
            raise

        self._stack = stack
        self._session = session

    async def close(self) -> None:
        self._session = None
        stack, self._stack = self._stack, None
        if stack is not None:
            try:
                await stack.aclose()
            except Exception as e:  # anyio 取消作用域等退出异常不应影响关停
                logger.warning("mcp.close_warning server=%s error=%s", self.name, e)


class MCPClient:
    """MCP 客户端管理器（进程内单例）。"""

    def __init__(self) -> None:
        self._connections: Dict[str, _Connection] = {}
        self._lock = asyncio.Lock()
        self._started = False
        self._failed: Dict[str, str] = {}

    # ── 生命周期 ────────────────────────────────────────

    @staticmethod
    def enabled() -> bool:
        return bool(get_settings().mcp_enabled)

    @staticmethod
    def required_servers() -> List[str]:
        """按当前配置决定需要拉起的 MCP Server。

        web_search：QA 低置信度 / 通用问题联网兜底；
        knowledge_base：仅当 QA_RETRIEVAL_BACKEND=mcp 时启用。
        """
        servers = ["web_search"]
        if get_settings().qa_retrieval_backend.lower() == "mcp":
            servers.append("knowledge_base")
        return servers

    async def start(self) -> None:
        """拉起所需 MCP Server；幂等，单个 Server 失败不阻塞其他。"""
        if not self.enabled():
            logger.info("mcp.disabled")
            return
        async with self._lock:
            if self._started:
                return
            for name in self.required_servers():
                await self._connect(name)
            self._started = True

    async def _connect(self, name: str) -> None:
        existing = self._connections.get(name)
        if existing and existing.ready:
            return
        module = MCP_SERVERS.get(name)
        if not module:
            logger.warning("mcp.unknown_server server=%s", name)
            return
        conn = _Connection(name, module)
        try:
            await conn.open()
            self._connections[name] = conn
            self._failed.pop(name, None)
            logger.info(
                "mcp.connected server=%s tools=%s", name, ",".join(conn.tools)
            )
        except Exception as e:
            self._failed[name] = str(e)
            logger.warning("mcp.connect_failed server=%s error=%s", name, e)

    async def close(self) -> None:
        async with self._lock:
            # 连接按建立顺序嵌套在同一任务的 cancel scope 中，需逆序关闭
            for conn in reversed(list(self._connections.values())):
                await conn.close()
            self._connections.clear()
            self._started = False
            logger.info("mcp.closed")

    # ── 调用接口 ────────────────────────────────────────

    def is_available(self, server: str) -> bool:
        conn = self._connections.get(server)
        return bool(conn and conn.ready)

    def available_servers(self) -> List[str]:
        return [name for name, c in self._connections.items() if c.ready]

    async def list_tools(self, server: str) -> List[str]:
        if not self.enabled():
            return []
        if not self._started:
            await self.start()
        conn = self._connections.get(server)
        return list(conn.tools) if conn and conn.ready else []

    async def call_tool(
        self,
        server: str,
        tool: str,
        arguments: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> Optional[Any]:
        """调用 MCP 工具。

        返回解析后的结果（list/dict/str）；Server 不可用、超时、
        工具报错或返回非标准内容时返回 None，由业务层降级处理。
        """
        if not self.enabled():
            return None

        if not self._started:
            await self.start()

        conn = self._connections.get(server)
        if conn is None or not conn.ready:
            logger.warning(
                "mcp.server_unavailable server=%s reason=%s",
                server,
                self._failed.get(server, "not connected"),
            )
            return None

        settings = get_settings()
        call_timeout = timeout or settings.mcp_timeout_seconds
        try:
            result = await asyncio.wait_for(
                conn._session.call_tool(tool, arguments or {}),
                timeout=call_timeout,
            )
        except asyncio.TimeoutError:
            logger.warning(
                "mcp.call_timeout server=%s tool=%s timeout=%ss",
                server, tool, call_timeout,
            )
            return None
        except Exception as e:
            logger.warning(
                "mcp.call_failed server=%s tool=%s error=%s", server, tool, e
            )
            return None

        if getattr(result, "is_error", False):
            logger.warning(
                "mcp.tool_error server=%s tool=%s content=%s",
                server, tool, _extract_text(result)[:200],
            )
            return None

        decoded = _decode_result(result)
        if decoded is None:
            logger.warning(
                "mcp.decode_failed server=%s tool=%s", server, tool
            )
        return decoded


def _extract_text(result: Any) -> str:
    texts: List[str] = []
    for item in getattr(result, "content", None) or []:
        text = getattr(item, "text", None)
        if text is not None:
            texts.append(text)
    return "\n".join(texts)


def _decode_result(result: Any) -> Optional[Any]:
    """将 CallToolResult 解码为 Python 对象。

    - 优先使用 structured_content；
    - 其次逐个解析文本块中的 JSON：单个文本块返回解析结果，
      多个文本块（MCP Server 对 list 返回值的逐项序列化）返回列表；
    - 非 JSON 文本则原样返回。
    """
    structured = getattr(result, "structured_content", None)
    if structured is None:
        structured = getattr(result, "structuredContent", None)
    if structured is not None:
        # 部分 SDK 会把 list 返回值包装为 {"result": [...]}
        if isinstance(structured, dict) and set(structured.keys()) == {"result"}:
            return structured["result"]
        return structured

    blocks = [
        getattr(item, "text", None)
        for item in (getattr(result, "content", None) or [])
    ]
    texts = [t.strip() for t in blocks if isinstance(t, str) and t.strip()]
    if not texts:
        # 工具成功执行但没有返回内容（如空列表结果）
        return []

    parsed = []
    all_json = True
    for text in texts:
        try:
            parsed.append(json.loads(text))
        except (ValueError, TypeError):
            parsed.append(text)
            all_json = False

    if len(parsed) == 1:
        return parsed[0]
    # 多个文本块：全部为 JSON 时返回对象列表；否则视为多行文本列表
    if all_json:
        return parsed
    return texts


_client: Optional[MCPClient] = None


def get_mcp_client() -> MCPClient:
    """获取全局唯一 MCP 客户端。"""
    global _client
    if _client is None:
        _client = MCPClient()
    return _client

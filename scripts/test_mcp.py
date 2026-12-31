"""MCP 接入验证脚本

验证内容：
1. MCP Client 通过 stdio 拉起 web_search MCP Server，并列出其工具；
2. 通过 MCP 协议调用本地工具（search_suggestions）得到结构化结果；
3. QA 的 web_search_fallback_node 在启用联网时经 MCP 调用 web_search：
   搜索成功返回结果列表；网络不可达/超时时返回空并标记 fallback_used（降级直答）；
4. 调用未启动的 MCP Server 返回 None（不抛异常，交给业务降级）。

用法：python scripts/test_mcp.py
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


async def main() -> int:
    from app.core.mcp_client import get_mcp_client
    from app.agents.qa.nodes import web_search_fallback_node

    client = get_mcp_client()
    passed = 0
    total = 0

    def check(name: str, ok: bool, detail: str = ""):
        nonlocal passed, total
        total += 1
        passed += 1 if ok else 0
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))

    await client.start()

    servers = client.available_servers()
    check("MCP Client 启动并连接 web_search", "web_search" in servers, f"servers={servers}")

    tools = await client.list_tools("web_search")
    check(
        "MCP list_tools 返回工具清单",
        {"web_search", "fetch_webpage", "search_suggestions"} <= set(tools),
        f"tools={tools}",
    )

    suggestions = await client.call_tool(
        "web_search", "search_suggestions", {"query": "LangGraph"}
    )
    check(
        "MCP call_tool 调用工具并解析结果",
        isinstance(suggestions, list) and len(suggestions) > 0,
        f"count={len(suggestions) if isinstance(suggestions, list) else suggestions}",
    )

    missing = await client.call_tool("knowledge_base", "knowledge_search", {"query": "x"})
    check("未连接的 MCP Server 调用返回 None（可降级）", missing is None, f"result={missing}")

    off = await web_search_fallback_node({"query": "LangGraph", "enable_web_search": False})
    check("未开启联网时 QA 节点不调用 MCP", off.get("web_search_results") == [])

    on = await web_search_fallback_node({"query": "LangGraph", "enable_web_search": True})
    results = on.get("web_search_results") or []
    ok = bool(results) or on.get("fallback_used") is True
    mode = f"results={len(results)}" if results else "fallback_used=True（搜索不可达，已降级）"
    check("开启联网时 QA 节点经 MCP 搜索或降级", ok, mode)

    await client.close()
    print(f"\n== MCP 验证: {passed}/{total} 通过 ==")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

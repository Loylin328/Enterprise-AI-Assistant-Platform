# app/agents/qa/graph.py
"""
知识问答 Agent 图构建
====================
使用 LangGraph StateGraph 构建 QA Agent 的完整状态图。

图拓扑结构：
    START
    → query_classify
        ├─ GENERAL ────────────────────────────────→ generate_general → END
        ├─ GENERAL_WEB → web_search → generate_general → END
        ├─ PRECISE ──┐
        ├─ VAGUE ────┤
        └─ BROAD ────┴─→ hybrid_search → rerank ──┬─ high → generate_answer → END
                                                  └─ low  → web_search → generate_direct → END

关键特性：
- 支持流式输出（streaming=True 的 LLM）
- 多路径条件路由（query_type / confidence）
- 三级兜底：知识库 → 联网搜索 → LLM 直答
- MemorySaver 支持多轮对话记忆
"""

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from app.agents.qa.state import QAState
from app.agents.qa.nodes import (
    query_classify_node,
    hyde_generate_node,
    multi_query_rewrite_node,
    hybrid_search_node,
    rerank_node,
    generate_answer_node,
    web_search_fallback_node,
    generate_direct_node,
    generate_general_node,
)


# ──────────────────────────────────────────────────────────────
# 路由函数
# ──────────────────────────────────────────────────────────────

def _route_by_query_type(state: QAState) -> str:
    """
    classify_query 之后的路由：
    根据 query_type 和 enable_web_search 分流。

    返回值：
    - GENERAL：直接回答（无联网）
    - GENERAL_WEB：先联网再回答
    - PRECISE：直接检索
    - VAGUE：先 HyDE 再检索
    - BROAD：先 Multi-Query 再检索
    """
    qt = state.get("query_type", "PRECISE").upper()

    if qt == "GENERAL":
        if state.get("enable_web_search", False):
            return "GENERAL_WEB"
        return "GENERAL"

    return qt


def _route_by_confidence(state: QAState) -> str:
    """
    rerank 之后的路由：根据置信度和联网开关分流。

    返回值：
    - high：高置信度 → RAG 高质量回答
    - low_web：低置信度 + 允许联网 → 先联网再回答
    - low_direct：低置信度 + 不允许联网 → 直接 LLM 兜底
    """
    if state.get("is_high_confidence", False):
        return "high"

    if state.get("enable_web_search", False):
        return "low_web"

    return "low_direct"


def _route_after_web_search(state: QAState) -> str:
    """
    web_search 节点被两条路径共用，走完搜索后需要区分去向：
    - 来自 GENERAL_WEB 路径 → generate_general
    - 来自低置信度路径 → generate_direct
    """
    if state.get("query_type", "").upper() == "GENERAL":
        return "generate_general"
    return "generate_direct"


# ──────────────────────────────────────────────────────────────
# 图构建函数
# ──────────────────────────────────────────────────────────────

def build_qa_graph():
    """
    构建并编译 QA Agent 的 LangGraph 状态图。

    Returns:
        CompiledGraph：编译后的图，可直接调用 .ainvoke() / .astream()

    使用示例：
        graph = build_qa_graph()
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content="报销流程是什么")],
             "user_id": "u001",
             "tenant_id": "tenant_default",
             "session_id": "sess-001",
             "enable_web_search": False},
            config={"configurable": {"thread_id": "u001-sess-001"}}
        )
    """
    builder = StateGraph(QAState)

    # ── 注册节点 ──────────────────────────────────────────────
    # ① Query 分类节点
    builder.add_node("query_classify", query_classify_node)
    # ② HyDE 假设文档生成（VAGUE 分支）
    builder.add_node("hyde_generate", hyde_generate_node)
    # ③ Multi-Query 改写（BROAD 分支）
    builder.add_node("multi_query_rewrite", multi_query_rewrite_node)
    # ④ 混合检索（知识库召回）
    builder.add_node("hybrid_search", hybrid_search_node)
    # ⑤ 精排（Reranker 重排）
    builder.add_node("rerank", rerank_node)
    # ⑥ RAG 回答生成（高置信度）
    builder.add_node("generate_answer", generate_answer_node)
    # ⑦ 联网搜索兜底
    builder.add_node("web_search_fallback", web_search_fallback_node)
    # ⑧ LLM 直答（低置信度兜底）
    builder.add_node("generate_direct", generate_direct_node)
    # ⑨ 通用问题直答（GENERAL 分支）
    builder.add_node("generate_general", generate_general_node)

    # ── 入口固定边 ────────────────────────────────────────────
    builder.add_edge(START, "query_classify")

    # ── 条件边①：Query 类型路由 ──────────────────────────────
    builder.add_conditional_edges(
        "query_classify",
        _route_by_query_type,
        {
            "GENERAL":     "generate_general",     # 通用问题 → 直答
            "GENERAL_WEB": "web_search_fallback",  # 通用问题 + 联网 → 先搜
            "PRECISE":     "hybrid_search",        # 精确问题 → 直接检索
            "VAGUE":       "hyde_generate",        # 模糊问题 → HyDE
            "BROAD":       "multi_query_rewrite",  # 宽泛问题 → Multi-Query
        },
    )

    # VAGUE / BROAD 预处理完成后汇入 hybrid_search
    builder.add_edge("hyde_generate", "hybrid_search")
    builder.add_edge("multi_query_rewrite", "hybrid_search")

    # 检索 → 精排
    builder.add_edge("hybrid_search", "rerank")

    # ── 条件边②：置信度路由 ──────────────────────────────────
    builder.add_conditional_edges(
        "rerank",
        _route_by_confidence,
        {
            "high":       "generate_answer",       # 高置信度 → RAG 回答
            "low_web":    "web_search_fallback",   # 低置信度 + 联网 → 先搜
            "low_direct": "generate_direct",       # 低置信度 → 直答兜底
        },
    )

    # ── 条件边③：web_search 出口路由 ─────────────────────────
    builder.add_conditional_edges(
        "web_search_fallback",
        _route_after_web_search,
        {
            "generate_general": "generate_general",  # GENERAL 路径
            "generate_direct":  "generate_direct",   # 低置信度路径
        },
    )

    # ── 收尾：各生成节点 → END ───────────────────────────────
    builder.add_edge("generate_answer", END)
    builder.add_edge("generate_general", END)
    builder.add_edge("generate_direct", END)

    # ── 编译（绑定 MemorySaver 实现多轮记忆）────────────────
    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)


# ──────────────────────────────────────────────────────────────
# 模块自测
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    graph = build_qa_graph()
    print("✅ QA Agent 图编译成功")
    print(f"节点列表：{list(graph.nodes.keys())}")
    print(f"边数量：{len(list(graph.get_graph().edges))}")

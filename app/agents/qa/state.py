# app/agents/qa/state.py
"""
知识问答 Agent 状态定义
======================
定义 QA Agent 在 LangGraph 图中流转的完整状态数据结构。
所有节点通过读写此 State 进行数据传递。

状态字段说明：
- query: 用户原始问题
- query_type: 问题类型分类结果（PRECISE/VAGUE/BROAD/GENERAL）
- hyde_doc: HyDE 生成的假设文档（VAGUE 分支使用）
- multi_queries: Multi-Query 改写后的子问题列表（BROAD 分支使用）
- search_results: 混合检索结果（知识库召回的文档列表）
- reranked_docs: 精排后的文档列表（BGE-Reranker 重排结果）
- answer: 最终生成的回答文本
- confidence: 检索置信度（Top-1 文档的精排分数）
- fallback_used: 是否触发了降级兜底（如联网搜索失败、LLM 直答）
"""

from typing import Annotated, Optional, List, Dict
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class QAState(TypedDict):
    """
    知识问答 Agent 完整状态定义。

    数据流路径：
        query_classify → [PRECISE/VAGUE/BROAD/GENERAL]
        → hybrid_search → rerank → confidence_check
        → [high_confidence→generate_answer | low_confidence→web_search_fallback→generate_answer]
    """

    # ── ① 消息历史（LangGraph 核心，add_messages reducer）────────
    # 节点每次返回 messages 时自动追加，不覆盖历史
    messages: Annotated[List[BaseMessage], add_messages]

    # ── ② 请求上下文（外部注入，节点只读）─────────────────────
    user_id: str                 # 用户 ID
    tenant_id: str               # 租户 ID（Milvus / DB 多租户隔离）
    session_id: str              # 会话 ID（用于构造 thread_id）
    knowledge_base_id: Optional[str]  # 知识库 ID，限制检索范围；None = 全库检索

    # ── ③ Query 处理中间结果 ───────────────────────────────────
    query: str                   # 用户原始问题，全程不变
    query_type: str              # 问题类型：PRECISE / VAGUE / BROAD / GENERAL
    hyde_doc: Optional[str]      # VAGUE 分支：HyDE 生成的假设文档文本
    multi_queries: List[str]     # BROAD 分支：Multi-Query 改写后的子 Query 列表

    # ── ④ 检索与精排结果 ──────────────────────────────────────
    search_results: List[Dict]   # 混合检索召回结果（原始候选集）
    reranked_docs: List[Dict]    # BGE-Reranker 精排后的 Top-K 文档
    confidence: float            # 精排置信度 [0, 1]，取 Top-1 分数
    is_high_confidence: bool     # confidence >= 阈值（默认 0.7）

    # ── ⑤ 生成结果 & 控制标记 ─────────────────────────────────
    answer: str                  # 最终回答文本
    answer_mode: str             # 回答模式：rag / llm_direct / web_augmented / general
    sources: List[str]           # 来源标注列表
    web_search_results: List[Dict]  # 联网搜索结果（低置信度兜底时填充）
    fallback_used: bool          # 是否触发了降级处理
    enable_web_search: bool      # 是否允许联网搜索兜底

    # ── ⑥ 结构化输出（供编排层读取）───────────────────────────
    structured_output: Optional[Dict]

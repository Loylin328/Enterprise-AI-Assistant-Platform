# app/agents/qa/nodes.py
"""
知识问答 Agent 节点实现
======================
实现 QA Agent 图中所有节点的业务逻辑。

节点列表：
1. query_classify_node - Query 类型分类
2. hyde_generate_node - HyDE 假设文档生成（VAGUE 分支）
3. multi_query_rewrite_node - Multi-Query 改写（BROAD 分支）
4. hybrid_search_node - 混合检索（知识库检索）
5. rerank_node - 精排（BGE-Reranker 重排）
6. confidence_check_node - 置信度检查（路由用，实际在 graph 中通过条件边实现）
7. generate_answer_node - RAG 回答生成（高置信度）
8. web_search_fallback_node - 联网搜索兜底
9. generate_direct_node - LLM 直答（低置信度兜底）
10. generate_general_node - 通用问题直答（GENERAL 分支）
"""

import asyncio
import logging
from datetime import datetime
from typing import List, Dict, Optional

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from app.agents.qa.state import QAState
from app.agents.qa.prompts import (
    SYSTEM_PROMPT,
    QUERY_CLASSIFY_PROMPT,
    HYDE_PROMPT,
    MULTI_QUERY_PROMPT,
    RAG_ANSWER_PROMPT,
    WEB_SEARCH_ANSWER_PROMPT,
    DIRECT_ANSWER_PROMPT,
    GENERAL_ANSWER_PROMPT,
)

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────
# 配置常量
# ──────────────────────────────────────────────────────────────

CONFIDENCE_THRESHOLD = 0.7    # RAG 精排置信度阈值
CLASSIFIER_CONFIDENCE_THRESHOLD = 0.55  # 微调 MiniLM 分类置信度阈值
MAX_BROAD_QUERIES = 3         # BROAD 分支最多并行的子 Query 数
RECALL_TOP_K_PRECISE = 10     # PRECISE：直接检索召回数
RECALL_TOP_K_VAGUE = 12       # VAGUE：HyDE 语义扩充后多召回些
RECALL_TOP_K_BROAD_PER = 5    # BROAD：每个子 Query 的召回数
RERANK_TOP_K = 3              # 精排后保留的最终 chunk 数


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


def _format_history_for_prompt(messages: list) -> str:
    """把最近几轮对话格式化为 Prompt 可用的文本"""
    lines = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            lines.append(f"用户：{_get_message_content(msg)}")
        elif isinstance(msg, AIMessage):
            # AI 回答截断，避免 Prompt 过长
            content = _get_message_content(msg)[:200]
            if len(content) >= 200:
                content += "..."
            lines.append(f"AI：{content}")
    return "\n".join(lines) if lines else "（无历史对话）"


_WEEKDAYS_CN = ["星期一", "星期二", "星期三",
                "星期四", "星期五", "星期六", "星期日"]


def _current_datetime_str() -> str:
    """返回格式化的当前时间字符串，供注入 Prompt 使用"""
    now = datetime.now()
    weekday = _WEEKDAYS_CN[now.weekday()]
    return now.strftime(f"%Y年%m月%d日 {weekday} %H:%M")


def _build_system_content() -> str:
    """构建注入了当前时间的 SystemMessage 内容"""
    return SYSTEM_PROMPT + f"\n\n【当前时间】{_current_datetime_str()}"


def _get_llm(agent_type: str = "qa", temperature: float = 0.0, streaming: bool = False):
    """统一从配置中心获取 LLM 实例（不再直接读取 LLM_MODEL 环境变量）。"""
    from app.core.llm_factory import LLMFactory

    return LLMFactory.get_llm(
        agent_type, temperature=temperature, streaming=streaming)


class _MockLLM:
    """Mock LLM，用于无模型环境下的演示和测试"""

    def __init__(self, temperature=0.0, streaming=False):
        self.temperature = temperature
        self.streaming = streaming

    async def ainvoke(self, messages):
        """模拟 LLM 调用，返回固定格式的回答"""
        last_msg = messages[-1] if messages else None
        content = _get_message_content(last_msg) if last_msg else ""

        # 简单模拟：根据提示词内容返回不同结果
        if "只输出一个词" in content:
            return AIMessage(content="PRECISE")
        if "生成一段高质量" in content:
            return AIMessage(
                content="企业知识管理系统是支撑企业知识沉淀、共享和应用的核心平台。"
                        "该系统采用分布式架构，包含知识库管理、智能检索、权限控制三大模块。"
                        "知识库支持多种文档格式导入，通过向量编码实现语义检索，"
                        "检索准确率可达95%以上。权限控制基于RBAC模型，"
                        "支持按部门、岗位、角色进行细粒度权限管理。")
        if "改写为 3-5 个具体" in content:
            return AIMessage(
                content="企业知识管理系统的核心功能有哪些？\n"
                        "知识检索的实现原理是什么？\n"
                        "权限管理是如何配置的？")
        if "请基于以下企业知识库内容" in content:
            return AIMessage(content="根据知识库内容，该问题的答案如下：\n\n（基于参考内容的回答）")
        if "通用知识回答" in content or "通用知识回答以下问题" in content:
            return AIMessage(content="根据通用知识回答如下：\n\n（通用参考回答）\n\n以上内容为通用参考，具体以企业内部规定为准")
        if "直接回答用户的问题" in content:
            return AIMessage(content="您好！我是企业智能助手，很高兴为您服务。")

        return AIMessage(content="（Mock LLM 回答）")


# ──────────────────────────────────────────────────────────────
# 规则快速分类（不依赖 LLM，< 1ms）
# ──────────────────────────────────────────────────────────────

_GENERAL_EXACT = {
    "你好", "hi", "hello", "嗨", "hey",
    "谢谢", "谢谢你", "感谢", "thanks", "thank you",
    "你是谁", "你叫什么", "你叫什么名字", "你是什么",
    "你能做什么", "你有什么功能", "你能帮我做什么",
    "再见", "拜拜", "bye",
}

_GENERAL_KEYWORDS = (
    "你是谁", "你叫什么", "你能做什么", "你有什么功能",
    "介绍一下你自己", "自我介绍",
    "今天天气", "天气怎么样",
    "讲个笑话", "说个故事",
    "今天是", "今天几号", "今天是几号", "今天是星期",
    "现在是", "现在几点", "现在时间", "当前时间", "当前日期",
)

_VAGUE_QUERY_HINTS = (
    "没懂", "不懂", "不太懂", "讲讲", "解释一下",
    "啥意思", "什么意思", "看不懂", "不清楚",
)

_BROAD_QUERY_HINTS = (
    "全面", "系统", "总结", "梳理", "全景", "有哪些",
    "都有什么", "介绍一下", "全部",
)


def _rule_classify_general(query: str) -> bool:
    """规则层：是否为闲聊/时间/打招呼类（→ GENERAL）"""
    q = query.strip().lower()
    if q in _GENERAL_EXACT:
        return True
    return any(kw in q for kw in _GENERAL_KEYWORDS)


def _fast_rag_strategy(query: str) -> str:
    """规则快判 RAG 策略（< 1ms）"""
    q = query.strip().lower()
    if len(q) <= 6 and any(kw in q for kw in _VAGUE_QUERY_HINTS):
        return "VAGUE"
    if any(kw in q for kw in _BROAD_QUERY_HINTS):
        return "BROAD"
    return "PRECISE"


# ──────────────────────────────────────────────────────────────
# 节点①：query_classify — Query 类型判断
# ──────────────────────────────────────────────────────────────

async def query_classify_node(state: QAState) -> dict:
    """
    Query 分类节点，决定走哪条处理路径。

    分类策略：
    1. 规则快判 → 若为 GENERAL，直接返回
    2. 规则快判 RAG 策略 → 若为 PRECISE，直接返回
    3. LLM 精判 → 对 VAGUE/BROAD 边界情况用 LLM 校正

    返回的 query_type：
      GENERAL  → 跳过 RAG，直接 LLM 回答
      PRECISE  → 直接向量检索
      VAGUE    → 先 HyDE 再检索
      BROAD    → 先 Multi-Query 改写再并行检索
    """
    # 取最后一条 HumanMessage 作为原始输入
    messages = state.get("messages", [])
    raw_query = ""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            raw_query = _get_message_content(msg)
            break

    query = raw_query.strip()

    # 基础返回字典（所有分支共用）
    _base: dict = {
        "query": query,
        "multi_queries": [],
        "hyde_doc": None,
        "fallback_used": False,
    }

    # ── Layer 1：规则 → GENERAL（闲聊/时间/打招呼精确兜底）───────
    if _rule_classify_general(query):
        logger.info(f"query_classify.general_by_rule: {query[:50]}")
        return {**_base, "query_type": "GENERAL"}

    # ── Layer 2：规则快判 VAGUE/BROAD（显式关键词，避免模型误判）──
    rule_strategy = _fast_rag_strategy(query)
    if rule_strategy in ("VAGUE", "BROAD"):
        logger.info(
            f"query_classify.done: query={query[:50]}, "
            f"type={rule_strategy}, source=rule")
        return {**_base, "query_type": rule_strategy}

    # ── Layer 3：微调 MiniLM 四类分类器（GENERAL/PRECISE/VAGUE/BROAD）──
    strategy = "PRECISE"
    source = "default"
    try:
        from app.core.query_classifier import get_query_classifier
        label, confidence = get_query_classifier().classify(query)
        if label in ("GENERAL", "PRECISE", "VAGUE", "BROAD") \
                and confidence >= CLASSIFIER_CONFIDENCE_THRESHOLD:
            strategy = label
            source = f"minilm(conf={confidence:.3f})"
    except Exception as e:
        logger.warning(f"query_classify.classifier_failed: {e}")

    # ── Layer 4：模型不可用/置信度低时，长问题用 LLM 二次确认 ──
    if source == "default" and len(query) >= 15:
        try:
            llm = _get_llm("qa", temperature=0)
            resp = await llm.ainvoke([
                HumanMessage(
                    content=QUERY_CLASSIFY_PROMPT.format(query=query))
            ])
            label = _get_message_content(resp).strip().upper()
            if label in ("PRECISE", "VAGUE", "BROAD", "GENERAL"):
                strategy = label
                source = "llm_fallback"
        except Exception as e:
            logger.warning(f"query_classify.llm_failed: {e}")

    logger.info(
        f"query_classify.done: query={query[:50]}, "
        f"type={strategy}, source={source}")
    return {**_base, "query_type": strategy}


# ──────────────────────────────────────────────────────────────
# 节点②：hyde_generate — HyDE 假设文档生成（VAGUE 分支）
# ──────────────────────────────────────────────────────────────

async def hyde_generate_node(state: QAState) -> dict:
    """
    针对模糊 Query，让 LLM 先生成一段假设性回答文档，
    用该文档的向量代替原始 Query 向量去检索（HyDE 技术）。

    原理：模糊问题的向量与真实文档的向量距离较远，
    先让 LLM 生成一段"看起来像答案"的文档，
    再用这段文档的向量去检索，可以大幅提升召回率。
    """
    query = state["query"]
    messages = state.get("messages", [])
    # 最近 3 轮（6 条消息）
    history_text = _format_history_for_prompt(messages[-6:])

    prompt = HYDE_PROMPT.format(history=history_text, query=query)

    try:
        llm = _get_llm("qa", temperature=0.3)
        response = await llm.ainvoke([HumanMessage(content=prompt)])
        hyde_doc = _get_message_content(response).strip()

        logger.info(
            f"hyde_generate.done: query={query[:50]}, "
            f"doc_length={len(hyde_doc)}"
        )
        return {"hyde_doc": hyde_doc}
    except Exception as e:
        logger.warning(f"hyde_generate.failed: {e}")
        # 失败兜底：用原始 query 当文档，退化为 PRECISE 模式
        return {"hyde_doc": query, "fallback_used": True}


# ──────────────────────────────────────────────────────────────
# 节点③：multi_query_rewrite — Multi-Query 改写（BROAD 分支）
# ──────────────────────────────────────────────────────────────

async def multi_query_rewrite_node(state: QAState) -> dict:
    """
    针对宽泛/极短 Query，改写为 3-5 个具体子 Query，
    后续 hybrid_search_node 会对这些子 Query 并行检索后合并去重。
    """
    query = state["query"]
    messages = state.get("messages", [])

    # 取上一轮 AI 回答（推断用户想问什么）
    last_ai_text = ""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            last_ai_text = _get_message_content(msg)
            break

    prompt = MULTI_QUERY_PROMPT.format(
        last_answer=last_ai_text[:500] if last_ai_text else "（无上一轮回答）",
        query=query,
    )

    try:
        llm = _get_llm("qa", temperature=0.3)
        response = await llm.ainvoke([HumanMessage(content=prompt)])

        # 解析：每行一个子 Query，去掉序号前缀
        raw = _get_message_content(response).strip()
        rewritten = [
            line.lstrip("0123456789.-）)、 ").strip()
            for line in raw.split("\n")
            if line.strip() and len(line.strip()) > 3
        ][:MAX_BROAD_QUERIES]

        if not rewritten:
            rewritten = [query]  # 改写失败时回退到原始 Query

        logger.info(
            f"multi_query_rewrite.done: original={query}, "
            f"count={len(rewritten)}, queries={rewritten}"
        )
        return {"multi_queries": rewritten}
    except Exception as e:
        logger.warning(f"multi_query_rewrite.failed: {e}")
        return {"multi_queries": [query], "fallback_used": True}


# ──────────────────────────────────────────────────────────────
# 节点④：hybrid_search — 混合检索（知识库检索）
# ──────────────────────────────────────────────────────────────

async def hybrid_search_node(state: QAState) -> dict:
    """
    调用知识库检索服务完成混合召回。

    三条路径：
      PRECISE → 用 query 直接检索
      VAGUE   → 用 hyde_doc 替代 query（语义扩充）
      BROAD   → 对所有 multi_queries 并行检索，结果合并去重

    注意：实际项目中应调用 Milvus / Elasticsearch 等向量数据库，
    这里提供模拟实现，方便独立运行和测试。
    """
    query_type = state.get("query_type", "PRECISE").upper()
    tenant_id = state.get("tenant_id", "default")
    kb_id = state.get("knowledge_base_id")
    original_query = state["query"]

    try:
        # BROAD：多个子 Query 并行检索
        if query_type == "BROAD" and state.get("multi_queries"):
            broad_queries = state["multi_queries"][:MAX_BROAD_QUERIES]

            async def search_one(sub_query: str) -> List[Dict]:
                return await _do_search(
                    sub_query, tenant_id, kb_id,
                    top_k=RECALL_TOP_K_BROAD_PER
                )

            results = await asyncio.gather(
                *[search_one(q) for q in broad_queries])

            # 合并去重：用 content 前 100 字做 key
            seen: Dict[str, Dict] = {}
            for docs in results:
                for doc in docs:
                    key = doc["content"][:100]
                    if key not in seen or doc["score"] > seen[key]["score"]:
                        seen[key] = doc

            search_results = sorted(
                seen.values(),
                key=lambda x: x["score"],
                reverse=True
            )[:RECALL_TOP_K_BROAD_PER * 2]

        # PRECISE / VAGUE：单路检索
        else:
            if query_type == "VAGUE" and state.get("hyde_doc"):
                query_text = state["hyde_doc"]
                top_k = RECALL_TOP_K_VAGUE
            else:
                query_text = original_query
                top_k = RECALL_TOP_K_PRECISE

            search_results = await _do_search(
                query_text, tenant_id, kb_id, top_k=top_k
            )

        logger.info(
            f"hybrid_search.done: query_type={query_type}, "
            f"results={len(search_results)}"
        )
        return {"search_results": search_results}

    except Exception as e:
        logger.error(f"hybrid_search.failed: {e}")
        return {"search_results": [], "fallback_used": True}


async def _do_search(
    query: str,
    tenant_id: str,
    kb_id: str = None,
    top_k: int = 10,
) -> List[Dict]:
    """
    混合检索实现，支持两种后端（由 QA_RETRIEVAL_BACKEND 控制）：

    - milvus（默认）：进程内直连 BGE-M3 + Milvus，延迟更低；
    - mcp：经 MCP 协议调用 knowledge_base_server 的 knowledge_search 工具；
      调用失败（None）时自动降级为进程内直连。
    """
    from app.config import get_settings

    if get_settings().qa_retrieval_backend.lower() == "mcp":
        mcp_docs = await _do_search_via_mcp(query, tenant_id, top_k)
        if mcp_docs is not None:
            return mcp_docs
        logger.warning("_do_search.mcp_failed_fallback_to_milvus")

    try:
        from app.vector.milvus_client import MilvusVectorClient, BGEMEmbedder

        # 1. 编码 query（稠密 + 稀疏）
        embedder = BGEMEmbedder.get_instance()
        dense_vec, sparse_vecs = embedder.encode([query])
        dense = dense_vec[0]
        sparse = sparse_vecs[0] if sparse_vecs else None

        # 2. Milvus 混合检索
        milvus = MilvusVectorClient()
        results = milvus.hybrid_search(
            query_embedding=dense,
            query_sparse=sparse,
            tenant_id=tenant_id,
            top_k=top_k,
        )

        # 3. 格式统一（hybrid_search 返回 metadata 字典）
        docs = []
        for r in results:
            docs.append({
                "content": r.get("content", ""),
                "score": float(r.get("score", 0)),
                "metadata": r.get("metadata", {}),
            })
        return docs

    except Exception as e:
        logger.warning(f"_do_search.failed: {e}, falling back to mock")
        # 兜底：返回空结果，让上层走低置信度兜底
        return []


async def _do_search_via_mcp(
    query: str,
    tenant_id: str,
    top_k: int,
) -> Optional[List[Dict]]:
    """经 MCP 知识库工具检索；返回 None 表示调用失败（可降级），[] 表示成功但无命中。"""
    from app.core.mcp_client import get_mcp_client

    raw = await get_mcp_client().call_tool(
        "knowledge_base",
        "knowledge_search",
        {
            "query": query,
            "tenant_id": tenant_id,
            "top_k": top_k,
            "search_type": "hybrid",
        },
    )
    if raw is None:
        return None
    if isinstance(raw, dict):
        raw = raw.get("result", [])
    if not isinstance(raw, list):
        return None

    docs: List[Dict] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        content = item.get("content") or ""
        if not content:
            continue
        try:
            score = float(item.get("score", 0) or 0)
        except (TypeError, ValueError):
            score = 0.0
        docs.append({
            "content": content,
            "score": score,
            "metadata": item.get("metadata") or {},
        })
    return docs[:top_k]


# ──────────────────────────────────────────────────────────────
# 节点⑤：rerank — 精排（BGE-Reranker 重排）
# ──────────────────────────────────────────────────────────────

async def rerank_node(state: QAState) -> dict:
    """
    对混合检索结果进行精排（Rerank）。

    使用 BGE-Reranker v2-m3 交叉编码器模型，
    对 query 和每篇文档做深度语义匹配，
    比向量相似度更准确，但速度较慢，所以只对 Top-K 候选做精排。
    """
    search_results = state.get("search_results", [])
    query = state["query"]

    if not search_results:
        return {
            "reranked_docs": [],
            "confidence": 0.0,
            "is_high_confidence": False,
        }

    try:
        from app.core.reranker import BGEReranker

        reranker = BGEReranker.get_instance()
        ranked_docs, confidence = reranker.rerank_with_confidence(
            query=query,
            documents=search_results,
            top_k=RERANK_TOP_K,
        )

        # 格式转换
        reranked_docs = [
            {
                "content": doc.content,
                "score": round(doc.score, 4),
                "metadata": doc.metadata,
            }
            for doc in ranked_docs
        ]

        is_high_confidence = confidence >= CONFIDENCE_THRESHOLD

        logger.info(
            f"rerank.done: input={len(search_results)}, "
            f"output={len(reranked_docs)}, "
            f"confidence={round(confidence, 4)}, "
            f"high_conf={is_high_confidence}"
        )

        return {
            "reranked_docs": reranked_docs,
            "confidence": confidence,
            "is_high_confidence": is_high_confidence,
        }
    except Exception as e:
        logger.warning(f"rerank.failed: {e}, using raw search results")
        # 兜底：直接用检索分数排序
        sorted_docs = sorted(
            search_results, key=lambda x: x.get("score", 0), reverse=True
        )[:RERANK_TOP_K]
        confidence = sorted_docs[0].get("score", 0) if sorted_docs else 0.0
        return {
            "reranked_docs": sorted_docs,
            "confidence": confidence,
            "is_high_confidence": confidence >= CONFIDENCE_THRESHOLD,
        }


# ──────────────────────────────────────────────────────────────
# 节点⑥：generate_answer — RAG 回答生成（高置信度）
# ──────────────────────────────────────────────────────────────

async def generate_answer_node(state: QAState) -> dict:
    """
    高置信度 RAG 回答生成节点。

    业务流程：
    知识库 Top-K 文档 → 拼接上下文 → LLM 基于文档回答 → 附参考来源
    """
    reranked_docs = state.get("reranked_docs", [])
    query = state["query"]

    # 构建知识库上下文与来源列表
    context_parts = []
    sources = []
    for i, doc in enumerate(reranked_docs, 1):
        context_parts.append(f"【参考{i}】\n{doc['content']}")
        source_name = doc.get("metadata", {}).get("source", "企业知识库")
        if source_name not in sources:
            sources.append(source_name)

    context_text = "\n\n".join(context_parts)

    # 构建消息列表
    llm_messages = [SystemMessage(content=_build_system_content())]

    # 注入历史对话窗口（排除最后一条 HumanMessage）
    messages = state.get("messages", [])
    windowed = messages[-11:-1] if len(messages) > 1 else []
    for msg in windowed:
        if not isinstance(msg, SystemMessage):
            llm_messages.append(msg)

    # 拼接 RAG 回答 Prompt
    rag_prompt = RAG_ANSWER_PROMPT.format(context=context_text, query=query)
    llm_messages.append(HumanMessage(content=rag_prompt))

    try:
        llm = _get_llm("qa", streaming=True)
        response = await llm.ainvoke(llm_messages)
        answer_text = _get_message_content(response).strip()

        # 组装最终回答：正文 + 参考来源
        sources_text = "\n".join([f"  • {s}" for s in sources])
        final_answer = f"{answer_text}\n\n📚 **参考来源**\n{sources_text}"

        logger.info(
            f"generate_answer.done: answer_length={len(final_answer)}, "
            f"sources={sources}"
        )

        return {
            "answer": final_answer,
            "sources": sources,
            "answer_mode": "rag",
            "messages": [AIMessage(content=final_answer)],
            "structured_output": {
                "answer": final_answer,
                "sources": sources,
                "confidence": state.get("confidence", 0),
                "answer_mode": "rag",
            },
        }
    except Exception as e:
        logger.error(f"generate_answer.failed: {e}")
        fallback_text = "抱歉，生成回答时出现问题，请稍后再试或联系系统管理员。"
        return {
            "answer": fallback_text,
            "sources": [],
            "answer_mode": "error",
            "messages": [AIMessage(content=fallback_text)],
            "fallback_used": True,
        }


# ──────────────────────────────────────────────────────────────
# 节点⑦：web_search_fallback — 联网搜索兜底
# ──────────────────────────────────────────────────────────────

async def web_search_fallback_node(state: QAState) -> dict:
    """
    低置信度分支 / 通用问题的联网搜索节点。

    通过 MCP 协议调用联网搜索工具（app/mcp_server/web_search_server.py）。
    MCP 未启用、Server 不可用或工具报错时返回空结果并标记 fallback_used，
    由下游 generate_direct / generate_general 走 LLM 直答兜底。
    """
    if not state.get("enable_web_search", False):
        return {"web_search_results": []}

    query = state["query"]
    try:
        from app.core.mcp_client import get_mcp_client

        raw = await get_mcp_client().call_tool(
            "web_search",
            "web_search",
            {"query": query, "max_results": 5, "search_depth": "basic"},
        )
        results = _normalize_web_results(raw)
        if not results:
            logger.warning(
                f"web_search_fallback.empty: mcp_result={'None' if raw is None else type(raw).__name__}"
            )
            return {"web_search_results": [], "fallback_used": True}

        logger.info(f"web_search_fallback.done: count={len(results)}, source=mcp")
        return {"web_search_results": results}

    except Exception as e:
        logger.warning(f"web_search_fallback.failed: {e}")
        return {"web_search_results": [], "fallback_used": True}


def _normalize_web_results(raw) -> List[Dict]:
    """把 MCP 工具返回结果归一化为 [{title, url, snippet, score}]。"""
    if raw is None:
        return []
    if isinstance(raw, dict):
        raw = raw.get("result", raw.get("results", [raw]))
    if not isinstance(raw, list):
        return []

    normalized: List[Dict] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        url = str(item.get("url") or "").strip()
        snippet = str(item.get("snippet") or item.get("content") or "").strip()
        if not (title or url or snippet):
            continue
        try:
            score = float(item.get("score", 1.0 - idx * 0.05))
        except (TypeError, ValueError):
            score = 1.0 - idx * 0.05
        normalized.append({
            "title": title,
            "url": url,
            "snippet": snippet,
            "score": score,
        })
    return normalized


# ──────────────────────────────────────────────────────────────
# 节点⑧：generate_direct — LLM 直答（低置信度兜底）
# ──────────────────────────────────────────────────────────────

async def generate_direct_node(state: QAState) -> dict:
    """
    低置信度 LLM 直答节点。

    知识库没找到相关内容时，直接用 LLM 自身知识回答。
    有 Web 搜索结果 → 注入为上下文，标记 web_augmented 模式
    无 Web 搜索结果 → 纯 LLM 直答，末尾追加说明提示
    """
    query = state["query"]
    messages = state.get("messages", [])

    llm_messages = [SystemMessage(content=_build_system_content())]

    # 注入历史对话窗口（排除最后一条）
    windowed = messages[-11:-1] if len(messages) > 1 else []
    for msg in windowed:
        if not isinstance(msg, SystemMessage):
            llm_messages.append(msg)

    # Web 搜索结果注入
    web_results = state.get("web_search_results") or []
    web_context = ""
    web_sources: List[str] = []

    if web_results:
        snippets = "\n".join(
            f"  [{i + 1}] {r.get('title', '')}（{r.get('url', '')}）\n"
            f"      {r.get('snippet', '')[:300]}"
            for i, r in enumerate(web_results)
        )
        web_context = f"\n\n【联网搜索参考】\n{snippets}"
        web_sources = [r.get("url", "") for r in web_results if r.get("url")]

    # 根据是否有 Web 结果选择提示词
    if web_sources:
        prompt = WEB_SEARCH_ANSWER_PROMPT.format(
            query=query, web_context=web_context.lstrip("\n"))
        answer_mode = "web_augmented"
    else:
        prompt = DIRECT_ANSWER_PROMPT.format(query=query)
        answer_mode = "llm_direct"

    llm_messages.append(HumanMessage(content=prompt))

    try:
        llm = _get_llm("qa", streaming=True)
        response = await llm.ainvoke(llm_messages)
        answer_text = _get_message_content(response).strip()

        # 无 Web 结果时，末尾已在 Prompt 中要求加说明
        final_answer = answer_text

        logger.info(
            f"generate_direct.done: answer_length={len(final_answer)}, "
            f"mode={answer_mode}"
        )

        return {
            "answer": final_answer,
            "sources": web_sources,
            "answer_mode": answer_mode,
            "messages": [AIMessage(content=final_answer)],
            "fallback_used": True,
            "structured_output": {
                "answer": final_answer,
                "sources": web_sources,
                "confidence": state.get("confidence", 0),
                "answer_mode": answer_mode,
            },
        }
    except Exception as e:
        logger.error(f"generate_direct.failed: {e}")
        fallback_text = "抱歉，暂时无法回答您的问题，请稍后再试。"
        return {
            "answer": fallback_text,
            "sources": [],
            "answer_mode": "error",
            "messages": [AIMessage(content=fallback_text)],
            "fallback_used": True,
        }


# ──────────────────────────────────────────────────────────────
# 节点⑨：generate_general — 通用问题直答（跳过 RAG）
# ──────────────────────────────────────────────────────────────

async def generate_general_node(state: QAState) -> dict:
    """
    通用问题直答节点（query_type=GENERAL）。

    适用于：打招呼、问时间、闲聊等与企业知识无关的问题。
    联网模式下若 web_search_results 非空，注入搜索结果提供时效性信息。
    """
    query = state["query"]
    messages = state.get("messages", [])
    web_results = state.get("web_search_results") or []

    web_context = ""
    web_sources: List[str] = []
    if web_results:
        snippets = "\n".join(
            f"  [{i + 1}] {r.get('title', '')}（{r.get('url', '')}）\n"
            f"      {r.get('snippet', '')[:300]}"
            for i, r in enumerate(web_results)
        )
        web_context = f"【联网搜索结果】\n{snippets}\n\n"
        web_sources = [r.get("url", "") for r in web_results if r.get("url")]

    history_text = _format_history_for_prompt(messages[-6:])
    prompt = GENERAL_ANSWER_PROMPT.format(
        query=query,
        history=history_text,
        current_time=_current_datetime_str(),
        web_context=web_context,
    )

    try:
        llm = _get_llm("qa", streaming=True)
        response = await llm.ainvoke([HumanMessage(content=prompt)])
        answer_text = _get_message_content(response).strip()

        answer_mode = "web_augmented" if web_sources else "general"

        logger.info(
            f"generate_general.done: answer_length={len(answer_text)}, "
            f"mode={answer_mode}"
        )

        return {
            "answer": answer_text,
            "sources": web_sources,
            "answer_mode": answer_mode,
            "messages": [AIMessage(content=answer_text)],
            "structured_output": {
                "answer": answer_text,
                "sources": web_sources,
                "confidence": 1.0,
                "answer_mode": answer_mode,
            },
        }
    except Exception as e:
        logger.error(f"generate_general.failed: {e}")
        fallback_text = "您好，我是企业智能助手，请问有什么可以帮您？"
        return {
            "answer": fallback_text,
            "sources": [],
            "answer_mode": "error",
            "messages": [AIMessage(content=fallback_text)],
            "fallback_used": True,
        }

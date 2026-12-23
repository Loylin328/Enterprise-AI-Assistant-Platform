"""
QA Orchestrator
=================
知识问答 Agent 编排层。

封装完整的 RAG 问答流程：Query 分类 → 检索 → 精排 → 流式生成。
提供非流式、流式、历史查询三个接口。
"""

import asyncio
from typing import AsyncGenerator

from app.config import get_settings
from app.core.logger import get_logger
from app.core.llm_factory import LLMFactory

settings = get_settings()
logger = get_logger(__name__)


class QAOrchestrator:
    """知识问答编排器。"""

    def __init__(self):
        self._memory: dict[str, list[dict]] = {}
        logger.info("qa_orchestrator.initialized")

    # ── 非流式问答 ─────────────────────────────────────

    async def chat(
        self,
        query: str,
        session_id: str,
        tenant_id: str = "default",
        enable_web_search: bool = False,
    ) -> dict:
        """非流式问答，返回完整结果。"""
        # 非流式就调用流式的，收集完整结果返回
        full_answer = ""
        sources = []
        is_high = False
        qt = "PRECISE"
        async for event in self.chat_stream(query, session_id, tenant_id, enable_web_search):
            if event["event"] == "delta":
                full_answer += event["data"]["content"]
            elif event["event"] == "end":
                sources = event["data"].get("sources", [])
                is_high = event["data"].get("is_high_confidence", False)
                qt = event["data"].get("query_type", "PRECISE")

        return {
            "answer": full_answer,
            "sources": sources,
            "session_id": session_id,
            "query_type": qt,
            "is_high_confidence": is_high,
        }

    # ── 流式问答（SSE） ─────────────────────────────────

    async def chat_stream(
        self,
        query: str,
        session_id: str,
        tenant_id: str = "default",
        enable_web_search: bool = False,
    ) -> AsyncGenerator[dict, None]:
        """流式问答，生成 SSE 事件。"""
        try:
            # 开始事件
            yield {
                "event": "start",
                "data": {
                    "session_id": session_id,
                    "model": settings.llm_model_chat,
                },
            }

            # ── Step 1: Query 分类（规则 + 关键词快判） ──
            yield {"event": "status", "data": {"text": "🔍 正在理解问题..."}}
            query_type = self._classify_query(query)
            await asyncio.sleep(0.05)

            status_map = {
                "PRECISE": "🔍 正在检索知识库...",
                "VAGUE": "💭 正在优化查询...",
                "BROAD": "🔄 正在多维度检索...",
                "GENERAL": "💬 正在生成回答...",
            }
            yield {"event": "status", "data": {"text": status_map.get(query_type, "🔍 正在检索...")}}

            # ── Step 2: 检索知识库 ──
            sources = []
            is_high_confidence = False

            if query_type in ("PRECISE", "VAGUE", "BROAD"):
                try:
                    from app.vector.milvus_client import MilvusVectorClient, BGEMEmbedder

                    # 编码
                    embedder = BGEMEmbedder.get_instance()
                    dense_vecs, sparse_vecs = embedder.encode([query])
                    dense = dense_vecs[0]
                    sparse = sparse_vecs[0] if sparse_vecs else None

                    # 检索
                    milvus = MilvusVectorClient()
                    search_results = milvus.hybrid_search(
                        query_embedding=dense,
                        query_sparse=sparse,
                        tenant_id=tenant_id,
                        top_k=10,
                    )

                    # 精排
                    if search_results:
                        try:
                            from app.core.reranker import BGEReranker

                            yield {"event": "status", "data": {"text": "📊 正在精排结果..."}}
                            reranker = BGEReranker.get_instance()
                            ranked_docs, confidence = reranker.rerank_with_confidence(
                                query=query,
                                documents=search_results,
                                top_k=3,
                            )
                            sources = [
                                {
                                    "content": doc.content,
                                    "score": round(doc.score, 4),
                                    "source_name": doc.metadata.get("source_name", ""),
                                    "doc_id": doc.metadata.get("document_id", ""),
                                }
                                for doc in ranked_docs
                            ]
                            is_high_confidence = confidence >= 0.7
                        except Exception as e:
                            logger.warning(f"rerank.failed: {e}, using raw results")
                            sources = search_results[:3]
                            is_high_confidence = (
                                sources[0].get("score", 0) >= 0.6 if sources else False
                            )

                except Exception as e:
                    logger.warning(f"search.failed: {e}")
                    sources = []

            # ── Step 3: 生成回答 ──
            llm = LLMFactory.get_llm("qa", streaming=True)

            if sources and is_high_confidence:
                context = "\n\n".join(
                    [f"[{i+1}] {s.get('content', '')}" for i, s in enumerate(sources[:3])]
                )
                prompt = (
                    f"你是一个专业的企业知识库助手。请根据以下参考资料回答用户问题。\n\n"
                    f"【参考资料】\n{context}\n\n"
                    f"【用户问题】\n{query}\n\n"
                    f"要求：\n"
                    f"1. 只基于参考资料回答，不要编造\n"
                    f"2. 如果参考资料没有明确答案，直接说明\n"
                    f"3. 回答简洁清晰，分点说明\n"
                    f"4. 关键信息引用来源标注"
                )
            elif enable_web_search:
                prompt = (
                    f"你是一个专业的AI助手。\n\n"
                    f"用户问题：{query}\n\n"
                    f"说明：企业知识库中未找到高度相关内容，请基于你的通用知识回答。"
                    f"如果不确定，请如实说明。"
                )
            else:
                prompt = (
                    f"你是一个专业的企业知识库助手。\n\n"
                    f"很抱歉，在公司知识库中没有找到与「{query}」高度相关的内容。\n\n"
                    f"请你：\n"
                    f"1. 礼貌告知用户知识库中暂未收录该问题\n"
                    f"2. 建议用户尝试换个问法，或者联系HR/相关部门咨询\n"
                    f"3. 语气友好、专业"
                )

            # 流式输出
            full_answer = ""
            async for chunk in llm.astream(prompt):
                content = chunk.content if hasattr(chunk, "content") else str(chunk)
                if content:
                    full_answer += content
                    yield {"event": "delta", "data": {"content": content}}
                    await asyncio.sleep(0)

            # 保存历史
            if session_id not in self._memory:
                self._memory[session_id] = []
            self._memory[session_id].append({"role": "user", "content": query})
            self._memory[session_id].append({"role": "assistant", "content": full_answer})

            # 结束事件
            yield {
                "event": "end",
                "data": {
                    "session_id": session_id,
                    "query_type": query_type,
                    "is_high_confidence": is_high_confidence,
                    "sources": sources[:3],
                    "usage": {
                        "prompt_tokens": len(prompt),
                        "completion_tokens": len(full_answer),
                    },
                },
            }

        except Exception as e:
            logger.error("qa_orchestrator.stream_error", error=str(e))
            import traceback
            traceback.print_exc()
            yield {
                "event": "error",
                "data": {"code": 500, "message": f"问答服务异常：{str(e)}"},
            }

    # ── Query 分类（简化版规则） ────────────────────────

    def _classify_query(self, query: str) -> str:
        """简单规则分类。"""
        q = query.strip()
        if not q:
            return "PRECISE"

        # 闲聊/打招呼
        greetings = ["你好", "您好", "hi", "hello", "在吗", "在不", "嗨", "哈喽"]
        if q.lower() in greetings or len(q) <= 4 and any(g in q for g in greetings):
            return "GENERAL"

        # 明确的知识类问题（有"怎么"、"什么"、"多少"、"流程"等词）
        precise_keywords = [
            "怎么", "什么", "多少", "流程", "步骤", "条件", "规定",
            "政策", "制度", "标准", "要求", "如何", "怎样", "几",
            "哪", "谁", "哪里", "哪个",
        ]
        if any(kw in q for kw in precise_keywords) or "？" in q or "?" in q:
            if len(q) < 8:
                return "VAGUE"  # 太短，语义模糊
            return "PRECISE"

        # 较长的开放式问题
        if len(q) > 20:
            return "BROAD"

        return "PRECISE"

    # ── 历史查询 ────────────────────────────────────────

    async def get_history(self, session_id: str, tenant_id: str) -> dict:
        """查询会话历史。"""
        messages = self._memory.get(session_id, [])
        return {
            "session_id": session_id,
            "tenant_id": tenant_id,
            "messages": messages,
            "message_count": len(messages),
        }

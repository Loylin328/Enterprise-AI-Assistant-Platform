# app/mcp_server/knowledge_base_server.py
"""
知识库检索 MCP 服务
==================
基于 MCP（Model Context Protocol）协议的企业知识库检索工具服务。

复用项目内的 Milvus 混合检索能力（BGE-M3 稠密 + 稀疏向量，WeightedRanker 融合），
对外提供 tools：
- knowledge_search：向量检索 / 混合检索
- get_document_detail：按文档 ID 获取全部片段

启动方式（stdio，由 app/core/mcp_client.py 拉起）：
    python -m app.mcp_server.knowledge_base_server

注意：首次调用检索工具时才会加载 BGE-M3 与连接 Milvus，因此启动本身很轻。
"""

import logging
import os
import sys
import time

logger = logging.getLogger(__name__)

# 尝试导入 MCP SDK（兼容 mcp 2.x 的 MCPServer 与 1.x 的 FastMCP）
try:
    from mcp.server.mcpserver import MCPServer as FastMCP
    MCP_AVAILABLE = True
except ImportError:
    try:
        from mcp.server.fastmcp import FastMCP
        MCP_AVAILABLE = True
    except ImportError:
        FastMCP = None
        MCP_AVAILABLE = False
        logger.warning(
            "MCP SDK 未安装（pip install 'mcp>=2.0'），将使用 Mock 模式运行"
        )

TOP_K_DEFAULT = 5
TOP_K_MAX = 20


def _format_hits(hits):
    """统一检索结果为 MCP 工具输出格式。"""
    formatted = []
    for hit in hits or []:
        metadata = hit.get("metadata") or {}
        formatted.append({
            "content": hit.get("content", ""),
            "score": float(hit.get("score", 0.0)),
            "doc_id": metadata.get("document_id", ""),
            "source": metadata.get("source_name", ""),
            "metadata": metadata,
        })
    return formatted


class KnowledgeBaseRetriever:
    """知识库检索器：复用 app.vector.milvus_client（进程内单例）。"""

    def __init__(self):
        self._milvus = None
        self._embedder = None
        self._init_failed = ""
        self._init_failed_at = 0.0

    def _ensure_initialized(self):
        if self._milvus is not None and self._embedder is not None:
            return True
        # 初始化失败后 60 秒内不重复尝试，避免每次工具调用都等待连接超时
        if self._init_failed and time.time() - self._init_failed_at < 60:
            return False
        try:
            # 以项目根目录为基准加载配置（stdio 子进程 cwd 已设为项目根）
            from app.config import get_settings, get_project_root
            if get_project_root() not in sys.path:
                sys.path.insert(0, get_project_root())
            get_settings()
            from app.vector.milvus_client import MilvusVectorClient, BGEMEmbedder
            self._embedder = BGEMEmbedder.get_instance()
            self._milvus = MilvusVectorClient()
            logger.info("knowledge_base.mcp.initialized")
            return True
        except Exception as e:
            self._init_failed = str(e)
            self._init_failed_at = time.time()
            logger.warning("knowledge_base.mcp.init_failed: %s", e)
            return False

    def hybrid_search(
        self,
        query: str,
        tenant_id: str = "tenant_default",
        top_k: int = 5,
    ):
        """BGE-M3 稠密 + 稀疏混合检索（与 QA Agent 直连检索口径一致）。"""
        if not self._ensure_initialized():
            return []
        try:
            dense, sparse = self._embedder.encode_query(query)
            hits = self._milvus.hybrid_search(
                query_embedding=dense,
                query_sparse=sparse,
                top_k=min(top_k, TOP_K_MAX),
                tenant_id=tenant_id,
            )
            return _format_hits(hits)
        except Exception as e:
            logger.error("knowledge_base.mcp.hybrid_search_failed: %s", e)
            return []

    def vector_search(
        self,
        query: str,
        tenant_id: str = "tenant_default",
        top_k: int = 5,
    ):
        """纯稠密向量检索（不使用稀疏向量）。"""
        if not self._ensure_initialized():
            return []
        try:
            dense, _ = self._embedder.encode_query(query)
            hits = self._milvus.dense_search(
                query_embedding=dense,
                top_k=min(top_k, TOP_K_MAX),
                tenant_id=tenant_id,
            )
            return _format_hits(hits)
        except Exception as e:
            logger.error("knowledge_base.mcp.vector_search_failed: %s", e)
            return []

    def get_document(self, doc_id: str, tenant_id: str = "tenant_default"):
        """按 document_id 获取文档全部片段并拼接。"""
        if not self._ensure_initialized():
            return {"doc_id": doc_id, "content": "", "source": "", "metadata": {},
                    "error": self._init_failed or "知识库不可用"}
        try:
            safe_doc = doc_id.replace('"', '\\"')
            safe_tenant = tenant_id.replace('"', '\\"')
            rows = self._milvus.client.query(
                collection_name=self._milvus.collection_name,
                filter=f'document_id == "{safe_doc}" and tenant_id == "{safe_tenant}"',
                output_fields=["content", "source_name", "chunk_index",
                               "document_id", "chunk_type"],
                limit=100,
            )
            rows = sorted(rows, key=lambda r: r.get("chunk_index", 0))
            content = "\n".join(r.get("content", "") for r in rows)
            return {
                "doc_id": doc_id,
                "content": content,
                "source": rows[0].get("source_name", "") if rows else "",
                "chunk_count": len(rows),
            }
        except Exception as e:
            logger.error("knowledge_base.mcp.get_document_failed: %s", e)
            return {"doc_id": doc_id, "content": "", "source": "", "error": str(e)}


_retriever = KnowledgeBaseRetriever()


# ──────────────────────────────────────────────────────────────
# MCP 服务定义
# ──────────────────────────────────────────────────────────────

if MCP_AVAILABLE:
    mcp = FastMCP("enterprise-knowledge-base")

    @mcp.tool()
    def knowledge_search(
        query: str,
        tenant_id: str = "tenant_default",
        knowledge_base_id: str = "",
        top_k: int = TOP_K_DEFAULT,
        search_type: str = "hybrid",
    ) -> list:
        """
        企业知识库检索工具。

        在企业内部知识库中检索与查询相关的文档片段，
        支持向量检索与混合检索两种模式。

        Args:
            query: 查询文本/问题
            tenant_id: 租户 ID（多租户过滤）
            knowledge_base_id: 知识库 ID（当前集合未按知识库分区，保留参数）
            top_k: 返回结果数量，默认 5，最多 20
            search_type: vector（纯向量检索）/ hybrid（稠密+稀疏混合检索，推荐）

        Returns:
            检索结果列表，每项包含 content / score / doc_id / source / metadata
        """
        if knowledge_base_id:
            logger.info(
                "knowledge_base.mcp.knowledge_base_id_ignored: %s",
                knowledge_base_id,
            )
        top_k = max(1, min(int(top_k), TOP_K_MAX))
        if search_type == "vector":
            return _retriever.vector_search(query, tenant_id, top_k)
        return _retriever.hybrid_search(query, tenant_id, top_k)

    @mcp.tool()
    def get_document_detail(
        doc_id: str,
        tenant_id: str = "tenant_default",
    ) -> dict:
        """
        获取文档完整内容。

        当检索到的片段不足以回答问题时，
        可以调用此工具获取指定文档的全部片段内容。

        Args:
            doc_id: 文档 ID（从 knowledge_search 结果中获取）
            tenant_id: 租户 ID

        Returns:
            文档详情，包含完整内容、来源与片段数
        """
        return _retriever.get_document(doc_id, tenant_id)


def main():
    """启动 MCP 服务（stdio）"""
    if MCP_AVAILABLE:
        mcp.run()
    else:
        print("MCP SDK 未安装，请执行：pip install 'mcp>=2.0'")
        raise SystemExit(1)


if __name__ == "__main__":
    main()

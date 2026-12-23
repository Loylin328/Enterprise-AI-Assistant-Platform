# app/mcp_server/knowledge_base_server.py
"""
知识库检索 MCP 服务
==================
基于 MCP（Model Context Protocol）协议的知识库检索工具服务。

功能：
- knowledge_search：向量检索（Milvus 稠密检索）
- keyword_search：关键词检索（Elasticsearch 稀疏检索）
- hybrid_search：混合检索（稠密 + 稀疏 RRF 融合）
- get_document：获取文档详情

技术栈：
- MCP SDK: mcp Python 库
- 向量数据库: Milvus
- 嵌入模型: BGE-M3
- 关键词检索: Elasticsearch

使用方式：
    直接运行本文件启动 MCP 服务：
    python knowledge_base_server.py

    在 LLM 客户端配置 MCP Server：
    command: python
    args: [path/to/knowledge_base_server.py]
"""

import logging
import os
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

# 尝试导入 MCP SDK
try:
    from mcp.server.fastmcp import FastMCP
    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False
    logger.warning(
        "MCP SDK 未安装（pip install mcp），"
        "将使用 Mock 模式运行"
    )


# ──────────────────────────────────────────────────────────────
# 配置
# ──────────────────────────────────────────────────────────────

MILVUS_HOST = os.getenv("MILVUS_HOST", "localhost")
MILVUS_PORT = int(os.getenv("MILVUS_PORT", "19530"))
MILVUS_COLLECTION = os.getenv("MILVUS_COLLECTION", "enterprise_knowledge")
ES_HOST = os.getenv("ES_HOST", "localhost")
ES_PORT = int(os.getenv("ES_PORT", "9200"))
ES_INDEX = os.getenv("ES_INDEX", "enterprise_knowledge")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
TOP_K_DEFAULT = 5
TOP_K_MAX = 20


# ──────────────────────────────────────────────────────────────
# 知识库检索核心实现
# ──────────────────────────────────────────────────────────────

class KnowledgeBaseRetriever:
    """
    知识库检索器。

    封装 Milvus 向量检索、Elasticsearch 关键词检索、
    以及混合检索（RRF 融合）的核心逻辑。
    """

    def __init__(self):
        self.milvus_client = None
        self.es_client = None
        self.embedding_model = None
        self._initialized = False

    def _ensure_initialized(self):
        """延迟初始化连接（首次调用时才建立连接）"""
        if self._initialized:
            return

        try:
            # Milvus 连接
            from pymilvus import connections, Collection
            connections.connect(
                alias="default",
                host=MILVUS_HOST,
                port=MILVUS_PORT,
            )
            self.milvus_collection = Collection(MILVUS_COLLECTION)
            self.milvus_collection.load()
            logger.info(f"Milvus connected: {MILVUS_HOST}:{MILVUS_PORT}")
        except Exception as e:
            logger.warning(f"Milvus connection failed: {e}")
            self.milvus_collection = None

        try:
            # Elasticsearch 连接
            from elasticsearch import Elasticsearch
            self.es_client = Elasticsearch(
                f"http://{ES_HOST}:{ES_PORT}")
            logger.info(f"Elasticsearch connected: {ES_HOST}:{ES_PORT}")
        except Exception as e:
            logger.warning(f"Elasticsearch connection failed: {e}")
            self.es_client = None

        try:
            # 嵌入模型
            from sentence_transformers import SentenceTransformer
            self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)
            logger.info(f"Embedding model loaded: {EMBEDDING_MODEL}")
        except Exception as e:
            logger.warning(f"Embedding model load failed: {e}")
            self.embedding_model = None

        self._initialized = True

    def _embed(self, text: str) -> List[float]:
        """生成文本向量"""
        self._ensure_initialized()
        if self.embedding_model is not None:
            return self.embedding_model.encode(text).tolist()
        # 兜底：返回零向量（Mock 模式）
        return [0.0] * 1024

    def vector_search(
        self,
        query: str,
        tenant_id: str = "default",
        knowledge_base_id: str = "",
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        向量检索（稠密检索）。

        Args:
            query: 查询文本
            tenant_id: 租户 ID（多租户隔离）
            knowledge_base_id: 知识库 ID（可选过滤）
            top_k: 返回结果数量

        Returns:
            检索结果列表，每项包含 content, score, metadata
        """
        self._ensure_initialized()
        top_k = min(top_k, TOP_K_MAX)

        if self.milvus_collection is None:
            # Milvus 不可用 → 返回模拟数据
            return self._mock_search(query, top_k)

        try:
            query_vector = self._embed(query)

            # 构建过滤条件
            expr = f'tenant_id == "{tenant_id}"'
            if knowledge_base_id:
                expr += f' and knowledge_base_id == "{knowledge_base_id}"'

            search_params = {
                "metric_type": "COSINE",
                "params": {"ef": 64},
            }

            results = self.milvus_collection.search(
                data=[query_vector],
                anns_field="embedding",
                param=search_params,
                limit=top_k,
                expr=expr,
                output_fields=["content", "metadata", "doc_id", "source"],
            )

            formatted = []
            for hits in results:
                for hit in hits:
                    formatted.append({
                        "content": hit.entity.get("content"),
                        "score": hit.score,
                        "doc_id": hit.entity.get("doc_id", ""),
                        "source": hit.entity.get("source", ""),
                        "metadata": hit.entity.get("metadata", {}),
                    })

            return formatted

        except Exception as e:
            logger.error(f"Vector search failed: {e}")
            return []

    def keyword_search(
        self,
        query: str,
        tenant_id: str = "default",
        knowledge_base_id: str = "",
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        关键词检索（稀疏检索 / BM25）。

        Args:
            query: 查询文本
            tenant_id: 租户 ID
            knowledge_base_id: 知识库 ID
            top_k: 返回结果数量

        Returns:
            检索结果列表
        """
        self._ensure_initialized()
        top_k = min(top_k, TOP_K_MAX)

        if self.es_client is None:
            return []

        try:
            must_clauses = [
                {"match": {"content": query}},
                {"term": {"tenant_id": tenant_id}},
            ]
            if knowledge_base_id:
                must_clauses.append(
                    {"term": {"knowledge_base_id": knowledge_base_id}})

            query_body = {
                "query": {"bool": {"must": must_clauses}},
                "size": top_k,
                "_source": ["content", "doc_id", "source", "metadata"],
            }

            response = self.es_client.search(
                index=ES_INDEX, body=query_body)

            formatted = []
            for hit in response["hits"]["hits"]:
                source = hit["_source"]
                formatted.append({
                    "content": source.get("content", ""),
                    "score": hit["_score"],
                    "doc_id": source.get("doc_id", ""),
                    "source": source.get("source", ""),
                    "metadata": source.get("metadata", {}),
                })

            return formatted

        except Exception as e:
            logger.error(f"Keyword search failed: {e}")
            return []

    def hybrid_search(
        self,
        query: str,
        tenant_id: str = "default",
        knowledge_base_id: str = "",
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        混合检索（稠密 + 稀疏 RRF 融合）。

        使用 Reciprocal Rank Fusion（RRF）算法
        融合向量检索和关键词检索的结果，
        比单一检索方式效果更好。

        RRF 公式：score = Σ 1 / (k + rank)
        通常 k = 60
        """
        self._ensure_initialized()
        top_k = min(top_k, TOP_K_MAX)

        # 分别执行两种检索，各召回更多结果用于融合
        recall_k = top_k * 3
        vector_results = self.vector_search(
            query, tenant_id, knowledge_base_id, recall_k)
        keyword_results = self.keyword_search(
            query, tenant_id, knowledge_base_id, recall_k)

        if not vector_results and not keyword_results:
            return []
        if not vector_results:
            return keyword_results[:top_k]
        if not keyword_results:
            return vector_results[:top_k]

        # RRF 融合
        k = 60  # RRF 常数
        scores: Dict[str, Dict[str, Any]] = {}

        # 向量检索排名
        for rank, doc in enumerate(vector_results):
            doc_id = doc.get("doc_id", doc["content"][:50])
            if doc_id not in scores:
                scores[doc_id] = {**doc, "rrf_score": 0.0}
            scores[doc_id]["rrf_score"] += 1.0 / (k + rank + 1)

        # 关键词检索排名
        for rank, doc in enumerate(keyword_results):
            doc_id = doc.get("doc_id", doc["content"][:50])
            if doc_id not in scores:
                scores[doc_id] = {**doc, "rrf_score": 0.0}
            scores[doc_id]["rrf_score"] += 1.0 / (k + rank + 1)

        # 按 RRF 分数降序排列
        merged = sorted(
            scores.values(),
            key=lambda x: x["rrf_score"],
            reverse=True,
        )

        return merged[:top_k]

    def get_document(
        self,
        doc_id: str,
        tenant_id: str = "default",
    ) -> Dict[str, Any]:
        """获取文档详情"""
        self._ensure_initialized()

        # 模拟实现
        return {
            "doc_id": doc_id,
            "content": f"文档 {doc_id} 的完整内容...",
            "source": "企业知识库",
            "metadata": {"tenant_id": tenant_id},
        }

    def _mock_search(
        self, query: str, top_k: int
    ) -> List[Dict[str, Any]]:
        """模拟检索结果（数据库不可用时的兜底）"""
        mock_docs = [
            {
                "content": (
                    "企业知识管理系统采用分布式架构，支持向量检索和关键词检索的"
                    "混合检索模式。系统基于 Milvus 向量数据库和 Elasticsearch 构建。"
                ),
                "score": 0.92,
                "doc_id": "doc-001",
                "source": "IT系统说明文档",
                "metadata": {"category": "技术"},
            },
            {
                "content": (
                    "员工报销流程：1. 登录OA系统进入报销模块；2. 填写报销单并上传发票；"
                    "3. 提交部门经理审批；4. 财务审核；5. 打款到工资卡。"
                ),
                "score": 0.88,
                "doc_id": "doc-002",
                "source": "员工手册-财务报销",
                "metadata": {"category": "行政"},
            },
            {
                "content": (
                    "企业年假政策：入职满1年享有5天年假，每增加1年工龄增加1天，最多15天。"
                    "年假需提前3天申请，经部门经理批准后方可休假。"
                ),
                "score": 0.85,
                "doc_id": "doc-003",
                "source": "员工手册-休假制度",
                "metadata": {"category": "人力资源"},
            },
            {
                "content": (
                    "OA系统登录方式：使用企业邮箱账号和密码登录，网址为 oa.company.com。"
                    "忘记密码可通过邮箱找回，或联系IT支持热线 400-xxx-xxxx。"
                ),
                "score": 0.83,
                "doc_id": "doc-004",
                "source": "IT使用指南-OA系统",
                "metadata": {"category": "IT"},
            },
            {
                "content": (
                    "数据安全管理制度：员工不得泄露企业机密数据，离职需交还所有数据设备。"
                    "客户数据加密存储，访问需审批并留痕。"
                ),
                "score": 0.78,
                "doc_id": "doc-005",
                "source": "安全管理制度-数据安全",
                "metadata": {"category": "安全"},
            },
        ]
        return mock_docs[:top_k]


# 全局检索器实例
_retriever = KnowledgeBaseRetriever()


# ──────────────────────────────────────────────────────────────
# MCP 服务定义
# ──────────────────────────────────────────────────────────────

if MCP_AVAILABLE:
    mcp = FastMCP("enterprise-knowledge-base")

    @mcp.tool()
    def knowledge_search(
        query: str,
        tenant_id: str = "default",
        knowledge_base_id: str = "",
        top_k: int = 5,
        search_type: str = "hybrid",
    ) -> list:
        """
        企业知识库检索工具。

        在企业内部知识库中检索与查询相关的文档片段，
        支持向量检索、关键词检索和混合检索三种模式。

        Args:
            query: 查询文本/问题
            tenant_id: 租户 ID（多租户隔离）
            knowledge_base_id: 知识库 ID，可选，指定后仅检索该知识库
            top_k: 返回结果数量，默认 5，最多 20
            search_type: 检索类型：
                - vector: 纯向量检索（语义匹配）
                - keyword: 纯关键词检索（精确匹配）
                - hybrid: 混合检索（推荐，效果最好）

        Returns:
            检索结果列表，每项包含：
            - content: 文档片段内容
            - score: 相关性得分
            - doc_id: 文档 ID
            - source: 来源名称
            - metadata: 元数据
        """
        if search_type == "vector":
            results = _retriever.vector_search(
                query, tenant_id, knowledge_base_id, top_k)
        elif search_type == "keyword":
            results = _retriever.keyword_search(
                query, tenant_id, knowledge_base_id, top_k)
        else:  # hybrid
            results = _retriever.hybrid_search(
                query, tenant_id, knowledge_base_id, top_k)

        return results

    @mcp.tool()
    def get_document_detail(
        doc_id: str,
        tenant_id: str = "default",
    ) -> dict:
        """
        获取文档完整内容。

        当检索到的片段不足以回答问题时，
        可以调用此工具获取文档的完整内容。

        Args:
            doc_id: 文档 ID（从 knowledge_search 结果中获取）
            tenant_id: 租户 ID

        Returns:
            文档详情，包含完整内容和元数据
        """
        return _retriever.get_document(doc_id, tenant_id)

    @mcp.resource("knowledge://status")
    def get_status() -> str:
        """获取知识库服务状态"""
        return (
            f"知识库服务运行中\n"
            f"Milvus: {'已连接' if _retriever.milvus_collection else '未连接'}\n"
            f"Elasticsearch: {'已连接' if _retriever.es_client else '未连接'}\n"
            f"嵌入模型: {EMBEDDING_MODEL if _retriever.embedding_model else '未加载'}\n"
        )


# ──────────────────────────────────────────────────────────────
# 启动服务
# ──────────────────────────────────────────────────────────────

def main():
    """启动 MCP 服务"""
    if MCP_AVAILABLE:
        mcp.run()
    else:
        print("=" * 50)
        print("知识库检索 MCP 服务（Mock 模式）")
        print("=" * 50)
        print()
        print("可用工具：")
        print("  1. knowledge_search - 知识库检索")
        print("     参数: query, tenant_id, knowledge_base_id, top_k, search_type")
        print("  2. get_document_detail - 获取文档详情")
        print("     参数: doc_id, tenant_id")
        print()
        print("提示：安装 mcp SDK 后可启用完整 MCP 协议")
        print("  pip install mcp")
        print()

        # 简单的交互式测试
        while True:
            try:
                query = input("输入查询（输入 exit 退出）: ").strip()
                if query.lower() in ("exit", "quit", "q"):
                    break
                if not query:
                    continue

                results = _retriever.hybrid_search(query, top_k=3)
                print(f"\n检索到 {len(results)} 条结果：")
                for i, doc in enumerate(results, 1):
                    print(f"\n  [{i}] 得分: {doc.get('score', 0):.4f}")
                    print(f"      来源: {doc.get('source', '')}")
                    print(f"      内容: {doc.get('content', '')[:100]}...")
                print()
            except (KeyboardInterrupt, EOFError):
                print("\n再见！")
                break


if __name__ == "__main__":
    main()

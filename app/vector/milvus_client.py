# app/vector/milvus_client.py
# Milvus 向量库客户端（BGE-M3 稠密 + 稀疏混合检索）
# 包含：
#   - BGEMEmbedder: BGE-M3 本地嵌入模型单例（dense + sparse 双输出）
#   - DocumentChunk: 文档块数据类
#   - MilvusClient: Milvus 知识库客户端（连接/写入/检索/删除）

import hashlib
import time
from dataclasses import dataclass, field
from typing import Optional

from pymilvus import (
    MilvusClient,
    AnnSearchRequest,
    WeightedRanker,
)

from app.config import get_settings, get_abs_path
from app.core.logger import get_logger
from app.core.exceptions import MilvusConnectionError

logger = get_logger(__name__)

settings = get_settings()


# ============================================================
# BGE-M3 本地嵌入模型（进程内单例，dense + sparse 双输出）
# ============================================================

class BGEMEmbedder:
    """BGE-M3 本地嵌入模型单例。
    一次推理同时输出：
      - dense 向量（1024 维浮点数组，用于语义相似度检索）
      - sparse 向量（{token_id: weight} 字典，用于关键词精确检索）

    用法：
        embedder = BGEMEmbedder.get_instance()
        dense, sparse = embedder.encode_query("什么是 Spring IOC？")
    """

    _instance: Optional["BGEMEmbedder"] = None

    def __init__(self):
        from FlagEmbedding import BGEM3FlagModel

        model_path = get_abs_path(settings.bge_m3_model_path)
        logger.info("bge_m3.loading", model_path=model_path)

        # fp16 只能在 CUDA 上启用，CPU 用 fp32
        import torch
        use_fp16 = torch.cuda.is_available()

        self._model = BGEM3FlagModel(
            model_name_or_path=model_path,
            use_fp16=use_fp16,
        )
        logger.info("bge_m3.loaded", use_fp16=use_fp16)

    @classmethod
    def get_instance(cls) -> "BGEMEmbedder":
        """获取单例（首次调用时加载模型，后续复用）"""
        if cls._instance is None:
            cls._instance = BGEMEmbedder()
        return cls._instance

    def encode(
        self,
        texts: list[str],
        batch_size: int = 12,
    ) -> tuple[list[list[float]], list[dict]]:
        """批量编码文本，同时返回 dense 和 sparse 两种向量。

        Args:
            texts:      待编码的文本列表
            batch_size: 单次推理批大小

        Returns:
            (dense_vecs, sparse_vecs)
            dense_vecs:  list of 1024-dim float 稠密向量
            sparse_vecs: list of {token_id: weight} 稀疏向量字典
        """
        output = self._model.encode(
            texts,
            batch_size=batch_size,
            max_length=8192,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        # numpy → Python 原生类型，便于序列化
        dense_vecs = output["dense_vecs"].tolist()
        sparse_vecs = [
            {int(k): float(v) for k, v in d.items()}
            for d in output["lexical_weights"]
        ]
        return dense_vecs, sparse_vecs

    def encode_query(self, text: str) -> tuple[list[float], dict]:
        """编码单条查询，返回 (dense_vec, sparse_vec)。"""
        dense_list, sparse_list = self.encode([text], batch_size=1)
        return dense_list[0], sparse_list[0]


# ============================================================
# 数据类：DocumentChunk（写入 Milvus 的数据结构）
# ============================================================

@dataclass
class DocumentChunk:
    """准备写入 Milvus 的单个文档块，字段与 Milvus Schema 一一对应。"""
    id: str                      # 全局唯一 ID（MD5）
    content: str                 # chunk 文本内容
    embedding: list[float]       # Dense 向量（BGE-M3，1024 维）
    sparse_embedding: dict       # Sparse 向量 {token_id: weight}
    document_id: str             # 所属文档 ID
    source_name: str             # 来源标注（如 "产品文档>第3章"）
    chunk_type: str = "text"     # "text" / "code" / "table"
    chunk_index: int = 0         # 在文档中的分块序号
    tenant_id: str = "tenant_default"  # 租户 ID（多租户隔离）
    updated_at: int = field(
        default_factory=lambda: int(time.time()))  # 更新时间戳


def generate_chunk_id(content: str, document_id: str, chunk_index: int) -> str:
    """生成 chunk 全局唯一 ID（MD5）。
    内容 + 位置不变则 ID 不变，便于幂等重建。"""
    raw = f"{document_id}_{chunk_index}_{content[:50]}"
    return hashlib.md5(raw.encode()).hexdigest()


# ============================================================
# Milvus 向量库客户端
# ============================================================

class MilvusVectorClient:
    """Milvus 知识库客户端（MilvusClient 版）。

    单 Collection 设计，按 tenant_id 字段过滤实现多租户隔离。
    单例连接：整个进程只创建一次 MilvusClient 连接。
    """

    _client: Optional["MilvusClient"] = None
    _collection_loaded: bool = False

    # 检索配置
    VECTOR_TOP_K = 10               # 向量召回数量
    HIGH_CONFIDENCE_THRESHOLD = 0.75  # 相关性概率阈值
    ANN_EF = 64                      # HNSW 搜索候选集大小

    def __init__(self, collection_name: Optional[str] = None):
        """
        Args:
            collection_name: 集合名，默认使用配置中的值
        """
        self.collection_name = (
            collection_name or settings.milvus_collection_name
        )

        # ── 单例连接：整个进程只创建一次 MilvusClient ──
        if MilvusVectorClient._client is None:
            uri = f"http://{settings.milvus_host}:{settings.milvus_port}"
            try:
                # 先用 default database 连接，确保目标 database 存在
                _tmp_client = MilvusClient(uri=uri)
                existing_dbs = _tmp_client.list_databases()
                if settings.milvus_db_name not in existing_dbs:
                    logger.info(
                        "milvus.database_creating",
                        db_name=settings.milvus_db_name,
                    )
                    _tmp_client.create_database(settings.milvus_db_name)
                    logger.info(
                        "milvus.database_created",
                        db_name=settings.milvus_db_name,
                    )
                _tmp_client.close()

                # 再用目标 database 连接
                MilvusVectorClient._client = MilvusClient(
                    uri=uri,
                    db_name=settings.milvus_db_name,
                )
                logger.info(
                    "milvus.connected",
                    uri=uri,
                    db_name=settings.milvus_db_name,
                )
            except Exception as e:
                raise MilvusConnectionError(
                    f"Milvus 连接失败: {e}",
                    module="vector",
                    details={"uri": uri, "db": settings.milvus_db_name},
                ) from e

        # ── 加载集合到内存 ──
        self._ensure_collection_loaded()

    def _ensure_collection_loaded(self) -> None:
        """确保集合已加载到内存（只加载一次）。"""
        if not MilvusVectorClient._collection_loaded:
            try:
                self.client.load_collection(self.collection_name)
                MilvusVectorClient._collection_loaded = True
                logger.info(
                    "milvus.collection_loaded",
                    collection=self.collection_name,
                )
            except Exception as e:
                logger.warning(
                    "milvus.collection_load_failed",
                    collection=self.collection_name,
                    error=str(e),
                )
                # 集合可能尚未创建，不阻断启动，调用时再处理

    @property
    def client(self) -> MilvusClient:
        """获取 Milvus 客户端实例（便捷属性）。"""
        return MilvusVectorClient._client

    # ── 写入：批量 Upsert ────────────────────────────────

    def upsert_chunks(self, chunks: list[DocumentChunk]) -> int:
        """批量写入文档块（Upsert：主键存在则更新，不存在则插入）。

        Args:
            chunks: DocumentChunk 列表

        Returns:
            写入的 chunk 数量
        """
        if not chunks:
            return 0

        data = [
            {
                "id": c.id,
                "embedding": c.embedding,
                "sparse_embedding": c.sparse_embedding,
                "content": c.content[:4096],
                "chunk_index": c.chunk_index,
                "document_id": c.document_id,
                "tenant_id": c.tenant_id,
                "source_name": c.source_name,
                "chunk_type": c.chunk_type,
                "updated_at": c.updated_at,
            }
            for c in chunks
        ]

        self.client.upsert(
            collection_name=self.collection_name,
            data=data,
        )
        logger.info(
            "milvus.chunks_upserted",
            count=len(chunks),
            collection=self.collection_name,
        )
        return len(chunks)

    # ── 删除 ────────────────────────────────────────────

    def delete_by_document(self, document_id: str) -> None:
        """删除指定文档的所有 chunk。"""
        safe_id = document_id.replace('"', '\\"')
        self.client.delete(
            collection_name=self.collection_name,
            filter=f'document_id == "{safe_id}"',
        )
        logger.info(
            "milvus.document_deleted",
            document_id=document_id,
            collection=self.collection_name,
        )

    def delete_by_id(self, chunk_id: str) -> None:
        """按 ID 删除单个 chunk。"""
        self.client.delete(
            collection_name=self.collection_name,
            ids=[chunk_id],
        )

    # ── 混合检索（Dense + Sparse） ──────────────────────

    def hybrid_search(
        self,
        query_embedding: list[float],
        query_sparse: dict,
        top_k: int = 10,
        tenant_id: Optional[str] = None,
        extra_filters: Optional[str] = None,
    ) -> list[dict]:
        """Hybrid 混合检索（Dense + Sparse → WeightedRanker 融合）。

        两路结果在 Milvus 服务端并行检索，融合后返回。

        Args:
            query_embedding: Dense Query 向量（1024 维）
            query_sparse:    Sparse Query 向量 {token_id: weight}
            top_k:           返回数量
            tenant_id:       租户 ID（用于多租户隔离过滤）
            extra_filters:   额外的 Milvus bool 表达式

        Returns:
            候选文档列表，每项含 "content" / "score" / "metadata"
        """
        # 构建过滤表达式
        filters = None
        filter_parts = []

        if tenant_id:
            safe_tenant = tenant_id.replace('"', '\\"')
            filter_parts.append(f'tenant_id == "{safe_tenant}"')

        if extra_filters:
            filter_parts.append(extra_filters)

        if filter_parts:
            filters = " and ".join(filter_parts)

        try:
            # ── Dense ANN 检索请求 ──
            dense_req = AnnSearchRequest(
                data=[query_embedding],
                anns_field="embedding",
                param={
                    "metric_type": "COSINE",
                    "params": {"ef": self.ANN_EF},
                },
                limit=top_k,
                expr=filters,
            )

            # ── Sparse 关键词检索请求 ──
            sparse_req = AnnSearchRequest(
                data=[query_sparse],
                anns_field="sparse_embedding",
                param={"metric_type": "IP"},
                limit=top_k,
                expr=filters,
            )

            # 返回字段
            output_fields = [
                "content", "source_name", "chunk_type",
                "document_id", "chunk_index",
            ]

            # ── WeightedRanker 融合 ──
            # Dense 权重 0.7，Sparse 权重 0.3
            results = self.client.hybrid_search(
                collection_name=self.collection_name,
                reqs=[dense_req, sparse_req],
                ranker=WeightedRanker(0.7, 0.3),
                limit=top_k,
                output_fields=output_fields,
            )

            # 解析结果
            candidates = []
            for hit in results[0]:
                candidates.append({
                    "content": hit.get("content") or "",
                    "score": hit.get("distance") or 0.0,
                    "metadata": {
                        "source_name": hit.get("source_name") or "",
                        "chunk_type": hit.get("chunk_type") or "text",
                        "document_id": hit.get("document_id") or "",
                        "chunk_index": hit.get("chunk_index") or 0,
                    },
                })

            logger.info(
                "milvus.hybrid_search_done",
                candidates=len(candidates),
                collection=self.collection_name,
            )
            return candidates

        except Exception as e:
            logger.error(
                "milvus.hybrid_search_failed",
                error=str(e),
                collection=self.collection_name,
            )
            return []

    # ── 纯向量检索（简化版） ─────────────────────────────

    def dense_search(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        tenant_id: Optional[str] = None,
    ) -> list[dict]:
        """纯 Dense 向量检索（不使用稀疏向量）。"""
        filters = None
        if tenant_id:
            safe_tenant = tenant_id.replace('"', '\\"')
            filters = f'tenant_id == "{safe_tenant}"'

        try:
            results = self.client.search(
                collection_name=self.collection_name,
                data=[query_embedding],
                anns_field="embedding",
                search_params={
                    "metric_type": "COSINE",
                    "params": {"ef": self.ANN_EF},
                },
                limit=top_k,
                output_fields=[
                    "content", "source_name", "chunk_type",
                    "document_id", "chunk_index",
                ],
                filter=filters,
            )

            candidates = []
            for hit in results[0]:
                candidates.append({
                    "content": hit.get("entity", {}).get("content", ""),
                    "score": hit.get("distance", 0.0),
                    "metadata": {
                        "source_name":
                            hit.get("entity", {}).get("source_name", ""),
                        "chunk_type":
                            hit.get("entity", {}).get("chunk_type", "text"),
                        "document_id":
                            hit.get("entity", {}).get("document_id", ""),
                        "chunk_index":
                            hit.get("entity", {}).get("chunk_index", 0),
                    },
                })

            logger.info(
                "milvus.dense_search_done",
                candidates=len(candidates),
            )
            return candidates

        except Exception as e:
            logger.error("milvus.dense_search_failed", error=str(e))
            return []

    # ── 集合管理 ────────────────────────────────────────

    def create_collection(self, dim: int = 1024) -> None:
        """创建知识库集合（如果不存在）。

        Args:
            dim: 稠密向量维度（BGE-M3 为 1024）
        """
        from pymilvus import DataType

        if self.client.has_collection(self.collection_name):
            logger.info(
                "milvus.collection_exists",
                collection=self.collection_name,
            )
            return

        # 创建集合 schema
        schema = self.client.create_schema(
            auto_id=False,
            enable_dynamic_field=True,
        )
        schema.add_field(
            field_name="id",
            datatype=DataType.VARCHAR,
            max_length=64,
            is_primary=True,
        )
        schema.add_field(
            field_name="embedding",
            datatype=DataType.FLOAT_VECTOR,
            dim=dim,
        )
        schema.add_field(
            field_name="sparse_embedding",
            datatype=DataType.SPARSE_FLOAT_VECTOR,
        )
        schema.add_field(
            field_name="content",
            datatype=DataType.VARCHAR,
            max_length=4096,
        )
        schema.add_field(
            field_name="document_id",
            datatype=DataType.VARCHAR,
            max_length=128,
        )
        schema.add_field(
            field_name="source_name",
            datatype=DataType.VARCHAR,
            max_length=256,
        )
        schema.add_field(
            field_name="chunk_type",
            datatype=DataType.VARCHAR,
            max_length=32,
        )
        schema.add_field(
            field_name="chunk_index",
            datatype=DataType.INT64,
        )
        schema.add_field(
            field_name="tenant_id",
            datatype=DataType.VARCHAR,
            max_length=128,
        )
        schema.add_field(
            field_name="updated_at",
            datatype=DataType.INT64,
        )

        # 创建索引参数
        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name="embedding",
            index_type="AUTOINDEX",
            metric_type="COSINE",
        )
        index_params.add_index(
            field_name="sparse_embedding",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP",
        )
        index_params.add_index(
            field_name="tenant_id",
            index_type="Trie",
        )

        # 创建集合
        self.client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
        )

        logger.info(
            "milvus.collection_created",
            collection=self.collection_name,
            dim=dim,
        )

    def drop_collection(self) -> None:
        """删除集合（慎用！）"""
        self.client.drop_collection(self.collection_name)
        MilvusVectorClient._collection_loaded = False
        logger.warning(
            "milvus.collection_dropped",
            collection=self.collection_name,
        )


if __name__ == '__main__':
    # 测试：创建集合（需要 Milvus 服务运行）
    try:
        client = MilvusVectorClient()
        client.create_collection()
        print("集合创建成功")
    except Exception as e:
        print(f"操作失败: {e}")

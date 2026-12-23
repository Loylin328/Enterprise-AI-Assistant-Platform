# app/core/reranker.py
# BGE-Reranker 精排服务（单例懒加载）。
# 对召回的候选文档进行 CrossEncoder 交叉编码精排，
# 输出 [0, 1] 的相关性概率。

from dataclasses import dataclass
from typing import Optional
import torch
from sentence_transformers import CrossEncoder

from app.config import get_settings, get_abs_path
from app.core.logger import get_logger

logger = get_logger(__name__)

# 截断过长文档，防止超出 CrossEncoder 的最大输入长度限制
# max_length=512 tokens，1200 字符约对应 512 tokens，留有安全余量
RERANK_MAX_INPUT_CHARS = 1200


@dataclass
class RankedDocument:
    """精排后的单个文档结果数据类。
    用于在内部模块间传递精排结果，保持数据结构的一致性。"""
    content: str           # 文档文本内容
    score: float           # BGE-Reranker 输出的相关性概率 [0, 1]
    original_index: int    # 在原始召回列表中的位置索引（从 0 开始）
    metadata: dict         # 来源元数据（如 source_name / chunk_type 等）


class BGEReranker:
    """BGE-Reranker 精排服务（单例模式）。

    核心作用：
    对 Hybrid（混合检索）召回的候选文档进行 CrossEncoder 交叉编码精排。
    CrossEncoder 模型默认经过 Sigmoid 激活，直接输出 [0, 1] 的相关性概率。

    用法示例：
        reranker = BGEReranker.get_instance()
        docs, confidence = reranker.rerank_with_confidence(
            query="什么是 Spring IOC？",
            documents=candidates,
            top_k=3,
        )
    """

    _instance: Optional["BGEReranker"] = None

    def __init__(self):
        model_path = get_abs_path(get_settings().reranker_model_path)
        # 自动检测设备：优先 CUDA GPU 加速，否则回退到 CPU
        device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info("reranker.loading", model_path=model_path, device=device)

        # 初始化 CrossEncoder，限制最大序列长度为 512 tokens
        self._model = CrossEncoder(
            model_path,
            device=device,
            max_length=512,
            # 强制 transformers 直接在 CPU 上分配真实权重，跳过 meta device
            automodel_args={"low_cpu_mem_usage": False},
        )
        logger.info(
            "reranker.loaded",
            model_path=model_path,
            device=device,
            max_length=512,
        )

    @classmethod
    def get_instance(cls) -> "BGEReranker":
        """获取 Reranker 单例（懒加载）。
        首次调用时触发模型加载，后续调用直接返回已加载的实例，
        避免重复加载模型导致显存溢出或内存浪费。"""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def rerank_with_confidence(
        self,
        query: str,
        documents: list[dict],
        top_k: int = 3,
    ) -> tuple[list[RankedDocument], float]:
        """执行精排并返回 Top-K 结果及置信度。

        Args:
            query:     用户输入的原始 Query
            documents: 候选文档列表，每项必须包含 "content" 字段
            top_k:     返回的相关性最高的文档数量，默认 3

        Returns:
            (ranked_docs, confidence):
            - ranked_docs:  按相关性分数降序排列的 RankedDocument 列表
            - confidence:   Top-1 文档的 BGE 相关性概率 [0, 1]
                            ≥ 0.75 → 高置信度，直接走 LLM 生成回答
                            < 0.75 → 低置信度，触发兜底或提示用户澄清
        """
        if not documents:
            return [], 0.0

        # 构造 CrossEncoder 输入对：(query, document)
        pairs = [
            (query, (doc.get("content") or "")[:RERANK_MAX_INPUT_CHARS])
            for doc in documents
        ]

        # 批量推理：predict() 直接输出 [0, 1] 概率
        scores: list[float] = self._model.predict(pairs).tolist()

        # 将原始文档与精排分数绑定，并按分数降序排序
        ranked = sorted(
            [
                RankedDocument(
                    content=documents[i].get("content", ""),
                    score=scores[i],
                    original_index=i,
                    metadata=documents[i].get("metadata", {}),
                )
                for i in range(len(documents))
            ],
            key=lambda x: x.score,
            reverse=True,
        )

        # 截取 Top-K 结果
        top_results = ranked[:top_k]
        confidence = top_results[0].score if top_results else 0.0

        logger.info(
            "reranker.done",
            candidates=len(documents),
            top_k=top_k,
            confidence=round(confidence, 4),
        )
        return top_results, confidence


# ── 模块级便捷函数 ───────────────────────────────────────

def get_reranker() -> BGEReranker:
    """获取 BGEReranker 单例（懒加载）"""
    return BGEReranker.get_instance()


if __name__ == '__main__':
    # 测试运行
    reranker = BGEReranker.get_instance()
    candidates = [
        {"content": "Python 是一种解释型、面向对象的编程语言。",
         "metadata": {"source": "Python教程"}},
        {"content": "Java 是一种编译型、面向对象的编程语言。",
         "metadata": {"source": "Java教程"}},
    ]
    docs, conf = reranker.rerank_with_confidence(
        query="Python 是什么？", documents=candidates, top_k=2
    )
    print(f"置信度: {conf:.4f}")
    for i, doc in enumerate(docs):
        print(f"[{i+1}] score={doc.score:.4f} | {doc.content[:50]}")

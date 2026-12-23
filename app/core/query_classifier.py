# app/core/query_classifier.py
# MiniLM Query 二分类器：general / specialized
# general: 通用问题，LLM 直接回答即可
# specialized: 专业/领域问题，需要检索知识库
# 单例懒加载模式

import json
import random
import torch
from pathlib import Path
from typing import Any, Optional

from app.config import get_settings, get_abs_path
from app.core.logger import get_logger

logger = get_logger(__name__)

# general 侧置信度阈值设为 0.85，原因：
# 专业问题被误判为通用问题的代价更高——LLM 会用自身知识回答，
# 可能与领域内容矛盾。宁可多走一次 RAG，不要漏掉领域相关问题。
GENERAL_CONFIDENCE_THRESHOLD = 0.85


class QueryClassifier:
    """
    Query 二分类器：general / specialized。

    训练阶段：
        qc = QueryClassifier(train_model=True)
        qc.train("training_data.jsonl", output_dir="models/classifier")

    推理阶段（默认）：
        qc = QueryClassifier.get_instance()
        label, conf = qc.classify("什么是 Spring IOC？")
    """

    _instance: Optional["QueryClassifier"] = None

    def __init__(self, train_model: bool = False):
        """
        Args:
            train_model: 是否训练模式。
                False（默认）: 加载微调模型，用于推理
                True: 加载基座 MiniLM，用于训练
        """
        if train_model:
            # 训练模式：加载基座模型
            self.model_path = get_abs_path(
                get_settings().classifier_model_path)
            logger.info("query_classifier.training_mode")
        else:
            # 推理模式：直接加载基座模型（无微调版本时用基座做 zero-shot 分类）
            self.model_path = get_abs_path(
                get_settings().classifier_model_path)
            logger.info("query_classifier.inference_mode")

        # 自动检测设备：0=cuda:0, -1=cpu
        device = 0 if torch.cuda.is_available() else -1

        from transformers import pipeline as hf_pipeline
        self._pipeline: Any = hf_pipeline(
            task="text-classification",
            model=self.model_path,
            device=device,
            top_k=None,          # 返回全部标签分数
            truncation=True,     # 超出 max_length 自动截断
            max_length=128,      # Query 分类用不到长文本
            # 绕过 SDPA 的 meta tensor bug
            model_kwargs={"attn_implementation": "eager"},
        )

        logger.info(
            "query_classifier.loaded",
            model_path=self.model_path,
            device=device,
        )

    @classmethod
    def get_instance(cls) -> "QueryClassifier":
        """获取单例（首次调用时懒加载）"""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # ── 训练 ─────────────────────────────────────────────────

    def train(
        self,
        data_path: str,
        output_dir: Optional[str] = None,
        epochs: int = 8,
        batch_size: int = 64,
        lr: float = 2e-5,
        max_length: int = 128,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        seed: int = 42,
    ) -> None:
        """
        微调基座模型，训练完自动保存到 output_dir。

        Args:
            data_path:  训练数据路径（JSONL，每行 {"text": ..., "label": "general/specialized"}）
            output_dir: 微调模型保存目录
            epochs:     训练轮数
            batch_size: 训练批大小
            lr:         学习率
            max_length: Token 最大长度
            val_ratio:  验证集比例
            test_ratio: 测试集比例
            seed:       随机种子
        """
        output_dir = output_dir or get_abs_path(
            "app/models/classifier/query-classifier-finetuned")

        import numpy as np
        from datasets import Dataset
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            EarlyStoppingCallback,
            Trainer,
            TrainingArguments,
            set_seed,
        )
        set_seed(seed)

        # ── 标签映射 ──
        LABEL2ID = {"general": 0, "specialized": 1}
        ID2LABEL = {0: "general", 1: "specialized"}

        # ── Tokenizer + Model ──
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, use_fast=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_path,
            num_labels=2,
            label2id=LABEL2ID,
            id2label=ID2LABEL,
            ignore_mismatched_sizes=True,
        )

        # ── 加载数据 ──
        rows = self._load_jsonl(data_path)
        logger.info(
            "query_classifier.train_data_loaded",
            total=len(rows),
            general=sum(1 for r in rows if r["label"] == "general"),
            specialized=sum(1 for r in rows if r["label"] == "specialized"),
        )

        train_rows, val_rows, test_rows = self._stratified_split(
            rows, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed
        )

        # ── 数据集处理 ──
        def to_dataset(rows_: list[dict]) -> Dataset:
            return Dataset.from_dict({
                "text": [r["text"] for r in rows_],
                "label": [LABEL2ID[r["label"]] for r in rows_],
            })

        def tokenize(batch):
            return tokenizer(
                batch["text"], truncation=True, max_length=max_length
            )

        train_ds = to_dataset(train_rows).map(
            tokenize, batched=True, remove_columns=["text"])
        val_ds = to_dataset(val_rows).map(
            tokenize, batched=True, remove_columns=["text"])
        test_ds = to_dataset(test_rows).map(
            tokenize, batched=True, remove_columns=["text"])

        logger.info(
            "query_classifier.split",
            train=len(train_rows), val=len(val_rows), test=len(test_rows)
        )

        # ── 评估指标 ──
        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            preds = np.argmax(logits, axis=-1)
            acc = accuracy_score(labels, preds)
            _, _, f1, _ = precision_recall_fscore_support(
                labels, preds, average="macro", zero_division=0
            )
            return {"accuracy": float(acc), "f1_macro": float(f1)}

        # ── TrainingArguments ──
        use_cuda = torch.cuda.is_available()
        checkpoint_dir = str(Path(output_dir) / "_checkpoints")

        train_args = TrainingArguments(
            output_dir=checkpoint_dir,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1_macro",
            greater_is_better=True,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size * 2,
            learning_rate=lr,
            warmup_ratio=0.1,
            weight_decay=0.01,
            save_total_limit=2,
            logging_steps=20,
            fp16=use_cuda,
            report_to="none",
            seed=seed,
        )

        trainer = Trainer(
            model=model,
            args=train_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            tokenizer=tokenizer,
            data_collator=DataCollatorWithPadding(tokenizer),
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        )

        # ── 训练 + 测试集评估 ──
        trainer.train()
        test_metrics = trainer.evaluate(test_ds)
        logger.info(
            "query_classifier.test_metrics",
            **{k: round(v, 4) for k, v in test_metrics.items()
               if k.startswith("eval_")}
        )

        # ── 保存模型 ──
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        trainer.save_model(output_dir)
        tokenizer.save_pretrained(output_dir)
        logger.info("query_classifier.saved", output_dir=output_dir)
        print(f"\n微调完成，模型保存到：{output_dir}")

    # ── 推理 ─────────────────────────────────────────────────

    def classify(self, text: str) -> tuple[str, float]:
        """
        对 query 做 general / specialized 二分类。

        Returns:
            (label, confidence)
            label:      "general" 或 "specialized"
            confidence: 对应标签的置信度 [0, 1]

        分类规则：
            P(general) >= 0.85 → ("general", P(general))
            其余               → ("specialized", 1 - P(general))
        """
        raw_outputs: list[dict] = self._pipeline(text)[0]

        # 从结果中找 general 标签的分数
        general_score = None
        for item in raw_outputs:
            if item["label"] == "general":
                general_score = item["score"]
                break
            elif item["label"] == "LABEL_0":
                general_score = item["score"]
                break

        # 如果找不到 general 标签，保守返回 specialized
        if general_score is None:
            logger.warning(
                "query_classifier.label_not_found",
                labels=[item["label"] for item in raw_outputs],
            )
            return "specialized", 0.5

        # 分类决策
        if general_score >= GENERAL_CONFIDENCE_THRESHOLD:
            label, confidence = "general", general_score
        else:
            label, confidence = "specialized", 1.0 - general_score

        logger.info(
            "query_classifier.result",
            text_preview=text[:50],
            label=label,
            confidence=round(confidence, 4),
        )
        return label, confidence

    # ── 私有工具方法 ─────────────────────────────────────────

    @staticmethod
    def _load_jsonl(path: str) -> list[dict]:
        """从 JSONL 文件读取训练数据，逐行校验 text 和 label"""
        LABEL2ID = {"general": 0, "specialized": 1}
        rows: list[dict] = []
        with open(path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                text = (obj.get("text") or "").strip()
                label = obj.get("label")
                if not text:
                    raise ValueError(f"第 {line_no} 行 text 为空")
                if label not in LABEL2ID:
                    raise ValueError(
                        f"第 {line_no} 行 label 非法: {label!r}")
                rows.append({"text": text, "label": label})
        if not rows:
            raise ValueError(f"训练数据为空：{path}")
        return rows

    @staticmethod
    def _stratified_split(
        rows: list[dict],
        val_ratio: float,
        test_ratio: float,
        seed: int,
    ) -> tuple[list[dict], list[dict], list[dict]]:
        """按标签做分层切分，保证训练/验证/测试集里每类比例一致"""
        random.seed(seed)
        buckets: dict[str, list[dict]] = {}
        for row in rows:
            buckets.setdefault(row["label"], []).append(row)

        train_rows, val_rows, test_rows = [], [], []
        for label, group in buckets.items():
            random.shuffle(group)
            n = len(group)
            n_test = max(1, int(n * test_ratio))
            n_val = max(1, int(n * val_ratio))
            test_rows.extend(group[:n_test])
            val_rows.extend(group[n_test:n_test + n_val])
            train_rows.extend(group[n_test + n_val:])

        random.shuffle(train_rows)
        return train_rows, val_rows, test_rows


# ── 模块级便捷函数 ───────────────────────────────────────

_classifier: Optional[QueryClassifier] = None


def get_query_classifier() -> QueryClassifier:
    """获取 QueryClassifier 单例（懒加载）"""
    global _classifier
    if _classifier is None:
        _classifier = QueryClassifier.get_instance()
    return _classifier


if __name__ == '__main__':
    # 测试运行
    qc = QueryClassifier.get_instance()

    test_cases = [
        ("什么是 Python？", "general"),
        ("HTTP 和 HTTPS 的区别？", "general"),
        ("本系统的知识库如何导入？", "specialized"),
        ("如何配置数据库连接？", "specialized"),
    ]

    print(f"{'Query':<30} {'预期':<12} {'预测':<12} {'置信度'}")
    print("-" * 65)
    for text, expected in test_cases:
        label, conf = qc.classify(text)
        mark = "OK" if label == expected else "??"
        print(f"{text:<30} {expected:<12} {label:<12} {conf:.4f}  {mark}")

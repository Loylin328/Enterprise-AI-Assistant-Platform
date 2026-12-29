"""评测脚本公共工具。"""

import json
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx

BASE_URL = os.getenv("EVAL_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
TENANT_ID = "tenant_default"


def configure_base_url(argv: Optional[List[str]] = None) -> None:
    """支持命令行首参数覆盖服务地址：python eval_xxx.py http://127.0.0.1:8005"""
    global BASE_URL
    argv = argv if argv is not None else sys.argv
    if len(argv) > 1 and argv[1].startswith(("http://", "https://")):
        BASE_URL = argv[1].rstrip("/")

SAMPLE_RESUME = """张伟
电话：13800138000  邮箱：zhangwei@example.com
应聘岗位：后端开发工程师

【教育背景】
2018.09 - 2022.06  华东理工大学  计算机科学与技术  本科
GPA 3.6/4.0

【专业技能】
- 编程语言：Python（熟练）、Java（熟悉）、SQL
- 后端框架：FastAPI、Spring Boot、LangGraph、LangChain
- 数据库与中间件：PostgreSQL、Redis、Milvus、RocketMQ
- 工程工具：Docker、Git、Linux、Prometheus

【工作经历】
2022.07 - 至今  某科技有限公司  后端开发工程师
- 负责企业知识库问答服务开发，基于 FastAPI + LangGraph 搭建多智能体编排
- 设计 Milvus 混合检索链路，接入 BGE-M3 与 Reranker，问答准确率提升 18%
- 优化接口性能，P95 时延从 1.2s 降低到 420ms
- 负责服务降级与重试机制建设，线上故障率下降 35%

【项目经历】
项目一：企业智能问答平台（2023.01 - 2024.06）
角色：后端负责人
技术栈：Python、FastAPI、LangGraph、Milvus、PostgreSQL
项目描述：面向企业内部制度问答场景，实现问题分类、HyDE、多查询改写、
混合检索与精排重排，支持多租户隔离与流式输出。
量化亮点：日均调用 3 万次，Top-3 命中率 86%，P95 时延 420ms。

项目二：招聘初筛与 AI 初面系统（2024.07 - 2025.03）
角色：核心开发
技术栈：LangGraph、PostgreSQL、Redis
项目描述：实现 PDF 简历解析、六维度并行评分、阈值过滤及五阶段 AI 初面，
支持人工审核与批改降级。
量化亮点：单份简历处理时间由 25s 缩短到 8s，效率提升 68%。

【自我评价】
4 年后端开发经验，熟悉 Python 与分布式系统设计，有较大并发服务优化经验。
"""


def api(
    method: str,
    path: str,
    json_body: Optional[Dict[str, Any]] = None,
    timeout: float = 180.0,
) -> Tuple[int, Any]:
    """调用 HTTP 接口，返回 (status_code, body_json_or_text)。"""
    url = f"{BASE_URL}{path}"
    with httpx.Client(timeout=timeout, trust_env=False) as client:
        resp = client.request(method, url, json=json_body)
    try:
        body = resp.json()
    except Exception:
        body = resp.text
    return resp.status_code, body


class EvalRunner:
    """收集评测结果并输出汇总。"""

    def __init__(self, name: str):
        self.name = name
        self.results: List[Dict[str, Any]] = []
        self.started = time.perf_counter()

    def check(self, name: str, passed: bool, detail: str = "") -> bool:
        self.results.append({"name": name, "passed": bool(passed), "detail": detail})
        mark = "PASS" if passed else "FAIL"
        print(f"[{mark}] {name}" + (f" — {detail}" if detail else ""))
        return bool(passed)

    def summary(self) -> int:
        passed = sum(1 for r in self.results if r["passed"])
        total = len(self.results)
        elapsed = time.perf_counter() - self.started
        print(f"\n== {self.name}: {passed}/{total} passed in {elapsed:.1f}s ==")
        failed = [r for r in self.results if not r["passed"]]
        for r in failed:
            print(f"  FAILED: {r['name']} — {r['detail']}")
        return 0 if passed == total and total > 0 else 1


def p95(values: List[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, int(__import__("math").ceil(0.95 * len(ordered))) - 1))
    return ordered[idx]


def latency_stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"count": 0, "median": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0, "mean": 0.0}
    return {
        "count": len(values),
        "median": round(statistics.median(values), 3),
        "p95": round(p95(values), 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
        "mean": round(statistics.mean(values), 3),
    }

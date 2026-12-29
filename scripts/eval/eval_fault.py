"""评测套件③：服务异常与降级

在进程内模拟依赖异常（不依赖外部服务），验证：
- 请求重试：失败 N 次后自动重试成功
- 熔断器：连续失败达到阈值后打开熔断，拒绝后续请求
- 简历初筛：LLM 全部失败时六维度降级为 60 分并标记 fallback，流程不中断
- 培训考核：主观题/实操题 LLM 评审失败时按规则降级并转人工复核，
  客观题仍正常判分（故障隔离）
- 知识问答：向量检索（Milvus/Embedding）异常时降级为 LLM 直答

用法：python scripts/eval/eval_fault.py
"""

import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.eval.common import EvalRunner, TENANT_ID  # noqa: E402


async def run() -> int:
    ev = EvalRunner("服务异常与降级")

    # ── 1. 请求重试 ──────────────────────────────────────────
    import app.core.retry as retry_mod
    from app.core.exceptions import LLMAPIError
    from app.core.retry import with_retry

    old_delays = retry_mod.RETRY_DELAYS
    retry_mod.RETRY_DELAYS = [0.0, 0.0]
    attempts = {"n": 0}

    @with_retry(module="qa")
    async def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise LLMAPIError("模拟网络抖动")
        return "recovered"

    try:
        result = await flaky()
        ev.check("请求重试：失败2次后第3次成功",
                 result == "recovered" and attempts["n"] == 3,
                 f"attempts={attempts['n']}, result={result}")
    finally:
        retry_mod.RETRY_DELAYS = old_delays

    # ── 2. 熔断器 ────────────────────────────────────────────
    from app.orchestrator import CircuitBreaker

    cb = CircuitBreaker(failure_threshold=3, timeout=60)
    for _ in range(3):
        cb.record_failure()
    ev.check("熔断器：连续失败达到阈值后打开",
             cb.state == "OPEN" and not cb.can_execute(),
             f"state={cb.state}, can_execute={cb.can_execute()}")

    # ── 3. 简历初筛 LLM 全部失败 → 六维降级 ─────────────────
    from app.orchestrator import run_resume_agent

    with patch("app.agents.resume.nodes._get_llm",
               side_effect=RuntimeError("LLM 服务不可用")):
        res = await run_resume_agent(
            resume_id="resume_fault_001",
            user_id="eval_user",
            target_position="后端开发工程师",
            tenant_id=TENANT_ID,
            resume_text="张伟，3年后端开发经验，熟悉 Python、FastAPI、Milvus。",
        )
    dims = res.get("dimension_scores") or []
    ev.check("简历初筛 LLM 失败时六维降级不中断",
             len(dims) == 6
             and all(d.get("fallback_used") for d in dims)
             and float(res.get("final_score", 0)) == 60.0,
             f"dims={len(dims)}, final_score={res.get('final_score')}, "
             f"all_fallback={all(d.get('fallback_used') for d in dims)}")

    # ── 4. 考核 LLM 失败 → 主观/实操降级转人工复核 ──────────
    from app.langgraph_adapter import exam_submit, exam_result

    answers = [
        {"question_id": "q_obj", "type": "single_choice",
         "content": "Python 解释器默认后缀？", "correct_answer": "A",
         "answer": "A", "max_score": 10, "knowledge_tag": "Python"},
        {"question_id": "q_subj", "type": "essay",
         "content": "简述 RAG 的流程。",
         "correct_answer": "检索文档，再生成答案。",
         "answer": "先检索相关文档，再把文档交给大模型生成回答。",
         "max_score": 20, "knowledge_tag": "RAG"},
        {"question_id": "q_prac", "type": "practical",
         "content": "实现 caesar_encrypt(s, n)。",
         "reference_solution": "def caesar_encrypt(s, n):\n    return ''.join(chr(ord(c)+n) for c in s)",
         "test_cases": [{"input": ["abc", 1], "expected": "bcd"}],
         "code": "def caesar_encrypt(s, n):\n    return ''.join(chr(ord(c)+n) for c in s)",
         "max_score": 20, "knowledge_tag": "加密"},
    ]
    with patch("app.agents.exam.nodes._get_llm",
               side_effect=RuntimeError("LLM 服务不可用")):
        submit = await exam_submit(
            exam_code="FAULT-EXAM-001", user_id="eval_user",
            tenant_id=TENANT_ID, answers=answers,
        )
        exam_id = submit["exam_id"]
        res = await exam_result(exam_id, TENANT_ID)

    results = {r["question_id"]: r for r in (res or {}).get("results", [])}
    ev.check("考核 LLM 失败时客观题仍正常判分",
             results.get("q_obj", {}).get("is_correct") is True
             and float(results["q_obj"]["score"]) == 10.0,
             f"objective_score={results.get('q_obj', {}).get('score')}")
    ev.check("考核主观题失败降级为 0 分并标记人工复核",
             results.get("q_subj", {}).get("needs_review") is True
             and float(results["q_subj"]["score"]) == 0.0,
             f"needs_review={results.get('q_subj', {}).get('needs_review')}")
    ev.check("考核实操题 LLM 失败时按测试通过率兜底并标记复核",
             results.get("q_prac", {}).get("needs_review") is True
             and float(results["q_prac"]["score"]) == 20.0,
             f"score={results.get('q_prac', {}).get('score')}, "
             f"needs_review={results.get('q_prac', {}).get('needs_review')}")
    ev.check("考核结果汇总含需复核题数",
             int(res.get("needs_review_count", 0)) == 2,
             f"needs_review_count={res.get('needs_review_count')}")

    # ── 5. 检索失败 → QA 降级 LLM 直答 ──────────────────────
    from app.orchestrator import run_qa_agent

    with patch("app.agents.qa.nodes._do_search",
               side_effect=RuntimeError("Milvus 连接失败")):
        qa = await run_qa_agent(
            query="企业知识库如何导入文档？",
            user_id="eval_user",
            tenant_id=TENANT_ID,
            session_id="eval-fault-qa",
        )
    ev.check("检索异常时 QA 降级为 LLM 直答",
             bool(str(qa.get("answer", "")).strip())
             and qa.get("answer_mode") != "rag",
             f"mode={qa.get('answer_mode')}, fallback={qa.get('fallback_used')}, "
             f"answer_len={len(str(qa.get('answer', '')))}")

    return ev.summary()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run()))

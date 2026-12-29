"""评测套件②：边界输入

验证异常输入不会导致 500，而是返回明确的 4xx 或安全降级结果。
覆盖：空问题、超长问题、特殊字符/emoji、空答案、未知题型、越权/不存在 ID、
缺少必填参数、审核改分参数缺失、面试时长越界等。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.eval.common import (  # noqa: E402
    EvalRunner, TENANT_ID, api, configure_base_url,
)

configure_base_url()


def is_graceful(status: int) -> bool:
    """4xx 属于可预期的边界处理，不接受 5xx。"""
    return 400 <= status < 500


def main() -> int:
    ev = EvalRunner("边界输入")

    # 1. 空 query
    status, body = api("POST", "/api/v1/qa/chat", {
        "query": "", "tenant_id": TENANT_ID,
    })
    ev.check("空问题返回 4xx", is_graceful(status), f"status={status}")

    # 2. 超长 query（> max_length 2000）
    status, _ = api("POST", "/api/v1/qa/chat", {
        "query": "报" * 2500, "tenant_id": TENANT_ID,
    })
    ev.check("超长问题返回 4xx", is_graceful(status), f"status={status}")

    # 3. 特殊字符 / emoji
    status, body = api("POST", "/api/v1/qa/chat", {
        "query": "报销流程是什么？😀 <script>alert(1)</script> & \"quotes\"",
        "tenant_id": TENANT_ID, "session_id": "eval-boundary",
    })
    ok = status == 200 and isinstance(body, dict) and body.get("code") == 0
    ev.check("特殊字符+emoji 问题安全处理", ok, f"status={status}")

    # 4. 缺少 tenant_id
    status, _ = api("POST", "/api/v1/qa/chat", {"query": "你好"})
    ev.check("缺少 tenant_id 返回 4xx", is_graceful(status), f"status={status}")

    # 5. 简历空文本
    status, _ = api("POST", "/api/v1/resume/analyze", {
        "resume_text": "   ", "tenant_id": TENANT_ID,
    })
    ev.check("空简历返回 4xx", is_graceful(status), f"status={status}")

    # 6. 考核空答案
    status, _ = api("POST", "/api/v1/exam/submit", {
        "exam_code": "BOUNDARY-001", "user_id": "u1",
        "tenant_id": TENANT_ID, "answers": [],
    })
    ev.check("考核空答案返回 4xx", is_graceful(status), f"status={status}")

    # 7. 考核未知题型按客观题兜底
    status, body = api("POST", "/api/v1/exam/submit", {
        "exam_code": "BOUNDARY-002", "user_id": "u1", "tenant_id": TENANT_ID,
        "answers": [{
            "question_id": "q_unknown", "type": "mystery_type",
            "content": "未知题型题目", "correct_answer": "A",
            "answer": "A", "max_score": 10,
        }],
    })
    ok = status == 200 and isinstance(body, dict) and body.get("code") == 0
    exam_id = ((body or {}).get("data") or {}).get("exam_id") if ok else None
    ev.check("未知题型安全兜底", ok, f"status={status}, exam_id={exam_id}")

    if exam_id:
        # 8. modify 缺少分数
        status, _ = api("POST", f"/api/v1/exam/{exam_id}/review", {
            "action": "modify", "reviewer_id": "r1",
        })
        ev.check("审核改分缺参数返回 4xx", is_graceful(status), f"status={status}")

        # 9. 不存在的考试审核
        status, _ = api("POST", "/api/v1/exam/not_exist/review", {
            "action": "approve", "reviewer_id": "r1",
        })
        ev.check("不存在考试返回 4xx", is_graceful(status), f"status={status}")

        # 10. 重判后回到待审核状态
        status, body = api("POST", f"/api/v1/exam/{exam_id}/review", {
            "action": "regrade", "reviewer_id": "r1", "comment": "边界测试重判",
        })
        rv = (body or {}).get("data", {})
        ev.check("发起重判成功", status == 200 and rv.get("status") == "graded",
                 f"status={status}, review_status={rv.get('status')}")

        # 10.1 逐题改分并审核通过
        status, body = api("GET", f"/api/v1/exam/{exam_id}?tenant_id={TENANT_ID}")
        edata = (body or {}).get("data", {})
        results = edata.get("results") or []
        if results:
            first = results[0]
            old_total = float(edata.get("total_score", 0) or 0)
            old_score = float(first.get("score", 0) or 0)
            new_score = round(old_score + 5, 2)
            status, body = api("POST", f"/api/v1/exam/{exam_id}/review", {
                "action": "modify", "reviewer_id": "r2", "comment": "逐题改分",
                "modifications": [{
                    "question_id": first.get("question_id"),
                    "new_score": new_score, "comment": "补充得分点",
                }],
            })
            rv = (body or {}).get("data", {})
            expected = round(old_total - old_score + new_score, 2)
            actual = float(rv.get("final_score") or 0)
            ev.check("逐题改分后总分正确更新",
                     status == 200 and rv.get("status") == "approved"
                     and abs(actual - expected) < 0.1,
                     f"status={status}, final_score={actual}, expected={expected}")

    # 11. 不存在的面试对话
    status, _ = api("POST", "/api/v1/interview/not_exist/chat", {
        "answer": "你好", "tenant_id": TENANT_ID,
    })
    ev.check("不存在面试返回 4xx", is_graceful(status), f"status={status}")

    # 12. 面试时长越界
    status, _ = api("POST", "/api/v1/interview/start", {
        "resume_id": "r1", "job_id": "后端", "tenant_id": TENANT_ID,
        "candidate_name": "张三", "duration": 1,
    })
    ev.check("面试时长越界返回 4xx", is_graceful(status), f"status={status}")

    # 13. Pipeline 空简历列表
    status, _ = api("POST", "/api/v1/pipeline/recruitment", {
        "tenant_id": TENANT_ID, "job_id": "后端", "resume_texts": [],
    })
    ev.check("Pipeline 空输入返回 4xx", is_graceful(status), f"status={status}")

    return ev.summary()


if __name__ == "__main__":
    raise SystemExit(main())

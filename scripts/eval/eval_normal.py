"""评测套件①：正常请求

覆盖四个智能体核心流程与串联 Pipeline：
- 知识问答：问答 + 历史查询
- 招聘初筛：简历结构化 + 六维评分 + 报告
- 培训考核：提交（客观/主观/实操）→ 查询 → 人工审核通过
- AI 初面：开始 → 多轮对话 → 结束并生成评估报告
- 招聘 Pipeline：简历初筛 → 阈值判断 → 初面（传递简历上下文）

用法：先启动服务，再运行
    python scripts/eval/eval_normal.py [base_url]
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.eval.common import (  # noqa: E402
    EvalRunner, SAMPLE_RESUME, TENANT_ID, api, configure_base_url,
)

configure_base_url()


def main() -> int:
    ev = EvalRunner("正常请求")

    # ── 1. 知识问答 ──────────────────────────────────────────
    status, body = api("POST", "/api/v1/qa/chat", {
        "query": "报销流程是什么？",
        "session_id": "eval-normal-qa",
        "tenant_id": TENANT_ID,
    })
    ok = status == 200 and isinstance(body, dict) and body.get("code") == 0
    data = body.get("data", {}) if isinstance(body, dict) else {}
    ev.check("QA 问答返回成功", ok,
             f"status={status}, code={body.get('code') if isinstance(body, dict) else body}")
    ev.check("QA 回答非空", bool(str(data.get("answer", "")).strip()),
             f"answer_len={len(str(data.get('answer', '')))}, mode={data.get('answer_mode')}")

    status, body = api("GET", f"/api/v1/qa/history/eval-normal-qa?tenant_id={TENANT_ID}")
    hist_ok = status == 200 and isinstance(body, dict) and body.get("code") == 0
    msgs = (body.get("data") or {}).get("messages", []) if isinstance(body, dict) else []
    ev.check("QA 历史可查询", hist_ok and len(msgs) >= 2,
             f"status={status}, messages={len(msgs)}")

    # ── 2. 招聘初筛 ──────────────────────────────────────────
    status, body = api("POST", "/api/v1/resume/analyze", {
        "resume_text": SAMPLE_RESUME,
        "tenant_id": TENANT_ID,
        "job_description": "后端开发工程师",
    })
    rdata = body.get("data", {}) if isinstance(body, dict) else {}
    ev.check("简历分析接口成功", status == 200 and body.get("code") == 0,
             f"status={status}")
    ev.check("简历六维度评分完整",
             len(rdata.get("dimension_scores") or []) == 6,
             f"dims={len(rdata.get('dimension_scores') or [])}, "
             f"score={rdata.get('job_match', {}).get('match_score')}")
    ev.check("简历项目/技能结构化抽取",
             len(rdata.get("projects") or []) >= 1 and len(rdata.get("skills") or []) >= 1,
             f"projects={len(rdata.get('projects') or [])}, skills={len(rdata.get('skills') or [])}")
    resume_id = rdata.get("resume_id", "")

    # ── 3. 培训考核（客观 + 主观 + 实操）──────────────────────
    answers = [
        {"question_id": "q1", "type": "single_choice", "content": "HTTP 默认端口是？",
         "options": ["A. 80", "B. 443", "C. 8080", "D. 21"], "correct_answer": "A",
         "answer": "A", "max_score": 10, "knowledge_tag": "网络基础"},
        {"question_id": "q2", "type": "multiple_choice", "content": "以下属于 Python 可变类型的是？",
         "options": ["A. list", "B. tuple", "C. dict", "D. str"],
         "correct_answer": ["list", "dict"], "answer": ["dict", "list"],
         "max_score": 10, "knowledge_tag": "Python 基础"},
        {"question_id": "q3", "type": "essay", "content": "简述 RAG 的基本流程与作用。",
         "correct_answer": "RAG 先检索相关文档，再将文档与问题一起交给大模型生成答案，用于提升回答准确性和可追溯性。",
         "answer": "RAG 是检索增强生成，先从知识库检索相关文档片段，再让大模型基于检索内容回答问题，可以减少幻觉并提高答案准确性。",
         "max_score": 40, "knowledge_tag": "RAG"},
        {"question_id": "q4", "type": "practical",
         "content": "实现函数 caesar_encrypt(s, n)，将字符串每个字符 ASCII 码加 n。",
         "reference_solution": "def caesar_encrypt(s, n):\n    return ''.join(chr(ord(c) + n) for c in s)",
         "test_cases": [
             {"input": ["abc", 1], "expected": "bcd"},
             {"input": ["xyz", 3], "expected": "{|}"},
             {"input": ["", 5], "expected": ""},
         ],
         "code": "def caesar_encrypt(s, n):\n    return ''.join(chr(ord(c) + n) for c in s)",
         "max_score": 40, "knowledge_tag": "数据加密"},
    ]
    status, body = api("POST", "/api/v1/exam/submit", {
        "exam_code": "EVAL-NORMAL-001", "user_id": "eval_user",
        "tenant_id": TENANT_ID, "answers": answers, "duration": 600,
    })
    exam_id = (body.get("data") or {}).get("exam_id") if isinstance(body, dict) else None
    ev.check("考核提交成功", status == 200 and body.get("code") == 0 and bool(exam_id),
             f"status={status}, exam_id={exam_id}")

    if exam_id:
        status, body = api("GET", f"/api/v1/exam/{exam_id}?tenant_id={TENANT_ID}")
        edata = body.get("data", {}) if isinstance(body, dict) else {}
        results = edata.get("results", [])
        ev.check("考核成绩查询成功", status == 200 and body.get("code") == 0,
                 f"status={status}, score={edata.get('total_score')}/{edata.get('max_score')}")
        ev.check("考核三类题型均返回结果",
                 len(results) == 4
                 and any(r.get("question_type") == "practical" for r in results),
                 f"results={len(results)}, needs_review={edata.get('needs_review_count')}")
        practical = next((r for r in results if r.get("question_type") == "practical"), {})
        ev.check("实操题真实评测得分", float(practical.get("score", 0)) > 0,
                 f"practical_score={practical.get('score')}/{practical.get('max_score')}")

        status, body = api("POST", f"/api/v1/exam/{exam_id}/review", {
            "action": "approve", "reviewer_id": "eval_reviewer",
            "comment": "评测审核通过",
        })
        rv = body.get("data", {}) if isinstance(body, dict) else {}
        ev.check("考核人工审核通过", status == 200 and body.get("code") == 0
                 and rv.get("status") == "approved",
                 f"status={status}, review_status={rv.get('status')}, final={rv.get('final_score')}")

    # ── 4. AI 初面 ───────────────────────────────────────────
    status, body = api("POST", "/api/v1/interview/start", {
        "resume_id": resume_id or "eval_resume",
        "job_id": "后端开发工程师",
        "tenant_id": TENANT_ID,
        "candidate_name": "张伟",
        "duration": 30,
    })
    idata = body.get("data", {}) if isinstance(body, dict) else {}
    interview_id = idata.get("interview_id")
    ev.check("初面开始成功", status == 200 and body.get("code") == 0 and bool(interview_id),
             f"status={status}, interview_id={interview_id}")

    if interview_id:
        status, body = api("POST", f"/api/v1/interview/{interview_id}/chat", {
            "answer": "我叫张伟，有 4 年后端开发经验，主要使用 Python 和 FastAPI，"
                      "做过企业知识库问答和招聘初筛系统，熟悉 LangGraph 和 Milvus。",
            "tenant_id": TENANT_ID,
        })
        cdata = body.get("data", {}) if isinstance(body, dict) else {}
        ev.check("初面对话成功并返回下一题", status == 200 and body.get("code") == 0
                 and bool(cdata.get("current_question")),
                 f"status={status}, is_last={cdata.get('is_last')}, "
                 f"remaining={cdata.get('remaining_questions')}")

        status, body = api("POST", f"/api/v1/interview/{interview_id}/end", {
            "tenant_id": TENANT_ID, "reason": "评测结束",
        })
        rep = (body.get("data") or {}) if isinstance(body, dict) else {}
        dims = rep.get("dimension_scores") or []
        ev.check("初面结束生成评估报告", status == 200 and body.get("code") == 0
                 and rep.get("overall_score") is not None and len(dims) >= 1,
                 f"status={status}, overall={rep.get('overall_score')}, "
                 f"dims={len(dims)}")

    # ── 5. 招聘 Pipeline（初筛 → 初面）─────────────────────
    status, body = api("POST", "/api/v1/pipeline/recruitment", {
        "tenant_id": TENANT_ID,
        "job_id": "后端开发工程师",
        "resume_texts": [SAMPLE_RESUME],
        "enable_interview": True,
        "interview_duration": 30,
    })
    pid = (body.get("data") or {}).get("pipeline_id") if isinstance(body, dict) else None
    ev.check("招聘 Pipeline 启动成功", status == 200 and body.get("code") == 0 and bool(pid),
             f"status={status}, pipeline_id={pid}")

    if pid:
        final = {}
        for _ in range(75):
            time.sleep(1)
            status, body = api("GET", f"/api/v1/pipeline/{pid}?tenant_id={TENANT_ID}")
            final = body.get("data") or {} if isinstance(body, dict) else {}
            if final.get("status") in ("completed", "failed", "terminated_early"):
                break
        ev.check("招聘 Pipeline 执行完成",
                 final.get("status") in ("completed", "terminated_early"),
                 f"status={final.get('status')}, processed={final.get('processed_count')}")
        outputs = (final.get("final_report") or {}).get("results") or []
        first = outputs[0] if outputs else {}
        ev.check("Pipeline 通过阈值后传递初面上下文",
                 final.get("status") == "completed"
                 and bool((first.get("interview_result") or {}).get("reply")),
                 f"status={final.get('status')}, "
                 f"stage={((first.get('interview_result') or {}).get('current_stage'))}")

    return ev.summary()


if __name__ == "__main__":
    raise SystemExit(main())

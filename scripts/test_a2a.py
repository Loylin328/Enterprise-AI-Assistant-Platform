"""A2A 协议验证脚本（方案 A：进程内协议门面）

验证内容：
1. 四个 Agent 的 Agent Card 可访问，能力声明完整；
2. QA 的 message/send 返回 Task，产物含非空文本与结构化 data，tasks/get 可查询；
3. message/stream 以 SSE 返回 task / status-update / artifact-update / final；
4. tasks/cancel 可取消运行中的任务，且之后状态保持 canceled；
5. Exam 在人工审核节点返回 input-required，用同一 taskId 追加审核决策后恢复并完成；
6. Resume / Interview 经 A2A 调用均可完成；
7. 未知 method 返回 JSON-RPC -32601。

用法：先启动服务，再运行
    python scripts/test_a2a.py [base_url]
"""

import asyncio
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from app.a2a.client import A2AClient, A2AClientError, extract_task_content  # noqa: E402

DEFAULT_BASE = "http://127.0.0.1:8000"

SAMPLE_RESUME = """李宇乐 求职意向：大模型应用开发实习生
河南理工大学 软件工程 本科 预计 2027 年 7 月毕业
项目经历：企业智能助手平台（2026.08-2026.10），基于 FastAPI + LangGraph 编排问答、考核、简历初筛、AI 初面四个 Agent，
接入 MCP 工具与 Langfuse，实测并行评分相对串行中位时延下降 48.7%；使用 MiniLM 微调做四类问题路由，准确率 0.9079。
技能：Python / FastAPI / LangGraph / Milvus / QLoRA / RAG。"""


async def main() -> int:
    base = (sys.argv[1] if len(sys.argv) > 1 else DEFAULT_BASE).rstrip("/")
    client = A2AClient(timeout=180)
    passed = 0
    total = 0

    def check(name: str, ok: bool, detail: str = ""):
        nonlocal passed, total
        total += 1
        passed += 1 if ok else 0
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))

    # ── 1. Agent Card ─────────────────────────────────────
    for agent in ("qa", "exam", "resume", "interview"):
        url = f"{base}/a2a/{agent}"
        try:
            card = await client.get_agent_card(url)
            ok = (
                card.get("name")
                and card.get("url") == url
                and card.get("capabilities", {}).get("streaming") is True
                and bool(card.get("skills"))
                and card.get("protocolVersion")
            )
            check(f"Agent Card 可访问 [{agent}]", bool(ok),
                  f"name={card.get('name')}, skill={card['skills'][0]['id']}")
        except Exception as exc:  # noqa: BLE001
            check(f"Agent Card 可访问 [{agent}]", False, str(exc))

    # ── 2. QA message/send + tasks/get ───────────────────
    qa_url = f"{base}/a2a/qa"
    task = await client.send_message(
        qa_url, "你好，请用一句话介绍你自己",
        metadata={"tenant_id": "tenant_default", "user_id": "a2a_test"},
    )
    task_id = task.get("id")
    task_state = (task.get("status") or {}).get("state")
    content = extract_task_content(task)
    check("QA message/send 返回 Task 并完成", task.get("kind") == "task" and task_state == "completed",
          f"task_id={task_id}, state={task_state}")
    check("QA 产物包含文本与结构化 data",
          bool(content.get("text", "").strip()) and isinstance(content.get("data"), dict),
          f"text_len={len(content.get('text', ''))}, data_keys={sorted((content.get('data') or {}).keys())[:5]}")

    fetched = await client.get_task(qa_url, task_id)
    check("tasks/get 查询任务状态", fetched.get("id") == task_id
          and (fetched.get("status") or {}).get("state") == "completed")

    # ── 3. message/stream (SSE) ──────────────────────────
    events = []
    async for event in client.stream_message(
        qa_url, "用一句话说明什么是 HTTP 协议",
        metadata={"tenant_id": "tenant_default", "user_id": "a2a_test"},
    ):
        events.append(event)
    kinds = [e.get("kind") for e in events]
    final_events = [e for e in events if e.get("kind") == "status-update" and e.get("final")]
    stream_ok = (
        "task" in kinds
        and "status-update" in kinds
        and "artifact-update" in kinds
        and bool(final_events)
        and (final_events[-1].get("status") or {}).get("state") == "completed"
    )
    check("message/stream 返回 SSE 事件流并完成", stream_ok,
          f"events={kinds}, final_state={(final_events[-1].get('status') or {}).get('state') if final_events else None}")

    # ── 4. tasks/cancel ──────────────────────────────────
    running = await client.send_message(
        qa_url, "请详细说明 Python GIL 的原理、影响以及多线程和多进程的取舍，尽量展开",
        metadata={"tenant_id": "tenant_default", "user_id": "a2a_test"},
        blocking=False,
    )
    run_id = running.get("id")
    canceled = await client.cancel_task(qa_url, run_id)
    cancel_state = (canceled.get("status") or {}).get("state")
    await asyncio.sleep(0.3)
    after = await client.get_task(qa_url, run_id)
    check("tasks/cancel 取消运行中任务且状态不回退",
          cancel_state == "canceled" and (after.get("status") or {}).get("state") == "canceled",
          f"cancel_state={cancel_state}, after={after.get('status', {}).get('state')}")

    # ── 5. Exam input-required → 审核恢复 ─────────────────
    exam_url = f"{base}/a2a/exam"
    exam_data = {
        "exam_id": "a2a_exam_probe",
        "exam_title": "A2A 协议测试试卷",
        "total_score": 10,
        "pass_score": 6,
        "questions": [{
            "question_id": "q1",
            "question_no": 1,
            "type": "objective",
            "content": "1 + 1 = ?",
            "options": ["1", "2", "3", "4"],
            "correct_answer": "B",
            "score": 10,
            "scoring_points": [],
            "knowledge_tag": "数学",
            "student_answer": "B",
            "student_code": "",
            "reference_solution": "",
            "test_cases": [],
        }],
    }
    exam_task = await client.send_message(
        exam_url, "",
        metadata={
            "tenant_id": "tenant_default", "user_id": "a2a_test",
            "exam_id": f"a2a_exam_{uuid.uuid4().hex[:8]}",
            "submission_id": f"a2a_sub_{uuid.uuid4().hex[:8]}",
            "exam_data": exam_data,
        },
    )
    exam_id = exam_task.get("id")
    first_state = (exam_task.get("status") or {}).get("state")
    check("Exam 预批改后返回 input-required", first_state == "input-required",
          f"task_id={exam_id}, state={first_state}")

    resumed = await client.send_message(
        exam_url, "",
        task_id=exam_id,
        metadata={
            "review_decision": {
                "action": "approve", "reviewer_id": "hr_1", "comment": "同意，A2A 测试",
            },
        },
    )
    resumed_state = (resumed.get("status") or {}).get("state")
    resumed_data = extract_task_content(resumed).get("data") or {}
    check("Exam 追加审核决策后恢复并完成",
          resumed_state == "completed"
          and resumed_data.get("review_status") == "approved"
          and float(resumed_data.get("final_score", 0)) == 10.0,
          f"state={resumed_state}, review={resumed_data.get('review_status')}, "
          f"final_score={resumed_data.get('final_score')}")

    # ── 6. Resume 经 A2A 完成六维评分 ─────────────────────
    try:
        resume_task = await client.send_message(
            f"{base}/a2a/resume", SAMPLE_RESUME,
            metadata={
                "tenant_id": "tenant_default", "user_id": "a2a_test",
                "target_position": "大模型应用开发实习生",
            },
        )
        resume_data = extract_task_content(resume_task).get("data") or {}
        dims = resume_data.get("dimension_scores") or []
        check("Resume 经 A2A 完成初筛并返回六维得分",
              (resume_task.get("status") or {}).get("state") == "completed"
              and len(dims) == 6 and resume_data.get("final_score") is not None,
              f"final_score={resume_data.get('final_score')}, dims={len(dims)}")
    except Exception as exc:  # noqa: BLE001
        check("Resume 经 A2A 完成初筛并返回六维得分", False, str(exc))

    # ── 7. Interview 经 A2A 完成首轮 ─────────────────────
    try:
        interview_task = await client.send_message(
            f"{base}/a2a/interview", "",
            metadata={
                "tenant_id": "tenant_default", "user_id": "a2a_test",
                "start": True,
                "interview_id": f"a2a_iv_{uuid.uuid4().hex[:8]}",
                "candidate_id": "a2a_candidate",
                "candidate_name": "测试候选人",
                "position": "大模型应用开发实习生",
            },
        )
        interview_data = extract_task_content(interview_task).get("data") or {}
        check("Interview 经 A2A 完成首轮开场",
              (interview_task.get("status") or {}).get("state") == "completed"
              and bool(str(interview_data.get("reply", "")).strip())
              and bool(interview_data.get("current_stage")),
              f"stage={interview_data.get('current_stage')}, "
              f"reply_len={len(str(interview_data.get('reply', '')))}")
    except Exception as exc:  # noqa: BLE001
        check("Interview 经 A2A 完成首轮开场", False, str(exc))

    # ── 8. 未知 method ───────────────────────────────────
    try:
        await client._post_rpc(qa_url, "tasks/unknown", {})
        check("未知 method 返回 JSON-RPC 错误", False, "未抛出错误")
    except A2AClientError as exc:
        check("未知 method 返回 JSON-RPC 错误", exc.code == -32601,
              f"code={exc.code}, message={exc}")

    print(f"\n== A2A 验证: {passed}/{total} 通过 ==")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

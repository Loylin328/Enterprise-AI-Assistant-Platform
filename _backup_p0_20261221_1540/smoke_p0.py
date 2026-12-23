import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx
import app.langgraph_adapter as a
from main import app as fastapi_app


async def fake_run_single_agent(scene, **kw):
    if scene == "qa":
        return {"answer": "测试回答", "sources": ["员工手册>休假制度"], "query_type": "PRECISE", "confidence": 0.9}
    if scene == "exam":
        return {
            "total_score": 85.0,
            "objective_results": [{"question_id": "q1", "student_answer": "A", "correct_answer": "A", "is_correct": True, "score": 10, "full_score": 10}],
            "subjective_results": [],
            "practical_results": [],
            "weak_points": [],
        }
    if scene == "resume":
        return {
            "final_score": 78.0, "threshold_passed": True, "recommendation": "recommend",
            "structured_data": {"personal_info": {"name": "张三"}, "education": [], "work_experience": [], "skills": []},
            "report": {"highlights": ["技术扎实"], "core_concerns": ["AI经验不足"], "overall_comment": "整体良好"},
        }
    if scene == "interview":
        return {
            "reply": "请做一个自我介绍", "current_stage": "warm_up", "total_turns": 1,
            "interview_finished": False,
            "last_assessment": {"quality": "adequate", "key_points": ["表达清晰"], "missing_points": ["深度不足"]},
        }
    return {}


async def fake_get_graph_state(agent_type, thread_id):
    return None


async def fake_resume_exam_review(exam_id, submission_id, decision):
    return {"review_status": "approved", "total_score": 85.0}


async def fake_run_pipeline(pipeline_type, **kwargs):
    return {"pipeline": "recruitment", "status": "completed", "resume_result": {}, "interview_result": {}}


a.run_single_agent = fake_run_single_agent
a.get_graph_state = fake_get_graph_state
a.resume_exam_review = fake_resume_exam_review
a.run_pipeline = fake_run_pipeline


async def main():
    transport = httpx.ASGITransport(app=fastapi_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        async def call(method, url, **kw):
            r = await c.request(method, url, **kw)
            text = r.text[:160].replace("\n", " ")
            print(f"{method} {url} -> {r.status_code} {text}")
            if r.status_code >= 400:
                raise SystemExit(1)
            return r.json()

        await call("GET", "/health")
        qa = await call("POST", "/api/v1/qa/chat", json={"query": "年假多少天", "tenant_id": "t"})
        sid = qa["data"]["session_id"]
        await call("GET", f"/api/v1/qa/history/{sid}?tenant_id=t")
        await call("GET", "/api/v1/exam/list?tenant_id=t")
        exam = await call("POST", "/api/v1/exam/submit", json={"exam_code": "E1", "user_id": "u1", "tenant_id": "t", "answers": [{"question_id": "q1", "answer": "A", "correct_answer": "A", "max_score": 10}]})
        eid = exam["data"]["exam_id"]
        await call("GET", f"/api/v1/exam/{eid}?tenant_id=t")
        await call("POST", f"/api/v1/exam/{eid}/review", json={"action": "approve", "reviewer_id": "r1"})
        up = await call("POST", "/api/v1/resume/upload", files={"file": ("cv.pdf", b"%PDF-1.4 test", "application/pdf")}, data={"tenant_id": "t"})
        rid = up["data"]["resume_id"]
        an = await call("POST", "/api/v1/resume/analyze", json={"resume_text": "张三，Python开发", "tenant_id": "t"})
        await call("GET", f"/api/v1/resume/{an['data']['resume_id']}?tenant_id=t")
        iv = await call("POST", "/api/v1/interview/start", json={"resume_id": rid, "job_id": "j1", "tenant_id": "t", "candidate_name": "张三"})
        iid = iv["data"]["interview_id"]
        await call("POST", f"/api/v1/interview/{iid}/chat", json={"answer": "我叫张三", "tenant_id": "t"})
        await call("POST", f"/api/v1/interview/{iid}/end", json={"tenant_id": "t"})
        await call("GET", f"/api/v1/interview/{iid}?tenant_id=t")
        pipe = await call("POST", "/api/v1/pipeline/recruitment", json={"tenant_id": "t", "job_id": "j1", "resume_texts": ["张三，Python开发"]})
        pid = pipe["data"]["pipeline_id"]
        await asyncio.sleep(0.1)
        await call("GET", f"/api/v1/pipeline/{pid}?tenant_id=t")
        print("ALL OK")


asyncio.run(main())

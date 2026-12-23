"""
招聘初筛 Orchestrator
=========================
简化版：LLM 解析简历 + 六维度并行评分 + 匹配度分析。

核心流程：
1. 输入简历文本 → LLM 结构化抽取（个人信息/教育/工作经历/技能）
2. 六维度评分（学历背景/工作经验/技能匹配/项目经验/稳定性/综合素质）
3. 岗位匹配分析 + 综合推荐建议
"""

import json
import uuid
from datetime import datetime
from typing import Dict, Any, Optional

from app.config import get_settings
from app.core.logger import get_logger
from app.core.llm_factory import LLMFactory
from app.schemas.resume import ResumeStatus, MatchLevel

settings = get_settings()
logger = get_logger(__name__)


class ResumeOrchestrator:
    """招聘初筛编排器。"""

    def __init__(self):
        self._resumes: Dict[str, Dict[str, Any]] = {}
        logger.info("resume_orchestrator.initialized")

    # ── 分析简历 ──────────────────────────────────────

    async def analyze(
        self,
        resume_text: str,
        tenant_id: str,
        job_description: Optional[str] = None,
        job_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """分析简历，返回结构化结果 + 六维度评分。"""
        resume_id = str(uuid.uuid4())[:8]

        record = {
            "resume_id": resume_id,
            "tenant_id": tenant_id,
            "job_id": job_id,
            "resume_text": resume_text,
            "status": ResumeStatus.ANALYZING,
            "personal_info": None,
            "education": [],
            "work_experience": [],
            "skills": [],
            "dimension_scores": [],
            "job_match": None,
            "summary": "",
            "created_at": datetime.now(),
            "completed_at": None,
        }
        self._resumes[resume_id] = record

        try:
            # ── Step 1: 结构化抽取 ──
            structured = await self._extract_structured(resume_text)
            record["personal_info"] = structured.get("personal_info")
            record["education"] = structured.get("education", [])
            record["work_experience"] = structured.get("work_experience", [])
            record["skills"] = structured.get("skills", [])

            # ── Step 2: 六维度评分 ──
            dimension_scores = await self._score_dimensions(
                resume_text=resume_text,
                structured=structured,
                job_description=job_description,
            )
            record["dimension_scores"] = dimension_scores

            # ── Step 3: 岗位匹配 + 综合评价 ──
            match_result = await self._match_analysis(
                resume_text=resume_text,
                job_description=job_description,
                dimension_scores=dimension_scores,
            )
            record["job_match"] = match_result
            record["summary"] = match_result.get("summary", "")

            record["status"] = ResumeStatus.COMPLETED
            record["completed_at"] = datetime.now()

            logger.info(
                "resume.analyzed",
                resume_id=resume_id,
                match_score=match_result.get("match_score", 0),
                match_level=match_result.get("match_level", "average"),
            )

        except Exception as e:
            logger.error("resume.analyze_failed", resume_id=resume_id, error=str(e))
            record["status"] = ResumeStatus.FAILED
            raise

        return self._to_response(record)

    # ── 结构化抽取 ────────────────────────────────────

    async def _extract_structured(self, resume_text: str) -> Dict[str, Any]:
        """从简历文本中结构化抽取信息。"""
        llm = LLMFactory.get_llm("resume_extract", streaming=False)

        prompt = f"""你是一个专业的HR简历解析助手。请从以下简历文本中提取结构化信息。

【简历文本】
{resume_text[:3000]}

【输出格式】严格输出 JSON：
{{
  "personal_info": {{
    "name": "姓名",
    "phone": "手机号",
    "email": "邮箱",
    "age": 年龄数字,
    "gender": "性别",
    "location": "所在城市",
    "current_company": "当前公司",
    "current_position": "当前职位",
    "years_of_experience": 工作年限数字
  }},
  "education": [
    {{
      "school": "学校名",
      "major": "专业",
      "degree": "学历（本科/硕士/博士/大专等）",
      "start_date": "开始时间",
      "end_date": "结束时间"
    }}
  ],
  "work_experience": [
    {{
      "company": "公司名",
      "position": "职位",
      "start_date": "开始时间",
      "end_date": "结束时间",
      "description": "工作描述",
      "achievements": ["成就1", "成就2"]
    }}
  ],
  "skills": [
    {{
      "skill": "技能名称",
      "proficiency": "熟练度（熟练/掌握/了解）",
      "years": 年限数字
    }}
  ]
}}

只输出 JSON，不要其他文字。"""

        response = await llm.ainvoke(prompt)
        content = response.content if hasattr(response, "content") else str(response)
        return self._safe_parse_json(content, default={
            "personal_info": {},
            "education": [],
            "work_experience": [],
            "skills": [],
        })

    # ── 六维度评分 ────────────────────────────────────

    async def _score_dimensions(
        self,
        resume_text: str,
        structured: Dict[str, Any],
        job_description: Optional[str],
    ) -> list:
        """六维度并行评分。"""
        llm = LLMFactory.get_llm("resume_score", streaming=False)

        jd_text = job_description or "通用技术岗位"

        prompt = f"""你是一个资深招聘专家。请根据简历和岗位要求，对候选人进行六个维度的评分。

【岗位要求】
{jd_text}

【简历摘要】
{json.dumps(structured.get("personal_info", {}), ensure_ascii=False)}

【工作经历】
{json.dumps(structured.get("work_experience", [])[:3], ensure_ascii=False)}

【技能】
{json.dumps(structured.get("skills", []), ensure_ascii=False)}

【评分维度】（每项0-100分）
1. 学历背景：学校层次、专业匹配度、最高学历
2. 工作经验：工作年限、公司背景、岗位匹配度
3. 技能匹配：核心技能掌握程度、与岗位要求的契合度
4. 项目经验：项目复杂度、技术深度、成果量化
5. 稳定性：跳槽频率、每份工作时长、职业发展连贯性
6. 综合素质：沟通表达、学习能力、团队协作、领导力潜力

【输出格式】严格输出 JSON：
{{
  "dimensions": [
    {{"dimension": "学历背景", "score": 分数, "weight": 0.15, "comment": "评语"}},
    {{"dimension": "工作经验", "score": 分数, "weight": 0.25, "comment": "评语"}},
    {{"dimension": "技能匹配", "score": 分数, "weight": 0.25, "comment": "评语"}},
    {{"dimension": "项目经验", "score": 分数, "weight": 0.2, "comment": "评语"}},
    {{"dimension": "稳定性", "score": 分数, "weight": 0.1, "comment": "评语"}},
    {{"dimension": "综合素质", "score": 分数, "weight": 0.05, "comment": "评语"}}
  ]
}}

只输出 JSON。"""

        response = await llm.ainvoke(prompt)
        content = response.content if hasattr(response, "content") else str(response)
        result = self._safe_parse_json(content, default={"dimensions": []})
        return result.get("dimensions", [])

    # ── 岗位匹配分析 ──────────────────────────────────

    async def _match_analysis(
        self,
        resume_text: str,
        job_description: Optional[str],
        dimension_scores: list,
    ) -> Dict[str, Any]:
        """综合匹配分析 + 推荐建议。"""
        # 加权计算总分
        total_score = 0
        total_weight = 0
        for d in dimension_scores:
            score = d.get("score", 0)
            weight = d.get("weight", 0)
            total_score += score * weight
            total_weight += weight

        match_score = total_score / total_weight if total_weight > 0 else 60

        # 等级判断
        if match_score >= 85:
            match_level = MatchLevel.EXCELLENT
        elif match_score >= 70:
            match_level = MatchLevel.GOOD
        elif match_score >= 55:
            match_level = MatchLevel.AVERAGE
        else:
            match_level = MatchLevel.POOR

        # 简单生成优势/劣势/建议（从 dimension_scores 的 comment 里提炼）
        strengths = []
        weaknesses = []
        suggestions = []

        for d in dimension_scores:
            dim = d.get("dimension", "")
            score = d.get("score", 0)
            comment = d.get("comment", "")
            if score >= 80:
                strengths.append(f"{dim}：{comment}")
            elif score < 60:
                weaknesses.append(f"{dim}：{comment}")
                suggestions.append(f"建议关注候选人{dim}方面的提升空间")

        if not suggestions:
            suggestions.append("建议安排技术面试进一步验证能力")

        summary = (
            f"综合得分 {match_score:.1f} 分，匹配等级「{match_level.value}」。"
            f"候选人在{strengths[0].split('：')[0] if strengths else '综合能力'}方面表现突出，"
            f"{'但在' + weaknesses[0].split('：')[0] + '方面有待加强' if weaknesses else '整体较为均衡'}。"
        )

        return {
            "match_score": round(match_score, 1),
            "match_level": match_level,
            "strengths": strengths[:3],
            "weaknesses": weaknesses[:3],
            "suggestions": suggestions[:3],
            "summary": summary,
        }

    # ── 查询分析结果 ──────────────────────────────────

    async def get_result(self, resume_id: str, tenant_id: str) -> Optional[Dict[str, Any]]:
        """查询简历分析结果。"""
        record = self._resumes.get(resume_id)
        if not record or record["tenant_id"] != tenant_id:
            return None
        return self._to_response(record)

    # ── 辅助 ──────────────────────────────────────────

    def _safe_parse_json(self, content: str, default: Any) -> Any:
        """安全解析 JSON。"""
        try:
            content = content.strip()
            if content.startswith("```json"):
                content = content[7:]
            if content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]
            return json.loads(content.strip())
        except Exception:
            return default

    def _to_response(self, record: Dict[str, Any]) -> Dict[str, Any]:
        job_match = record.get("job_match") or {}
        return {
            "resume_id": record["resume_id"],
            "tenant_id": record["tenant_id"],
            "status": record["status"],
            "personal_info": record.get("personal_info"),
            "education": record.get("education", []),
            "work_experience": record.get("work_experience", []),
            "skills": record.get("skills", []),
            "job_match": {
                "match_score": job_match.get("match_score", 0),
                "match_level": job_match.get("match_level", MatchLevel.AVERAGE),
                "strengths": job_match.get("strengths", []),
                "weaknesses": job_match.get("weaknesses", []),
                "suggestions": job_match.get("suggestions", []),
            } if job_match else None,
            "dimension_scores": record.get("dimension_scores", []),
            "summary": record.get("summary", ""),
            "created_at": record["created_at"],
            "completed_at": record["completed_at"],
        }

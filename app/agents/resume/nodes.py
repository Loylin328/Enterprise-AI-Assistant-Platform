# app/agents/resume/nodes.py
"""
招聘初筛 Agent 节点实现
======================
实现招聘初筛 Agent 图中所有节点的业务逻辑。

节点列表：
1. parse_resume_node - 解析简历文本
2. extract_structured_node - LLM 结构化提取
3. six_dimension_score_node - 六维度并行评分（fan-out）
4. calculate_final_node - 计算加权综合得分
5. threshold_check_node - 阈值检查（是否通过初筛）
6. generate_report_node - 生成综合报告

六个评估维度及权重：
    1. 岗位匹配度 (job_match, 0.30)
    2. 项目深度 (project_depth, 0.25)
    3. 技能深度 (skill_depth, 0.20)
    4. 表达规范性 (expression, 0.10)
    5. 学历背景 (education, 0.10)
    6. 职业稳定性 (career_stability, 0.05)
"""

import asyncio
import logging
from typing import List, Dict

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.resume.state import (
    ResumeState,
    ResumeStructured,
    DimensionScore,
    ResumeReport,
)
from app.agents.resume.prompts import (
    SYSTEM_PROMPT,
    EXTRACT_STRUCTURED_PROMPT,
    DIMENSION_REVIEW_PROMPTS,
    REPORT_GENERATION_PROMPT,
)

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────
# 六维度定义（名称 / 权重 / 评分侧重）。权重之和 = 1.0
# ──────────────────────────────────────────────────────────────

SIX_DIMENSIONS = [
    {
        "key": "job_match",
        "name": "岗位匹配度",
        "weight": 0.30,
        "focus": "候选人的工作经历、项目经验、技能栈与目标岗位的契合程度",
    },
    {
        "key": "project_depth",
        "name": "项目深度",
        "weight": 0.25,
        "focus": "项目描述是否有量化数据、技术选型理由、个人贡献和难点解决",
    },
    {
        "key": "skill_depth",
        "name": "技能深度",
        "weight": 0.20,
        "focus": "核心技术的掌握深度、技能描述的层次感、与岗位要求的匹配度",
    },
    {
        "key": "expression",
        "name": "表达规范性",
        "weight": 0.10,
        "focus": "动词开头、逻辑清晰、无错别字、格式统一、无主语歧义",
    },
    {
        "key": "education",
        "name": "学历背景",
        "weight": 0.10,
        "focus": "学历层次、学校背景、专业与岗位的匹配程度",
    },
    {
        "key": "career_stability",
        "name": "职业稳定性",
        "weight": 0.05,
        "focus": "工作经历的连续性、每份工作的时长、职业发展路径清晰度",
    },
]

# 初筛通过阈值
SCREEN_THRESHOLD = 60.0


# ──────────────────────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────────────────────

def _get_message_content(msg) -> str:
    """统一获取消息文本（兼容 .text 属性和 .content 属性）"""
    if hasattr(msg, "text") and not callable(getattr(msg, "text", None)):
        return msg.text
    if isinstance(msg.content, str):
        return msg.content
    return str(msg.content)


def _get_llm(agent_type: str = "resume", temperature: float = 0.0):
    """统一从配置中心获取 LLM 实例。"""
    from app.core.llm_factory import LLMFactory

    return LLMFactory.get_llm(agent_type, temperature=temperature)


class _MockLLM:
    """Mock LLM，用于无模型环境下的演示和测试"""

    def __init__(self, temperature=0.0):
        self.temperature = temperature

    async def ainvoke(self, messages):
        last_msg = messages[-1] if messages else None
        content = _get_message_content(last_msg) if last_msg else ""

        # 结构化提取模拟
        if "提取结构化信息" in content:
            result = {
                "name": "张三",
                "phone": "13800138000",
                "email": "zhangsan@example.com",
                "target_position": "后端开发工程师",
                "education": [
                    {"school": "某某大学", "major": "计算机科学与技术",
                     "degree": "本科", "duration": "2018.09-2022.06", "gpa": "3.5/4.0"}
                ],
                "skills_raw": "Java, Spring Boot, MySQL, Redis, MyBatis",
                "skills_list": ["Java", "Spring Boot", "MySQL", "Redis", "MyBatis"],
                "projects": [
                    {"name": "电商订单系统", "role": "后端开发",
                     "duration": "2022.07-2023.12",
                     "tech_stack": ["Spring Boot", "MySQL", "Redis", "RocketMQ"],
                     "description": "负责订单模块的开发和维护，使用Spring Boot框架。",
                     "highlights": ["系统日订单量10万+", "接口响应时间优化至200ms以内"]},
                ],
                "work_experience": [
                    {"company": "某某科技有限公司", "position": "后端开发工程师",
                     "duration": "2022.07-至今",
                     "tech_stack": ["Java", "Spring Boot", "MySQL"],
                     "description": "负责电商平台后端系统的开发和维护工作。"},
                ],
                "certificates": ["软件设计师"],
                "self_intro": "3年后端开发经验，熟悉Java生态系统。",
            }
            return _MockStructuredOutput(result)

        # 维度评分模拟
        if "【岗位匹配度】" in content:
            return _MockStructuredOutput({
                "score": 75,
                "issues": ["部分核心技术经验较浅"],
                "suggestions": ["补充微服务相关项目经验"],
            })
        if "【项目深度】" in content:
            return _MockStructuredOutput({
                "score": 70,
                "issues": ["项目描述偏泛，技术细节不足"],
                "suggestions": ["补充具体技术难点和解决方案"],
            })
        if "【技能深度】" in content:
            return _MockStructuredOutput({
                "score": 72,
                "issues": ["技能描述缺乏层次"],
                "suggestions": ["按熟练程度分级展示技能"],
            })
        if "【表达规范性】" in content:
            return _MockStructuredOutput({
                "score": 85,
                "issues": ["个别条目表述稍显笼统"],
                "suggestions": ["增加动词开头的表述"],
            })
        if "【学历背景】" in content:
            return _MockStructuredOutput({
                "score": 78,
                "issues": [],
                "suggestions": [],
            })
        if "【职业稳定性】" in content:
            return _MockStructuredOutput({
                "score": 80,
                "issues": [],
                "suggestions": [],
            })

        # 报告生成模拟
        if "简历初筛综合报告" in content:
            return _MockStructuredOutput({
                "candidate_name": "张三",
                "target_position": "后端开发工程师",
                "final_score": 74.5,
                "recommendation": "recommend",
                "highlights": ["有3年Java后端开发经验", "参与过电商系统开发"],
                "core_concerns": ["项目描述不够深入", "技能深度有待提升"],
                "overall_comment": "候选人基本符合岗位要求，建议进入面试环节进一步考察。",
                "dimension_scores": [],
                "suggestions": ["补充项目技术细节", "深入学习微服务架构"],
            })

        return _MockStructuredOutput({"score": 70, "issues": [], "suggestions": []})


class _MockStructuredOutput:
    """模拟结构化输出对象"""

    def __init__(self, data: dict):
        self._data = data

    def model_dump(self) -> dict:
        return self._data


def _build_structured_summary(structured: dict, target_position: str) -> str:
    """从结构化数据构建简洁摘要（供评审 Prompt 使用，省 token）"""
    lines = []
    if structured.get("name"):
        lines.append(f"姓名：{structured['name']}")
    lines.append(f"应聘岗位：{target_position}")
    if structured.get("education"):
        edu = structured["education"][0]
        lines.append(
            f"最高学历：{edu.get('school', '')} "
            f"{edu.get('major', '')} {edu.get('degree', '')}"
        )
    if structured.get("skills_list"):
        lines.append(
            f"技术栈：{', '.join(structured['skills_list'][:10])}")
    if structured.get("projects"):
        proj_names = [p.get("name", "") for p in structured["projects"]]
        lines.append(
            f"项目数量：{len(structured['projects'])} 个"
            f"（{', '.join(proj_names[:3])}）"
        )
    if structured.get("work_experience"):
        lines.append(f"工作经历：{len(structured['work_experience'])} 段")
    return "\n".join(lines) if lines else "（结构化提取失败，请基于原文评审）"


def _empty_dimension_score(dim: dict) -> dict:
    """维度评审失败时的降级结果（给中性 60 分 + 标记复核）"""
    return {
        "dimension_key": dim["key"],
        "dimension": dim["name"],
        "score": 60,
        "weight": dim["weight"],
        "issues": ["该维度评审失败，建议人工复核"],
        "suggestions": [],
        "fallback_used": True,
    }


# ──────────────────────────────────────────────────────────────
# 节点①：parse_resume — 解析简历文本
# ──────────────────────────────────────────────────────────────

async def parse_resume_node(state: ResumeState) -> dict:
    """
    解析简历节点。

    业务流程：
    1. 从简历文件（PDF/Word）中提取文本
    2. 清洗和标准化文本
    3. 返回纯文本内容供后续节点使用

    实际项目中这里可能涉及：
    - 使用 PyMuPDF / pdfplumber 解析 PDF
    - 使用 python-docx 解析 Word
    - 使用 OCR 处理扫描件

    这里提供模拟数据，便于独立运行和测试。
    """
    resume_file_path = state.get("resume_file_path", "")

    # 优先使用 API 注入的简历文本；无注入时保留演示数据
    injected_text = state.get("resume_text")
    if injected_text and injected_text.strip():
        logger.info(
            f"parse_resume.injected: length={len(injected_text)}, "
            f"path={resume_file_path}")
        return {
            "resume_text": injected_text,
            "structured_data": None,
            "dimension_scores": [],
            "final_score": 0.0,
            "recommendation": "",
            "threshold_passed": False,
            "report": None,
            "fallback_used": False,
        }

    # 模拟简历文本（实际项目中从文件解析）
    mock_resume_text = """
张三
电话：13800138000  邮箱：zhangsan@example.com
应聘岗位：后端开发工程师

【教育背景】
2018.09 - 2022.06  某某大学  计算机科学与技术  本科
GPA: 3.5/4.0  获得校级奖学金 2 次

【专业技能】
- 编程语言：Java（熟练）、Python（了解）
- 框架：Spring Boot、MyBatis、Spring Cloud
- 数据库：MySQL、Redis、MongoDB
- 中间件：RocketMQ、Nginx
- 工具：Git、Maven、Docker

【工作经历】
2022.07 - 至今  某某科技有限公司  后端开发工程师
- 负责电商平台订单模块的开发和维护
- 使用 Spring Boot + MyBatis 搭建后端服务
- 参与系统性能优化，接口响应时间从 500ms 优化到 200ms
- 带领 2 名实习生完成需求开发

【项目经验】
项目一：电商订单系统（2022.07 - 2023.12）
角色：后端开发
技术栈：Spring Boot、MySQL、Redis、RocketMQ
项目描述：
负责电商平台订单模块的后端开发，包括订单创建、支付回调、订单状态流转等功能。
使用 Redis 缓存热点商品信息，提升系统响应速度。
引入 RocketMQ 实现订单与库存的异步解耦。
项目亮点：系统日订单量 10 万+，接口响应时间优化至 200ms 以内。

项目二：用户中心系统（2024.01 - 至今）
角色：核心开发
技术栈：Spring Cloud、MySQL、Redis
项目描述：
负责用户中心微服务的开发，包括用户注册、登录、个人信息管理等功能。
使用 JWT 实现统一认证，支持多端登录。
设计并实现了用户等级体系，提升用户活跃度 20%。

【证书荣誉】
- 软件设计师（中级）
- 大学英语六级

【自我评价】
3 年后端开发经验，熟悉 Java 生态系统，有电商系统开发经验。
工作认真负责，善于学习新技术，具备良好的团队协作能力。
    """.strip()

    logger.info(
        f"parse_resume.done: path={resume_file_path}, "
        f"text_length={len(mock_resume_text)}"
    )

    return {
        "resume_text": mock_resume_text,
        "structured_data": None,
        "dimension_scores": [],
        "final_score": 0.0,
        "recommendation": "",
        "threshold_passed": False,
        "report": None,
        "fallback_used": False,
    }


# ──────────────────────────────────────────────────────────────
# 节点②：extract_structured — LLM 结构化提取
# ──────────────────────────────────────────────────────────────

async def extract_structured_node(state: ResumeState) -> dict:
    """
    用 LLM Function Calling 把原始文本提取成结构化简历（ResumeStructured）。
    """
    resume_text = state["resume_text"]
    target_position = state.get("target_position", "后端开发")

    # 超长截断：截前 4000 字，防止超出 context 并省 token
    text_for_llm = resume_text[:4000] if len(resume_text) > 4000 else resume_text

    prompt = EXTRACT_STRUCTURED_PROMPT.format(
        target_position=target_position,
        resume_text=text_for_llm,
    )

    structured_dict = None
    for attempt in range(2):  # 最多尝试 2 次
        try:
            llm = _get_llm("resume", temperature=0)
            structured_llm = llm.with_structured_output(ResumeStructured)
            result = await structured_llm.ainvoke([
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ])
            if result is None:
                raise ValueError("structured output returned None")
            structured_dict = result.model_dump()
            break
        except Exception as e:
            if attempt == 0:
                logger.warning(f"extract_structured.retry: {e}")
                await asyncio.sleep(0.5)
            else:
                logger.warning(f"extract_structured.failed: {e}")

    if structured_dict is None:
        # 两次都失败 → 降级为空结果
        structured_dict = ResumeStructured(name="未能提取").model_dump()
        logger.warning("extract_structured.fallback: 结构化提取失败")

    logger.info(
        f"extract_structured.done: "
        f"name={structured_dict.get('name', '')}, "
        f"projects={len(structured_dict.get('projects', []))}"
    )

    return {"structured_data": structured_dict}


# ──────────────────────────────────────────────────────────────
# 节点③：six_dimension_score — 六维度并行评审（fan-out）
# ──────────────────────────────────────────────────────────────

async def six_dimension_score_node(state: ResumeState) -> dict:
    """
    六维度并行评审节点。

    同时发起 6 个 LLM 请求，各自独立评分，最后算加权综合分。
    这是典型的 fan-out 模式，显著提升处理速度。
    """
    structured = state.get("structured_data") or {}
    resume_text = state["resume_text"]
    target_position = state.get("target_position", "后端开发")

    # 构建精简结构化摘要
    structured_summary = _build_structured_summary(structured, target_position)

    # 单个维度评审逻辑
    async def review_one_dimension(dim: dict) -> dict:
        """评审单个维度，返回该维度的评分结果 dict"""
        prompt_template = DIMENSION_REVIEW_PROMPTS.get(dim["key"], "")
        if not prompt_template:
            return _empty_dimension_score(dim)

        prompt = prompt_template.format(
            target_position=target_position,
            structured_summary=structured_summary,
            resume_text=resume_text[:3000],
            focus=dim["focus"],
        )

        for attempt in range(2):  # 最多尝试 2 次
            try:
                llm = _get_llm("resume", temperature=0)
                structured_llm = llm.with_structured_output(DimensionScore)
                result: DimensionScore = await structured_llm.ainvoke([
                    SystemMessage(content=SYSTEM_PROMPT),
                    HumanMessage(content=prompt),
                ])
                if result is None:
                    raise ValueError("structured output returned None")

                d = result.model_dump()
                d["dimension"] = dim["name"]  # 中文维度名
                d["dimension_key"] = dim["key"]  # 英文标识
                d["weight"] = dim["weight"]  # 维度权重
                return d
            except Exception as e:
                if attempt == 0:
                    logger.warning(
                        f"six_dimensions.retry: dim={dim['name']}, error={e}")
                    await asyncio.sleep(0.5)
                else:
                    logger.warning(
                        f"six_dimensions.failed: dim={dim['name']}, error={e}")
                    return _empty_dimension_score(dim)

    # 六维度并行/串行执行（串行模式用于评测基准对比）
    import time as _time
    from app.config import get_settings

    mode = (state.get("scoring_mode")
            or get_settings().resume_scoring_mode or "parallel").lower()
    started = _time.perf_counter()
    if mode == "serial":
        dimension_scores = []
        for dim in SIX_DIMENSIONS:
            dimension_scores.append(await review_one_dimension(dim))
    else:
        tasks = [review_one_dimension(dim) for dim in SIX_DIMENSIONS]
        dimension_scores = await asyncio.gather(*tasks)
    elapsed_ms = round((_time.perf_counter() - started) * 1000, 1)

    # 计算加权综合分 = Σ(得分 × 权重)
    final_score = sum(d["score"] * d["weight"] for d in dimension_scores)
    final_score = round(final_score, 2)

    # 检查是否有降级
    fallback_used = any(d.get("fallback_used", False) for d in dimension_scores)

    logger.info(
        f"six_dimension_score.done: mode={mode}, "
        f"elapsed_ms={elapsed_ms}, "
        f"final_score={final_score}, fallback={fallback_used}"
    )

    return {
        "dimension_scores": dimension_scores,
        "final_score": final_score,
        "fallback_used": fallback_used,
    }


# ──────────────────────────────────────────────────────────────
# 节点④：calculate_final — 计算加权综合得分
# ──────────────────────────────────────────────────────────────

async def calculate_final_node(state: ResumeState) -> dict:
    """
    计算最终综合得分节点。

    注：加权计算已经在 six_dimension_score_node 中完成，
    这里主要做二次校验和格式化，确保分数正确。

    实际项目中可能在这里做：
    - 分数异常值检测
    - 与历史数据对比
    - 特殊加分/扣分规则
    """
    dimension_scores = state.get("dimension_scores", [])
    final_score = state.get("final_score", 0.0)

    # 二次校验：重新计算加权分
    recalculated = sum(
        d.get("score", 0) * d.get("weight", 0)
        for d in dimension_scores
    )
    recalculated = round(recalculated, 2)

    # 如果差异较大，以重算结果为准
    if abs(final_score - recalculated) > 0.1:
        logger.warning(
            f"calculate_final.score_mismatch: "
            f"original={final_score}, recalculated={recalculated}")
        final_score = recalculated

    logger.info(f"calculate_final.done: final_score={final_score}")

    return {"final_score": final_score}


# ──────────────────────────────────────────────────────────────
# 节点⑤：threshold_check — 阈值检查（是否通过初筛）
# ──────────────────────────────────────────────────────────────

async def threshold_check_node(state: ResumeState) -> dict:
    """
    初筛阈值检查节点。

    业务逻辑：
    - 综合得分 >= 60 分 → 通过初筛 → 进入推荐流程
    - 综合得分 < 60 分 → 不通过 → 标记 not_recommend

    同时根据得分确定推荐等级：
    - >= 85: strong_recommend（强烈推荐）
    - 60-84: recommend（推荐）
    - < 60: not_recommend（不推荐）
    """
    final_score = state.get("final_score", 0.0)

    if final_score >= 85:
        recommendation = "strong_recommend"
        threshold_passed = True
    elif final_score >= SCREEN_THRESHOLD:
        recommendation = "recommend"
        threshold_passed = True
    else:
        recommendation = "not_recommend"
        threshold_passed = False

    logger.info(
        f"threshold_check.done: score={final_score}, "
        f"recommendation={recommendation}, passed={threshold_passed}"
    )

    return {
        "recommendation": recommendation,
        "threshold_passed": threshold_passed,
    }


# ──────────────────────────────────────────────────────────────
# 节点⑥：generate_report — 生成综合报告
# ──────────────────────────────────────────────────────────────

async def generate_report_node(state: ResumeState) -> dict:
    """
    生成简历初筛综合报告节点。

    综合各维度评分和问题，生成一份结构化的初筛报告，
    供招聘专员快速了解候选人情况。
    """
    structured = state.get("structured_data") or {}
    dimension_scores = state.get("dimension_scores", [])
    final_score = state.get("final_score", 0.0)
    recommendation = state.get("recommendation", "not_recommend")
    target_position = state.get("target_position", "")

    # 构建各维度评分汇总文本
    scores_summary = "\n".join(
        f"- {d['dimension']}：{d['score']}分（权重{int(d['weight'] * 100)}%）"
        f" — 问题：{', '.join(d.get('issues', [])[:2]) or '无'}"
        for d in dimension_scores
    )

    # 构建所有问题汇总文本
    all_issues = []
    for d in dimension_scores:
        for issue in d.get("issues", []):
            all_issues.append(f"[{d['dimension']}] {issue}")
    all_issues_text = "\n".join(f"- {i}" for i in all_issues) or "（无明显问题）"

    # 候选人姓名
    candidate_name = structured.get("name", "候选人")

    # 调用 LLM 生成报告
    prompt = REPORT_GENERATION_PROMPT.format(
        candidate_name=candidate_name,
        target_position=target_position,
        scores_summary=scores_summary,
        final_score=final_score,
        recommendation=recommendation,
        all_issues_text=all_issues_text,
    )

    report_dict = None
    for attempt in range(2):
        try:
            llm = _get_llm("resume", temperature=0)
            structured_llm = llm.with_structured_output(ResumeReport)
            result = await structured_llm.ainvoke([
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ])
            if result is None:
                raise ValueError("structured output returned None")
            report_dict = result.model_dump()
            # 回填维度评分详情
            report_dict["dimension_scores"] = dimension_scores
            break
        except Exception as e:
            if attempt == 0:
                logger.warning(f"generate_report.retry: {e}")
                await asyncio.sleep(0.5)
            else:
                logger.warning(f"generate_report.failed: {e}")

    if report_dict is None:
        # 降级：用模板生成基础报告
        report_dict = {
            "candidate_name": candidate_name,
            "target_position": target_position,
            "final_score": final_score,
            "recommendation": recommendation,
            "highlights": ["简历内容已提交，请人工复核"],
            "core_concerns": all_issues[:3] if all_issues else ["暂无"],
            "overall_comment":
                f"综合评分 {final_score} 分，"
                f"{'通过初筛' if final_score >= SCREEN_THRESHOLD else '未通过初筛'}。",
            "dimension_scores": dimension_scores,
            "suggestions": ["请参考各维度详细反馈"],
            "fallback_used": True,
        }

    logger.info(
        f"generate_report.done: name={candidate_name}, "
        f"recommendation={recommendation}"
    )

    return {
        "report": report_dict,
        "structured_output": {
            "resume_id": state.get("resume_id", ""),
            "candidate_name": candidate_name,
            "target_position": target_position,
            "final_score": final_score,
            "recommendation": recommendation,
            "threshold_passed": state.get("threshold_passed", False),
            "dimension_scores": dimension_scores,
            "report": report_dict,
        },
    }

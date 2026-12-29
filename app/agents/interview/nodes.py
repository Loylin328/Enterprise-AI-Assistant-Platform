# app/agents/interview/nodes.py
"""
AI 初面 Agent 节点实现
======================
实现 AI 初面 Agent 图中所有节点的业务逻辑。

节点列表：
1. start_interview_node - 面试开始（初始化 + 热身开场）
2. ask_question_node - 提出问题（根据阶段生成问题）
3. receive_answer_node - 接收回答（用户输入，由外部注入 messages）
4. assess_answer_node - 评估回答（Think + 结构化输出双轨）
5. decide_next_node - 决策下一步（追问/换题/转阶段/结束）
6. generate_report_node - 生成面试评估报告

五个面试阶段（状态机）：
    warm_up → technical → project → candidate_question → summary
"""

import asyncio
import logging
import json
from typing import Any, List, Dict, Optional

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from app.agents.interview.state import (
    InterviewState,
    InterviewStage,
    AnswerQuality,
    AnswerAssessment,
    InterviewReport,
    DimensionEval,
)
from app.agents.interview.prompts import (
    SYSTEM_PROMPT,
    WARM_UP_OPENING_PROMPT,
    WARM_UP_ASSESSMENT_PROMPT,
    TECH_QUESTION_GENERATE_PROMPT,
    ASSESS_ANSWER_THINK_PROMPT,
    ASSESS_ANSWER_PROMPT,
    FOLLOWUP_QUESTION_PROMPT,
    STAGE_TRANSITION_PROMPTS,
    CANDIDATE_QUESTION_RESPONSE_PROMPT,
    CLOSING_PROMPT,
    REPORT_GENERATION_PROMPT,
)

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────
# 配置常量
# ──────────────────────────────────────────────────────────────

DEFAULT_MAX_TURNS = 30          # 面试总轮数上限
MAX_FOLLOWUP_PER_QUESTION = 2   # 同一道题最多追问次数

# 各阶段最少/最多轮数
STAGE_MIN_TURNS = {
    InterviewStage.WARM_UP.value: 1,       # 热身至少 1 轮
    InterviewStage.TECHNICAL.value: 5,     # 技术考察至少 5 轮
    InterviewStage.PROJECT.value: 3,       # 项目深挖至少 3 轮
    InterviewStage.CANDIDATE_QUESTION.value: 1,  # 反问至少 1 轮
}
STAGE_MAX_TURNS = {
    InterviewStage.WARM_UP.value: 2,       # 热身最多 2 轮
    InterviewStage.TECHNICAL.value: 10,    # 技术考察最多 10 轮
    InterviewStage.PROJECT.value: 8,       # 项目深挖最多 8 轮
    InterviewStage.CANDIDATE_QUESTION.value: 3,  # 反问最多 3 轮
}

TECH_QUESTION_COUNT = 8         # 生成的技术题数量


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


def _get_llm(agent_type: str = "interview", temperature: float = 0.7):
    """统一从配置中心获取 LLM 实例。"""
    from app.core.llm_factory import LLMFactory

    return LLMFactory.get_llm(agent_type, temperature=temperature)


class _MockLLM:
    """Mock LLM，用于无模型环境下的演示和测试"""

    def __init__(self, temperature=0.7):
        self.temperature = temperature

    async def ainvoke(self, messages):
        last_msg = messages[-1] if messages else None
        content = _get_message_content(last_msg) if last_msg else ""

        # 热身开场
        if "请先做个简单的自我介绍" in content:
            return AIMessage(
                content="你好，张三，欢迎参加后端开发工程师岗位的初面。"
                        "我是今天的面试官，接下来我们会有大约30分钟的交流。"
                        "请先做个简单的自我介绍吧，可以说说你的教育背景、技术栈和项目经历。"
            )

        # 技术题生成
        if "道技术面试题" in content:
            questions = [
                {"id": "t1", "content": "请解释一下 Spring IoC 的工作原理",
                 "difficulty": "medium", "tags": ["Spring", "IoC"]},
                {"id": "t2", "content": "MySQL 索引的底层数据结构是什么？为什么用 B+ 树？",
                 "difficulty": "medium", "tags": ["MySQL", "索引"]},
                {"id": "t3", "content": "Redis 为什么这么快？",
                 "difficulty": "easy", "tags": ["Redis", "性能"]},
                {"id": "t4", "content": "请说说你对微服务架构的理解",
                 "difficulty": "medium", "tags": ["微服务", "架构"]},
                {"id": "t5", "content": "什么是分布式事务？有哪些解决方案？",
                 "difficulty": "hard", "tags": ["分布式", "事务"]},
                {"id": "t6", "content": "HashMap 和 ConcurrentHashMap 的区别",
                 "difficulty": "easy", "tags": ["Java", "集合"]},
                {"id": "t7", "content": "JVM 垃圾回收机制是怎样的？",
                 "difficulty": "hard", "tags": ["JVM", "GC"]},
                {"id": "t8", "content": "HTTP 和 HTTPS 的区别是什么？",
                 "difficulty": "easy", "tags": ["网络", "HTTP"]},
            ]
            return AIMessage(content=json.dumps(questions, ensure_ascii=False))

        # 回答评估
        if "评估候选人对以下面试问题的回答质量" in content:
            return _MockStructuredOutput({
                "quality": "adequate",
                "score": 72,
                "confidence": 0.8,
                "key_points": ["基本概念正确", "方向正确"],
                "missing_points": ["缺少底层原理说明", "未提及实现细节"],
                "reasoning": "回答方向正确但缺乏深度，属于基本理解水平。",
            })

        # 追问生成
        if "生成一个合适的追问" in content:
            return AIMessage(
                content="那你能具体说说它的底层实现原理吗？"
                        "比如 Bean 的生命周期是怎样的？"
            )

        # 候选人提问回应
        if "候选人提问了以下问题" in content:
            return AIMessage(
                content="这是个好问题。我们团队目前主要使用 Spring Cloud 微服务架构，"
                        "配合 Kubernetes 做容器化部署。技术栈方面以 Java 为主，"
                        "也在探索 Go 语言在基础设施领域的应用。"
                        "还有其他问题吗？"
            )

        # 面试结束
        if "生成面试结束语" in content:
            return AIMessage(
                content="好的，今天的面试就到这里了，感谢你的参与。"
                        "我们会在 3 个工作日内通过邮件给出面试结果反馈。"
                        "祝你求职顺利，再见！"
            )

        # 报告生成
        if "生成五维度评估报告" in content:
            return _MockStructuredOutput({
                "candidate_name": "张三",
                "position": "后端开发工程师",
                "dimensions": [
                    {"dimension": "技术深度", "score": 72, "weight": 0.35,
                     "comment": "技术基础扎实，但深度有待提升",
                     "highlights": ["Spring IoC 理解正确", "Redis 基本原理清楚"],
                     "weaknesses": ["分布式事务理解较浅", "JVM GC 细节不足"]},
                    {"dimension": "表达逻辑", "score": 78, "weight": 0.20,
                     "comment": "表达清晰，有条理",
                     "highlights": ["回答结构清晰", "沟通顺畅"],
                     "weaknesses": ["有时过于啰嗦"]},
                    {"dimension": "项目经验", "score": 70, "weight": 0.25,
                     "comment": "有项目经验，但技术深度不足",
                     "highlights": ["参与过电商系统开发", "了解基本开发流程"],
                     "weaknesses": ["项目描述不够深入", "难点解决不突出"]},
                    {"dimension": "应变能力", "score": 75, "weight": 0.10,
                     "comment": "遇到不会的问题能诚实面对",
                     "highlights": ["态度诚恳", "不回避问题"],
                     "weaknesses": ["缺乏主动思考"]},
                    {"dimension": "整体印象", "score": 80, "weight": 0.10,
                     "comment": "态度积极，有学习意愿",
                     "highlights": ["态度认真", "有求知欲"],
                     "weaknesses": ["准备不够充分"]},
                ],
                "overall_score": 74,
                "recommendation": "pass",
                "strengths": ["技术基础扎实", "沟通表达清晰", "学习态度积极"],
                "weaknesses": ["技术深度不足", "项目经验较浅", "高级知识欠缺"],
                "overall_comment":
                    "候选人技术基础扎实，沟通表达清晰，有3年后端开发经验。"
                    "但技术深度和项目经验还有提升空间，建议进入下一轮技术深挖。",
                "suggested_topics": ["分布式事务原理", "JVM调优", "微服务治理"],
                "next_step": "建议进入下一轮技术深挖面试，重点考察分布式系统和性能优化能力。",
            })

        # 默认返回
        return AIMessage(content="（Mock LLM 回答）")


class _MockStructuredOutput:
    """模拟结构化输出对象"""

    def __init__(self, data: dict):
        self._data = data

    def model_dump(self) -> dict:
        return self._data


def _get_last_human_message(messages: list) -> str:
    """获取最后一条用户消息的文本内容"""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return _get_message_content(msg)
    return ""


def _get_last_ai_message(messages: list) -> str:
    """获取最后一条 AI 消息的文本内容"""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            return _get_message_content(msg)
    return ""


def _format_conversation_for_report(messages: list, limit: int = 40) -> str:
    """格式化对话历史供报告生成使用"""
    lines = []
    recent = messages[-limit:] if len(messages) > limit else messages
    for msg in recent:
        if isinstance(msg, HumanMessage):
            lines.append(f"候选人：{_get_message_content(msg)}")
        elif isinstance(msg, AIMessage):
            lines.append(f"面试官：{_get_message_content(msg)}")
    return "\n\n".join(lines)


# ──────────────────────────────────────────────────────────────
# 节点①：start_interview — 面试开始（初始化）
# ──────────────────────────────────────────────────────────────

async def start_interview_node(state: InterviewState) -> dict:
    """
    面试开始节点（首轮执行）。

    业务逻辑：
    1. 初始化面试状态（阶段、计数等）
    2. 生成技术题库（LLM 动态生成）
    3. 从简历数据中提取项目和技能信息
    4. 生成开场问候语

    只在首轮（total_turn_count == 0）执行完整初始化，
    后续轮次跳过初始化，直接进入正常流程。
    """
    interview_started = state.get("interview_started", False)
    if interview_started:
        # 已初始化，不做重复初始化
        return {"is_first_turn": False}

    position = state.get("position", "后端开发工程师")
    candidate_name = state.get("candidate_name", "候选人")
    resume_data = state.get("resume_data") or {}

    # ── 生成技术题库（以简历初筛结果为技术提问依据）──────────
    question_bank = await _generate_question_bank(
        position,
        resume_data=resume_data,
        resume_score=state.get("resume_score", 0.0) or 0.0,
    )

    # ── 提取简历项目信息 ────────────────────────────────────
    resume_projects = resume_data.get("projects", []) if resume_data else []
    resume_skills = resume_data.get("skills_list", []) if resume_data else []

    # ── 初始化阶段进度 ──────────────────────────────────────
    stage_progress = {
        InterviewStage.WARM_UP.value: {"completed": False, "turns": 0},
        InterviewStage.TECHNICAL.value: {"completed": False, "turns": 0},
        InterviewStage.PROJECT.value: {"completed": False, "turns": 0},
        InterviewStage.CANDIDATE_QUESTION.value: {"completed": False, "turns": 0},
        InterviewStage.SUMMARY.value: {"completed": False, "turns": 0},
    }

    # ── 生成开场问候 ────────────────────────────────────────
    try:
        llm = _get_llm("interview", temperature=0.7)
        prompt = WARM_UP_OPENING_PROMPT.format(
            position=position,
            candidate_name=candidate_name,
        )
        resp = await llm.ainvoke([
            SystemMessage(
                content=SYSTEM_PROMPT.format(position=position)),
            HumanMessage(content=prompt),
        ])
        opening_text = _get_message_content(resp).strip()
    except Exception as e:
        logger.warning(f"start_interview.opening_failed: {e}")
        opening_text = (
            f"你好，{candidate_name}，欢迎参加{position}岗位的初面。"
            f"请先做个简单的自我介绍吧。"
        )

    logger.info(
        f"start_interview.done: position={position}, "
        f"questions={len(question_bank)}, projects={len(resume_projects)}"
    )

    return {
        "is_first_turn": True,
        "interview_started": True,
        "current_stage": InterviewStage.WARM_UP.value,
        "stage_turn_count": 0,
        "total_turn_count": 0,
        "max_turns": DEFAULT_MAX_TURNS,
        "question_bank": question_bank,
        "questions_asked": [],
        "followup_count": 0,
        "project_index": 0,
        "interview_finished": False,
        "stage_progress": stage_progress,
        "assessment_history": [],
        "last_assessment": None,
        "final_report": None,
        "messages": [AIMessage(content=opening_text)],
        "fallback_used": len(question_bank) == 0,
    }


def _build_resume_context(resume_data: Optional[Dict], resume_score: float = 0.0) -> str:
    """把简历初筛结果整理成技术题库出题依据。"""
    data = resume_data or {}
    lines: List[str] = []
    if resume_score:
        lines.append(f"初筛综合得分：{resume_score}")

    screening = data.get("screening") or {}
    if screening:
        dims = screening.get("dimension_scores") or data.get("dimension_scores") or []
        if dims:
            lines.append("六维评分：" + "，".join(
                f"{d.get('dimension', '')}{d.get('score', '')}"
                for d in dims if d.get("dimension")
            ))
        concerns = screening.get("core_concerns") or []
        if concerns:
            lines.append("初筛关注点：" + "；".join(str(c) for c in concerns[:3]))
        highlights = screening.get("highlights") or []
        if highlights:
            lines.append("初筛亮点：" + "；".join(str(h) for h in highlights[:3]))

    skills = data.get("skills_list") or []
    if skills:
        lines.append("技能栈：" + "、".join(str(s) for s in skills[:15]))

    projects = data.get("projects") or []
    if projects:
        proj_lines = []
        for p in projects[:4]:
            name = p.get("name") or "未命名项目"
            tech = p.get("tech_stack") or []
            role = p.get("role") or ""
            proj_lines.append(
                f"{name}{('（' + role + '）') if role else ''}"
                f"{('：' + '、'.join(tech[:5])) if tech else ''}"
            )
        lines.append("项目经历：" + "；".join(proj_lines))

    return "\n".join(lines) if lines else "（暂无简历结构化信息）"


async def _generate_question_bank(
    position: str,
    resume_data: Optional[Dict] = None,
    resume_score: float = 0.0,
) -> List[Dict]:
    """根据岗位与简历初筛结果生成技术面试题库"""
    try:
        llm = _get_llm("interview", temperature=0.8)
        resume_context = _build_resume_context(resume_data, resume_score)
        prompt = TECH_QUESTION_GENERATE_PROMPT.format(
            position=position, count=TECH_QUESTION_COUNT,
            resume_context=resume_context)
        resp = await llm.ainvoke([HumanMessage(content=prompt)])
        text = _get_message_content(resp).strip()

        # 兼容 ```json 包裹
        if "```" in text:
            import re
            match = re.search(r'```(?:json)?\s*(\[.*?\])\s*```', text, re.DOTALL)
            if match:
                text = match.group(1)

        questions = json.loads(text)
        # 补充 asked 标记
        for q in questions:
            q["asked"] = False
        return questions
    except Exception as e:
        logger.warning(f"generate_question_bank.failed: {e}")
        # 兜底：返回基础题库
        return [
            {"id": f"fallback_{i}", "content": f"技术题{i+1}",
             "difficulty": "medium", "tags": ["通用"], "asked": False}
            for i in range(5)
        ]


# ──────────────────────────────────────────────────────────────
# 节点②：ask_question — 提出问题
# ──────────────────────────────────────────────────────────────

async def ask_question_node(state: InterviewState) -> dict:
    """
    提出问题节点。

    根据当前面试阶段，生成并提出下一个问题：
    - warm_up：已经在 start_interview 中问过了，这里做过渡
    - technical：优先生成针对性追问，否则从题库取下一道未问过的题
    - project：针对下一个项目进行深挖
    - candidate_question：等待候选人提问
    - summary：面试结束语
    """
    current_stage = state.get("current_stage", InterviewStage.WARM_UP.value)
    position = state.get("position", "后端开发工程师")
    candidate_name = state.get("candidate_name", "候选人")
    state_updates: Dict[str, Any] = {}

    ai_message = ""

    if current_stage == InterviewStage.WARM_UP.value:
        # 热身阶段：自我介绍已问过，过渡到技术环节
        ai_message = STAGE_TRANSITION_PROMPTS["to_technical"]

    elif current_stage == InterviewStage.TECHNICAL.value:
        question_bank = state.get("question_bank", [])
        questions_asked = list(state.get("questions_asked", []))
        current_question = state.get("current_question") or {}

        # 追问：基于上一题和回答动态生成，而不是重复已有题目
        if state.get("decision") == "followup" and current_question:
            try:
                llm = _get_llm("interview", temperature=0.7)
                prompt = FOLLOWUP_QUESTION_PROMPT.format(
                    question=current_question.get("content", ""),
                    quality=(state.get("last_assessment") or {}).get(
                        "quality", "adequate"),
                    answer=_get_last_human_message(state.get("messages", [])),
                    tech_tags=", ".join(current_question.get("tags", ["技术"])),
                    followup_num=state.get("followup_count", 0),
                )
                resp = await llm.ainvoke([HumanMessage(content=prompt)])
                ai_message = _get_message_content(resp).strip()
                if ai_message:
                    state_updates["current_question"] = {
                        "id": f"followup_{state.get('followup_count', 0)}",
                        "content": ai_message,
                        "tags": current_question.get("tags", ["技术"]),
                    }
            except Exception as e:
                logger.warning(f"ask_question.followup_failed: {e}")
                ai_message = ""

        # 普通换题：取下一道未问过的题
        if not ai_message:
            next_question = None
            for q in question_bank:
                if not q.get("asked") and q["id"] not in questions_asked:
                    next_question = q
                    break

            if next_question:
                ai_message = next_question["content"]
                updated_bank = []
                for q in question_bank:
                    item = dict(q)
                    if item["id"] == next_question["id"]:
                        item["asked"] = True
                    updated_bank.append(item)
                questions_asked.append(next_question["id"])
                state_updates.update({
                    "question_bank": updated_bank,
                    "current_question": dict(next_question),
                    "questions_asked": questions_asked,
                })
            else:
                # 题库用完了，立即切换到项目阶段，而不是空耗一轮
                ai_message = STAGE_TRANSITION_PROMPTS["to_project"]
                state_updates.update({
                    "current_stage": InterviewStage.PROJECT.value,
                    "stage_turn_count": 0,
                    "followup_count": 0,
                    "decision": "next_stage",
                })

    elif current_stage == InterviewStage.PROJECT.value:
        # 项目深挖：针对简历项目提问
        resume_data = state.get("resume_data") or {}
        projects = resume_data.get("projects", [])
        project_index = state.get("project_index", 0)

        if project_index < len(projects):
            project = projects[project_index]
            project_name = project.get("name", f"项目{project_index + 1}")
            ai_message = (
                f"接下来我们聊聊你做过的「{project_name}」项目吧。"
                f"你在这个项目中主要负责什么？遇到过哪些技术难点？"
            )
            state_updates["current_question"] = {
                "id": f"project_{project_index + 1}",
                "content": ai_message,
                "tags": ["项目", "行为"],
            }
        else:
            # 没有可深挖的项目，立即进入反问环节
            ai_message = STAGE_TRANSITION_PROMPTS["to_candidate_question"]
            state_updates.update({
                "current_stage": InterviewStage.CANDIDATE_QUESTION.value,
                "stage_turn_count": 0,
                "followup_count": 0,
                "decision": "next_stage",
            })

    elif current_stage == InterviewStage.CANDIDATE_QUESTION.value:
        # 反问环节：邀请候选人提问
        ai_message = STAGE_TRANSITION_PROMPTS["to_candidate_question"]

    elif current_stage == InterviewStage.SUMMARY.value:
        # 总结阶段：结束语
        try:
            llm = _get_llm("interview", temperature=0.5)
            prompt = CLOSING_PROMPT.format(
                position=position, candidate_name=candidate_name)
            resp = await llm.ainvoke([HumanMessage(content=prompt)])
            ai_message = _get_message_content(resp).strip()
        except Exception as e:
            logger.warning(f"ask_question.closing_failed: {e}")
            ai_message = "好的，今天的面试就到这里了，感谢你的参与。"

    logger.info(f"ask_question.done: stage={current_stage}")

    return {"messages": [AIMessage(content=ai_message)], **state_updates}


# ──────────────────────────────────────────────────────────────
# 节点③：receive_answer — 接收回答
# ──────────────────────────────────────────────────────────────

async def receive_answer_node(state: InterviewState) -> dict:
    """
    接收回答节点。

    实际上用户的回答是通过 messages 列表注入的（用户发的 HumanMessage），
    这个节点主要做一些验证和计数更新。

    在实际的 LangGraph 流程中，用户消息是通过 .ainvoke() 传入的，
    这里的节点做一些辅助处理。
    """
    messages = state.get("messages", [])
    current_stage = state.get("current_stage", "")
    stage_turn_count = state.get("stage_turn_count", 0)
    total_turn_count = state.get("total_turn_count", 0)

    # 获取最新的用户回答
    last_answer = _get_last_human_message(messages)

    # 更新轮数计数
    stage_turn_count += 1
    total_turn_count += 1

    # 更新阶段进度
    stage_progress = state.get("stage_progress", {})
    if current_stage in stage_progress:
        stage_progress[current_stage]["turns"] = stage_turn_count

    logger.info(
        f"receive_answer.done: stage={current_stage}, "
        f"stage_turn={stage_turn_count}, total_turn={total_turn_count}"
    )

    return {
        "stage_turn_count": stage_turn_count,
        "total_turn_count": total_turn_count,
        "stage_progress": stage_progress,
        "last_assessment": None,  # 重置，待 assess 节点填充
    }


# ──────────────────────────────────────────────────────────────
# 节点④：assess_answer — 评估回答（Think + 结构化输出双轨）
# ──────────────────────────────────────────────────────────────

async def assess_answer_node(state: InterviewState) -> dict:
    """
    回答评估节点（Think + Tool 双轨模式）。

    双轨评估：
    1. Think 轨：先用普通 LLM 做深度分析（思考链），不约束输出格式
    2. Structured 轨：用结构化输出 LLM 做正式评分，输出 AnswerAssessment

    两个轨并行执行，Think 的结果作为上下文注入到结构化评估中，
    提升评分的准确性和一致性。
    """
    messages = state.get("messages", [])
    current_stage = state.get("current_stage", "")

    # 反问、总结阶段不做评估；热身阶段的自我介绍单独评估表达质量
    if current_stage in (
        InterviewStage.CANDIDATE_QUESTION.value,
        InterviewStage.SUMMARY.value,
    ):
        return {
            "last_assessment": {
                "quality": "n/a",
                "confidence": 1.0,
                "reasoning": f"{current_stage} 阶段不做技术评估",
            }
        }

    # 获取问题和回答
    last_question = _get_last_ai_message(messages)
    last_answer = _get_last_human_message(messages)

    # 热身阶段按表达质量评估，其余阶段按技术方向评估
    is_warm_up = current_stage == InterviewStage.WARM_UP.value
    current_question = state.get("current_question") or {}
    tech_tags = ["自我介绍", "表达"] if is_warm_up else current_question.get("tags", ["技术"])
    tech_tags_str = ", ".join(tech_tags)

    # ── 双轨并行：Think 轨 + Structured 轨 ─────────────────

    async def think_track() -> str:
        """Think 轨：深度分析思考"""
        try:
            llm = _get_llm("interview", temperature=0.3)
            prompt = ASSESS_ANSWER_THINK_PROMPT.format(
                question=last_question,
                answer=last_answer,
                tech_tags=tech_tags_str,
            )
            resp = await llm.ainvoke([HumanMessage(content=prompt)])
            return _get_message_content(resp).strip()
        except Exception as e:
            logger.warning(f"assess_answer.think_failed: {e}")
            return ""

    async def structured_track(think_context: str = "") -> Dict:
        """Structured 轨：正式结构化评分"""
        try:
            llm = _get_llm("interview", temperature=0)
            structured_llm = llm.with_structured_output(AnswerAssessment)

            if is_warm_up:
                prompt_content = WARM_UP_ASSESSMENT_PROMPT.format(
                    question=last_question,
                    answer=last_answer,
                )
            else:
                prompt_content = ASSESS_ANSWER_PROMPT.format(
                    question=last_question,
                    answer=last_answer,
                    tech_tags=tech_tags_str,
                )
            if think_context:
                prompt_content += f"\n\n【参考分析】\n{think_context}"

            result: AnswerAssessment = await structured_llm.ainvoke([
                SystemMessage(content=SYSTEM_PROMPT.format(
                    position=state.get("position", ""))),
                HumanMessage(content=prompt_content),
            ])

            if result is None:
                raise ValueError("structured output returned None")

            return result.model_dump()
        except Exception as e:
            logger.warning(f"assess_answer.structured_failed: {e}")
            return {
                "quality": "adequate",
                "score": 60,
                "confidence": 0.5,
                "key_points": [],
                "missing_points": [],
                "reasoning": "评估失败，默认中等水平",
                "fallback_used": True,
            }

    # 先执行 Think，再用 Think 结果辅助结构化评估
    # （也可以完全并行，这里串行保证 Think 结果可用）
    think_context = await think_track()
    assessment = await structured_track(think_context)

    # 记录到评估历史
    assessment_history = state.get("assessment_history", [])
    assessment_history.append({
        "stage": current_stage,
        "question": last_question[:100],
        "quality": assessment["quality"],
        "score": assessment.get("score"),
        "confidence": assessment["confidence"],
    })

    logger.info(
        f"assess_answer.done: stage={current_stage}, "
        f"quality={assessment['quality']}, score={assessment.get('score')}, "
        f"confidence={assessment['confidence']}"
    )

    return {
        "last_assessment": assessment,
        "assessment_history": assessment_history,
    }


# ──────────────────────────────────────────────────────────────
# 节点⑤：decide_next — 决策下一步
# ──────────────────────────────────────────────────────────────

async def decide_next_node(state: InterviewState) -> dict:
    """
    决策下一步节点。

    根据当前阶段、回答质量、阶段进度等因素，
    决定下一步动作：
    - 继续追问（excellent/adequate 且未达追问上限）
    - 换题（weak/no_answer 或已达追问上限）
    - 切换阶段（当前阶段已完成足够轮数）
    - 结束面试（所有阶段完成或达到总轮数上限）

    返回的 decision 字段用于 graph 中的条件路由。
    """
    current_stage = state.get("current_stage", "")
    stage_turn_count = state.get("stage_turn_count", 0)
    total_turn_count = state.get("total_turn_count", 0)
    max_turns = state.get("max_turns", DEFAULT_MAX_TURNS)
    last_assessment = state.get("last_assessment") or {}
    quality = last_assessment.get("quality", "adequate")
    followup_count = state.get("followup_count", 0)

    # 总轮数超限 → 结束
    if total_turn_count >= max_turns:
        logger.info("decide_next: max_turns reached")
        return {
            "current_stage": InterviewStage.SUMMARY.value,
            "interview_finished": True,
            "decision": "finish",
        }

    min_turns = STAGE_MIN_TURNS.get(current_stage, 1)
    max_stage_turns = STAGE_MAX_TURNS.get(current_stage, 10)

    # ── 按阶段决策 ──────────────────────────────────────────

    if current_stage == InterviewStage.WARM_UP.value:
        # 热身阶段：自我介绍完成后直接进入技术考察
        if stage_turn_count >= min_turns:
            logger.info("decide_next: warm_up → technical")
            return {
                "current_stage": InterviewStage.TECHNICAL.value,
                "stage_turn_count": 0,
                "followup_count": 0,
                "decision": "next_stage",
            }
        return {"decision": "continue"}

    elif current_stage == InterviewStage.TECHNICAL.value:
        # 技术考察阶段
        # 判断是否应该切换阶段
        if stage_turn_count >= max_stage_turns:
            # 达到阶段最大轮数 → 项目深挖
            logger.info("decide_next: technical → project")
            return {
                "current_stage": InterviewStage.PROJECT.value,
                "stage_turn_count": 0,
                "followup_count": 0,
                "decision": "next_stage",
            }

        # 回答优秀且未超过追问上限 → 追问
        if quality == AnswerQuality.EXCELLENT.value and followup_count < MAX_FOLLOWUP_PER_QUESTION:
            logger.info("decide_next: technical → followup (excellent)")
            return {
                "followup_count": followup_count + 1,
                "decision": "followup",
            }

        # 回答一般且未追问过 → 追问一次
        if quality == AnswerQuality.ADEQUATE.value and followup_count == 0:
            logger.info("decide_next: technical → followup (adequate)")
            return {
                "followup_count": followup_count + 1,
                "decision": "followup",
            }

        # 其他情况 → 换题
        logger.info("decide_next: technical → next_question")
        return {
            "followup_count": 0,
            "decision": "next_question",
        }

    elif current_stage == InterviewStage.PROJECT.value:
        # 项目深挖阶段
        resume_data = state.get("resume_data") or {}
        projects = resume_data.get("projects", [])
        project_index = state.get("project_index", 0)

        # 所有项目都聊完了 → 反问环节
        if project_index >= len(projects) and stage_turn_count >= min_turns:
            logger.info("decide_next: project → candidate_question")
            return {
                "current_stage": InterviewStage.CANDIDATE_QUESTION.value,
                "stage_turn_count": 0,
                "followup_count": 0,
                "decision": "next_stage",
            }

        # 当前项目聊了几轮后 → 下一个项目
        if stage_turn_count >= 2 and project_index < len(projects) - 1:
            logger.info("decide_next: project → next_project")
            return {
                "project_index": project_index + 1,
                "stage_turn_count": 0,
                "followup_count": 0,
                "decision": "next_project",
            }

        # 回答优秀 → 继续追问
        if quality == AnswerQuality.EXCELLENT.value and followup_count < MAX_FOLLOWUP_PER_QUESTION:
            return {
                "followup_count": followup_count + 1,
                "decision": "followup",
            }

        return {"followup_count": 0, "decision": "continue"}

    elif current_stage == InterviewStage.CANDIDATE_QUESTION.value:
        # 反问阶段
        if stage_turn_count >= min_turns:
            logger.info("decide_next: candidate_question → summary")
            return {
                "current_stage": InterviewStage.SUMMARY.value,
                "stage_turn_count": 0,
                "interview_finished": True,
                "decision": "finish",
            }
        return {"decision": "continue"}

    elif current_stage == InterviewStage.SUMMARY.value:
        # 总结阶段 → 结束
        return {
            "interview_finished": True,
            "decision": "finish",
        }

    return {"decision": "continue"}


# ──────────────────────────────────────────────────────────────
# 节点⑥：generate_report — 生成面试评估报告
# ──────────────────────────────────────────────────────────────

async def generate_report_node(state: InterviewState) -> dict:
    """
    生成面试评估报告节点。

    综合整个面试过程的对话记录和评估历史，
    生成一份结构化的五维度评估报告，
    供招聘专员和用人部门决策参考。
    """
    messages = state.get("messages", [])
    candidate_name = state.get("candidate_name", "候选人")
    position = state.get("position", "")
    total_turns = state.get("total_turn_count", 0)
    resume_score = state.get("resume_score", 0.0)

    # 格式化对话历史
    conversation_text = _format_conversation_for_report(messages, limit=40)

    # 调用 LLM 生成报告
    try:
        llm = _get_llm("interview", temperature=0.3)
        structured_llm = llm.with_structured_output(InterviewReport)

        prompt = REPORT_GENERATION_PROMPT.format(
            candidate_name=candidate_name,
            position=position,
            total_turns=total_turns,
            resume_score=resume_score,
            conversation=conversation_text,
        )

        result: InterviewReport = await structured_llm.ainvoke([
            SystemMessage(content=SYSTEM_PROMPT.format(position=position)),
            HumanMessage(content=prompt),
        ])

        if result is None:
            raise ValueError("structured output returned None")

        report_dict = result.model_dump()
        fallback_used = False

    except Exception as e:
        logger.warning(f"generate_report.failed: {e}")
        # 降级：基于评估历史生成简单报告
        assessment_history = state.get("assessment_history", [])
        avg_quality = _calculate_avg_quality(assessment_history)

        report_dict = {
            "candidate_name": candidate_name,
            "position": position,
            "dimensions": [
                {"dimension": "技术深度", "score": avg_quality, "weight": 0.35,
                 "comment": "基于答题表现评估",
                 "highlights": [], "weaknesses": []},
            ],
            "overall_score": avg_quality,
            "recommendation": "pass" if avg_quality >= 60 else "fail",
            "strengths": ["需人工复核"],
            "weaknesses": ["自动评估失败"],
            "overall_comment": "自动评估失败，请人工查看面试记录。",
            "suggested_topics": [],
            "next_step": "建议人工复核面试记录。",
        }
        fallback_used = True

    logger.info(
        f"generate_report.done: score={report_dict.get('overall_score')}, "
        f"recommendation={report_dict.get('recommendation')}"
    )

    return {
        "final_report": report_dict,
        "fallback_used": fallback_used,
        "structured_output": {
            "interview_id": state.get("interview_id", ""),
            "candidate_name": candidate_name,
            "position": position,
            "overall_score": report_dict.get("overall_score"),
            "recommendation": report_dict.get("recommendation"),
            "report": report_dict,
        },
    }


def _calculate_avg_quality(assessment_history: List[Dict]) -> int:
    """根据评估历史计算平均质量分数"""
    if not assessment_history:
        return 60

    quality_scores = {
        "excellent": 90,
        "adequate": 70,
        "weak": 40,
        "no_answer": 20,
    }

    scores = []
    for a in assessment_history:
        score = a.get("score")
        if score is not None:
            try:
                scores.append(int(score))
                continue
            except (TypeError, ValueError):
                pass
        if a.get("quality") in quality_scores:
            scores.append(quality_scores[a["quality"]])

    if not scores:
        return 60

    return int(sum(scores) / len(scores))

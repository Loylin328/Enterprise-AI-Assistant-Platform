# app/a2a/cards.py
"""
A2A Agent Card 定义
===================
为四个 Agent 生成符合 A2A 协议的 Agent Card，用于能力发现。

方案 A：所有 Agent 与主服务在同一 FastAPI 进程内，
对外通过 `/a2a/{agent}` 暴露标准 A2A 端点，
Agent Card 位于 `/a2a/{agent}/.well-known/agent-card.json`。
"""

from typing import Any, Dict, List

PROTOCOL_VERSION = "0.3.0"
SERVICE_VERSION = "1.0.0"

# 可被 A2A 调用的 Agent 列表（与 orchestrator / API 保持一致）
A2A_AGENT_IDS = ("qa", "exam", "resume", "interview")

AGENT_META: Dict[str, Dict[str, Any]] = {
    "qa": {
        "name": "企业智能助手 · 知识问答 Agent",
        "description": "企业知识库问答：四类 Query 路由（GENERAL / PRECISE / VAGUE / BROAD）、"
                       "BGE-M3 混合检索与重排、低置信度时经 MCP 联网搜索兜底。",
        "skill_id": "knowledge_qa",
        "skill_name": "企业知识问答",
        "skill_description": "回答企业制度、流程与培训相关问题；支持多轮会话与联网补充。",
        "tags": ["qa", "rag", "knowledge-base", "langgraph"],
        "examples": ["报销流程是什么？", "帮我查一下最新的AI新闻"],
    },
    "exam": {
        "name": "企业智能助手 · 培训考核 Agent",
        "description": "试卷自动批改：客观题/主观题/实操题三轨并行批改、薄弱点分析，"
                       "并在人工审核处挂起（A2A state=input-required），审核后发布最终成绩。",
        "skill_id": "exam_grading",
        "skill_name": "培训考核批改与人工审核",
        "skill_description": "提交试卷答案进行 AI 预批改；返回 input-required 等待人工审核决策，"
                             "审核通过后返回最终成绩。",
        "tags": ["exam", "grading", "human-in-the-loop", "langgraph"],
        "examples": ["提交一份包含客观题与主观题的试卷，等待人工审核"],
    },
    "resume": {
        "name": "企业智能助手 · 招聘初筛 Agent",
        "description": "简历解析与六维评分：岗位匹配度、项目深度、技能深度、表达规范性、"
                       "学历背景、职业稳定性，支持并行/串行评分与综合推荐结论。",
        "skill_id": "resume_screening",
        "skill_name": "简历初筛与六维评分",
        "skill_description": "输入简历文本，输出结构化信息、六维得分、综合评分与推荐结论。",
        "tags": ["resume", "screening", "scoring", "langgraph"],
        "examples": ["对一段简历文本进行初筛，目标岗位为 Python 后端开发实习生"],
    },
    "interview": {
        "name": "企业智能助手 · AI 初面 Agent",
        "description": "五阶段技术初面：结合简历结构化结果生成问题，按回答动态追问，"
                       "结束时输出五维能力评估报告。",
        "skill_id": "technical_interview",
        "skill_name": "五阶段技术初面",
        "skill_description": "发起或继续一场技术面试，返回面试官回复、当前阶段与评估结果。",
        "tags": ["interview", "multi-turn", "assessment", "langgraph"],
        "examples": ["开始一场 Python 后端实习生的技术面试"],
    },
}


def get_agent_card(agent: str, base_url: str) -> Dict[str, Any]:
    """构造指定 Agent 的 Agent Card。未知 agent 抛 KeyError。"""
    meta = AGENT_META[agent]
    base = (base_url or "http://127.0.0.1:8000").rstrip("/")
    return {
        "name": meta["name"],
        "description": meta["description"],
        "url": f"{base}/a2a/{agent}",
        "provider": {"organization": "Agent-Demo", "url": base},
        "version": SERVICE_VERSION,
        "protocolVersion": PROTOCOL_VERSION,
        "capabilities": {
            "streaming": True,
            "pushNotifications": False,
            "stateTransitionHistory": True,
        },
        "defaultInputModes": ["text/plain", "application/json"],
        "defaultOutputModes": ["text/plain", "application/json"],
        "skills": [{
            "id": meta["skill_id"],
            "name": meta["skill_name"],
            "description": meta["skill_description"],
            "tags": meta["tags"],
            "examples": meta["examples"],
            "inputModes": ["text/plain", "application/json"],
            "outputModes": ["text/plain", "application/json"],
        }],
        "supportsAuthenticatedExtendedCard": False,
    }


def list_agent_cards(base_url: str) -> List[Dict[str, Any]]:
    """列出全部 Agent 的 Agent Card（自定义发现入口 /a2a/agents）。"""
    return [get_agent_card(agent, base_url) for agent in A2A_AGENT_IDS]

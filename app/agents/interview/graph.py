# app/agents/interview/graph.py
"""
AI 初面 Agent 图构建
====================
使用 LangGraph StateGraph 构建 AI 初面 Agent 的完整状态图。

五阶段状态机：
    warm_up（热身）→ technical（技术考察）→ project（项目深挖）
    → candidate_question（候选人提问）→ summary（总结/报告）

图拓扑结构（多轮交互，每轮执行一次图）：

    START → start_interview → ask_question → [用户回答，外部注入]
            → receive_answer → assess_answer → decide_next
                ├─ continue/followup → ask_question（循环）
                ├─ next_stage → ask_question（下一阶段）
                └─ finish → generate_report → END

关键特性：
- 五阶段状态机：warm_up → technical → project → candidate_question → summary
- 条件分支跳转：根据回答质量和阶段进度动态决策
- Think + Tool 双轨评估：先思考再结构化输出，提升评估准确性
- MemorySaver 支持多轮对话状态持久化
- 流式输出：面试官说话支持流式展示
"""

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from app.agents.interview.state import InterviewState, InterviewStage
from app.agents.interview.nodes import (
    start_interview_node,
    ask_question_node,
    receive_answer_node,
    assess_answer_node,
    decide_next_node,
    generate_report_node,
)


# ──────────────────────────────────────────────────────────────
# 路由函数
# ──────────────────────────────────────────────────────────────

def _route_after_decide_next(state: InterviewState) -> str:
    """
    decide_next 之后的条件路由：
    根据决策结果决定图的走向。

    返回值：
    - ask_question：继续提问（追问/换题/下一阶段第一题）
    - generate_report：面试结束，生成报告
    """
    decision = state.get("decision", "continue")
    interview_finished = state.get("interview_finished", False)

    if interview_finished or decision == "finish":
        return "generate_report"

    return "ask_question"


def _route_entry(state: InterviewState) -> str:
    """
    入口路由：判断是首轮还是后续轮次。

    首轮：需要先执行 start_interview 初始化
    后续轮次：直接进入接收回答流程
    """
    # 首轮总轮数也是 0，不能用 total_turn_count 判断；
    # 使用 start_interview 写入的初始化标记来区分首轮和后续轮次。
    if state.get("interview_started", False):
        return "receive_answer"
    return "start_interview"


def build_interview_graph():
    """
    构建并编译 AI 初面 Agent 的 LangGraph 状态图。

    这是一个多轮交互的状态机：
    - 每一轮用户输入都会触发一次图执行
    - 通过 MemorySaver 持久化状态
    - 首轮执行初始化，后续轮次从接收回答开始

    Returns:
        CompiledGraph：编译后的图

    使用示例：
        # 首轮（触发初始化）
        graph = build_interview_graph()
        result = await graph.ainvoke(
            {
                "messages": [HumanMessage(content="你好，我是张三")],
                "interview_id": "iv_001",
                "candidate_id": "cand_001",
                "candidate_name": "张三",
                "tenant_id": "tenant_default",
                "position": "后端开发工程师",
                "resume_data": {...},  # 简历初筛结果
                "resume_score": 75.5,
            },
            config={"configurable": {"thread_id": "iv_001"}}
        )

        # 后续轮次（用户回答后）
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content="我做过电商项目...")]},
            config={"configurable": {"thread_id": "iv_001"}}
        )
    """
    builder = StateGraph(InterviewState)

    # ── 注册节点 ──────────────────────────────────────────────
    # ① 面试开始（初始化 + 开场）
    builder.add_node("start_interview", start_interview_node)
    # ② 提出问题
    builder.add_node("ask_question", ask_question_node)
    # ③ 接收回答（计数更新）
    builder.add_node("receive_answer", receive_answer_node)
    # ④ 评估回答（Think + 结构化双轨）
    builder.add_node("assess_answer", assess_answer_node)
    # ⑤ 决策下一步
    builder.add_node("decide_next", decide_next_node)
    # ⑥ 生成面试报告
    builder.add_node("generate_report", generate_report_node)

    # ── 入口路由：首轮 vs 后续轮次 ──────────────────────────
    builder.add_conditional_edges(
        START,
        _route_entry,
        {
            "start_interview": "start_interview",   # 首轮：先初始化
            "receive_answer": "receive_answer",     # 后续：直接接收回答
        },
    )

    # ── 首轮路径：start_interview → ask_question（直接问第一个问题）─
    # start_interview 已经生成了开场消息，直接进入提问循环
    # 实际上 start_interview 已经返回了 opening message，
    # 首轮用户还没说话，所以 start_interview 后直接到 END
    # 第二轮用户发送自我介绍后，才走 receive_answer 路径
    builder.add_edge("start_interview", END)

    # ── 正常交互路径（后续轮次）──────────────────────────────
    # receive_answer → assess_answer → decide_next
    builder.add_edge("receive_answer", "assess_answer")
    builder.add_edge("assess_answer", "decide_next")

    # ── 条件边：decide_next 后的路由 ────────────────────────
    builder.add_conditional_edges(
        "decide_next",
        _route_after_decide_next,
        {
            "ask_question": "ask_question",      # 继续提问
            "generate_report": "generate_report",  # 结束，生成报告
        },
    )

    # 提问后 → 结束本轮（等待用户下一条消息）
    builder.add_edge("ask_question", END)

    # 生成报告后 → 结束
    builder.add_edge("generate_report", END)

    # ── 编译（绑定 MemorySaver，支持多轮对话）──────────────
    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)


# ──────────────────────────────────────────────────────────────
# 模块自测
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    graph = build_interview_graph()
    print("✅ AI 初面 Agent 图编译成功")
    print(f"节点列表：{list(graph.nodes.keys())}")
    print(f"边数量：{len(list(graph.get_graph().edges))}")
    print("关键特性：")
    print("  - 五阶段状态机：warm_up → technical → project → candidate_question → summary")
    print("  - 条件分支跳转：根据回答质量和阶段进度动态决策")
    print("  - Think + Structured 双轨评估")
    print("  - MemorySaver 支持多轮对话状态持久化")
    print("  - 动态题库生成（LLM 根据岗位生成题目）")

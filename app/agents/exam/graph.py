# app/agents/exam/graph.py
"""
培训考核 Agent 图构建
====================
使用 LangGraph StateGraph 构建培训考核 Agent 的完整状态图。

图拓扑结构（三轨并行 fan-out + HitL interrupt）：

    START → parse_exam
              │
              ├──→ grade_objective ──┐
              ├──→ grade_subjective ──┤
              └──→ grade_practical ───┘
                        │
                  aggregate_results
                        │
                analyze_weak_points
                        │
                   human_review  ◄── interrupt（等待人工审核）
                        │
                   apply_review
                        │
                  publish_result → END

关键特性：
- 三轨并行 fan-out：客观题/主观题/实操题同时批改，提升效率
- HitL interrupt：AI 预批改后暂停，等待人工审核确认
- 薄弱点自动分析：基于错题生成个性化复习建议
- MemorySaver：支持中断恢复和状态持久化
"""

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from app.agents.exam.state import ExamState
from app.agents.exam.nodes import (
    parse_exam_node,
    grade_objective_node,
    grade_subjective_node,
    grade_practical_node,
    aggregate_results_node,
    analyze_weak_points_node,
    human_review_node,
    apply_review_node,
    publish_result_node,
)


def build_exam_graph():
    """
    构建并编译培训考核 Agent 的 LangGraph 状态图。

    Returns:
        CompiledGraph：编译后的图

    使用示例：
        # 首次运行（触发 interrupt 暂停）
        graph = build_exam_graph()
        result = await graph.ainvoke(
            {
                "messages": [],
                "exam_id": "exam_001",
                "submission_id": "sub_001",
                "user_id": "u001",
                "tenant_id": "tenant_default",
            },
            config={"configurable": {"thread_id": "exam_001_sub_001"}}
        )

        # 恢复执行（人工审核后）
        result = await graph.ainvoke(
            None,  # 不传新输入
            config={"configurable": {"thread_id": "exam_001_sub_001"}},
        )
    """
    builder = StateGraph(ExamState)

    # ── 注册节点 ──────────────────────────────────────────────
    # ① 解析试卷
    builder.add_node("parse_exam", parse_exam_node)
    # ② 客观题批改（三轨之一）
    builder.add_node("grade_objective", grade_objective_node)
    # ③ 主观题批改（三轨之二）
    builder.add_node("grade_subjective", grade_subjective_node)
    # ④ 实操题批改（三轨之三）
    builder.add_node("grade_practical", grade_practical_node)
    # ⑤ 汇总三轨结果
    builder.add_node("aggregate_results", aggregate_results_node)
    # ⑥ 薄弱点分析
    builder.add_node("analyze_weak_points", analyze_weak_points_node)
    # ⑦ 人工审核（interrupt 暂停点）
    builder.add_node("human_review", human_review_node)
    # ⑧ 应用审核决策
    builder.add_node("apply_review", apply_review_node)
    # ⑨ 发布结果
    builder.add_node("publish_result", publish_result_node)

    # ── 入口固定边 ────────────────────────────────────────────
    builder.add_edge(START, "parse_exam")

    # ── Fan-out：三轨并行批改 ────────────────────────────────
    # parse_exam 之后同时启动三条批改轨道
    builder.add_edge("parse_exam", "grade_objective")
    builder.add_edge("parse_exam", "grade_subjective")
    builder.add_edge("parse_exam", "grade_practical")

    # ── Fan-in：三轨结果汇总 ──────────────────────────────────
    # 三条轨道都完成后才进入 aggregate_results
    builder.add_edge("grade_objective", "aggregate_results")
    builder.add_edge("grade_subjective", "aggregate_results")
    builder.add_edge("grade_practical", "aggregate_results")

    # ── 后续线性流程 ──────────────────────────────────────────
    builder.add_edge("aggregate_results", "analyze_weak_points")
    builder.add_edge("analyze_weak_points", "human_review")
    builder.add_edge("human_review", "apply_review")
    builder.add_edge("apply_review", "publish_result")
    builder.add_edge("publish_result", END)

    # ── 编译（绑定 MemorySaver，支持 interrupt 恢复）────────
    checkpointer = MemorySaver()
    return builder.compile(
        checkpointer=checkpointer,
        interrupt_before=[],   # 不使用 interrupt_before
        interrupt_after=["human_review"],  # 在 human_review 之后暂停
    )


# ──────────────────────────────────────────────────────────────
# 模块自测
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    graph = build_exam_graph()
    print("✅ 培训考核 Agent 图编译成功")
    print(f"节点列表：{list(graph.nodes.keys())}")
    print(f"边数量：{len(list(graph.get_graph().edges))}")
    print("关键特性：")
    print("  - 三轨并行 fan-out（客观题/主观题/实操题同时批改）")
    print("  - HitL interrupt（human_review 后暂停，等待人工审核）")
    print("  - 薄弱点自动分析")
    print("  - MemorySaver 支持中断恢复")

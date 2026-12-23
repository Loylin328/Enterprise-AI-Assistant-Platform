# app/agents/resume/graph.py
"""
招聘初筛 Agent 图构建
====================
使用 LangGraph StateGraph 构建招聘初筛 Agent 的完整状态图。

图拓扑结构（六维并行 fan-out + 阈值检查）：

    START → parse_resume → extract_structured → six_dimension_score
                                                              ↓
                        END ← generate_report ← threshold_check ← calculate_final

关键特性：
- 六维度并行 fan-out：岗位匹配度/项目深度/技能深度/表达规范性/学历背景/职业稳定性同时评分
- 阈值检查：低于 60 分标记不推荐
- 结构化输出：完整的初筛报告，供招聘专员决策
- 一次性任务：无需 checkpointer（任务完成即结束）
"""

from langgraph.graph import StateGraph, START, END

from app.agents.resume.state import ResumeState
from app.agents.resume.nodes import (
    parse_resume_node,
    extract_structured_node,
    six_dimension_score_node,
    calculate_final_node,
    threshold_check_node,
    generate_report_node,
)


def build_resume_graph():
    """
    构建并编译招聘初筛 Agent 的 LangGraph 状态图。

    Returns:
        CompiledGraph：编译后的图

    使用示例：
        graph = build_resume_graph()
        result = await graph.ainvoke({
            "messages": [],
            "resume_id": "resume_001",
            "user_id": "candidate_001",
            "tenant_id": "tenant_default",
            "target_position": "后端开发工程师",
            "resume_file_path": "/tmp/resume.pdf",
        })
    """
    builder = StateGraph(ResumeState)

    # ── 注册节点 ──────────────────────────────────────────────
    # ① 解析简历文本
    builder.add_node("parse_resume", parse_resume_node)
    # ② LLM 结构化提取
    builder.add_node("extract_structured", extract_structured_node)
    # ③ 六维度并行评分（内部 fan-out，六个维度同时评）
    builder.add_node("six_dimension_score", six_dimension_score_node)
    # ④ 计算加权综合得分
    builder.add_node("calculate_final", calculate_final_node)
    # ⑤ 阈值检查（是否通过初筛）
    builder.add_node("threshold_check", threshold_check_node)
    # ⑥ 生成综合报告
    builder.add_node("generate_report", generate_report_node)

    # ── 线性流程：顺次连边 ──────────────────────────────────
    # 注意：六维度并行是在 six_dimension_score 节点内部通过 asyncio.gather 实现的
    # 因为六个维度共用相同的输入（结构化简历+原文），输出都是各自的评分结果
    # 所以不需要在图层面做 fan-out/fan-in，节点内部并发更简洁高效
    builder.add_edge(START, "parse_resume")
    builder.add_edge("parse_resume", "extract_structured")
    builder.add_edge("extract_structured", "six_dimension_score")
    builder.add_edge("six_dimension_score", "calculate_final")
    builder.add_edge("calculate_final", "threshold_check")
    builder.add_edge("threshold_check", "generate_report")
    builder.add_edge("generate_report", END)

    # ── 编译（不绑定 checkpointer：一次性任务，不需要断点恢复）──
    return builder.compile()


# ──────────────────────────────────────────────────────────────
# 模块自测
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    graph = build_resume_graph()
    print("✅ 招聘初筛 Agent 图编译成功")
    print(f"节点列表：{list(graph.nodes.keys())}")
    print(f"边数量：{len(list(graph.get_graph().edges))}")
    print("关键特性：")
    print("  - 六维度并行评分（岗位匹配度0.30 / 项目深度0.25 / 技能深度0.20")
    print("                      表达规范性0.10 / 学历背景0.10 / 职业稳定性0.05）")
    print("  - 阈值检查：低于 60 分标记 not_recommend")
    print("  - 综合报告生成：亮点/顾虑/建议 结构化输出")

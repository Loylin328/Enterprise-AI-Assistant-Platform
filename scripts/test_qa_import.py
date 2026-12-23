"""测试 LangGraph 编排层与 QA 图是否能正常导入/构建"""
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

print("=" * 60)
print("测试 1: 导入 LangGraph 编排层")
print("=" * 60)
try:
    from app.orchestrator import run_single_agent, get_graph, AgentType
    print("✅ 导入成功！")
except Exception as e:
    print(f"❌ 导入失败：{e}")
    traceback.print_exc()
    sys.exit(1)

print()
print("=" * 60)
print("测试 2: 构建 QA LangGraph 图")
print("=" * 60)
try:
    graph = get_graph(AgentType.QA.value)
    print(f"✅ 构建成功！节点：{list(graph.nodes.keys())}")
except Exception as e:
    print(f"❌ 构建失败：{e}")
    traceback.print_exc()
    sys.exit(1)

print()
print("🎉 全部通过！")

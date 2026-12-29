"""评测套件④：性能基准（简历六维度串行 vs 并行）

对同一批简历分别以 serial / parallel 两种模式完整执行简历初筛链路
（结构化抽取 → 六维度评分 → 综合分 → 阈值判断 → 报告生成），
统计：
- 样本量 N
- 每次处理时延的中位数 / P95 / min / max
- 失败率
- token 用量（prompt / completion / total）与估算成本
- 并行相对串行的时延下降比例

结果写入 scripts/eval/benchmark_results.json 并打印 Markdown 表。

用法：
    python scripts/eval/eval_performance.py --n 10
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.core.observability import (  # noqa: E402
    estimate_cost_cny, get_usage_snapshot, reset_usage,
)
from app.orchestrator import run_resume_agent  # noqa: E402
from scripts.eval.common import (  # noqa: E402
    SAMPLE_RESUME, TENANT_ID, latency_stats,
)

OUT_FILE = Path(__file__).resolve().parent / "benchmark_results.json"

_NAMES = ["张伟", "李娜", "王强", "刘洋", "陈静", "赵磊", "孙悦", "周涛", "吴敏", "郑凯"]
_COMPANIES = ["某科技有限公司", "云启数据", "智联信息", "星海网络", "辰光软件",
              "数舟科技", "蓝湾互联", "极光智能", "远山云", "微澜科技"]
_PROJECTS = ["企业智能问答平台", "招聘初筛与 AI 初面系统", "数据中台服务",
             "智能客服系统", "知识管理系统", "在线培训平台", "统一权限中心",
             "订单履约系统", "风控引擎", "日志分析平台"]


def build_resumes(n: int) -> List[str]:
    resumes = []
    for i in range(n):
        text = SAMPLE_RESUME
        text = text.replace("张伟", f"{_NAMES[i % len(_NAMES)]}{i + 1}号")
        text = text.replace("某科技有限公司", _COMPANIES[i % len(_COMPANIES)])
        text = text.replace("企业智能问答平台", _PROJECTS[i % len(_PROJECTS)])
        text = text.replace("招聘初筛与 AI 初面系统", _PROJECTS[(i + 3) % len(_PROJECTS)])
        # 微调量化数据，避免样本完全一致
        text = text.replace("P95 时延 420ms", f"P95 时延 {380 + i * 7}ms")
        text = text.replace("日均调用 3 万次", f"日均调用 {2 + i % 4} 万次")
        resumes.append(text)
    return resumes


async def run_once(mode: str, idx: int, resume_text: str) -> Dict[str, Any]:
    reset_usage()
    started = time.perf_counter()
    ok = False
    error = ""
    dims = 0
    try:
        result = await run_resume_agent(
            resume_id=f"bench_{mode}_{idx}",
            user_id=f"bench_user_{idx}",
            target_position="后端开发工程师",
            tenant_id=TENANT_ID,
            resume_text=resume_text,
            scoring_mode=mode,
        )
        dims = len(result.get("dimension_scores") or [])
        ok = dims == 6
        if not ok:
            error = f"dimension_scores={dims}"
    except Exception as exc:  # 记录失败率，不中断基准
        error = f"{type(exc).__name__}: {exc}"
    latency = time.perf_counter() - started
    usage = get_usage_snapshot()
    return {
        "index": idx,
        "ok": ok,
        "latency_s": round(latency, 3),
        "error": error,
        "llm_calls": usage["llm_calls"],
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "total_tokens": usage["total_tokens"],
    }


def summarize(mode: str, runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    ok_runs = [r for r in runs if r["ok"]]
    latencies = [r["latency_s"] for r in ok_runs]
    stats = latency_stats(latencies)
    n = len(runs)
    failed = n - len(ok_runs)
    avg_prompt = sum(r["prompt_tokens"] for r in ok_runs) / len(ok_runs) if ok_runs else 0
    avg_completion = sum(r["completion_tokens"] for r in ok_runs) / len(ok_runs) if ok_runs else 0
    avg_total = sum(r["total_tokens"] for r in ok_runs) / len(ok_runs) if ok_runs else 0
    avg_calls = sum(r["llm_calls"] for r in ok_runs) / len(ok_runs) if ok_runs else 0
    return {
        "mode": mode,
        "n": n,
        "success": len(ok_runs),
        "failed": failed,
        "failure_rate": round(failed / n, 4) if n else 0.0,
        "latency_s": stats,
        "avg_llm_calls": round(avg_calls, 2),
        "avg_tokens": {
            "prompt": round(avg_prompt),
            "completion": round(avg_completion),
            "total": round(avg_total),
        },
        "avg_cost_cny": estimate_cost_cny(round(avg_prompt), round(avg_completion)),
        "total_tokens": sum(r["total_tokens"] for r in ok_runs),
        "runs": runs,
    }


async def main(n: int, warmup: bool) -> int:
    resumes = build_resumes(n)
    if warmup:
        print("warmup: 预热模型连接 ...")
        await run_once("parallel", 9999, SAMPLE_RESUME)

    results: Dict[str, Any] = {}
    for mode in ("parallel", "serial"):
        print(f"\n{'-' * 60}\n开始 {mode} 基准：N={n} ...")
        runs = []
        for i, text in enumerate(resumes):
            r = await run_once(mode, i, text)
            runs.append(r)
            mark = "OK" if r["ok"] else f"FAIL({r['error']})"
            print(f"  {mode} [{i + 1}/{n}] {r['latency_s']:.2f}s "
                  f"tokens={r['total_tokens']} calls={r['llm_calls']} {mark}")
        results[mode] = summarize(mode, runs)

    par, ser = results["parallel"], results["serial"]
    par_med = par["latency_s"]["median"]
    ser_med = ser["latency_s"]["median"]
    reduction = round((ser_med - par_med) / ser_med * 100, 1) if ser_med else 0.0
    speedup = round(ser_med / par_med, 2) if par_med else 0.0

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n": n,
        "parallel": {k: v for k, v in par.items() if k != "runs"},
        "serial": {k: v for k, v in ser.items() if k != "runs"},
        "median_reduction_pct": reduction,
        "speedup_x": speedup,
        "runs": {"parallel": par["runs"], "serial": ser["runs"]},
    }
    OUT_FILE.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n{'=' * 70}")
    print(f"简历六维评分性能基准（N={n}，成功样本分别 {par['success']}/{ser['success']}）")
    print(f"{'指标':<18}{'并行(parallel)':<20}{'串行(serial)':<20}")
    print(f"{'中位时延 (s)':<18}{par_med:<20}{ser_med:<20}")
    print(f"{'P95 时延 (s)':<18}{par['latency_s']['p95']:<20}{ser['latency_s']['p95']:<20}")
    print(f"{'平均时延 (s)':<18}{par['latency_s']['mean']:<20}{ser['latency_s']['mean']:<20}")
    print(f"{'失败率':<18}{par['failure_rate']:<20}{ser['failure_rate']:<20}")
    print(f"{'平均 token/份':<18}{par['avg_tokens']['total']:<20}{ser['avg_tokens']['total']:<20}")
    print(f"{'平均成本 (元/份)':<18}{par['avg_cost_cny']:<20}{ser['avg_cost_cny']:<20}")
    print(f"中位时延下降: {reduction}%（约 {speedup}x 加速）")
    print(f"结果已保存: {OUT_FILE}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10, help="每种模式的样本量")
    parser.add_argument("--no-warmup", action="store_true")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(args.n, not args.no_warmup)))

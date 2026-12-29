# app/core/code_evaluator.py
"""
实操题代码评测服务
==================
优先调用外部评测服务（`CODE_EVAL_SERVICE_URL`），未配置或调用失败时
降级为本地隔离进程执行测试用例：
- 每次评测在独立临时目录 + 独立 Python 子进程（-I 隔离模式）中运行
- 单次评测受 `CODE_EVAL_TIMEOUT_SECONDS` 超时保护
- 自动发现学员代码中的目标函数，按 test_cases 逐条执行并比对结果
- 返回每条用例的 input/expected/actual/passed/error

test_cases 格式（兼容多种写法）：
    {"input": 5, "expected": 10}
    {"args": [5, 3], "expected": 8}
    {"args": [5], "kwargs": {"scale": 2}, "expected": 10}
    {"function": "two_sum", "args": [[2, 7], 9], "expected": [0, 1]}
"""

import asyncio
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from app.config import get_settings
from app.core.logger import get_logger

logger = get_logger(__name__)

_RUNNER_CODE = r'''
import io
import json
import sys
import contextlib
import inspect
import traceback

def _normalize(value):
    if isinstance(value, (set, tuple)):
        return list(value)
    return value

def _equal(actual, expected):
    if isinstance(expected, (list, tuple)) and isinstance(actual, (list, tuple)):
        if len(actual) != len(expected):
            return False
        return all(_equal(a, b) for a, b in zip(actual, expected))
    if isinstance(expected, float) or isinstance(actual, float):
        try:
            return math.isclose(float(actual), float(expected), rel_tol=1e-6, abs_tol=1e-6)
        except Exception:
            return actual == expected
    return _normalize(actual) == _normalize(expected)

def _pick_function(module, name=None):
    if name:
        fn = getattr(module, name, None)
        if callable(fn):
            return fn
    candidates = [
        obj for name_, obj in vars(module).items()
        if inspect.isfunction(obj)
        and getattr(obj, "__module__", "") == module.__name__
        and not name_.startswith("_")
    ]
    return candidates[0] if candidates else None

def main():
    payload = json.loads(sys.stdin.read())
    code = payload.get("code", "")
    test_cases = payload.get("test_cases", [])
    results = []
    ns = {"__name__": "student_solution"}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(code, "<student_code>", "exec"), ns)
    except Exception:
        err = traceback.format_exc(limit=3)
        for i, tc in enumerate(test_cases):
            results.append({
                "case_id": tc.get("case_id", f"test_{i}"),
                "input": tc.get("input", tc.get("args")),
                "expected": tc.get("expected"),
                "actual": None,
                "passed": False,
                "error": f"代码加载失败: {err}",
            })
        print("__EVAL_JSON__" + json.dumps(results, ensure_ascii=False, default=str))
        return

    for i, tc in enumerate(test_cases):
        case_id = tc.get("case_id", f"test_{i}")
        expected = tc.get("expected")
        args = tc.get("args")
        kwargs = tc.get("kwargs") or {}
        input_repr = tc.get("input", args)
        try:
            fn_name = tc.get("function") or tc.get("func")
            module = type(sys)("student_solution")
            module.__dict__.update(ns)
            fn = _pick_function(module, fn_name)
            if fn is None:
                raise ValueError("未找到可调用的函数（请定义顶层函数）")
            if args is None:
                if "input" in tc:
                    raw = tc["input"]
                    try:
                        sig = inspect.signature(fn)
                        positional = [
                            p for p in sig.parameters.values()
                            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                        ]
                        if isinstance(raw, (list, tuple)) and len(positional) > 1:
                            args = list(raw)
                        else:
                            args = [raw]
                    except Exception:
                        args = [raw]
                else:
                    args = []
            with contextlib.redirect_stdout(io.StringIO()):
                actual = fn(*args, **kwargs)
            passed = _equal(actual, expected)
            results.append({
                "case_id": case_id,
                "input": input_repr,
                "expected": expected,
                "actual": _normalize(actual),
                "passed": bool(passed),
                "error": "",
            })
        except Exception as exc:
            results.append({
                "case_id": case_id,
                "input": input_repr,
                "expected": expected,
                "actual": None,
                "passed": False,
                "error": f"{type(exc).__name__}: {exc}",
            })
    print("__EVAL_JSON__" + json.dumps(results, ensure_ascii=False, default=str))

import math
if __name__ == "__main__":
    main()
'''


def _summarize(
    results: List[Dict[str, Any]],
    backend: str,
    elapsed_ms: float,
    service_error: Optional[str] = None,
) -> Dict[str, Any]:
    total = len(results)
    passed = sum(1 for r in results if r.get("passed"))
    return {
        "results": results,
        "pass_count": passed,
        "total_count": total,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "backend": backend,
        "elapsed_ms": round(elapsed_ms, 1),
        "service_error": service_error,
    }


async def _evaluate_remote(
    code: str,
    test_cases: List[Dict[str, Any]],
    timeout: float,
) -> Dict[str, Any]:
    settings = get_settings()
    url = settings.code_eval_service_url.rstrip("/") + "/evaluate"
    async with httpx.AsyncClient(
        timeout=timeout + 2.0, trust_env=False
    ) as client:
        resp = await client.post(url, json={
            "code": code,
            "test_cases": test_cases,
            "language": "python",
            "timeout": timeout,
        })
        resp.raise_for_status()
        data = resp.json()
    results = data.get("results")
    if not isinstance(results, list):
        raise ValueError("评测服务返回格式错误：缺少 results 列表")
    return _summarize(results, backend="remote")


def _evaluate_local(
    code: str,
    test_cases: List[Dict[str, Any]],
    timeout: float,
) -> Dict[str, Any]:
    """本地隔离进程执行：临时目录 + 独立解释器 + 超时保护。"""
    if not code.strip():
        results = [{
            "case_id": tc.get("case_id", f"test_{i}"),
            "input": tc.get("input", tc.get("args")),
            "expected": tc.get("expected"),
            "actual": None,
            "passed": False,
            "error": "未提交代码",
        } for i, tc in enumerate(test_cases)]
        return _summarize(results, backend="local", elapsed_ms=0.0)

    with tempfile.TemporaryDirectory(prefix="code_eval_") as tmp:
        runner = Path(tmp) / "runner.py"
        runner.write_text(_RUNNER_CODE, encoding="utf-8")
        payload = json.dumps(
            {"code": code, "test_cases": test_cases}, ensure_ascii=False)
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [sys.executable, "-I", str(runner)],
            input=payload,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            cwd=tmp,
            env=env,
            shell=False,
        )
        stdout = proc.stdout or ""
        marker = "__EVAL_JSON__"
        if marker not in stdout:
            err = (proc.stderr or stdout or "评测进程异常退出").strip()
            results = [{
                "case_id": tc.get("case_id", f"test_{i}"),
                "input": tc.get("input", tc.get("args")),
                "expected": tc.get("expected"),
                "actual": None,
                "passed": False,
                "error": f"评测执行失败: {err[:300]}",
            } for i, tc in enumerate(test_cases)]
            return _summarize(results, backend="local", elapsed_ms=0.0)
        raw = stdout.split(marker, 1)[1].splitlines()[0]
        results = json.loads(raw)
        return _summarize(results, backend="local", elapsed_ms=0.0)


async def evaluate_code(
    code: str,
    test_cases: List[Dict[str, Any]],
    timeout: Optional[float] = None,
) -> Dict[str, Any]:
    """评测学员代码：远程评测服务优先，失败/未配置时本地子进程兜底。"""
    settings = get_settings()
    timeout = timeout or settings.code_eval_timeout_seconds or 5.0
    started = time.perf_counter()
    service_error: Optional[str] = None

    if settings.code_eval_service_url:
        try:
            summary = await _evaluate_remote(code, test_cases, timeout)
            summary["elapsed_ms"] = round(
                (time.perf_counter() - started) * 1000, 1)
            logger.info(
                "code_evaluator.remote_done",
                pass_count=summary["pass_count"],
                total=summary["total_count"],
                elapsed_ms=summary["elapsed_ms"],
            )
            return summary
        except Exception as exc:
            service_error = str(exc)
            logger.warning(
                "code_evaluator.remote_failed_fallback_local",
                error=service_error,
            )

    def _run_local() -> Dict[str, Any]:
        try:
            return _evaluate_local(code, test_cases, timeout)
        except subprocess.TimeoutExpired:
            results = [{
                "case_id": tc.get("case_id", f"test_{i}"),
                "input": tc.get("input", tc.get("args")),
                "expected": tc.get("expected"),
                "actual": None,
                "passed": False,
                "error": f"执行超时（>{timeout}s）",
            } for i, tc in enumerate(test_cases)]
            return _summarize(results, backend="local", elapsed_ms=0.0)

    loop = asyncio.get_running_loop()
    summary = await loop.run_in_executor(None, _run_local)
    summary["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 1)
    summary["service_error"] = service_error
    logger.info(
        "code_evaluator.local_done",
        pass_count=summary["pass_count"],
        total=summary["total_count"],
        elapsed_ms=summary["elapsed_ms"],
    )
    return summary

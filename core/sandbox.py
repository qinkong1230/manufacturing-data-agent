"""带 AST 静态检查和受限 builtins 的 Python 代码执行沙箱。"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from contextlib import redirect_stdout
from dataclasses import dataclass, field
import io
import re
import threading
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Global Chinese font configuration for matplotlib charts
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "PingFang SC",
    "Noto Sans CJK SC",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

_MPL_LOCK = threading.Lock()

# Modules allowed inside the sandbox
ALLOWED_MODULES: set[str] = {
    "pandas",
    "numpy",
    "matplotlib",
    "matplotlib.pyplot",
    "matplotlib.ticker",
    "matplotlib.dates",
    "math",
    "statistics",
    "datetime",
    "collections",
    "itertools",
    "functools",
    "operator",
    "decimal",
    "re",
    "json",
}

FORBIDDEN_CALLS: set[str] = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "memoryview",
}

FORBIDDEN_ATTRS: set[str] = {
    "__subclasses__",
    "__globals__",
    "__builtins__",
    "__class__",
    "__bases__",
    "__mro__",
    "__code__",
    "__closure__",
    "__import__",
    "__loader__",
    "__spec__",
    "__dict__",
    "__getattribute__",
    "__setattr__",
    "__delattr__",
    "to_pickle",
    "read_pickle",
    "to_sql",
    "read_sql",
}

DISK_IO_METHODS: set[str] = {
    "to_csv",
    "to_excel",
    "to_parquet",
    "to_feather",
    "to_hdf",
    "read_csv",
    "read_excel",
    "read_parquet",
    "read_json",
    "read_html",
}

SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "format": format,
    "frozenset": frozenset,
    "int": int,
    "isinstance": isinstance,
    "issubclass": issubclass,
    "iter": iter,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "next": next,
    "pow": pow,
    "print": print,
    "range": range,
    "repr": repr,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "type": type,
    "zip": zip,
    "True": True,
    "False": False,
    "None": None,
    "Exception": Exception,
    "ValueError": ValueError,
    "KeyError": KeyError,
    "TypeError": TypeError,
    "IndexError": IndexError,
    "ZeroDivisionError": ZeroDivisionError,
}


class SecurityViolationError(Exception):
    """Raised when generated Python code fails AST security validation."""


@dataclass
class SandboxResult:
    success: bool
    output: str
    charts: list[bytes] = field(default_factory=list)
    result_df: pd.DataFrame | None = None
    blocked_by_security: bool = False
    error_type: str = ""
    elapsed_ms: float = 0.0


def _sanitize_code(raw_code: str) -> str:
    """Strip markdown fences or leading/trailing whitespace from LLM code."""
    code = (raw_code or "").strip()
    fence = re.match(r"^```(?:python|py)?\s*\n(.*?)```$", code, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        code = fence.group(1).strip()
    return code


def _is_module_allowed(module_name: str) -> bool:
    if module_name in ALLOWED_MODULES:
        return True
    root = module_name.split(".")[0]
    return root in ALLOWED_MODULES


def validate_code_ast(code: str) -> ast.Module:
    """Parse and statically audit Python code against security rules."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise SyntaxError(f"语法错误（第 {exc.lineno} 行）：{exc.msg}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not _is_module_allowed(alias.name):
                    raise SecurityViolationError(
                        f"禁止导入受限模块 `{alias.name}`（仅允许 pandas/numpy/matplotlib 等数据分析白名单库）。"
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0 or not _is_module_allowed(mod):
                raise SecurityViolationError(
                    f"禁止从受限模块 `{mod or '.'}` 导入（仅允许数据分析白名单库）。"
                )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                raise SecurityViolationError(f"禁止调用高风险内置函数 `{node.func.id}()`。")
            if isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr in FORBIDDEN_ATTRS:
                    raise SecurityViolationError(f"禁止访问受限属性/方法 `.{attr}`。")
                if attr in DISK_IO_METHODS and (node.args or node.keywords):
                    raise SecurityViolationError(
                        f"禁止在沙箱内执行磁盘文件读写 `.{attr}(...)`；如需导出数据请赋值给 `result_df`。"
                    )
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRS:
                raise SecurityViolationError(f"禁止访问受限双下划线属性 `.{node.attr}`。")
        elif isinstance(node, ast.Name):
            if node.id in ("__builtins__", "__import__", "__loader__", "__spec__"):
                raise SecurityViolationError(f"禁止直接引用受限标识符 `{node.id}`。")

    return tree


def _safe_import(name: str, globals_dict=None, locals_dict=None, fromlist=(), level: int = 0):
    if level != 0 or not _is_module_allowed(name):
        raise SecurityViolationError(f"运行时拦截未授权模块导入：`{name}`")
    return __import__(name, globals_dict, locals_dict, fromlist, level)


def _execute_in_sandbox_sync(
    code: str,
    tree: ast.Module,
    df: pd.DataFrame,
    max_output_chars: int = 6000,
) -> SandboxResult:
    start = time.perf_counter()
    captured_charts: list[bytes] = []

    def _capture_figure(fig: matplotlib.figure.Figure, dpi: int = 150) -> None:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
        data = buf.getvalue()
        if data:
            captured_charts.append(data)

    def save_chart(dpi: int = 150) -> str:
        """Explicit helper inside sandbox to capture the current Matplotlib figure."""
        if not plt.get_fignums():
            return "当前没有活动图表可保存。"
        fig = plt.gcf()
        _capture_figure(fig, dpi=dpi)
        plt.close(fig)
        return f"已捕获第 {len(captured_charts)} 张图表。"

    sandbox_builtins = dict(SAFE_BUILTINS)
    sandbox_builtins["__import__"] = _safe_import

    exec_env: dict[str, Any] = {
        "__builtins__": sandbox_builtins,
        "df": df.copy(),
        "pd": pd,
        "np": np,
        "plt": plt,
        "save_chart": save_chart,
    }

    with _MPL_LOCK:
        plt.close("all")
        orig_plt_savefig = plt.savefig
        orig_fig_savefig = matplotlib.figure.Figure.savefig
        orig_plt_show = plt.show

        def _intercepted_plt_savefig(*args, **kwargs):
            dpi = kwargs.get("dpi", 150)
            if not isinstance(dpi, (int, float)):
                dpi = 150
            _capture_figure(plt.gcf(), dpi=int(dpi))

        def _intercepted_fig_savefig(self, *args, **kwargs):
            # Allow internal BytesIO capture to pass through unmodified
            if args and isinstance(args[0], io.BytesIO):
                return orig_fig_savefig(self, *args, **kwargs)
            dpi = kwargs.get("dpi", 150)
            if not isinstance(dpi, (int, float)):
                dpi = 150
            _capture_figure(self, dpi=int(dpi))

        def _intercepted_plt_show(*args, **kwargs):
            for fignum in list(plt.get_fignums()):
                fig = plt.figure(fignum)
                _capture_figure(fig, dpi=150)
                plt.close(fig)

        plt.savefig = _intercepted_plt_savefig
        matplotlib.figure.Figure.savefig = _intercepted_fig_savefig
        plt.show = _intercepted_plt_show

        io_buffer = io.StringIO()
        try:
            with redirect_stdout(io_buffer):
                if not tree.body:
                    return SandboxResult(
                        success=True,
                        output="代码为空。",
                        elapsed_ms=(time.perf_counter() - start) * 1000,
                    )

                if len(tree.body) > 1:
                    body_mod = ast.Module(body=tree.body[:-1], type_ignores=[])
                    exec(compile(body_mod, "<sandbox>", "exec"), exec_env)

                last_stmt = tree.body[-1]
                ret_val = None
                if isinstance(last_stmt, ast.Expr):
                    expr_code = compile(ast.Expression(last_stmt.value), "<sandbox>", "eval")
                    ret_val = eval(expr_code, exec_env)
                else:
                    tail_mod = ast.Module(body=[last_stmt], type_ignores=[])
                    exec(compile(tail_mod, "<sandbox>", "exec"), exec_env)

            # Fallback: capture any open figures the code created without calling savefig/save_chart
            for fignum in list(plt.get_fignums()):
                fig = plt.figure(fignum)
                if fig.get_axes():
                    _capture_figure(fig, dpi=150)
                plt.close(fig)

            stdout_text = io_buffer.getvalue().strip()
            parts: list[str] = []
            if stdout_text:
                parts.append(stdout_text)
            if ret_val is not None:
                parts.append(str(ret_val))

            if captured_charts:
                marker = f"[已成功生成 {len(captured_charts)} 张图表，无需重复绘图]"
                if "已成功生成" not in stdout_text and "图表已成功保存" not in stdout_text:
                    parts.append(marker)

            result_df = exec_env.get("result_df")
            if isinstance(result_df, pd.DataFrame):
                result_df = result_df.copy()
                parts.append(
                    f"[已捕获导出表 result_df：{result_df.shape[0]} 行 × {result_df.shape[1]} 列]"
                )
            else:
                result_df = None

            final_out = "\n".join(parts) if parts else "代码执行成功（无标准输出）。"
            if len(final_out) > max_output_chars:
                final_out = final_out[:max_output_chars] + "\n...[输出过长已截断]"

            return SandboxResult(
                success=True,
                output=final_out,
                charts=captured_charts,
                result_df=result_df,
                elapsed_ms=(time.perf_counter() - start) * 1000,
            )
        except SecurityViolationError as exc:
            return SandboxResult(
                success=False,
                output=f"安全沙箱拦截：{exc}",
                blocked_by_security=True,
                error_type="SecurityViolationError",
                elapsed_ms=(time.perf_counter() - start) * 1000,
            )
        except Exception as exc:
            return SandboxResult(
                success=False,
                output=f"{type(exc).__name__}: {exc}",
                error_type=type(exc).__name__,
                elapsed_ms=(time.perf_counter() - start) * 1000,
            )
        finally:
            plt.savefig = orig_plt_savefig
            matplotlib.figure.Figure.savefig = orig_fig_savefig
            plt.show = orig_plt_show
            plt.close("all")


def execute_python_safely(
    raw_code: str,
    df: pd.DataFrame,
    timeout_sec: float = 20.0,
) -> SandboxResult:
    """Validate Python code via AST and execute in an isolated sandbox with timeout."""
    start = time.perf_counter()
    code = _sanitize_code(raw_code)
    if not code:
        return SandboxResult(success=False, output="执行失败：代码内容为空。", error_type="EmptyCode")

    try:
        tree = validate_code_ast(code)
    except SecurityViolationError as exc:
        return SandboxResult(
            success=False,
            output=f"AST 安全沙箱拦截：{exc}",
            blocked_by_security=True,
            error_type="SecurityViolationError",
            elapsed_ms=(time.perf_counter() - start) * 1000,
        )
    except SyntaxError as exc:
        return SandboxResult(
            success=False,
            output=str(exc),
            error_type="SyntaxError",
            elapsed_ms=(time.perf_counter() - start) * 1000,
        )

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(_execute_in_sandbox_sync, code, tree, df)
    try:
        return future.result(timeout=timeout_sec)
    except FuturesTimeoutError:
        return SandboxResult(
            success=False,
            output=f"TimeoutError: 代码执行超过 {timeout_sec:.0f} 秒上限，已强制中止（请检查是否存在死循环或超大计算）。",
            error_type="TimeoutError",
            elapsed_ms=(time.perf_counter() - start) * 1000,
        )
    finally:
        executor.shutdown(wait=False, cancel_futures=True)

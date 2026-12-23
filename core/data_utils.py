"""Dataset loading (CSV/Excel with encoding fallback), profiling, and prompt suggestions."""

from __future__ import annotations

import io
from typing import Any

import pandas as pd


def decode_bytes(raw_bytes: bytes) -> str:
    """Decode bytes trying common UTF-8 and Chinese GB encodings."""
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def list_excel_sheets(raw_bytes: bytes) -> list[str]:
    """Return sheet names for an uploaded Excel workbook."""
    try:
        excel = pd.ExcelFile(io.BytesIO(raw_bytes))
        return [str(s) for s in excel.sheet_names]
    except ImportError as exc:
        raise ImportError("读取 Excel 需要安装 openpyxl：pip install openpyxl") from exc


def load_tabular_from_bytes(
    raw_bytes: bytes,
    file_name: str,
    sheet_name: str | int = 0,
) -> pd.DataFrame:
    """Load CSV or Excel file bytes into a DataFrame with encoding fallback."""
    suffix = file_name.lower().rsplit(".", 1)[-1] if "." in file_name else "csv"

    if suffix in ("xlsx", "xls"):
        try:
            return pd.read_excel(io.BytesIO(raw_bytes), sheet_name=sheet_name)
        except ImportError as exc:
            raise ImportError("读取 Excel 需要安装 openpyxl：pip install openpyxl") from exc

    last_err: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            return pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding)
        except UnicodeDecodeError as exc:
            last_err = exc
            continue
    if last_err is not None:
        return pd.read_csv(
            io.BytesIO(raw_bytes),
            encoding="utf-8",
            encoding_errors="replace",
        )
    raise ValueError(f"无法解析数据文件：{file_name}")


def build_data_quality_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute column-level schema, null ratio, cardinality, and sample values."""
    total = max(len(df), 1)
    rows: list[dict[str, Any]] = []
    for col in df.columns:
        series = df[col]
        non_null = int(series.notna().sum())
        missing = int(series.isna().sum())
        sample_vals = series.dropna().head(3).tolist()
        sample_str = ", ".join(str(v)[:20] for v in sample_vals)
        rows.append(
            {
                "列名": str(col),
                "数据类型": str(series.dtype),
                "非空数量": non_null,
                "缺失数量": missing,
                "缺失率": f"{missing / total:.1%}",
                "唯一值数": int(series.nunique(dropna=True)),
                "示例值": sample_str,
            }
        )
    return pd.DataFrame(rows)


def build_schema_prompt_block(df: pd.DataFrame, max_sample_rows: int = 3) -> str:
    """Construct compact, accurate schema + summary block for the LLM system prompt."""
    lines = [f"数据规模：{df.shape[0]} 行 × {df.shape[1]} 列", "字段明细："]
    for col in df.columns:
        s = df[col]
        null_cnt = int(s.isna().sum())
        if pd.api.types.is_numeric_dtype(s) and s.notna().any():
            stat = f"min={s.min():.4g}, mean={s.mean():.4g}, max={s.max():.4g}"
        else:
            top_vals = [str(v) for v in s.dropna().unique()[:4]]
            stat = f"nunique={s.nunique(dropna=True)}, examples={top_vals}"
        lines.append(f"  - {col} ({s.dtype}, nulls={null_cnt}): {stat}")

    preview = df.head(max_sample_rows).to_markdown(index=False)
    lines.append(f"\n前 {min(max_sample_rows, len(df))} 行示例：\n{preview}")
    return "\n".join(lines)


def generate_quick_prompts(df: pd.DataFrame, has_kb: bool = False) -> list[str]:
    """Generate context-aware quick prompt buttons tailored to the active dataset & KB."""
    cols = set(df.columns)
    if {"DefectRate", "QualityScore", "DefectStatus"}.issubset(cols):
        prompts = [
            "统计 DefectStatus=0 和 1 的样本数量与占比，并画柱状图展示",
            "找出与 DefectRate 相关性最高的 5 个指标，用水平条形图展示并给出业务解读",
            "对比良品与不良品在 QualityScore、SupplierQuality 和 DowntimePercentage 上的均值差异",
        ]
        if has_kb:
            prompts.append(
                "结合质检标准知识库，统计触发「不良率红线」或「停机率红线」的异常批次占比，并按 SOP 给出整改优先级建议"
            )
        else:
            prompts.append(
                "分析 ProductionCost 与 ProductionVolume 的关系，并按成本区间汇总不良率"
            )
        return prompts

    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()
    prompts = ["总结这份数据的整体分布、异常值与缺失情况，给出关键发现"]
    if cat_cols and num_cols:
        prompts.append(f"按 {cat_cols[0]} 分组统计 {num_cols[0]} 的均值与总数，并绘制柱状图")
    if len(num_cols) >= 2:
        prompts.append(f"分析 {num_cols[0]} 和 {num_cols[1]} 的相关性并绘制散点图")
    elif num_cols:
        prompts.append(f"绘制 {num_cols[0]} 的分布直方图，并标注均值和中位数")
    if has_kb:
        prompts.append("结合知识库中的业务标准，排查数据中的异常记录并输出整改建议")
    return prompts

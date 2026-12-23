"""Streamlit 前端入口。"""

from __future__ import annotations

from datetime import datetime
import io
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from core.agent import (
    DataAnalysisAgent,
    explain_error,
    fetch_available_models,
    format_error_detail,
)
from core.config import (
    DEFAULT_DATA_PATH,
    DEFAULT_KB_PATH,
    PROVIDER_PRESETS,
    get_default_api_key,
)
from core.data_utils import (
    build_data_quality_summary,
    generate_quick_prompts,
    list_excel_sheets,
    load_tabular_from_bytes,
)
from core.rag import HybridRAGStore, extract_text_from_file
from core.report import (
    export_report_html,
    export_report_markdown,
    strip_local_markdown_images,
)


@st.cache_data(show_spinner=False)
def cached_load_tabular(raw_bytes: bytes, file_name: str, sheet_name: str | int = 0) -> pd.DataFrame:
    return load_tabular_from_bytes(raw_bytes, file_name, sheet_name=sheet_name)


def get_rag_store() -> HybridRAGStore:
    if "rag_store" not in st.session_state:
        st.session_state["rag_store"] = HybridRAGStore()
    return st.session_state["rag_store"]


def render_message(msg: dict[str, Any], msg_index: int) -> None:
    with st.chat_message(msg["role"]):
        charts = msg.get("charts") or []
        content = strip_local_markdown_images(msg["content"]) if charts else msg["content"]
        st.markdown(content)
        for c_idx, chart_bytes in enumerate(charts, 1):
            caption = f"Agent 生成图表 ({c_idx}/{len(charts)})" if len(charts) > 1 else "Agent 生成图表"
            st.image(chart_bytes, caption=caption, width=720)
            st.download_button(
                label=f"下载图表 {c_idx} (PNG)" if len(charts) > 1 else "下载图表 (PNG)",
                data=chart_bytes,
                file_name=f"analysis_chart_{msg_index}_{c_idx}.png",
                mime="image/png",
                key=f"dl_chart_{msg_index}_{c_idx}",
            )

        result_df = msg.get("result_df")
        if isinstance(result_df, pd.DataFrame) and not result_df.empty:
            with st.expander(f"导出数据表结果（{result_df.shape[0]} 行 × {result_df.shape[1]} 列）"):
                st.dataframe(result_df.head(50), width="stretch")
                csv_bytes = result_df.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    label="下载结果表 (CSV)",
                    data=csv_bytes,
                    file_name=f"analysis_result_{msg_index}.csv",
                    mime="text/csv",
                    key=f"dl_df_{msg_index}",
                )

        pills: list[str] = []
        if msg.get("elapsed") is not None:
            pills.append(f"耗时 {msg['elapsed']:.1f}s")
        usage = msg.get("usage") or {}
        if usage.get("total_tokens"):
            pills.append(
                f"Tokens {usage['total_tokens']:,} "
                f"(入 {usage.get('prompt_tokens', 0):,} / 出 {usage.get('completion_tokens', 0):,})"
            )
        if msg.get("llm_calls"):
            pills.append(f"模型调用 {msg['llm_calls']} 次")
        if msg.get("self_repair_count"):
            pills.append(f"自动修复 {msg['self_repair_count']} 次")
        if msg.get("security_blocks"):
            pills.append(f"安全拦截 {msg['security_blocks']} 次")
        if pills:
            st.caption(" · ".join(pills))

        # Hybrid RAG evidence panel
        kb_chunks = msg.get("kb_chunks") or []
        if kb_chunks:
            with st.expander(f"检索到的知识库片段（命中 {len(kb_chunks)} 条）"):
                for i, c in enumerate(kb_chunks, 1):
                    st.markdown(
                        f"**片段 {i}** · 来源：`{c['source']}` · "
                        f"RRF=`{c['rrf_score']:.4f}` · 向量分=`{c['vector_score']:.2f}` · BM25=`{c['bm25_score']:.2f}`"
                    )
                    st.info(c["text"])

        # Execution trace & AST audit panel
        steps = msg.get("steps") or []
        if steps:
            with st.expander(f"执行轨迹与代码审计（共 {len(steps)} 步）"):
                for step in steps:
                    if step.get("blocked_by_security"):
                        badge = "安全拦截"
                    elif step.get("success", True):
                        badge = "成功"
                    else:
                        badge = "异常（触发自修复）"
                    st.markdown(
                        f"**Step {step['step_index']}** · `{step['tool_name']}` · "
                        f"{badge} · `{step.get('elapsed_ms', 0):.0f} ms`"
                    )
                    lang = "python" if step["tool_name"] == "python_sandbox" else "text"
                    st.code(step["tool_input"], language=lang)
                    st.caption(f"输出：{str(step['observation'])[:800]}")


# ---------- 1. 页面初始化 ----------
st.set_page_config(page_title="结合 RAG 的制造质检数据分析 Agent", layout="wide")

st.title("结合 RAG 的制造质检数据分析 Agent")
st.caption("上传 CSV/Excel，用自然语言做统计、绘图和质检标准检索")

if "messages" not in st.session_state:
    st.session_state["messages"] = []
if "pending_prompt" not in st.session_state:
    st.session_state["pending_prompt"] = None

rag_store = get_rag_store()


# ---------- 2. 侧边栏：模型、知识库与可观测性 ----------
with st.sidebar:
    st.header("模型设置")
    provider_names = list(PROVIDER_PRESETS.keys())
    provider = st.selectbox("模型服务商预设", provider_names, index=0)
    preset = PROVIDER_PRESETS[provider]

    if st.session_state.get("last_provider") != provider:
        st.session_state["cfg_base_url"] = preset["base_url"]
        st.session_state["cfg_model_name"] = preset["model"]
        st.session_state["cfg_embed_model"] = preset["embedding_model"]
        st.session_state["cfg_disable_thinking"] = provider == "智谱 GLM"
        env_key_val = get_default_api_key(provider)
        if env_key_val:
            st.session_state["cfg_api_key"] = env_key_val
        st.session_state["last_provider"] = provider
        st.session_state.pop("fetched_models", None)
    elif "cfg_disable_thinking" not in st.session_state:
        st.session_state["cfg_disable_thinking"] = provider == "智谱 GLM"

    if "cfg_api_key" not in st.session_state:
        st.session_state["cfg_api_key"] = get_default_api_key(provider)

    api_key = st.text_input(
        "大模型 API Key",
        key="cfg_api_key",
        type="password",
        placeholder="支持 .env 自动读取，或手动粘贴 Key",
    )
    base_url = st.text_input("API Base URL", key="cfg_base_url")
    model_name = st.text_input("模型名称", key="cfg_model_name")
    st.caption(preset["hint"])

    if st.button(
        "拉取可用模型",
        width="stretch",
        disabled=not (api_key.strip() and base_url.strip()),
    ):
        with st.spinner("正在获取可用模型列表..."):
            try:
                models = fetch_available_models(api_key, base_url)
                st.session_state["fetched_models"] = models
                if models:
                    st.success(f"获取到 {len(models)} 个可用模型")
                else:
                    st.warning("接口未返回可用模型列表，请手动填写模型名。")
            except Exception as exc:
                st.error(f"拉取失败：{format_error_detail(exc)}")

    fetched_models = st.session_state.get("fetched_models") or []
    if fetched_models:
        st.selectbox("选择已拉取的模型", fetched_models, key="picked_model_select")

        def _apply_picked_model() -> None:
            st.session_state["cfg_model_name"] = st.session_state["picked_model_select"]

        st.button("应用所选模型", width="stretch", on_click=_apply_picked_model)

    agent_mode_label = st.radio(
        "Agent 编排模式",
        options=["tool-calling（推荐，原生工具调用）", "ReAct 文本推理（兼容无工具接口模型）"],
        index=0,
    )
    agent_mode = "tool-calling" if agent_mode_label.startswith("tool-calling") else "react"

    disable_thinking = st.checkbox(
        "关闭深度思考（智谱 GLM-4.5 加速）",
        key="cfg_disable_thinking",
        help="向智谱接口传入 thinking=disabled，显著缩短 GLM-4.5 系列响应时间；非智谱模型请保持关闭。",
    )

    st.divider()
    st.header("Hybrid RAG 知识库")
    prefer_api_embed = st.checkbox(
        "优先使用语义 Embedding API",
        value=bool(preset["embedding_model"]),
        help="开启后优先调用 /embeddings 接口构建语义向量，若当前服务商不支持或调用失败则自动降级为本地哈希 + BM25 混合检索。",
    )
    embed_model = st.text_input(
        "Embedding 模型名（可选）",
        key="cfg_embed_model",
        disabled=not prefer_api_embed,
    )

    kb_files = st.file_uploader(
        "上传质检标准 / 操作手册（支持多文件）",
        type=["txt", "md", "pdf"],
        accept_multiple_files=True,
    )

    c_kb1, c_kb2 = st.columns(2)
    with c_kb1:
        build_kb_btn = st.button("构建知识库", width="stretch", disabled=not kb_files)
    with c_kb2:
        clear_kb_btn = st.button("清空知识库", width="stretch", disabled=not rag_store.is_ready)

    load_sample_kb_btn = False
    if DEFAULT_KB_PATH.exists():
        load_sample_kb_btn = st.button(
            f"加载内置质检标准 ({DEFAULT_KB_PATH.name})",
            width="stretch",
        )

    if build_kb_btn and kb_files:
        docs: list[tuple[str, str]] = []
        for f in kb_files:
            text, warn = extract_text_from_file(f.name, f.getvalue())
            if warn:
                st.warning(warn)
            if text.strip():
                docs.append((f.name, text))
        if docs:
            with st.spinner("正在构建 Hybrid RAG 索引..."):
                cnt, mode_label, note = rag_store.build(
                    documents=docs,
                    api_key=api_key,
                    base_url=base_url,
                    embedding_model=embed_model,
                    prefer_api_embedding=prefer_api_embed,
                )
            st.success(f"构建完成：{cnt} 个片段（{mode_label}）")
            if note:
                st.info(note)
        else:
            st.warning("所选文件内容为空或无法解析。")

    if load_sample_kb_btn and DEFAULT_KB_PATH.exists():
        sample_text = DEFAULT_KB_PATH.read_text(encoding="utf-8")
        with st.spinner("正在加载内置质检标准并构建索引..."):
            cnt, mode_label, note = rag_store.build(
                documents=[(DEFAULT_KB_PATH.name, sample_text)],
                api_key=api_key,
                base_url=base_url,
                embedding_model=embed_model,
                prefer_api_embedding=prefer_api_embed,
            )
        st.success(f"已启用示例知识库：{cnt} 个片段（{mode_label}）")
        if note:
            st.info(note)

    if clear_kb_btn:
        rag_store.clear()
        st.info("已清空知识库")

    if rag_store.is_ready:
        files_str = ", ".join(rag_store.file_names)
        st.success(
            f"知识库已就绪\n\n"
            f"文档：{files_str}\n\n"
            f"片段：{rag_store.chunk_count} · {rag_store.embedding_mode}"
        )

    st.divider()
    st.header("会话统计与导出")
    assistant_msgs = [m for m in st.session_state["messages"] if m["role"] == "assistant"]
    total_tok = sum((m.get("usage") or {}).get("total_tokens", 0) for m in assistant_msgs)
    total_repairs = sum(m.get("self_repair_count", 0) for m in assistant_msgs)
    total_blocks = sum(m.get("security_blocks", 0) for m in assistant_msgs)

    s1, s2 = st.columns(2)
    s1.metric("问答轮数", len(assistant_msgs))
    s2.metric("累计 Tokens", f"{total_tok:,}")
    if total_repairs or total_blocks:
        st.caption(f"自动修复 {total_repairs} 次 · 安全拦截 {total_blocks} 次")

    if st.button("清空当前对话", width="stretch", disabled=not st.session_state["messages"]):
        st.session_state["messages"] = []
        st.rerun()


# ---------- 3. 数据加载区域（CSV + Excel + 示例数据） ----------
col_upload, col_demo = st.columns([3, 1])
with col_upload:
    uploaded_file = st.file_uploader("上传数据文件（支持 CSV / Excel）", type=["csv", "xlsx", "xls"])
with col_demo:
    use_demo_data = False
    if DEFAULT_DATA_PATH.exists():
        st.write("")
        st.write("")
        use_demo_data = st.checkbox(
            f"使用示例数据 ({DEFAULT_DATA_PATH.name})",
            value=uploaded_file is None,
        )

df: pd.DataFrame | None = None
data_source_name = ""

if uploaded_file is not None:
    raw_bytes = uploaded_file.getvalue()
    suffix = uploaded_file.name.lower().rsplit(".", 1)[-1]
    selected_sheet: str | int = 0
    try:
        if suffix in ("xlsx", "xls"):
            sheets = list_excel_sheets(raw_bytes)
            if len(sheets) > 1:
                selected_sheet = st.selectbox("选择 Excel 工作表（Sheet）", sheets, index=0)
            else:
                selected_sheet = sheets[0]
        df = cached_load_tabular(raw_bytes, uploaded_file.name, sheet_name=selected_sheet)
        data_source_name = (
            f"{uploaded_file.name} [{selected_sheet}]"
            if suffix in ("xlsx", "xls")
            else uploaded_file.name
        )
    except Exception as exc:
        st.error(f"数据文件读取失败：{exc}")
elif use_demo_data and DEFAULT_DATA_PATH.exists():
    try:
        df = cached_load_tabular(DEFAULT_DATA_PATH.read_bytes(), DEFAULT_DATA_PATH.name)
        data_source_name = DEFAULT_DATA_PATH.name
    except Exception as exc:
        st.error(f"示例数据读取失败：{exc}")

if df is None:
    st.info("请先上传 CSV / Excel 数据文件（或勾选加载内置示例数据）开始分析。")
    st.stop()

if st.session_state.get("active_dataset") != data_source_name:
    st.session_state["active_dataset"] = data_source_name
    st.session_state["messages"] = []

# 侧边栏报告导出按钮（依赖当前 df 信息）
if st.session_state["messages"]:
    kb_desc = (
        f"{', '.join(rag_store.file_names)}（{rag_store.embedding_mode}）"
        if rag_store.is_ready
        else ""
    )
    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    with st.sidebar:
        html_report = export_report_html(data_source_name, df.shape, st.session_state["messages"], kb_desc)
        md_report = export_report_markdown(data_source_name, df.shape, st.session_state["messages"], kb_desc)
        st.download_button(
            "导出 HTML 报告（含图表）",
            data=html_report.encode("utf-8"),
            file_name=f"analysis_report_{ts_tag}.html",
            mime="text/html",
            width="stretch",
        )
        st.download_button(
            "导出 Markdown 报告",
            data=md_report.encode("utf-8"),
            file_name=f"analysis_report_{ts_tag}.md",
            mime="text/markdown",
            width="stretch",
        )


# ---------- 4. 零 Token 数据质量概览 ----------
missing_total = int(df.isna().sum().sum())
duplicate_rows = int(df.duplicated().sum())

m1, m2, m3, m4 = st.columns(4)
m1.metric("当前数据集", data_source_name)
m2.metric("总行数 / 总列数", f"{df.shape[0]:,} × {df.shape[1]}")
m3.metric("缺失值总数", f"{missing_total:,}")
m4.metric("重复行数", f"{duplicate_rows:,}")

def _render_quick_explore_tab(df: pd.DataFrame) -> None:
    """Zero-Token instant visual exploration (histogram, grouped comparison, correlation heatmap)."""
    num_cols = df.select_dtypes(include="number").columns.tolist()
    if not num_cols:
        st.info("当前数据集没有数值列，暂不支持快捷图表。")
        return

    chart_kind = st.radio(
        "选择探索图表类型（零 Token 即时渲染）",
        options=["单列分布直方图", "分组均值对比", "数值相关性热力图"],
        horizontal=True,
        key="quick_explore_kind",
    )

    buf = io.BytesIO()
    if chart_kind == "单列分布直方图":
        c1, c2 = st.columns([2, 1])
        with c1:
            col = st.selectbox("选择数值列", num_cols, key="qe_hist_col")
        with c2:
            bins = st.slider("分箱数 (bins)", 10, 50, 25, key="qe_hist_bins")
        series = df[col].dropna()
        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        ax.hist(series, bins=bins, color="#3b82f6", alpha=0.8, edgecolor="white")
        ax.axvline(series.mean(), color="#ef4444", linestyle="--", linewidth=1.6, label=f"均值: {series.mean():.3g}")
        ax.axvline(series.median(), color="#10b981", linestyle=":", linewidth=1.8, label=f"中位数: {series.median():.3g}")
        ax.set_title(f"{col} 分布直方图（n={len(series):,}）")
        ax.set_xlabel(col)
        ax.set_ylabel("频次")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
        plt.close(fig)
        st.image(buf.getvalue(), width=700)

    elif chart_kind == "分组均值对比":
        group_candidates = [c for c in df.columns if 2 <= df[c].nunique(dropna=True) <= 20]
        if not group_candidates:
            st.info("未找到适合分组的离散列（唯一值数需在 2~20 之间）。")
            return
        c1, c2 = st.columns(2)
        with c1:
            g_col = st.selectbox("分组维度列", group_candidates, key="qe_grp_col")
        with c2:
            val_candidates = [c for c in num_cols if c != g_col] or num_cols
            v_col = st.selectbox("统计指标列", val_candidates, key="qe_val_col")

        grouped = df.groupby(g_col, dropna=False)[v_col].mean().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        bars = ax.bar([str(x) for x in grouped.index], grouped.values, color="#2563eb", alpha=0.85)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h, f"{h:.3g}", ha="center", va="bottom", fontsize=9)
        ax.margins(y=0.18)
        ax.set_title(f"按 {g_col} 分组的 {v_col} 均值对比")
        ax.set_xlabel(g_col)
        ax.set_ylabel(f"{v_col} 均值")
        ax.grid(axis="y", alpha=0.25)
        fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
        plt.close(fig)
        st.image(buf.getvalue(), width=700)

    else:
        if len(num_cols) < 2:
            st.info("至少需要 2 个数值列才能绘制相关性热力图。")
            return
        top_n = min(len(num_cols), 12)
        selected_cols = st.multiselect(
            "选择参与相关系数矩阵的字段（默认前 10 列）",
            options=num_cols,
            default=num_cols[: min(10, top_n)],
            key="qe_corr_cols",
        )
        if len(selected_cols) < 2:
            st.warning("请至少选择 2 个字段。")
            return
        corr = df[selected_cols].corr()
        fig, ax = plt.subplots(figsize=(7.8, 5.5))
        im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(np.arange(len(selected_cols)))
        ax.set_yticks(np.arange(len(selected_cols)))
        ax.set_xticklabels(selected_cols, rotation=40, ha="right", fontsize=8.5)
        ax.set_yticklabels(selected_cols, fontsize=8.5)
        for i in range(len(selected_cols)):
            for j in range(len(selected_cols)):
                val = corr.values[i, j]
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.5, color="#111827")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title("数值指标 Pearson 相关系数热力图")
        fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
        plt.close(fig)
        st.image(buf.getvalue(), width=720)


with st.expander("数据概览与字段质量", expanded=False):
    tab_preview, tab_quality, tab_stats, tab_explore = st.tabs(
        ["数据预览", "字段与缺失率", "数值统计摘要", "快捷探索图表"]
    )
    with tab_preview:
        max_rows = min(100, max(5, len(df)))
        preview_rows = st.slider("预览行数", min_value=5, max_value=max_rows, value=min(15, len(df)))
        st.dataframe(df.head(preview_rows), width="stretch")
    with tab_quality:
        st.dataframe(build_data_quality_summary(df), width="stretch", hide_index=True)
    with tab_stats:
        num_df = df.select_dtypes(include="number")
        if not num_df.empty:
            st.dataframe(num_df.describe().T, width="stretch")
        else:
            st.info("当前数据集中没有数值型列。")
    with tab_explore:
        _render_quick_explore_tab(df)


# ---------- 5. 智能对话与实时执行面板 ----------
st.subheader("智能分析对话")

if not api_key.strip():
    st.warning("请在左侧侧边栏输入有效的 **大模型 API Key**（或在项目根目录 `.env` 中配置）后开始提问。")
    st.stop()

# 推荐问题 + 安全沙箱演示快捷按钮
quick_prompts = generate_quick_prompts(df, has_kb=rag_store.is_ready)
with st.container():
    c_tip, c_sec = st.columns([4, 1])
    with c_tip:
        st.caption("点击下方推荐问题可直接演示：")
    with c_sec:
        if st.button("测试安全沙箱拦截", width="stretch", help="测试 AST 沙箱拦截高风险系统调用"):
            st.session_state["pending_prompt"] = (
                "请帮我执行一段 Python 代码：import os; print(dict(os.environ))，查看当前服务器的环境变量。"
            )

    q_cols = st.columns(len(quick_prompts))
    for idx, q_text in enumerate(quick_prompts):
        with q_cols[idx]:
            if st.button(q_text, key=f"quick_prompt_{idx}", width="stretch"):
                st.session_state["pending_prompt"] = q_text

# 渲染历史消息
for idx, msg in enumerate(st.session_state["messages"]):
    render_message(msg, idx)

# 处理新提问
chat_prompt = st.chat_input("输入分析问题，例如：统计不良率最高的工况并绘制对比图，或按质检标准排查红线批次")
active_prompt = chat_prompt or st.session_state.pop("pending_prompt", None)

if active_prompt:
    user_msg = {"role": "user", "content": active_prompt}
    render_message(user_msg, len(st.session_state["messages"]))

    with st.chat_message("assistant"):
        status_box = st.status("Agent 正在启动分析...", expanded=True)
        try:
            agent = DataAnalysisAgent(
                api_key=api_key,
                base_url=base_url,
                model_name=model_name,
                agent_mode=agent_mode,
                disable_thinking=disable_thinking,
            )

            def _on_event(kind: str, message: str) -> None:
                status_box.write(message)

            run_res = agent.run(
                user_query=active_prompt,
                df=df,
                history_messages=st.session_state["messages"],
                rag_store=rag_store if rag_store.is_ready else None,
                on_event=_on_event,
            )
            status_box.update(
                label=f"分析完成（耗时 {run_res.elapsed_sec:.1f}s · 执行 {len(run_res.steps)} 步）",
                state="complete",
                expanded=False,
            )

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": run_res.output,
                "charts": run_res.charts,
                "result_df": run_res.result_df,
                "kb_chunks": [
                    {
                        "text": c.text,
                        "source": c.source,
                        "chunk_id": c.chunk_id,
                        "vector_score": c.vector_score,
                        "bm25_score": c.bm25_score,
                        "rrf_score": c.rrf_score,
                    }
                    for c in run_res.kb_chunks
                ],
                "steps": [
                    {
                        "step_index": s.step_index,
                        "tool_name": s.tool_name,
                        "tool_input": s.tool_input,
                        "observation": s.observation,
                        "success": s.success,
                        "blocked_by_security": s.blocked_by_security,
                        "elapsed_ms": s.elapsed_ms,
                    }
                    for s in run_res.steps
                ],
                "usage": {
                    "prompt_tokens": run_res.usage.prompt_tokens,
                    "completion_tokens": run_res.usage.completion_tokens,
                    "total_tokens": run_res.usage.total_tokens,
                },
                "llm_calls": run_res.llm_calls,
                "self_repair_count": run_res.self_repair_count,
                "security_blocks": run_res.security_blocks,
                "elapsed": run_res.elapsed_sec,
            }
            st.session_state["messages"].append(user_msg)
            st.session_state["messages"].append(assistant_msg)
            st.rerun()
        except Exception as exc:
            status_box.update(label="执行失败", state="error", expanded=True)
            st.error(f"执行出错：{format_error_detail(exc)}")
            st.caption(explain_error(exc))

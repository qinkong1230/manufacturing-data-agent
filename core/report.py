"""Markdown / HTML 分析报告导出模块。"""

from __future__ import annotations

import base64
from datetime import datetime
import html
import re
from typing import Any

from markdown_it import MarkdownIt

_MD_RENDERER = MarkdownIt("commonmark", {"html": False, "breaks": True}).enable("table")


def strip_local_markdown_images(text: str) -> str:
    """Strip broken local markdown image tags such as ![...](chart.png)."""
    return re.sub(r"!\[[^\]]*\]\((?!https?://|data:)[^)]+\)", "", text or "").strip()


def export_report_markdown(
    dataset_name: str,
    shape: tuple[int, int],
    messages: list[dict[str, Any]],
    kb_summary: str = "",
) -> str:
    """Export the conversation log as a clean Markdown analysis report."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# 制造质检数据分析报告",
        "",
        f"- **生成时间**：{now_str}",
        f"- **分析数据集**：`{dataset_name}`（{shape[0]:,} 行 × {shape[1]} 列）",
    ]
    if kb_summary:
        lines.append(f"- **启用知识库**：{kb_summary}")
    lines.extend(["", "---", ""])

    turn_idx = 0
    for msg in messages:
        if msg["role"] == "user":
            turn_idx += 1
            lines.append(f"## 问题 {turn_idx}：{msg['content']}")
            lines.append("")
        else:
            charts = msg.get("charts") or []
            clean_md = strip_local_markdown_images(msg["content"]) if charts else msg["content"]
            lines.append(clean_md)
            lines.append("")
            if charts:
                lines.append(f"> *[本轮生成 {len(charts)} 张可视化图表，如需内嵌图表请导出 HTML 报告]*")
                lines.append("")

            kb_chunks = msg.get("kb_chunks") or []
            if kb_chunks:
                lines.append("### 参考知识库依据")
                for i, c in enumerate(kb_chunks, 1):
                    lines.append(
                        f"- **片段 {i}**（来源：`{c['source']}`，RRF={c['rrf_score']:.4f}）：{c['text']}"
                    )
                lines.append("")

            steps = msg.get("steps") or []
            if steps:
                lines.append("### 审计代码记录")
                for s in steps:
                    lines.append(f"```python\n{s['tool_input']}\n```")
                lines.append("")

            lines.append("---")
            lines.append("")

    return "\n".join(lines)


def export_report_html(
    dataset_name: str,
    shape: tuple[int, int],
    messages: list[dict[str, Any]],
    kb_summary: str = "",
) -> str:
    """Export a self-contained HTML report with Markdown tables & embedded Base64 charts."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    blocks: list[str] = []

    turn_idx = 0
    for msg in messages:
        if msg["role"] == "user":
            turn_idx += 1
            q_escaped = html.escape(msg["content"])
            blocks.append(f"<section class='qa-card'><h2>Q{turn_idx}. {q_escaped}</h2>")
        else:
            charts = msg.get("charts") or []
            clean_md = strip_local_markdown_images(msg["content"]) if charts else msg["content"]
            ans_html = _MD_RENDERER.render(clean_md)
            blocks.append(f"<div class='answer'>{ans_html}</div>")

            for c_idx, chart_bytes in enumerate(charts, 1):
                b64 = base64.b64encode(chart_bytes).decode("ascii")
                blocks.append(
                    f"<figure class='chart-box'>"
                    f"<img src='data:image/png;base64,{b64}' alt='Chart {c_idx}'/>"
                    f"<figcaption>图 {turn_idx}-{c_idx}</figcaption>"
                    f"</figure>"
                )

            kb_chunks = msg.get("kb_chunks") or []
            if kb_chunks:
                kb_items = "".join(
                    f"<li><strong>{html.escape(c['source'])}</strong> "
                    f"(RRF={c['rrf_score']:.4f}, Vec={c['vector_score']:.2f}, BM25={c['bm25_score']:.2f}): "
                    f"{html.escape(c['text'])}</li>"
                    for c in kb_chunks
                )
                blocks.append(
                    f"<details><summary>引用知识库片段（{len(kb_chunks)} 条）</summary><ul>{kb_items}</ul></details>"
                )

            steps = msg.get("steps") or []
            if steps:
                step_html = "".join(
                    f"<div class='step'><strong>Step {s['step_index']} ({html.escape(s['tool_name'])})</strong>"
                    f"<pre><code>{html.escape(s['tool_input'])}</code></pre>"
                    f"<div class='obs'>输出：{html.escape(str(s['observation'])[:600])}</div></div>"
                    for s in steps
                )
                blocks.append(
                    f"<details><summary>代码执行审计（共 {len(steps)} 步）</summary>{step_html}</details>"
                )

            meta_parts = []
            if msg.get("elapsed") is not None:
                meta_parts.append(f"耗时 {msg['elapsed']:.1f}s")
            usage = msg.get("usage") or {}
            if usage.get("total_tokens"):
                meta_parts.append(f"Tokens: {usage['total_tokens']:,}")
            if meta_parts:
                blocks.append(f"<div class='meta'>{' · '.join(meta_parts)}</div>")

            blocks.append("</section>")

    kb_badge = (
        f"<span><strong>知识库：</strong>{html.escape(kb_summary)}</span>"
        if kb_summary
        else "<span><strong>知识库：</strong>未启用</span>"
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>制造质检数据分析报告 - {html.escape(dataset_name)}</title>
  <style>
    body {{ font-family: "Microsoft YaHei", -apple-system, BlinkMacSystemFont, sans-serif; background: #f5f7fb; color: #1f2937; margin: 0; padding: 32px 16px; line-height: 1.65; }}
    .container {{ max-width: 960px; margin: 0 auto; }}
    header {{ background: linear-gradient(135deg, #1e3a8a, #2563eb); color: #fff; padding: 28px 32px; border-radius: 14px; margin-bottom: 24px; }}
    header h1 {{ margin: 0 0 10px 0; font-size: 24px; }}
    .header-meta {{ display: flex; flex-wrap: wrap; gap: 18px; font-size: 13px; opacity: 0.92; }}
    .qa-card {{ background: #fff; border-radius: 12px; padding: 22px 26px; margin-bottom: 20px; box-shadow: 0 2px 10px rgba(15, 23, 42, 0.06); }}
    .qa-card h2 {{ margin: 0 0 14px 0; font-size: 18px; color: #1e3a8a; border-left: 4px solid #2563eb; padding-left: 10px; }}
    .answer {{ font-size: 14.5px; margin-bottom: 14px; }}
    .answer h1, .answer h2, .answer h3 {{ color: #1e293b; border-left: none; padding-left: 0; margin-top: 14px; margin-bottom: 8px; }}
    .answer table {{ width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 13.5px; }}
    .answer th, .answer td {{ border: 1px solid #e2e8f0; padding: 8px 12px; text-align: left; }}
    .answer th {{ background: #f1f5f9; font-weight: 600; color: #0f172a; }}
    .answer tr:nth-child(even) td {{ background: #f8fafc; }}
    .answer code {{ background: #f1f5f9; padding: 2px 5px; border-radius: 4px; font-size: 13px; }}
    .answer ul, .answer ol {{ padding-left: 22px; }}
    .chart-box {{ margin: 16px 0; text-align: center; }}
    .chart-box img {{ max-width: 720px; width: 100%; border: 1px solid #e5e7eb; border-radius: 8px; }}
    .chart-box figcaption {{ font-size: 12px; color: #6b7280; margin-top: 6px; }}
    details {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px 14px; margin-top: 10px; font-size: 13px; }}
    summary {{ cursor: pointer; font-weight: 600; color: #334155; }}
    pre {{ background: #0f172a; color: #e2e8f0; padding: 12px; border-radius: 6px; overflow-x: auto; font-size: 12px; }}
    .obs {{ color: #475569; font-size: 12px; white-space: pre-wrap; margin-bottom: 10px; }}
    .meta {{ margin-top: 12px; font-size: 12px; color: #64748b; text-align: right; }}
    @media print {{ body {{ background: #fff; padding: 0; }} .qa-card {{ box-shadow: none; border: 1px solid #ddd; break-inside: avoid; }} }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>制造质检数据分析报告</h1>
      <div class="header-meta">
        <span><strong>数据集：</strong>{html.escape(dataset_name)}（{shape[0]:,} 行 × {shape[1]} 列）</span>
        {kb_badge}
        <span><strong>生成时间：</strong>{now_str}</span>
      </div>
    </header>
    {''.join(blocks)}
  </div>
</body>
</html>"""

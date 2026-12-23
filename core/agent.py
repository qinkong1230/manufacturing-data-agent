"""基于 OpenAI SDK 的 Tool-Calling / ReAct 数据分析调用循环。"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
import time
from typing import Any, Callable

from openai import OpenAI
import pandas as pd

from core.data_utils import build_schema_prompt_block
from core.rag import HybridRAGStore, RetrievedChunk
from core.sandbox import execute_python_safely


@dataclass
class AgentStep:
    step_index: int
    tool_name: str
    tool_input: str
    observation: str
    success: bool = True
    blocked_by_security: bool = False
    charts_generated: int = 0
    elapsed_ms: float = 0.0


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add(self, usage_obj: Any) -> None:
        if usage_obj is None:
            return
        p = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
        c = int(getattr(usage_obj, "completion_tokens", 0) or 0)
        t = int(getattr(usage_obj, "total_tokens", 0) or (p + c))
        self.prompt_tokens += p
        self.completion_tokens += c
        self.total_tokens += t


@dataclass
class AgentRunResult:
    output: str
    charts: list[bytes] = field(default_factory=list)
    result_df: pd.DataFrame | None = None
    kb_chunks: list[RetrievedChunk] = field(default_factory=list)
    steps: list[AgentStep] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)
    llm_calls: int = 0
    self_repair_count: int = 0
    security_blocks: int = 0
    elapsed_sec: float = 0.0


EventCallback = Callable[[str, str], None]


def fetch_available_models(api_key: str, base_url: str) -> list[str]:
    """Query OpenAI-compatible /models endpoint and return clean sorted model IDs."""
    client = OpenAI(api_key=api_key.strip(), base_url=base_url.strip(), timeout=20)
    resp = client.models.list()
    models: list[str] = []
    for item in resp.data:
        mid = getattr(item, "id", "") or ""
        if mid.startswith("models/"):
            mid = mid[len("models/") :]
        if mid:
            models.append(mid)
    return sorted(set(models))


def format_error_detail(err: Exception) -> str:
    """Extract full server error message (including Google's array-wrapped JSON)."""
    base_msg = str(err)
    body = getattr(err, "body", None)
    if isinstance(body, list) and body:
        first = body[0]
        if isinstance(first, dict) and isinstance(first.get("error"), dict):
            detail = first["error"].get("message")
            if detail:
                return f"{base_msg} — {detail}"
    elif isinstance(body, dict):
        if isinstance(body.get("error"), dict) and body["error"].get("message"):
            return f"{base_msg} — {body['error']['message']}"
        if body.get("message"):
            return f"{base_msg} — {body['message']}"
    resp = getattr(err, "response", None)
    if resp is not None:
        text = (getattr(resp, "text", "") or "").strip()
        if text and text not in base_msg:
            return f"{base_msg} — {text[:300]}"
    return base_msg


def explain_error(err: Exception) -> str:
    """Map API/network exceptions to concise, actionable Chinese troubleshooting hints."""
    msg = format_error_detail(err)
    lower = msg.lower()
    if "user location is not supported" in lower:
        return "当前网络出口所在地区不在该服务商支持的区域内，建议切换为国内可直接访问的智谱 GLM / DeepSeek / 通义千问。"
    if "401" in msg or "invalid_api_key" in lower or "authentication" in lower or "api key" in lower:
        return "API Key 无效或已过期，请检查左侧填写的 Key 是否正确。"
    if "404" in msg or "model_not_found" in lower or "not found" in lower or "does not exist" in lower:
        return "模型名称不存在/已下线，或 Base URL 路径不对。可点左侧“拉取可用模型”查看可用模型名。"
    if "429" in msg or "rate limit" in lower or "quota" in lower:
        return "触发限流或额度不足（429），请稍后重试或检查账户余额。"
    if "timeout" in lower or "connection" in lower or "connect" in lower:
        return "网络连接超时，请检查本机网络/代理设置或 API Base URL 是否可访问。"
    if "thought_signature" in lower or ("tool" in lower and ("support" in lower or "function" in lower)):
        return "当前模型接口对 tool-calling 存在兼容性限制，请在左侧将“Agent 模式”切换为 ReAct 文本推理后重试。"
    return "可尝试简化问题，或在左侧切换 Agent 模式（tool-calling / ReAct）或换用其他模型。"


def _format_history_messages(history: list[dict[str, Any]], max_turns: int = 4) -> list[dict[str, str]]:
    """Convert recent chat turns into clean OpenAI message history."""
    if not history:
        return []
    recent = history[-(max_turns * 2) :]
    formatted: list[dict[str, str]] = []
    for msg in recent:
        role = msg.get("role")
        content = (msg.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            if len(content) > 1200:
                content = content[:1200] + "\n...[已截断]"
            formatted.append({"role": role, "content": content})
    return formatted


_DATA_QUERY_KEYWORDS = (
    "统计",
    "计算",
    "分析",
    "对比",
    "均值",
    "平均",
    "总和",
    "占比",
    "比例",
    "相关",
    "分布",
    "画",
    "图",
    "筛选",
    "排名",
    "最高",
    "最低",
    "异常",
    "红线",
    "批次",
    "汇总",
    "清洗",
    "缺失",
    "导出",
    "执行",
    "区间",
    "分组",
    "import",
    "plot",
    "chart",
    "count",
    "mean",
    "corr",
    "top",
)


def _requires_code_execution(user_query: str, df: pd.DataFrame) -> bool:
    """Detect whether a query requires real sandbox execution rather than pure chat."""
    q_lower = (user_query or "").lower()
    if any(str(col).lower() in q_lower for col in df.columns):
        return True
    return any(kw in q_lower for kw in _DATA_QUERY_KEYWORDS)


def _build_system_prompt(df: pd.DataFrame, has_kb: bool, agent_mode: str) -> str:
    schema_block = build_schema_prompt_block(df)
    kb_instruction = (
        "- 当前已挂载业务知识库。若问题涉及标准阈值、分级判定、合规性或整改 SOP，请结合检索到的知识库片段（也可调用 `search_knowledge_base` 主动补充检索）并在结论中明确引用依据。\n"
        if has_kb
        else ""
    )

    base_prompt = f"""你是一个制造业数据分析助手。
你可以通过受 AST 安全沙箱保护的 Python 工具分析已加载的 DataFrame `df`。

【当前数据集信息】
{schema_block}

【核心分析与编码规范】
1. 统计数值要求：凡涉及统计数值、相关系数、分组汇总、占比、异常筛选或绘图，必须先调用 `python_sandbox` 对 `df` 执行真实计算，再根据结果回答。
2. 只能使用上述 `df` 中真实存在的列名，禁止臆造字段；`df`、`pd`、`np`、`plt` 已预导入。
3. 尽量在 **1~2 次工具调用** 内完成计算与绘图，用 `print(...)` 输出关键统计数值；拿到结果后直接用结构化中文给出结论，不要反复验算。
4. 绘图规范：
   - 使用 `plt`（matplotlib.pyplot）创建画布 `plt.figure(figsize=(7.5, 4.2))`，设置清晰的中文标题、坐标轴标签和图例；
   - 若柱状图顶部带数字标签，请调用 `plt.margins(y=0.15)` 留出顶部边距；
   - 绘图完成后调用 `save_chart()`（或 `plt.savefig('chart.png')` 后 `plt.close()`），沙箱会自动在内存中捕获全部图表（支持单次绘制多张图）；
   - 不要调用 `plt.show()`，不要读写任何本地磁盘文件。
5. 若用户明确要求筛选/清洗数据并导出表格，可将结果 DataFrame 赋值给变量 `result_df`，系统会自动提供 CSV 下载。
6. 若代码触发安全沙箱拦截（`SecurityViolationError`），必须立即停止尝试绕过，如实向用户说明该操作被安全策略拦截。
{kb_instruction}
【最终回答格式】
- 先给核心结论与精确数据指标（Markdown 列表或表格），所有数字必须来自本轮 `python_sandbox` 的真实输出；
- 不要在文字回复中输出 `![...](chart.png)` 本地图片链接（前端会自动展示已捕获的图表）；
- 若存在业务异常或触发知识库红线，按优先级给出可落地的排查/整改建议。
"""

    if agent_mode == "react":
        tools_desc = "1. `python_sandbox`: 执行 Python 数据分析/绘图代码，Action Input 为纯 Python 代码（不要包含 markdown 代码块标记）。"
        if has_kb:
            tools_desc += "\n2. `search_knowledge_base`: 检索业务知识库，Action Input 为中文查询关键词。"
        base_prompt += f"""
【ReAct 输出格式（必须严格遵守）】
可用工具：
{tools_desc}

需要调用工具时，必须严格输出以下格式（不要输出其他内容）：
Thought: 简述你的分析思路
Action: python_sandbox
Action Input:
```python
# 你的 Python 代码
```

当已拿到所有数据结果、准备回答用户时，必须输出：
Thought: 我已获得全部结果，可以给出最终回答
Final Answer: 你的完整中文分析报告
"""
    return base_prompt


def _build_tool_schemas(has_kb: bool) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "python_sandbox",
                "description": (
                    "在 AST 安全沙箱中执行 Python 数据分析与 Matplotlib 绘图代码。"
                    "环境已预导入 df、pd、np、plt 和 save_chart()。"
                    "所有 print 输出会被完整捕获；绘图可调用 save_chart() 或 plt.savefig('chart.png')。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "要执行的纯 Python 代码字符串，需使用 print() 输出关键指标。",
                        }
                    },
                    "required": ["code"],
                },
            },
        }
    ]
    if has_kb:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "search_knowledge_base",
                    "description": "使用混合检索（语义向量 + BM25）查询质检标准/操作手册知识库中的规则与 SOP。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "要检索的业务规则或关键词，例如“不良率红线 整改优先级”",
                            }
                        },
                        "required": ["query"],
                    },
                },
            }
        )
    return tools


def _parse_react_response(text: str) -> tuple[str | None, str | None, str | None]:
    """Parse (final_answer, action_name, action_input) from ReAct text output."""
    final_match = re.search(r"Final Answer\s*[:：]\s*(.*)", text, flags=re.DOTALL | re.IGNORECASE)
    if final_match:
        return final_match.group(1).strip(), None, None

    action_match = re.search(r"Action\s*[:：]\s*([a-zA-Z0-9_]+)", text, flags=re.IGNORECASE)
    input_match = re.search(r"Action Input\s*[:：]\s*(.*)", text, flags=re.DOTALL | re.IGNORECASE)
    if action_match and input_match:
        action_name = action_match.group(1).strip()
        raw_input = input_match.group(1).strip()
        # Strip Observation suffix if model hallucinated one
        raw_input = re.split(r"\nObservation\s*[:：]", raw_input, maxsplit=1)[0].strip()
        fence = re.search(r"```(?:python|py)?\s*\n(.*?)```", raw_input, flags=re.DOTALL | re.IGNORECASE)
        if fence:
            raw_input = fence.group(1).strip()
        return None, action_name, raw_input

    return text.strip(), None, None


class DataAnalysisAgent:
    """支持 Tool-Calling / ReAct、错误重试和 RAG 的数据分析调用循环。"""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model_name: str,
        agent_mode: str = "tool-calling",
        disable_thinking: bool = False,
        max_iterations: int = 8,
        timeout_sec: float = 90.0,
    ) -> None:
        self.api_key = api_key.strip()
        self.base_url = base_url.strip()
        self.model_name = model_name.strip()
        self.agent_mode = agent_mode
        self.disable_thinking = disable_thinking
        self.max_iterations = max_iterations
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=timeout_sec,
            max_retries=2,
        )

    def _call_llm(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None):
        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": 0,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if self.disable_thinking:
            kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
        return self.client.chat.completions.create(**kwargs)

    def _execute_tool(
        self,
        tool_name: str,
        tool_arg: str,
        df: pd.DataFrame,
        rag_store: HybridRAGStore | None,
        all_charts: list[bytes],
        all_kb_chunks: list[RetrievedChunk],
        seen_chunk_ids: set[str],
        step_index: int,
        emit: EventCallback,
    ) -> tuple[AgentStep, pd.DataFrame | None]:
        if tool_name == "search_knowledge_base":
            t0 = time.perf_counter()
            emit("tool_run", f"Step {step_index}: 检索知识库 `{tool_arg}`...")
            if rag_store is None or not rag_store.is_ready:
                obs = "当前未加载知识库。"
                step = AgentStep(
                    step_index=step_index,
                    tool_name=tool_name,
                    tool_input=tool_arg,
                    observation=obs,
                    success=True,
                    elapsed_ms=(time.perf_counter() - t0) * 1000,
                )
                return step, None

            hits = rag_store.search(tool_arg, top_k=3)
            for h in hits:
                if h.chunk_id not in seen_chunk_ids:
                    seen_chunk_ids.add(h.chunk_id)
                    all_kb_chunks.append(h)

            obs = (
                "\n---\n".join(
                    f"[{h.source} | RRF={h.rrf_score:.4f}] {h.text}" for h in hits
                )
                if hits
                else "未检索到高度相关的知识库条款。"
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            emit("tool_done", f"Step {step_index}: 知识库命中 {len(hits)} 条规则（{elapsed_ms:.0f} ms）")
            step = AgentStep(
                step_index=step_index,
                tool_name=tool_name,
                tool_input=tool_arg,
                observation=obs,
                success=True,
                elapsed_ms=elapsed_ms,
            )
            return step, None

        # Default: python_sandbox
        emit("tool_run", f"Step {step_index}: AST 安全校验并在沙箱执行 Python 代码...")
        sb = execute_python_safely(tool_arg, df)
        all_charts.extend(sb.charts)

        if sb.blocked_by_security:
            emit("security_block", f"Step {step_index}: {sb.output}")
        elif not sb.success:
            emit("self_heal", f"Step {step_index}: 代码运行异常（{sb.error_type}），触发大模型自动修复...")
        else:
            chart_note = f"，生成 {len(sb.charts)} 张图表" if sb.charts else ""
            emit("tool_done", f"Step {step_index}: 沙箱执行成功{chart_note}（{sb.elapsed_ms:.0f} ms）")

        obs = sb.output
        if not sb.success and not sb.blocked_by_security:
            obs += "\n[提示] 请根据以上报错信息修正代码后重新执行。"

        step = AgentStep(
            step_index=step_index,
            tool_name="python_sandbox",
            tool_input=tool_arg,
            observation=obs,
            success=sb.success,
            blocked_by_security=sb.blocked_by_security,
            charts_generated=len(sb.charts),
            elapsed_ms=sb.elapsed_ms,
        )
        return step, sb.result_df

    def run(
        self,
        user_query: str,
        df: pd.DataFrame,
        history_messages: list[dict[str, Any]] | None = None,
        rag_store: HybridRAGStore | None = None,
        on_event: EventCallback | None = None,
    ) -> AgentRunResult:
        emit: EventCallback = on_event or (lambda _kind, _msg: None)
        start_time = time.perf_counter()

        has_kb = bool(rag_store is not None and rag_store.is_ready)
        kb_chunks: list[RetrievedChunk] = []
        seen_chunk_ids: set[str] = set()

        # Proactive Hybrid RAG retrieval before Turn 1
        kb_context = ""
        if has_kb and rag_store is not None:
            emit("rag", "检索业务知识库（向量 + BM25 混合召回）...")
            kb_chunks = rag_store.search(user_query, top_k=3)
            seen_chunk_ids = {c.chunk_id for c in kb_chunks}
            if kb_chunks:
                kb_context = "\n---\n".join(
                    f"[来源: {c.source} | 综合分: {c.rrf_score:.4f}]\n{c.text}"
                    for c in kb_chunks
                )
                emit("rag", f"命中 {len(kb_chunks)} 条知识库规则片段")

        system_prompt = _build_system_prompt(df, has_kb=has_kb, agent_mode=self.agent_mode)
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        messages.extend(_format_history_messages(history_messages or []))

        user_content = user_query
        if kb_context:
            user_content = (
                "【已自动检索到的参考知识库片段（如与问题相关请结合判断并引用条款）】\n"
                f"{kb_context}\n\n"
                "【当前用户问题】\n"
                f"{user_query}"
            )
        messages.append({"role": "user", "content": user_content})

        usage = TokenUsage()
        steps: list[AgentStep] = []
        all_charts: list[bytes] = []
        latest_result_df: pd.DataFrame | None = None
        llm_calls = 0
        self_repair_count = 0
        security_blocks = 0
        grounding_retries = 0
        final_output = ""
        needs_code = _requires_code_execution(user_query, df)

        tools = _build_tool_schemas(has_kb) if self.agent_mode == "tool-calling" else None

        for iteration in range(1, self.max_iterations + 1):
            emit("llm_call", f"第 {iteration} 轮大模型推理（{self.model_name}）...")
            resp = self._call_llm(messages, tools=tools)
            llm_calls += 1
            usage.add(getattr(resp, "usage", None))

            choice = resp.choices[0]
            msg = choice.message
            has_ran_sandbox = any(s.tool_name == "python_sandbox" for s in steps)

            if self.agent_mode == "tool-calling":
                tool_calls = getattr(msg, "tool_calls", None) or []
                if not tool_calls:
                    if needs_code and not has_ran_sandbox and grounding_retries < 2:
                        grounding_retries += 1
                        emit("self_heal", "防数值幻觉护栏触发：检测到模型未调用沙箱代码即直接作答，强制要求执行真实计算...")
                        messages.append({"role": "assistant", "content": (msg.content or "").strip()})
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "系统校验拦截：你尚未调用 `python_sandbox` 对 `df` 执行真实计算，"
                                    "严禁凭摘要猜测或编造统计结果。请立刻调用 `python_sandbox` 编写 Python 代码计算准确数值后再作答。"
                                ),
                            }
                        )
                        continue
                    final_output = (msg.content or "").strip()
                    break

                # Preserve raw provider fields (e.g., Gemini thought_signature) when replaying
                raw_assistant_msg = msg.model_dump(exclude_none=True)
                if "role" not in raw_assistant_msg:
                    raw_assistant_msg["role"] = "assistant"
                messages.append(raw_assistant_msg)

                for tc in tool_calls:
                    fn_name = tc.function.name
                    raw_args = tc.function.arguments or "{}"
                    try:
                        parsed_args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        parsed_args = {"code": raw_args} if fn_name == "python_sandbox" else {"query": raw_args}

                    tool_arg = (
                        str(parsed_args.get("query", ""))
                        if fn_name == "search_knowledge_base"
                        else str(parsed_args.get("code", parsed_args.get("query", raw_args)))
                    )

                    step, res_df = self._execute_tool(
                        tool_name=fn_name,
                        tool_arg=tool_arg,
                        df=df,
                        rag_store=rag_store,
                        all_charts=all_charts,
                        all_kb_chunks=kb_chunks,
                        seen_chunk_ids=seen_chunk_ids,
                        step_index=len(steps) + 1,
                        emit=emit,
                    )
                    steps.append(step)
                    if res_df is not None:
                        latest_result_df = res_df
                    if step.blocked_by_security:
                        security_blocks += 1
                    elif not step.success:
                        self_repair_count += 1

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": step.observation,
                        }
                    )
            else:
                # ReAct text loop
                text = (msg.content or "").strip()
                final_ans, action_name, action_input = _parse_react_response(text)
                if final_ans is not None:
                    if needs_code and not has_ran_sandbox and grounding_retries < 2:
                        grounding_retries += 1
                        emit("self_heal", "防数值幻觉护栏触发：检测到模型未执行代码即输出结论，强制要求执行真实计算...")
                        messages.append({"role": "assistant", "content": text})
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "系统校验拦截：你尚未通过 `Action: python_sandbox` 对 `df` 执行真实计算，"
                                    "严禁估算或编造统计数字。请先输出 `Action: python_sandbox` 与 `Action Input:` 执行真实代码。"
                                ),
                            }
                        )
                        continue
                    final_output = final_ans
                    break

                messages.append({"role": "assistant", "content": text})
                step, res_df = self._execute_tool(
                    tool_name=action_name or "python_sandbox",
                    tool_arg=action_input or "",
                    df=df,
                    rag_store=rag_store,
                    all_charts=all_charts,
                    all_kb_chunks=kb_chunks,
                    seen_chunk_ids=seen_chunk_ids,
                    step_index=len(steps) + 1,
                    emit=emit,
                )
                steps.append(step)
                if res_df is not None:
                    latest_result_df = res_df
                if step.blocked_by_security:
                    security_blocks += 1
                elif not step.success:
                    self_repair_count += 1

                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Observation:\n{step.observation}\n\n"
                            "如果已经拿到完整数据结果，请直接输出 `Final Answer:` 加中文结论；否则继续下一步 `Action:`。"
                        ),
                    }
                )

        if not final_output:
            final_output = (
                f"Agent 达到最大推理轮次上限（{self.max_iterations} 轮）仍未输出最终结论，"
                "请展开下方「Agent 执行轨迹与代码审计」查看每步执行详情。"
            )

        return AgentRunResult(
            output=final_output,
            charts=all_charts,
            result_df=latest_result_df,
            kb_chunks=kb_chunks,
            steps=steps,
            usage=usage,
            llm_calls=llm_calls,
            self_repair_count=self_repair_count,
            security_blocks=security_blocks,
            elapsed_sec=time.perf_counter() - start_time,
        )

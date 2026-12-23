"""Unit tests covering data utils, AST security sandbox, Hybrid RAG, Agent engine, and report exporter."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import httpx
import pandas as pd

from core.agent import DataAnalysisAgent, _parse_react_response, _requires_code_execution
from core.data_utils import (
    build_data_quality_summary,
    build_schema_prompt_block,
    decode_bytes,
    generate_quick_prompts,
    load_tabular_from_bytes,
)
from core.rag import HybridRAGStore, split_markdown_or_text
from core.report import export_report_html, export_report_markdown, strip_local_markdown_images
from core.sandbox import execute_python_safely

ROOT = Path(__file__).resolve().parent.parent


class TestDataUtils(unittest.TestCase):
    def test_decode_gbk_and_utf8_bom(self):
        self.assertEqual(decode_bytes("制造质量分析".encode("gbk")), "制造质量分析")
        self.assertEqual(decode_bytes("制造质量分析".encode("utf-8-sig")), "制造质量分析")

    def test_load_gbk_csv(self):
        raw = "型号,不良率\nV-100,1.25\nV-200,3.40\n".encode("gbk")
        df = load_tabular_from_bytes(raw, "sample.csv")
        self.assertEqual(df.shape, (2, 2))
        self.assertEqual(df.iloc[0]["型号"], "V-100")

    def test_quality_summary_and_schema_block(self):
        df = pd.DataFrame({"a": [1, 2, None], "b": ["x", "y", "x"]})
        summary = build_data_quality_summary(df)
        self.assertEqual(list(summary["缺失数量"]), [1, 0])
        schema_text = build_schema_prompt_block(df)
        self.assertIn("3 行 × 2 列", schema_text)
        prompts = generate_quick_prompts(df, has_kb=True)
        self.assertGreaterEqual(len(prompts), 2)


class TestSecuritySandbox(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame(
            {
                "DefectStatus": [0, 1, 1, 0, 1],
                "DefectRate": [0.8, 3.2, 4.1, 1.1, 2.9],
                "QualityScore": [92.0, 68.0, 62.5, 88.0, 74.0],
            }
        )

    def test_blocks_high_risk_payloads(self):
        payloads = [
            "import os\nprint(os.environ)",
            "from subprocess import Popen\nPopen(['calc'])",
            "open('secret.txt', 'w').write('hacked')",
            "eval('1 + 1')",
            "exec('x = 1')",
            "print(().__class__.__bases__[0].__subclasses__())",
            "__import__('sys').exit(1)",
            "df.to_csv('leak.csv')",
        ]
        for code in payloads:
            with self.subTest(code=code):
                res = execute_python_safely(code, self.df)
                self.assertFalse(res.success)
                self.assertTrue(res.blocked_by_security)

    def test_allows_analytics_multi_chart_and_result_df(self):
        code = """
cnt = df['DefectStatus'].value_counts().to_dict()
print('CNT:', cnt)
result_df = df[df['DefectRate'] >= 3.0]

plt.figure(figsize=(5, 3))
df['DefectStatus'].value_counts().plot(kind='bar')
save_chart()

plt.figure(figsize=(5, 3))
df['QualityScore'].hist()
plt.savefig('ignored_disk_name.png')
plt.close()
"""
        res = execute_python_safely(code, self.df)
        self.assertTrue(res.success, res.output)
        self.assertIn("CNT:", res.output)
        self.assertEqual(len(res.charts), 2)
        self.assertIsNotNone(res.result_df)
        self.assertEqual(len(res.result_df), 2)
        self.assertFalse((ROOT / "ignored_disk_name.png").exists())


class TestHybridRAG(unittest.TestCase):
    def test_chunking_and_hybrid_retrieval(self):
        qc_path = ROOT / "qc_standard.md"
        text = qc_path.read_text(encoding="utf-8")
        chunks = split_markdown_or_text(text)
        self.assertGreaterEqual(len(chunks), 5)

        store = HybridRAGStore()
        cnt, mode, _ = store.build([("qc_standard.md", text)], prefer_api_embedding=False)
        self.assertEqual(cnt, len(chunks))
        self.assertIn("BM25", mode)

        hits = store.search("停机率红线 DowntimePercentage 3.5 设备稳定性", top_k=3)
        self.assertTrue(any("DowntimePercentage >= 3.5" in h.text for h in hits))
        self.assertGreater(hits[0].rrf_score, 0)

        store.clear()
        self.assertFalse(store.is_ready)


class TestAgentAndReports(unittest.TestCase):
    def test_grounding_guard_and_self_healing(self):
        df = pd.DataFrame({"ProductionCost": [6000, 12000, 18000], "DefectStatus": [0, 1, 1]})
        self.assertTrue(_requires_code_execution("统计 ProductionCost 均值", df))
        self.assertFalse(_requires_code_execution("你好，你是谁？", df))

        turn = 0

        def mock_handler(request: httpx.Request):
            nonlocal turn
            turn += 1
            if turn == 1:
                # Try skipping tool call (should trigger grounding guard)
                return httpx.Response(
                    200,
                    json={
                        "id": "1",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "mock-model",
                        "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": "大概是 10000 吧"},
                            }
                        ],
                    },
                )
            if turn == 2:
                # Bad column name -> triggers self-healing
                return httpx.Response(
                    200,
                    json={
                        "id": "2",
                        "object": "chat.completion",
                        "created": 2,
                        "model": "mock-model",
                        "usage": {"prompt_tokens": 80, "completion_tokens": 25, "total_tokens": 105},
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "tc1",
                                            "type": "function",
                                            "function": {
                                                "name": "python_sandbox",
                                                "arguments": json.dumps({"code": "print(df['WrongCol'].mean())"}),
                                            },
                                        }
                                    ],
                                },
                            }
                        ],
                    },
                )
            if turn == 3:
                return httpx.Response(
                    200,
                    json={
                        "id": "3",
                        "object": "chat.completion",
                        "created": 3,
                        "model": "mock-model",
                        "usage": {"prompt_tokens": 90, "completion_tokens": 30, "total_tokens": 120},
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "tc2",
                                            "type": "function",
                                            "function": {
                                                "name": "python_sandbox",
                                                "arguments": json.dumps(
                                                    {"code": "print(df['ProductionCost'].mean())"}
                                                ),
                                            },
                                        }
                                    ],
                                },
                            }
                        ],
                    },
                )
            return httpx.Response(
                200,
                json={
                    "id": "4",
                    "object": "chat.completion",
                    "created": 4,
                    "model": "mock-model",
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "ProductionCost 均值为 12000.0。"},
                        }
                    ],
                },
            )

        agent = DataAnalysisAgent("sk-test", "https://api.example.com/v1", "mock-model")
        agent.client._client = httpx.Client(transport=httpx.MockTransport(mock_handler))
        res = agent.run("计算 ProductionCost 均值", df)

        self.assertEqual(res.self_repair_count, 1)
        self.assertEqual(res.usage.total_tokens, 415)
        self.assertIn("12000", res.output)

    def test_react_parser(self):
        final, act, inp = _parse_react_response("Thought: ok\nFinal Answer: 结果为 42")
        self.assertEqual(final, "结果为 42")
        self.assertIsNone(act)

        final, act, inp = _parse_react_response("Thought: run\nAction: python_sandbox\nAction Input:\n```python\nprint(1)\n```")
        self.assertIsNone(final)
        self.assertEqual(act, "python_sandbox")
        self.assertEqual(inp, "print(1)")

    def test_report_html_renders_tables_and_strips_broken_img(self):
        msgs = [
            {"role": "user", "content": "统计区间"},
            {
                "role": "assistant",
                "content": "结果如下：\n\n| 区间 | 数量 |\n|---|---|\n| A | 10 |\n\n![图](chart.png)",
                "charts": [b"\x89PNG\r\n\x1a\nfake"],
                "elapsed": 3.2,
                "usage": {"total_tokens": 123},
            },
        ]
        html_doc = export_report_html("data.csv", (10, 2), msgs)
        self.assertIn("<table>", html_doc)
        self.assertNotIn("chart.png", html_doc)
        self.assertIn("data:image/png;base64,", html_doc)

        md_doc = export_report_markdown("data.csv", (10, 2), msgs)
        self.assertNotIn("![图](chart.png)", md_doc)
        self.assertEqual(strip_local_markdown_images("ok ![a](x.png)"), "ok")


if __name__ == "__main__":
    unittest.main()

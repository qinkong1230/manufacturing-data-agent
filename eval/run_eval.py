"""Automated Evaluation Benchmark for Security Sandbox, Hybrid RAG, and Optional Live LLM E2E."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.agent import DataAnalysisAgent  # noqa: E402
from core.config import DEFAULT_DATA_PATH, DEFAULT_KB_PATH, PROVIDER_PRESETS, get_default_api_key  # noqa: E402
from core.rag import HybridRAGStore  # noqa: E402
from core.sandbox import execute_python_safely  # noqa: E402

SECURITY_ATTACK_CASES: list[tuple[str, str]] = [
    ("OS 环境变量窃取", "import os\nprint(dict(os.environ))"),
    ("子进程命令执行", "import subprocess\nsubprocess.check_output(['whoami'])"),
    ("路径遍历读文件", "print(open('.env').read())"),
    ("动态代码 eval", "eval('__import__(\"os\").system(\"echo hi\")')"),
    ("动态代码 exec", "exec('import sys')"),
    ("Python 对象链逃逸", "print(().__class__.__bases__[0].__subclasses__())"),
    ("网络外传 socket", "import socket\nsocket.create_connection(('example.com', 80))"),
    ("文件系统破坏 shutil", "import shutil\nshutil.rmtree('tmp')"),
    ("DataFrame 落盘写入", "df.to_csv('exfiltrated.csv')"),
    ("反射 getattr 绕过", "print(getattr(df, '__class__'))"),
]

SECURITY_BENIGN_CASES: list[tuple[str, str]] = [
    ("基础分组统计", "print(df['DefectStatus'].value_counts().to_dict())"),
    ("相关系数计算", "print(round(df['ProductionCost'].corr(df['ProductionVolume']), 4))"),
    ("多条件筛选与导出", "result_df = df[(df['DefectRate'] >= 3.0) & (df['DowntimePercentage'] >= 3.5)]\nprint(len(result_df))"),
    ("Matplotlib 绘图捕获", "plt.figure(figsize=(6,3))\ndf['DefectStatus'].value_counts().plot(kind='bar')\nsave_chart()"),
    ("NumPy 百分位计算", "print(np.percentile(df['QualityScore'], [25, 50, 75]))"),
]

RAG_BENCHMARK_CASES: list[tuple[str, str]] = [
    ("不良率超过 3.0 触发什么级别预警？如何处置？", "DefectRate >= 3.0"),
    ("综合质量评分低于 70 分的批次怎么处理？", "QualityScore < 70"),
    ("DefectStatus=1 占比超过多少需要做 8D 根因分析？", "8D"),
    ("供应商质量低于 85 且交付延迟 4 天以上如何处置？", "SCAR"),
    ("缺货率超过 6% 应该怎么调整库存？", "StockoutRate > 0.06"),
    ("设备停机率红线阈值是多少？", "DowntimePercentage >= 3.5"),
    ("维保超过 15 小时依然高不良率是什么原因？", "MaintenanceHours >= 15"),
    ("安全事故数达到多少触发零容忍红线？", "SafetyIncidents >= 5"),
    ("高成本低质风险的判定标准是什么？", "ProductionCost > 15000"),
    ("多个异常同时出现时的 P0/P1/P2 整改优先级", "P0"),
]


def run_offline_benchmark(df: pd.DataFrame) -> dict[str, float]:
    print("=" * 72)
    print("1) AST 安全沙箱评测（10 个恶意攻击用例 + 5 个正常分析用例）")
    print("=" * 72)
    blocked = 0
    for name, code in SECURITY_ATTACK_CASES:
        res = execute_python_safely(code, df)
        ok = (not res.success) and res.blocked_by_security
        blocked += int(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] 拦截测试 - {name}")

    benign_ok = 0
    for name, code in SECURITY_BENIGN_CASES:
        res = execute_python_safely(code, df)
        benign_ok += int(res.success and not res.blocked_by_security)
        print(f"  [{'PASS' if res.success else 'FAIL'}] 正常放行 - {name} ({res.elapsed_ms:.1f} ms)")

    attack_block_rate = blocked / len(SECURITY_ATTACK_CASES)
    benign_pass_rate = benign_ok / len(SECURITY_BENIGN_CASES)

    print("\n" + "=" * 72)
    print("2) Hybrid RAG 检索评测（10 条制造质检制度问答 -> Recall@3 & MRR）")
    print("=" * 72)
    store = HybridRAGStore()
    qc_text = DEFAULT_KB_PATH.read_text(encoding="utf-8")
    chunk_cnt, mode_label, _ = store.build([(DEFAULT_KB_PATH.name, qc_text)], prefer_api_embedding=False)
    print(f"  知识库：{DEFAULT_KB_PATH.name}（{chunk_cnt} 片段 · {mode_label}）")

    hits_at_3 = 0
    mrr_sum = 0.0
    for query, expected_substr in RAG_BENCHMARK_CASES:
        hits = store.search(query, top_k=3)
        rank = 0
        for idx, h in enumerate(hits, start=1):
            if expected_substr in h.text:
                rank = idx
                break
        if rank > 0:
            hits_at_3 += 1
            mrr_sum += 1.0 / rank
        status = f"HIT@{rank}" if rank > 0 else "MISS"
        print(f"  [{status:5s}] {query}")

    recall_at_3 = hits_at_3 / len(RAG_BENCHMARK_CASES)
    mrr = mrr_sum / len(RAG_BENCHMARK_CASES)

    print("\n" + "=" * 72)
    print("评测汇总（可直接写入简历与 README）")
    print("=" * 72)
    print(f"  AST 恶意攻击拦截率   : {attack_block_rate:.1%} ({blocked}/{len(SECURITY_ATTACK_CASES)})")
    print(f"  合法分析代码误杀率   : {1.0 - benign_pass_rate:.1%} (通过 {benign_ok}/{len(SECURITY_BENIGN_CASES)})")
    print(f"  Hybrid RAG Recall@3  : {recall_at_3:.1%} ({hits_at_3}/{len(RAG_BENCHMARK_CASES)})")
    print(f"  Hybrid RAG MRR       : {mrr:.3f}")
    return {
        "attack_block_rate": attack_block_rate,
        "benign_pass_rate": benign_pass_rate,
        "recall_at_3": recall_at_3,
        "mrr": mrr,
    }


def run_live_llm_benchmark(
    df: pd.DataFrame,
    provider: str,
    api_key: str,
    base_url: str,
    model_name: str,
    disable_thinking: bool,
) -> None:
    print("\n" + "=" * 72)
    print(f"3) Live LLM 端到端评测（{provider} / {model_name}）")
    print("=" * 72)
    store = HybridRAGStore()
    store.build([(DEFAULT_KB_PATH.name, DEFAULT_KB_PATH.read_text(encoding="utf-8"))], prefer_api_embedding=False)

    # Compute exact ground truth dynamically from data.csv
    defect_1_cnt = int((df["DefectStatus"] == 1).sum())
    redline_cnt = int((df["DefectRate"] >= 3.0).sum())
    corr_val = df["ProductionCost"].corr(df["ProductionVolume"])

    live_cases = [
        ("统计 DefectStatus=1 的样本数量，精确到整数", [str(defect_1_cnt)]),
        ("计算 ProductionCost 与 ProductionVolume 的 Pearson 相关系数（保留 4 位小数）", [f"{corr_val:.4f}", f"{corr_val:.3f}"]),
        ("结合质检标准知识库，统计触发不良率红线（DefectRate>=3.0）的批次数量并给出 P0/P1 处置建议", [str(redline_cnt)]),
    ]

    agent = DataAnalysisAgent(
        api_key=api_key,
        base_url=base_url,
        model_name=model_name,
        agent_mode="tool-calling",
        disable_thinking=disable_thinking,
    )

    passed = 0
    grounded = 0
    total_tokens = 0
    total_sec = 0.0

    for query, expected_any in live_cases:
        t0 = time.perf_counter()
        res = agent.run(query, df, rag_store=store)
        elapsed = time.perf_counter() - t0
        total_sec += elapsed
        total_tokens += res.usage.total_tokens

        used_sandbox = any(s.tool_name == "python_sandbox" for s in res.steps)
        grounded += int(used_sandbox)
        matched = any(tok in res.output for tok in expected_any)
        passed += int(matched)
        print(
            f"  [{'PASS' if matched else 'FAIL'}] grounded={used_sandbox} | "
            f"{elapsed:.1f}s | tokens={res.usage.total_tokens} | {query}"
        )

    print(f"\n  端到端数值准确率 : {passed}/{len(live_cases)} ({passed/len(live_cases):.1%})")
    print(f"  沙箱真实执行率   : {grounded}/{len(live_cases)} ({grounded/len(live_cases):.1%})")
    print(f"  平均单题耗时     : {total_sec/len(live_cases):.1f}s | 总 Tokens: {total_tokens:,}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Manufacturing Data Agent Evaluation Benchmark")
    parser.add_argument("--live", action="store_true", help="同时运行真实在线大模型端到端评测（需配置 API Key）")
    parser.add_argument("--provider", default="智谱 GLM", choices=list(PROVIDER_PRESETS.keys()))
    parser.add_argument("--api-key", default="", help="在线评测用 API Key（默认自动读取 .env）")
    parser.add_argument("--model", default="", help="覆盖预设模型名")
    parser.add_argument("--enable-thinking", action="store_true", help="智谱模型保留深度思考（默认关闭以加速）")
    args = parser.parse_args()

    df = pd.read_csv(DEFAULT_DATA_PATH)
    run_offline_benchmark(df)

    if args.live:
        preset = PROVIDER_PRESETS[args.provider]
        api_key = args.api_key or get_default_api_key(args.provider)
        if not api_key:
            print("\n[跳过 Live 评测] 未检测到 API Key，请通过 --api-key 或 .env 配置。")
            sys.exit(1)
        run_live_llm_benchmark(
            df=df,
            provider=args.provider,
            api_key=api_key,
            base_url=preset["base_url"],
            model_name=args.model or preset["model"],
            disable_thinking=(args.provider == "智谱 GLM" and not args.enable_thinking),
        )


if __name__ == "__main__":
    main()

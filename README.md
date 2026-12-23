# 结合 RAG 的制造质检数据分析 Agent

面向制造业质检表格数据的个人项目：支持 CSV/Excel 上传、自然语言统计绘图，以及基于质检标准文档的 RAG 检索。

## 功能

- 上传 CSV / Excel，自动读取字段类型和缺失情况，并动态注入 Prompt
- 通过 Tool-Calling / ReAct 调用循环，让模型生成并执行 Pandas 代码
- 执行前做 Python AST 静态检查，限制危险模块/调用，配合超时和 `df.copy()` 隔离
- ChromaDB 向量检索 + BM25 词频检索，用 RRF 融合排序
- 输出图表、结果表，支持导出 Markdown / HTML 报告
- 附带单元测试与离线评测脚本

## 技术栈

Python, Streamlit, OpenAI SDK, Pandas, NumPy, Matplotlib, ChromaDB

## 数据与知识库说明

- `data.csv`：来源于 Kaggle 公开数据集 Predicting Manufacturing Defects Dataset（作者：Rabie El Kharoua，许可协议：CC BY 4.0），仅用于教育演示与算法验证。原始链接：<https://www.kaggle.com/datasets/rabieelkharoua/predicting-manufacturing-defects-dataset>
- `qc_standard.md`：结合上述数据集字段构造的示例质检规则文档（SOP），仅用于演示 RAG 检索与异常阈值判断，不代表真实企业或行业标准。

## 目录结构

```text
.
├── app.py
├── core/
│   ├── __init__.py
│   ├── agent.py
│   ├── sandbox.py
│   ├── rag.py
│   ├── report.py
│   ├── data_utils.py
│   └── config.py
├── tests/test_core.py
├── eval/run_eval.py
├── data.csv
├── qc_standard.md
├── requirements.txt
├── .env.example
└── README.md
```

## 运行

安装依赖：

```bash
pip install -r requirements.txt
```

可选：读取 Excel / PDF 时补装：

```bash
pip install openpyxl pypdf
```

复制 `.env.example` 为 `.env`，填入任一兼容 OpenAI 接口的 API Key（如智谱 GLM、DeepSeek、通义千问等），然后启动：

```bash
streamlit run app.py
```

运行测试与离线评测：

```bash
python -m unittest discover -s tests -v
python eval/run_eval.py
```

## 开发中遇到的问题

1. 最初使用 `langchain-experimental` 的 DataFrame Agent，但其 Python 工具只返回最后一行，前面 `print()` 的统计结果会被吞，模型拿不到结果容易反复重试；同时该包已标记弃用，因此改为基于 OpenAI SDK 写调用循环。
2. 大模型生成的代码直接执行有风险，所以加入 AST 静态检查、受限 builtins、超时和 `df.copy()` 隔离。
3. 纯哈希向量对精确阈值和缩写不敏感，因此加入 BM25 词频检索，并用 RRF 融合向量和 BM25 排名。

## 已知局限

- AST 检查只在进程内，不是完整安全隔离；生产环境应换容器或微虚拟机。
- 知识库和系统提示目前偏制造业质检场景，换领域需要替换 SOP 文档和提示词。
- 离线评测集较小，仅用于回归验证，不代表生产效果。
- 图表和结果表依赖 Matplotlib / Pandas 输出，复杂自定义图表可能需要调整 Prompt 或代码。

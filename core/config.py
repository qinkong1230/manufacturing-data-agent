"""Application configuration, model provider presets, and .env loading."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

APP_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = APP_DIR / "data.csv"
DEFAULT_KB_PATH = APP_DIR / "qc_standard.md"

# Load local .env if present (does not override existing OS environment variables)
load_dotenv(APP_DIR / ".env", override=False)

PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "智谱 GLM": {
        "base_url": "https://open.bigmodel.cn/api/paas/v4/",
        "model": "glm-4.5-flash",
        "embedding_model": "embedding-3",
        "env_key": "ZHIPU_API_KEY",
        "hint": "推荐：glm-4.5-flash / glm-4-flash / glm-4.5（建议勾选关闭深度思考加速）",
    },
    "DeepSeek": {
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "embedding_model": "",
        "env_key": "DEEPSEEK_API_KEY",
        "hint": "推荐：deepseek-chat（响应快、代码能力强；DeepSeek 无 Embedding 接口，RAG 自动走本地混合检索）",
    },
    "通义千问 (DashScope)": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-plus",
        "embedding_model": "text-embedding-v3",
        "env_key": "DASHSCOPE_API_KEY",
        "hint": "推荐：qwen-plus / qwen-turbo / qwen-max",
    },
    "OpenAI": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "embedding_model": "text-embedding-3-small",
        "env_key": "OPENAI_API_KEY",
        "hint": "推荐：gpt-4o-mini / gpt-4o",
    },
    "Google Gemini (AI Studio)": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-3.8-flash",
        "embedding_model": "gemini-embedding-001",
        "env_key": "GEMINI_API_KEY",
        "hint": "可点下方“拉取可用模型”查看当前 Key 可用模型 ID（需注意地区可用性）",
    },
    "自定义 (OpenAI 兼容)": {
        "base_url": "https://open.bigmodel.cn/api/paas/v4/",
        "model": "glm-4.5-flash",
        "embedding_model": "",
        "env_key": "OPENAI_API_KEY",
        "hint": "填写任意兼容 OpenAI Chat Completions 协议的 Base URL 与模型名",
    },
}


def get_default_api_key(provider_name: str) -> str:
    """Resolve API key from provider-specific env var or generic OPENAI_API_KEY."""
    preset = PROVIDER_PRESETS.get(provider_name, {})
    env_key = preset.get("env_key", "")
    if env_key and os.getenv(env_key):
        return os.getenv(env_key, "")
    return os.getenv("OPENAI_API_KEY", "")

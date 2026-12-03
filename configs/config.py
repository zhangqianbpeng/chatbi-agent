"""全局配置。

所有配置都能用环境变量覆盖（.env 自动加载）；
不依赖 pydantic-settings，纯标准库 + PyYAML；
没有 API Key 也能跑（降级到规则解析），方便离线开发。
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
KNOWLEDGE_DIR = ROOT / "knowledge"
METRICS_DIR = KNOWLEDGE_DIR / "metrics"
DOCS_DIR = KNOWLEDGE_DIR / "docs"
STATIC_DIR = ROOT / "static"
DB_PATH = Path(os.getenv("CHATBI_DB") or (DATA_DIR / "chatbi.db"))


def load_dotenv() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for raw in env.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_dotenv()

# ---------- LLM（OpenAI 兼容协议：DeepSeek / 通义 / Ollama 通用） ----------
LLM_BASE_URL = os.getenv("CHATBI_LLM_BASE_URL", "https://api.deepseek.com/v1").rstrip("/")
LLM_API_KEY = os.getenv("CHATBI_LLM_API_KEY", "").strip()
LLM_MODEL = os.getenv("CHATBI_LLM_MODEL", "deepseek-chat")
LLM_TIMEOUT = int(os.getenv("CHATBI_LLM_TIMEOUT", "30"))
LLM_TEMPERATURE = float(os.getenv("CHATBI_LLM_TEMPERATURE", "0"))

# ---------- 检索 ----------
RAG_TOP_K = int(os.getenv("CHATBI_RAG_TOP_K", "3"))

# ---------- Agent ----------
MAX_SQL_RETRY = int(os.getenv("CHATBI_MAX_SQL_RETRY", "2"))
QUERY_ROW_LIMIT = int(os.getenv("CHATBI_ROW_LIMIT", "200"))

# ---------- 服务（与原项目保持一致：127.0.0.1:8080） ----------
HOST = os.getenv("CHATBI_HOST", "127.0.0.1")
PORT = int(os.getenv("CHATBI_PORT", "8080"))

# 时间锚点：None 表示自动取库里的最大日期
ANCHOR_DATE = os.getenv("CHATBI_ANCHOR_DATE") or None

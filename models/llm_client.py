"""OpenAI 兼容的极简 LLM 客户端（纯标准库 urllib，无第三方依赖）。

适配：DeepSeek / 通义千问(DashScope 兼容模式) / Kimi / Ollama / vLLM ...
只要服务端实现了 /v1/chat/completions 就能用。
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

from configs import config


class LLMError(Exception):
    pass


class LLMClient:
    def __init__(self, base_url: str | None = None, api_key: str | None = None,
                 model: str | None = None):
        self.base_url = (base_url or config.LLM_BASE_URL).rstrip("/")
        self.api_key = api_key if api_key is not None else config.LLM_API_KEY
        self.model = model or config.LLM_MODEL

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def chat(self, messages: list[dict], temperature: float | None = None,
             json_mode: bool = False, timeout: int | None = None) -> str:
        if not self.available:
            raise LLMError("未配置 API Key（CHATBI_LLM_API_KEY）")

        payload: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": config.LLM_TEMPERATURE if temperature is None else temperature,
            "stream": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout or config.LLM_TIMEOUT) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "ignore")[:300]
            raise LLMError(f"HTTP {exc.code}: {body}") from exc
        except Exception as exc:  # 超时 / DNS / 连接
            raise LLMError(f"请求失败: {exc}") from exc

        try:
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError) as exc:
            raise LLMError(f"响应格式异常: {str(data)[:300]}") from exc

    def ping(self) -> bool:
        try:
            self.chat([{"role": "user", "content": "ping"}], timeout=10)
            return True
        except LLMError:
            return False


def extract_json(text: str) -> dict:
    """从模型输出里抠出 JSON（兼容 ```json 包裹、前后废话）。"""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise LLMError(f"没有找到 JSON: {text[:200]}")
    return json.loads(text[start:end + 1])

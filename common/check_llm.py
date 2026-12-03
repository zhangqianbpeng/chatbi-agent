"""大模型连通性自检。

    python -m common.check_llm

会做三件事：
1. 打印当前读取到的配置（key 只显示前后几位）
2. 调 /models 列出这把 key 可用的模型 id —— 填哪个名字以这个为准
3. 发一次最小请求，确认真的能对话
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request

from configs import config


def _mask(key: str) -> str:
    if not key:
        return "（空）"
    if len(key) <= 10:
        return key[:3] + "***"
    return f"{key[:6]}...{key[-4:]}  (长度 {len(key)})"


def _get(url: str) -> dict:
    req = urllib.request.Request(
        url, headers={"Authorization": f"Bearer {config.LLM_API_KEY}"}, method="GET")
    with urllib.request.urlopen(req, timeout=config.LLM_TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _post(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {config.LLM_API_KEY}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=config.LLM_TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

    print("=" * 60)
    print("配置")
    print(f"  BASE_URL = {config.LLM_BASE_URL}")
    print(f"  MODEL    = {config.LLM_MODEL}")
    print(f"  API_KEY  = {_mask(config.LLM_API_KEY)}")

    if not config.LLM_API_KEY:
        print("\n未配置 key，请先在 .env 里填 CHATBI_LLM_API_KEY")
        return 1

    print("\n" + "-" * 60)
    print("① 列出可用模型（以这里的 id 为准）")
    try:
        data = _get(f"{config.LLM_BASE_URL}/models")
        ids = [m.get("id") for m in data.get("data", [])]
        for mid in ids:
            mark = "  ← 当前配置" if mid == config.LLM_MODEL else ""
            print(f"    - {mid}{mark}")
        if config.LLM_MODEL not in ids:
            print(f"\n    ! 当前配置的 {config.LLM_MODEL} 不在这把 key 的可用列表里")
    except urllib.error.HTTPError as exc:
        print(f"    失败 HTTP {exc.code}: {exc.read().decode('utf-8', 'ignore')[:200]}")
    except Exception as exc:
        print(f"    失败: {exc}")

    print("\n" + "-" * 60)
    print("② 发一次最小对话请求")
    try:
        resp = _post(f"{config.LLM_BASE_URL}/chat/completions", {
            "model": config.LLM_MODEL,
            "messages": [{"role": "user", "content": "只回复两个字：收到"}],
            "max_tokens": 16,
            "temperature": 0,
        })
        msg = resp["choices"][0]["message"]["content"]
        usage = resp.get("usage", {})
        print(f"    模型回复：{msg}")
        print(f"    tokens：{usage.get('total_tokens', '?')}")
        print("\n✓ 连通正常，可以重启服务了")
        return 0
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "ignore")[:400]
        print(f"    失败 HTTP {exc.code}：{body}")
        print("\n  常见原因：模型名不存在 / 余额不足 / key 无效")
        return 1
    except Exception as exc:
        print(f"    失败: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

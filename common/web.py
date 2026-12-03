"""零依赖 Web 服务（标准库 http.server）。

为什么不用 Gradio/FastAPI：本机离线装不了包。
好处是面试演示时 `python -m server` 就能起，不依赖任何环境。
需要的话，`common/web.py` 里留了 Gradio 版本（装了 gradio 才可用）。
"""
from __future__ import annotations

import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from configs import config
from chains.chatbi_chain import ChatBIAgent
from common.session import SessionStore

AGENT: ChatBIAgent | None = None
SESSIONS = SessionStore()
STATIC = Path(__file__).resolve().parent.parent / "static"


def get_agent() -> ChatBIAgent:
    global AGENT
    if AGENT is None:
        AGENT = ChatBIAgent()
    return AGENT


class Handler(BaseHTTPRequestHandler):
    server_version = "ChatBI/0.1"

    def log_message(self, fmt: str, *args) -> None:  # 安静一点
        return

    # ---------- 工具 ----------
    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, payload: dict) -> None:
        self._send(code, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    # ---------- 路由 ----------
    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            index = STATIC / "index.html"
            if not index.exists():
                self._json(500, {"error": "static/index.html 不存在"})
                return
            self._send(200, index.read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/api/metrics":
            agent = get_agent()
            self._json(200, {"metrics": agent.catalog.describe(),
                             "llm_enabled": agent.llm.available})
            return
        if path.startswith("/api/session/"):
            sid = path.rsplit("/", 1)[-1]
            self._json(200, SESSIONS.get(sid).to_dict())
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path.split("?")[0] != "/api/ask":
            self._json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            self._json(400, {"error": "请求体不是合法 JSON"})
            return

        question = (payload.get("question") or "").strip()
        if not question:
            self._json(400, {"error": "question 不能为空"})
            return

        session = SESSIONS.get(payload.get("session_id"))
        try:
            answer = get_agent().answer(question, session=session)
            body = answer.to_dict()
            body["session_id"] = session.session_id
            body["turn"] = len(session.turns)
            self._json(200, body)
        except Exception as exc:  # 兜底，避免 500 打不开页面
            self._json(500, {"error": f"{type(exc).__name__}: {exc}"})


class ChatBIServer(ThreadingHTTPServer):
    """关掉端口复用。

    Windows 上 allow_reuse_address=True 会让两个进程同时绑上同一个端口，
    新进程不报错、但请求可能被旧进程接走 —— 表现为"改了代码没生效""配置没读到"。
    宁可启动失败，也不要静默服务旧代码。
    """

    allow_reuse_address = False
    daemon_threads = True


def serve(host: str | None = None, port: int | None = None) -> None:
    """阻塞式启动 HTTP 服务。"""
    host = host or config.HOST
    port = int(port or config.PORT)
    try:
        server = ChatBIServer((host, port), Handler)
    except OSError as exc:
        raise SystemExit(
            f"\n端口 {port} 已被占用（{exc}）。\n"
            f"  可能是上次的服务没停干净，或者另一个进程还连着。\n"
            f"  处理办法：任务管理器里结束所有 python.exe，或换个端口：\n"
            f"      python main_webui.py --port {port + 1}\n"
        ) from exc
    server.serve_forever()


def main() -> None:
    agent = get_agent()
    url = f"http://{config.HOST}:{config.PORT}/"
    print(f"ChatBI Agent 已启动：{url}")
    print(f"指标数：{len(agent.catalog.metrics)}    "
          f"LLM：{'已配置' if agent.llm.available else '未配置（使用规则解析）'}")
    print("按 Ctrl+C 停止")
    try:
        webbrowser.open(url)
    except Exception:
        pass
    serve()


if __name__ == "__main__":
    main()

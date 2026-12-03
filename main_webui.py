"""Langchain-ChatBI 启动入口。

    python main_webui.py                      启动 Web 界面（默认 http://127.0.0.1:8080）
    python main_webui.py --port 9000          指定端口
    python main_webui.py "各套餐上个月的收入"   单次问答
    python main_webui.py -i                   命令行交互
    python main_webui.py --seed               重建演示数据

服务由标准库 http.server 提供，静态页面在 static/，接口在 common/web.py。
"""
from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs import config  # noqa: E402

BANNER = r"""
   ________          __  ____    __   ______ __  __ ____
  / ____/ /_  ____ _/ /_/ __ )  / /  / ____// / / //  _/
 / /   / __ \/ __ `/ __/ __  | / /  / /    / /_/ / / /
/ /___/ / / / /_/ / /_/ /_/ / / /__/ /___ / __  /_/ /
\____/_/ /_/\__,_/\__/_____/ /____/\____//_/ /_/___/
"""


def _check_env() -> list[str]:
    """启动前自检，返回提示信息（不阻断启动）。"""
    notes: list[str] = []
    if not config.DB_PATH.exists():
        notes.append(f"数据库不存在：{config.DB_PATH}\n  → 先运行 python main_webui.py --seed")
    if not config.METRICS_DIR.exists() or not list(config.METRICS_DIR.glob("*.y*ml")):
        notes.append(f"指标目录为空：{config.METRICS_DIR}")
    if not config.LLM_API_KEY:
        notes.append("未配置 CHATBI_LLM_API_KEY，将使用规则解析（功能完整，准确率略低）")
    return notes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main_webui.py",
        description="Langchain-ChatBI：基于指标语义层的对话式数据分析",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例：\n  python main_webui.py\n  python main_webui.py \"各套餐上个月的收入\"\n"
               "  python main_webui.py -i\n",
    )
    parser.add_argument("question", nargs="*", help="直接提问（不启动 Web）")
    parser.add_argument("-i", "--interactive", action="store_true", help="命令行交互模式")
    parser.add_argument("--seed", action="store_true", help="重建演示数据")
    parser.add_argument("--host", default=config.HOST, help=f"监听地址（默认 {config.HOST}）")
    parser.add_argument("--port", type=int, default=config.PORT, help=f"端口（默认 {config.PORT}）")
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    parser.add_argument("--json", action="store_true", help="命令行模式输出 JSON")
    parser.add_argument("--no-steps", action="store_true", help="命令行模式不显示执行轨迹")
    return parser


def run_seed() -> int:
    from query_data.seed import main as seed_main

    seed_main()
    return 0


def run_web(host: str, port: int, open_browser: bool) -> int:
    from common import web

    url = f"http://{host}:{port}/"
    print(BANNER)
    print(f"  入口      {Path(__file__).name}")
    print(f"  地址      {url}")
    print(f"  指标目录  {config.METRICS_DIR}")
    print(f"  数据库    {config.DB_PATH}")
    print(f"  大模型    {'已配置 ' + config.LLM_MODEL if config.LLM_API_KEY else '未配置（规则解析）'}")

    notes = _check_env()
    if notes:
        print("\n  提示：")
        for note in notes:
            print(f"   ! {note}")

    print("\n  按 Ctrl+C 停止\n")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        web.serve(host, port)
    except KeyboardInterrupt:
        print("\n已停止。")
    return 0


def run_cli(args: argparse.Namespace) -> int:
    from common.cli import main as cli_main

    argv: list[str] = []
    if args.question:
        argv.extend(args.question)
    if args.interactive:
        argv = []          # 无位置参数 = 交互模式
    if args.json:
        argv.append("--json")
    if args.no_steps:
        argv.append("--no-steps")
    return cli_main(argv)


def main() -> int:
    args = build_parser().parse_args()

    if args.seed:
        return run_seed()
    if args.question or args.interactive:
        return run_cli(args)
    return run_web(args.host, args.port, not args.no_browser)


if __name__ == "__main__":
    raise SystemExit(main())

"""命令行入口：不需要任何 Web 框架就能演示整条链路。

    python -m cli "各套餐上个月的收入"
    python -m cli            # 交互模式
    python -m cli "..." --json
"""
from __future__ import annotations

import argparse
import json
import sys

from chains.chatbi_chain import Answer, ChatBIAgent


def _setup_console() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:,.2f}".rstrip("0").rstrip(".") if abs(value - round(value)) > 1e-9 else f"{int(value):,}"
    return str(value)


def render_table(columns: list[str], rows: list[list], limit: int = 15) -> str:
    if not columns or not rows:
        return "（无数据）"
    shown = rows[:limit]
    cells = [[_cell(v) for v in r] for r in shown]
    widths = [max(len(columns[i]), *(len(r[i]) for r in cells)) for i in range(len(columns))]
    sep = "  "
    out = [sep.join(c.ljust(widths[i]) for i, c in enumerate(columns))]
    out.append(sep.join("-" * widths[i] for i in range(len(columns))))
    for r in cells:
        out.append(sep.join(r[i].ljust(widths[i]) for i in range(len(columns))))
    if len(rows) > limit:
        out.append(f"… 共 {len(rows)} 行，仅显示前 {limit} 行")
    return "\n".join(out)


def render(answer: Answer, show_steps: bool = True) -> str:
    parts = [answer.text]

    if answer.chart:
        parts.append(f"[图表] {answer.chart['type']}  "
                     f"x={len(answer.chart['x'])} 个点  "
                     f"series={[s['name'] for s in answer.chart['series']]}")

    if answer.columns:
        parts.append(render_table(answer.columns, answer.rows))

    if answer.sql:
        parts.append("[SQL]\n" + answer.sql)

    if show_steps and answer.steps:
        lines = [f"  {s['name']}: {s['status']} ({s['ms']}ms) {s['detail']}"
                 for s in answer.steps]
        parts.append("[执行轨迹]\n" + "\n".join(lines))

    parts.append(f"[耗时] {answer.elapsed_ms} ms")
    return "\n\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    _setup_console()
    parser = argparse.ArgumentParser(description="ChatBI Agent CLI")
    parser.add_argument("question", nargs="*", help="要问的问题")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    parser.add_argument("--no-steps", action="store_true", help="不显示执行轨迹")
    args = parser.parse_args(argv)

    agent = ChatBIAgent()

    if args.question:
        answer = agent.answer(" ".join(args.question))
        print(json.dumps(answer.to_dict(), ensure_ascii=False, indent=2)
              if args.json else render(answer, not args.no_steps))
        return 0

    print("ChatBI Agent —— 输入问题，q 退出")
    print("试试：各套餐上个月的收入 / 官网渠道的活跃用户数 / 什么是ARPU\n")
    while True:
        try:
            question = input("你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"q", "quit", "exit"}:
            break
        if not question:
            continue
        answer = agent.answer(question)
        print("\n" + render(answer, not args.no_steps) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

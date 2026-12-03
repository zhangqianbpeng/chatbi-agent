"""三套实现同题对比：原生状态机 / LangChain / LlamaIndex。

    python -m eval.compare              # 只跑原生（另外两套没装会跳过）
    python -m eval.compare --all        # 装了依赖就跑全套

输出一张表：同一个问题，三套实现分别给出什么、耗时多少、SQL 是否一致。
这张表是面试时"为什么这么选型"的实证。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

GOLDEN = Path(__file__).resolve().parent / "golden.json"

QUESTIONS = [
    "各套餐上个月的收入",
    "收入前3的套餐",
    "各区域的升级转化率",
    "专业版近三个月收入趋势",
    "什么是ARPU",
]


def run_native(question: str) -> dict:
    from chains.chatbi_chain import ChatBIAgent

    t0 = time.perf_counter()
    ans = ChatBIAgent().answer(question)
    return {"engine": "native", "text": ans.text.split("\n")[0],
            "sql": ans.sql, "rows": len(ans.rows),
            "ms": round((time.perf_counter() - t0) * 1000, 1)}


def run_langchain(question: str) -> dict:
    try:
        from integrations.langchain_backend import LangChainChatBI
    except ImportError as exc:
        return {"engine": "langchain", "text": f"未安装：{exc}", "skipped": True}

    from datetime import date

    t0 = time.perf_counter()
    out = LangChainChatBI().answer(question, today=date(2024, 12, 31).isoformat())
    return {"engine": "langchain", "text": str(out["text"])[:60], "sql": out.get("sql"),
            "rows": len(out.get("rows") or []),
            "ms": round((time.perf_counter() - t0) * 1000, 1)}


def run_llamaindex(question: str) -> dict:
    try:
        from integrations.llamaindex_backend import LlamaIndexChatBI, _require
        _require("llama_index.core", "pip install llama-index-core")
    except ImportError as exc:
        return {"engine": "llamaindex", "text": f"未安装：{exc}", "skipped": True}

    t0 = time.perf_counter()
    out = LlamaIndexChatBI().answer(question)
    return {"engine": "llamaindex", "text": str(out["text"])[:60], "sql": out.get("sql"),
            "rows": "-", "ms": round((time.perf_counter() - t0) * 1000, 1)}


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="同时跑 LangChain / LlamaIndex")
    parser.add_argument("--json", default=None, help="把明细写到 json 文件")
    args = parser.parse_args(argv)

    runners = [run_native]
    if args.all:
        runners += [run_langchain, run_llamaindex]

    records = []
    for q in QUESTIONS:
        print(f"\n{'=' * 70}\nQ: {q}")
        for runner in runners:
            name = getattr(runner, "__name__", "runner").replace("run_", "")
            try:
                r = runner(q)
            except Exception as exc:
                # 单个引擎失败不该拖垮整张表
                r = {"engine": name, "text": f"运行错误：{type(exc).__name__}: {exc}",
                     "ms": 0, "rows": "-", "error": True}
            records.append({"question": q, **r})
            if r.get("skipped"):
                flag = "跳过"
            elif r.get("error"):
                flag = "报错"
            else:
                flag = "完成"
            print(f"  [{r.get('engine', name):<10}] {flag}  {r.get('ms', 0)}ms  rows={r.get('rows')}")
            print(f"      {r.get('text')}")
            if r.get("sql"):
                print(f"      SQL: {r['sql'][:100]}")

    if args.json:
        Path(args.json).write_text(json.dumps(records, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
        print(f"\n明细已写入 {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""评测脚本：跑 golden set，输出字段级准确率和端到端口径。

    python -m eval.run_eval            # 纯规则解析
    python -m eval.run_eval --llm      # 用大模型解析（需配置 API Key）
    python -m eval.run_eval --csv out.csv

面试时最有用的不是"准确率 85%"这个数，而是"哪一档掉了、为什么掉"。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from chains.chatbi_chain import ChatBIAgent
from chains import llm_parser, intent as rule_parser

GOLDEN = Path(__file__).resolve().parent / "golden.json"


def _filters_to_dict(parsed) -> dict:
    out = {}
    for f in parsed.filters:
        if f.value is not None:
            out[f.dimension] = str(f.value)
    return out


def evaluate(use_llm: bool = False) -> list[dict]:
    cases = json.loads(GOLDEN.read_text(encoding="utf-8"))
    agent = ChatBIAgent()
    anchor = agent.anchor_date()

    results: list[dict] = []
    for case in cases:
        question, expect = case["question"], case.get("expect", {})
        rule = rule_parser.parse(question, agent.catalog, anchor)
        parsed = rule
        if use_llm and agent.llm.available:
            parsed = llm_parser.merge(rule, llm_parser.parse_with_llm(
                question, agent.catalog, anchor, agent.llm))

        row = {"question": question, "intent": parsed.intent}

        # 意图
        row["intent_ok"] = (expect.get("intent") in (None, parsed.intent))

        if expect.get("intent") in ("knowledge", "chitchat"):
            row["ok"] = row["intent_ok"]
            results.append(row)
            continue

        # 指标
        if "metrics" in expect:
            row["metrics_ok"] = set(expect["metrics"]) == set(parsed.metrics)
        # 维度
        if "dimensions" in expect:
            row["dims_ok"] = set(expect["dimensions"]) == set(parsed.dimensions)
        # 过滤
        if "filters" in expect:
            row["filters_ok"] = expect["filters"] == _filters_to_dict(parsed)
        # 时间
        if "start" in expect:
            got_start = parsed.time.start if parsed.time else None
            got_end = parsed.time.end if parsed.time else None
            row["time_ok"] = (got_start == expect["start"] and got_end == expect.get("end"))
            row["time_got"] = f"{got_start}~{got_end}"
        # 粒度
        if "grain" in expect:
            row["grain_ok"] = bool(parsed.time and parsed.time.grain == expect["grain"])
            row["grain_got"] = parsed.time.grain if parsed.time else None
        # 条数
        if "limit" in expect:
            row["limit_ok"] = parsed.limit == expect["limit"]

        # 端到端：SQL 能跑且有数据
        answered = agent.answer(question)
        row["exec_ok"] = bool(answered.columns) and len(answered.rows) > 0
        row["answer_preview"] = (answered.text or "").split("\n")[0][:60]
        row["latency_ms"] = answered.elapsed_ms

        flags = [v for k, v in row.items() if k.endswith("_ok")]
        row["ok"] = all(flags) if flags else False
        results.append(row)
    return results


def report(results: list[dict], as_csv: str | None = None) -> None:
    keys = ["intent_ok", "metrics_ok", "dims_ok", "filters_ok", "time_ok",
            "grain_ok", "limit_ok", "exec_ok", "ok"]
    total = len(results)
    print(f"{'用例':<26} " + " ".join(f"{k.split('_')[0][:4]:>5}" for k in keys))
    print("-" * (26 + 6 * len(keys)))
    for r in results:
        cells = []
        for k in keys:
            if k not in r:
                cells.append(f"{'-':>5}")
            else:
                cells.append(f"{'✓' if r[k] else '✗':>9}")
        print(f"{r['question'][:24]:<26} " + " ".join(cells))

    print("-" * (26 + 6 * len(keys)))
    for k in keys:
        hit = sum(1 for r in results if r.get(k))
        denom = sum(1 for r in results if k in r)
        if denom:
            print(f"  {k:<12} {hit}/{denom}  {hit / denom * 100:5.1f}%")
    avg_ms = sum(r.get("latency_ms", 0) for r in results) / max(1, total)
    print(f"  平均耗时      {avg_ms:.1f} ms  （纯本地规则解析，无 LLM 调用）")

    if as_csv:
        import csv
        with open(as_csv, "w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print(f"明细已写入 {as_csv}")


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", action="store_true", help="用 LLM 解析")
    parser.add_argument("--csv", default=None)
    args = parser.parse_args(argv)

    results = evaluate(use_llm=args.llm)
    report(results, args.csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

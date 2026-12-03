"""Agent 编排：一条带条件路由和自愈重试的状态机。

    normalize -> route
        ├─ chitchat  -> reply
        ├─ knowledge -> rag -> reply
        └─ query -> parse -> build_dsl -> validate -> compile -> execute
                                                         ↑            │
                                                         └─ repair ←──┘
                                              -> summarize -> chart -> reply

为什么不用现成的 Agent 框架：本机装不了包，而且这条链路是确定性 DAG，
自己写 200 行比引一个框架更可控、更好 debug —— 这也是面试可以展开讲的取舍。
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from datetime import date, timedelta

from configs import config
from chains.present import build_chart, fmt, summarize
from query_data.query import QueryResult, max_date, run_sql
from models.llm_client import LLMClient
from chains import llm_parser, intent as rule_parser
from chains.intent import ParsedQuery
from chains.timeparse import TimeRange
from knowledge.retriever import get_kb
from query_data.compiler import CompileError, compile_query, previous_period, validate
from query_data.loader import MetricCatalog, load_catalog
from query_data.models import SemanticQuery


@dataclass
class Answer:
    text: str = ""
    sql: str | None = None
    columns: list[str] = field(default_factory=list)
    rows: list[list] = field(default_factory=list)
    chart: dict | None = None
    steps: list[dict] = field(default_factory=list)
    parsed: dict | None = None
    clarify: bool = False
    error: str | None = None
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "sql": self.sql,
            "columns": self.columns,
            "rows": self.rows,
            "chart": self.chart,
            "steps": self.steps,
            "parsed": self.parsed,
            "clarify": self.clarify,
            "error": self.error,
            "elapsed_ms": self.elapsed_ms,
        }


class ChatBIAgent:
    def __init__(self, catalog: MetricCatalog | None = None, llm: LLMClient | None = None):
        self.catalog = catalog or load_catalog()
        self.llm = llm if llm is not None else LLMClient()

    # ---------------- 基础设施 ----------------
    def anchor_date(self) -> date:
        if config.ANCHOR_DATE:
            return date.fromisoformat(config.ANCHOR_DATE)
        latest = max_date()
        return date.fromisoformat(latest) if latest else date.today()

    @staticmethod
    def _mark(steps: list[dict], name: str, status: str, detail: str, started: float) -> None:
        steps.append({
            "name": name,
            "status": status,
            "detail": detail,
            "ms": round((time.perf_counter() - started) * 1000, 2),
        })

    # ---------------- 主流程 ----------------
    def answer(self, question: str, session: "Session | None" = None) -> Answer:
        t0 = time.perf_counter()
        steps: list[dict] = []
        anchor = self.anchor_date()

        # 1) 意图
        t = time.perf_counter()
        intent = rule_parser.detect_intent(question)
        self._mark(steps, "意图识别", "ok", intent, t)

        if intent == "chitchat":
            return Answer(
                text="你好，我是智能指标助手。你可以问我：各套餐上个月的收入、"
                     "官网渠道的活跃用户数、企业版 2024 年 6 月的人均收入。",
                steps=steps, elapsed_ms=round((time.perf_counter() - t0) * 1000, 2))

        if intent == "knowledge":
            return self._answer_knowledge(question, steps, t0)

        # 2) 语义解析（LLM 优先，规则兜底）
        t = time.perf_counter()
        rule_parsed = rule_parser.parse(question, self.catalog, anchor)
        llm_parsed = None
        parse_source = "rule"
        if self.llm.available:
            try:
                llm_parsed = llm_parser.parse_with_llm(question, self.catalog, anchor, self.llm)
                if llm_parsed:
                    parse_source = "llm+rule"
            except Exception:
                llm_parsed = None
        parsed = llm_parser.merge(rule_parsed, llm_parsed)
        # 2.5) 多轮：没识别到指标时，从上一轮继承槽位
        if session is not None and not parsed.metrics:
            inherited_from = session.last
            parsed, _ = session.inherit(question, parsed)
            if inherited_from is not None and parsed.metrics:
                self._mark(steps, "上下文继承", "ok",
                           f"沿用上一轮：{parsed.metrics}", time.perf_counter())

        self._mark(steps, "语义解析", "ok" if parsed.metrics else "missing",
                   f"source={parse_source} metrics={parsed.metrics} "
                   f"time={parsed.time.label if parsed.time else None}", t)

        # 3) 缺指标 -> 澄清
        if not parsed.metrics:
            return self._clarify(parsed, steps, t0)

        # 4) DSL -> SQL（带自愈重试）
        t = time.perf_counter()
        attempts: list[dict] = []
        try:
            sq, compiled, result = self._compile_and_run(parsed, attempts)
        except Exception as exc:
            self._mark(steps, "SQL 执行", "error", str(exc), t)
            return Answer(
                text=f"这条查询我没能跑通：{exc}。可以换个说法，比如「各套餐上个月的收入」。",
                steps=steps, parsed=parsed.to_dict(), error=str(exc),
                elapsed_ms=round((time.perf_counter() - t0) * 1000, 2))
        status = "ok" if len(attempts) == 1 else "repaired"
        self._mark(steps, "SQL 生成与执行", status,
                   f"attempts={len(attempts)} rows={result.row_count}", t)

        # 5) 结果表达
        t = time.perf_counter()
        metrics = [self.catalog.get_metric(m) for m in sq.metrics]
        text = summarize(parsed, result.columns, result.rows, metrics, self.catalog)

        if parsed.compare and parsed.time:
            text += "\n" + self._compare_text(sq, parsed, metrics, result)
        if parsed.notes:
            text += "\n（" + "；".join(parsed.notes) + "）"
        chart = build_chart(result.columns, result.rows, parsed, metrics, self.catalog)
        self._mark(steps, "结果生成", "ok",
                   f"chart={chart['type'] if chart else 'table'}", t)

        if session is not None:
            session.remember(question, parsed, compiled.sql)

        return Answer(text=text, sql=compiled.sql, columns=result.columns,
                      rows=result.rows, chart=chart, steps=steps,
                      parsed=parsed.to_dict(),
                      elapsed_ms=round((time.perf_counter() - t0) * 1000, 2))

    # ---------------- 子流程 ----------------
    def _answer_knowledge(self, question: str, steps: list[dict], t0: float) -> Answer:
        t = time.perf_counter()
        docs = get_kb().retrieve(question)
        self._mark(steps, "知识检索", "ok" if docs else "empty",
                   f"hits={len(docs)}", t)

        if not docs:
            return Answer(
                text="知识库里没有找到相关内容。你可以问「什么是ARPU」「活跃用户数和会话数的区别」。",
                steps=steps, elapsed_ms=round((time.perf_counter() - t0) * 1000, 2))

        context = "\n\n".join(d.text for d in docs)
        if self.llm.available:
            t = time.perf_counter()
            try:
                text = self.llm.chat([
                    {"role": "system", "content": "你是数据分析助手，只根据给定资料回答，"
                                                  "资料没有的内容就说不知道，不要编造。"},
                    {"role": "user", "content": f"资料：\n{context}\n\n问题：{question}"},
                ])
                self._mark(steps, "答案生成", "ok", "llm", t)
            except Exception:
                text = docs[0].text
                self._mark(steps, "答案生成", "fallback", "直接返回检索片段", t)
        else:
            # "A 和 B 有什么区别"这类问题，单段召回往往只答了一半，拼两段更完整
            if any(k in question for k in ("区别", "差异", "对比")) and len(docs) > 1:
                text = "\n\n".join(d.text for d in docs[:2])
            else:
                text = docs[0].text

        text += f"\n\n（来源：{docs[0].source}）"
        return Answer(text=text, steps=steps,
                      elapsed_ms=round((time.perf_counter() - t0) * 1000, 2))

    def _build_sq(self, parsed: ParsedQuery) -> SemanticQuery:
        assert parsed.time is not None
        return SemanticQuery(
            metrics=list(parsed.metrics),
            dimensions=list(parsed.dimensions),
            start=parsed.time.start,
            end=parsed.time.end,
            grain=parsed.time.grain,
            filters=copy.deepcopy(parsed.filters),
            order_by=list(parsed.order_by),
            limit=parsed.limit,
            compare=parsed.compare,
            time_group=parsed.time_group,
        )

    def _compile_and_run(self, parsed: ParsedQuery, attempts: list[dict]):
        sq = self._build_sq(parsed)
        last_error: Exception | None = None

        for attempt in range(config.MAX_SQL_RETRY + 1):
            try:
                issues = validate(sq, self.catalog)
                if issues:
                    raise CompileError("；".join(issues))
                compiled = compile_query(sq, self.catalog)
                result = run_sql(compiled.sql, compiled.params)
                attempts.append({"attempt": attempt + 1, "status": "ok", "sql": compiled.sql})
                return sq, compiled, result
            except Exception as exc:
                last_error = exc
                attempts.append({"attempt": attempt + 1, "status": "error",
                                 "error": str(exc), "sql": None})
                sq = self._simplify(sq, attempt)

        raise last_error or RuntimeError("未知错误")

    @staticmethod
    def _simplify(sq: SemanticQuery, level: int) -> SemanticQuery:
        """自愈策略：先放宽排序/条数，再放宽过滤，最后退化成总量。"""
        sq = copy.deepcopy(sq)
        if level == 0:
            sq.order_by, sq.limit = [], None
        elif level == 1:
            sq.filters = []
        else:
            sq.dimensions = []
        return sq

    def _compare_text(self, sq: SemanticQuery, parsed: ParsedQuery,
                      metrics: list, current: QueryResult) -> str:
        assert parsed.time is not None
        prev_start, prev_end = previous_period(parsed.time.start, parsed.time.end)
        prev_sq = copy.deepcopy(sq)
        prev_sq.start, prev_sq.end = prev_start, prev_end
        prev_sq.order_by, prev_sq.limit = [], None
        try:
            compiled = compile_query(prev_sq, self.catalog)
            prev = run_sql(compiled.sql, compiled.params)
        except Exception:
            return ""

        cur_total = sum(r[current.columns.index(metrics[0].name)]
                        for r in current.rows
                        if r[current.columns.index(metrics[0].name)] is not None)
        prev_total = sum(r[prev.columns.index(metrics[0].name)]
                         for r in prev.rows
                         if r[prev.columns.index(metrics[0].name)] is not None)
        if not prev_total:
            return ""
        pct = (cur_total - prev_total) / abs(prev_total) * 100
        label = "环比" if parsed.compare == "mom" else "同比"
        word = "增长" if pct > 0 else ("下降" if pct < 0 else "持平")
        m = metrics[0]
        return (f"{label}：上期 {fmt(prev_total, m.precision)}{m.unit}，"
                f"本期 {fmt(cur_total, m.precision)}{m.unit}，{word} {abs(pct):.1f}%。")

    def _clarify(self, parsed: ParsedQuery, steps: list[dict], t0: float) -> Answer:
        names = "、".join(f"{m.title}（{m.name}）" for m in self.catalog.metrics.values())
        text = ("我还不知道你要看哪个指标。目前支持：" + names +
                "。\n比如你可以问：「各套餐上个月的收入」「官网渠道的活跃用户数」"
                "「企业版 2024 年 6 月的人均收入」。")
        return Answer(text=text, steps=steps, parsed=parsed.to_dict(), clarify=True,
                      elapsed_ms=round((time.perf_counter() - t0) * 1000, 2))

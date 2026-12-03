"""用大模型做语义解析（可选）。

只有在配置了 API Key 时才会被调用；失败自动回落到规则解析。
输出被严格约束成 JSON，再由 Pydantic 式的校验转成 SemanticQuery，
LLM 全程没有机会写 SQL。
"""
from __future__ import annotations

import json
from datetime import date

from models.llm_client import LLMClient, LLMError, extract_json
from chains.intent import ParsedQuery
from chains.timeparse import TimeRange
from query_data.loader import MetricCatalog
from query_data.models import Filter

SYSTEM_PROMPT = """你是「智能指标助手」的语义解析器。
任务：把用户的自然语言问题，解析成结构化查询参数。
规则：
1. 只能使用给定清单里的指标名和维度名，不要自创；
2. 日期必须是 YYYY-MM-DD，相对时间按给定"今天"换算；
3. 用户没说指标时，metrics 返回空数组，不要猜；
4. 只输出 JSON，不要解释，不要 markdown 代码块。"""

OUTPUT_SCHEMA = """{
  "intent": "query | knowledge | chitchat",
  "metrics": ["指标英文名"],
  "dimensions": ["分组维度名"],
  "filters": [{"dimension": "维度名", "op": "eq", "value": "取值"}],
  "start": "YYYY-MM-DD 或 null",
  "end": "YYYY-MM-DD 或 null",
  "grain": "day | week | month",
  "compare": "mom | yoy | null",
  "limit": "整数或 null"
}"""


def _build_user_prompt(question: str, catalog: MetricCatalog, anchor: date) -> str:
    metrics = [
        {"name": m.name, "title": m.title, "aliases": list(m.aliases),
         "unit": m.unit, "description": m.description,
         "dimensions": list(m.dimensions) or list(catalog.dimensions)}
        for m in catalog.metrics.values()
    ]
    dims = [d.to_dict() for d in catalog.dimensions.values()]
    return (
        f"今天：{anchor.isoformat()}\n"
        f"可用指标：{json.dumps(metrics, ensure_ascii=False)}\n"
        f"可用维度：{json.dumps(dims, ensure_ascii=False)}\n"
        f"输出格式：{OUTPUT_SCHEMA}\n"
        f"用户问题：{question}"
    )


def parse_with_llm(question: str, catalog: MetricCatalog, anchor: date,
                   client: LLMClient | None = None) -> ParsedQuery | None:
    client = client or LLMClient()
    if not client.available:
        return None
    try:
        content = client.chat(
            [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content": _build_user_prompt(question, catalog, anchor)}],
            json_mode=True,
        )
        data = extract_json(content)
    except (LLMError, ValueError):
        return None

    parsed = ParsedQuery(source="llm", intent=data.get("intent") or "query")

    for name in data.get("metrics") or []:
        try:
            metric = catalog.get_metric(str(name))
            if metric.name not in parsed.metrics:
                parsed.metrics.append(metric.name)
        except Exception:
            continue

    for name in data.get("dimensions") or []:
        try:
            dim = catalog.get_dimension(str(name))
            if dim.name not in parsed.dimensions:
                parsed.dimensions.append(dim.name)
        except Exception:
            continue

    for item in data.get("filters") or []:
        try:
            dim = catalog.get_dimension(str(item.get("dimension")))
            parsed.filters.append(
                Filter(dimension=dim.name, op=str(item.get("op") or "eq"),
                       value=item.get("value")))
        except Exception:
            continue

    start, end = data.get("start"), data.get("end")
    if start and end:
        try:
            date.fromisoformat(start), date.fromisoformat(end)
            parsed.time = TimeRange(start=start, end=end,
                                    grain=data.get("grain") or "day", label="所选区间")
        except ValueError:
            parsed.time = None

    parsed.compare = data.get("compare") or None
    limit = data.get("limit")
    parsed.limit = int(limit) if isinstance(limit, (int, str)) and str(limit).isdigit() else None
    if parsed.limit and parsed.metrics and parsed.dimensions and not parsed.order_by:
        parsed.order_by = [(parsed.metrics[0], "desc")]
    return parsed


def merge(rule: ParsedQuery, llm: ParsedQuery | None) -> ParsedQuery:
    """LLM 结果优先，规则结果补齐缺项。"""
    if llm is None:
        return rule
    merged = ParsedQuery(
        intent=llm.intent or rule.intent,
        metrics=llm.metrics or rule.metrics,
        dimensions=llm.dimensions or rule.dimensions,
        filters=llm.filters or rule.filters,
        time=llm.time or rule.time,
        compare=llm.compare or rule.compare,
        order_by=llm.order_by or rule.order_by,
        limit=llm.limit or rule.limit,
        # 两者只要有一个判断"不该按时间分桶"（排名类问题），就不分桶
        time_group=rule.time_group and llm.time_group,
        source="llm+rule",
    )

    # "哪个套餐最值钱"这类问题：模型给了 limit 和维度，但往往不给排序，
    # 不补排序就会按默认顺序截断，导致"第一名"是错的。
    if merged.limit and merged.metrics and merged.dimensions and not merged.order_by:
        merged.order_by = [(merged.metrics[0], "desc")]

    if not merged.metrics:
        merged.missing.append("指标")
    return merged

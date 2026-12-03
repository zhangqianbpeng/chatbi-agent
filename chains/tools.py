"""工具注册表。

同一份工具定义，同时服务三处：
1. 原生状态机（直接调用 func）；
2. LLM 的 function calling（把 spec 塞进 tools 参数）；
3. LangChain / LlamaIndex 适配层（见 integrations/）。

这样"工具"只有一份真相，不会出现"prompt 里写的和代码里做的不一致"。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from query_data.query import run_sql
from knowledge.retriever import get_kb
from query_data.compiler import compile_query
from query_data.loader import MetricCatalog
from query_data.models import Filter, SemanticQuery

SEMANTIC_QUERY_SCHEMA = {
    "type": "object",
    "properties": {
        "metrics": {"type": "array", "items": {"type": "string"},
                    "description": "指标英文名，如 revenue / active_users / arpu"},
        "dimensions": {"type": "array", "items": {"type": "string"},
                       "description": "分组维度：platform / channel / city"},
        "start": {"type": "string", "description": "开始日期 YYYY-MM-DD"},
        "end": {"type": "string", "description": "结束日期 YYYY-MM-DD"},
        "grain": {"type": "string", "enum": ["day", "week", "month"]},
        "filters": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "dimension": {"type": "string"},
                    "op": {"type": "string", "enum": ["eq", "ne", "gt", "gte", "lt", "lte", "in", "like"]},
                    "value": {},
                },
                "required": ["dimension", "value"],
            },
        },
        "order_by": {"type": "array"},
        "limit": {"type": "integer"},
        "compare": {"type": "string", "enum": ["mom", "yoy"]},
    },
    "required": ["metrics"],
}


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    func: Callable[..., Any]

    def to_openai_spec(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def build_tools(catalog: MetricCatalog) -> dict[str, Tool]:
    def _list_metrics() -> list[dict]:
        return catalog.describe()

    def _get_metric_definition(name: str) -> dict:
        m = catalog.get_metric(name)
        return m.to_dict()

    def _search_knowledge(query: str, top_k: int = 3) -> list[dict]:
        return [{"text": d.text, "source": d.source, "score": d.score}
                for d in get_kb().retrieve(query, top_k)]

    def _query_metric(query: dict) -> dict:
        filters = [
            Filter(dimension=f["dimension"], op=f.get("op", "eq"), value=f.get("value"))
            for f in query.get("filters", [])
        ]
        sq = SemanticQuery(
            metrics=query.get("metrics", []),
            dimensions=query.get("dimensions", []),
            start=query.get("start"),
            end=query.get("end"),
            grain=query.get("grain", "day"),
            filters=filters,
            order_by=[tuple(x) for x in query.get("order_by", [])],
            limit=query.get("limit"),
        )
        compiled = compile_query(sq, catalog)
        res = run_sql(compiled.sql, compiled.params)
        return {"sql": compiled.sql, "columns": res.columns, "rows": res.rows}

    return {
        "list_metrics": Tool(
            "list_metrics", "列出当前所有可用指标及其口径", {"type": "object", "properties": {}},
            _list_metrics),
        "get_metric_definition": Tool(
            "get_metric_definition", "查询某个指标的详细口径定义",
            {"type": "object",
             "properties": {"name": {"type": "string"}},
             "required": ["name"]},
            _get_metric_definition),
        "search_knowledge": Tool(
            "search_knowledge", "在指标口径知识库中检索，回答概念类问题",
            {"type": "object",
             "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
             "required": ["query"]},
            _search_knowledge),
        "query_metric": Tool(
            "query_metric", "按指标/维度/时间查询数据，返回 SQL 与结果集",
            SEMANTIC_QUERY_SCHEMA, _query_metric),
    }

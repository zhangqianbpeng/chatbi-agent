"""语义查询 DSL -> SQL 编译器。

关键点：LLM 永远不直接写 SQL，只填 DSL；SQL 由这里确定性生成。
这样口径可控、可单测、可审计 —— 也是本项目最主要的差异化设计。
"""
from __future__ import annotations

from dataclasses import dataclass

from query_data.loader import CatalogError, MetricCatalog
from query_data.models import Filter, Metric, SemanticQuery

TIME_EXPR = {
    "day": "{t}",
    "week": "strftime('%Y-W%W', {t})",
    "month": "strftime('%Y-%m', {t})",
    "year": "strftime('%Y', {t})",
}

OP_SQL = {"eq": "=", "ne": "!=", "gt": ">", "gte": ">=", "lt": "<", "lte": "<="}


class CompileError(Exception):
    """语义查询不合法（缺指标、指标不支持该维度等），由 Agent 转成澄清话术。"""


@dataclass
class CompiledSQL:
    sql: str
    params: list
    select_alias: list[str]

    def to_dict(self) -> dict:
        return {"sql": self.sql, "params": self.params, "columns": self.select_alias}


def validate(query: SemanticQuery, catalog: MetricCatalog) -> list[str]:
    """返回问题列表；空列表表示可以编译。"""
    issues: list[str] = []
    if not query.metrics:
        issues.append("没有识别到指标")
        return issues

    metrics: list[Metric] = []
    for name in query.metrics:
        try:
            metrics.append(catalog.get_metric(name))
        except CatalogError as exc:
            issues.append(str(exc))
    if issues:
        return issues

    sources = {m.source for m in metrics}
    if len(sources) > 1:
        issues.append(f"指标来自多张表 {sorted(sources)}，当前版本不支持跨表")

    for dim in query.dimensions:
        try:
            catalog.get_dimension(dim)
        except CatalogError as exc:
            issues.append(str(exc))
            continue
        for m in metrics:
            if m.dimensions and dim not in m.dimensions:
                issues.append(f"指标「{m.title}」不支持按「{dim}」拆分")

    grain = query.grain
    for m in metrics:
        if grain not in m.grain:
            issues.append(f"指标「{m.title}」不支持按 {grain} 粒度统计")

    if query.start and query.end and query.start > query.end:
        issues.append("开始时间晚于结束时间")

    return issues


def _filter_sql(f: Filter, catalog: MetricCatalog) -> tuple[str, list]:
    dim = catalog.get_dimension(f.dimension)
    col = f"d.{dim.column}"
    if f.op == "in":
        vals = list(f.values) or [f.value]
        placeholders = ", ".join("?" for _ in vals)
        return f"{col} IN ({placeholders})", vals
    if f.op == "like":
        return f"{col} LIKE ?", [f"%{f.value}%"]
    if f.op not in OP_SQL:
        raise CompileError(f"不支持的过滤操作：{f.op}")
    return f"{col} {OP_SQL[f.op]} ?", [f.value]


def compile_query(query: SemanticQuery, catalog: MetricCatalog) -> CompiledSQL:
    issues = validate(query, catalog)
    if issues:
        raise CompileError("；".join(issues))

    metrics = [catalog.get_metric(n) for n in query.metrics]
    source = metrics[0].source
    time_field = f"d.{metrics[0].time_field}"

    select_parts: list[str] = []
    aliases: list[str] = []
    group_parts: list[str] = []

    # 1) 时间维度
    if query.start and query.end and query.time_group:
        if query.grain not in TIME_EXPR:
            raise CompileError(f"不支持的时间粒度：{query.grain}")
        expr = TIME_EXPR[query.grain].format(t=time_field)
        select_parts.append(f'{expr} AS "date"')
        aliases.append("date")
        group_parts.append("1")

    # 2) 业务维度
    for dim_name in query.dimensions:
        dim = catalog.get_dimension(dim_name)
        select_parts.append(f'd.{dim.column} AS "{dim.name}"')
        aliases.append(dim.name)
        group_parts.append(str(len(group_parts) + 1))

    # 3) 指标
    for m in metrics:
        select_parts.append(f'{m.expression} AS "{m.name}"')
        aliases.append(m.name)

    where: list[str] = []
    params: list = []
    if query.start and query.end:
        where.append(f"{time_field} BETWEEN ? AND ?")
        params.extend([query.start, query.end])
    for flt in query.filters:
        sql, ps = _filter_sql(flt, catalog)
        where.append(sql)
        params.extend(ps)

    # 4) 排序
    order_parts: list[str] = []
    alias_map = {a: a for a in aliases}
    for field, direction in query.order_by:
        key = field if field in alias_map else alias_map.get(field.lower())
        if not key:
            raise CompileError(f"无法按「{field}」排序")
        order_parts.append(f'"{key}" {"DESC" if direction.lower() == "desc" else "ASC"}')
    if not order_parts and ("date" in aliases):
        order_parts.append('"date" ASC')

    sql = f"SELECT {', '.join(select_parts)} FROM {source} AS d"
    if where:
        sql += " WHERE " + " AND ".join(where)
    if group_parts:
        sql += " GROUP BY " + ", ".join(group_parts)
    if order_parts:
        sql += " ORDER BY " + ", ".join(order_parts)
    if query.limit:
        sql += f" LIMIT {int(query.limit)}"

    return CompiledSQL(sql=sql, params=params, select_alias=aliases)


def previous_period(start: str, end: str) -> tuple[str, str]:
    """按自然日切分出上一个等长区间（用于环比）。"""
    from datetime import date, timedelta

    s = date.fromisoformat(start)
    e = date.fromisoformat(end)
    span = (e - s).days + 1
    prev_e = s - timedelta(days=1)
    prev_s = prev_e - timedelta(days=span - 1)
    return prev_s.isoformat(), prev_e.isoformat()

"""把查询结果渲染成人话 + 图表配置。"""
from __future__ import annotations

from typing import Any

from chains.intent import ParsedQuery
from query_data.loader import MetricCatalog
from query_data.models import Metric


def fmt(value: Any, precision: int = 0) -> str:
    if value is None:
        return "—"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value)
    if precision:
        return f"{num:,.{precision}f}"
    if abs(num) >= 100:
        return f"{num:,.0f}"
    return f"{num:,.2f}".rstrip("0").rstrip(".")


def _dim_title(catalog: MetricCatalog | None, name: str) -> str:
    if catalog:
        try:
            return catalog.get_dimension(name).title or name
        except Exception:
            pass
    return {"plan": "套餐", "channel": "渠道", "region": "区域"}.get(name, name)


def _where_text(parsed: ParsedQuery, catalog: MetricCatalog | None) -> str:
    """已经把维度值识别成过滤条件时，直接用值本身（"企业版"比"套餐=企业版"更像人话）。"""
    return "、".join(str(f.value) for f in parsed.filters if f.value is not None)


def _distinct(values: list) -> int:
    return len({str(v) for v in values if v is not None})


def summarize(parsed: ParsedQuery, columns: list[str], rows: list[list],
              metrics: list[Metric], catalog: MetricCatalog | None = None) -> str:
    if not rows:
        return "没有查到数据。可能是指标口径里没有这个维度值，或时间范围内没有数据。"

    metric_cols = [c for c in columns if c in {m.name for m in metrics}]
    period = parsed.time.label if parsed.time else "所选区间"
    where = _where_text(parsed, catalog)

    def meta(col: str) -> tuple[str, str, int, bool]:
        m = next((x for x in metrics if x.name == col), None)
        if not m:
            return col, "", 0, True
        return m.title, m.unit, m.precision, m.additive

    # ---- 单行：点查结果 ----
    if len(rows) == 1:
        parts = []
        for c in metric_cols:
            title, unit, prec, _ = meta(c)
            parts.append(f"{title} {fmt(rows[0][columns.index(c)], prec)}{unit}")
        # 过滤条件没覆盖到的维度（比如"访问量最高的平台"），把维度值补进主语
        ctx = where
        if not ctx:
            dim_cols = [c for c in columns if c not in metric_cols and c != "date"]
            if dim_cols:
                ctx = str(rows[0][columns.index(dim_cols[0])])
        head = f"{ctx}在{period}" if ctx else period
        return f"{head}的{('、'.join(parts))}。"

    prefix = f"{where}在{period}" if where else period

    is_series = "date" in columns and _distinct([r[columns.index("date")] for r in rows]) > 1

    # ---- 时间序列 ----
    if is_series:
        idx_date = columns.index("date")
        lines = [f"{period}共 {len(rows)} 个时间点。"]
        for c in metric_cols:
            title, unit, prec, additive = meta(c)
            idx = columns.index(c)
            values = [(r[idx_date], r[idx]) for r in rows if r[idx] is not None]
            if not values:
                continue
            top = max(values, key=lambda x: x[1])
            low = min(values, key=lambda x: x[1])
            if additive:
                total = sum(v for _, v in values)
                head = f"{title}合计 {fmt(total, prec)}{unit}"
            else:
                avg = sum(v for _, v in values) / len(values)
                head = f"{title}区间均值 {fmt(avg, prec)}{unit}"
            lines.append(
                f"{head}，峰值在 {top[0]}（{fmt(top[1], prec)}{unit}），"
                f"谷值在 {low[0]}（{fmt(low[1], prec)}{unit}）。"
            )
            first, last = values[0][1], values[-1][1]
            if first:
                pct = (last - first) / abs(first) * 100
                trend = "上升" if pct > 0 else ("下降" if pct < 0 else "持平")
                lines.append(f"首尾对比{trend} {abs(pct):.1f}%。")
        return "\n".join(lines)

    # ---- 分类对比（TopN / 按维度拆分）----
    label_cols = [c for c in columns if c not in metric_cols and c != "date"]
    if label_cols and len(rows) > 1:
        idx_label = columns.index(label_cols[0])
        lines = [f"{prefix} 按{_dim_title(catalog, label_cols[0])}拆分："]
        c = metric_cols[0] if metric_cols else label_cols[-1]
        title, unit, prec, _ = meta(c)
        idx_m = columns.index(c)
        for rank, r in enumerate(rows[:10], 1):
            lines.append(f"  {rank}. {r[idx_label]}：{fmt(r[idx_m], prec)}{unit}")
        if len(rows) > 10:
            lines.append(f"  … 共 {len(rows)} 项")
        return "\n".join(lines)

    return f"查询返回 {len(rows)} 行数据，详见表格。"


def build_chart(columns: list[str], rows: list[list], parsed: ParsedQuery,
                metrics: list[Metric], catalog: MetricCatalog | None = None) -> dict | None:
    if not rows or len(rows) < 2:
        return None
    metric_cols = [c for c in columns if c in {m.name for m in metrics}]
    if not metric_cols:
        return None

    title_by_name = {m.name: m.title for m in metrics}
    unit_by_name = {m.name: m.unit for m in metrics}

    def series(c: str) -> dict:
        return {"name": title_by_name.get(c, c),
                "unit": unit_by_name.get(c, ""),
                "data": [r[columns.index(c)] for r in rows]}

    label_cols = [c for c in columns if c not in metric_cols and c != "date"]

    if "date" in columns and _distinct([r[columns.index("date")] for r in rows]) > 1:
        idx = columns.index("date")
        # 时间 + 分类维度 + 单指标 -> 需要按维度拆成多条线，否则 3 个套餐会被画成一条锯齿线
        if label_cols and len(metric_cols) == 1:
            lidx, midx = columns.index(label_cols[0]), columns.index(metric_cols[0])
            xs = sorted({str(r[idx]) for r in rows})
            values = sorted({str(r[lidx]) for r in rows})
            lookup = {(str(r[idx]), str(r[lidx])): r[midx] for r in rows}
            title, unit = title_by_name.get(metric_cols[0], metric_cols[0]), \
                unit_by_name.get(metric_cols[0], "")
            dim_title = _dim_title(catalog, label_cols[0])
            return {"type": "line", "x": xs,
                    "series": [{"name": f"{dim_title}={v}", "unit": unit,
                                "data": [lookup.get((x, v)) for x in xs]}
                               for v in values],
                    "title": parsed.time.label if parsed.time else ""}
        return {"type": "line", "x": [str(r[idx]) for r in rows],
                "series": [series(c) for c in metric_cols],
                "title": parsed.time.label if parsed.time else ""}

    if label_cols:
        idx = columns.index(label_cols[0])
        return {"type": "bar", "x": [str(r[idx]) for r in rows],
                "series": [series(c) for c in metric_cols],
                "title": parsed.time.label if parsed.time else ""}
    return None

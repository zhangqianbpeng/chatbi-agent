"""指标语义层的数据结构。

这是整个二开的核心：把"指标"从 prompt 里的一段文字，变成可校验、可编译的结构化定义。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Dimension:
    """维度：可用来分组或过滤的业务视角。"""

    name: str                     # 英文名，如 platform
    column: str                   # 物理列名
    title: str = ""               # 中文名
    aliases: tuple[str, ...] = ()  # 别名
    values: tuple[str, ...] = ()   # 枚举值（用于识别"企业版""华东"这类实体）

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "title": self.title, "values": list(self.values)}


@dataclass(frozen=True)
class Metric:
    """指标：名称 + 口径 + 表达式 + 可用维度。"""

    name: str                        # 英文名，如 revenue
    title: str                       # 中文名，如 访问量
    expression: str                  # 聚合表达式，如 SUM(revenue)
    source: str = "fact_usage"       # 物理表
    unit: str = ""                   # 单位
    aliases: tuple[str, ...] = ()    # 同义词
    description: str = ""            # 业务口径说明（进 RAG 也是它）
    dimensions: tuple[str, ...] = ()  # 允许的维度，空表示全部
    grain: tuple[str, ...] = ("day", "week", "month")
    time_field: str = "dt"
    precision: int = 0               # 小数位
    additive: bool = True            # 是否可跨时间累加（人均收入这类比率指标为 False）

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "unit": self.unit,
            "aliases": list(self.aliases),
            "description": self.description,
            "dimensions": list(self.dimensions),
            "grain": list(self.grain),
        }


@dataclass
class Filter:
    dimension: str
    op: str = "eq"                   # eq / ne / gt / gte / lt / lte / in / like
    value: Any = None
    values: tuple[Any, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"dimension": self.dimension, "op": self.op,
                "value": self.value, "values": list(self.values)}


@dataclass
class SemanticQuery:
    """语义查询 DSL —— LLM 只允许产出这个，不允许产出 SQL。"""

    metrics: list[str] = field(default_factory=list)
    dimensions: list[str] = field(default_factory=list)
    start: str | None = None
    end: str | None = None
    grain: str = "day"
    filters: list[Filter] = field(default_factory=list)
    order_by: list[tuple[str, str]] = field(default_factory=list)  # (field, asc|desc)
    limit: int | None = None
    compare: str | None = None       # None / mom(环比) / yoy(同比)
    time_group: bool = True          # False 表示不再按时间分桶（排名场景）

    def to_dict(self) -> dict[str, Any]:
        return {
            "metrics": self.metrics,
            "dimensions": self.dimensions,
            "start": self.start,
            "end": self.end,
            "grain": self.grain,
            "filters": [f.to_dict() for f in self.filters],
            "order_by": [{"field": f, "direction": d} for f, d in self.order_by],
            "limit": self.limit,
            "compare": self.compare,
        }

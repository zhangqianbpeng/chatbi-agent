"""指标/维度定义加载器。

目录结构：
    metrics/
      dimensions.yaml   -> 维度定义
      revenue.yaml      -> 单个指标
      ...
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import yaml

from configs.config import METRICS_DIR
from query_data.models import Dimension, Metric


class CatalogError(Exception):
    pass


class MetricCatalog:
    """指标目录：负责别名归一、维度校验、实体识别。"""

    def __init__(self, metrics: Iterable[Metric], dimensions: Iterable[Dimension]):
        self.metrics: dict[str, Metric] = {m.name: m for m in metrics}
        self.dimensions: dict[str, Dimension] = {d.name: d for d in dimensions}

        # alias -> canonical name（小写归一，长别名优先匹配）
        self.metric_alias: dict[str, str] = {}
        for m in self.metrics.values():
            for a in (m.name, m.title, *m.aliases):
                if a:
                    self.metric_alias[a.lower()] = m.name
        self.metric_alias_sorted = sorted(self.metric_alias.items(), key=lambda kv: -len(kv[0]))

        self.dimension_alias: dict[str, str] = {}
        for d in self.dimensions.values():
            for a in (d.name, d.title, *d.aliases):
                if a:
                    self.dimension_alias[a.lower()] = d.name

        # 枚举值 -> (维度, 值)，用于从"企业版""华东"反查维度
        self.value_index: dict[str, tuple[str, str]] = {}
        for d in self.dimensions.values():
            for v in d.values:
                self.value_index[v.lower()] = (d.name, v)

    # ---------- 查询 ----------
    def get_metric(self, name: str) -> Metric:
        key = name.lower()
        canonical = self.metric_alias.get(key)
        if not canonical:
            raise CatalogError(f"未知指标：{name}")
        return self.metrics[canonical]

    def get_dimension(self, name: str) -> Dimension:
        key = name.lower()
        canonical = self.dimension_alias.get(key) or (key if key in self.dimensions else None)
        if not canonical:
            raise CatalogError(f"未知维度：{name}")
        return self.dimensions[canonical]

    def match_metrics(self, text: str) -> list[str]:
        """从自然语言里扫出所有指标别名（长别名优先，避免"访问量"吃掉"访问用户数"）。"""
        lowered = text.lower()
        found: list[str] = []
        consumed = [False] * len(lowered)
        for alias, name in self.metric_alias_sorted:
            start = lowered.find(alias)
            while start != -1:
                end = start + len(alias)
                if not any(consumed[start:end]):
                    for i in range(start, end):
                        consumed[i] = True
                    if name not in found:
                        found.append(name)
                start = lowered.find(alias, end)
        return found

    def match_values(self, text: str) -> list[tuple[str, str]]:
        """从文本里识别维度取值，如 "企业版" -> (plan, 企业版)。"""
        out: list[tuple[str, str]] = []
        for value, (dim, raw) in sorted(self.value_index.items(), key=lambda kv: -len(kv[0])):
            if value and value in text.lower() and (dim, raw) not in out:
                out.append((dim, raw))
        return out

    def describe(self) -> list[dict]:
        return [m.to_dict() for m in self.metrics.values()]


def load_catalog(metrics_dir: Path | str = METRICS_DIR) -> MetricCatalog:
    root = Path(metrics_dir)
    if not root.exists():
        raise CatalogError(f"指标目录不存在：{root}")

    metrics: list[Metric] = []
    dimensions: list[Dimension] = []

    for path in sorted(root.glob("*.y*ml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if "dimensions" in data and "name" not in data:
            for item in data["dimensions"]:
                dimensions.append(
                    Dimension(
                        name=item["name"],
                        column=item.get("column", item["name"]),
                        title=item.get("title", ""),
                        aliases=tuple(item.get("aliases", ())),
                        values=tuple(item.get("values", ())),
                    )
                )
        else:
            metrics.append(
                Metric(
                    name=data["name"],
                    title=data.get("title", data["name"]),
                    expression=data["expression"],
                    source=data.get("source", "fact_usage"),
                    unit=data.get("unit", ""),
                    aliases=tuple(data.get("aliases", ())),
                    description=data.get("description", ""),
                    dimensions=tuple(data.get("dimensions", ())),
                    grain=tuple(data.get("grain", ("day", "week", "month"))),
                    time_field=data.get("time_field", "dt"),
                    precision=int(data.get("precision", 0)),
                    additive=bool(data.get("additive", True)),
                )
            )

    if not metrics:
        raise CatalogError(f"{root} 下没有找到任何指标定义")
    return MetricCatalog(metrics, dimensions)

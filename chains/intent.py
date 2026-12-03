"""规则解析器：不依赖任何大模型也能把问题拆成槽位。

作用有两个：
1. 没有 API Key 时的降级路径（保证 demo 一定能跑）；
2. 有 LLM 时作为「兜底 + 校验」——LLM 抽不出来的，规则补上；LLM 抽错的，规则能发现。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from chains.timeparse import GRAIN_HINTS, TimeRange, default_range, parse_time
from query_data.loader import MetricCatalog
from query_data.models import Filter

CHITCHAT = re.compile(r"^(你好|您好|hi|hello|嗨|在吗|谢谢|thanks|ok)[!！。.\s]*$", re.I)
KNOWLEDGE = re.compile(r"(什么是|是什么|定义|口径|怎么算|如何计算|含义|区别|解释一下)")
GROUPING = re.compile(r"(?:按|分|各|每(?:个)?)\s*(套餐|版本|渠道|区域|地区|大区|来源)")
SUPERLATIVE = re.compile(r"(哪个|哪一个|最高的|最多的|最低的|最少的|排名第一)")
TOP_N = re.compile(r"(?:前|top|Top|TOP)\s*([0-9一二两三四五六七八九十]+)")
COMPARE = [("yoy", re.compile(r"(同比)")), ("mom", re.compile(r"(环比|较上期|相比上个月)"))]
DETAIL = re.compile(r"(明细|详细数据|原始数据|逐条)")

CN_DIGITS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
             "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


@dataclass
class ParsedQuery:
    intent: str = "query"                 # query / knowledge / chitchat / clarify
    metrics: list[str] = field(default_factory=list)
    dimensions: list[str] = field(default_factory=list)
    filters: list[Filter] = field(default_factory=list)
    time: TimeRange | None = None
    compare: str | None = None
    order_by: list[tuple[str, str]] = field(default_factory=list)
    limit: int | None = None
    time_group: bool = True               # 排名类问题不按时间分桶
    time_defaulted: bool = False          # True 表示用户没说时间，走了默认区间（多轮要继承上一轮）
    notes: list[str] = field(default_factory=list)  # 需要告知用户的降级说明
    source: str = "rule"
    missing: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "intent": self.intent,
            "metrics": self.metrics,
            "dimensions": self.dimensions,
            "filters": [f.to_dict() for f in self.filters],
            "time": self.time.__dict__ if self.time else None,
            "compare": self.compare,
            "order_by": self.order_by,
            "limit": self.limit,
            "source": self.source,
        }


def _cn_int(token: str) -> int | None:
    if token.isdigit():
        return int(token)
    return CN_DIGITS.get(token)


def detect_intent(text: str) -> str:
    t = text.strip()
    if not t:
        return "chitchat"
    if CHITCHAT.match(t):
        return "chitchat"
    if KNOWLEDGE.search(t):
        return "knowledge"
    return "query"


def parse(question: str, catalog: MetricCatalog, anchor: date) -> ParsedQuery:
    text = question.strip()
    parsed = ParsedQuery(intent=detect_intent(text))

    if parsed.intent != "query":
        return parsed

    # 指标
    parsed.metrics = catalog.match_metrics(text)

    # 维度取值 -> 过滤条件
    for dim, value in catalog.match_values(text):
        parsed.filters.append(Filter(dimension=dim, op="eq", value=value))

    # 分组维度
    for m in GROUPING.finditer(text):
        word = m.group(1)
        try:
            dim = catalog.get_dimension(word)
        except Exception:
            continue
        if dim.name not in parsed.dimensions:
            parsed.dimensions.append(dim.name)

    # 排名 / Top N
    rank_words = re.findall(r"(套餐|版本|渠道|区域|地区|大区)", text)
    top_match = TOP_N.search(text)
    if SUPERLATIVE.search(text) or top_match:
        for w in rank_words:
            try:
                dim = catalog.get_dimension(w)
            except Exception:
                continue
            if dim.name not in parsed.dimensions:
                parsed.dimensions.append(dim.name)
        n = _cn_int(top_match.group(1)) if top_match else None
        parsed.limit = n or parsed.limit or 1
        if parsed.dimensions:
            parsed.time_group = False
            if parsed.metrics:
                parsed.order_by = [(parsed.metrics[0], "desc")]

    # 对比
    for kind, pattern in COMPARE:
        if pattern.search(text):
            parsed.compare = kind
            break

    # 时间
    time_parsed = parse_time(text, anchor)
    if time_parsed is None:
        # 说了时间但没解析出来（上半年/季度/以来…），要显式告诉用户，不能静默兜底
        if re.search(r"(半年|季度|Q[1-4]|年初|年中|年底|以来|至今)", text, re.I):
            parsed.notes.append("没识别到具体时间范围，已按近30天统计")
        parsed.time = default_range(anchor)
        parsed.time_defaulted = True
    else:
        parsed.time = time_parsed

    # 有分组维度、又没说"趋势/按天"这类粒度词 -> 直接按区间汇总，不要按天展开
    has_grain_hint = any(re.search(pattern, text) for pattern, _ in GRAIN_HINTS)
    if parsed.dimensions and not has_grain_hint:
        parsed.time_group = False

    # 明细
    if DETAIL.search(text):
        parsed.dimensions = []
        parsed.time_group = True
        if parsed.time:
            parsed.time.grain = "day"
        parsed.limit = parsed.limit or 100

    if not parsed.metrics:
        parsed.missing.append("指标")
    return parsed

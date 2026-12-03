"""中文时间表达解析。

不依赖 dateparser 之类的重包，只覆盖 BI 场景里高频的十几种说法。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Optional

CN_NUM = {
    "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6,
    "七": 7, "八": 8, "九": 9, "十": 10, "十一": 11, "十二": 12,
    "半": 0.5,
}


@dataclass
class TimeRange:
    start: str
    end: str
    grain: str = "day"
    label: str = ""

    @property
    def days(self) -> int:
        return (date.fromisoformat(self.end) - date.fromisoformat(self.start)).days + 1


def _num(token: str) -> float:
    token = token.strip()
    if token.isdigit():
        return float(token)
    return float(CN_NUM.get(token, 0))


def _month_end(y: int, m: int) -> date:
    if m == 12:
        return date(y, 12, 31)
    return date(y, m + 1, 1) - timedelta(days=1)


def _shift_month(y: int, m: int, delta: int) -> tuple[int, int]:
    idx = (y * 12 + (m - 1)) + delta
    return idx // 12, idx % 12 + 1


# 语言线索 -> 粒度
GRAIN_HINTS = [
    (r"(按月|月度|每月|逐月)", "month"),
    (r"(按周|周度|每周|逐周)", "week"),
    (r"(按天|每日|每天|逐日|日度|趋势|走势)", "day"),
]


def _grain_from_text(text: str, default: str) -> str:
    for pattern, grain in GRAIN_HINTS:
        if re.search(pattern, text):
            return grain
    return default


def parse_time(text: str, anchor: date) -> Optional[TimeRange]:
    """解析时间区间；解析不到返回 None（由上层决定默认区间）。"""
    raw = text.strip()

    # 1) 显式年月：2023年2月 / 2023-02 / 2023/2
    m = re.search(r"(\d{4})\s*[年\-/]\s*(\d{1,2})\s*月?", raw)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12:
            return TimeRange(f"{y:04d}-{mo:02d}-01", _month_end(y, mo).isoformat(),
                             _grain_from_text(raw, "month"), f"{y}年{mo}月")

    # 2) 显式年份：2023年
    m = re.search(r"(\d{4})\s*年(?!\s*\d)", raw)
    if m:
        y = int(m.group(1))
        return TimeRange(f"{y}-01-01", f"{y}-12-31", _grain_from_text(raw, "month"), f"{y}年")

    # 3) 月份区间：从3月到6月 / 1月-3月
    m = re.search(r"(\d{1,2}|[一二三四五六七八九十]{1,2})\s*月\s*(?:到|至|~|-|—)\s*"
                  r"(\d{1,2}|[一二三四五六七八九十]{1,2})\s*月", raw)
    if m:
        m1, m2 = int(_num(m.group(1))), int(_num(m.group(2)))
        if 1 <= m1 <= m2 <= 12:
            y = anchor.year if m2 <= anchor.month else anchor.year - 1
            return TimeRange(f"{y}-{m1:02d}-01", _month_end(y, m2).isoformat(),
                             _grain_from_text(raw, "month"), f"{y}年{m1}-{m2}月")

    # 4) 只有月份：2月 / 八月份
    m = re.search(r"(?<!\d)([一二三四五六七八九十]{1,2}|\d{1,2})\s*月(份)?", raw)
    if m and not re.search(r"(个|近|过去|最近)\s*$", raw[: m.start()]):
        try:
            mo = int(_num(m.group(1)))
        except ValueError:
            mo = 0
        if 1 <= mo <= 12:
            y = anchor.year if mo <= anchor.month else anchor.year - 1
            return TimeRange(f"{y:04d}-{mo:02d}-01", _month_end(y, mo).isoformat(),
                             _grain_from_text(raw, "month"), f"{y}年{mo}月")

    # 4) 自然月相对：本月/这个月/当月、上月/上个月
    if re.search(r"(本月|这个月|当月)", raw):
        return TimeRange(f"{anchor.year}-{anchor.month:02d}-01", anchor.isoformat(),
                         _grain_from_text(raw, "month"), "本月")
    if re.search(r"(上个月|上月)", raw):
        y, mo = _shift_month(anchor.year, anchor.month, -1)
        return TimeRange(f"{y}-{mo:02d}-01", _month_end(y, mo).isoformat(),
                         _grain_from_text(raw, "month"), f"{y}年{mo}月")

    # 5) 年相对
    if "今年" in raw or "本年" in raw:
        return TimeRange(f"{anchor.year}-01-01", anchor.isoformat(),
                         _grain_from_text(raw, "month"), "今年")
    if "去年" in raw:
        y = anchor.year - 1
        return TimeRange(f"{y}-01-01", f"{y}-12-31", _grain_from_text(raw, "month"), f"{y}年")

    # 6) 近N天/周/月/年
    m = re.search(r"(近|最近|过去|前)\s*([0-9一二两三四五六七八九十半]+)\s*(天|日|周|个星期|个月|月|年)", raw)
    if m:
        n = _num(m.group(2))
        unit = m.group(3)
        if unit in ("天", "日"):
            start = anchor - timedelta(days=max(1, int(n)) - 1)
            return TimeRange(start.isoformat(), anchor.isoformat(),
                             _grain_from_text(raw, "day"), f"近{int(n)}天")
        if unit in ("周", "个星期"):
            start = anchor - timedelta(days=int(n * 7) - 1)
            return TimeRange(start.isoformat(), anchor.isoformat(), "day", f"近{int(n)}周")
        if unit in ("月", "个月"):
            if n == 0.5:
                months = 6
            else:
                months = int(n)
            y, mo = _shift_month(anchor.year, anchor.month, -(months - 1))
            return TimeRange(f"{y}-{mo:02d}-01", anchor.isoformat(),
                             _grain_from_text(raw, "month"),
                             f"近{months}个月")
        if unit == "年":
            if n == 0.5:      # "近半年" 走 6 个月，别算成"近0年"
                y, mo = _shift_month(anchor.year, anchor.month, -5)
                return TimeRange(f"{y}-{mo:02d}-01", anchor.isoformat(),
                                 _grain_from_text(raw, "month"), "近6个月")
            start = date(anchor.year - int(n), anchor.month, min(anchor.day, 28))
            return TimeRange(start.isoformat(), anchor.isoformat(),
                             _grain_from_text(raw, "month"), f"近{int(n)}年")

    # 7) 单个自然日
    if re.search(r"(今天|今日)", raw):
        return TimeRange(anchor.isoformat(), anchor.isoformat(), "day", "今天")
    if re.search(r"(昨天|昨日)", raw):
        d = anchor - timedelta(days=1)
        return TimeRange(d.isoformat(), d.isoformat(), "day", "昨天")

    # 8) 本周 / 上周
    if re.search(r"(本周|这周|这星期)", raw):
        start = anchor - timedelta(days=anchor.weekday())
        return TimeRange(start.isoformat(), anchor.isoformat(), "day", "本周")
    if re.search(r"(上周|上个星期)", raw):
        end = anchor - timedelta(days=anchor.weekday() + 1)
        start = end - timedelta(days=6)
        return TimeRange(start.isoformat(), end.isoformat(), "day", "上周")

    return None


def default_range(anchor: date) -> TimeRange:
    """没识别到时间时：默认近 30 天，并在回答里说明。"""
    start = anchor - timedelta(days=29)
    return TimeRange(start.isoformat(), anchor.isoformat(), "day", "近30天")

"""多轮会话：让"那上个月呢""换成企业版"这类追问能接上。

为什么单独抽出来：多轮不是"把历史拼进 prompt"那么简单。
我们的做法是**继承结构化槽位**，而不是继承文本 ——
上一轮解析出的指标/维度/过滤是干净的 JSON，直接复用比让模型读聊天记录可靠得多。
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field

from chains.intent import ParsedQuery
from chains.timeparse import TimeRange

# 这些词开头，说明是追问，不是新问题
FOLLOW_UP = ("那", "那么", "换成", "改成", "再看", "再按", "再来", "它", "这个",
             "如果", "同样", "一样", "呢", "还有")


@dataclass
class Turn:
    question: str
    parsed: dict
    sql: str | None = None
    ts: float = field(default_factory=time.time)


@dataclass
class Session:
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    turns: list[Turn] = field(default_factory=list)

    # ---------- 记录 ----------
    def remember(self, question: str, parsed: ParsedQuery, sql: str | None = None) -> None:
        self.turns.append(Turn(question=question, parsed=parsed.to_dict(), sql=sql))
        self.turns = self.turns[-10:]  # 只留最近 10 轮

    @property
    def last(self) -> Turn | None:
        return self.turns[-1] if self.turns else None

    # ---------- 指代补全 ----------
    def inherit(self, question: str, parsed: ParsedQuery) -> tuple[ParsedQuery, bool]:
        """没识别到指标时，从上一轮继承。返回 (补全后的 parsed, 是否发生了继承)。"""
        last = self.last
        if last is None or parsed.metrics:
            return parsed, False
        if not any(question.startswith(w) for w in FOLLOW_UP):
            return parsed, False

        prev = last.parsed
        inherited = False
        has_new_filter = bool(parsed.filters)

        # 时间：这一轮没说时间（走了默认近30天）就沿用上一轮，
        # 否则"换成企业版"会把"上个月"丢掉，退化成近30天。
        if parsed.time_defaulted and prev.get("time"):
            t = prev["time"]
            parsed.time = TimeRange(start=t["start"], end=t["end"],
                                    grain=t.get("grain") or "day",
                                    label="沿用上一轮的时间")
            parsed.time_defaulted = False
            inherited = True

        if not parsed.metrics and prev.get("metrics"):
            parsed.metrics = list(prev["metrics"])
            inherited = True

        # 这一轮讲到了新实体（"换成企业版"）就别再继承分组维度，
        # 否则会变成"按企业版拆企业版"，只剩一行没有意义的表
        if not parsed.dimensions and prev.get("dimensions") and not has_new_filter:
            parsed.dimensions = list(prev["dimensions"])
            parsed.time_group = False
            inherited = True

        # 过滤条件：这一轮讲到了新实体就换掉，否则沿用
        if not parsed.filters and prev.get("filters"):
            from query_data.models import Filter

            parsed.filters = [
                Filter(dimension=f["dimension"], op=f.get("op", "eq"), value=f.get("value"))
                for f in prev["filters"]
                if f.get("value") is not None
            ]
            inherited = True

        if inherited:
            parsed.notes.append("沿用上一轮的查询条件，只替换了你这次改的部分")
            parsed.source = f"{parsed.source}+session"
        return parsed, inherited

    # ---------- 输出 ----------
    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "turns": [
                {"question": t.question, "parsed": t.parsed, "sql": t.sql,
                 "ts": t.ts}
                for t in self.turns
            ],
        }


class SessionStore:
    """内存会话表。生产环境换 Redis 即可，接口不变。"""

    def __init__(self, max_sessions: int = 500):
        self._sessions: dict[str, Session] = {}
        self._max = max_sessions

    def get(self, session_id: str | None) -> Session:
        if session_id and session_id in self._sessions:
            return self._sessions[session_id]
        session = Session() if not session_id else Session(session_id=session_id)
        if len(self._sessions) >= self._max:
            oldest = min(self._sessions.values(), key=lambda s: s.turns[-1].ts if s.turns else 0)
            self._sessions.pop(oldest.session_id, None)
        self._sessions[session.session_id] = session
        return session

    def clear(self) -> None:
        self._sessions.clear()

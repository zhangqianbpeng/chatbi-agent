"""只读 SQL 执行层。

安全约束（面试可以讲的点）：
1. 只允许 SELECT / WITH 开头；
2. 禁止分号拼接、禁止 DDL/DML/Pragma/Attach；
3. 强制 LIMIT 上限，避免一次拉爆内存；
4. 用参数化查询，杜绝注入。
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from typing import Any

from configs.config import DB_PATH, QUERY_ROW_LIMIT


class UnsafeSQLError(Exception):
    pass


@dataclass
class QueryResult:
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    sql: str = ""
    elapsed_ms: float = 0.0

    @property
    def row_count(self) -> int:
        return len(self.rows)

    def as_dicts(self) -> list[dict[str, Any]]:
        return [dict(zip(self.columns, r)) for r in self.rows]


_BANNED = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|truncate|attach|detach|"
    r"pragma|vacuum|reindex|grant|revoke)\b",
    re.IGNORECASE,
)


def guard(sql: str) -> str:
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise UnsafeSQLError("空 SQL")
    if ";" in cleaned:
        raise UnsafeSQLError("不允许多语句")
    if not re.match(r"^(select|with)\b", cleaned, re.IGNORECASE):
        raise UnsafeSQLError("只允许 SELECT 查询")
    if _BANNED.search(cleaned):
        raise UnsafeSQLError("SQL 含禁用关键字")
    if "limit" not in cleaned.lower():
        cleaned += f" LIMIT {QUERY_ROW_LIMIT}"
    return cleaned


def connect() -> sqlite3.Connection:
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"数据库不存在：{DB_PATH}\n请先运行：python -m db.seed"
        )
    # mode=ro 再上一道保险：即使 guard 被绕过也写不进去
    return sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)


def run_sql(sql: str, params: list | tuple = ()) -> QueryResult:
    import time

    safe_sql = guard(sql)
    t0 = time.perf_counter()
    conn = connect()
    try:
        cur = conn.execute(safe_sql, params)
        columns = [d[0] for d in cur.description] if cur.description else []
        rows = [list(r) for r in cur.fetchall()]
    finally:
        conn.close()
    return QueryResult(columns=columns, rows=rows, sql=safe_sql,
                       elapsed_ms=round((time.perf_counter() - t0) * 1000, 2))


def max_date(table: str = "fact_usage") -> str | None:
    """库里的最大日期，用作"上个月"这类相对时间的锚点。"""
    for name in (table, "fact_traffic"):
        try:
            res = run_sql(f"SELECT MAX(dt) AS m FROM {name}")
            if res.rows and res.rows[0][0]:
                return res.rows[0][0]
        except Exception:
            continue
    return None

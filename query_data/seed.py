"""生成演示数据（可重复执行，结果确定）。

业务域：SaaS 产品增长
    一张事实表 fact_usage，按 日期 × 套餐 × 渠道 × 区域 记录：
        活跃用户数 / 会话数 / 升级订单数 / 收入

为什么用 SQLite：原项目依赖 MySQL，面试演示还得起数据库，成本太高。
SQLite 一个文件、零配置，PyCharm 里点一下就能跑。
"""
from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta

from configs.config import DB_PATH

SCHEMA = """
DROP TABLE IF EXISTS fact_usage;
DROP TABLE IF EXISTS fact_traffic;   -- 兼容旧版本残留
CREATE TABLE fact_usage (
    dt           TEXT    NOT NULL,
    plan         TEXT    NOT NULL,
    channel      TEXT    NOT NULL,
    region       TEXT    NOT NULL,
    active_users INTEGER NOT NULL,
    sessions     INTEGER NOT NULL,
    upgrades     INTEGER NOT NULL,
    revenue      REAL    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_usage_dt ON fact_usage(dt);
CREATE INDEX IF NOT EXISTS idx_usage_plan ON fact_usage(plan);
"""

# 套餐: (日活基数, 人均日收入(元), 升级率)
PLANS = {
    "免费版": (5200, 0.00, 0.0000),
    "专业版": (1800, 3.30, 0.0035),
    "企业版": (460, 48.00, 0.0006),
}
CHANNELS = {"官网": 0.46, "销售": 0.34, "合作伙伴": 0.20}
REGIONS = {"华东": 0.34, "华北": 0.26, "华南": 0.22, "西南": 0.18}

# 月度季节性：春节低、618/双11 前后走高、年底冲量
MONTH_FACTOR = {1: 0.86, 2: 0.78, 3: 0.98, 4: 1.00, 5: 1.04, 6: 1.22,
                7: 0.96, 8: 0.99, 9: 1.08, 10: 1.06, 11: 1.30, 12: 1.18}


def build_rows(start: date, end: date) -> list[tuple]:
    rng = random.Random(2024)  # 固定种子，保证每次生成的数据一致
    rows: list[tuple] = []
    day = start
    while day <= end:
        weekday = day.weekday()
        if weekday >= 5:          # SaaS 周末活跃明显下降
            day_factor = 0.62
        elif weekday == 0:        # 周一回升
            day_factor = 1.08
        else:
            day_factor = 1.0

        for plan, (base, daily_arpu, up_rate) in PLANS.items():
            for channel, ch_w in CHANNELS.items():
                for region, rg_w in REGIONS.items():
                    factor = MONTH_FACTOR[day.month] * day_factor
                    noise = rng.uniform(0.88, 1.12)
                    users = int(base * factor * ch_w * rg_w * noise)
                    sessions = int(users * rng.uniform(2.2, 3.6))
                    upgrades = int(users * up_rate * rng.uniform(0.7, 1.3))
                    revenue = round(users * daily_arpu * rng.uniform(0.92, 1.08), 2)
                    rows.append((day.isoformat(), plan, channel, region,
                                 max(users, 0), sessions, upgrades, revenue))
        day += timedelta(days=1)
    return rows


def main(start: date = date(2024, 1, 1), end: date = date(2024, 12, 31)) -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = build_rows(start, end)
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.executescript(SCHEMA)
        conn.executemany(
            "INSERT INTO fact_usage (dt, plan, channel, region, active_users, "
            "sessions, upgrades, revenue) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        conn.commit()
    finally:
        conn.close()
    print(f"[seed] {DB_PATH}")
    print(f"[seed] 写入 {len(rows)} 行，时间范围 {start} ~ {end}")
    print(f"[seed] 维度：套餐 {list(PLANS)} / 渠道 {list(CHANNELS)} / 区域 {list(REGIONS)}")


if __name__ == "__main__":
    main()

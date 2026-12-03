import unittest
from datetime import date

from query_data.query import UnsafeSQLError, guard
from chains import intent as rule_parser
from chains.timeparse import parse_time
from query_data.compiler import CompileError, compile_query, validate
from query_data.loader import load_catalog
from query_data.models import Filter, SemanticQuery

CATALOG = load_catalog()
ANCHOR = date(2024, 12, 31)


class TestCompiler(unittest.TestCase):
    def test_basic_select(self):
        q = SemanticQuery(metrics=["revenue"], start="2024-06-01", end="2024-06-30",
                          grain="month")
        c = compile_query(q, CATALOG)
        self.assertIn("strftime('%Y-%m', d.dt)", c.sql)
        self.assertIn("SUM(revenue)", c.sql)
        self.assertEqual(c.params, ["2024-06-01", "2024-06-30"])

    def test_filter_and_group(self):
        q = SemanticQuery(metrics=["revenue"], dimensions=["plan"],
                          start="2024-11-01", end="2024-11-30", grain="month",
                          filters=[Filter(dimension="plan", op="eq", value="企业版")])
        c = compile_query(q, CATALOG)
        self.assertIn("GROUP BY 1, 2", c.sql)
        self.assertEqual(c.params[-1], "企业版")

    def test_no_time_group_for_ranking(self):
        q = SemanticQuery(metrics=["revenue"], dimensions=["plan"],
                          start="2024-01-01", end="2024-12-31", time_group=False,
                          order_by=[("revenue", "desc")], limit=3)
        c = compile_query(q, CATALOG)
        self.assertNotIn('"date"', c.sql)
        self.assertIn("ORDER BY", c.sql)
        self.assertIn("LIMIT 3", c.sql)

    def test_unknown_metric_raises(self):
        q = SemanticQuery(metrics=["not_a_metric"], start="2024-01-01", end="2024-01-31")
        with self.assertRaises(CompileError):
            compile_query(q, CATALOG)

    def test_ratio_metric_not_additive(self):
        self.assertFalse(CATALOG.get_metric("arpu").additive)
        self.assertFalse(CATALOG.get_metric("conv_rate").additive)
        self.assertTrue(CATALOG.get_metric("revenue").additive)

    def test_validate_reports_issues(self):
        q = SemanticQuery(metrics=[])
        self.assertIn("没有识别到指标", validate(q, CATALOG))


class TestSQLGuard(unittest.TestCase):
    def test_reject_delete(self):
        with self.assertRaises(UnsafeSQLError):
            guard("DELETE FROM fact_usage")

    def test_reject_multi_statement(self):
        with self.assertRaises(UnsafeSQLError):
            guard("SELECT 1; DROP TABLE fact_usage")

    def test_auto_limit(self):
        self.assertIn("LIMIT", guard("SELECT * FROM fact_usage"))


class TestTimeParse(unittest.TestCase):
    def test_month(self):
        r = parse_time("企业版2024年6月的收入", ANCHOR)
        self.assertEqual((r.start, r.end), ("2024-06-01", "2024-06-30"))
        self.assertEqual(r.grain, "month")

    def test_last_month(self):
        r = parse_time("上个月的收入", ANCHOR)
        self.assertEqual((r.start, r.end), ("2024-11-01", "2024-11-30"))

    def test_recent_n_days(self):
        r = parse_time("近7天的升级订单数", ANCHOR)
        self.assertEqual((r.start, r.end), ("2024-12-25", "2024-12-31"))
        self.assertEqual(r.grain, "day")

    def test_trend_hint_forces_daily(self):
        r = parse_time("近三个月收入趋势", ANCHOR)
        self.assertEqual(r.grain, "day")


class TestRuleParser(unittest.TestCase):
    def test_metric_and_filter(self):
        p = rule_parser.parse("企业版2024年6月的收入", CATALOG, ANCHOR)
        self.assertEqual(p.metrics, ["revenue"])
        self.assertEqual(p.filters[0].value, "企业版")

    def test_top_n(self):
        p = rule_parser.parse("收入前3的套餐", CATALOG, ANCHOR)
        self.assertEqual(p.limit, 3)
        self.assertFalse(p.time_group)

    def test_knowledge_intent(self):
        p = rule_parser.parse("什么是ARPU", CATALOG, ANCHOR)
        self.assertEqual(p.intent, "knowledge")

    def test_chitchat(self):
        p = rule_parser.parse("你好", CATALOG, ANCHOR)
        self.assertEqual(p.intent, "chitchat")

    def test_ratio_metric_alias(self):
        p = rule_parser.parse("合作伙伴的升级转化率", CATALOG, ANCHOR)
        self.assertEqual(p.metrics, ["conv_rate"])
        self.assertEqual(p.filters[0].value, "合作伙伴")


if __name__ == "__main__":
    unittest.main()

import unittest
from unittest.mock import patch

from src import supplement_v24 as s


def record(raw, amount):
    return dict(image_id="x", fields=dict(SELLER="A", ADDRESS="B", TIMESTAMP=raw, TOTAL_COST=amount))


class Supplement(unittest.TestCase):
    def test_date_and_reverse_amount(self):
        gt = {"x": record("Ngày: 12/08/2020 - 12:22","68,000")}
        p = {"C23":{"x":record("12/08/2020",None)}, "C24":{"x":record("Ngày: 12/08/2020-12:22","68000")}}
        changes, totals = s.diagnose(gt,p)
        self.assertEqual([(r["ban_sai"],r["nhom"]) for r in changes],[("C24","a"),("C23","c")])
        self.assertEqual([r["lost"] for r in totals],[1,0])
        self.assertEqual([r["gained"] for r in totals],[0,1])

    def test_distinguish_partial_and_wrong(self):
        self.assertEqual(s.cause("TOTAL_COST",123,"Tổng cộng:",None)[0],"d")
        self.assertEqual(s.cause("TOTAL_COST",123,"Tổng 129",129)[0],"b")
        self.assertEqual(s.cause("TIMESTAMP","2020-08-13","13/88/2020",None)[0],"b")

    def test_excluded_and_zero(self):
        gt = {"x":record(None,"554 000")}
        p = {"C23":{"x":record("12/08/2020",None)}, "C24":{"x":record(None,"5:54 000")}}
        changes, totals = s.diagnose(gt,p)
        self.assertEqual(totals[0]["eligible"],0)
        self.assertEqual(len(changes),1)
        self.assertEqual(changes[0]["gt_value"],0)
        self.assertIn("000",changes[0]["ly_do"])

    def test_e4_preserves_types(self):
        before = dict(SELLER="Hoà", ADDRESS="A ,B", TIMESTAMP="2020-08-12", TOTAL_COST=123,
                      status="unreadable_seller",condition="ro")
        with patch.object(s.eval_e4,"labels",return_value={"x":before}):
            from unittest.mock import Mock
            old,new=s.labels(Mock(),"e4")
        self.assertEqual(new["x"],dict(before,SELLER="Hòa",ADDRESS="A,B"))
        self.assertEqual(old["x"]["SELLER"],"Hoà")

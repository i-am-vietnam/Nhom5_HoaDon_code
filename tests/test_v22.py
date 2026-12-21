from datetime import date
import unittest

from src.config import FIELDS
from src.v22_rules import DAY, MONEY, combine, choose
from src.v22_val import evaluate_rule, flag_stats
from src.phan_tich_c21 import analyze

TODAY = date(2026, 12, 21)


def record(day=None, cash=None, method="C21"):
    fields = dict.fromkeys(FIELDS)
    fields.update(TIMESTAMP=day, TOTAL_COST=cash)
    return dict(image_id="id", fields=fields, method=method, boxes=[], latency_ms=None, error=None)


class RulesTest(unittest.TestCase):
    def test_priority(self):
        self.assertIsNone(choose("R0", MONEY, None, 1, 1))
        self.assertIsNone(choose("R1", MONEY, None, None, 2))
        self.assertEqual(choose("R2", MONEY, None, None, 2), 2)
        self.assertEqual(choose("R3", MONEY, 1, 2, 2), 2)
        self.assertEqual(choose("R3", MONEY, 1, 2, 3), 1)
        self.assertEqual(choose("R3", MONEY, None, 0, 3), 0)
        self.assertEqual(choose("R4", DAY, "y", "x", "y"), "x")
        self.assertIsNone(choose("R4", DAY, None, None, "y"))
        self.assertEqual(choose("R4", MONEY, 1, 3, 3), 3)

    def test_raw_and_flags(self):
        data = {"C21": record("20/12/2026", "2.000"), "A": record("22/12/2026", "900"), "B": record(None, "900")}
        raw = data["C21"]["fields"].copy()
        out = combine(data, "R4", TODAY)
        self.assertEqual(out["raw"], raw)
        self.assertEqual(data["C21"]["fields"], raw)
        self.assertEqual(set(out["flags"]), {"ngay_tuong_lai", "ngay_lech", "tien_qua_nho", "tien_lech"})
        data["C21"] = record("31/02/2026")
        flags = combine(data, "R0", TODAY)["flags"]
        self.assertTrue({"ngay_khong_hop_le", "thieu_ngay", "thieu_tien"} <= set(flags))
        data["C21"] = record("21/12/2026", "1.000")
        flags = combine(data, "R0", TODAY)["flags"]
        self.assertNotIn("ngay_tuong_lai", flags)
        self.assertNotIn("tien_qua_nho", flags)

    def test_equal_weights_and_deduplication(self):
        gt = record("20/12/2026", "2.000")
        correct = dict.fromkeys(("A", "B", "C21"), gt)
        wrong = {**correct, "C21": record("21/12/2026", "300")}
        datasets = {"val": ({"a": gt, "b": gt}, {"a": correct, "b": correct}),
                    "val_moi": ({"c": gt}, {"c": wrong})}
        row, cases = evaluate_rule("R0", datasets, TODAY)
        self.assertEqual(row["score"], 50)
        combined = list(flag_stats(cases, "R0", TODAY))[-1]
        self.assertEqual(combined["flagged_images"], 1)
        self.assertEqual(combined["flagged_fields"], 2)
        self.assertEqual(combined["tp"], 2)
        self.assertEqual(combined["recall_pct"], 100)

    def test_exact_and_soft(self):
        gt = record("Ngày 20/12/2026", "Tổng 2.000")
        pred = record("20/12/2026", "2000")
        pred["fields"]["SELLER"] = "abc abc abc abc"
        rows = analyze("C21", {"id": gt}, {"id": pred})
        self.assertEqual([r["dung_gia_tri_sai_chuoi"] for r in rows], [None, None, 1, 1])
        self.assertEqual(rows[0]["anh_lap"], 1)

"""10.12. Các ca số học tổng hợp, không nạp mô hình."""
import unittest
from unittest.mock import patch

from src.prf_levels import (E4, MC, MODELS, SIZES, TEACHER, count, joint, raw_scores,
                            score, values, VALUE)


def row(k, stamp="02/03/2024 10:30", cost="Tổng: 145,000", name="Quán", address="X"):
    return dict(image_id=k, fields=dict(SELLER=name, ADDRESS=address, TIMESTAMP=stamp, TOTAL_COST=cost),
                error=None, latency_ms=10)


class Levels(unittest.TestCase):
    def test_confusion(self):
        s = count([(0, 0), (1, 2), (2, None), (None, 4), (None, None)])
        self.assertEqual([s[k] for k in ("tp", "fp", "fn", "blank", "extra")], [1, 2, 2, 1, 1])
        self.assertAlmostEqual(s["f1"], 1/3)

    def test_soft_inclusive_for_cost(self):
        a = raw_scores({"i": row("i", cost="1234567890")}, {"i": row("i", cost="1234567891")})
        self.assertEqual((a[3]["f1"], a[3]["soft_match"], a[3]["cer"]), (0, 1, .1))
        self.assertEqual(a[-1]["macro_f1"], .75)
        self.assertEqual(a[-1]["receipt_accuracy"], 0)

    def test_macro_micro_and_missing(self):
        a = {"1": row("1"), "2": row("2", address=None)}
        b = {"1": row("1", address="Y"), "2": row("2", address=None)}
        s = raw_scores(a, b)[-1]
        self.assertEqual(s["macro_f1"], .75)
        self.assertAlmostEqual(s["micro_f1"], 6/7)
        self.assertEqual(s["eligible_receipts"], 1)

    def test_time_excluded_and_fusion(self):
        gt = {"i": row("i")}
        raw = row("i", "02.03.24 11:30", "145000")
        pred = {m: {"i": raw} for m in MODELS[:-1]}
        fused = {"i": dict(raw=raw["fields"], date="2024-03-01", total_cost_vnd=145000)}
        with patch.dict(SIZES, {MC: 1}):
            one, two, bills = score(MC, gt, pred, fused)
        self.assertEqual(one[4]["macro_f1"], .5)
        self.assertEqual(two[5]["macro_f1"], 1)
        self.assertEqual(two[5]["time_f1"], 0)
        self.assertEqual(two[-1]["macro_f1"], .75)
        self.assertEqual((bills[-1]["day_money_pct"], bills[-1]["ms"]), (0, 30))
        self.assertEqual((bills[0]["cap1_pct"], bills[0]["cap2_pct"]), (0, 100))
        self.assertEqual(bills[-1]["cap1_pct"], bills[-2]["cap1_pct"])

    def test_reference_sets(self):
        r = row("i", "12 tháng 01 năm 2022")
        self.assertEqual(values(r, TEACHER)["date"], "2022-01-12")
        self.assertIsNone(values(r, MC)["date"])
        gt = {"i": row("i", "2022-01-12", 145000)}
        pred = {m: {"i": r} for m in MODELS[:-1]}
        fused = {"i": dict(raw=r["fields"], date=None, total_cost_vnd=145000)}
        with patch.dict(SIZES, {E4: 1}):
            one, two, bills = score(E4, gt, pred, fused)
        self.assertFalse(one)
        self.assertEqual({r["field"] for r in two}, {"date", "time", "total_cost_vnd"})
        self.assertNotIn("f1", two[2])
        self.assertNotIn("cap1_pct", bills[0])
        self.assertEqual(two[1]["f1"], 1)

    def test_only_complete_labels(self):
        gt = {"i": values(row("i"), MC), "j": values(row("j", stamp=None), MC)}
        pred = {k: gt["i"] for k in gt}
        self.assertEqual(joint(gt, pred, VALUE)["gt_fields"], 1)
        self.assertEqual(joint(gt, pred, VALUE)["precision"], .5)

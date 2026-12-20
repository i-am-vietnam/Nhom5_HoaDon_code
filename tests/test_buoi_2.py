import unittest

from src.config import FIELDS
from src.donut_v11 import bounds, configs, rank, repeated
from src.eval_e4 import details, summary
from src.vi_du_bo_cham import alignment


class ReportTests(unittest.TestCase):
    def test_grid(self):
        grid = list(configs(("none", "yolo"), (1., 1.2)))
        self.assertEqual(len({tuple(row.values()) for row in grid}), 24)
        self.assertTrue(all(r["repetition_penalty"] == 1 for r in grid[:12]))
        rows = [dict(macro_f1=f, cer=c, latency_mean_ms=t)
                for f, c, t in ((.5, .1, 2), (.6, .2, 2), (.6, .1, 4), (.6, .1, 3))]
        self.assertEqual(min(rows, key=rank), rows[-1])

    def test_crop(self):
        self.assertEqual(bounds([], 100, 80), (0, 0, 100, 80))
        self.assertEqual(bounds([(2, 10, 25, 30), (40, 40, 77, 60)], 80, 80), (0, 6, 80, 64))

    def test_repeat(self):
        self.assertTrue(repeated("tổng tiền tiền tiền tiền"))
        self.assertFalse(repeated("tiền hàng "*8))
        self.assertFalse(repeated("tiền tiền tiền"))

    def test_alignment(self):
        self.assertEqual(list(alignment("á", "a")), [("á", "a", "T")])
        self.assertEqual(list(alignment("a", "ab")), [("a", "a", "="), ("∅", "b", "C")])
        self.assertEqual(list(alignment("a", "")), [("a", "∅", "X")])

    def test_e4_masks_and_privacy(self):
        key = "hd3_ro.jpg"
        gt = dict(SELLER="ẩn", ADDRESS="A 12345678", TIMESTAMP="2026-11-19", TOTAL_COST=20000,
                  status="unreadable_seller", condition="ro")
        pred = dict(image_id=key, method="A", error=None,
                    fields=dict(zip(FIELDS, [None, "a  12345679", "19/11/2026", "20.000đ"])))
        rows = list(details("A", {key: gt}, {key: pred}))
        self.assertNotIn("12345679", str(rows))
        out = summary(rows)
        self.assertEqual(out["SELLER_excluded"], 1)
        self.assertIsNone(out["SELLER_cer"])
        self.assertEqual(out["ADDRESS_cer"], .1)
        for metric in ("ADDRESS_soft_pct", "TIMESTAMP_pct", "TOTAL_COST_pct"):
            self.assertEqual(out[metric], 100)

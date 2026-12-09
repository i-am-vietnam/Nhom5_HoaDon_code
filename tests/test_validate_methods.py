"""Hồi quy lọc confidence và chọn ngưỡng theo lớp trên val."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.config import FIELDS
from src.validate_methods import MARGINS, sweep


def box(label, bbox, text, conf):
    return {"label": label, "bbox": bbox, "text": text, "conf": conf}


class ValidationSweepTest(unittest.TestCase):
    def test_extra_cost_line_triggers_per_class_thresholds(self):
        seller = box("SELLER", [0, 0, 10, 10], "Cửa hàng", .20)
        correct = box("TOTAL_COST", [0, 20, 10, 30], "Tổng 50.000đ", .90)
        extra = box("TOTAL_COST", [0, 40, 10, 50], "Tiền khách 100.000đ", .35)
        fields = dict.fromkeys(FIELDS)
        fields.update(SELLER=seller["text"], TOTAL_COST=correct["text"])
        gt = {"one.jpg": {"fields": fields, "boxes": [seller, correct]}}
        caches = {margin: {"one.jpg": ([seller, correct, extra], 10, None)} for margin in MARGINS}
        with TemporaryDirectory() as directory:
            output = Path(directory)
            rows, global_best, class_best, baseline, diagnostics = sweep(output, gt, caches)
            self.assertEqual(len(rows), 15)
            self.assertEqual(diagnostics["thua"], 1)
            self.assertEqual(diagnostics["fp_boxes"], 1)
            self.assertIn(extra["text"], baseline["one.jpg"]["fields"]["TOTAL_COST"])
            self.assertGreater(class_best["macro_f1"], global_best["macro_f1"])
            self.assertLess(class_best["conf_SELLER"], class_best["conf_TOTAL_COST"])
            self.assertNotIn("latency_mean_ms", (output / "per_class_m2/B_val_summary.csv").read_text(encoding="utf-8-sig"))

    def test_no_cost_insertion_only_sweeps_global_thresholds(self):
        fields = dict.fromkeys(FIELDS)
        fields["TOTAL_COST"] = "Tổng 50.000đ"
        gt = {"one.jpg": {"fields": fields, "boxes": [box("TOTAL_COST", [0, 0, 10, 10], fields["TOTAL_COST"], .9)]}}
        caches = {margin: {"one.jpg": ([], 10, None)} for margin in MARGINS}
        with TemporaryDirectory() as directory:
            rows, _, class_best, _, diagnostics = sweep(Path(directory), gt, caches)
        self.assertEqual(len(rows), 12)
        self.assertIsNone(class_best)
        self.assertEqual(diagnostics["thieu"], 1)

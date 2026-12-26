from pathlib import Path
import unittest
from unittest.mock import patch

from PIL import Image

from src import demo


class DemoTest(unittest.TestCase):
    def test_new_r3(self):
        def predict(method, path, generation):
            fields = dict.fromkeys(demo.FIELDS)
            fields.update(TIMESTAMP="01/01/2025", TOTAL_COST="2.000" if method == "C21" else "3.000")
            return fields, [], None, 12
        with patch.object(demo, "prepare", return_value=Path("x.jpg")), \
             patch.object(demo, "read_photo", return_value=Image.new("RGB", (400, 500))):
            for view in demo.VIEWS:
                panel, rows = demo.process(Path("x.jpg"), predict, {}, view)
                self.assertEqual(tuple(rows), demo.VIEWS[view])
                self.assertGreater(panel.height, 0)
                if "v2.2" in rows:
                    self.assertEqual(rows["v2.2"]["raw"]["TOTAL_COST"], "2.000")
                    self.assertEqual(rows["v2.2"]["total_cost_vnd"], 3000)
                    self.assertIn("tien_lech", rows["v2.2"]["flags"])

    def test_labeled_does_not_recompute(self):
        gt = {"x": dict(image_id="x", fields=dict.fromkeys(demo.FIELDS))}
        saved = dict(image_id="x", raw=gt["x"]["fields"], flags=["thieu_tien"], date=None,
                     time=None, total_cost_vnd=5000)
        with patch.object(demo, "read_photo", return_value=Image.new("RGB", (200, 500))), \
             patch.object(demo, "combine", side_effect=AssertionError):
            _, rows = demo.labeled(Path("."), "x", (gt, {"v2.2": {"x": saved}}))
        self.assertEqual(rows["v2.2"]["total_cost_vnd"], 5000)
        self.assertEqual(rows["v2.2"]["flags"], ["thieu_tien"])


class DemoV25Test(unittest.TestCase):
    def test_new_v25_vote(self):
        def predict(method, path, generation):
            fields = dict.fromkeys(demo.FIELDS)
            fields.update(SELLER="Cửa hàng X" if method == "C25" else "sai",
                          TIMESTAMP="24/12/2025-10:15" if method == "C25" else "24/12/2025",
                          TOTAL_COST="2.000" if method == "C25" else "3.000")
            return fields, [], None, 10
        self.assertEqual(demo.required("v2.5"), ["A", "B", "C25"])
        with patch.object(demo, "prepare", return_value=Path("x.jpg")), \
             patch.object(demo, "read_photo", return_value=Image.new("RGB", (400, 500))):
            panel, rows = demo.process(Path("x.jpg"), predict, {}, "final")
        self.assertEqual(tuple(rows), demo.VIEWS["final"])
        final = rows["v2.5"]
        self.assertEqual(final["raw"]["SELLER"], "Cửa hàng X")
        self.assertEqual(final["total_cost_vnd"], 3000)
        self.assertEqual(final["date"], "2025-12-24")
        self.assertIn("tien_lech", final["flags"])
        self.assertEqual(rows["C25"]["date"], "2025-12-24")
        self.assertGreater(panel.width, 0)

    def test_labeled_v25_uses_saved_export(self):
        gt = {"x": dict(image_id="x", fields=dict.fromkeys(demo.FIELDS))}
        saved = dict(image_id="x", raw=gt["x"]["fields"], flags=["ngay_lech"], date="2025-01-02",
                     time=None, total_cost_vnd=7000)
        with patch.object(demo, "read_photo", return_value=Image.new("RGB", (200, 500))), \
             patch.object(demo, "r3_v25", side_effect=AssertionError):
            _, rows = demo.labeled(Path("."), "x", (gt, {"v2.5": {"x": saved}}))
        self.assertEqual(rows["v2.5"]["total_cost_vnd"], 7000)
        self.assertEqual(rows["v2.5"]["flags"], ["ngay_lech"])

    def test_value_match_uses_vote_not_raw_text(self):
        fields = dict.fromkeys(demo.FIELDS)
        gt = {"x": dict(image_id="x", fields=dict(fields, TIMESTAMP="24/12/2025-10:15", TOTAL_COST="Tổng 129.100"))}
        raw = dict(fields, TIMESTAMP="24/12/2025", TOTAL_COST="Tổng 129.000")
        saved = dict(image_id="x", raw=raw, flags=["tien_lech"], date="2025-12-24", time=None, total_cost_vnd=129100)
        donut = dict(image_id="x", method="C25", fields=raw, boxes=[], latency_ms=1, error=None)
        with patch.object(demo, "read_photo", return_value=Image.new("RGB", (200, 500))):
            _, rows = demo.labeled(Path("."), "x", (gt, {"C25": {"x": donut}, "v2.5": {"x": saved}}))
        self.assertEqual(rows["v2.5"]["value_match"], dict(date=True, total_cost_vnd=True))
        self.assertEqual(rows["C25"]["value_match"], dict(date=True, total_cost_vnd=False))
        self.assertFalse(rows["v2.5"]["scores"]["TOTAL_COST"]["match"])
        self.assertEqual(rows["v2.5"]["raw"]["TOTAL_COST"], "Tổng 129.000")

    def test_failed_method_still_renders(self):
        def predict(method, path, generation):
            if method == "B":
                raise RuntimeError("CUDA out of memory")
            return dict.fromkeys(demo.FIELDS), [], None, 10
        with patch.object(demo, "prepare", side_effect=lambda path, *_: path), \
             patch.object(demo.traceback, "print_exc"):
            for photo in (Image.new("RGB", (400, 500)), None):
                with patch.object(demo, "read_photo", return_value=photo, side_effect=None if photo else OSError):
                    panel, rows = demo.process(Path("x.jpg"), predict, {}, "v2.5")
                self.assertIn("error", rows["v2.5"]["flags"])
                self.assertIn("thieu_tien", rows["v2.5"]["flags"])
                self.assertGreater(panel.height, 0)

    def test_every_flag_has_vietnamese_text(self):
        from src.v22_rules import FLAGS
        self.assertLessEqual(FLAGS.keys(), demo.FLAG_TEXT.keys())

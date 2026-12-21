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

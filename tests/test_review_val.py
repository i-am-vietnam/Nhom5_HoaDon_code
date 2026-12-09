"""Hồi quy vòng 2 A và lưới lề B từ hộp đã lưu."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from src.config import FIELDS
from src.evaluate import evaluate
from src.method_b_yolo_vietocr import crop_boxes
from src.review_val import HORIZONTAL, VERTICAL, compare_a, seller_dictionary, summarize_grid
from src.rules_a import assign_fields, trim_timestamp


def line(text, x, y):
    return {"text": text, "polygon": [(x, y), (x + 40, y), (x + 40, y + 6), (x, y + 6)], "score": .9}


def truth(**values):
    return {"fields": {**dict.fromkeys(FIELDS), **values}, "boxes": []}


class ReviewValTest(unittest.TestCase):
    def test_seller_dict_frequency_folded_and_fuzzy_reuse_of_raw_line(self):
        gt = {str(i): truth(SELLER=name) for i, name in enumerate(["MÌNI MART", "mini mart", "Mini Mart", "Mini Shop"])}
        names = seller_dictionary(gt)
        self.assertEqual(names, {"mini mart": 3})
        fields, _ = assign_fields([line("QNH 7", 5, 12), line("MINI MARX", 5, 20),
                                   line("Số 7 đường A", 5, 26), line("Khu 1", 5, 33)], (100, 150),
                                  profile={"seller_dictionary": names})
        self.assertEqual(fields["SELLER"], "MINI MARX")
        self.assertEqual(fields["ADDRESS"], "QNH 7 Số 7 đường A Khu 1")

    def test_fallback_skips_address_and_time_trim_keeps_raw_accents(self):
        fields, _ = assign_fields([line("VM+ Khu 1", 5, 8), line("Cửa hàng", 5, 15),
                                   line("S6 GD: ABC Ngày: 15/08/2020 10h30", 5, 70)], (100, 150),
                                  profile={"seller_dictionary": {}})
        self.assertEqual(fields["SELLER"], "Cửa hàng")
        self.assertEqual(fields["TIMESTAMP"], "Ngày: 15/08/2020 10h30")
        self.assertEqual(trim_timestamp("S6 GD: Thời gian: 10h30"), "Thời gian: 10h30")

    def test_relative_horizontal_crop_and_vertical_crop_clip_to_image(self):
        image = Image.new("RGB", (50, 40))
        boxes, crops = crop_boxes(image, [([2., 3., 30., 13.], 0, .75)], .5,
                                 vertical_margin=2, scale_horizontal=True)
        self.assertEqual(crops[0].size, (35, 14))
        self.assertEqual(boxes[0]["bbox"], [2., 3., 30., 13.])

    def test_grid_has_16_configs_and_confidence_removes_extra_line(self):
        good = {"label": "SELLER", "bbox": [0, 0, 10, 10], "text": "Tiệm", "conf": .9}
        bad = {"label": "SELLER", "bbox": [0, 20, 10, 30], "text": "Dư", "conf": .32}
        gt = {"a.jpg": truth(SELLER="Tiệm")}
        grid = {(name, vertical): {"a.jpg": ([good, bad], 10., None)}
                for name, _, _ in HORIZONTAL for vertical in VERTICAL}
        with TemporaryDirectory() as folder:
            rows, best = summarize_grid(gt, grid, Path(folder))
        self.assertEqual(len(rows), 16)
        self.assertEqual(best["conf"], .40)
        self.assertEqual(best["cer"], 0.)

    def test_comparison_includes_accentless_cer_per_field(self):
        gt = {"a.jpg": truth(SELLER="Tiệm")}
        scores = []
        for text in ("abc", "Tiem", "Tiệm"):
            pred = dict(truth(SELLER=text), method="A", error=None, latency_ms=0.)
            scores.append(evaluate(gt, {"a.jpg": pred}))
        rows = {(row["field"], row["metric"]): row for row in compare_a(scores)}
        self.assertEqual(rows["SELLER", "cer_without_diacritics"]["round1"], 0.)
        self.assertGreater(rows["SELLER", "cer"]["round1"], 0.)

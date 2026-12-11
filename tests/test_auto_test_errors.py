import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from openpyxl import load_workbook
from PIL import Image

from src.auto_test_errors import HEADERS, collect_errors, combine_reviews, make_workbook, previous_reviews, sample_high_confidence
from src.config import FIELDS


class AutoTestErrors(unittest.TestCase):
    def test_revised_b_field_excludes_oracle_and_lowers_confidence(self):
        fields = dict.fromkeys(FIELDS)
        truth = {"fields": {**fields, "TOTAL_COST": "1000"}}
        pred = {"fields": {**fields, "TOTAL_COST": "8000"}, "boxes": [], "latency_ms": None, "error": None}
        gt = {"receipt.jpg": truth}
        predictions = {method: {"receipt.jpg": pred} for method in ("A", "B", "C")}
        oracle = {"receipt.jpg": {"fields": truth["fields"]}}
        with patch("src.auto_test_errors.classify", return_value=("DOC_SAI_KY_TU", "CAO", "Dòng sai.")) as classify:
            rows = collect_errors(gt, predictions, oracle, {}, {("receipt.jpg", "TOTAL_COST")})
        self.assertIsNone(classify.call_args_list[1].kwargs["oracle"])
        self.assertEqual(rows[1]["do_tin_cay"], "THAP")
        self.assertIn("E2 loại cặp này", rows[1]["ly_do"])

    def test_merge_carries_candidate_review_into_original(self):
        key = ("receipt.jpg", "B", "SELLER")
        merged = combine_reviews({key: (None, "Đã xem")}, {key: ("SAI_LOP", None)})
        self.assertEqual(merged[key], ("SAI_LOP", "Đã xem"))
        with self.assertRaisesRegex(ValueError, "mâu thuẫn"):
            combine_reviews(merged, {key: ("KHAC", None)})

    def test_sample_is_repeatable_and_stratified(self):
        keys = [(f"{index}.jpg", method, "SELLER") for index in range(10) for method in ("A", "B", "C")]
        confidence = dict.fromkeys(keys, "CAO")
        confidence[keys[-1]] = "THAP"
        sample = sample_high_confidence(keys, confidence)
        self.assertEqual(sample, sample_high_confidence(reversed(keys), confidence))
        for method in ("A", "B", "C"):
            self.assertEqual(sum(key[1] == method for key in sample), 2)
        self.assertNotIn(keys[-1], sample)

    def test_only_review_rows_embed_images_and_review_can_be_recovered(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            Image.new("RGB", (150, 100), "white").save(root / "receipt.jpg")
            gt = {"receipt.jpg": {"boxes": [{"label": "SELLER", "bbox": [40, 20, 100, 60]}]}}
            pred = {"B": {"receipt.jpg": {"boxes": [{"label": "SELLER", "bbox": [41, 21, 99, 59]}]}}}
            base = dict.fromkeys(HEADERS)
            base.update(image_id="receipt.jpg", truong="SELLER", loai_loi_goi_y="DOC_SAI_KY_TU")
            rows = [dict(base, phuong_phap="A", do_tin_cay="CAO"),
                    dict(base, phuong_phap="B", do_tin_cay="THAP", loai_loi="CAT_MAT_CHU", ghi_chu="Đã xem")]
            book, count = make_workbook(rows, gt, pred, root)
            stream = BytesIO()
            book.save(stream)
            content = stream.getvalue()
            restored = load_workbook(BytesIO(content))
            self.assertEqual(restored.sheetnames, ["huong_dan", "can_duyet", "tat_ca"])
            self.assertEqual(count, 1)
            self.assertEqual(restored["tat_ca"].max_row, 3)
            self.assertEqual(len(restored["tat_ca"]._images), 0)
            images = restored["can_duyet"]._images
            self.assertEqual(len(images), 2)
            self.assertEqual(max(images[0].width, images[0].height), 600)
            self.assertEqual(previous_reviews(content)[("receipt.jpg", "B", "SELLER")],
                             ("CAT_MAT_CHU", "Đã xem"))

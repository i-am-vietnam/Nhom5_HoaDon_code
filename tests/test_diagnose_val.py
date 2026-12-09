"""Hồi quy luật A vòng 1 và các phép chẩn đoán B."""

import unittest
from unittest.mock import Mock

import numpy as np

from src.diagnose_val import order_only, train_profile
from src.method_b_yolo_vietocr import recognize_regions
from src.rules_a import assign_fields


def line(text, x, y, width=28):
    return {"text": text, "score": .9, "polygon": [(x, y), (x + width, y), (x + width, y + 6), (x, y + 6)]}


class DiagnoseTest(unittest.TestCase):
    def test_a_keeps_raw_lines_and_uses_spatial_total_and_timestamp(self):
        lines = [line("Tiệm Đỏ", 5, 8), line("CỬA HÀNG PHỤ", 5, 16),
                 line("Địa chỉ: 12 đường A", 5, 24), line("Khu 2", 5, 32),
                 line("ĐT: 0901234567", 5, 40), line("Hóa đơn", 5, 46),
                 line("Ngày bán:", 5, 60), line("15/01/2026", 45, 60), line("Ngày", 5, 90),
                 line("10h35", 5, 70), line("TỔNG TIỀN", 5, 140), line("150.000đ", 45, 140),
                 line("90.000đ", 45, 149), line("Tiền mặt 200.000đ", 5, 156)]
        fields, _ = assign_fields(lines, (100, 200))
        self.assertEqual(fields["SELLER"], "Tiệm Đỏ")
        self.assertEqual(fields["ADDRESS"], "Địa chỉ: 12 đường A Khu 2")
        self.assertEqual(fields["TIMESTAMP"], "Ngày bán: 15/01/2026 10h35")
        self.assertEqual(fields["TOTAL_COST"], "TỔNG TIỀN 150.000đ")

    def test_a_takes_immediately_following_amount_if_no_right_line(self):
        fields, _ = assign_fields([line("Töng cộng", 5, 100), line("95.000đ", 44, 110),
                                   line("200.000đ", 44, 140)], (100, 200))
        self.assertEqual(fields["TOTAL_COST"], "Töng cộng 95.000đ")

    def test_train_stats_take_negative_terms_from_unlabeled_ocr_lines(self):
        gt = {"a": {"boxes": [{"bbox": [0, 0, 28, 6], "label": "TOTAL_COST", "text": "Tổng tiền 250.000đ"}]}}
        cache = {"a": {"lines": [line("Tổng tiền 250.000đ", 0, 0), line("Khách trả lại 300.000đ", 0, 30)]}}
        profile, tables = train_profile(gt, cache)
        self.assertIn("khach tra lai", profile["exclude"])
        self.assertNotIn("tong tien #d", tables["OCR_NGOAI_TOTAL_COST"])

    def test_order_only_uses_same_characters_with_multiplicity(self):
        self.assertTrue(order_only("Tổng 50.000", "50.000 Tổng"))
        self.assertFalse(order_only("Tổng 50.000", "500.000 Tổng"))

    def test_b_converts_bgr_to_rgb_before_vietocr_and_observer(self):
        image = np.full((10, 10, 3), (20, 100, 210), dtype=np.uint8)
        reader = Mock()
        reader.predict_batch.return_value = ["đã đọc"]
        seen = Mock()
        recognize_regions(image, reader, [([0, 0, 7, 7], 0, .9)], 3, observe=seen)
        boxes, crops = seen.call_args.args
        self.assertEqual(crops[0].getpixel((0, 0)), (210, 100, 20))
        self.assertEqual(boxes[0]["text"], "đã đọc")

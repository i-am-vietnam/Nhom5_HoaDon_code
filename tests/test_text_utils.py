"""Kiểm tra thứ tự đọc Q2 với hình học mô phỏng ba ví dụ leader duyệt."""

import math
import unittest

from src.text_utils import join_lines, quad_angle, vertical_overlap


class JoinLinesTest(unittest.TestCase):
    def test_crgek_deterministic(self):
        items = [
            {"text": "12.16", "bbox": [90, 27, 105, 39]},
            {"text": "Giờ ra:", "bbox": [65, 35, 79, 47]},
            {"text": "06.04.2019", "bbox": [76, 9, 94, 22]},
            {"text": "Ngày:", "bbox": [58, 14, 65, 27]},
            {"text": "Giờ vào:", "bbox": [24, 36, 38, 49]},
            {"text": "12.16", "bbox": [43, 36, 53, 47]},
        ]
        actual = join_lines(items)
        self.assertTrue(actual)
        self.assertEqual(join_lines(items), actual)

    def test_blbqm(self):
        items = [
            {"text": "63,000", "bbox": [50, 20, 60, 30]},
            {"text": "Tổng cộng :", "bbox": [5, 22, 25, 34]},
        ]
        self.assertEqual(join_lines(items), "Tổng cộng : 63,000")

    def test_aqosh(self):
        items = [
            {"text": "7.800", "polygon": [[40, 13], [50, 13], [50, 24], [40, 24]]},
            {"text": "HỒNG TIẾN PHẢI T.TOÁN", "polygon": [[2, 18], [30, 18], [30, 36], [2, 36]]},
        ]
        self.assertEqual(join_lines(items), "HỒNG TIẾN PHẢI T.TOÁN 7.800")

    def test_half_of_shorter_box(self):
        self.assertEqual(vertical_overlap(0, 20, 15, 25), 0.5)
        self.assertEqual(vertical_overlap(0, 10, 11, 21), 0)
        self.assertIsNone(join_lines([]))

    def test_optional_quads_align_centers(self):
        items = [
            {"text": "trái", "bbox": [10, 46, 20, 60]},
            {"text": "phải", "bbox": [70, 22, 80, 36]},
        ]
        quads = [
            [[20, 46], [20, 56], [10, 60], [10, 50]],
            [[80, 22], [80, 32], [70, 36], [70, 26]],
        ]
        self.assertEqual(join_lines(items), "phải trái")
        self.assertEqual(join_lines(items, quad=quads, image_center=(50, 50)), "trái phải")
        self.assertEqual(join_lines(items, quad=[None, None]), "phải trái")

    def test_quad_angle_uses_top_edge_and_normalizes(self):
        box = [(0, 0), (40, 10), (38, 18), (-2, 8)]
        self.assertAlmostEqual(quad_angle([box[2], box[0], box[3], box[1]]), math.atan2(10, 40))
        upright = [(0, 0), (8, -2), (18, 38), (10, 40)]
        self.assertAlmostEqual(quad_angle(upright), -math.atan2(10, 40))

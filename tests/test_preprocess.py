"""Hồi quy đo phần nhãn bị cắt và chọn cấu hình trên train."""

import unittest

import cv2
import numpy as np

from src.preprocess import area_in_frame, choose_config, expand_quad, select_warp


class CropSafetyTest(unittest.TestCase):
    def test_concave_polygon_area(self):
        polygon = [(-0.5, -0.5), (3.5, -0.5), (3.5, 0.5),
                   (0.5, 0.5), (0.5, 3.5), (-0.5, 3.5)]
        self.assertAlmostEqual(area_in_frame(polygon, (2, 4)), 5 / 7)

    def test_ink_rejection_keeps_orientation_matrix(self):
        base = {"status": "no_paper", "matrix": [[0, -1, 49], [1, 0, 0], [0, 0, 1]]}
        option = {"status": "warped", "method": "hsv_polygon", "ink_outside": 0.1}
        self.assertIs(select_warp(base, option, 10), option)
        rejected = select_warp(base, option, 5)
        self.assertEqual(rejected["status"], "ink_outside")
        self.assertEqual(rejected["matrix"], base["matrix"])

    def test_margin_stays_in_frame(self):
        paper = np.float32([[1, 10], [97, 20], [98, 90], [1, 95]])
        expanded = expand_quad(paper, 6, (100, 100))
        self.assertTrue(np.all((expanded >= 0) & (expanded <= 99)))
        self.assertGreater(cv2.contourArea(expanded), cv2.contourArea(paper))
        self.assertTrue(all(cv2.pointPolygonTest(expanded, tuple(point), False) >= 0 for point in paper))

    def test_config_selection_and_fallback(self):
        grid = {(2, 0): [20, 1, 1], (2, 2): [25, 1, 1], (5, 0): [30, 2, 0]}
        self.assertEqual(choose_config(grid, 200), ((2, 2), True))
        self.assertEqual(choose_config(grid, 100), ((5, 0), False))

import unittest

from src.phan_loai_loi_khop import GROUPS, classify, geometry


class ErrorGroups(unittest.TestCase):
    def test_priority(self):
        cases = [("A B", "B A"), ("A - (B).", "AB"), ("Tổng:", "tông"),
                 ("Ngày: 10", "10"), ("đô", "do"), ("X", None)]
        for group, (a, b) in zip(GROUPS, cases, strict=True):
            self.assertEqual(classify(a, b), group)
        self.assertEqual(classify("A A B", "A B"), GROUPS[3])
        self.assertEqual(classify("ma", "mă"), GROUPS[4])
        self.assertIsNone(classify(None, "x"))
        self.assertIsNone(classify("x", "x"))

    def test_polygon(self):
        boxes = [dict(text="L", polygon=[(0, 5), (2, 5), (2, 15), (0, 15)]),
                 dict(text="R", polygon=[(4, 0), (6, 0), (6, 10), (4, 10)])]
        self.assertEqual(geometry(boxes, "R L", "L R"), (.5, "GT theo y"))
        self.assertEqual(geometry(boxes, "L R", "R L"), (.5, "Pred theo y"))
        self.assertEqual(geometry(boxes, "R X", "X R")[1], "Chuỗi khác văn bản hộp")

import unittest
from collections import Counter
from io import BytesIO

from openpyxl import load_workbook

from src.config import FIELDS
from src.export_gt_v2 import METHODS, PEOPLE, build, select_rows
from src.gt_v2_rules import normalize, statistics


class Rules(unittest.TestCase):
    def test_conventions(self):
        pairs = [(None, None), ("A . B , C :12 ;Đ )", "A. B, C: 12; Đ)"),
                 ("Tổng cộng :   68,000 -68.000", "Tổng cộng: 68,000 -68.000"),
                 ("Ngày:12/08- 12:30:59", "Ngày: 12/08- 12:30:59"),
                 ("A-B A - B a- B 1 -2", "A-B A - B a- B 1 -2"),
                 ("Hoà KHOẺ Thuỷ quý QUÝ hoàng", "Hòa KHỎE Thủy quý QUÝ hoàng"),
                 ("Tang Dư án doc 690", "Tang Dư án doc 690")]
        for raw, expected in pairs:
            self.assertEqual(normalize(raw), expected)
            self.assertEqual(normalize(expected), expected)

    def test_overlap(self):
        row = dict.fromkeys(FIELDS)
        row["ADDRESS"] = "Hoà :A"
        self.assertEqual(statistics({"x": {"fields": row}}), {"R-a": 1, "R-b": 1, "total": 1})

    def test_selection_and_review(self):
        def data():
            return {str(k): {"fields": dict.fromkeys(FIELDS, "Hoà :A")} for k in range(115)}
        preds = {m: data() for m in METHODS}
        for m in METHODS:
            for row in preds[m].values():
                row["fields"]["ADDRESS"] = "Hòa: A"
        for i, m in enumerate(METHODS[:3]):
            preds[m][str(i)]["fields"]["SELLER"] = None
        for row in preds["A"].values():
            row["fields"]["SELLER"] = "khác"
        rows = select_rows(data(), preds)
        self.assertEqual(rows, select_rows(data(), preds))
        self.assertEqual(len(rows), 33)
        self.assertEqual(sum(r[-1] is not None for r in rows), 7)
        self.assertTrue(all(r[-1] != r[12] for r in rows))
        self.assertTrue(all((str(i), "SELLER") in {(r[0], r[2]) for r in rows} for i in range(3)))
        counts = Counter(r[12] for r in rows)
        self.assertEqual(set(counts), set(PEOPLE))
        self.assertLessEqual(max(counts.values())-min(counts.values()), 1)
        dest = BytesIO()
        build(rows, {k: "https://example.org/"+k for k in data()}).save(dest)
        book = load_workbook(dest)
        for name, col in [("kiem_tra", "K"), ("kiem_cheo", "F")]:
            sheet = book[name]
            self.assertEqual(len(sheet.data_validations.dataValidation), 2)
            self.assertIn(col+"2", sheet.data_validations.dataValidation[0])
            self.assertEqual(len(sheet.conditional_formatting), 1)
            self.assertIsNone(sheet[col+"2"].value)

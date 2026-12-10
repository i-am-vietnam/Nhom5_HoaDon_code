import unittest

from src.gt_review_values import split_values, warnings_for


class ReviewValuesTests(unittest.TestCase):
    def test_h1_examples_split_without_rewriting_values(self):
        cases = (
            (
                "Địa chỉ: VM Phạm Ngọc Thạch, TTTM Vincom ... Tổng tiền phải t. toán: 184.500",
                {"ADDRESS": "Địa chỉ: VM Phạm Ngọc Thạch, TTTM Vincom ...",
                 "TOTAL_COST": "Tổng tiền phải t. toán: 184.500"},
            ),
            (
                "Thời gian: 10/092020 - 17:39 Tổng tiền: 410,000",
                {"TIMESTAMP": "Thời gian: 10/092020 - 17:39", "TOTAL_COST": "Tổng tiền: 410,000"},
            ),
            (
                "SELLER: LE CHAMP Tổng tiền thanh toán (Grand Total) VND: 11,280,000",
                {"SELLER": "LE CHAMP", "TOTAL_COST": "Tổng tiền thanh toán (Grand Total) VND: 11,280,000"},
            ),
            (
                "TOTAL_COST: Tổng thanh toán 85.000đ SELLER: SCTC CÔ THỎ ... ADDRESS: ... TIMESTAMP: ...",
                {"TOTAL_COST": "Tổng thanh toán 85.000đ", "SELLER": "SCTC CÔ THỎ ...",
                 "ADDRESS": "...", "TIMESTAMP": "..."},
            ),
        )
        for note, expected in cases:
            with self.subTest(note=note):
                rows = split_values(note, {}, "SAI_CHU")
                self.assertEqual({field: value for field, value, _ in rows}, expected)

    def test_final_value_prefers_explicit_boundaries(self):
        rows = split_values("Seller: LE CHAMP\nADDRESS: Địa chỉ: 38 Hà Nội\nTOTAL_COST: null",
                            {}, "SAI_CHU", final=True)
        self.assertEqual([(field, value) for field, value, _ in rows],
                         [("SELLER", "LE CHAMP"), ("ADDRESS", "Địa chỉ: 38 Hà Nội"), ("TOTAL_COST", "null")])

    def test_guess_with_similarity_versus_ambiguous_value(self):
        old = {"SELLER": "CÔNG TY LE CHAMP", "ADDRESS": "Phường Hòa Bình",
               "TIMESTAMP": "10/12/2026", "TOTAL_COST": "42.000đ"}
        self.assertEqual(split_values("LE CHAMP", old, "SAI_CHU")[0][0], "SELLER")
        self.assertIsNone(split_values("ABC XYZ", old, "SAI_CHU")[0][0])
        self.assertEqual(split_values("ABC XYZ", {**old, "SELLER": None}, "THIEU_DONG")[0][0], "SELLER")
        self.assertEqual(split_values("12/10 - 09:15", old, "SAI_CHU")[0][0], "TIMESTAMP")
        self.assertEqual(split_values("380000", old, "SAI_CHU")[0][0], "TOTAL_COST")

    def test_two_unprefixed_lines_can_give_distinct_proposals(self):
        old = {"SELLER": "LE CHAMP", "ADDRESS": "Phường Hòa Bình"}
        rows = split_values("LE CHAMP\nPhường Hòa Bình, 38 Cẩm Phả", old, "THIEU_DONG")
        self.assertEqual([(field, value) for field, value, _ in rows],
                         [("SELLER", "LE CHAMP"), ("ADDRESS", "Phường Hòa Bình, 38 Cẩm Phả")])

    def test_warns_about_amount_changes_and_sign(self):
        for before, after in (("60,500", "60.582"), ("78,500", "78,600"),
                              ("111.000đ", "-11.000đ"), ("380000", "38 000")):
            with self.subTest(before=before, after=after):
                self.assertIn("Số tiền mới khác số cũ", warnings_for("TOTAL_COST", before, after))
        self.assertIn("Đổi dấu phân cách nghìn", warnings_for("TOTAL_COST", "60,500", "60.582"))

    def test_warns_without_changing_date_or_text(self):
        self.assertIn("Ngày sai định dạng hoặc không hợp lệ",
                      warnings_for("TIMESTAMP", "10/09/2020", "10/092020"))
        self.assertIn("Ngày mới khác ngày cũ", warnings_for("TIMESTAMP", "10/09/2020", "11/09/2020"))
        self.assertIn("Có thể mất dấu tiếng Việt", warnings_for("ADDRESS", "Cẩm Phả", "Cẩm Pha"))
        self.assertIn("Có dấu hiệu lỗi OCR", warnings_for("ADDRESS", "3B Cẩm Phả", "38 Cẩm Phả"))
        self.assertIn("Có dấu hiệu lỗi OCR", warnings_for("ADDRESS", "TÒA NHÀ", "TÒA ONH"))
        self.assertIn("Có xuống dòng hoặc khoảng trắng thừa", warnings_for("ADDRESS", None, "38\nCẩm  Phả"))

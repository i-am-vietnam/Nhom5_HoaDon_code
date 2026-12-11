import unittest

from src.test_error_rules import classify


def box(label, text, coords):
    return {"label": label, "text": text, "bbox": coords}


def result(method, field, expected, actual, *, gt_boxes=(), pred_boxes=(), other=None, **evidence):
    detail = {"field": field, "gt": expected, "pred": actual}
    truth = {"fields": {field: expected, **(other or {})}, "boxes": list(gt_boxes)}
    pred = {"fields": {field: actual}, "boxes": list(pred_boxes)}
    return classify(method, detail, truth, pred, **evidence)[:2]


class TestErrorRules(unittest.TestCase):
    def test_b_distinguishes_missed_and_mislabeled_regions(self):
        coords = [0, 0, 100, 10]
        truth = [box("SELLER", "Cửa hàng", coords)]
        for boxes, code in (([], "BO_SOT_VUNG"), ([box("ADDRESS", "Cửa hàng", coords)], "SAI_LOP")):
            with self.subTest(code=code):
                self.assertEqual(result("B", "SELLER", "Cửa hàng", None, gt_boxes=truth, pred_boxes=boxes),
                                 (code, "CAO"))

    def test_b_does_not_reuse_same_prediction_for_two_truth_regions(self):
        gt = [box("SELLER", "Cửa hàng", [0, 0, 100, 10]),
              box("SELLER", "Hải Vân", [5, 0, 100, 10])]
        pred = [box("SELLER", "Cửa hàng", [0, 0, 100, 10])]
        self.assertEqual(result("B", "SELLER", "Cửa hàng Hải Vân", "Cửa hàng", gt_boxes=gt, pred_boxes=pred),
                         ("BO_SOT_VUNG", "CAO"))

    def test_b_separates_cut_from_bad_characters_using_crops(self):
        expected = "Cửa hàng Hương Lan"
        coords = [0, 0, 100, 10]
        gt = [box("SELLER", expected, coords)]
        oracle = {"fields": {"SELLER": expected}, "boxes": gt}
        cases = [("hàng Hương Lan", [20, 0, 100, 10], ("CAT_MAT_CHU", "CAO")),
                 ("Cửa hàng Hương Lam", coords, ("CAT_MAT_CHU", "THAP"))]
        for actual, pred_coords, wanted in cases:
            with self.subTest(actual=actual):
                self.assertEqual(result("B", "SELLER", expected, actual, gt_boxes=gt,
                                        pred_boxes=[box("SELLER", actual, pred_coords)], oracle=oracle), wanted)

    def test_b_uses_multiset_of_lines_for_join(self):
        gt = [box("SELLER", "Quán ăn", [0, 0, 100, 10]), box("SELLER", "Hải Vân", [0, 12, 100, 20])]
        oracle = {"fields": {"SELLER": "Quán ăn Hải Vân"}, "boxes": gt}
        for actual in ("Hải Vân Quán ăn", "Quán ăn", "Hải Vân Quán ăn Hải Vân"):
            with self.subTest(actual=actual):
                self.assertEqual(result("B", "SELLER", "Quán ăn Hải Vân", actual,
                                        gt_boxes=gt, pred_boxes=gt, oracle=oracle), ("GHEP_SAI_DONG", "CAO"))

    def test_a_uses_full_ocr_to_separate_missing_line_selection_and_reading(self):
        field, expected = "TOTAL_COST", "250.000"
        first, second = [0, 0, 100, 10], [0, 12, 100, 20]
        gt = [box(field, expected, first)]
        for actual, boxes, lines, code, confidence in (
            (None, [], [{"text": "Cửa hàng"}], "BO_SOT_VUNG", "CAO"),
            ("120.000", [box(field, "120.000", second)],
             [box(field, "250.000", first), box(field, "120.000", second)], "CHON_SAI_TONG_TIEN", "CAO"),
            ("230.000", [box(field, "230.000", first)],
             [box(field, "230.000", first)], "DOC_SAI_KY_TU", "CAO"),
            (None, [], None, "BO_SOT_VUNG", "THAP"),
        ):
            with self.subTest(actual=actual, lines=lines):
                ocr = None if lines is None else {"lines": lines}
                self.assertEqual(result("A", field, expected, actual, gt_boxes=gt, pred_boxes=boxes, ocr=ocr),
                                 (code, confidence))

    def test_c_distinguishes_blank_repetition_field_class_and_alternative_value(self):
        cases = [
            ("SELLER", "Quán ăn Hải Vân", None, {}, None, "BO_SOT_VUNG", "CAO"),
            ("SELLER", "Quán ăn Hải Vân", "Cửa hàng Cửa hàng Cửa hàng", {}, None, "DONUT_SINH_SAI", "CAO"),
            ("SELLER", "Quán ăn Hải Vân", "15 Nguyễn Huệ", {"ADDRESS": "15 Nguyễn Huệ"}, None, "SAI_LOP", "CAO"),
            ("TOTAL_COST", "250.000", "100.000", {}, [{"text": "Tiền khách 100.000"}], "CHON_SAI_TONG_TIEN", "CAO"),
            ("TIMESTAMP", "21/12/2026 08:25", "21/12/2026 09:45", {}, None, "SAI_NGAY", "THAP"),
            ("SELLER", "Quán ăn Hải Vân", "Nhà sách Bảo Ngọc", {}, [{"text": "Quán ăn Hải Vân"}],
             "DONUT_SINH_SAI", "THAP"),
        ]
        for field, expected, actual, other, lines, code, confidence in cases:
            with self.subTest(field=field, actual=actual):
                ocr = None if lines is None else {"lines": lines}
                self.assertEqual(result("C", field, expected, actual, other=other, ocr=ocr), (code, confidence))

    def test_partial_ocr_supports_only_positive_evidence(self):
        coords = [0, 0, 100, 10]
        gt = [box("SELLER", "Cửa hàng Hương Lan", coords)]
        selected = [box("SELLER", "Cửa hàng Hương Lam", coords)]
        partial = {"lines": selected, "partial": True}
        self.assertEqual(result("A", "SELLER", "Cửa hàng Hương Lan", "Cửa hàng Hương Lam",
                                gt_boxes=gt, pred_boxes=selected, ocr=partial), ("DOC_SAI_KY_TU", "CAO"))
        self.assertEqual(result("C", "SELLER", "Quán ăn Hải Vân", "Nhà sách Bảo Ngọc", ocr=partial),
                         ("DOC_SAI_KY_TU", "THAP"))
        amount = {"lines": [{"text": "Tiền khách 100.000"}], "partial": True}
        self.assertEqual(result("C", "TOTAL_COST", "250.000", "100.000", ocr=amount),
                         ("CHON_SAI_TONG_TIEN", "CAO"))

    def test_repeated_date_and_amount_components_are_not_repeated_phrases(self):
        self.assertEqual(result("C", "TIMESTAMP", "12/12/2026 10:10", None), ("BO_SOT_VUNG", "CAO"))
        self.assertEqual(result("C", "TOTAL_COST", "10.000.000", None), ("BO_SOT_VUNG", "CAO"))

    def test_suspicious_ground_truth_takes_priority(self):
        for method in "ABC":
            with self.subTest(method=method):
                self.assertEqual(result(method, "SELLER", "Quán ăn Quán ăn", None), ("KHAC", "THAP"))
                self.assertEqual(result(method, "SELLER", "Quán ăn 15 Nguyễn Huệ", "Quán ăn",
                                        other={"ADDRESS": "15 Nguyễn Huệ"}), ("KHAC", "THAP"))


if __name__ == "__main__":
    unittest.main()

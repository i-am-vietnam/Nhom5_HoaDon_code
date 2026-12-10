import unittest

from src.review_gt import approvals


class ApprovalsTests(unittest.TestCase):
    def setUp(self):
        self.truth = {"val": {}, "test": {"test.jpg": {"fields": {"SELLER": "Cũ"}, "boxes": [{"bbox": [1, 2, 3, 4]}]}}}
        self.row = {"image_id": "test.jpg", "split": "test", "truong": "SELLER", "gia_tri_cu": "Cũ",
                    "gia_tri_moi": "Đề xuất", "dong_y": "SUA", "gia_tri_cuoi_duyet": "Mới  nguyên văn"}

    def test_replaces_whole_field_without_changing_boxes(self):
        changes = approvals(self.truth, [self.row], [])
        self.assertEqual(self.truth["test"]["test.jpg"]["fields"]["SELLER"], "Mới  nguyên văn")
        self.assertEqual(self.truth["test"]["test.jpg"]["boxes"], [{"bbox": [1, 2, 3, 4]}])
        self.assertEqual(changes[0]["moi"], "Mới  nguyên văn")

    def test_blocks_pending_test_before_applying_any_changes(self):
        for rows, missing in (([dict(self.row, dong_y=None)], []), ([self.row], [{"image_id": "test.jpg", "split": "test"}])):
            with self.subTest(missing=missing), self.assertRaisesRegex(ValueError, "test"):
                approvals(self.truth, rows, missing)
        self.assertEqual(self.truth["test"]["test.jpg"]["fields"]["SELLER"], "Cũ")

    def test_explicit_null_and_removed_test_proposal(self):
        with self.assertRaisesRegex(ValueError, "thiếu dòng đề xuất"):
            approvals(self.truth, [], [], required_test={("test.jpg", "SELLER")})
        approved = dict(self.row, dong_y="OK", gia_tri_moi="null")
        changes = approvals(self.truth, [approved], [])
        self.assertIsNone(changes[0]["moi"])
        self.assertIsNone(self.truth["test"]["test.jpg"]["fields"]["SELLER"])

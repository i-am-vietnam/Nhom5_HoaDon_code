"""Kiểm tra phép chấm nhóm ảnh và phân tích tiền từ dự đoán đã lưu."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.analyze_test import GROUPS, cost_flags, e3_scores, save_outputs
from src.config import FIELDS


class AnalyzeTest(unittest.TestCase):
    def test_group_scores_use_each_groups_own_denominator(self):
        gt = {group: {"fields": dict.fromkeys(FIELDS, "abc")} for group in GROUPS}
        pred = {group: {**row, "error": None, "latency_ms": None} for group, row in gt.items()}
        pred[GROUPS[0]] = {**pred[GROUPS[0]], "fields": {**gt[GROUPS[0]]["fields"], "TOTAL_COST": "ab"}}
        conditions = [{"image_id": group, "nhom_E3": group} for group in GROUPS]
        scores = e3_scores(gt, {"C": pred}, conditions)
        self.assertEqual(scores[0]["so_anh"], 1)
        self.assertEqual(scores[0]["macro_f1"], 0.75)
        self.assertEqual(scores[0]["cer"], 1 / 12)
        self.assertEqual(scores[0]["em_TOTAL_COST"], 0)
        self.assertTrue(all(row["cer"] == 0 for row in scores[1:]))
        with self.assertRaisesRegex(ValueError, "mỗi ảnh đúng một dòng"):
            e3_scores(gt, {"C": pred}, [*conditions, conditions[0]])

    def test_cost_diagnostics_treat_same_amount_as_formatting_error(self):
        flags, _ = cost_flags("Tổng 52.000", "Tổng cộng 52,000", ["Tổng 52.000"])
        self.assertTrue(flags["sai_tu_khoa_dinh_dang"])
        self.assertFalse(flags["sai_so_tien"])
        flags, _ = cost_flags("Tổng 52.000", "Tổng 53,000", ["Tổng 52.000"])
        self.assertTrue(flags["sai_so_tien"])

    def test_missing_amount_and_repeated_text_can_coexist(self):
        flags, _ = cost_flags("Tổng tiền 52.000", "Tổng cộng tiền cộng tiền cộng tiền cộng tiền",
                              ["Tổng tiền 52.000"])
        self.assertTrue(flags["thieu"])
        self.assertTrue(flags["nghi_ao_giac"])
        self.assertFalse(flags["sai_so_tien"])

    def test_identical_rerun_and_different_report_are_treated_separately(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "results/bang_bao_cao.md"
            save_outputs(root, {path: b"A"}, False)
            save_outputs(root, {path: b"A"}, False)
            with self.assertRaisesRegex(FileExistsError, "G3"):
                save_outputs(root, {path: b"B"}, False)
            self.assertEqual(path.read_bytes(), b"A")
            save_outputs(root, {path: b"B"}, True)
            backup, = (root / "results/runs").glob("*/bang_bao_cao.md")
            self.assertEqual(backup.read_bytes(), b"A")
            self.assertEqual(path.read_bytes(), b"B")

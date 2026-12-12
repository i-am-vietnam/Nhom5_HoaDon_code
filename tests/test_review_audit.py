from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import unicodedata

from openpyxl import Workbook

from src.config import FIELDS
from src.review_audit import AUDIT_HEADERS, audit_rows, read_corrections, style_scores, tone_style
from src.tong_hop_loi import frequencies, sample_agreement


class ReviewAuditTests(unittest.TestCase):
    def test_tone_styles_preserve_case_and_tone(self):
        self.assertEqual(tone_style("Thuỵ/Thuỷ/Hoà/HOÈ"), "Thụy/Thủy/Hòa/HÒE")
        self.assertEqual(tone_style(unicodedata.normalize("NFD", "Tuý")), "Túy")
        self.assertEqual(tone_style("Thủy Thùy Quý Hoàng hoá_1"), "Thủy Thùy Quý Hoàng hóa_1")
        self.assertNotEqual(tone_style("Thủy"), tone_style("Thùy"))

    def test_flag_only_matches_after_style_normalization(self):
        fields = {**dict.fromkeys(FIELDS), "ADDRESS": "Thuỵ", "SELLER": "Hoà"}
        gt = {"x.jpg": {"fields": fields}}
        pred = {"x.jpg": {"fields": {**fields, "ADDRESS": "Thụy", "SELLER": "Họa"},
                          "error": None, "latency_ms": None}}
        _, flags, stats, errors = style_scores(gt, {method: pred for method in ("A", "B", "C")})
        self.assertEqual(len(errors), 6)
        self.assertEqual(flags, {("x.jpg", method, "ADDRESS") for method in ("A", "B", "C")})
        self.assertEqual(stats["C"]["exact_match"], 0.5)

    def test_overlapping_reasons_produce_one_row(self):
        row = {"image_id": "x.jpg", "phuong_phap": "B", "truong": "ADDRESS",
               "loai_loi": "DONUT_SINH_SAI", "ly_do": "Nghi nhãn sai."}
        needs_fix, counts = audit_rows([row], {("x.jpg", "B", "ADDRESS")})
        self.assertEqual(len(needs_fix), 1)
        self.assertEqual(counts, {"rang_buoc": 1, "nghi_nhan_sai": 1, "kieu_dau": 1})

    def test_correction_changes_frequency_and_preserves_original_kappa(self):
        first = {"image_id": "x.jpg", "phuong_phap": "B", "truong": "ADDRESS",
                 "gt": "Thuỵ", "du_doan": "Thụy", "loai_loi": "DONUT_SINH_SAI",
                 "loai_loi_goi_y": "DOC_SAI_KY_TU", "kiem_mau": "X"}
        second = dict(first, image_id="y.jpg", loai_loi="KHAC", loai_loi_goi_y="KHAC")
        expected = sample_agreement([first, second])
        with TemporaryDirectory() as temp:
            path = Path(temp) / "audit.xlsx"
            book = Workbook()
            sheet = book.active
            sheet.title = "can_sua"
            sheet.append(AUDIT_HEADERS)
            sheet.append(("x.jpg", "B", "ADDRESS", "Thuỵ", "Thụy", "DONUT_SINH_SAI", "Kiểu dấu",
                          "DOC_SAI_KY_TU", None, None))
            book.save(path)
            corrections, count = read_corrections(path, [first, second])
            self.assertEqual(count, 1)
            first["loai_loi_moi"], _ = corrections[("x.jpg", "B", "ADDRESS")]
            sheet["H2"] = "SAI_NGAY"
            book.save(path)
            with self.assertRaisesRegex(ValueError, "mã mới không hợp lệ"):
                read_corrections(path, [first, second])
        self.assertEqual(sample_agreement([first, second]), expected)
        counts = {r["loai_loi"]: r["so_luong"] for r in frequencies([first, second])
                  if r["phuong_phap"] == "B" and r["truong"] == "ADDRESS"}
        self.assertEqual(counts["DONUT_SINH_SAI"], 0)
        self.assertEqual(counts["DOC_SAI_KY_TU"], 1)

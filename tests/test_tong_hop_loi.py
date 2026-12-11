import contextlib
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from openpyxl import Workbook

from src.tong_hop_loi import main, merge_review, sample_agreement

HEADERS = (
    "image_id", "phuong_phap", "truong", "gt", "du_doan", "cer", "loai_loi_goi_y",
    "do_tin_cay", "ly_do", "kiem_mau", "loai_loi", "ghi_chu",
)


def fixture_rows():
    rows = [
        (f"{index}.jpg", "A", "SELLER", "Cửa hàng", "Cửa hàn", 0.125,
         "DOC_SAI_KY_TU", "CAO", "Lệch một ký tự.", "X" if index == 0 else None, None, None)
        for index in range(5)
    ]
    rows.append(("them.jpg", "B", "ADDRESS", None, "Đường A", None, "KHAC", "THAP",
                 "GT trống.", None, None, None))
    return rows


def make_book(path, all_rows, review_rows):
    book = Workbook()
    book.remove(book.active)
    for name, rows in (("tat_ca", all_rows), ("can_duyet", review_rows)):
        sheet = book.create_sheet(name)
        sheet.append(HEADERS)
        for row in rows:
            sheet.append(row)
    book.save(path)


class TestTongHopLoi(unittest.TestCase):
    def test_cli_resolves_codes_and_protects_existing_output(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "review.xlsx"
            rows = fixture_rows()
            make_book(source, rows[::-1], [(*rows[-1][:-2], "SAI_LOP", "H1 đối chiếu ảnh."),
                                         (*rows[0][:-2], "DOC_SAI_KY_TU", "H1 xác nhận.")])
            original_book = source.read_bytes()
            args = ["--drive-root", directory, "--sheet", str(source)]
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                main(args)
                main(args)
            frequencies = root / "results/tan_suat_loi.csv"
            with frequencies.open(encoding="utf-8-sig", newline="") as stream:
                counts = {(row["phuong_phap"], row["truong"], row["loai_loi"]): int(row["so_luong"])
                          for row in csv.DictReader(stream)}
            self.assertEqual(len(counts), 108)
            self.assertEqual(sum(counts.values()), 6)
            self.assertEqual(counts["A", "SELLER", "DOC_SAI_KY_TU"], 5)
            self.assertEqual(counts["B", "ADDRESS", "SAI_LOP"], 1)
            self.assertEqual(counts["B", "ADDRESS", "KHAC"], 0)
            self.assertEqual(counts["C", "TIMESTAMP", "SAI_NGAY"], 0)
            self.assertEqual(source.read_bytes(), original_book)
            report = root / "results/tong_hop_loi.md"
            self.assertIn("H1 đối chiếu ảnh.", report.read_text(encoding="utf-8"))
            self.assertIn("BAO CAO", stdout.getvalue())
            frequencies.write_bytes(b"previous")
            with self.assertRaisesRegex(FileExistsError, "G3"):
                main(args)
            self.assertEqual(frequencies.read_bytes(), b"previous")
            with contextlib.redirect_stdout(io.StringIO()):
                main([*args, "--confirm-g3"])
            backup, = (root / "results/runs").glob("*/tan_suat_loi.csv")
            self.assertEqual(backup.read_bytes(), b"previous")

    def test_excludes_unsampled_and_unreviewed_from_agreement(self):
        rows = [
            {"kiem_mau": "X", "loai_loi_goi_y": machine, "loai_loi": human}
            for machine, human in (("KHAC", "KHAC"), ("KHAC", "SAI_NGAY"), ("SAI_NGAY", "SAI_NGAY"),
                                   ("SAI_NGAY", None))
        ]
        rows.append({"kiem_mau": None, "loai_loi_goi_y": "KHAC", "loai_loi": "KHAC"})
        self.assertEqual(sample_agreement(rows), (4, 3, 2, 2 / 3, 0.4))
        self.assertEqual(sample_agreement(rows[:1]), (1, 1, 1, 1.0, None))
        self.assertEqual(sample_agreement([]), (0, 0, 0, None, None))

    def test_rejects_modified_machine_fields_conflicting_codes_and_bad_review_membership(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "review.xlsx"
            rows = fixture_rows()
            low = rows[-1]
            edited = (*rows[0][:5], 0.05, *rows[0][6:])
            reviewed = (*rows[0][:-2], "SAI_LOP", None)
            conflicts = (*rows[0][:-2], "KHAC", None)
            note_one = (*rows[0][:-2], "SAI_LOP", "Gán sang trường Địa chỉ.")
            note_two = (*rows[0][:-2], "SAI_LOP", "Gán sang trường Người bán.")
            changed_sample = (rows[0][:9] + (None,) + rows[0][10:],
                              rows[1][:9] + ("X",) + rows[1][10:])
            cases = (
                (rows, [edited, low], "cer"),
                ([reviewed, *rows[1:]], [conflicts, low], "mâu thuẫn"),
                ([note_one, *rows[1:]], [note_two, low], "ghi_chu"),
                (rows, [rows[0]], "can_duyet"),
                (rows, [rows[0], rows[0], low], "trùng"),
                ([*changed_sample, *rows[2:]], [changed_sample[1], low], "kiem_mau"),
            )
            for all_rows, review_rows, error in cases:
                with self.subTest(error=error):
                    make_book(source, all_rows, review_rows)
                    with self.assertRaisesRegex(ValueError, error):
                        merge_review(source)

    def test_empty_workbook_at_default_path_exports_zeroes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "sheets/phan_tich_loi.xlsx"
            source.parent.mkdir()
            make_book(source, [], [])
            with contextlib.redirect_stdout(io.StringIO()):
                main(["--drive-root", str(root)])
            with (root / "results/tan_suat_loi.csv").open(encoding="utf-8-sig", newline="") as stream:
                counts = [int(row["so_luong"]) for row in csv.DictReader(stream)]
            self.assertEqual(counts, [0] * 108)
            self.assertIn("Workbook không có dòng lỗi.",
                          (root / "results/tong_hop_loi.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

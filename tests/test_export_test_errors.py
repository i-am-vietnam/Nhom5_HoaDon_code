from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from openpyxl import load_workbook
from PIL import Image

from src.config import FIELDS
from src.export_test_errors import ERROR_CODES, main, make_workbook


class TestErrorWorkbook(unittest.TestCase):
    def test_refuses_existing_review_file(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "phan_tich_loi.xlsx"
            path.write_bytes(b"existing H1 review")
            with self.assertRaisesRegex(FileExistsError, "G3"):
                main(["--drive-root", directory, "--output", str(path)])
            self.assertEqual(path.read_bytes(), b"existing H1 review")

    def test_all_errors_sorted_with_images_and_blank_review_cells(self):
        record = {"fields": dict.fromkeys(FIELDS), "boxes": []}
        gt = {name: dict(record, fields={**record["fields"], "SELLER": "Cửa hàng"})
              for name in ("z.jpg", "a.jpg")}
        preds = {method: {name: dict(truth, method=method, latency_ms=9, error=None)
                          for name, truth in gt.items()} for method in "ABC"}
        preds["A"]["z.jpg"]["fields"] = {**gt["z.jpg"]["fields"], "SELLER": "Cửa hàn"}
        preds["B"]["a.jpg"]["fields"] = {**gt["a.jpg"]["fields"], "SELLER": None}
        preds["C"]["a.jpg"]["fields"] = {**gt["a.jpg"]["fields"], "ADDRESS": "=12 phố A"}

        with TemporaryDirectory() as directory:
            for name in gt:
                Image.new("RGB", (300, 800), "white").save(Path(directory) / name)
            book, counts, image_count = make_workbook(gt, preds, Path(directory))
            self.assertEqual(counts, {"A": 1, "B": 1, "C": 1})
            self.assertEqual(image_count, 2)
            output = BytesIO()
            book.save(output)

        saved = load_workbook(output)
        self.assertEqual(saved.sheetnames, ["phan_tich_loi", "goi_y", "huong_dan"])
        sheet = saved["phan_tich_loi"]
        rows = list(sheet.values)[1:]
        self.assertEqual([(row[0], row[2], row[3]) for row in rows],
                         [("a.jpg", "B", "SELLER"), ("a.jpg", "C", "ADDRESS"), ("z.jpg", "A", "SELLER")])
        self.assertEqual([row[6] for row in rows], [1, None, 1 / len("cửa hàng")])
        self.assertTrue(all(row[7:] == (None, None) for row in rows))
        self.assertEqual(sheet["F3"].data_type, "s")
        rule, = sheet.data_validations.dataValidation
        self.assertEqual(str(rule.sqref), "H2:H4")
        self.assertEqual(rule.formula1.strip('"').split(","), [code for code, _ in ERROR_CODES])
        self.assertEqual([row[3] for row in list(saved["goi_y"].values)[1:]],
                         ["BO_SOT_VUNG", "DONUT_SINH_SAI", "CAT_MAT_CHU"])
        with ZipFile(output) as archive:
            images = [name for name in archive.namelist() if name.startswith("xl/media/")]
            self.assertEqual(len(images), 3)
            for name in images:
                with Image.open(BytesIO(archive.read(name))) as photo:
                    self.assertEqual(max(photo.size), 600)


if __name__ == "__main__":
    unittest.main()

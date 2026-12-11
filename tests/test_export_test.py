import codecs
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.export_test import export_test


class ExportTestTests(unittest.TestCase):
    def test_exports_and_uses_a_field_specific_gt_denominator(self):
        gt = {
            "a.jpg": {"image_id": "a.jpg", "fields": {"TIMESTAMP": "31.03.2019", "TOTAL_COST": "-11.000đ"}},
            "b.jpg": {"image_id": "b.jpg", "fields": {"TIMESTAMP": "hẹn 17:23", "TOTAL_COST": "6.500.00"}},
        }
        rows = {
            "a.jpg": {"image_id": "a.jpg", "fields": {"SELLER": "Chợ Sủi", "TIMESTAMP": "31/03/2019",
                                                      "TOTAL_COST": "−11,000"}},
            "b.jpg": {"image_id": "b.jpg", "fields": {"TOTAL_COST": "9000"}},
        }
        with TemporaryDirectory() as folder, patch("src.export_test.load_test", return_value=(gt, dict.fromkeys("ABC", rows))):
            root = Path(folder)
            summary = export_test(root)
            self.assertIn("BAO CAO", summary)
            self.assertEqual(export_test(root), summary)
            exported = json.loads((root / "exports/A_test.json").read_text(encoding="utf-8"))
            self.assertEqual(exported[0]["total_cost_vnd"], -11000)
            self.assertEqual(exported[0]["raw"]["TOTAL_COST"], "−11,000")
            self.assertTrue((root / "exports/A_test.csv").read_bytes().startswith(codecs.BOM_UTF8))

            with (root / "results/dung_gia_tri_nghiep_vu.csv").open(encoding="utf-8-sig", newline="") as stream:
                scores = {(row["phuong_phap"], row["truong"]): row for row in csv.DictReader(stream)}
            self.assertEqual(scores["A", "date"]["gt_chuan_hoa_duoc"], "1")
            self.assertEqual(scores["A", "time"]["du_doan_dung"], "0")
            self.assertEqual(scores["A", "total_cost_vnd"]["ty_le_dung"], "1.0")

    def test_existing_conflict_blocks_batch_before_writing(self):
        row = {"image_id": "a.jpg", "fields": {}}
        records = {"a.jpg": row}
        with TemporaryDirectory() as folder, patch("src.export_test.load_test", return_value=(records, dict.fromkeys("ABC", records))):
            root = Path(folder)
            existing = root / "results/chuan_hoa.csv"
            existing.parent.mkdir()
            existing.write_text("existing", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "G3"):
                export_test(root)
            self.assertEqual(existing.read_text(encoding="utf-8"), "existing")
            self.assertFalse((root / "exports").exists())

"""E0: các kết quả đã biết trước của bộ chấm mục 8."""

import csv
import json
from pathlib import Path
import tempfile
import unicodedata
import unittest

from src.config import FIELDS
from src.evaluate import evaluate, main


def fields(**values):
    return dict(dict.fromkeys(FIELDS), **values)


def row(values, **metadata):
    return {"fields": fields(**values), "boxes": [], **metadata}


def prediction(values, *, error=None, latency_ms=10):
    return row(values, method="A", error=error, latency_ms=latency_ms)


ALL_FIELDS = dict(SELLER="Cửa hàng", ADDRESS="Đà Nẵng", TIMESTAMP="20/07/2020", TOTAL_COST="250.000")


class EvaluateTest(unittest.TestCase):
    def one(self, gt, pred, **metadata):
        return evaluate({"img.jpg": row(gt)}, {"img.jpg": prediction(pred, **metadata)})

    def test_correct_receipt(self):
        result = self.one(ALL_FIELDS, ALL_FIELDS)
        summary = result["summary"]
        self.assertEqual(summary["cer"], 0)
        for name in ("macro_f1", "micro_f1", "exact_match", "receipt_accuracy"):
            self.assertEqual(summary[name], 1)
        self.assertTrue(all(item["f1"] == 1 for item in result["per_field"]))

    def test_money_one_wrong_character(self):
        result = self.one({"TOTAL_COST": "250.000"}, {"TOTAL_COST": "230.000"})
        summary = result["summary"]
        self.assertEqual(summary["cer"], 1 / 7)
        self.assertEqual(summary["exact_match"], 0)
        self.assertEqual((summary["tp"], summary["fp"], summary["fn"]), (0, 1, 1))
        self.assertIsNone(summary["receipt_accuracy"])

    def test_missing_is_deletion_and_blank_is_absent(self):
        result = self.one({"SELLER": "abc"}, {"SELLER": " \t", "ADDRESS": "\n"})
        summary = result["summary"]
        self.assertEqual((summary["fp"], summary["fn"], summary["cer"]), (0, 1, 1))
        missing = result["detail"][0]
        self.assertEqual(missing["distance"], 3)
        self.assertIsNone(missing["pred"])

    def test_extra_field_increases_weighted_cer_numerator(self):
        result = self.one({"SELLER": "a"}, {"SELLER": "a", "ADDRESS": "abc"})
        summary = result["summary"]
        self.assertEqual((summary["tp"], summary["fp"], summary["fn"]), (1, 1, 0))
        self.assertEqual(summary["cer"], 3)
        self.assertEqual(summary["exact_match"], 1)
        self.assertEqual(summary["macro_f1"], 0.25)
        self.assertEqual(summary["micro_f1"], 2 / 3)
        self.assertIsNone(result["per_field"][1]["cer"])

    def test_failed_receipt_is_scored_and_latency_is_included(self):
        processing = {
            "one.jpg": prediction({}, error="OCR fail", latency_ms=20),
            "two.jpg": prediction(ALL_FIELDS, latency_ms=40),
            "three.jpg": prediction(ALL_FIELDS, latency_ms=120),
        }
        result = evaluate(dict.fromkeys(processing, row(ALL_FIELDS)), processing)
        summary = result["summary"]
        self.assertEqual(summary["cer"], 1 / 3)
        self.assertEqual(summary["fn"], 4)
        self.assertEqual(summary["receipt_accuracy"], 2 / 3)
        self.assertEqual(summary["latency_mean_ms"], 60)
        self.assertEqual(summary["latency_median_ms"], 40)
        self.assertEqual(len(result["detail"]), 12)

    def test_nfd_and_whitespace_match(self):
        pred = unicodedata.normalize("NFD", " \tCửa\u00a0 hàng\n")
        result = self.one({"SELLER": "Cửa hàng"}, {"SELLER": pred})
        self.assertEqual(result["summary"]["exact_match"], 1)
        self.assertEqual(result["detail"][0]["pred"], "Cửa hàng")

    def test_unmeasured_latency_remains_blank(self):
        summary = self.one(ALL_FIELDS, ALL_FIELDS, latency_ms=None)["summary"]
        self.assertEqual(summary["macro_f1"], 1)
        self.assertIsNone(summary["latency_mean_ms"])
        self.assertIsNone(summary["latency_median_ms"])

    def test_letter_case_stays_distinct(self):
        self.assertEqual(self.one({"SELLER": "ABC"}, {"SELLER": "abc"})["summary"]["exact_match"], 0)

    def test_supplementary_metrics_do_not_change_primary_results(self):
        result = self.one({"SELLER": "Đà Nẵng ABC", "ADDRESS": "0123456789"},
                          {"SELLER": "Da Nang ABC", "ADDRESS": "0123456788"})
        self.assertGreater(result["summary"]["cer"], 0)
        self.assertEqual(result["summary"]["exact_match"], 0)
        supplementary = {item["field"]: item for item in result["supplemental"]}
        self.assertEqual(supplementary["SELLER"]["cer_without_diacritics"], 0)
        self.assertEqual(supplementary["ADDRESS"]["soft_exact_match"], 1)
        self.assertIsNone(supplementary["TOTAL_COST"]["soft_exact_match"])

    def test_missing_prediction_is_an_error(self):
        with self.assertRaisesRegex(ValueError, r"Thiếu.*lost.jpg"):
            evaluate({"lost.jpg": row({})}, {})

    def test_non_null_fields_with_error_are_rejected(self):
        with self.assertRaisesRegex(ValueError, r"img.jpg.*error.*null"):
            self.one({}, {"SELLER": "abc"}, error="failure")

    def test_cli_writes_three_primary_csvs_and_supplement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, record in (("gt", row(ALL_FIELDS)), ("pred", prediction(ALL_FIELDS))):
                (root / f"{name}.jsonl").write_text(json.dumps(dict(record, image_id="img.jpg")) + "\n",
                                                       encoding="utf-8")
            output = root / "reports"
            main(["--method", "A", "--split", "val", "--gt", str(root / "gt.jsonl"),
                  "--pred", str(root / "pred.jsonl"), "--output-dir", str(output)])
            run, = output.iterdir()
            self.assertTrue(run.name.startswith("A_val_"))
            self.assertEqual({path.name for path in run.iterdir()}, {
                f"A_val_{name}.csv" for name in ("summary", "per_field", "detail", "supplemental")})
            with (run / "A_val_detail.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[0]["gt"], ALL_FIELDS["SELLER"])

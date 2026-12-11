import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.config import FIELDS
from src.post_test import main, run_e2


class E2Tests(unittest.TestCase):
    def test_missing_oracle_creates_no_output(self):
        with TemporaryDirectory() as folder, patch("builtins.print") as output:
            main(["--drive-root", folder])
            self.assertIn("thiếu dự đoán VietOCR", output.call_args.args[0])
            self.assertFalse((Path(folder) / "results/e2_test.csv").exists())

    def test_saved_predictions_are_scored_on_the_same_truth(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            oracle = root / "saved.jsonl"
            truth = {"image_id": "x.jpg", "fields": dict.fromkeys(FIELDS, "a")}
            prediction = {**truth, "error": None, "latency_ms": None}
            yolo = {**prediction, "fields": {**truth["fields"], "TOTAL_COST": "b"}}
            oracle.write_text(json.dumps(prediction) + "\n", encoding="utf-8")
            with patch("src.post_test.load_test", return_value=({"x.jpg": truth}, {"B": {"x.jpg": yolo}})):
                run_e2(root, oracle)
                run_e2(root, oracle)
            with (root / "results/e2_test.csv").open(encoding="utf-8-sig", newline="") as source:
                rows = {row["field"]: row for row in csv.DictReader(source)}
            self.assertEqual(rows["ALL"]["cer_gt_crops"], "0.0")
            self.assertEqual(rows["ALL"]["cer_yolo_crops"], "0.25")
            self.assertEqual(rows["TOTAL_COST"]["cer_yolo_crops"], "1.0")

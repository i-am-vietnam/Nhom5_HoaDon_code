import csv
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.config import FIELDS
from src.post_test import GT_PATH, GT_V0_PATH, OCR_FILES, SPLIT_PATH, changed_test_fields, main, run_e2, save_gt_crops


class E2Tests(unittest.TestCase):
    def test_gt_diff_uses_locked_text_with_unchanged_boxes(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            v0 = root / GT_V0_PATH
            v0.parent.mkdir(parents=True)
            key = "x.jpg"
            truth = {"image_id": key, "fields": dict.fromkeys(FIELDS, "a"),
                     "boxes": [{"label": "TOTAL_COST", "bbox": [0, 0, 10, 10], "text": "a"}]}
            payload = (json.dumps(truth) + "\n").encode()
            v0.write_bytes(payload)
            (root / "logs").mkdir()
            (root / "logs/gt_version.json").write_text(json.dumps({
                "gt_v0_sha256": {"test": hashlib.sha256(payload).hexdigest()},
            }), encoding="utf-8")
            after = {**truth, "fields": {**truth["fields"], "TOTAL_COST": None}}
            self.assertEqual(changed_test_fields(root, {key: after}), {(key, "TOTAL_COST")})
            with self.assertRaisesRegex(ValueError, "Hình học"):
                changed_test_fields(root, {key: {**after, "boxes": []}})

    def test_gt_crops_use_locked_margins_and_rgb(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            checksums = {}
            for name in (GT_PATH, SPLIT_PATH, "data/images_pre/x.jpg", *(f"cache/torch/{x}" for x in OCR_FILES)):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fixture")
                checksums[name] = hashlib.sha256(b"fixture").hexdigest()
            (root / "logs").mkdir()
            lock = {"tag": "v1.0", "gt_path": GT_PATH, "B": {"margin_x": 3, "margin_y": 2},
                    "sha256": checksums}
            (root / "logs/test_v1.0_started.json").write_text(json.dumps(lock), encoding="utf-8")
            gt = {"x.jpg": {"boxes": [{"label": "SELLER", "bbox": [6, 6, 10, 10], "text": "Nhãn chuẩn"},
                                      {"label": "TOTAL_COST", "bbox": [21, 1, 22, 3]}]}}
            reader = Mock()
            reader.predict_batch.return_value = ["VietOCR"]
            gpu = SimpleNamespace(is_available=lambda: True, get_device_name=lambda _: "Tesla T4")
            target = root / "cache/test.jsonl"
            image = np.full((20, 20, 3), [1, 2, 3], dtype=np.uint8)
            with (
                patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=gpu)}),
                patch("src.post_test.load_test", return_value=(gt, {})),
                patch("src.preprocess.read_image", return_value=image),
                patch("src.method_b_yolo_vietocr.make_reader", return_value=reader),
            ):
                save_gt_crops(root, target)
            crop, = reader.predict_batch.call_args.args[0]
            self.assertEqual(crop.size, (10, 8))
            self.assertEqual(crop.getpixel((0, 0)), (3, 2, 1))
            prediction = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(prediction["fields"]["SELLER"], "VietOCR")
            self.assertIsNone(prediction["fields"]["TOTAL_COST"])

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
            output = root / "results/e2_test.csv"
            output.parent.mkdir()
            previous = b"field,images,cer_gt_crops,cer_yolo_crops\nALL,1,0,0.25\n"
            output.write_bytes(previous)
            with (
                patch("src.post_test.load_test", return_value=({"x.jpg": truth}, {"B": {"x.jpg": yolo}})),
                patch("src.post_test.changed_test_fields", return_value={("x.jpg", "TOTAL_COST")}),
            ):
                run_e2(root, oracle, replace=True)
                run_e2(root, oracle)
            with (root / "results/e2_test.csv").open(encoding="utf-8-sig", newline="") as source:
                rows = {row["field"]: row for row in csv.DictReader(source)}
            self.assertEqual(rows["ALL"]["cer_gt_crops"], "0.0")
            self.assertEqual(rows["ALL"]["cer_yolo_crops"], "0.0")
            self.assertEqual(rows["ALL"]["excluded_fields"], "1")
            self.assertEqual(rows["ALL"]["field_pairs"], "3")
            self.assertEqual(rows["TOTAL_COST"]["cer_yolo_crops"], "")
            self.assertEqual((root / "results/e2_test_unfiltered.csv").read_bytes(), previous)

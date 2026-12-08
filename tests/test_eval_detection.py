"""Các ca ghép một-một và đọc kết quả mAP mà không chạy YOLO."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src.eval_detection import evaluate_detection, run_ultralytics_val


def box(label, bbox, **metadata):
    return dict(label=label, bbox=bbox, **metadata)


class DetectionTest(unittest.TestCase):
    def test_matches_by_confidence_class_and_inclusive_iou(self):
        gt = {"img.jpg": {"boxes": [box("SELLER", [0, 0, 10, 10]), box("ADDRESS", [0, 0, 10, 10]),
                                   box("TOTAL_COST", [20, 20, 30, 30])]}}
        pred = {"img.jpg": {"boxes": [box("SELLER", [0, 0, 10, 10], conf=0.6),
                                     box("SELLER", [0, 0, 5, 10], conf=0.9),
                                     box("TIMESTAMP", [20, 20, 30, 30], conf=0.8),
                                     box("ADDRESS", [0, 0, 4, 10], conf=0.9)]}}
        summary, fields = evaluate_detection(gt, pred)
        fields = {item["field"]: item for item in fields}
        self.assertEqual((summary["tp"], summary["fp"], summary["fn"]), (1, 3, 2))
        self.assertEqual(summary["mean_iou"], 0.5)
        self.assertEqual(fields["SELLER"]["precision_at_50"], 0.5)
        self.assertEqual(fields["SELLER"]["recall_at_50"], 1)
        self.assertIsNone(fields["TOTAL_COST"]["mean_iou"])

    def test_best_remaining_iou_is_selected(self):
        gt = {"img.jpg": {"boxes": [box("SELLER", [0, 0, 10, 10]), box("SELLER", [5, 0, 15, 10])]}}
        pred = {"img.jpg": {"boxes": [box("SELLER", [0, 0, 10, 10], conf=0.1),
                                     box("SELLER", [4, 0, 14, 10], conf=0.9)]}}
        summary, _ = evaluate_detection(gt, pred)
        self.assertEqual(summary["tp"], 2)
        self.assertAlmostEqual(summary["mean_iou"], (9 / 11 + 1) / 2)

    def test_ultralytics_ap_rows_use_class_indices(self):
        results = SimpleNamespace(box=SimpleNamespace(map50=0.75, map=0.6, ap_class_index=[1, 3],
                                                      ap50=[0.8, 0.7], ap=[0.5, 0.7]))
        model = Mock()
        model.val.return_value = results
        module = SimpleNamespace(YOLO=Mock(return_value=model))
        with patch.dict(sys.modules, {"ultralytics": module}):
            mean_ap, per_class = run_ultralytics_val(Path("model.pt"), Path("data.yaml"), "val", device="cpu")
        self.assertEqual(mean_ap, {"map50": 0.75, "map50_95": 0.6})
        self.assertEqual(per_class["ADDRESS"], {"ap50": 0.8, "ap50_95": 0.5})
        self.assertNotIn("SELLER", per_class)
        self.assertEqual(model.val.call_args.kwargs["split"], "val")
        self.assertEqual(model.val.call_args.kwargs["device"], "cpu")

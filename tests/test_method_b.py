"""Kiểm tra một batch VietOCR mỗi ảnh và ghép dòng theo bbox YOLO."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from src.method_b_yolo_vietocr import crop_boxes, infer


class MethodBTest(unittest.TestCase):
    def test_padding_clips_crop_and_preserves_detector_bbox(self):
        boxes, crops = crop_boxes(Image.new("RGB", (20, 10)), [([0.5, 1.0, 5.5, 9.0], 3, .9)], 3)
        self.assertEqual(crops[0].size, (9, 10))
        self.assertEqual(boxes[0], {"label": "TOTAL_COST", "bbox": [.5, 1., 5.5, 9.], "conf": .9})

    def test_calls_vietocr_once_and_joins_left_to_right(self):
        def tensor(data):
            item = Mock()
            item.cpu.return_value.tolist.return_value = data
            item.int.return_value = item
            return item

        detector, reader = Mock(), Mock()
        detections = SimpleNamespace(xyxy=tensor([[10, 1, 20, 7], [0, 1, 9, 7]]),
                                     cls=tensor([3, 3]), conf=tensor([.8, .9]))
        detector.predict.return_value = [SimpleNamespace(boxes=detections)]
        reader.predict_batch.return_value = ["250.000đ", "Tổng tiền"]
        with patch("src.method_b_yolo_vietocr.read_image", return_value=np.zeros((12, 24, 3), dtype=np.uint8)):
            fields, boxes = infer(Path("sample.jpg"), detector, reader, .25, 3, 960)
        self.assertEqual(fields["TOTAL_COST"], "Tổng tiền 250.000đ")
        self.assertIsNone(fields["SELLER"])
        self.assertEqual(len(boxes), 2)
        reader.predict_batch.assert_called_once()
        self.assertEqual(len(reader.predict_batch.call_args.args[0]), 2)

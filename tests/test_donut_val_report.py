from contextlib import nullcontext
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from src.config import FIELDS
from src.donut_train import score_val
from src.donut_val_report import classify, report


class DonutValReportTests(unittest.TestCase):
    def test_error_examples(self):
        for field, gt, pred, raw, expected in (
            ("TOTAL_COST", "Tổng tiền 42.000", "Tổng tiền 43.000", "", "sai_so_ky_tu"),
            ("TOTAL_COST", "Tổng tiền 42.000", "42.000", "", "thieu_tu_khoa"),
            ("TOTAL_COST", "42.000", "Tổng tiền 42.000", "", "thua_tu_khoa"),
            ("ADDRESS", "21 Lê Lợi", "Lê Lợi 21", "", "dao_thu_tu"),
            ("ADDRESS", "21 Lê Lợi, Quận 1", None, "<s_address>21 Lê Lợi", "cat_cut"),
        ):
            with self.subTest(expected=expected):
                self.assertEqual(classify(field, gt, pred, raw, False, None, [])["loai_loi"], expected)

    def test_ocr_gap_is_only_a_hallucination_candidate(self):
        result = classify("ADDRESS", "21 Lê Lợi", "Hà Giang", "", False, None, ["21 Le Loi"])
        self.assertEqual(result["loai_loi"], "nghi_ao_giac")
        self.assertEqual(result["xac_minh_ao_giac"], "")
        self.assertEqual(classify("ADDRESS", "21 Lê Lợi", "Hà Giang", "", False, None, [])["loai_loi"],
                         "can_doi_chieu_anh")

    def test_parse_failure_keeps_raw_generation_and_null_fields(self):
        torch = SimpleNamespace(inference_mode=nullcontext, autocast=lambda *_, **__: nullcontext(),
                                float16="fp16", cuda=SimpleNamespace(synchronize=lambda: None))
        model = SimpleNamespace(eval=lambda: None, generate=lambda **kwargs: np.array([[0, 1, 2]]))
        tokenizer = SimpleNamespace(decode=lambda *_, **__: "<s_address>21 Lê Lợi", eos_token_id=9)
        gt = {"one.jpg": {"fields": dict.fromkeys(FIELDS, "GT")}}
        generations = {}
        with patch("src.donut_train.pixel_values"):
            _, pred = score_val(torch, model, SimpleNamespace(tokenizer=tokenizer), Path(), gt, (1, 1), 2,
                                generations=generations)
        self.assertEqual(pred["one.jpg"]["error"], "parse_fail")
        self.assertEqual(pred["one.jpg"]["fields"], dict.fromkeys(FIELDS))
        self.assertEqual(generations["one.jpg"]["raw_sequence"], "<s_address>21 Lê Lợi")
        self.assertTrue(generations["one.jpg"]["hit_token_limit"])

    def test_report_reuses_evaluator_and_writes_examples(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            key = "one.jpg"
            fields = dict(zip(FIELDS, ("Cửa hàng", "21 Lê Lợi", "01/01/2020", "42.000"), strict=True))

            def write(relative, payload):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
                return path

            write("data/gt/gt_val.jsonl", {"image_id": key, "fields": fields})
            for method in "ABC":
                pred = fields if method != "C" else {**fields, "TOTAL_COST": "43.000"}
                write(f"preds/{method}_val.jsonl", {"image_id": key, "method": method, "fields": pred,
                                                   "latency_ms": None, "error": None, "boxes": []})
            raw = write("generated.jsonl", {"image_id": key, "raw_sequence": "<s_total_cost>43.000</s_total_cost>",
                                            "generated_tokens": 5, "hit_token_limit": False})
            with patch("src.donut_val_report.official_ab", return_value={
                method: root / f"preds/{method}_val.jsonl" for method in "AB"
            }), patch("sys.stdout", new_callable=io.StringIO) as stdout:
                report(root, raw)
            output, = (root / "results/runs").iterdir()
            with (output / "val_so_sanh_ABC.csv").open(encoding="utf-8-sig", newline="") as stream:
                a, b, c = list(csv.DictReader(stream))
            self.assertEqual((a["macro_f1"], b["micro_f1"], c["em_TOTAL_COST"]), ("1.0", "1.0", "0.0"))
            self.assertIn("parse_fail=0", stdout.getvalue())
            self.assertIn("<s_total_cost>43.000</s_total_cost>", (output / "bao_cao.md").read_text(encoding="utf-8"))

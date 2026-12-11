import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.config import FIELDS
from src.donut_v2_val import CHECKPOINT, RECEIPT, TRAIN_RUN, joined_words, publish_c, published_v2, run
from src.official_val import digest


class DonutV2ValTests(unittest.TestCase):
    def test_joined_words_ignores_punctuation_and_changed_characters(self):
        self.assertTrue(joined_words("Tổng cộng 42000", "Tổngcộng 41000"))
        self.assertFalse(joined_words("2, Đường", "2,Đường"))
        self.assertFalse(joined_words("Phú Thị", "PhuThi"))
        self.assertFalse(joined_words("Số 12 A", None))

    def test_publish_requires_confirmation_and_preserves_v1_bytes(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            target = root / "preds/C_val.jsonl"
            target.parent.mkdir()
            target.write_bytes(b"old")
            run = root / "run"
            run.mkdir()
            self.assertFalse(publish_c(root, run, b"old", b"new", confirmed=False))
            self.assertEqual(target.read_bytes(), b"old")
            self.assertTrue(publish_c(root, run, b"old", b"new", confirmed=True))
            self.assertTrue(publish_c(root, run, b"old", b"new", confirmed=False))
            self.assertEqual(target.read_bytes(), b"new")
            self.assertEqual((run / "backup_before_g3/C_val.jsonl").read_bytes(), b"old")

    def test_run_scores_both_versions_and_reuses_staged_predictions_after_g3(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)

            def write(relative, payload):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
                return path

            fields = dict.fromkeys(FIELDS, "Tổng cộng")
            joined = dict.fromkeys(FIELDS, "Tổngcộng")
            key = "one.jpg"
            gold = {"image_id": key, "fields": fields}
            v0 = write("data/gt/gt_val.jsonl", gold)
            v1 = write("data/gt/gt_val_v1.jsonl", {**gold, "fields": dict.fromkeys(FIELDS, "Tổng cộng mới")})
            write("logs/gt_version.json", {"version": "gt_v1", "sha256": {"val": digest(v1.read_bytes())},
                                           "gt_v0_sha256": {"val": digest(v0.read_bytes())}})
            write(CHECKPOINT / "state.json", {"run": TRAIN_RUN, "epoch": 8, "variant": "v2",
                                            "macro_f1": 0.5221, "cer": 0.2236})
            meta = {"type": "Metaspace", "prepend_scheme": "never"}
            write(CHECKPOINT / "tokenizer.json", {"pre_tokenizer": meta, "decoder": meta})

            def prediction(method, values):
                return {"image_id": key, "method": method, "fields": values, "error": None, "latency_ms": None}

            old_path = write("results/runs/legacy/C_val.jsonl", prediction("C", joined))
            target = write("preds/C_val.jsonl", prediction("C", joined))
            write("logs/C_val_g8.json", {"run": "results/runs/legacy", "pred_sha256": digest(old_path.read_bytes())})
            ab = {method: write(f"preds/{method}_val.jsonl", prediction(method, fields)) for method in "AB"}

            def inference(root, checkpoint, output, *, generations, variant):
                self.assertEqual((checkpoint, output, variant), (root / CHECKPOINT, None, "v2"))
                generations[key] = {"image_id": key, "raw_sequence": "<s_total_cost>Tổng cộng</s_total_cost>",
                                    "generated_tokens": 3, "hit_token_limit": False}
                return write("results/runs/new_v2/C_val.jsonl", prediction("C", fields)).parent

            with (
                patch("src.donut_v2_val.infer_val", side_effect=inference) as execute,
                patch("src.donut_v2_val.official_ab", return_value=ab),
            ):
                run(root, 8, confirmed=False)
                self.assertEqual(target.read_bytes(), old_path.read_bytes())
                run(root, 8, confirmed=True)
                execute.assert_called_once()
            self.assertTrue((root / RECEIPT).is_file())
            self.assertEqual(published_v2(root)["checkpoint_epoch"], 8)
            reports = list((root / "results/runs/new_v2").glob("G8_*/val_so_sanh_ABC_v0_v1.csv"))
            self.assertEqual(len(reports), 2)
            for path in reports:
                with path.open(encoding="utf-8-sig", newline="") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 8)
                self.assertEqual([row["method"] for row in rows[:4]], ["A", "B", "C", "C cũ"])

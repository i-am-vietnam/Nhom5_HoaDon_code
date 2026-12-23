import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from src import apply_gt_v2 as apply, donut_v24_train as train
from src.export_gt_v2 import build, select_rows, METHODS
from src.config import FIELDS


def record(name):
    return dict(image_id=name, fields=dict.fromkeys(FIELDS, "Hoà :A"), boxes=[])


class Review(TestCase):
    def test_independent_votes(self):
        gt = {str(k): record(str(k)) for k in range(115)}
        rows = select_rows(gt, dict.fromkeys(METHODS, gt))
        wb = build(rows, {k: "https://example.org/"+k for k in gt})
        a, b = wb.worksheets[:2]
        for ws, col in [(a, "K"), (b, "F")]:
            for i in range(2, ws.max_row+1):
                ws[f"{col}{i}"] = "NHAN_DUNG"
        idx = next(i for i in range(2, a.max_row+1) if a[f"O{i}"].value)
        a[f"K{idx}"] = b["F2"] = "NHAN_SAI"
        a[f"L{idx}"] = "TRONG"
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"review.xlsx"
            wb.save(path)
            with self.assertRaisesRegex(ValueError, "giá trị đúng"):
                apply.review(path, rows)
            b["G2"] = "khác"
            wb.save(path)
            with self.assertRaisesRegex(ValueError, "phân xử"):
                apply.review(path, rows)
            b["G2"] = "TRONG"
            wb.save(path)
            edits, checked = apply.review(path, rows)
            self.assertEqual(checked, 6)
            self.assertEqual(list(edits.values()), [None])
            revised = apply.revised(gt, edits)
            k, f = next(iter(edits))
            self.assertIsNone(revised[k]["fields"][f])
            self.assertEqual(gt[k]["fields"][f], "Hoà :A")

    def test_train_labels(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            lock = dict(tag="v2.3", epoch=4, size=list(train.SIZE), checkpoint_id="test",
                        checkpoint="models/donut_v23/epoch_04_test", sha256={}, signature="locked")
            data = ({"a": record("a")}, {str(i): record(str(i)) for i in range(438)},
                    {"mc": {"b": record("b")}, "moi": {"c": record("c")}}, "locked")
            with patch.object(train.base, "datasets", return_value=(data, "unused")):
                mc, new, val, sig = train.prepare(root, lock)
                for group in (mc, new, *val.values()):
                    self.assertTrue(all(r["fields"]["SELLER"] == "Hòa: A" for r in group.values()))
                self.assertEqual(sig, train.prepare(root, lock)[-1])
                self.assertFalse((root/"data/gt/gt_test_v2.jsonl").exists())
                with self.assertRaises(ValueError):
                    train.prepare(root, dict(lock, signature="changed"))

    def test_resume_and_best(self):
        with TemporaryDirectory() as tmp, patch.object(train.base, "fit") as fit, \
                patch.object(train.base, "check_training"), patch.object(train.base, "readable_weights"):
            root = Path(tmp)
            lock = {"gradient_checkpointing": False}
            args = Mock(), root, ({}, {}, {}, "sig"), lock
            with self.assertRaisesRegex(ValueError, "G2"):
                train.train(*args, True, False)
            fit.return_value = dict(minutes=30)
            train.train(*args, False, False)
            self.assertEqual(fit.call_args.kwargs["epochs"], 3)
            self.assertEqual(fit.call_args.kwargs["project"], train.PROJECT)
            project = root/train.PROJECT
            for i, score in enumerate([.51, .72, .61], 1):
                state = dict(epoch=i, checkpoint_id="abc", signature="sig", size=list(train.SIZE),
                             smoke=False, gradient_checkpointing=False,
                             metrics=dict(epoch=i, mean_macro_f1=score))
                train.publish(project/f"epoch_{i:02}_abc/state.json", train.json_bytes(state))
                if i == 1:
                    with self.assertRaises(FileExistsError):
                        train.train(*args, True, False)
                    fit.side_effect = InterruptedError
                    with self.assertRaises(InterruptedError):
                        train.train(*args, True, True)
                    self.assertEqual(len(fit.call_args.args[7]), 1)
            train.train(*args, True, True)
            self.assertEqual(json.loads((project/"best.json").read_bytes())["metrics"]["epoch"], 2)
            self.assertTrue((root/"results/donut_v24_val_epochs.csv").is_file())

"""Kiểm tra quy trình 10.6c bằng thư mục tạm, không dùng mô hình hay ảnh thật."""
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src import test_v23 as run, report_v23 as report
from src.analyze_test import GROUPS, read_csv
from src.normalize_business import csv_content, normalize


def record(key, method="C23", amount="25.000"):
    return dict(image_id=key, method=method, boxes=[], latency_ms=42, error=None,
                fields=dict(SELLER="Shop", ADDRESS="12 ABC", TIMESTAMP="02/03/2026", TOTAL_COST=amount))


class OnePass(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.old = b"old summary"
        self.sumfile = self.root/report.SUMMARY
        run.publish(self.sumfile, self.old)
        self.groups = {}
        self.previous = {}
        self.calls = []
        for split, n in zip(run.SPLITS, (115, 41, 39, 30)):
            gt = {f"{split}_{i}.jpg": record(f"{split}_{i}.jpg") for i in range(n)}
            if split == "e4":
                gt = {k: dict(condition="ro", status="unreadable_seller" if i==0 else "ok", SELLER="Shop",
                              ADDRESS="12 ABC", TIMESTAMP="2026-03-02", TOTAL_COST=25000)
                      for i, k in enumerate(gt)}
            self.groups[split] = gt
            self.previous[split] = {k: {m: record(k, m) for m in report.METHODS} for k in gt}
            run.publish(self.root/f"exports/v22_{split}.json", run.json_bytes([normalize(record(k)) for k in gt]))
        run.publish(self.root/"logs/test_v2.2_done.json", run.json_bytes(dict(day="2026-12-21")))
        run.publish(self.root/"data/gt/dieu_kien_test.csv", csv_content([
            dict(image_id=k, nhom_E3=GROUPS[i%4]) for i, k in enumerate(self.groups["test"])]))

    def infer(self, folder, key):
        self.calls.append(key)
        return record(key, amount="26.000")

    def execute(self):
        run.execute(self.root, "commit", self.groups, self.previous, lambda: self.infer)

    def test_one_pass_resume_after_export_failure(self):
        with self.assertRaises(ValueError):
            self.execute()
        self.assertEqual(len(self.calls), 225)
        self.assertEqual(self.sumfile.read_bytes(), self.old)
        with patch.object(report, "OLD_SUMMARY", sha256(self.old).hexdigest()):
            self.execute()
            self.execute()
        self.assertEqual(len(set(self.calls)), 225)
        self.assertEqual(len(self.calls), 225)
        rows = read_csv(self.root/"results/bang_v23.csv")
        self.assertEqual(len(rows), 28)
        raw, fused = rows[5:7]
        self.assertEqual(raw["macro_f1"], "0.75")
        self.assertEqual(fused["macro_f1"], raw["macro_f1"])
        self.assertEqual(fused["total_cost_vnd_pct"], "100.0")
        self.assertEqual(raw["total_cost_vnd_pct"], "0.0")
        self.assertEqual(fused["latency_mean_ms"], "")
        self.assertEqual(raw["latency_median_ms"], "42")
        self.assertEqual(fused["flagged_images"], "115")
        self.assertEqual(rows[-1]["macro_f1"], "")
        self.assertEqual(rows[-1]["f1_SELLER"], "1.0")
        self.assertEqual(rows[-1]["f1_TIMESTAMP"], "")
        self.assertEqual(rows[-1]["date_pct"], "100.0")
        self.assertEqual(len(read_csv(self.root/"results/e3_c23.csv")), 12)
        self.assertEqual(len(read_csv(self.root/"results/phan_tich_c23.csv")), 12)
        self.assertEqual((self.root/"results/bang_tong_hop_buoi2_truoc_v23.md").read_bytes(), self.old)
        self.assertEqual(json.loads((self.root/run.DONE).read_bytes())["errors"]["test"], 0)
        (self.root/run.output("test")).write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            self.execute()
        self.assertEqual(len(self.calls), 225)

    def test_resume_interrupted_image_without_repeat(self):
        truth = {k: record(k) for k in ("a", "b", "c")}
        def fail(folder, key):
            if key == "b":
                raise KeyboardInterrupt
            return self.infer(folder, key)
        with self.assertRaises(KeyboardInterrupt):
            run.collect(self.root, "test", truth, lambda: fail)
        rows = run.collect(self.root, "test", truth, lambda: self.infer)
        self.assertEqual(self.calls, ["a", "c"])
        self.assertEqual(rows["b"]["error"], "interrupted_before_save")
        self.assertEqual(set(rows["b"]["fields"].values()), {None})

    def test_restore_complete_part_without_loading_model(self):
        folder = self.root/run.PROGRESS/"test"
        run.publish(folder/"key.started", b"C23")
        run.publish(folder/"key.json.abc.part", run.json_bytes(record("key")))
        pred = run.collect(self.root, "test", {"key": {}}, lambda: self.fail("Không tải mô hình"))
        self.assertEqual(pred["key"], record("key"))

    def test_fusion_uses_c23_when_no_majority(self):
        prev = {"x": {m:record("x", m, amount) for m,amount in zip(
            report.METHODS, ("15.000", "20.000", "40.000", "50.000"))}}
        days = {"v2.2": date(2026,12,21), report.COMBO:date(2026,12,22)}
        rows, _, combined = report.split_rows("test", {"x":record("x")}, prev, {"x":record("x")},
                                              {"x":normalize(prev["x"]["C21"])}, days)
        self.assertEqual(combined["x"]["total_cost_vnd"], 25000)
        self.assertEqual(combined["x"]["raw"], record("x")["fields"])
        self.assertEqual(rows[4]["total_cost_vnd_pct"], 0)
        self.assertIn("tien_lech", combined["x"]["flags"])

    def test_orphan_data_cannot_restart(self):
        run.publish(self.root/run.output("test_seen"), b"partial")
        with self.assertRaises(ValueError):
            self.execute()
        self.assertFalse(self.calls)

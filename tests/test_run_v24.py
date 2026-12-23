import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src import test_v24 as run, report_v24 as report
from src.analyze_test import GROUPS, read_csv
from src.normalize_business import csv_content


def record(k, method="C24", amount="25.000"):
    return dict(image_id=k, method=method, boxes=[], latency_ms=42, error=None,
                fields=dict(SELLER="Shop", ADDRESS="12 ABC", TIMESTAMP="02/03/2026", TOTAL_COST=amount))


class OnePass(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        groups, previous = {}, {}
        self.calls = []
        for split, n in zip(run.SPLITS, (115, 41, 39, 30), strict=True):
            gt = {f"{split}_{i}.jpg": record(f"{split}_{i}.jpg") for i in range(n)}
            if split == "e4":
                gt = {k: dict(condition=report.eval_e4.CONDITIONS[i%5], status="unreadable_seller" if i==0 else "ok",
                              SELLER="Shop", ADDRESS="12 ABC", TIMESTAMP="2026-03-02", TOTAL_COST=25000)
                      for i,k in enumerate(gt)}
            groups[split] = gt
            previous[split] = {k: {m: record(k,m,"15.000" if m=="A" else "20.000" if m=="B" else "25.000")
                                    for m in run.METHODS} for k in gt}
        gt2 = {k:record(k,amount="25000") for k in groups["test"]}
        self.inputs = groups, previous, gt2
        run.publish(self.root/"data/gt/dieu_kien_test.csv",csv_content([
            dict(image_id=k, nhom_E3=GROUPS[i%4]) for i,k in enumerate(groups["test"])]))

    def infer(self, folder, key):
        self.calls.append(key)
        return record(key,amount="25000")

    def test_once_cpu_replay_and_outputs(self):
        run.execute(self.root, "commit", self.inputs, lambda:self.infer)
        self.assertEqual(len(set(self.calls)),225)
        with self.assertRaises(FileExistsError):
            run.execute(self.root, "commit", self.inputs, lambda:self.infer)
        run.execute(self.root, "commit", self.inputs)
        self.assertEqual(len(self.calls),225)
        rows = read_csv(self.root/"results/bang_v24.csv")
        self.assertEqual(len(rows),25)
        mc = [r for r in rows if r["method"]=="C24" and r["split"]=="test"]
        self.assertEqual([float(r["macro_f1"]) for r in mc],[.75,1.])
        self.assertEqual(len(read_csv(self.root/"results/e4_dieu_kien_v24.csv")),25)
        self.assertEqual(len(read_csv(self.root/"results/e3_c24.csv")),32)
        flags = read_csv(self.root/"results/co_v24_test.csv")
        self.assertEqual([r["images"] for r in flags if r["split"]=="chung"], ["225"]*16)
        self.assertEqual(float(read_csv(self.root/"results/f1_tran_c24.csv")[0]["ceiling_macro"]),1.)
        self.assertEqual(json.loads((self.root/"exports/v24_test.json").read_bytes())[0]["raw"]["TOTAL_COST"],"25000")
        (self.root/run.output("test")).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            run.execute(self.root, "commit", self.inputs)

    def test_resume_and_reject_altered_lock(self):
        with patch.object(report, "report", side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                run.execute(self.root, "commit", self.inputs, lambda:self.infer)
        with self.assertRaises(ValueError):
            run.execute(self.root, "other", self.inputs, lambda:self.infer)
        run.execute(self.root, "commit", self.inputs, lambda:self.infer)
        self.assertEqual(len(self.calls),225)

    def test_hash_guard(self):
        lock = json.loads(run.LOCK.read_bytes())
        for p in [run.GT2, lock["checkpoint"]+"/model.safetensors"]:
            run.publish(self.root/p,b"wrong")
            with self.assertRaisesRegex(ValueError,"SHA-256"):
                run.verify_files(self.root,dict(lock,sha256={p:lock["sha256"][p]}),False)

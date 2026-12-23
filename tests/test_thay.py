"""10.11 — dữ liệu tự tạo, không dùng Drive hoặc GPU."""
from contextlib import redirect_stdout
from datetime import date
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src import thay_data as data, thay_test as run
from src.thay_worker import collect
from src.thay_score import text, stats, compare_labels
from src.normalize_business import csv_content


def record(k, seller="Cửa hàng", amount="5000", stamp="01/02/2021 08:30"):
    return dict(filename=k, seller=seller, address="X, Y", timestamp=stamp, total_cost=amount,
                split="test", header_consensus_tier="GOLD_3OF3", bucket="line_items")


def pred(r, method):
    return dict(image_id=r["filename"], fields=r["raw"], method=method, latency_ms=3, boxes=[], error=None)


class External(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_select(self):
        a, b, c, d, e = [data.label(record(k, seller)) for k, seller in (
            (data.EXCLUDE, "abc"), ("b.jpg", "x"), ("c.jpg", ""), ("d.jpg", "Xyz"), ("e.jpg", "khác"))]
        d = data.label(record("d.jpg", "Xyz", "6000", "01/02/2025 08:30"))
        def ref(r):
            sale = r["sale"]
            return {sale[:2]: {sale}}, [0]
        rows = [a, b, c, d, e]
        clean, wide, counts, audit = data.select(rows, {data.EXCLUDE}, {"test_seen": {"e.jpg"}},
                                                 ref(b), ref(d), {r["filename"]: 0 for r in rows})
        self.assertEqual(clean, [e])
        self.assertEqual(wide, [a, d, e])
        self.assertEqual(audit[-1]["trong_test_nhom"], "test_seen")
        self.assertTrue(audit[-1]["nghi_dhash"])
        self.assertEqual([r["n"] for r in counts if r["theo"] == "all"], [5, 4, 1, 3])
        self.assertEqual(d["era"], "2022+")

    def test_metrics(self):
        a = data.label(record("a.jpg"))
        b = data.label(record("b.jpg", "", "", ""))
        p = dict(a, date=None, flags=["thieu_ngay", "tien_lech"], seller="CỬA HÀNG")
        score = stats([(a, p), (b, b)], True)
        self.assertEqual((score["ngay_n"], score["gio_pct"], score["ngay_gio_pct"]), (1, 100, 0))
        self.assertEqual((score["tien_pct"], score["ngay_tien_pct"]), (100, 0))
        self.assertEqual((score["co_pct"], score["gop_precision_pct"], score["gop_recall_pct"]), (50, 50, 100))
        self.assertEqual(score["seller_soft_pct"], 100)
        self.assertEqual(text(" A\u0301 , B  \n C"), "á,b c")
        self.assertEqual(list(compare_labels([a, b], {"b.jpg": a}))[0]["ngay_n"], 0)

    def test_recover(self):
        (self.root/"0.started").touch()
        r = data.label(record("b.jpg"))
        jobs = [(".", "a.jpg"), (".", "b.jpg")]
        collect(self.root, "A", jobs, lambda: lambda folder, key: pred(r, "A"))
        collect(self.root, "A", jobs, lambda: self.fail("chạy lại"))
        self.assertEqual(json.loads((self.root/"0.json").read_bytes())["error"], "interrupted_before_save")
        self.assertEqual(json.loads((self.root/"1.json").read_bytes())["image_id"], "b.jpg")

    def test_images_and_report(self):
        work = self.root/"work"
        work.mkdir()
        source = self.root/"MyDrive/Du_lieu_thay"
        for name in data.FILES:
            p = source/name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"mock")
        with patch.object(data, "FOLDER_HASH", sha256(b"Du_lieu_thay").hexdigest()):
            self.assertEqual(data.source(self.root), source)
        with self.assertRaises(FileNotFoundError):
            data.source(self.root)
        rows = [record(f"{i}.jpg", amount=str(5000+i)) for i in range(3)]
        (source/"test.csv").write_bytes(csv_content(rows))
        images = {}
        for i, row in enumerate(rows):
            img = np.full((300, 220, 3), 255, dtype=np.uint8)
            cv2.putText(img, str(i), (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 2)
            path = work/row["filename"]
            self.assertTrue(cv2.imwrite(str(path), img))
            images[path.name] = path
        sample = data.labels(source/"test.csv", True)
        self.assertEqual(data.inventory(work, sample)[1]["sizes"], {"220x300": 3})
        truth = {s["filename"]: dict(image_id=s["filename"], fields=s["raw"]) for s in sample}
        refs = ({}, ({"0.jpg": truth["0.jpg"]},), {"test_seen": {"1.jpg"}}, truth)
        actual = [sample[-1]]
        with patch.object(data, "stage", return_value=(sample, images, [], {"2.jpg": images["2.jpg"]})), \
                patch.object(data, "references", return_value=refs), \
                patch.object(data, "ref_index", return_value=({}, [])), \
                patch.object(data, "load_policy", return_value=dict(vertical_rotation=90, ink_limit=5, margin=6)):
            prepared = data.prepare(self.root, work, source)
        _, clean, extended, _, real, counts, human = prepared
        jobs = run.schedule(clean, extended, real, False)
        self.assertEqual([len(v) for v in jobs.values()], [4, 4, 3, 2, 3])
        for labeled in (False, True):
            out = self.root/str(labeled)
            outputs = {"reality": {}, "test": {}}
            for m, tasks in run.schedule(clean, extended, real, labeled).items():
                for part, k in tasks:
                    outputs[part].setdefault(m, {})[k] = pred(sample[int(k[0])], m)
            inputs = sample, clean, extended, actual if labeled else [], real, counts, human
            with redirect_stdout(StringIO()):
                run.finish(out, inputs, outputs, date(2026, 12, 23))
            summary = json.loads((out/run.DONE).read_bytes())
            self.assertEqual(len(summary["totals"]), 15 if labeled else 9)
            self.assertEqual(summary["totals"][5]["ms"], 9)
            self.assertEqual(summary["totals"][5]["ngay_tien_pct"], 100)
            self.assertTrue((out/"exports/thay_reality_R3.csv").is_file())
            self.assertNotIn("Cửa hàng", (out/"results/BAO_CAO_10_11.md").read_text(encoding="utf8"))

    def test_lock(self):
        (self.root/"logs").mkdir()
        (self.root/"logs/test_lock_v1.0.json").write_text('{"tag":"v1.0"}')
        with self.assertRaisesRegex(ValueError, "biên bản"):
            run.verify_lock(self.root, self.root, "v1.0")

    def test_stage_only_four_files(self):
        folder = self.root/"source"
        work = self.root/"work"
        work.mkdir()
        for name in (*data.FILES, "Train/train.rar"):
            p = folder/name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"mock")
        (folder/"test.csv").write_bytes(csv_content([record(f"{i}.jpg") for i in range(636)]))
        def extract(archive, dest):
            dest.mkdir()
            if archive.name == "reality.rar":
                (dest/"labels.json").write_bytes(json.dumps([record("1.jpg")]).encode())
        def inventory(path, rows):
            return {r["filename"]: None for r in rows}, dict(images=len(rows), sizes={}, missing=[], extra=[])
        with patch.object(data, "extract", side_effect=extract) as unpack, \
                patch.object(data, "inventory", side_effect=inventory):
            rows, _, real, _ = data.stage(self.root, work, folder)
        self.assertEqual((len(rows), len(real)), (636, 1))
        self.assertEqual([c.args[0].name for c in unpack.call_args_list], ["test.rar", "reality.rar"])
        self.assertFalse((work/"train.rar").exists())
        log = json.loads((self.root/"logs/thay_data.json").read_bytes())
        self.assertEqual(log["sha256"], {p: data.digest(folder/p) for p in data.FILES})

    def test_reject_unsafe_archive(self):
        with patch("subprocess.run") as call:
            call.return_value.stdout = "../outside.jpg\n"
            with self.assertRaises(ValueError):
                data.extract(self.root/"x.rar", self.root/"out")
            self.assertEqual(call.call_count, 1)

"""10.14. Chỉ dùng dữ liệu mô phỏng trên CPU."""
from datetime import date
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src import test_v25 as t
from src.thay_worker import collect
from src.v25_report import timing


class TestFinal(unittest.TestCase):
    def test_lock(self):
        lock = json.loads(t.LOCK.read_bytes())
        self.assertEqual(lock["checkpoint_id"], "9413debf4f0b4c559614ad089885479e")
        self.assertEqual(len(lock["sha256"]), 8)
        self.assertEqual(set(lock["revisions"]), {"mc", "thay"})
        self.assertEqual(len(lock["g3_sha256"]), 5)
        self.assertEqual([round(s["metrics"]["mean_macro_f1"], 5) for s in lock["validation"]],
                         [.67336, .66831, .66517])
        t.check_history(lock, lock["validation"])
        with self.assertRaises(ValueError):
            t.check_history(lock, [*lock["validation"][:2], lock["validation"][1]])
        for path, expected in lock["code_sha256"].items():
            self.assertEqual(t.sha256((t.CODE/path).read_bytes().replace(b"\r\n", b"\n")).hexdigest(), expected)

    def test_timing_matches_session_and_image(self):
        old = {k: dict(session="x", latency_ms=100) for k in "abcd"}
        new = {k: dict(session="x", latency_ms=200) for k in "abcd"}
        del old["a"]["session"]
        new["b"]["session"] = "other"
        new["c"]["latency_ms"] = None
        self.assertEqual(timing(old, new), [dict(session="x", n=1, C24=100, C25=200)])

    def test_value_cer(self):
        gt = dict(SELLER="A", ADDRESS="B", date="2020-08-12", time="12:33", total_cost_vnd=250000)
        pred = dict(gt, time=None, total_cost_vnd=230000)
        self.assertEqual(t.value_cer({1: gt}, {1: pred}, "total_cost_vnd"), 1/6)
        self.assertEqual(t.value_cer({1: gt}, {1: pred}, "ALL"), 1/18)
        self.assertEqual(t.value_cer({1: gt}, {1: pred}, "time"), 1)

    def test_only_missing(self):
        gt = dict.fromkeys("abcd")
        models = {m: {"a": dict(image_id="a")} for m in t.OLD}
        saved = {m: {"b": dict(image_id="b")} for m in t.OLD}
        groups = {t.FULL: (gt, models, {}), "test_seen": ({}, saved, {})}
        slots = {t.FULL: dict(a=1, b=2, c=3, d=3), "test_seen": dict(b=2)}
        jobs = t.missing(groups, slots)
        for m in t.OLD:
            self.assertEqual(jobs[m], {3: ["c", "d"]})
            self.assertEqual(set(models[m]), {"a", "b"})

    def test_unique_jobs(self):
        with TemporaryDirectory() as tmp:
            folders = {s: Path(tmp)/s for s in ("a", "b", "c")}
            for s, folder in folders.items():
                folder.mkdir()
                (folder/"1.jpg").write_bytes(b"same" if s != "c" else b"other")
            jobs, slots = t.schedule(folders, {s: ["1.jpg"] for s in folders})
            self.assertEqual(len(jobs), 2)
            self.assertEqual(slots["a"], slots["b"])
            self.assertNotEqual(slots["a"], slots["c"])

    def test_no_retry_or_overwrite(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"0.started").write_text("a")
            for _ in range(2):
                collect(folder, "C25", [(folder, "a")], lambda: self.fail("lặp"))
            self.assertEqual(json.loads((folder/"0.json").read_bytes())["error"], "interrupted_before_save")
            (folder/t.DONE).parent.mkdir()
            (folder/t.DONE).write_text("{}")
            with patch.object(t, "check", side_effect=AssertionError("lặp")), self.assertRaises(FileExistsError):
                t.start(folder, Path(tmp))

    def test_teacher(self):
        row = dict(image_id="x", fields=dict(SELLER="s", ADDRESS="a", TIMESTAMP="12 tháng 01 năm 2022",
                                             TOTAL_COST="15000"), error=None, latency_ms=10)
        p = {"x": row}
        old = {"x": dict(raw=row["fields"], date="2022-01-12", total_cost_vnd=15000)}
        for s in (t.FULL, t.prf.TEACHER):
            a,b,c,_ = t.score(s, p, dict.fromkeys(("A","B","C","C24"), p), old, p, date(2026,12,25))
            self.assertFalse(a)
            self.assertEqual(len(b), 24)
            self.assertEqual([r["f1"] for r in b if r["field"]=="date" and not r["method"].startswith("R3")], [1]*6)
            self.assertEqual(c[5]["day_money_pct"], 100)
            self.assertEqual(len(c), 8)

    def test_one_pass_with_two_label_sets_and_teacher_subset(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root/"work"
            work.mkdir()
            row = dict(image_id="x", fields=dict(SELLER="s", ADDRESS="a", TIMESTAMP="12/01/2022",
                                                TOTAL_COST="15000"), error=None, latency_ms=10)
            gt = {"x": row}
            old = {"x": dict(raw=row["fields"], date="2022-01-12", total_cost_vnd=15000)}
            group = gt, {m: gt for m in t.OLD}, old
            groups = {t.prf.MC: group, t.FULL: group}
            t.publish(root/"Test/test.rar", b"archive")
            t.publish(root/"data/images_pre/x", b"image")
            meta = {"test": {"paths": {"x": "x"}}, "sha256": {"Test/test.rar": t.digest(root/"Test/test.rar")}}
            t.publish(root/"logs/thay_data.json", t.json_bytes(meta))
            lock = t.read(t.LOCK)
            lock["splits"] = dict.fromkeys([t.prf.MC, t.REF, t.FULL, t.prf.TEACHER], 1)
            with (patch.object(t, "source", return_value=root),
                  patch.object(t, "inputs", return_value=(groups, gt, gt)),
                  patch.object(t, "remaining", return_value=gt),
                  patch.object(t, "extract"), patch.object(t, "load_policy"),
                  patch.object(t, "prepare_image", side_effect=lambda src, dst, *a, **kw: t.publish(dst, b"image")),
                  patch.object(t, "complete_old"), patch.object(t, "predictor") as factory,
                  redirect_stdout(StringIO())):
                factory.return_value.return_value = dict(row, method="C25")
                t.run(root, work, root, None, "cpu", lock)
                factory.return_value.assert_called_once()
            self.assertEqual(t.read(root/t.DONE)["sizes"], lock["splits"])
            self.assertEqual(set(t.read(root/t.DONE)["sha256"]),
                             {"bang_v25_cap1.csv", "bang_v25_cap2.csv", "bang_v25_hoa_don.csv", "BAO_CAO_10_14.md"})
            self.assertIn("bổ sung", (root/"results/BAO_CAO_10_14.md").read_text(encoding="utf8"))

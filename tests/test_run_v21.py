import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from src import drive_trash, test_v21 as runner
from src.config import FIELDS
from src.prepare_data import write_new


class TestRunV21(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_resume(self):
        truth = {"first.jpg": {}, "second.jpg": {}}
        def predict(folder, key):
            return dict(method="C21", image_id=key, fields=dict.fromkeys(FIELDS),
                        boxes=[], latency_ms=10, error=None)
        infer = Mock(side_effect=[predict(None, "first.jpg"), KeyboardInterrupt()])
        with self.assertRaises(KeyboardInterrupt):
            runner.collect(self.root, "test", truth, infer)
        infer = Mock(side_effect=predict)
        rows = runner.collect(self.root, "test", truth, infer)
        infer.assert_called_once_with(self.root/"data/images_pre", "second.jpg")
        self.assertEqual(list(rows), list(truth))
        self.assertEqual(rows, runner.collect(self.root, "test", truth, None))

    def test_recover_pending(self):
        record = dict(image_id="a.jpg", method="C21", fields=dict.fromkeys(FIELDS),
                      boxes=[], error=None, latency_ms=1)
        write_new(self.root/"preds/C21_progress/e4/a.jpg.json.abc.part", json.dumps(record).encode())
        self.assertEqual(runner.collect(self.root, "e4", {"a.jpg": {}}, None)["a.jpg"], record)

    def test_shops(self):
        hits = runner.shop_counts({"a": {"fields": {"SELLER": "NHÀ THUỐC Long-Châu"}}})
        self.assertEqual(hits["Long Châu"], 1)
        self.assertEqual(sum(hits.values()), 1)

    @patch.object(runner, "verify")
    def test_exclude_without_overwrite(self, _):
        reviewed = {}
        for s, n in zip(("train", "val", "test_seen", "test_unseen"), (134, 25, 41, 39)):
            ids = [f"{s}{i}.jpg" for i in range(n)]
            if s == "train":
                ids.append(runner.EXCLUDE)
            rows = {k: dict(image_id=k, fields=dict.fromkeys(FIELDS)) for k in ids}
            write_new(self.root/f"data/moi/splits/{s}.txt", ("\n".join(ids)+"\n").encode())
            if s.startswith("test"):
                reviewed[s] = rows
            else:
                write_new(self.root/runner.source_gt(s), b"".join(map(runner.json_bytes, rows.values())))
        runner.clean_splits(self.root, reviewed)
        self.assertIn(runner.EXCLUDE, (self.root/"data/moi/splits/train.txt").read_text())
        for path in (self.root/"data/moi/loc_104/splits").glob("*.txt"):
            self.assertNotIn(runner.EXCLUDE, path.read_text())

    @patch.object(drive_trash, "sleep")
    def test_only_confirmed_file_ids(self, _):
        api = Mock()
        row = dict(id="one", trashed=True, ownedByMe=True, sha256Checksum="abc", mimeType="application/octet-stream")
        api.get.return_value.execute.return_value = row
        drive_trash.purge(api, [("one", "abc")])
        api.delete.assert_called_once_with(fileId="one")
        api.reset_mock()
        for change in [dict(id="other"), dict(trashed=False), dict(sha256Checksum="other"), dict(ownedByMe=False),
                       dict(mimeType="application/vnd.google-apps.folder")]:
            api.get.return_value.execute.return_value = {**row, **change}
            with self.assertRaises(ValueError):
                drive_trash.purge(api, [("one", "abc")])
        api.delete.assert_not_called()

    def test_no_delete_api_before_test_done(self):
        path = self.root/"training.pt"
        write_new(path, b"dummy")
        with patch.object(drive_trash, "MOUNT", self.root.resolve()), patch.object(drive_trash, "service_files") as api:
            drive_trash.remove_checkpoint(self.root, path)
            api.assert_not_called()
        self.assertFalse(path.exists())

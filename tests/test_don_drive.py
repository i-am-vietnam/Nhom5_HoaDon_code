import contextlib
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src import don_drive as du, donut_v21_train as train
from src import drive_trash
from src.build_gt_moi import json_bytes
from src.prepare_data import write_new


class StorageTest(unittest.TestCase):
    @patch.object(drive_trash, "identify", return_value="folder")
    def test_read_only(self, identify):
        from unittest.mock import Mock
        api = Mock()
        for key in (du.B, du.C+"/state.json"):
            write_new(self.root/key, b"keep")
        import json
        lock = json.loads((Path(__file__).resolve().parents[1]/"logs/test_lock_v2.1.json").read_bytes())
        write_new(self.root/lock["checkpoint"]/"state.json", b"keep")
        api.list.return_value.execute.return_value = {"files": [
            dict(id="old", name="training.pt", size="123", trashed=True, mimeType="application/octet-stream")]}
        totals = drive_trash.dry_run(api, self.root)
        self.assertEqual(totals["Thùng rác", "models/donut_v21/training.pt"], (1, 123))
        api.delete.assert_not_called()
        api.emptyTrash.assert_not_called()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.project = self.root/"models/donut_v21"
        self.archive = self.root/"results/donut_v21_states"

    def add(self, epoch, score):
        path = self.project/f"epoch_{epoch:02}_abc"
        state = dict(epoch=epoch, checkpoint_id="abc", smoke=False,
                     metrics=dict(epoch=epoch, mean_macro_f1=score))
        write_new(path/"model.safetensors", b"weights")
        write_new(path/"training.pt", b"state")
        write_new(path/"state.json", json_bytes(state))
        return path

    def history(self):
        return train.completed(self.project, self.archive)

    @patch.object(train, "readable_weights")
    @patch.object(train, "matching_training")
    def test_rotate_resume(self, matching, readable):
        matching.return_value = dict(optimizer={}, scheduler={}, scaler={})
        a = self.add(1, .7)
        b = self.add(2, .5)
        c = self.add(3, .6)
        train.rotate(None, self.root, self.history())
        self.assertFalse((a/"training.pt").exists())
        self.assertTrue((a/"model.safetensors").exists())
        self.assertFalse(b.exists())
        self.assertTrue((c/"training.pt").exists())
        self.assertEqual(len(self.history()), 3)
        train.rotate(None, self.root, self.history())
        d = self.add(4, .9)
        train.rotate(None, self.root, self.history())
        self.assertEqual(list(self.project.iterdir()), [d])
        self.assertEqual(len(list(self.archive.glob("*.json"))), 4)
        csv = self.root/"results/donut_v21_val_epochs.csv"
        self.assertEqual(len(csv.read_text(encoding="utf-8-sig").splitlines()), 5)

    @patch.object(train, "readable_weights")
    @patch.object(train, "matching_training", return_value=None)
    def test_bad_training_keeps_previous(self, *_):
        old = self.add(1, .5)
        self.add(2, .7)
        with self.assertRaises(ValueError):
            train.rotate(None, self.root, self.history())
        self.assertTrue((old/"training.pt").exists())

    def test_space(self):
        with self.assertRaises(OSError):
            train.require_space(2_999_999_999)
        write_new(self.project/"weights", bytes(100))
        train.require_space(120, self.project)
        with self.assertRaises(OSError):
            train.require_space(119, self.project)

    def test_inventory_and_confirm(self):
        smoke = "data/moi/thu_nghiem/smoke_123"
        old = "models/donut_v2/train_abc/last"
        yolo = "models/yolo/run/weights/epoch2.pt"
        locked = "models/yolo/run/weights/epoch1.pt"
        logged = "models/yolo/run/weights/last.pt"
        for name in [du.C+"/state.json", du.B, smoke+"/epoch_01_ab/training.pt",
                     old+"/model.safetensors", yolo, locked, logged]:
            write_new(self.root/name, b"sample")
        self.add(1, .7)
        with contextlib.redirect_stdout(StringIO()), contextlib.redirect_stderr(StringIO()):
            self.assertEqual(set(du.inventory(self.root)), {smoke})
            lock = dict(tag="v1.0", C={"checkpoint": du.C},
                        sha256={du.C+"/state.json": "a", du.B: "b", locked: "c"})
            write_new(self.root/"logs/test_lock_v1.0.json", json_bytes(lock))
            write_new(self.root/"logs/run_log.md", logged.encode())
            plan = du.inventory(self.root)
            self.assertEqual(set(plan), {smoke, old, yolo})
            argv = ["don_drive", "--root", str(self.root)]
            with patch("sys.argv", argv):
                du.main()
            self.assertTrue((self.root/yolo).exists())
            with patch("sys.argv", argv+["--xoa"]), self.assertRaises(SystemExit):
                du.main()
            args = argv+["--xoa", "--xac-nhan", du.code(plan)]
            (self.root/yolo).write_bytes(b"changed")
            with patch("sys.argv", args), self.assertRaises(SystemExit):
                du.main()
            args[-1] = du.code(du.inventory(self.root))
            with patch("sys.argv", args):
                du.main()
            for name in [du.C+"/state.json", du.B, locked, logged]:
                self.assertTrue((self.root/name).exists())
            self.assertFalse(any((self.root/name).exists() for name in plan))

"""Kiểm tra xoay vòng trên CPU, không kết nối Drive."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from src import drive_trash as trash, donut_v23_train as train


class SharedDrive(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name).resolve()/".shortcut-targets-by-id"
        self.root = base/"test-project"/"Nhom5_HoaDon"
        self.folder = self.root/train.PROJECT/"epoch_01_abc"
        self.folder.mkdir(parents=True)
        (self.root/"logs").mkdir()
        (self.root/"logs/test_v2.1_done.json").write_text(json.dumps(dict.fromkeys(
            ["test", "e4", "moi_test_seen", "moi_test_unseen"])))
        self.api = Mock()
        self.items = {}
        self.project = dict(id=self.root.parent.name, name=self.root.name, trashed=False,
                            mimeType="application/vnd.google-apps.folder")

        def get(fileId, **kwargs):
            if fileId == self.root.parent.name:
                return self.project
            return self.items[fileId].copy()

        self.api.get.return_value.execute.side_effect = lambda: get(**self.api.get.call_args.kwargs)
        self.api.list.return_value.execute.side_effect = self.list_files
        self.api.update.return_value.execute.side_effect = self.mark
        for p in [patch.object(trash, "SHORTCUTS", base),
                  patch.object(trash, "PROJECT_ID_SHA256", sha256(b"test-project").hexdigest()),
                  patch.object(trash, "service_files", return_value=self.api)]:
            p.start()
            self.addCleanup(p.stop)

    def mark(self):
        args = self.api.update.call_args.kwargs
        self.items[args["fileId"]].update(args["body"])
        return self.items[args["fileId"]]

    def list_files(self):
        q = self.api.list.call_args.kwargs["q"]
        for parent, child in [(self.project["id"], "models"), ("models", "donut_v23"),
                              ("donut_v23", self.folder.name)]:
            if f"'{parent}' in parents" in q and f"name='{child}'" in q:
                return {"files": [dict(id=child, mimeType=self.project["mimeType"])]}
        self.assertIn(f"'{self.folder.name}' in parents", q)
        return {"files": [i.copy() for i in self.items.values() if not i["trashed"]]}

    def add(self, name, owned):
        (self.folder/name).write_bytes(b"data")
        self.items[name] = dict(id=name, name=name, ownedByMe=owned, trashed=False,
                                parents=[self.folder.name], mimeType="application/octet-stream",
                                sha256Checksum=sha256(b"data").hexdigest())

    def test_other_owner_is_logged_and_untouched(self):
        self.add("training.pt", False)
        trash.remove_checkpoint(self.root, self.folder, strict=True)
        self.assertTrue((self.folder/"training.pt").is_file())
        self.api.update.assert_not_called()
        self.api.delete.assert_not_called()
        logs = list((self.root/"logs").glob("donut_v23_owner_*.json"))
        self.assertEqual(len(logs), 1)
        self.assertIn("training.pt", logs[0].read_text(encoding="utf-8"))

    def test_wrong_id_stops(self):
        self.add("training.pt", True)
        self.project["id"] = "other"
        with self.assertRaises(ValueError):
            trash.remove_checkpoint(self.root, self.folder, strict=True)
        self.api.update.assert_not_called()

    def test_wrong_shortcut_or_nested_root_rejected_before_api(self):
        for path in (self.root.parent.parent/"other"/self.root.name, self.root/"nested"):
            with self.assertRaises(ValueError):
                trash.project_cache(self.api, path)
        self.api.get.assert_not_called()

    def test_transfer_before_trash(self):
        self.add("training.pt", True)
        self.api.get.return_value.execute.side_effect = [
            self.project, dict(self.items["training.pt"], ownedByMe=False)]
        trash.remove_checkpoint(self.root, self.folder/"training.pt", strict=True)
        self.api.update.assert_not_called()
        self.api.delete.assert_not_called()
        self.assertTrue(list((self.root/"logs").glob("donut_v23_owner_*.json")))

    def test_only_owned_file_in_mixed_folder(self):
        self.add("training.pt", True)
        self.add("model.safetensors", False)
        trash.remove_checkpoint(self.root, self.folder, strict=True)
        self.api.delete.assert_called_once_with(fileId="training.pt")
        self.assertFalse(self.items["model.safetensors"]["trashed"])

    def test_hash_mismatch_stops_before_trash(self):
        self.add("training.pt", True)
        self.items["training.pt"]["sha256Checksum"] = "changed"
        with self.assertRaises(ValueError):
            trash.remove_checkpoint(self.root, self.folder, strict=True)
        self.api.update.assert_not_called()
        self.api.delete.assert_not_called()

    def test_quota_uses_total_account_usage(self):
        service = Mock()
        service.files.return_value = self.api
        service.about().get().execute.return_value = dict(storageQuota=dict(
            limit="15000000000", usage="11000000000", usageInDrive="1000"))
        with patch.object(trash, "drive_service", return_value=service, create=True):
            self.assertEqual(train.drive_space(self.root), 4_000_000_000)

    def test_resume_finishes_rotation_then_starts_three(self):
        self.add("training.pt", False)
        self.add("state.json", False)
        latest = self.folder.parent/"epoch_02_def"
        latest.mkdir()
        (latest/"training.pt").write_bytes(b"training")
        for epoch, path, score in [(1, self.folder, .6), (2, latest, .6584)]:
            state = dict(epoch=epoch, checkpoint_id=path.name[-3:], size=[1920, 1440], smoke=False,
                         signature="train", gradient_checkpointing=False,
                         metrics=dict(epoch=epoch, mean_macro_f1=score))
            (path/"state.json").write_bytes(train.json_bytes(state))
        choice = dict(size=[1920, 1440], gradient_checkpointing=False, oom=False, minutes=25)
        (self.root/train.CHOICE).write_bytes(train.json_bytes(dict(choice=choice, trials=[choice], signature="probe")))
        torch = Mock()
        torch.cuda.get_device_name.return_value = "Tesla T4"
        torch.load.return_value = dict(checkpoint_id="def", epoch=2, optimizer={"a": 2},
                                      scheduler={"b": 2}, scaler={"c": 2})
        model = Mock()
        model.decoder.config.max_position_embeddings = 512
        processor = Mock()

        def load(folder):
            self.assertEqual(folder, latest)
            self.assertTrue(list((self.root/"logs").glob("donut_v23_owner_*.json")))
            self.assertTrue((self.root/"logs/donut_v23_epoch_02.json").exists())
            self.assertEqual((self.root/train.CSV).read_text().count("v2.3,"), 2)
            return model, processor, (1920, 1440), 191

        class StopAtTrain(Exception):
            pass

        with (patch.dict("sys.modules", {"torch": torch}),
              patch.object(train, "datasets", return_value=(({}, {}, {}, "train"), "probe")),
              patch("src.donut_v21_train.readable_weights"),
              patch.object(train, "load_checkpoint", side_effect=load),
              patch.object(train, "encoded_labels", return_value=({}, 191)),
              patch.object(train, "drive_space", return_value=5_000_000_000),
              patch.object(train, "train_epoch", side_effect=StopAtTrain) as start):
            with self.assertRaises(StopAtTrain):
                train.run(self.root, full=True, resume=True)
        self.assertEqual(start.call_count, 1)
        self.assertEqual(start.call_args.args[-2], 3)
        self.assertEqual(torch.load.call_args.args[0], latest/"training.pt")
        torch.optim.AdamW.return_value.load_state_dict.assert_called_once_with({"a": 2})
        torch.optim.lr_scheduler.LambdaLR.return_value.load_state_dict.assert_called_once_with({"b": 2})
        torch.amp.GradScaler.return_value.load_state_dict.assert_called_once_with({"c": 2})
        self.api.update.assert_not_called()
        self.api.delete.assert_not_called()

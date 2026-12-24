"""Chạy đường ghi v2.5 trên CPU, dùng thư mục tạm thay cho Drive."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from src import donut_v21_train as shared
from src import donut_v25_train as train


class CheckpointV25(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.project = self.root/train.PROJECT
        self.probe = self.root/train.PROBE
        self.torch = Mock()
        lock = self.root/"lock.json"
        lock.write_bytes(train.json_bytes(dict(tag="v2.4", epoch=3, versions={}, sha256={},
                                              gradient_checkpointing=True)))
        for context in (patch.object(train, "LOCK", lock),
                        patch.object(train, "prepare", return_value=(({}, {}, {}, "sig"), {})),
                        patch.object(shared, "save_local_training"), patch.object(shared, "check_training"),
                        patch.object(train.base, "readable_weights")):
            context.start()
            self.addCleanup(context.stop)

    def checkpoint(self, state):
        return shared.checkpoint(self.torch, self.project, Mock(), Mock(), None, None, None,
                                 state, space_available=lambda: 10**10)

    def test_retry_full_after_failed_first_save(self):
        probe = train.json_bytes(dict(signature="sig", minutes=77))
        train.publish(self.probe, probe)
        train.publish(self.root/train.TRAIN_TEACHER, b"fixture")

        def fit(torch, root, lock, data, size, gc, smoke, history, **options):
            self.assertFalse(smoke)
            self.assertEqual(history, [])
            self.assertEqual(list(self.project.iterdir()), [])
            for epoch in range(1, 4):
                state = dict(epoch=epoch, checkpoint_id="id", smoke=False, size=list(size),
                             signature=data[-1], metrics=dict(mean_macro_f1=.6+epoch/40))
                path = self.checkpoint(state)
                history.append((path, state))
                options["after_epoch"](torch, root, history, just_checked=True)

        with patch.object(train.base, "fit", side_effect=fit):
            train.train(self.torch, self.root, full=True, resume=False)
        self.assertEqual(self.probe.read_bytes(), probe)
        history = train.base.completed(self.project)
        self.assertEqual(len(history), 3)
        for i in range(1, 4):
            self.assertTrue((self.root/f"results/donut_v25_val_epoch_{i:02}.csv").is_file())
            self.assertTrue((self.root/f"logs/donut_v25_epoch_{i:02}.json").is_file())
            self.assertTrue((self.project/f"rotation_{i:02}.json").is_file())
        self.assertEqual(json.loads((self.project/"best.json").read_bytes())["epoch"], 3)
        with self.assertRaises(FileExistsError):
            self.checkpoint(history[0][1])
        with self.assertRaisesRegex(ValueError, "RESUME"):
            train.train(self.torch, self.root, full=True, resume=False)

    def test_failed_directory_cleanup_stops_before_fit(self):
        with patch.object(train.base, "fit", return_value={}) as fit, \
                patch.object(Path, "rmdir", side_effect=PermissionError("denied")):
            with self.assertRaises(OSError):
                train.train(self.torch, self.root, full=False, resume=False)
        fit.assert_not_called()
        self.assertFalse(self.probe.exists())

    def test_blocked_parent_stops_full_before_fit(self):
        train.publish(self.probe, train.json_bytes(dict(signature="sig")))
        self.project.parent.write_bytes(b"blocked")
        with patch.object(train.base, "fit") as fit, self.assertRaisesRegex(OSError, "thư mục thử"):
            train.train(self.torch, self.root, full=True, resume=False)
        fit.assert_not_called()
        self.assertEqual(self.project.parent.read_bytes(), b"blocked")

    def test_full_requires_matching_probe(self):
        train.publish(self.probe, train.json_bytes(dict(signature="other")))
        with patch.object(train.base, "fit") as fit, self.assertRaisesRegex(ValueError, "khác lượt thử"):
            train.train(self.torch, self.root, full=True, resume=False)
        fit.assert_not_called()

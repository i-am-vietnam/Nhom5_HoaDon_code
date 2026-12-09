import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src import donut_train


class DonutCheckpointTests(unittest.TestCase):
    def test_previous_survives_failed_write_and_interrupted_rename(self):
        with TemporaryDirectory() as folder:
            last = Path(folder) / "last"
            last.mkdir()
            (last / "payload").write_text("old")

            def fail(staged):
                (staged / "payload").write_text("partial")
                raise OSError("Drive full")

            with self.assertRaises(OSError):
                donut_train.replace_checkpoint(last, fail)
            self.assertEqual((last / "payload").read_text(), "old")
            previous = last.with_name(".last.previous")
            last.rename(previous)
            donut_train.recover_checkpoint(last)
            self.assertEqual((last / "payload").read_text(), "old")
            donut_train.replace_checkpoint(last, lambda path: (path / "payload").write_text("new"))
            self.assertEqual((last / "payload").read_text(), "new")
            self.assertEqual(list(last.parent.iterdir()), [last])

    def test_latest_resume_excludes_smoke_and_recovers_previous(self):
        with TemporaryDirectory() as folder:
            project = Path(folder).resolve()
            for run, name in (("train_01", "last"), ("train_03", ".last.previous"), ("smoke_04", "last")):
                path = project / run / name
                path.mkdir(parents=True)
                (path / "state.json").touch()
                (path / "training.pt").touch()
            self.assertEqual(donut_train.resolve_resume(project, True), project / "train_03/last")

    def test_cer_breaks_checkpoint_ties_without_resetting_patience(self):
        best, stale = None, 0
        for epoch, (f1, cer) in enumerate(((0.2, 0.5), (0.2, 0.4), (0.1, 0.3), (0.2, 0.35)), 1):
            best, stale = donut_train.update_selection(best, stale, {"epoch": epoch, "macro_f1": f1, "cer": cer})
        self.assertEqual(best["epoch"], 4)
        self.assertEqual(stale, 3)

    def test_publish_best_keeps_inference_files_when_resumed(self):
        with TemporaryDirectory() as folder:
            project = Path(folder)
            last = project / "train_01/last"
            last.mkdir(parents=True)
            for name in ("model.safetensors", "tokenizer.json", "training.pt"):
                (last / name).write_text(name)
            state = {"epoch": 2, "size": (1280, 960), "max_length": 164,
                     "best": {"epoch": 2, "macro_f1": 0.2, "cer": 0.5}}
            donut_train.publish_best(project, last, state)
            donut_train.publish_best(project, last, state)
            self.assertEqual({file.name for file in (project / "best").iterdir()},
                             {"model.safetensors", "tokenizer.json", "state.json"})
            self.assertTrue((last / "training.pt").is_file())

    def test_publish_best_replaces_empty_and_invalid_directories(self):
        for invalid in (None, "{", "{}", '{"macro_f1": "1.0", "cer": 0}'):
            with self.subTest(invalid=invalid), TemporaryDirectory() as folder:
                project = Path(folder)
                best = project / "best"
                best.mkdir()
                if invalid is not None:
                    (best / "state.json").write_text(invalid)
                last = project / "train_01/last"
                last.mkdir(parents=True)
                (last / "model.safetensors").write_text("epoch 2 weights")
                (last / "training.pt").touch()
                state = {"epoch": 2, "size": [1280, 960], "max_length": 164,
                         "best": {"epoch": 2, "macro_f1": 0.2, "cer": 0.5}}

                donut_train.publish_best(project, last, state)

                self.assertEqual((best / "model.safetensors").read_text(), "epoch 2 weights")
                self.assertEqual(json.loads((best / "state.json").read_text())["epoch"], 2)
                self.assertFalse((best / "training.pt").exists())

    def test_resume_publishes_better_last_over_valid_best(self):
        with TemporaryDirectory() as folder:
            project = Path(folder)
            best = project / "best"
            best.mkdir()
            state = {"epoch": 4, "macro_f1": 0.2, "cer": 0.6, "size": [1280, 960], "max_length": 164}
            (best / "state.json").write_text(json.dumps(state))
            (best / "model.safetensors").write_text("old weights")
            last = project / "train_01/last"
            last.mkdir(parents=True)
            (last / "model.safetensors").write_text("new weights")
            state.update(epoch=6, best={"epoch": 6, "macro_f1": 0.2, "cer": 0.5})
            donut_train.publish_best(project, last, state, resuming=True)
            self.assertEqual((best / "model.safetensors").read_text(), "new weights")
            self.assertEqual(json.loads((best / "state.json").read_text())["epoch"], 6)

    def test_resume_does_not_publish_last_with_an_older_epochs_score(self):
        with TemporaryDirectory() as folder:
            project = Path(folder)
            last = project / "train_01/last"
            last.mkdir(parents=True)
            (last / "model.safetensors").write_text("epoch 3 weights")
            state = {"epoch": 3, "size": [1280, 960], "max_length": 164,
                     "best": {"epoch": 2, "macro_f1": 0.2, "cer": 0.5}}
            donut_train.publish_best(project, last, state, resuming=True)
            self.assertFalse((project / "best").exists())

    def test_drive_drop_uses_logged_previous_epoch_and_strict_threshold(self):
        with TemporaryDirectory() as folder:
            log = Path(folder) / "train.jsonl"
            log.write_text('{"event":"epoch","epoch":2,"drive_free_bytes":7000000000}\n{"event":')
            previous = donut_train.previous_epoch_free(log, 2)
            self.assertEqual(previous, 7_000_000_000)
            self.assertIsNone(donut_train.previous_epoch_free(log, 3))
            self.assertIsNone(donut_train.drive_epoch_metrics(previous, 5_000_000_000)["drive_warning"])
            metrics = donut_train.drive_epoch_metrics(previous, 4_600_000_000)
            self.assertEqual(metrics["drive_free_drop_bytes"], 2_400_000_000)
            self.assertIn("2.40 GB", metrics["drive_warning"])

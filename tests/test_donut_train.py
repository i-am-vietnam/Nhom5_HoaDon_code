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

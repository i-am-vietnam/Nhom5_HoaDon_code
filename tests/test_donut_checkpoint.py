import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.numpy import load_file, save_file

from src import donut_checkpoint


class CheckpointWriteTests(unittest.TestCase):
    def test_low_drive_space_stops_before_touching_checkpoint(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            target = root / "last"
            with self.assertRaisesRegex(OSError, "RESUME_LATEST"):
                donut_checkpoint.write_checkpoint(root, root, target, {}, free_bytes=2_999_999_999)
            self.assertFalse(target.exists())

    def test_rewrites_weights_on_same_file_and_skips_optimizer(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source, target = root / "source", root / "last"
            source.mkdir()
            target.mkdir()
            weight = target / "model.safetensors"
            save_file({"weight": np.arange(10)}, str(weight))
            original = weight.stat()
            save_file({"weight": np.arange(3)}, str(source / weight.name))
            (source / "training.pt").touch()
            donut_checkpoint.write_checkpoint(root, source, target, {"epoch": 2}, free_bytes=3_000_000_000)
            self.assertTrue(os.path.samestat(original, weight.stat()))
            self.assertEqual(load_file(weight)["weight"].tolist(), [0, 1, 2])
            self.assertFalse((target / "training.pt").exists())
            self.assertFalse((target / donut_checkpoint.WRITE_MARKER).exists())

    def test_partial_write_keeps_marker_and_refuses_resume(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source, target = root / "source", root / "last"
            source.mkdir()
            save_file({"weight": np.arange(3)}, str(source / "model.safetensors"))
            with patch.object(donut_checkpoint, "overwrite_file", side_effect=OSError("disk write failed")):
                with self.assertRaisesRegex(OSError, "disk write failed"):
                    donut_checkpoint.write_checkpoint(root, source, target, {}, free_bytes=3_000_000_000)
            with self.assertRaisesRegex(ValueError, "ghi dở"):
                donut_checkpoint.readable_weights(target)

    def test_watchdog_kills_writer_without_waiting_for_it_again(self):
        with patch.object(donut_checkpoint.subprocess, "Popen") as start:
            process = start.return_value
            process.wait.side_effect = subprocess.TimeoutExpired("write", 0.1)
            with self.assertRaisesRegex(OSError, "check-resume"):
                donut_checkpoint.write_with_watchdog(Path("root"), Path("source"), Path("last"), {}, timeout=0.1)
            process.wait.assert_called_once_with(timeout=0.1)
            process.kill.assert_called_once()

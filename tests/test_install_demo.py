from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src import install_requirements as setup


class DemoInstallTest(unittest.TestCase):
    def test_keeps_colab_torch(self):
        base = ["torch==9.0+cu1", "torchvision==9.1+cu1", "numpy==2.1.3"]
        with TemporaryDirectory() as folder:
            (Path(folder)/"requirements.txt").write_text("torch==2.11.0+cu130\ntorchvision==0.26.0+cu130\nabsent-package==1.0\n")
            with patch.object(setup, "base_versions", return_value=base), \
                 patch.object(setup, "matches", side_effect=lambda line: line in base), \
                 patch.object(setup.subprocess, "run", side_effect=StopIteration) as run:
                with self.assertRaises(StopIteration):
                    setup.install(Path(folder), "requirements.txt", keep_base=True)
        command = run.call_args.args[0]
        self.assertNotIn("torch==2.11.0+cu130", command)
        self.assertIn("absent-package==1.0", command)
        self.assertIn("torch==9.0+cu1", command)

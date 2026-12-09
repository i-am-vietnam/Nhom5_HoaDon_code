"""Hồi quy tải tệp Donut-base và log subprocess trong notebook."""

import ast
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src.donut_prepare import MODEL_ID, REVISION, WEIGHT_FILE, ensure_donut_base


class BadHeader(Exception):
    pass


def libraries(version_data):
    def download(*args, **kwargs):
        folder = kwargs["local_dir"]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / WEIGHT_FILE).write_bytes(next(version_data))

    def read_header(filename, **kwargs):
        if Path(filename).read_bytes() != b"good":
            raise BadHeader("header too large")
        guard = Mock()
        guard.__enter__ = Mock(return_value=SimpleNamespace(keys=lambda: ["tensor"]))
        guard.__exit__ = Mock(return_value=False)
        return guard

    hub = SimpleNamespace(snapshot_download=Mock(side_effect=download),
                          get_hf_file_metadata=Mock(return_value=SimpleNamespace(size=4)), hf_hub_url=Mock())
    return hub, SimpleNamespace(SafetensorError=BadHeader, safe_open=Mock(side_effect=read_header))


class DonutCacheTest(unittest.TestCase):
    def test_retries_wrong_size_then_invalid_header_then_passes(self):
        hub, tensors = libraries(iter((b"x", b"junk", b"good")))
        with TemporaryDirectory() as folder, patch.dict(sys.modules, huggingface_hub=hub, safetensors=tensors):
            root = Path(folder)
            with redirect_stdout(StringIO()) as stdout, redirect_stderr(StringIO()) as stderr:
                model_dir = ensure_donut_base(root)
            self.assertEqual(model_dir, root / "models/donut_base")
            self.assertEqual((model_dir / WEIGHT_FILE).read_bytes(), b"good")
        calls = hub.snapshot_download.call_args_list
        self.assertEqual([call.kwargs["force_download"] for call in calls], [False, True, True])
        self.assertEqual(calls[0].args, (MODEL_ID,))
        self.assertEqual(calls[0].kwargs["revision"], REVISION)
        self.assertEqual(calls[0].kwargs["allow_patterns"], ["*.json", "*.model", "sentencepiece*", WEIGHT_FILE])
        self.assertEqual(tensors.safe_open.call_count, 2)
        self.assertIn("đã xác minh", stdout.getvalue())
        self.assertIn("header too large", stderr.getvalue())

    def test_corrupt_after_two_retries_explains_the_error(self):
        hub, tensors = libraries(iter([b"junk"] * 3))
        with TemporaryDirectory() as folder, patch.dict(sys.modules, huggingface_hub=hub, safetensors=tensors):
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                with self.assertRaisesRegex(RuntimeError, "sau 2 lần tải lại: header too large"):
                    ensure_donut_base(Path(folder))
        self.assertEqual(hub.snapshot_download.call_count, 3)

    def test_notebook_process_helpers_print_both_streams_and_raise(self):
        notebooks = Path(__file__).resolve().parents[1] / "notebooks"
        for path in notebooks.glob("*.ipynb"):
            with self.subTest(notebook=path.name):
                nb = json.loads(path.read_text(encoding="utf-8"))
                scripts = [ast.parse("".join(cell["source"])) for cell in nb["cells"] if cell["cell_type"] == "code"]
                scripts_nodes = [node for script in scripts for node in ast.walk(script)]
                definitions = [node for node in scripts[0].body if isinstance(node, ast.FunctionDef)
                               and node.name in {"run_logged", "print_process_tail"}]
                self.assertEqual(len(definitions), 2)
                calls = [node for node in scripts_nodes if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                         and isinstance(node.func.value, ast.Name) and node.func.value.id == "subprocess" and node.func.attr == "run"]
                self.assertEqual(len(calls), 1)
                options = {kw.arg: kw.value for kw in calls[0].keywords}
                self.assertIs(options["capture_output"].value, True)
                self.assertIs(options["text"].value, True)
                namespace = {"subprocess": subprocess, "sys": sys}
                exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), namespace)
                for code in (0, 7):
                    result = subprocess.CompletedProcess(["sample"], code, "discard" + "x" * 4000, "discard" + "y" * 4000)
                    with patch.object(subprocess, "run", return_value=result):
                        with redirect_stdout(StringIO()) as stdout, redirect_stderr(StringIO()) as stderr:
                            if code:
                                with self.assertRaises(subprocess.CalledProcessError):
                                    namespace["run_logged"](["sample"])
                            else:
                                self.assertIs(namespace["run_logged"](["sample"]), result)
                    self.assertEqual(stdout.getvalue(), "[stdout]\n" + "x" * 4000 + "\n")
                    self.assertEqual(stderr.getvalue(), "[stderr]\n" + "y" * 4000 + "\n")

from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src import test_v22 as job
from src.config import FIELDS


class ExportTest(unittest.TestCase):
    def test_once_and_resume(self):
        raw = dict.fromkeys(FIELDS)
        raw.update(TIMESTAMP="01/01/2025", TOTAL_COST="10.000")
        item = dict(image_id="x", fields=raw)
        other = dict(item, fields=dict(raw, TOTAL_COST="20.000"))
        data = {s: {"x": dict(A=other, B=other, C=item, C21=item)} for s in job.SPLITS}
        gt = {s: {"x": dict(date="2025-01-01", total_cost_vnd=20000)} for s in job.SPLITS}
        gt["e4"]["x"]["date"] = None
        with TemporaryDirectory() as tmp, patch.object(job, "verify", return_value=("tag", {"rule": "R3"})), \
             patch.object(job, "targets", return_value=gt), patch.object(job, "predictions", return_value=data), \
             patch.object(job, "evaluate_once", wraps=job.evaluate_once) as score:
            root = Path(tmp)
            (root/"logs").mkdir()
            with patch.object(job, "outputs", side_effect=OSError("ngắt")), self.assertRaises(OSError):
                job.run(root)
            job.run(root)
            job.run(root)
            self.assertEqual(score.call_count, 1)
            for s in job.SPLITS:
                stem = root/f"exports/v22_{s}"
                row = json.loads(stem.with_suffix(".json").read_bytes())[0]
                self.assertEqual(row["raw"], raw)
                self.assertEqual(row["total_cost_vnd"], 20000)
                self.assertIn("tien_lech", row["flags"])
                self.assertTrue(stem.with_suffix(".csv").read_bytes().startswith(b"\xef\xbb\xbf"))
            self.assertEqual(len((root/"results/bang_v22.csv").read_text().splitlines()), 21)

from datetime import datetime
from io import BytesIO
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from openpyxl import Workbook
from PIL import Image

from src.build_gt_moi import cutoff_time, fetch_sheet, partition, shops, read_labels
from src.config import FIELDS
from src.donut_v21_train import augment, completed, samples, token_check, update_metrics
from src.eval_moi_v10 import scores


class V21(unittest.TestCase):
    def test_cutoff_revision(self):
        service = Mock()
        service.files().get().execute.return_value = dict(modifiedTime="2026-12-21T10:01:00Z", headRevisionId="3")
        service.revisions().list().execute.return_value = {"revisions": [
            {"id": str(i), "modifiedTime": f"2026-12-21T{t}:00Z"}
            for i, t in enumerate(["09:59", "10:00", "10:01"])]}
        service.revisions().get_media().execute.return_value = b"sheet"
        with patch("src.build_gt_moi.sheet_id", return_value="fake"):
            self.assertEqual(fetch_sheet(service, cutoff_time("17:00")), (b"sheet", "1"))

    def test_labels(self):
        wb = Workbook()
        ws = wb.active
        ws.title = "gan_nhan"
        ws.append(["image_id", "trang_thai", *FIELDS, *["goi_y_C_"+f for f in FIELDS]])
        for i, status in enumerate(("OK", "CO_THONG_TIN_CA_NHAN", "TRUNG", None, "KHONG_DOC_DUOC")):
            ws.append([str(i), status, "  a\u0301   b ", "0123456789", "Ngày", " ", "á b"])
        ws["E2"] = datetime(2026, 10, 26)
        ws["E2"].number_format = '"Ngày "d "tháng "m "năm "yyyy'
        buf = BytesIO()
        wb.save(buf)
        gt, warnings, _ = read_labels(buf.getvalue())
        self.assertEqual(set(gt), {"0", "1"})
        self.assertEqual(gt["0"]["fields"]["TIMESTAMP"], "Ngày 26 tháng 10 năm 2026")
        self.assertEqual(warnings["trung_C_SELLER"], ["0", "1"])
        self.assertEqual(warnings["TIMESTAMP_khong_so"], ["1"])
        self.assertEqual(warnings["nghi_dien_thoai_ADDRESS"], ["0", "1"])
        self.assertIsNone(gt["1"]["fields"]["TOTAL_COST"])

    def test_shop_fallback(self):
        rows = {str(i): {"fields": {"SELLER": s, "ADDRESS": a}} for i, (s, a) in enumerate([
            ("ABC, Company Shop", None), ("abc company store", None), (None, "A"), (None, "a"),
            (None, None), (None, None)])}
        self.assertEqual(list(shops(rows).values()), [["0", "1"], ["2", "3"], ["4"], ["5"]])

    def test_no_leak(self):
        groups = {"big": list(range(20)), **{i: [i, i+1] for i in range(20, 50, 2)}}
        hashes = {i: i*0x101010101 for i in range(50)}
        hashes[20] = hashes[3]^1
        hashes[2] = hashes[1]^3
        parts = partition(groups, hashes)
        self.assertEqual(parts, partition(groups, hashes))
        lookup = {i: s for s, ids in parts.items() for i in ids}
        self.assertEqual(lookup[20], lookup[3])
        self.assertEqual(lookup[2], lookup[1])
        for i in range(20, 50, 2):
            self.assertEqual(lookup[i], lookup[i+1])
        self.assertEqual(len(parts["test_seen"]), 5)
        self.assertTrue(all(k >= 20 for k in parts["test_unseen"]))

    def test_samples(self):
        mc, new = list(range(924)), list(range(924, 940))
        smoke = samples(mc, new, new[:6], True)
        self.assertEqual(len(set(smoke)), 20)
        self.assertEqual(len(set(smoke)&set(new[:6])), 5)
        full = samples(mc, new, new[:6], False)
        self.assertEqual(len(full), 972)
        self.assertEqual(full.count(925), 3)

    def test_augment(self):
        im = Image.new("RGB", (100, 150), "white")
        for i in range(12):
            a = augment(im, random.Random(i))
            self.assertEqual(a.size, im.size)
            self.assertTrue(np.array_equal(a, augment(im, random.Random(i))))

    def test_unk(self):
        tokenizer = Mock()
        tokenizer.token_to_id.return_value = 3
        tokenizer.encode.return_value = Mock(ids=[3, 5], offsets=[(0, 1), (1, 2)])
        stats = token_check(tokenizer, {"x": {"fields": dict.fromkeys(FIELDS)}})
        self.assertEqual(stats["rate"], .5)
        self.assertEqual(stats["symbols"], ["<"])

    def test_score_raw_and_business_on_synthetic_pair(self):
        row = dict(image_id="x", fields=dict(zip(FIELDS, ["S", "A", "01/01/2026", "1.000"])))
        pred = dict(row, method="A", error=None, latency_ms=None, fields={**row["fields"], "TOTAL_COST": "1000"})
        result = scores("synthetic", "A", {"x": row}, {"x": pred})
        self.assertEqual(result["macro_f1"], .75)
        self.assertEqual(result["total_cost_vnd_pct"], 100)

    def test_ignore_incomplete_checkpoint(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/"epoch_01_a").mkdir()
            (d/"epoch_02_b").mkdir()
            (d/"epoch_01_a/state.json").write_text('{"epoch":1}')
            self.assertEqual(len(completed(d)), 1)

    def test_resume_csv(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            history = [(d, {"metrics": {"loss": .5, "epoch": 1}})]
            update_metrics(d, history)
            history.append((d, {"metrics": {"epoch": 2, "loss": .4}}))
            update_metrics(d, history)
            update_metrics(d, history)
            self.assertEqual((d/"results/donut_v21_val_epochs.csv").read_text(encoding="utf-8-sig").splitlines(),
                             ["epoch,loss", "1,0.5", "2,0.4"])

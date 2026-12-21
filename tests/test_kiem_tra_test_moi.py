import csv
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from openpyxl import Workbook, load_workbook

from src.apply_kiem_tra_test import FILES, MARKER, REPORT, apply, digest, verified_gt
from src.build_gt_moi import json_bytes, source_gt
from src.config import FIELDS
from src.eval_moi_v10 import run
from src.kiem_tra_nhan_test_moi import FORM, PEOPLE, TESTS, distribute, export
from src.prepare_data import write_new


class ReviewTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        book = Workbook()
        ws = book.active
        ws.title = "gan_nhan"
        ws.append(["image_id", "link_anh", "trang_thai", "nguoi_gan"])
        files = {}
        for i, split in enumerate(TESTS):
            key = f"{i}.jpg"
            ws.append([key, "Ảnh", "OK", PEOPLE[i]])
            ws.cell(i+2, 2).hyperlink = "https://drive.google.com/"+key
            fields = dict.fromkeys(FIELDS)
            fields["SELLER"] = "ABC"
            row = dict(image_id=key, fields=fields, boxes=[], quality=None)
            for path, data in [(source_gt(split), json_bytes(row)),
                               (f"data/moi/splits/{split}.txt", (key+"\n").encode())]:
                write_new(root/path, data)
                files[path] = digest(root/path)
        buf = BytesIO()
        book.save(buf)
        self.data = buf.getvalue()
        write_new(root/"logs/gt_moi.json", json_bytes(dict(trial=False, files=files,
                                                          sheet_sha256=sha256(self.data).hexdigest())))
        export(root, self.data)
        self.book = load_workbook(root/FORM)
        self.ws = self.book["kiem_tra"]
        for i in (2, 3):
            for j in (6, 10, 14, 18):
                self.ws.cell(i, j).value = "DUNG"

    def test_balance(self):
        for n in range(1, 101):
            owners = {k: PEOPLE[k % 3] for k in range(n)}
            assigned = distribute(owners)
            counts = Counter(assigned.values())
            self.assertTrue(all(assigned[k] != owners[k] for k in owners))
            self.assertLessEqual(max(counts.values())-min(counts[p] for p in PEOPLE), 1)
        self.assertNotIn(PEOPLE[0], distribute(dict.fromkeys(range(30), PEOPLE[0])).values())

    def test_gate_and_invalid_forms(self):
        with self.assertRaisesRegex(ValueError, "gt_moi_v1"):
            run(self.root)
        for addr, bad in [("F2", None), ("F2", "SAI"), ("G2", "abc"), ("E2", "ghi đè"),
                          ("D2", "khác"), ("A2", self.ws["A3"].value), ("N3", "OK")]:
            old = self.ws[addr].value
            self.ws[addr].value = bad
            self.book.save(self.root/FORM)
            with self.assertRaises(ValueError):
                apply(self.root)
            self.ws[addr].value = old
        for path in [MARKER, REPORT, *FILES.values(), "logs/moi_v10_started.json"]:
            self.assertFalse((self.root/path).exists())

    def test_complete_review(self):
        self.assertEqual(str(self.ws.data_validations.dataValidation[0].sqref), "F2:F3 J2:J3 N2:N3 R2:R3")
        self.ws["F2"], self.ws["G2"] = "SAI", "TRONG"
        self.ws["J3"], self.ws["K3"] = "SAI", " Địa   chỉ "
        self.book.save(self.root/FORM)
        export(self.root, self.data)
        apply(self.root)
        groups = verified_gt(self.root)
        for i, field, value in [(2, "SELLER", None), (3, "ADDRESS", "Địa chỉ")]:
            row = groups[self.ws.cell(i, 3).value][self.ws.cell(i, 1).value]
            self.assertEqual(row["fields"][field], value)
        with (self.root/REPORT).open(encoding="utf-8-sig") as stream:
            stats = list(csv.reader(stream))
        self.assertEqual(stats[-1], ["TONG", "6", "2", "8", "75.0"])
        (self.root/FILES["test_seen"]).write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "gt_moi_v1"):
            run(self.root)

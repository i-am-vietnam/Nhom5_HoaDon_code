from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from openpyxl import load_workbook

from src.config import FIELDS
from src.e4_so_sanh import compare
from src.gan_nhan_moi import workbook, STATUS
from src.moi_filter import internal, external, assign


def record(key, name, day=None, cost=None):
    return dict(image_id=key, fields=dict(zip(FIELDS, (name, None, day, cost))))


class NewDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.items = {k: dict(raw_hash=h, pre_hash=h, sharpness=i, folder="anh_test_1")
                      for i, (k, h) in enumerate(zip("abcd", [0, 3, 255, 65535]))}
        self.pred = {k: record(k, None) for k in self.items}

    def test_internal_chain_and_missing_values(self):
        self.pred["b"] = record("b", "ABCDEFGHIJ", "1/1/2026", "1.000")
        self.pred["c"] = record("c", "ABCDEFGXYZ", "01-01-26", "1000")
        self.assertEqual(internal(self.items, self.pred, self.folder), ["c", "d"])

    def test_mc_threshold_and_normalized_match(self):
        self.pred["d"] = record("d", "Shop", "1/1/2026", "1.000")
        ref = [("r", 63, None), ("s", 1 << 30 | 0xffff0000, ("2026-01-01", 1000))]
        self.assertEqual(external("abcd", self.items, self.pred, ref, self.folder), [])
        self.items["a"]["pre_hash"] = 127
        self.assertEqual(external("a", self.items, self.pred, [("r", 0, None)], self.folder/"x"), ["a"])

    def test_groups_and_priority(self):
        self.items["c"]["folder"] = "Tien_suu_tam"
        self.pred["a"] = record("a", "TIỆM, A")
        self.pred["b"] = record("b", "tiệm a")
        owners, n, loads = assign("abcd", self.items, self.pred)
        self.assertEqual(n, 3)
        self.assertEqual(next(iter(owners)), "c")
        self.assertEqual(owners["a"], owners["b"])
        self.assertNotEqual(owners["c"], owners["d"])
        self.assertEqual(sum(loads.values()), 4)

    def test_sheet_round_trip(self):
        train = {i: dict(image_id=str(i), fields=dict(zip(FIELDS, (str(i), str(i), f"{i}/01/26", str(i)))))
                 for i in range(1, 6)}
        pred = {m: {"a": record("a", "="+m)} for m in "ABC"}
        wb = workbook({"a": ("CH001", "Ly")}, {"a": "https://example.org/a"}, pred, train)
        buf = BytesIO()
        wb.save(buf)
        saved = load_workbook(buf)
        ws = saved["gan_nhan"]
        self.assertEqual(saved["huong_dan"].max_row, 29)
        self.assertEqual(ws.max_column, 22)
        self.assertEqual(ws["E2"].data_type, "s")
        self.assertEqual(ws["E2"].value, ws["K2"].value)
        self.assertEqual(ws["M2"].value, "=C")
        self.assertIsNone(ws["I2"].value)
        self.assertEqual(ws.data_validations.dataValidation[0].formula1, '"'+",".join(STATUS)+'"')

    def test_e4_counts_once_per_image(self):
        gt = {"a": dict(condition="ro", SELLER="X", TIMESTAMP="2026-01-01", TOTAL_COST=1000)}
        pred = {m: {"a": dict(method=m, **record("a", "X", "2020 2020", "1.000"))} for m in "ABC"}
        rows, note = compare(gt, pred, {"a": record("a", "X")})
        self.assertEqual(rows[0]["Tiền (đ) C"], 1000)
        self.assertEqual(note.count("ở 1 ảnh"), 2)

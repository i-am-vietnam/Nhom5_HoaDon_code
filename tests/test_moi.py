import csv
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from openpyxl import load_workbook

from src.config import FIELDS
from src.e4_so_sanh import compare
from src.gan_nhan_moi import workbook, STATUS
from src.moi_filter import internal, external, assign, review_pairs, waves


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
        self.assertEqual(internal(self.items, self.pred, self.folder), ["a", "c", "d"])

    def test_same_shop_different_receipts(self):
        self.pred["a"] = record("a", "Shop", "1/1/2026", "1.000")
        self.pred["b"] = record("b", "Shop", "2/1/2026", "2.000")
        self.assertEqual(internal(self.items, self.pred, self.folder), list("abcd"))
        with (self.folder / "trung_noi_bo.csv").open(encoding="utf-8-sig") as f:
            row, = csv.DictReader(f)
        self.assertEqual((row["hamming"], row["loai"]), ("2", "nghi_trung"))

    def test_near_hash_chain_never_merges(self):
        self.items["c"]["raw_hash"] = 15
        self.assertEqual(internal(self.items, self.pred, self.folder), list("abcd"))
        external([], self.items, self.pred, [], self.folder)
        local, _ = review_pairs(self.folder)
        self.assertEqual(local, {"a": {"b"}, "b": {"a", "c"}, "c": {"b"}})

    def test_same_sale_keeps_sharpest(self):
        for k in "ac":
            self.pred[k] = record(k, "Shop", "1/1/2026", "1.000")
        self.assertEqual(internal(self.items, self.pred, self.folder), list("bcd"))

    def test_exact_md5(self):
        self.items["c"]["md5"] = self.items["d"]["md5"] = "f"*32
        self.assertEqual(internal(self.items, self.pred, self.folder), ["a", "b", "d"])
        self.items["c"]["pre_md5"] = "e"*32
        ref = [("r", 0xffff0000, (None, None, ""), "e"*32)]
        self.assertEqual(external("cd", self.items, self.pred, ref, self.folder), ["d"])

    def test_zero_dhash_is_only_a_warning(self):
        for i, k in enumerate("abc"):
            self.items[k].update(raw_hash=0, pre_hash=0, md5=str(i)*32, pre_md5=str(i)*32)
        self.pred["a"] = record("a", "Shop", "01/01/26", "1000")
        self.pred["b"] = record("b", "Shop", "01/01/26", "2000")
        self.assertEqual(internal(self.items, self.pred, self.folder), list("abcd"))
        ref = [("r", 0, ("2026-01-01", 3000, "shop"), "f"*32)]
        self.assertEqual(external("abc", self.items, self.pred, ref, self.folder), list("abc"))
        local, mc = review_pairs(self.folder)
        for k in "abc":
            self.assertEqual(local[k], set("abc")-{k})
            self.assertEqual(mc[k], ["r"])

    def test_mc_threshold_and_normalized_match(self):
        self.pred["d"] = record("d", "Shop", "1/1/2026", "1.000")
        self.pred["a"] = record("a", None, "01/01/26")
        self.pred["b"] = record("b", "Shop", "2/1/2026", "1.000")
        ref = [("r", 63, ("2026-01-01", None, "")), ("s", 0xffff0000, ("2026-01-01", 1000, "shop"))]
        self.assertEqual(external("abcd", self.items, self.pred, ref, self.folder), ["a", "b", "c"])
        with (self.folder / "trung_mcocr.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["image_id"] for r in rows if r["loai"] == "nghi_trung_mcocr"], ["a", "b", "c"])

    def test_mc_seller_uses_gt_length(self):
        self.pred["a"] = record("a", "ABCDXYZ", "1/1/26", "1000")
        self.pred["b"] = record("b", "ABCDXY", "1/1/26", "1000")
        ref = [("s", 0xffff0000, ("2026-01-01", 1000, "abcd"))]
        self.assertEqual(external("ab", self.items, self.pred, ref, self.folder), ["a"])

    def test_mc_three_nearest_and_decision_before_limit(self):
        self.pred["b"] = record("b", "Shop", "1/1/26", "1000")
        ref = [(str(n), (1 << n)-1, (None, None, "")) for n in (4, 3, 1, 2)]
        ref.append(("far", 65535, ("2026-01-01", 1000, "shop")))
        self.assertEqual(external("ab", self.items, self.pred, ref, self.folder), ["a"])
        with (self.folder / "trung_mcocr.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["mcocr_id"] for r in rows if r["image_id"] == "a"], ["1", "2", "3"])
        self.assertEqual(len(rows), 6)

    def test_wave_per_person_in_priority_order(self):
        assigned = {i: ("CH001" if i%2 else "CH002", i%2) for i in range(154)}
        self.assertEqual(list(waves(assigned).values()), [1]*150 + [2]*4)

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
        pred = {m: {k: record(k, "="+m) for k in "ab"} for m in "ABC"}
        links = {k: "https://example.org/"+k for k in "abxyz"}
        wb = workbook(dict.fromkeys("ab", ("CH001", "Ly")), links, pred, train,
                      local={"a": ["b"]}, mc={"a": list("xyz")}, mc_links=links)
        buf = BytesIO()
        wb.save(buf)
        saved = load_workbook(buf)
        ws = saved["gan_nhan"]
        self.assertEqual(saved["huong_dan"].max_row, 29)
        self.assertEqual(ws.max_column, 26)
        self.assertEqual(ws["E2"].data_type, "s")
        self.assertEqual(ws["E2"].value, ws["O2"].value)
        self.assertEqual(ws["Q2"].value, "=C")
        self.assertEqual(ws["K2"].value, 1)
        self.assertIn("nghi trùng với b — kiểm tra", ws["J2"].value)
        for col, key in enumerate("xyz", 12):
            self.assertIn(f"nghi trùng MC-OCR {key} — kiểm tra", ws["J2"].value)
            self.assertEqual(ws.cell(2, col).hyperlink.target, links[key])
        self.assertIsNone(ws["I2"].value)
        self.assertEqual(ws.data_validations.dataValidation[0].formula1, '"'+",".join(STATUS)+'"')

    def test_e4_counts_once_per_image(self):
        gt = {"a": dict(condition="ro", SELLER="X", TIMESTAMP="2026-01-01", TOTAL_COST=1000)}
        pred = {m: {"a": dict(method=m, **record("a", "X", "2020 2020", "1.000"))} for m in "ABC"}
        rows, note = compare(gt, pred, {"a": record("a", "X")})
        self.assertEqual(rows[0]["Tiền (đ) C"], 1000)
        self.assertEqual(note.count("ở 1 ảnh"), 2)

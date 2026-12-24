import unittest
from io import BytesIO
from datetime import date, datetime
import unicodedata

from openpyxl import load_workbook

from src.v25_forms import FILES, PEOPLE, assigned, corrected, distribute, form, reconcile, PRIORITY, internal_matches
from src.donut_v25_train import teacher_records
from src.gt_v2_rules import normalize


class Approved(unittest.TestCase):
    def setUp(self):
        p = dict(auto=["auto", "dup"], thay=[], mc=[])
        for i in range(40):
            k = str(i)
            p["thay"].append([k, "Mở ảnh", k, "-", "01/01/2023", "1000", None, "1000"])
            row = [k, "Mở ảnh", list(PRIORITY)[i % 4], "x", "y", "NOI_DUNG", "-"]
            p["mc"].append([*row, "CHINH"])
            if i % 5 == 0:
                p["mc"].append([*row, "CHEO"])
        raw = {k: dict(error=k=="1") for k in ("auto", "dup", "0", "1")}
        self.plan, self.skip = distribute(p, [dict(image_id="dup"), dict(image_id="0")], raw)

    def test_split(self):
        self.assertEqual(self.skip, {"0", "1", "dup"})
        self.assertEqual(self.plan["auto"], ["auto"])
        self.assertEqual(len(self.plan["thay"]), 38)
        for person in PEOPLE:
            rows = assigned(self.plan, "mc", person)
            self.assertEqual(len(rows), 12)
            self.assertEqual(len({r[0] for r in rows}), len(rows))
            levels = [PRIORITY[r[2]] for r in rows]
            self.assertEqual(levels, sorted(levels))

    def test_cutoff(self):
        books = {}
        for kind in FILES:
            links = {r[0]: "https://example.org/"+r[0] for r in self.plan[kind]}
            book = load_workbook(BytesIO(form(self.plan, kind, links)))
            for person in PEOPLE:
                ws = book[person]
                self.assertEqual(ws.column_dimensions["E"].hidden, kind=="mc")
                if kind == "thay":
                    ws["I2"], ws["J2"], ws["K2"] = "SUA", datetime(2023, 4, 2), 1000
                    ws["I3"] = "KHONG_DOC_DUOC"
                    ws["I4"] = "SUA"
                else:
                    for row in list(ws.rows)[1:]:
                        if row[0].value != "0" or row[7].value != "CHEO":
                            row[8].value = "NHAN_DUNG"
            out = BytesIO()
            book.save(out)
            books[kind] = out.getvalue()
        accepted, edits, masks, report, audit = reconcile(self.plan, books)
        self.assertEqual(len(accepted), 4)
        self.assertTrue(all(v == ["SELLER", "ADDRESS", "TIMESTAMP"] for v in accepted.values()))
        self.assertTrue(all(v["date"] == "2023-04-02" for v in audit["thay_sua"].values()))
        self.assertEqual(masks, {"0": ["TIMESTAMP"]})
        self.assertEqual(len(edits), 39)
        self.assertEqual(report["du_hai_nhan"], 7)
        self.assertEqual(report["kiem_cheo"], 8)
        self.assertEqual(report["dong_thuan"], 1)
        self.assertEqual(sum(x["chua_lam"] for x in report["theo_nguoi"].values()), 31)

    def test_raw_mc_and_teacher(self):
        books = {}
        raw = {}
        stamp, cost = "Ngày:02 tháng 04 năm 2023 11:25", "Tổng:99.000 đ"
        for r in self.plan["thay"]:
            r[4:] = [stamp, cost, "02/04/2023", "99000"]
            raw[r[0]] = dict(fields=dict(TIMESTAMP=stamp, TOTAL_COST=cost))
        self.plan["auto"] = []
        mc_cases = {}
        for r in self.plan["mc"]:
            if r[0] == "1":
                r[5] = "BO_TRONG"
            if r[0] in ("4", "8", "12", "16"):
                mc_cases[r[0]] = (r[0], r[2])
        for kind in FILES:
            links = {r[0]: "https://example.org/"+r[0] for r in self.plan[kind]}
            book = load_workbook(BytesIO(form(self.plan, kind, links)))
            for ws in (book[p] for p in PEOPLE):
                if kind == "thay":
                    ws["I2"] = "NHAN_DUNG"
                    ws["I3"], ws["J3"], ws["K3"] = "SUA", datetime(2023, 4, 2), 100
                    ws["J3"].number_format = "mm/dd/yyyy"
                    ws["I4"], ws["J4"], ws["K4"] = "SUA", "2023-04-02", "99000"
                    ws["I5"], ws["J5"], ws["K5"] = "SUA", "03/04/2023", 1200
                else:
                    self.assertEqual(len(ws.data_validations.dataValidation), 1)
                    for cells in list(ws.rows)[1:]:
                        key = cells[0].value
                        cells[8].value = "NHAN_DUNG"
                        if key in mc_cases or key == "9":
                            cells[8].value = "SUA"
                            cells[9].value = {"9": unicodedata.normalize("NFD", cost),
                                              "4": datetime(2023, 4, 2), "8": 99000,
                                              "12": stamp, "16": "02/04/2023-11:25"}[key]
            out = BytesIO()
            book.save(out)
            books[kind] = out.getvalue()
        accepted, edits, masks, report, audit = reconcile(self.plan, books)
        self.assertEqual(report["thay"], dict(NHAN_DUNG=4, SUA_GIU_2=4, SUA_GIU_1=4,
                                             SUA_LOAI=4, KHONG_DOC_DUOC=0, CHUA_LAM=22))
        self.assertEqual(len(audit["thay_sua"]), 12)
        self.assertEqual(report["nhan_thay_tren_phieu"]["TOTAL_COST"]["ty_le_sai"], .5)
        self.assertEqual(report["nhan_thay_tren_phieu"]["TIMESTAMP"]["sai"], 4)
        teachers = teacher_records(self.plan, raw, dict(accepted=accepted, **audit))
        self.assertEqual(len(teachers), 12)
        self.assertEqual(sum("TOTAL_COST" in r["mask_fields"] for r in teachers.values()), 4)
        for row in teachers.values():
            self.assertEqual(row["fields"], dict(TIMESTAMP=stamp, TOTAL_COST=cost))
        self.assertEqual(masks, {"4": ["TIMESTAMP"], "8": ["TIMESTAMP"]})
        self.assertEqual({r["image_id"] for r in audit["mc_sai_kieu"]}, {"4", "8"})
        self.assertIsNone(edits["1", "TOTAL_COST"])
        self.assertEqual(edits[mc_cases["12"]], normalize(stamp))
        self.assertEqual(edits[mc_cases["16"]], "02/04/2023-11:25")
        self.assertEqual(edits["9", "TOTAL_COST"], normalize(cost))
        self.assertEqual(corrected("TIMESTAMP", date(2023, 4, 2)), "2023-04-02")

    def test_invalid(self):
        self.assertEqual(internal_matches([("a", (0,)), ("b", (63,)), ("c", (65535,))], {"a"}),
                         dict(cap=1, anh=2, trong_212=1))
        for f, value in [("TIMESTAMP", "31/02/2023"), ("TOTAL_COST", "10.000"), ("TOTAL_COST", -1)]:
            with self.assertRaises(ValueError):
                corrected(f, value)

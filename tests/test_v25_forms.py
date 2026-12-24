import unittest
from io import BytesIO
from datetime import datetime

from openpyxl import load_workbook

from src.v25_forms import FILES, PEOPLE, assigned, corrected, distribute, form, reconcile, PRIORITY, internal_matches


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
                    ws["I2"], ws["J2"], ws["K2"] = "SUA", datetime(2023, 4, 2), 99000
                    ws["I3"] = "KHONG_DOC_DUOC"
                    ws["I4"] = "SUA"
                else:
                    for row in list(ws.rows)[1:]:
                        if row[0].value != "0" or row[7].value != "CHEO":
                            row[8].value = "NHAN_DUNG"
            out = BytesIO()
            book.save(out)
            books[kind] = out.getvalue()
        accepted, edits, masks, report = reconcile(self.plan, books)
        self.assertEqual(len(accepted), 4)
        self.assertEqual(set(accepted.values()), {("02/04/2023", "99000")})
        self.assertEqual(masks, {"0": ["TIMESTAMP"]})
        self.assertEqual(len(edits), 39)
        self.assertEqual(report["du_hai_nhan"], 7)
        self.assertEqual(report["kiem_cheo"], 8)
        self.assertEqual(report["dong_thuan"], 1)
        self.assertEqual(sum(x["chua_lam"] for x in report["theo_nguoi"].values()), 31)

    def test_invalid(self):
        self.assertEqual(internal_matches([("a", (0,)), ("b", (63,)), ("c", (65535,))], {"a"}),
                         dict(cap=1, anh=2, trong_212=1))
        for f, value in [("TIMESTAMP", "31/02/2023"), ("TOTAL_COST", "10.000"), ("TOTAL_COST", -1)]:
            with self.assertRaises(ValueError):
                corrected(f, value)

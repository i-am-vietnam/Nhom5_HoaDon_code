import unittest
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from io import BytesIO
from datetime import date, datetime
from unittest.mock import Mock, patch
import unicodedata

from openpyxl import load_workbook

from src.v25_forms import FILES, PEOPLE, assigned, corrected, distribute, form, reconcile, PRIORITY, internal_matches, snapshot
from src.donut_v25_train import teacher_records, report_forms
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
        self.assertEqual(len(accepted), 0)
        self.assertEqual(report["thay"]["SUA"], 4)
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
        self.assertEqual(report["thay"], dict(NHAN_DUNG=4, SUA=12, SUA_TRUNG_NGAY_TIEN=4,
                                             KHONG_DOC_DUOC=0, CHUA_LAM=22))
        self.assertEqual(len(audit["thay_sua"]), 12)
        self.assertEqual(report["nhan_thay_tren_phieu"]["TOTAL_COST"]["ty_le_sai"], .5)
        self.assertEqual(report["nhan_thay_tren_phieu"]["TIMESTAMP"]["sai"], 4)
        teachers = teacher_records(self.plan, raw, dict(accepted=accepted, **audit))
        self.assertEqual(len(teachers), 4)
        self.assertTrue(all(r["mask_fields"] == ["SELLER", "ADDRESS"] for r in teachers.values()))
        for row in teachers.values():
            self.assertEqual(row["fields"], dict(TIMESTAMP=stamp, TOTAL_COST=cost))
        self.assertEqual(masks, {"4": ["TIMESTAMP"], "8": ["TIMESTAMP"]})
        self.assertEqual({r["image_id"] for r in audit["mc_sai_kieu"]}, {"4", "8"})
        self.assertIsNone(edits["1", "TOTAL_COST"])
        self.assertEqual(edits[mc_cases["12"]], normalize(stamp))
        self.assertEqual(edits[mc_cases["16"]], "02/04/2023-11:25")
        self.assertEqual(edits["9", "TOTAL_COST"], normalize(cost))
        self.assertEqual(corrected("TIMESTAMP", date(2023, 4, 2)), "2023-04-02")

    def fixture(self, kind):
        links = {r[0]: "https://example.org/"+r[0] for r in self.plan[kind]}
        return load_workbook(BytesIO(form(self.plan, kind, links)))

    @staticmethod
    def save(book):
        out = BytesIO()
        book.save(out)
        return out.getvalue()

    def test_continue_and_log(self):
        book = self.fixture("thay")
        ws = book[PEOPLE[0]]
        self.assertEqual(ws["J2"].number_format, "@")
        self.assertFalse(any("J2" in rule for rule in ws.data_validations.dataValidation))
        for i, (day, amount) in enumerate([("31/02/2023", "x"), ("7/1/2023", "204.260"),
                                           (" 01 - 01 - 2023 ", "1,000"), ("abc", 10),
                                           ("1/1/2023", "1.23"), (" 1 / 1 / 2023 ", 1000)], 2):
            ws[f"I{i}"], ws[f"J{i}"], ws[f"K{i}"] = "SUA", day, amount
        ws["H4"] = 1000
        ws["E4"] = " 01/01/2023 "
        ws["F4"] = 1000
        ws["C5"] = "đã đổi"
        ws["A7"] = "  "+ws["A7"].value+" "
        books = {"thay": self.save(book), "mc": self.save(self.fixture("mc"))}
        accepted, _, _, report, audit = reconcile(self.plan, books)
        self.assertEqual(report["thay"]["KHONG_DOC_DUOC"], 3)
        self.assertEqual(report["thay"]["SUA"], 3)
        self.assertEqual(report["thay"]["SUA_TRUNG_NGAY_TIEN"], 2)
        self.assertEqual(report["canh_bao"], 1)
        self.assertIn("C5", audit["canh_bao"][0])
        self.assertNotIn(ws["A7"].value.strip(), accepted)
        self.assertEqual(audit["thay_sua"][ws["A3"].value], dict(date="2023-01-07", total_cost_vnd=204260))
        with TemporaryDirectory() as folder:
            root = Path(folder)
            report_forms(root, dict(summary=report, quyet_dinh="Lùi giờ chốt", revisions={}, **audit))
            with (root/"results/v25_thay_sai_kieu_10_13f.csv").open(encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["o"] for r in rows], ["J2", "K2", "J5", "K6"])
            self.assertEqual(rows[0], dict(nguoi=PEOPLE[0], o="J2", image_id=ws["A2"].value,
                                           gia_tri="31/02/2023"))

    def test_mc_keys_and_normalized_agreement(self):
        for r in self.plan["mc"]:
            if r[0] == "0":
                r[3] = "Ngày :01/01/2023"
        book = self.fixture("mc")
        for person in PEOPLE:
            for row in list(book[person].rows)[1:]:
                if row[0].value == "0":
                    row[3].value = "sai cột tham chiếu"
                    if row[7].value == "CHEO":
                        row[8].value, row[9].value = "SUA", "Ngày: 01/01/2023"
                    else:
                        row[8].value = "NHAN_DUNG"
        _, edits, _, report, audit = reconcile(self.plan, {"mc": self.save(book),
                                              "thay": self.save(self.fixture("thay"))})
        self.assertEqual(len(audit["canh_bao"]), 2)
        self.assertEqual(report["dong_y"], 1)
        self.assertEqual(edits["0", "TIMESTAMP"], "Ngày: 01/01/2023")

    def test_teacher_changed_ef_uses_plan_values(self):
        book = self.fixture("thay")
        ws = book[PEOPLE[0]]
        key = ws["A2"].value
        original = next(r for r in self.plan["thay"] if r[0] == key)
        ws["E2"], ws["F2"], ws["I2"] = "dữ liệu đã sửa", "999999", "NHAN_DUNG"
        accepted, _, _, report, audit = reconcile(self.plan, {"thay": self.save(book),
                                                               "mc": self.save(self.fixture("mc"))})
        self.assertEqual(accepted[key], ["SELLER", "ADDRESS"])
        self.assertIn("E2, F2", audit["canh_bao"][0])
        raw = {"auto": {"fields": dict(SELLER=None, ADDRESS=None, TIMESTAMP=None, TOTAL_COST=None)},
               key: {"fields": dict(SELLER=None, ADDRESS=None, TIMESTAMP=original[4], TOTAL_COST=original[5])}}
        trained = teacher_records(self.plan, raw, dict(accepted=accepted, **audit))
        self.assertEqual(trained[key]["fields"]["TIMESTAMP"], original[4])
        self.assertEqual(trained[key]["fields"]["TOTAL_COST"], original[5])

    def test_snapshot_reads_current_revision_and_detects_changes(self):
        service = Mock()
        api = service.files()
        metadata = {"one": {"headRevisionId": "old", "modifiedTime": "2026-12-24T06:31:00Z"},
                    "two": {"headRevisionId": "new", "modifiedTime": "2026-12-24T12:06:00Z"}}
        api.get.side_effect = lambda fileId, **kw: Mock(execute=lambda: metadata[fileId].copy())
        api.get_media.side_effect = lambda fileId: Mock(execute=lambda: fileId.encode())
        with patch("src.v25_forms.children", side_effect=[[{"id": "folder"}], [{"id": "one"}], [{"id": "two"}]]):
            books, versions, read_time = snapshot(service)
        self.assertEqual(books, {"thay": b"one", "mc": b"two"})
        self.assertEqual(versions["mc"], {"revisionId": "new", "modifiedTime": "2026-12-24T12:06:00Z"})
        self.assertIsNotNone(read_time.utcoffset())
        self.assertFalse(service.revisions.called)
        count = {"one": 0, "two": 0}
        def changed(fileId, **kwargs):
            count[fileId] += 1
            value = metadata[fileId].copy()
            if fileId == "two" and count[fileId] > 1:
                value["headRevisionId"] = "changed"
            return Mock(execute=lambda: value)
        api.get.side_effect = changed
        with patch("src.v25_forms.children", side_effect=[[{"id": "folder"}], [{"id": "one"}], [{"id": "two"}]]):
            with self.assertRaisesRegex(RuntimeError, "thay đổi"):
                snapshot(service)

    def test_structure_and_missing_rows(self):
        books = {"thay": self.save(self.fixture("thay"))}
        book = self.fixture("mc")
        ws = book[PEOPLE[0]]
        ws.delete_rows(2)
        ws.append([c.value for c in ws[2]])
        books["mc"] = self.save(book)
        self.assertEqual(reconcile(self.plan, books)[3]["canh_bao"], 2)
        ws["H2"] = "UNKNOWN"
        with self.assertRaisesRegex(ValueError, "khóa"):
            reconcile(self.plan, dict(books, mc=self.save(book)))
        ws["J1"] = "khác"
        with self.assertRaisesRegex(ValueError, "tiêu đề"):
            reconcile(self.plan, dict(books, mc=self.save(book)))
        del book[PEOPLE[0]]
        with self.assertRaisesRegex(ValueError, "Thiếu trang"):
            reconcile(self.plan, dict(books, mc=self.save(book)))

    def test_invalid(self):
        self.assertEqual(internal_matches([("a", (0,)), ("b", (63,)), ("c", (65535,))], {"a"}),
                         dict(cap=1, anh=2, trong_212=1))
        for f, value in [("TIMESTAMP", "31/02/2023"), ("TOTAL_COST", "10.00"), ("TOTAL_COST", -1)]:
            self.assertIsNone(corrected(f, value))
        self.assertEqual(corrected("TOTAL_COST", "1.204.260"), 1204260)
        self.assertEqual(corrected("TOTAL_COST", "204,260"), 204260)
        self.assertEqual(corrected("TIMESTAMP", "07-01-2023"), "2023-01-07")
        self.assertEqual(corrected("TIMESTAMP", "7/1/2023"), "2023-01-07")

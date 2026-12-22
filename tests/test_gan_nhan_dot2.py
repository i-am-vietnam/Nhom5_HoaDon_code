import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from openpyxl import Workbook, load_workbook

from src import gan_nhan_dot2 as dot


def record(key, name, day=None, cost=None):
    fields = dict(zip(dot.FIELDS, [name, None, day, cost]))
    return dict(image_id=key, method="C21", fields=fields, error=None)


class Dot2Tests(unittest.TestCase):
    def test_reasons(self):
        refs = {"test_unseen": {"u": record("u", "Cửa hàng ABC")},
                "val": {"v": record("v", "KOHNAN", "Ngày 20/12/2026", "50.000đ")}}
        check = dot.exclusions(refs, {"u": 0, "v": 255, "x": 3, "y": 7})
        self.assertEqual(check("x", record("x", "CỬA HÀNG ABD")["fields"]),
                         [dot.REASONS[0], dot.REASONS[2]])
        self.assertEqual(check("y", record("y", "Kohnan", "20-12-26", "50000")["fields"]),
                         list(dot.REASONS[1:]))
        self.assertEqual(check("y", record("y", "Long Châu")["fields"]), [])
        self.assertEqual(check("y", record("y", None)["fields"]), [])
        for shop in ("Nha sach Bach Dang", "ĐIỆN MÁY NỘI THẤT CHỢ LỚN", "YaMe.vn", "TOCO TOCO"):
            self.assertEqual(check("y", record("y", shop)["fields"]), [dot.REASONS[1]])

    def test_resume(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(dot, "infer_c21", return_value=lambda k: record(k, k) if k == "a" else 1/0):
                with self.assertRaises(ZeroDivisionError):
                    dot.collect(root, ["a", "b"], {})
            with patch.object(dot, "infer_c21") as model:
                model.return_value.return_value = record("b", "b")
                dot.collect(root, ["a", "b"], {})
                model.return_value.assert_called_once_with("b")
            self.assertEqual(len(dot.load_jsonl(root/"preds/C21_dot2.jsonl")), 2)

    def test_sheet(self):
        book = Workbook()
        book.active.title = "huong_dan"
        book.active.append(["Tiêu đề"])
        ws = book.create_sheet("gan_nhan")
        ws.append(dot.HEADERS)
        values = dict(image_id="a", nguoi_gan="Ly", dot=2, goi_y_A_SELLER="A", goi_y_A_ADDRESS="Địa chỉ")
        ws.append([values.get(h) for h in dot.HEADERS])
        ws["B2"].hyperlink = "https://example.org/a"
        rows = {"a": dict(zip(dot.HEADERS, ws[2]))}
        data, report, _ = dot.render(book, rows, {"a": record("a", "=C21")},
                                     lambda k, f: list(dot.REASONS[:2]), "12:30")
        out = load_workbook(BytesIO(data))["gan_nhan"]
        self.assertEqual([c.value for c in out[2][3:6]], ["Ly", "=C21", "Địa chỉ"])
        self.assertEqual(out["E2"].data_type, "s")
        self.assertEqual(out["B2"].hyperlink.target, "https://example.org/a")
        self.assertEqual(report["loai_tru"], 1)
        self.assertEqual(report["nguoi_gan"]["Ly"]["can_gan"], 0)
        self.assertEqual(sum(report["ly_do"].values()), 2)

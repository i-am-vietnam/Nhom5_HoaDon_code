"""Kiểm tra chấm lại từ chuỗi lưu, không nạp mô hình."""
from datetime import date
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src import rescore_v25 as r


def row(stamp="12/08/2020-12:22", amount="Tổng: 10.000"):
    return dict(image_id="x", fields=dict(SELLER="A", ADDRESS="B", TIMESTAMP=stamp, TOTAL_COST=amount),
                error=None, latency_ms=10)


class Uniform(unittest.TestCase):
    def test_common_normalization_and_combination(self):
        gt = {"x": row()}
        pred = {m: {"x": row()} for m in r.SINGLE}
        pred["C24"]["x"] = row("13/08/2020", "20.000")
        pred["C25"]["x"] = row(None, None)
        fields, bills, pairs = r.score(r.prf.MC, gt, pred, date(2026, 12, 25))
        self.assertEqual(len(fields), 42)
        self.assertEqual({b["day_money_n"] for b in bills}, {1})
        self.assertEqual([b["day_money_pct"] for b in bills], [100, 100, 100, 0, 100, 0, 100])
        self.assertEqual([x["f1"] for x in fields if x["field"] == "ALL"], [1, 1, 1, .5, 1, .5, 1])
        self.assertEqual(pairs[0][1]["date"], "2020-08-12")
        self.assertEqual(pred["A"]["x"]["fields"]["TIMESTAMP"], "12/08/2020-12:22")

    def test_missing_and_partial(self):
        gt = {"x": row(None)}
        p = {m: {"x": row(amount=None)} for m in r.SINGLE}
        fields, bills, _ = r.score(r.prf.MC, gt, p, date.today())
        self.assertEqual(bills[0]["day_money_n"], 0)
        self.assertIsNone(bills[0]["day_pct"])
        self.assertEqual(bills[0]["money_pct"], 0)
        self.assertEqual(fields[2]["extra"], 1)
        self.assertEqual(fields[3]["blank"], 1)
        self.assertEqual(fields[3]["cer"], 1)

    def test_teacher_and_e4(self):
        self.assertIsNone(r.values(row("12 tháng 01 năm 2022"))["date"])
        ref = r.values(row("2022-01-12", 0), e4=True)
        self.assertEqual((ref["date"], ref["total_cost_vnd"]), ("2022-01-12", 0))
        self.assertIsNone(ref["time"])

    def test_flags_count_field_once_ignore_missing_labels(self):
        gt = dict(date=None, total_cost_vnd=2)
        errors = dict(date="wrong", total_cost_vnd=1, flags=["ngay_lech","tien_lech","tien_qua_nho"])
        right = dict(date="ok", total_cost_vnd=2, flags=["tien_lech","date_ambiguous"])
        pairs = [(gt, errors), (dict(gt, date="ok"), right),
                 (gt, dict(errors, flags=[]))]
        s = r.flag_stats("test", pairs)
        self.assertEqual((s["flagged"], s["tien_lech"], s["date_ambiguous"]), (2, 2, 1))
        self.assertEqual((s["joint_tp"], s["joint_fp"], s["joint_fn"]), (1,1,1))
        self.assertEqual((s["joint_precision"], s["joint_recall"]), (.5,.5))
        self.assertIsNone(s["day_precision"])
        self.assertIsNone(s["day_recall"])

    def test_e2_absent(self):
        with TemporaryDirectory() as tmp:
            self.assertEqual(r.e2(Path(tmp), {}, {})[0]["status"], "không có dự đoán lưu")

    @unittest.skipUnless((Path("data/prf12")/r.DONE).exists(), "Chưa có bản lưu cục bộ 10.14")
    def test_saved_run(self):
        root = Path("data/prf12")
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            dest = Path(tmp)
            r.run(root, dest, root/"test.csv")
            self.assertEqual(len(list(dest.iterdir())), 7)
            raw = r.read_csv(dest/"bang_bao_cao_cap1.csv")
            self.assertEqual(raw, [x for x in r.read_csv(root/"results/bang_v25_cap1.csv")
                                   if x["split"] in r.SIZES])
            bills = r.read_csv(dest/"bang_bao_cao_hoa_don.csv")
            for split in r.SIZES:
                part = [x for x in bills if x["split"] == split]
                self.assertEqual({x["method"] for x in part}, set(r.METHODS))
                for col in ("day_n", "money_n", "day_money_n", "cap2_n"):
                    self.assertEqual(len({x[col] for x in part}), 1)
            flags = r.read_csv(dest/"bang_bao_cao_co.csv")
            self.assertEqual([x["split"] for x in flags], ["test", "test_unseen", "e4", r.CLEAN, "ALL"])
            for k in ("n", "flagged", "joint_tp", "joint_fp", "joint_fn", *r.FLAGS):
                self.assertEqual(sum(int(x[k]) for x in flags[:-1]), int(flags[-1][k]))

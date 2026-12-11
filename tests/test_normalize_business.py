import unittest

from src.normalize_business import normalize


class NormalizeBusinessTests(unittest.TestCase):
    def test_invoice_samples(self):
        for raw, date, time in (
            ("Ngày bán: 15/08/2020 10:59", "2020-08-15", "10:59"),
            ("Ngày: 09/08/2020 - 17:23", "2020-08-09", "17:23"),
            ("31.03.2019", "2019-03-31", None),
        ):
            with self.subTest(raw=raw):
                row = normalize({"image_id": "example.jpg", "fields": {"TIMESTAMP": raw}})
                self.assertEqual((row["date"], row["time"], row["flags"]), (date, time, []))
        for raw, amount in (
            ("TỔNG TIỀN PHẢI T.TOÁN 52.700", 52700),
            ("Tổng cộng: 2,442,000", 2442000),
            ("Tong so tien thanh toan: 36,490.00", 36490),
            ("6.500.00", None),
            ("42.000đ", 42000),
            ("-11.000đ", -11000),
        ):
            with self.subTest(raw=raw):
                row = normalize({"image_id": "example.jpg", "fields": {"TOTAL_COST": raw}})
                self.assertEqual(row["raw"]["TOTAL_COST"], raw)
                self.assertEqual(row["total_cost_vnd"], amount)
                self.assertEqual(row["flags"], ["amount_uncertain"] if amount is None else [])

    def test_invalid_and_conflicting_dates(self):
        for raw in ("31/02/2020", "09/08/20 10/08/20"):
            row = normalize({"image_id": "example.jpg", "fields": {"TIMESTAMP": raw}})
            self.assertIsNone(row["date"])
            self.assertEqual(row["flags"], ["date_ambiguous"])

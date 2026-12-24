"""G1–G5 trên CPU. Không tải mô hình, không ghi Drive."""
from datetime import date
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from openpyxl import load_workbook
from PIL import Image

from src.donut_prepare import target_sequence, STRUCTURAL_TOKENS
from src.donut_v25_train import THRESHOLD, masked_example, resolve
from src.normalize_business import normalize
from src.normalize_v25 import normalize_v25, r3_v25
from src.test_v25 import score
from src.thay_data import label
from src.v25_data import encode, select
from src.v25_review import drafts, read_sheet, summary, verified, workbook


def sample(n, stamp="12/08/2022 12:22", money="5000"):
    return label(dict(filename=f"{n}.jpg", seller="Cửa hàng", address="X", timestamp=stamp, total_cost=money,
                      bucket="line_items", header_consensus_tier="GOLD_3OF3"))


def row(n, stamp="12/08/2022 12:22", money="5000"):
    r = sample(n, stamp, money)
    return dict(image_id=r["filename"], fields=r["raw"], method="C24", error=None)


class V25(unittest.TestCase):
    def test_filter(self):
        data = [sample(i, money=str(5000+i)) for i in range(2500)]
        data[1]["era"] = "<=2021"
        data[2]["header_consensus_tier"] = "NEEDS_REVIEW"
        data[3] = sample(3, "?", "5003")
        refs = dict(mc=[("4.JPG", data[5]["sale"])], reality=[("r", data[6]["sale"])])
        kept, log = select(data, refs)
        self.assertEqual(len(kept), 2495)
        self.assertIn(data[3], kept)
        self.assertEqual(sum(log[-1]["tier"].values()), 2495)

    def test_exif(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"i.jpg"
            im = Image.new("RGB", (3000, 1200))
            exif = im.getexif()
            exif[274] = 6
            im.save(p, exif=exif)
            with Image.open(BytesIO(encode(p))) as out:
                self.assertEqual(out.size, (800, 2000))
                self.assertEqual(out.format, "JPEG")

    def test_auto(self):
        self.assertTrue(verified(sample(1), row(1, "12 tháng 08 năm 2022 12:22", "Tổng: 5,000")))
        self.assertTrue(verified(sample(1, "12/08/2022"), row(1)))
        self.assertFalse(verified(sample(1), row(1, "12/08/2022 12:23")))
        self.assertFalse(verified(sample(1), row(1, "12/08/2022")))
        self.assertFalse(verified(sample(1, "?"), row(1, "?")))
        self.assertFalse(verified(sample(1, money=""), row(1, money="")))
        self.assertFalse(verified(sample(1), row(1, money="5001")))

    def test_review(self):
        candidates = {f"{i}.jpg": sample(i) for i in range(4)}
        preds = {f"{i}.jpg": row(i, money="6000" if i else "5000") for i in range(4)}
        mc = {f"{i}.jpg": row(i) for i in range(10, 20)}
        old = {f"{i}.jpg": row(i, money="6000") for i in range(10, 20)}
        old["10.jpg"]["fields"]["SELLER"] = None
        old["11.jpg"]["fields"]["ADDRESS"] = "x"
        mc["12.jpg"]["fields"]["SELLER"] = None
        plan, differences = drafts(candidates, preds, mc, old)
        self.assertEqual(len({r[3] for r in plan["thay"]}), 1)
        self.assertEqual(len(plan["auto"]), 1)
        info = summary(plan, differences)
        self.assertEqual((info["mc_chinh"], info["mc_cheo"]), (12, 2))
        self.assertEqual(info["nhom_truong"]["BO_TRONG"]["SELLER"], 2)
        sheets = {}
        for kind in ("mc", "thay"):
            records = plan[kind]
            data = workbook(kind, records, {r[0]: "https://drive.google.com/" for r in records})
            book = load_workbook(BytesIO(data))
            sheet = book[kind]
            if kind == "mc":
                self.assertTrue(sheet.column_dimensions["E"].hidden)
                for r in records:
                    if r[7] == "CHEO":
                        self.assertNotEqual(r[6], next(t[6] for t in records if t[:3]==r[:3] and t[7]=="CHINH"))
            with self.assertRaises(ValueError):
                read_sheet(kind, BytesIO(data), records)
            for i in range(2, sheet.max_row+1):
                sheet[f"I{i}"] = "NHAN_DUNG" if kind == "mc" else "BO"
            edited = BytesIO()
            book.save(edited)
            sheets[kind] = read_sheet(kind, edited, records)
        _, kept = resolve(plan, sheets, candidates, preds)
        self.assertEqual(list(kept), ["0.jpg"])
        key = next(i for i, r in enumerate(sheets["mc"]) if r[0][7]=="CHEO")
        sheets["mc"][key] = (sheets["mc"][key][0], "SUA", ["khác"])
        with self.assertRaises(ValueError):
            resolve(plan, sheets, candidates, preds)

    def test_mask(self):
        class Tokenizer:
            eos_token_id = 2
            def convert_tokens_to_ids(self, t):
                return STRUCTURAL_TOKENS.index(t)+10
        original = [10, 21, 22, 11, 12, 23, 13, 14, 24, 15, 16, 25, 17, 2]
        decoder, loss = masked_example(Tokenizer(), original, 3)
        _, partial = masked_example(Tokenizer(), original, 3, ["ADDRESS", "TOTAL_COST"])
        self.assertEqual(partial, original[:4]+[-100]*3+original[7:10]+[-100]*3+[2])
        for field, start, end in (("TIMESTAMP", 10, 13), ("TOTAL_COST", 7, 10)):
            shifted, one = masked_example(Tokenizer(), original, 3, ["SELLER", "ADDRESS", field])
            self.assertEqual(shifted, decoder)
            self.assertEqual(one, [-100]*start+original[start:end]+[-100]*(13-end)+[2])
        self.assertEqual(decoder, [3]+original[:-1])
        self.assertEqual(loss, [-100]*7+original[7:])
        self.assertNotIn(-100, decoder)
        with self.assertRaises(ValueError):
            masked_example(Tokenizer(), original[1:], 3)
        self.assertEqual(THRESHOLD, .6684)

    def test_locked_tokenizer_if_cached(self):
        import json
        path = Path("data/report103/tokenizer.json")
        if not path.exists():
            self.skipTest("Không có tokenizer cục bộ")
        from tokenizers import Tokenizer
        from src.test_v21 import digest
        lock = json.loads(Path("logs/test_lock_v2.4.json").read_bytes())
        self.assertEqual(digest(path), lock["sha256"][lock["checkpoint"]+"/tokenizer.json"])
        tok = Tokenizer.from_file(str(path))
        class Adapter:
            eos_token_id = tok.token_to_id("</s>")
            convert_tokens_to_ids = staticmethod(tok.token_to_id)
        for name in ("Cửa hàng Việt Nam", None):
            fields = row(1)["fields"] | {"SELLER": name, "ADDRESS": "Đường 3 tháng 2"}
            ids = tok.encode(target_sequence(fields), add_special_tokens=False).ids+[Adapter.eos_token_id]
            shift, labels = masked_example(Adapter(), ids, 0)
            pos = ids.index(tok.token_to_id("<s_timestamp>"))
            self.assertEqual(shift[1:], ids[:-1])
            self.assertEqual(labels[:pos], [-100]*pos)
            self.assertEqual(labels[pos:], ids[pos:])

    def test_dates(self):
        for s in ("Ngày: 12/08/2020-12:22", "12-08-2020-12:22", "12/08/2020-12:22:00"):
            r = row(1, s)
            self.assertIsNone(normalize(r)["date"])
            self.assertEqual(normalize_v25(r)["date"], "2020-08-12")
            self.assertEqual(normalize_v25(r)["time"], "12:22")
            self.assertEqual(r3_v25(r, r, r, date(2026, 12, 23))["date"], "2020-08-12")
            self.assertEqual(r["fields"]["TIMESTAMP"], s)
            self.assertIsNone(normalize(r)["date"])
        for s in ("31/02/2020-12:22", "12/08/2020-24:22", "12/08/2020-12", "12/08/2020-12:77"):
            self.assertIsNone(normalize_v25(row(1, s))["date"])

    def test_level_two_isolation(self):
        k = "1.jpg"
        gt = {k: row(1)}
        rec = dict(row(1, "12/08/2022-12:22"), latency_ms=10)
        models = {m: {k: rec} for m in ("A", "B", "C24")}
        old = {k: normalize(rec)}
        one, two, bills, _ = score("test", gt, models, old, {k: rec}, date(2026,12,23))
        self.assertEqual(len(one), 20)
        self.assertEqual([r["f1"] for r in two if r["field"]=="date"], [0,0,0,0,1,1])
        self.assertEqual(bills[-1]["ms"], 30)
        self.assertEqual(old[k]["date"], None)

import csv
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from openpyxl import Workbook
from PIL import Image

from src import build_dot2 as b, donut_v23_train as train
from src.augment_v23 import augment
from src.drive_trash import remove_checkpoint
from src import review_dot2 as review


def row(key, name=None, address=None, day=None, money=None):
    return dict(image_id=key, fields=dict(zip(b.FIELDS, (name, address, day, money))))


class Dot2(unittest.TestCase):
    def test_review_distinguishes_empty_and_invalid_and_counts_overlaps_once(self):
        rows = {"a": row("a", "Phúc Long", day=" ", money=None),
                "b": row("b", "Co.op", day="Ngày", money="Tổng"),
                "c": row("c", None, money="VND"),
                "d": row("d", "Shop", day="12/12"),
                "e": row("e", "Hako Food"), "f": row("f", "Circle K"),
                "g": row("g", "Saigon Co.op Co.opFood"), "h": row("h", "PHUC LONG"),
                "i": row("i", "Shop"), "j": row("j", None)}
        warnings = {"trung_C21_ca_4": list("abcdefghj")}
        kept, info = review.review(rows, warnings)
        self.assertEqual(set(kept), set("aefghi"))
        self.assertEqual(info["invalid"], {"b": ["TIMESTAMP", "TOTAL_COST"], "c": ["TOTAL_COST"]})
        self.assertEqual(info["pending"], ["c", "d", "j"])
        self.assertEqual(info["removed"], 4)
        self.assertEqual(info["sellers"]["(trống)"], 2)
        self.assertEqual(sum(info["sellers"].values()), 9)

    def test_review_preserves_probe_and_filters_full_and_resume(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            mc = {f"m{i}": row(f"m{i}") for i in range(924)}
            new = {f"n{i}": row(f"n{i}") for i in range(134)}
            extra = {"keep": row("keep", "Circle K"), "hold": row("hold", "Khác")}
            for name, data in [("train", mc), ("moi_train", {**new, train.EXCLUDE: row(train.EXCLUDE)}),
                               ("val_v1", {f"v{i}": row(f"v{i}") for i in range(116)}),
                               ("moi_val", {f"w{i}": row(f"w{i}") for i in range(25)}),
                               ("moi_train_dot2", extra)]:
                b.publish(root/f"data/gt/gt_{name}.jsonl", b"".join(map(b.json_bytes, data.values())))
                if name in ("train", "val_v1"):
                    b.publish(root/f"data/splits/{name.split('_')[0]}.txt", "\n".join(data).encode())
            b.publish(root/b.AUDIT, b"header")
            report = dict(train=2, sheet_sha256="fixture", warnings={"trung_C21_ca_4": list(extra)},
                          train_sha256=b.digest(root/b.TRAIN), audit_sha256=b.digest(root/b.AUDIT))
            b.publish(root/b.LOG, b.json_bytes(report))
            with patch.object(train, "verify"):
                lock = {"sha256": {}}
                before, probe = train.datasets(root, lock)
                with self.assertRaises(ValueError):
                    train.datasets(root, lock, full=True)
                review.run(root, apply=True)
                review.run(root, apply=True)
                self.assertEqual(train.datasets(root, lock), (before, probe))
                full, expected_probe = train.datasets(root, lock, full=True)
            self.assertEqual(expected_probe, probe)
            self.assertNotEqual(full[-1], probe)
            self.assertEqual(full[1].keys(), new.keys() | {"keep"})
            self.assertEqual(full[2], before[2])
            self.assertEqual(json.loads((root/b.LOG).read_bytes())["train"], 1)
            self.assertEqual(len((root/review.BAD).read_text().splitlines()), 1)
            self.assertIn("hold", (root/review.PENDING).read_text())

    def test_initial_space_includes_reserve(self):
        with patch.object(train, "drive_space") as free:
            free.return_value = 5_760_000_000
            train.check_space(Path("."))
            free.return_value = 3_918_181_963
            train.check_space(Path("."))
            free.return_value -= 1
            with self.assertRaises(OSError):
                train.check_space(Path("."))

    def test_cutoff_uses_drive_revision_when_mount_is_stale(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"Nhom5_HoaDon"
            for name in ("sheets", "logs", "data/e4"):
                (root/name).mkdir(parents=True)
            (root/"sheets/gan_nhan_dot2.xlsx").write_bytes(b"stale")
            (root/b.E4).write_bytes(b"fixture")
            ids = [f"{i}.jpg" for i in range(364)]
            (root/"logs/C21_dot2_inputs.json").write_bytes(b.json_bytes(dict(ids=ids)))
            (root/"logs/gan_nhan_dot2.json").write_bytes(b.json_bytes(dict(excluded={})))
            book = Workbook()
            sheet = book.active
            sheet.title = "gan_nhan"
            sheet.append(b.COLUMNS)
            for key in ids:
                values = dict(image_id=key, SELLER="Shop", trang_thai="OK" if key == "0.jpg" else None)
                sheet.append([values.get(f) for f in b.COLUMNS])
            buf = BytesIO()
            book.save(buf)
            discovery = Mock()
            service = discovery.build.return_value
            files = service.files()
            folder = "application/vnd.google-apps.folder"
            files.list.return_value.execute.side_effect = [
                {"files": [dict(id="sheets", mimeType=folder)]},
                {"files": [dict(id="form", mimeType="application/octet-stream", sha256Checksum="different")]},
            ]
            files.get.return_value.execute.return_value = dict(
                modifiedTime="2026-12-22T05:31:00Z", headRevisionId="late")
            revisions = service.revisions()
            revisions.list.return_value.execute.return_value = {"revisions": [
                dict(id="on-time", modifiedTime="2026-12-22T05:30:00Z"),
                dict(id="late", modifiedTime="2026-12-22T05:31:00Z")]}
            revisions.get_media.return_value.execute.return_value = buf.getvalue()
            google = Mock()
            google.auth.default.return_value = (None, None)
            modules = {"google": google, "google.auth": google.auth, "googleapiclient": Mock(),
                       "googleapiclient.discovery": discovery}
            with (patch.dict("sys.modules", modules), patch("sys.argv", ["build_dot2", "--root", str(root)]),
                  patch.object(b, "MOUNT", root), patch.object(b, "references", return_value={}),
                  patch.object(b, "datetime", wraps=datetime) as clock):
                clock.now.return_value = datetime(2026, 12, 22, 13, tzinfo=b.VN)
                b.main()
            from src.config import DRIVE_FOLDER_ID
            self.assertIn(f"'{DRIVE_FOLDER_ID}' in parents", files.list.call_args_list[0].kwargs["q"])
            report = json.loads((root/b.LOG).read_bytes())
            self.assertEqual(report["revision"], "on-time")
            self.assertEqual(report["sheet_sha256"], sha256(buf.getvalue()).hexdigest())
            self.assertEqual(report["train"], 1)
            revisions.get_media.assert_called_once_with(fileId="form", revisionId="on-time")

    def test_duplicate_dot2_file_is_rejected(self):
        files = Mock()
        folder = "application/vnd.google-apps.folder"
        files.list.return_value.execute.side_effect = [
            {"files": [dict(id="sheets", mimeType=folder)]},
            {"files": [{"id": "one"}, {"id": "two"}]},
        ]
        with self.assertRaisesRegex(ValueError, "gan_nhan_dot2"):
            b.dot2_sheet_id(files)

    def test_human_only_and_first_exclusions(self):
        book = Workbook()
        sheet = book.active
        sheet.title = "gan_nhan"
        sheet.append(b.COLUMNS)
        for key, status, reason in [("a", "OK", None), ("b", "CO_THONG_TIN_CA_NHAN", None),
                                    ("c", "OK", "TRUNG_VAL_TEST"), ("d", None, None), ("e", "OK", None)]:
            values = dict(image_id=key, SELLER="  Co\u0302ng  ty ", ADDRESS="0987654321",
                          goi_y_C21_SELLER="Tên sai", trang_thai=status, loai_tru=reason)
            if key == "b":
                values.update(goi_y_C21_SELLER="Công ty", goi_y_C21_ADDRESS="0987654321")
            sheet.append([values.get(f) for f in b.COLUMNS])
        data = BytesIO()
        book.save(data)
        records, warnings, _ = b.read_sheet(data.getvalue(), set("abcde"), {"e": ["TRUNG_VAL_TEST"]})
        self.assertEqual(set(records), {"a", "b"})
        self.assertEqual(records["a"]["fields"]["SELLER"], "Công ty")
        self.assertEqual(warnings["trung_C21_ca_4"], ["b"])
        self.assertEqual(warnings["nghi_dien_thoai_ADDRESS"], ["a", "b"])
        self.assertEqual(warnings["TIMESTAMP_khong_so"], ["a", "b"])

    def test_exceptions_and_date_only_with_money(self):
        groups = {"e4": {b.LONG_CHAU: row(b.LONG_CHAU, "Long Châu", "12 Hà Nội", "2024-02-09", 123450),
                         "hd2": row("hd2", "KOHNAN", "18 Nguyễn Huệ", "2026-11-25", 2000)},
                  "test_unseen": {"u": row("u", "Công Ty TNHH", "11 Lê Lợi")},
                  "test_seen": {"s": row("s", "M", None, "21.11.26", "10.000")},
                  "mc_val": {"m": row("m", None, None, "10/10/2020", "11,500")}}
        records = {
            "a": row("a", "Long Châu", "12 Hà Nội", "09/02/24", "123.451"),
            "b": row("b", "Khác", None, "Ngày 9 tháng 2 năm 2024", "123.450đ"),
            "c": row("c", None, " 11, LÊ LỢI!"),
            "d": row("d", "Co\u0302ng ty TNHH.", None, "21/11/2026", "10000"),
            "e": row("e", None, "18 Nguyễn Huệ"),
            "f": row("f", "M", None, "2020-10-10", "11.500"),
            "g": row("g"),
        }
        kept, pairs, counts, near = b.filter_records(records, groups)
        self.assertEqual(set(kept), {"a", "g"})
        self.assertEqual(b.shop_counts(kept)["Long Châu"], 1)
        self.assertEqual(counts, {"CUA_HANG_TEST_UNSEEN": 2, "CUA_HANG_E4": 1, "TRUNG_NGAY_TIEN": 3})
        self.assertIn(("b", "e4", b.LONG_CHAU, "TRUNG_NGAY_TIEN", "TIMESTAMP+TOTAL_COST", ""), pairs)
        self.assertFalse(any(x[3] == b.LONG_CHAU for x in near))

    def test_boundary_and_nearest(self):
        groups = {"test_unseen": {"u": row("u", "a"*20)}}
        records = {str(i): row(str(i), "a"*i+"b"*(20-i)) for i in range(20)}
        kept, _, counts, near = b.filter_records(records, groups)
        self.assertEqual(counts["CUA_HANG_TEST_UNSEEN"], 3)
        self.assertNotIn("17", kept)
        self.assertEqual([item[1] for item in near], list(map(str, range(16, 6, -1))))

    def test_smoke_and_decision(self):
        mc, new = range(924), range(924, 1100)
        self.assertEqual(len(set(train.samples(mc, new, True))), 20)
        self.assertEqual(len(train.samples(mc, new, False)), 924+2*176)
        hi, low = train.SIZES
        a = dict(size=hi, oom=False, minutes=35)
        b2 = dict(size=low, oom=False, minutes=25)
        self.assertEqual(train.choose([b2, a]), a)
        self.assertEqual(train.choose([dict(a, minutes=35.01), b2]), b2)
        self.assertIsNone(train.choose([dict(size=hi, oom=True)]))
        self.assertEqual(train.choose([dict(size=hi, oom=True), a, b2]), a)

    def test_aug_and_metrics(self):
        image = Image.new("RGB", (110, 160), "white")
        for i in range(30):
            sample = augment(image, random.Random(i))
            self.assertEqual(sample.size, image.size)
            self.assertEqual(sample.tobytes(), augment(image, random.Random(i)).tobytes())
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"results").mkdir()
            history = [(None, dict(metrics=dict(epoch=1, mean_macro_f1=.4)))]
            train.update_metrics(root, history)
            train.update_metrics(root, history)
            with (root/train.CSV).open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["mean_macro_f1"], "0.6502")
            self.assertEqual(rows[1]["version"], "v2.3")

    def test_strict_delete_stops_before_unverified_file(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root/"logs").mkdir()
            (root/"logs/test_v2.1_done.json").write_text(json.dumps(dict.fromkeys(
                ["test", "e4", "moi_test_seen", "moi_test_unseen"])))
            path = root/"training.pt"
            path.write_bytes(b"saved")
            from src.config import DRIVE_FOLDER_ID
            from src.drive_trash import FOLDER
            with (patch("src.drive_trash.MOUNT", root), patch("src.drive_trash.service_files") as service,
                  patch("src.drive_trash.identify", side_effect=ValueError)):
                api = service.return_value
                project = dict(id=DRIVE_FOLDER_ID, name=root.name, mimeType=FOLDER, trashed=False)
                api.list.return_value.execute.return_value = {"files": [project]}
                api.get.return_value.execute.return_value = project
                with self.assertRaises(ValueError):
                    remove_checkpoint(root, path, strict=True)
            self.assertTrue(path.exists())

    def test_rotation_only_v23(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            history = []
            for epoch, score in enumerate((.7, .5, .6), 1):
                folder = root/train.PROJECT/f"epoch_{epoch:02}_abc"
                folder.mkdir(parents=True)
                state = dict(epoch=epoch, checkpoint_id="abc", smoke=False,
                             metrics=dict(epoch=epoch, mean_macro_f1=score))
                (folder/"state.json").write_bytes(train.json_bytes(state))
                (folder/"training.pt").write_bytes(b"optimizer")
                history.append((folder, state))
            with patch.object(train, "readable_weights"), patch.object(train, "remove_checkpoint") as remove:
                train.rotate(None, root, history, just_checked=True)
                self.assertEqual(remove.call_count, 2)
                self.assertEqual(remove.call_args_list[0].args, (root, history[0][0]/"training.pt"))
                self.assertEqual(remove.call_args_list[1].args, (root, history[1][0]))
                self.assertTrue(all(c.kwargs["strict"] for c in remove.call_args_list))
                (history[1][0]/"unrelated.txt").write_text("keep")
                with self.assertRaises(ValueError):
                    train.rotate(None, root, history, just_checked=True)
                self.assertEqual(remove.call_count, 2)

    def test_probe_reports_oom_and_retries(self):
        from unittest.mock import Mock
        torch = Mock()
        torch.cuda.max_memory_allocated.return_value = 1234
        with TemporaryDirectory() as tmp, patch.object(train, "fit", side_effect=[
                RuntimeError("CUDA out of memory"), dict(minutes=32), dict(minutes=19)]):
            result = train.probe(torch, Path(tmp), {}, [None, "signature"])
            self.assertEqual(result["choice"]["size"], (1920, 1440))
            self.assertTrue(result["choice"]["gradient_checkpointing"])
            self.assertTrue(result["trials"][0]["oom"])
